"""Structure-guided selection of common-image points on 2D migration images."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import xarray as xr

from .extended_image import _numbers


@dataclass(frozen=True)
class CIPSelection:
    """Selected paired coordinates and maps for auditing the picking process.

    Pass ``selection.midpoints`` to ``ImageDomainProblem`` or ``ExtendedImageJob``.
    Both arrays have dimension ``cip``, in descending priority order. The
    ``attributes`` dataset has the input dimensions and coordinates. Its
    ``priority`` is the unscaled product of the three attributes.
    """

    midpoints: dict[str, xr.DataArray]
    attributes: xr.Dataset

    def __len__(self) -> int:
        return self.midpoints["x"].size


def _length(value: Any, name: str) -> float:
    size = _numbers(value, "m")
    if size.ndim or size.item() <= 0:
        raise ValueError(f"{name} must be a positive length")
    return float(size.item())


def _spacing(coord: xr.DataArray) -> float:
    step = np.diff(_numbers(coord, "m"))
    if (
        not step.size
        or step[0] == 0
        or not np.allclose(step, step[0], rtol=1e-6, atol=1e-12)
    ):
        raise ValueError(f"{coord.name} needs a regular grid of at least two samples")
    return float(step[0])


def _attributes(
    image: np.ndarray, dx: float, dz: float, window: float
) -> tuple[np.ndarray, ...]:
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.signal import hilbert

    valid = np.isfinite(image)
    a = np.where(valid, image, 0.0)
    # Keep second and fourth powers in a well-scaled range.
    peak = float(np.max(abs(a))) or 1.0
    a /= peak
    sigma = (0.5 * window / abs(dx), 0.5 * window / abs(dz))

    def blur(arr: np.ndarray) -> np.ndarray:
        return gaussian_filter(arr, sigma=sigma, mode="reflect")

    # Use derivatives of the same smoothing kernel. Two-point differences
    # bias the normal towards the finer axis on anisotropically sampled dips.
    gx = gaussian_filter(a, 1.0, order=(1, 0)) / dx
    gz = gaussian_filter(a, 1.0, order=(0, 1)) / dz
    xx, zz, xz = blur(gx * gx), blur(gz * gz), blur(gx * gz)
    # Principal eigenvector is the local reflector normal in physical space.
    angle = 0.5 * np.arctan2(2 * xz, xx - zz)
    nx, nz = np.cos(angle), np.sin(angle)
    trace = xx + zz
    planarity = np.divide(
        np.hypot(xx - zz, 2 * xz), trace, out=np.zeros_like(trace), where=trace > 0
    ).clip(0, 1)

    # Stack along the local tangent before taking the coherent/incoherent
    # power ratio. Invalid neighbors do not count as zero-valued traces.
    ix, iz = np.ogrid[: a.shape[0], : a.shape[1]]
    total = np.zeros_like(a)
    power = np.zeros_like(a)
    count = np.zeros_like(a)
    steps = int(np.ceil(window / min(abs(dx), abs(dz))))
    field = np.where(valid, a, np.nan)
    for offset in np.linspace(-window, window, 2 * steps + 1):
        samples = map_coordinates(
            field,
            [ix - offset * nz / dx, iz + offset * nx / dz],
            order=1,
            mode="constant",
            cval=np.nan,
        )
        ok = np.isfinite(samples)
        samples[~ok] = 0
        total += samples
        power += samples * samples
        count += ok
    numerator = blur(np.where(count >= 2, total * total, 0))
    denominator = blur(np.where(count >= 2, count * power, 0))
    semblance = np.divide(
        numerator, denominator, out=np.zeros_like(power), where=denominator > 0
    ).clip(0, 1)
    pad = a.shape[1] // 2
    envelope = (
        abs(
            hilbert(np.pad(a, ((0, 0), (pad, pad)), mode="reflect"), axis=1)[
                :, pad : pad + a.shape[1]
            ]
        )
        * peak
    )
    return planarity, semblance, envelope, nx, nz


def pick_cips(
    image: xr.DataArray,
    *,
    along: Any,
    across: Any,
    window: Any = None,
    max_points: int | None = None,
    min_score: float = 0.05,
    mask: xr.DataArray | None = None,
) -> CIPSelection:
    """Pick sparse common-image points from a real 2D zero-shift migration.

    Following Yang and Sava (2015), section 2.1 (doi:10.1111/1365-2478.12204),
    rank the product of planarity, structure-oriented semblance and the depth
    envelope. Each accepted point excludes the interior of an ellipse aligned
    to its local structure. Equal scores are resolved by depth index, then x
    index. Coordinates retain the original units and order of the image axes.

    Args:
        image: Signed, real migration on regular x and z coordinates. Select
            the zero offsets first. NaNs are ineligible for picking.
        along: Tangential exclusion radius. Length inputs may be Pint quantities
            or numbers in metres.
        across: Reflector-normal exclusion radius.
        window: Tangential half-width for semblance. The tensor and semblance
            use Gaussian smoothing of half this width. Defaults to half the
            smaller radius, at least one sample on each axis.
        max_points: Optional positive upper bound on the number of picks.
        min_score: Minimum priority relative to the maximum eligible value.
            Only strictly positive priorities are picked.
        mask: Optional boolean DataArray on exactly the same grid. False
            entries exclude centers without muting neighbors in the image.

    Returns:
        A selection with paired midpoint coordinates and diagnostic maps.
        Zero eligible samples produce an empty selection.
    """
    if not isinstance(image, xr.DataArray) or set(image.dims) != {"x", "z"}:
        raise ValueError("Use a zero-shift image with only x and z dimensions")
    if not {"x", "z"} <= set(image.coords) or any(
        image[d].dims != (d,) for d in ("x", "z")
    ):
        raise ValueError("Supply explicit x and z coordinates")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(
        image.dtype, np.complexfloating
    ):
        raise ValueError("Use a real numeric migration")
    if max_points is not None and (
        isinstance(max_points, bool)
        or not isinstance(max_points, Integral)
        or max_points <= 0
    ):
        raise ValueError("max_points must be a positive integer")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must lie between 0 and 1")
    dx, dz = (_spacing(image[d]) for d in ("x", "z"))
    along, across = _length(along, "along"), _length(across, "across")
    width = (
        max(abs(dx), abs(dz), min(along, across) / 2)
        if window is None
        else _length(window, "window")
    )
    a = np.asarray(image.transpose("x", "z").values, dtype=float)
    allowed = np.isfinite(a)
    if mask is not None:
        if (
            not isinstance(mask, xr.DataArray)
            or set(mask.dims) != set(image.dims)
            or mask.dtype != bool
            or not all(
                d in mask.coords and mask[d].equals(image[d]) for d in ("x", "z")
            )
        ):
            raise ValueError("mask must be boolean and have matching coordinates")
        allowed &= mask.transpose("x", "z").values
    pl, sem, env, nx, nz = _attributes(a, dx, dz, width)
    priority = np.where(allowed, pl * sem * env, 0.0)
    best = priority.max()
    eligible = (priority > 0) & (priority >= min_score * best)
    candidates = np.flatnonzero(eligible.T)
    order = np.argsort(-priority.T.ravel()[candidates], kind="stable")
    radius = max(along, across)
    rx, rz = (int(np.ceil(radius / abs(step))) for step in (dx, dz))
    selected = np.zeros_like(eligible)
    picks = []
    for flat in candidates[order]:
        j, i = divmod(int(flat), a.shape[0])
        if not eligible[i, j]:
            continue
        selected[i, j] = True
        picks.append((i, j))
        if len(picks) == max_points:
            break
        sx = slice(max(0, i - rx), min(a.shape[0], i + rx + 1))
        sz = slice(max(0, j - rz), min(a.shape[1], j + rz + 1))
        x, z = np.ogrid[sx, sz]
        x, z = (x - i) * dx, (z - j) * dz
        tangent = (-nz[i, j] * x + nx[i, j] * z) / along
        normal = (nx[i, j] * x + nz[i, j] * z) / across
        eligible[sx, sz] &= (tangent * tangent + normal * normal) >= 1 - 1.0e-12
    ids = np.asarray(picks, dtype=int).reshape(-1, 2)
    centers = {}
    for k, d in enumerate(("x", "z")):
        coord = image[d]
        centers[d] = xr.DataArray(
            coord.data[ids[:, k]], name=d, dims="cip", attrs=coord.attrs
        )
    maps = xr.Dataset(
        {
            name: (("x", "z"), values)
            for name, values in dict(
                planarity=pl,
                semblance=sem,
                envelope=env,
                priority=priority,
                normal_x=nx,
                normal_z=nz,
                selected=selected,
            ).items()
        },
        coords={"x": image.x, "z": image.z},
    ).transpose(*image.dims)
    return CIPSelection(centers, maps)
