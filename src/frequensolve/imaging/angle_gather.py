"""Local 2D angle decomposition of time-shift or horizontal-offset image gathers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import xarray as xr
from scipy.sparse import csr_matrix

from frequensolve.geometry.grids import _grid_tolerance
from frequensolve.imaging.extended_image import _numbers, _zero_rows

from ._image_axes import align_image, physical_lags

_TILE_ELEMENTS = 131072


def _cut(
    image: xr.DataArray, axis: str
) -> tuple[xr.DataArray, str, dict[str, int], slice | np.ndarray]:
    """Select the axial cut and retain its embedding for the transpose."""
    name = "offset_" + axis
    if name not in image.coords or image.coords[name].ndim != 1:
        raise ValueError(f"Expected a vector coordinate {name}")
    dim = str(image.coords[name].dims[0])
    if dim == "z":
        raise ValueError("Shifts must be independent of depth")
    keep = np.ones(image.sizes[dim], dtype=bool)
    fixed = {}
    for key in image.coords:
        if not str(key).startswith("offset_") or key == name:
            continue
        coord = image.coords[key]
        if coord.ndim == 0 and coord.item() == 0:
            continue
        zero = _zero_rows(coord)
        if coord.dims == (dim,):
            mask = np.zeros_like(keep)
            mask[zero] = True
            keep &= mask
        elif coord.dims == (key,) and zero.size == 1:
            fixed[str(key)] = int(zero[0])
        else:
            raise ValueError("Other half-shifts must include zero")
    selected = image.isel(fixed, drop=True)
    rows = slice(None) if keep.all() else np.flatnonzero(keep)
    if np.unique(selected.coords[name].values[rows]).size < 2:
        raise ValueError("The requested cut needs at least two distinct shifts")
    return selected, dim, fixed, rows


def _profile(value: Any, base: xr.DataArray, unit: str) -> np.ndarray:
    """Allow scalars or profiles on matching midpoint and depth coordinates."""
    if isinstance(value, xr.DataArray):
        if not set(value.dims) <= set(base.dims):
            raise ValueError("Select the velocity or slope at the image midpoints")
        dims = tuple(map(str, base.dims))
        value = align_image(value, dims, base.coords)
        shape = tuple(value.sizes.get(d, 1) for d in dims)
        return np.broadcast_to(_numbers(value, unit).reshape(shape), base.shape)
    return np.broadcast_to(_numbers(value, unit), base.shape)


def angle_gather(
    image: xr.DataArray,
    *,
    axis: str,
    angles: Any,
    velocity: Any = None,
    slope: Any = None,
    reduction: str = "sum",
    include_fold: bool = False,
) -> xr.DataArray:
    """Slant-stack a 2D extended image along its horizontal or time half-shift.

    Angles are reflection half-angles, in degrees by default. For axis="x"
    follow z+h*tan(angle). For axis="time" follow
    z-tau*v*sqrt(1+slope**2)/cos(angle), with local velocity in m/s
    and structural slope dz/dx (default zero). Time lags do not distinguish
    the two signs of angle. Depth increases downward. Supply the velocity
    and slope at the midpoint, on the output depth axis.

    Uses linear interpolation in depth. Skip out-of-range or missing
    contributions. The default is a discrete sum. With reduction="mean",
    divide by the number of supported shifts at each output sample.
    include_fold returns these counts as a coordinate. Both reductions
    report NaN at zero fold. No illumination correction is applied.
    See Sava and Fomel (2006), Time-shift imaging condition in seismic migration.
    """
    return _transform(
        image, axis, angles, velocity, slope, reduction, include_fold, None
    )


def angle_gather_adjoint(
    dual: xr.DataArray,
    image: xr.DataArray,
    *,
    axis: str,
    velocity: Any = None,
    slope: Any = None,
    reduction: str = "sum",
) -> xr.DataArray:
    """Transpose the angle stack for fixed geometry and a fixed finite-sample mask.

    The primal image defines the shift layout, coordinates and support.
    Supply the same axis, profiles and reduction as in angle_gather.
    The dual's angle coordinate defines the requested angles. Zero-fold
    samples, muted (NaN) duals and samples outside the selected cut have
    zero contribution. The pairing is an unweighted sum, with no implicit
    offset, angle or depth quadrature.
    """
    if "angle" not in dual.coords or dual.angle.dims != ("angle",):
        raise ValueError("The dual requires a labelled angle axis")
    if (
        dual.attrs.get("reduction", reduction) != reduction
        or dual.attrs.get("shift_axis", axis) != axis
    ):
        raise ValueError(
            "Dual axis or reduction does not match the requested transform"
        )
    return _transform(image, axis, dual.angle, velocity, slope, reduction, False, dual)


def _blocks(base: xr.DataArray, width: int) -> Iterator[dict[str, int | slice]]:
    """Read bounded slabs without loading a full survey from an array store."""
    other = tuple(str(d) for d in base.dims[:-1])
    if not other:
        yield {}
        return
    n = max(1, _TILE_ELEMENTS // (base.sizes["z"] * width))
    for index in np.ndindex(base.shape[:-2]):
        for i in range(0, base.shape[-2], n):
            yield {**dict(zip(other[:-1], index)), other[-1]: slice(i, i + n)}


def _indices(
    z: np.ndarray, q: np.ndarray, lower: float, upper: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inside = (q >= lower) & (q <= upper)
    q = np.clip(q, z[0], z[-1])
    i = np.minimum(np.searchsorted(z, q, side="right") - 1, len(z) - 2)
    w = (q - z[i]) / (z[i + 1] - z[i])
    # Do not inspect a missing neighbour with zero interpolation weight.
    return i + (w == 1), i + (w != 0), w, inside


# The reusable plan is shared by every midpoint. Larger geometries stream
# individual offsets instead, without allocating a depth x angle x shift cube.
_MAX_PLAN_ENTRIES = 1 << 20


@dataclass(frozen=True)
class _OffsetPlan:
    matrix: csr_matrix
    support: np.ndarray

    @classmethod
    def build(
        cls,
        z: np.ndarray,
        offset: np.ndarray,
        direction: np.ndarray,
        lower: float,
        upper: float,
    ) -> _OffsetPlan:
        nz, na, nh = len(z), len(direction), len(offset)
        q = z[:, None, None] + direction[None, :, None] * offset
        i, j, w, inside = _indices(z, q, lower, upper)
        cols = np.arange(nh)
        indices = np.empty((*q.shape, 2), dtype=np.int32)
        indices[..., 0] = i * nh + cols
        indices[..., 1] = j * nh + cols
        values = np.empty(indices.shape)
        values[..., 0] = inside * (1 - w)
        values[..., 1] = inside * w
        start = np.arange(nz * na + 1, dtype=np.int32) * (2 * nh)
        matrix = csr_matrix(
            (values.ravel(), indices.ravel(), start), shape=(nz * na, nz * nh)
        )
        matrix.eliminate_zeros()
        return cls(matrix, inside.reshape(-1, nh))

    def apply(
        self, panel: np.ndarray, mean: bool, dual: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        n, nz, nh = panel.shape
        valid = np.isfinite(panel)
        live = valid[:, 0, :]
        if not np.all(valid == live[:, None, :]):
            # Depth-dependent holes require testing both donors per sample.
            return None
        if live.all():
            fold = np.broadcast_to(
                self.support.sum(axis=1, dtype=np.int32), (n, self.matrix.shape[0])
            )
        else:
            fold = np.einsum("hk,pk->ph", self.support, live, dtype=np.int32)
        if dual is None:
            fields = np.where(valid, panel, 0.0).reshape(n, -1)
            image = (self.matrix @ fields.T).T
            if mean:
                np.divide(image, fold, out=image, where=fold > 0)
            image[fold == 0] = np.nan
            return image.reshape(n, nz, -1), fold.reshape(n, nz, -1)
        d = np.where(np.isnan(dual), 0.0, dual).reshape(n, -1)
        if mean:
            np.divide(d, fold, out=d, where=fold > 0)
        gradient = (self.matrix.T @ d.T).T.reshape(n, nz, nh)
        return np.where(valid, gradient, 0.0), None


def _contributions(
    panel: np.ndarray,
    z: np.ndarray,
    offset: np.ndarray,
    scale: np.ndarray | None,
    direction: np.ndarray,
    lower: float,
    upper: float,
) -> Iterator[
    tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    """Yield gather/interpolation indices. Identical support in both directions."""
    pitches = direction if scale is None else scale[..., None] * direction
    n, nz, _ = panel.shape
    origin = np.arange(n)[:, None, None] * nz
    for k, h in enumerate(offset):
        q = z[:, None] + h * pitches
        i, j, w, inside = _indices(z, q, lower, upper)
        left = origin + i
        right = origin + j
        trace = panel[:, :, k].reshape(-1)
        a, b = trace[left], trace[right]
        valid = inside & np.isfinite(a) & np.isfinite(b)
        yield k, left, right, w, a, b, valid


def _stack(
    panel: np.ndarray,
    z: np.ndarray,
    offset: np.ndarray,
    scale: np.ndarray | None,
    direction: np.ndarray,
    lower: float,
    upper: float,
    mean: bool,
    dual: np.ndarray | None,
    plan: _OffsetPlan | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply the pull or scatter on one panel block, with optional fold scaling."""
    if dual is not None and np.isinf(dual).any():
        raise ValueError("Infinite angle-domain dual")
    if plan is not None:
        fast = plan.apply(panel, mean, dual)
        if fast is not None:
            return fast
    shape = (*panel.shape[:2], len(direction))

    def rows() -> Iterator[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ]:
        return _contributions(panel, z, offset, scale, direction, lower, upper)

    if dual is None:
        stack = np.zeros(shape)
        fold = np.zeros(shape, dtype=np.int32)
        for _, _, _, w, a, b, valid in rows():
            stack += np.where(valid, (1 - w) * a + w * b, 0.0)
            fold += valid
        stack[fold == 0] = np.nan
        if mean:
            np.divide(stack, fold, out=stack, where=fold > 0)
        return stack, fold

    value = np.where(np.isnan(dual), 0.0, dual)
    if mean:
        # Recompute fold rather than storing a depth x shift x angle mask.
        fold = np.zeros(shape, dtype=np.int32)
        for *_, valid in rows():
            fold += valid
        np.divide(value, fold, out=value, where=fold > 0)
    result = np.empty(panel.shape)
    size = panel.shape[0] * panel.shape[1]
    for k, left, right, w, _, _, valid in rows():
        d = np.where(valid, value, 0.0)
        part = np.bincount(left.ravel(), weights=((1 - w) * d).ravel(), minlength=size)
        part += np.bincount(right.ravel(), weights=(w * d).ravel(), minlength=size)
        result[:, :, k] = part.reshape(panel.shape[:2])
    return result, None


def _transform(
    image: xr.DataArray,
    axis: str,
    angles: Any,
    velocity: Any,
    slope: Any,
    reduction: str,
    include_fold: bool,
    dual: xr.DataArray | None,
) -> xr.DataArray:
    if image.attrs.get("incident") != image.attrs.get("receiver"):
        raise ValueError(
            "Converted waves require native angle stacking with job.images.angles()"
        )
    if reduction not in ("sum", "mean"):
        raise ValueError("Choose reduction='sum' or 'mean'")
    if axis not in ("x", "time"):
        raise ValueError("Choose axis='x' or axis='time'")
    if (
        "z" not in image.coords
        or image.z.dims != ("z",)
        or image.dtype.kind not in "iuf"
        or "angle" in image.coords
        or "angle" in image.dims
    ):
        raise ValueError("Provide a real image with an explicit z coordinate")
    selected, dim, fixed, rows = _cut(image, axis)
    z = _numbers(image.z, "m")
    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("Depth must increase")
    offset = (
        _numbers(selected.offset_x, "m")
        if axis == "x"
        else physical_lags(selected.offset_time)
    )
    offset = offset[rows]
    degrees = np.atleast_1d(_numbers(angles, "degree"))
    if (
        degrees.ndim != 1
        or np.any(abs(degrees) >= 90)
        or len(np.unique(degrees)) != degrees.size
    ):
        raise ValueError(
            "Use distinct reflection angles strictly inside (-90,90) degrees"
        )
    theta = np.deg2rad(degrees)
    base = selected.isel({dim: 0}, drop=True)
    order = (*[str(d) for d in base.dims if d != "z"], "z")
    base = base.transpose(*order)
    if axis == "time":
        if velocity is None or np.any(degrees < 0):
            raise ValueError("Time shifts require velocity and nonnegative angles")
        v = _profile(velocity, base, "m/s")
        if np.any(v <= 0):
            raise ValueError("Velocity must be positive")
        scale = -v * np.hypot(1.0, _profile(0 if slope is None else slope, base, ""))
        direction = 1 / np.cos(theta)
    else:
        if velocity is not None or slope is not None:
            raise ValueError("Velocity and slope apply only to time shifts")
        scale = None
        direction = np.tan(theta)
    lower = z[0] - _grid_tolerance(z, z[1] - z[0])
    upper = z[-1] + _grid_tolerance(z, z[-1] - z[-2])
    fields = selected.transpose(*order, dim)
    if dual is None:
        output = np.empty((*base.shape, len(degrees)))
        folds = np.empty(output.shape, dtype=np.int32) if include_fold else None
    else:
        expected = (*order, "angle")
        if (
            set(dual.dims) != set(expected)
            or dual.dtype.kind not in "iuf"
            or any(dual.sizes[d] != base.sizes[d] for d in order)
        ):
            raise ValueError("Dual must have the angle image shape and real values")
        dual = align_image(dual, expected, base.coords)
        full = np.zeros(image.shape)
        output = (
            xr.DataArray(full, dims=image.dims).isel(fixed).transpose(*order, dim).data
        )
        folds = None

    plan = None
    if (
        axis == "x"
        and base.size >= 8 * len(z)
        and len(z) * len(degrees) * len(offset) <= _MAX_PLAN_ENTRIES
    ):
        plan = _OffsetPlan.build(z, offset, direction, lower, upper)
    for block in _blocks(base, max(len(offset), len(direction))):
        # Apply sparse row selection after the slab selection, before materialization.
        section = fields.isel(block).isel({dim: rows})
        panel = np.asarray(section.values, dtype=float).reshape(-1, len(z), len(offset))
        if np.isinf(panel).any():
            raise ValueError("Infinite extended image sample")
        key = tuple(block.values())
        speed = None if scale is None else scale[key].reshape(-1, len(z))
        d = (
            None
            if dual is None
            else np.asarray(dual.isel(block).values, dtype=float).reshape(
                -1, len(z), len(degrees)
            )
        )
        values, fold = _stack(
            panel,
            z,
            offset,
            speed,
            direction,
            lower,
            upper,
            reduction == "mean",
            d,
            plan,
        )
        if dual is None:
            output[key] = values.reshape(output[key].shape)
            if folds is not None:
                assert fold is not None
                folds[key] = fold.reshape(folds[key].shape)
        else:
            view = output[key]
            view[..., rows] = values.reshape(*view.shape[:-1], len(offset))
    if dual is not None:
        return xr.DataArray(
            full, dims=image.dims, coords=image.coords, name="angle_gather_adjoint"
        )
    result = xr.DataArray(
        output,
        dims=(*order, "angle"),
        coords={**base.coords, "angle": ("angle", degrees, {"units": "degree"})},
        name="angle_gather",
        attrs={"shift_axis": axis, "reduction": reduction},
    )
    if "units" in image.attrs:
        result.attrs["units"] = image.attrs["units"]
    if folds is not None:
        result.coords["fold"] = (result.dims, folds)
    return result.transpose(*(d for d in selected.dims if d != dim), "angle")
