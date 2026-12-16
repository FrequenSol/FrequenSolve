"""Local 2D angle decomposition of time-shift or horizontal-offset image gathers."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from frequensolve.geometry.grids import _grid_tolerance
from frequensolve.imaging.extended_image import _numbers, _zero_rows

from ._image_axes import align_image, physical_lags


def _cut(image: xr.DataArray, axis: str) -> tuple[xr.DataArray, str]:
    """Extract an axis through the origin for dense products or sparse shift tuples."""
    name = "offset_" + axis
    if name not in image.coords or image.coords[name].ndim != 1:
        raise ValueError(f"Expected a vector coordinate {name}")
    dim = image.coords[name].dims[0]
    for key in list(image.coords):
        if not str(key).startswith("offset_") or key == name:
            continue
        coord = image.coords[key]
        if coord.ndim == 0 and coord.item() == 0:
            continue
        zero = _zero_rows(coord)
        if coord.dims == (dim,):
            image = image.isel({dim: zero})
        elif coord.dims == (key,) and zero.size == 1:
            image = image.isel({key: int(zero[0])}, drop=True)
        else:
            raise ValueError("Other half-shifts must include zero")
    if image.sizes[dim] < 2:
        raise ValueError("The requested cut needs at least two distinct shifts")
    return image, dim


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
) -> xr.DataArray:
    """Slant-stack a 2D extended image along its horizontal or time half-shift.

    Angles are reflection half-angles, in degrees by default. For axis="x"
    follow z+h*tan(angle). For axis="time" follow
    z-tau*v*sqrt(1+slope**2)/cos(angle), with local velocity in m/s
    and structural slope dz/dx (default zero). Time lags do not distinguish
    the two signs of angle. Depth increases downward. Supply the velocity
    and slope at the midpoint, on the output depth axis.

    Uses linear interpolation in depth and a discrete sum over the supplied
    shifts. Samples outside support are skipped. No amplitude or illumination
    correction is applied. See Sava and Fomel (2006), Time-shift imaging condition in seismic migration.
    """
    if axis not in ("x", "time"):
        raise ValueError("Choose axis='x' or axis='time'")
    if "z" not in image.coords or image.z.dims != ("z",) or np.iscomplexobj(image):
        raise ValueError("Provide a real image with an explicit z coordinate")
    image, dim = _cut(image, axis)
    z = _numbers(image.z, "m")
    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("Depth must increase")
    offset = (
        _numbers(image.offset_x, "m")
        if axis == "x"
        else physical_lags(image.offset_time)
    )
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
    base = image.isel({dim: 0}, drop=True)
    order = (*[d for d in base.dims if d != "z"], "z")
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
        scale = np.ones(base.shape)
        direction = np.tan(theta)
    traces = image.transpose(*order, dim).values.reshape(-1, len(z), len(offset))
    stacks = np.zeros((len(traces), len(z), theta.size))
    # Interpolation clamps to the endpoint inside a small rounding allowance.
    # Bound each end independently on nonuniform depth grids.
    lower = z[0] - _grid_tolerance(z, z[1] - z[0])
    upper = z[-1] + _grid_tolerance(z, z[-1] - z[-2])
    for panel, speeds, stack in zip(traces, scale.reshape(-1, len(z)), stacks):
        supported = np.zeros(stack.shape, dtype=bool)
        dz = speeds[:, None] * direction
        for h, trace in zip(offset, panel.T):
            query = z[:, None] + h * dz
            values = np.interp(query, z, trace)
            valid = (query >= lower) & (query <= upper) & np.isfinite(values)
            stack[valid] += values[valid]
            supported |= valid
        stack[~supported] = np.nan
    result = xr.DataArray(
        stacks.reshape(*base.shape, len(degrees)),
        dims=(*order, "angle"),
        coords={**base.coords, "angle": ("angle", degrees, {"units": "degree"})},
        name="angle_gather",
        attrs={"shift_axis": axis, "reduction": "sum"},
    )
    if "units" in image.attrs:
        result.attrs["units"] = image.attrs["units"]
    return result.transpose(*(d for d in image.dims if d != dim), "angle")
