"""Reconstruct real point-source pressure from independent cylindrical acoustic modes."""

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

__all__ = ["reconstruct_azimuthal_pressure"]


def reconstruct_azimuthal_pressure(modes: Mapping, delta_theta: Any = 0.0) -> Any:
    """Sum equally forced modes as P0 + 2 sum(Pm cos(m*delta_theta)).

    ``modes`` maps every integer order 0..M to an equally shaped real array,
    or to xarray DataArrays with identical dimensions and coordinates. Each
    simulation uses the same physical source strength at the same (r,z).
    ``delta_theta`` is the receiver angle minus source angle, either a scalar
    or a one-dimensional array: Pint angles, or bare numbers in the default
    angle (degrees unless the project or simulation in scope sets another).
    An angle array adds a leading angle axis (named ``azimuth`` for xarray,
    in radians). Existing sample/source axes are retained.

    Inputs must contain signed pressure, never magnitudes or energies. Apply
    source-specific angular offsets separately when sources have different
    azimuths. No temporal Fourier transform is performed.
    """
    if not isinstance(modes, Mapping) or not modes:
        raise ValueError(
            "modes must map consecutive integer orders 0..M to pressure arrays"
        )
    if any(isinstance(m, bool) or not isinstance(m, Integral) or m < 0 for m in modes):
        raise ValueError("Mode orders must be nonnegative integers")
    orders = sorted(modes)
    if orders != list(range(len(orders))):
        raise ValueError("Provide every angular mode from 0 through M")
    angles = _angles_in_radians(delta_theta)
    if not np.all(np.isfinite(angles)):
        raise ValueError("Angles must be finite")
    values = [modes[m] for m in orders]
    labeled = hasattr(values[0], "dims") and hasattr(values[0], "coords")
    if any((hasattr(v, "dims") and hasattr(v, "coords")) != labeled for v in values):
        raise ValueError("Do not mix labeled and unlabeled modal arrays")
    if labeled:
        import xarray as xr

        first = values[0]
        for value in values[1:]:
            if value.dims != first.dims or not value.coords.equals(first.coords):
                raise ValueError(
                    "Modal sample coordinates and dimensions must match exactly"
                )
        if "azimuth" in first.dims or "azimuth" in first.coords:
            raise ValueError(
                "Modal inputs must not already contain an azimuth coordinate"
            )
    arrays = [np.asarray(v) for v in values]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Modal pressure arrays must have matching shapes")
    if any(
        not np.issubdtype(a.dtype, np.number)
        or np.iscomplexobj(a)
        or not np.all(np.isfinite(a))
        for a in arrays
    ):
        raise ValueError("Modal pressure must contain finite real signed samples")
    weights = np.cos(angles[..., None] * np.asarray(orders))
    weights[..., 1:] *= 2.0
    result = np.tensordot(weights, np.stack(arrays), axes=([-1], [0]))
    if not labeled:
        return result
    dims = first.dims
    coords = dict(first.coords)
    if angles.ndim:
        dims = ("azimuth",) + dims
        coords["azimuth"] = angles
    output = xr.DataArray(
        result, dims=dims, coords=coords, name=first.name, attrs=first.attrs.copy()
    )
    output.attrs.update(
        azimuthal_mode_max=orders[-1], angular_reconstruction="point-source pressure"
    )
    if angles.ndim:
        output.coords["azimuth"].attrs.update(
            units="rad", long_name="receiver angle minus source angle"
        )
    else:
        output.attrs["delta_theta_radians"] = float(angles)
    return output


def _angles_in_radians(delta_theta: Any) -> np.ndarray:
    """Return a scalar or vector angle in radians; bare numbers use the default."""

    from frequensolve.units import _angle_in, is_quantity

    message = "delta_theta must be a real angle scalar or nonempty vector"
    if is_quantity(delta_theta):
        shape = np.shape(delta_theta.magnitude)
        items = [delta_theta] if not shape else list(delta_theta)
    elif isinstance(delta_theta, (list, tuple)) and any(
        is_quantity(item) for item in delta_theta
    ):
        # A list mixing quantities and bare numbers: one angle per item.
        if any(
            np.asarray(getattr(item, "magnitude", item)).ndim for item in delta_theta
        ):
            raise ValueError(message)
        shape, items = (len(delta_theta),), list(delta_theta)
    else:
        values = np.asarray(delta_theta)
        if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
            raise ValueError(message)
        shape = values.shape
        items = [values.item()] if not shape else values.reshape(-1).tolist()
    if len(shape) > 1 or 0 in shape:
        raise ValueError(message)
    try:
        radians = [_angle_in(item, "rad", "delta_theta") for item in items]
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    return np.asarray(radians if shape else radians[0], dtype=float)
