"""Editable medium models built from property and surface presets."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from frequensolve.model.earth import EarthModel
from frequensolve.model.layered import LayeredModel
from frequensolve.units import Q_

from . import properties

__all__ = ["folded_layers", "marmousi", "prem"]

prem = EarthModel.prem


def _metadata(name: str, vp: xr.DataArray) -> dict[str, str]:
    metadata = {"name": name, "revision": "1"}
    if "preset" in vp.attrs and "revision" in vp.attrs:
        metadata.update(
            vp_source=str(vp.attrs["preset"]), vp_revision=str(vp.attrs["revision"])
        )
    return metadata


def _velocity(
    vp: xr.DataArray, width: float, depth: float, top: float = 0.0
) -> xr.DataArray:
    """Validate a user field and keep its native sampling and physical units."""
    if not isinstance(vp, xr.DataArray) or set(vp.dims) != {"z", "x"}:
        raise ValueError("vp must be a DataArray with x and z dimensions")
    for dim, lower, upper in (("x", 0.0, width), ("z", top, depth)):
        if dim not in vp.coords or not vp[dim].attrs.get("units"):
            raise ValueError(f"vp requires {dim} coordinates with length units")
        coords = Q_(vp[dim].values, vp[dim].attrs["units"])
        if not coords.check("[length]"):
            raise ValueError(f"vp {dim} coordinates must have length units")
        axis = np.asarray(coords.to("km").magnitude, dtype=float)
        if axis.size < 2 or not np.isfinite(axis).all():
            raise ValueError(f"vp requires at least two finite {dim} coordinates")
        if axis[-1] < axis[0]:
            vp = vp.isel({dim: slice(None, None, -1)})
            axis = axis[::-1]
        if not (np.diff(axis) > 0).all():
            raise ValueError(f"vp {dim} coordinates must be strictly monotonic")
        if axis[0] > lower + 1e-10 or axis[-1] < upper - 1e-10:
            raise ValueError(f"vp must cover {dim} from {lower:g} to {upper:g} km")
    units = vp.attrs.get("units")
    if not units or not Q_(1, units).check("[length] / [time]"):
        raise ValueError("vp must have velocity units")
    if not np.isfinite(vp.values).all() or np.any(vp.values <= 0):
        raise ValueError("vp must contain finite positive velocities")
    return vp.transpose("z", "x").copy(deep=True)


def folded_layers(
    *, vp: xr.DataArray | None = None, name: str = "model"
) -> LayeredModel:
    """Build a 2D acoustic section with 100 m of water over faulted sediments.

    The model spans 2.4 km by 0.9 km. The water has speed 1.5 km/s and
    density 1 g/cm³. Sediment density is 2.1 g/cm³. Supply a velocity
    DataArray with physical units on the values and on the x and z axes
    to replace the default folded section. The water stays fixed.
    """
    velocity = (
        properties.folded_layers_vp() if vp is None else _velocity(vp, 2.4, 0.9, 0.1)
    )
    model = LayeredModel(name=name, dimension=2, x_limits=Q_([0.0, 2.4], "km"))
    model.add_surface(name="sea_surface", depth=Q_(0.0, "km"))
    model.add_layer(
        name="water", properties={"vp": Q_(1.5, "km/s"), "rho": Q_(1.0, "g/cm^3")}
    )
    model.add_surface(name="seabed", depth=Q_(0.1, "km"))
    model.add_layer(
        name="sediment", properties={"vp": velocity, "rho": Q_(2.1, "g/cm^3")}
    )
    model.add_surface(name="bottom", depth=Q_(0.9, "km"))
    model.extra["preset"] = _metadata("folded_layers", velocity)
    return model


def marmousi(
    *,
    vp: xr.DataArray | None = None,
    rho: Any = None,
    download: bool = False,
    name: str = "model",
) -> LayeredModel:
    """Build the 2D acoustic Marmousi model on its full 9.2 km by 3 km domain.

    Madagascar's velocity file has no density field. This constant-density
    acoustic example assumes 1000 kg/m³ unless you supply ``rho``. Pass
    ``download=True`` on first use or supply a velocity DataArray with units
    on its values and coordinates to bypass the file entirely.
    """
    velocity = (
        properties.marmousi_vp(download=download)
        if vp is None
        else _velocity(vp, 9.2, 3.0)
    )
    model = LayeredModel(name=name, dimension=2, x_limits=Q_([0.0, 9200.0], "m"))
    model.add_surface(name="top", depth=Q_(0.0, "m"))
    model.add_layer(
        name="marmousi",
        properties={
            "vp": velocity,
            "rho": Q_(1000.0, "kg/m^3") if rho is None else rho,
        },
    )
    model.add_surface(name="bottom", depth=Q_(3000.0, "m"))
    model.extra["preset"] = _metadata("marmousi", velocity)
    return model
