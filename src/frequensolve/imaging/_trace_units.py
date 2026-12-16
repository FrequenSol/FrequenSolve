"""Convert recorded amplitudes at the boundary of a target acquisition."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import xarray as xr

from frequensolve.units import ureg

# Sauce's receiver output defaults (Units/defaults.sm.f90). The defaults
# for interpreting bare *model inputs* do not define receiver output units.
_OUTPUT = {
    "pressure": "Pa",
    "stress": "Pa",
    "velocity": "mm/s",
    "displacement": "km",
    "strain": "1",
    "strain_rate": "1/s",
}


def output_units(group: Any, simulation: Any) -> tuple[str, ...]:
    """Resolve the physical units in device output order."""
    config = getattr(getattr(simulation, "units", None), "units_extra", {})
    fields = config.get("fields", {})
    dimensions = {
        **config.get("dimensions", {}),
        **config.get("field_dimensions", {}),
        **fields.get("dimensions", {}),
    }
    units = []
    for c in group.device.output_components():
        name = str(c.field)
        kind = name.rsplit(":", 1)[-1].removesuffix("_all")
        dimension = "length" if kind == "displacement" else kind
        default = (
            ""
            if c.time_derivative
            else dimensions.get(dimension, _OUTPUT.get(kind, ""))
        )
        units.append(str(c.units or fields.get(name) or default))
    return tuple(units)


@lru_cache(maxsize=256)
def scale(recorded: str, target: str) -> float:
    """An unlabelled array retains the existing target-unit convention."""
    if not recorded or not target or recorded == target:
        return 1.0
    try:
        return float(ureg.Quantity(1, recorded).to(target).magnitude)
    except (ValueError, TypeError, LookupError, AttributeError) as error:
        raise ValueError(
            f"Incompatible receiver units {recorded!r} and {target!r}"
        ) from error


def convert_components(
    data: xr.DataArray, target: tuple[str, ...], fallback: tuple[str, ...] = ()
) -> xr.DataArray:
    """Scale labelled device channels before flattening or reordering them."""
    if not target:
        return data
    units = data.coords.get("units")
    raw = units.values if units is not None else data.attrs.get("units", "")
    recorded = np.broadcast_to(np.asarray(raw).reshape(-1), (len(target),))
    factors = [
        scale(str(unit or (fallback[i] if fallback else "")), desired)
        for i, (unit, desired) in enumerate(zip(recorded, target))
    ]
    if all(value == 1 for value in factors):
        return data
    dtype = np.result_type(data.dtype, np.float32)
    return data * xr.DataArray(np.asarray(factors, dtype=dtype), dims="component")
