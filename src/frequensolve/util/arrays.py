"""Construct ordinary xarray objects with units from Pint quantities."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from math import nan
from typing import Any

import xarray as xr

from frequensolve.units import is_quantity, unit_expression

__all__ = ["DataArray", "Dataset"]


def _unpack(value: Any, attrs: Mapping[Any, Any] | None) -> tuple[Any, dict[Any, Any]]:
    """Extract magnitudes and preserve the caller's other attributes."""
    metadata = dict(attrs or {})
    if metadata.get("units") is not None:
        value = value.to(metadata["units"])
    metadata["units"] = unit_expression(value.units) or "1"
    return value.magnitude, metadata


def _variable(name: Hashable, spec: Any) -> Any:
    """Handle a bare quantity or xarray's (dims, data[, attrs[, encoding]]) form."""
    if is_quantity(spec):
        data, attrs = _unpack(spec, None)
        variable = xr.as_variable(data, name=name, auto_convert=False)
        variable.attrs.update(attrs)
        return variable
    if isinstance(spec, tuple) and 2 <= len(spec) <= 4 and is_quantity(spec[1]):
        data, attrs = _unpack(spec[1], spec[2] if len(spec) >= 3 else None)
        return (spec[0], data, attrs, *spec[3:])
    return spec


def _variables(values: Any) -> Any:
    if not isinstance(values, Mapping) or isinstance(
        values, (xr.Coordinates, xr.Dataset)
    ):
        return values
    return {name: _variable(name, spec) for name, spec in values.items()}


def DataArray(
    data: Any = nan,
    coords: Any = None,
    dims: str | Iterable[Hashable] | None = None,
    name: Hashable | None = None,
    attrs: Mapping[Any, Any] | None = None,
) -> xr.DataArray:
    """Wrap ``xarray.DataArray`` to accept Pint quantities as data and coordinates.

    This thin wrapper returns a native ``xarray.DataArray``. Each quantity
    supplies numeric values and its own ``attrs["units"]``. An explicit unit
    attribute converts the corresponding quantity first.

    Example:
        >>> import frequensolve as fs
        >>> u = fs.ureg
        >>> depth = fs.DataArray([20, 25] * u.m, dims="x", coords={"x": [0, 1] * u.km})
    """
    if isinstance(coords, (list, tuple)):
        if dims is not None and not isinstance(dims, str):
            dims = tuple(dims)
        axes = (dims,) if isinstance(dims, str) else dims
        coords = [
            _variable(axes[i] if axes and i < len(axes) else f"dim_{i}", spec)
            for i, spec in enumerate(coords)
        ]
    else:
        coords = _variables(coords)
    if is_quantity(data):
        data, attrs = _unpack(data, attrs)
    return xr.DataArray(data, coords=coords, dims=dims, name=name, attrs=attrs)


def Dataset(
    data_vars: Mapping[Any, Any] | None = None,
    coords: Mapping[Any, Any] | None = None,
    attrs: Mapping[Any, Any] | None = None,
) -> xr.Dataset:
    """Wrap ``xarray.Dataset`` to accept Pint quantities as variables and coordinates.

    Use xarray's ``(dims, data)`` tuples to name each variable's dimensions.
    This thin wrapper returns a native ``xarray.Dataset`` with magnitudes and
    ``attrs["units"]`` on each variable or coordinate supplied as a quantity.

    Example:
        >>> import frequensolve as fs
        >>> u = fs.ureg
        >>> section = fs.Dataset(
        ...     {"vp": ("z", [1.5, 2.0] * u.km / u.s), "rho": ("z", [1000, 1900] * u.kg / u.m**3)},
        ...     coords={"z": [0, 50] * u.m},
        ... )
    """
    return xr.Dataset(
        data_vars=_variables(data_vars), coords=_variables(coords), attrs=attrs
    )
