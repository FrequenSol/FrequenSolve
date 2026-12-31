"""Interpolation of spatial material fields on labelled xarray coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import Any

import numpy as np
import xarray as xr

_METHODS = ("linear", "bezier", "floor", "ceiling", "nearest")
_Rule = str | dict[str, str]
_Term = tuple[xr.Variable, xr.Variable | None]


def validate(value: Any, data: xr.DataArray | None = None) -> _Rule:
    """Validate the public spelling and, when available, the coordinate axes."""

    def method(name: Any) -> str:
        if not isinstance(name, str) or name not in _METHODS:
            raise ValueError(f"Unknown interpolation {name!r}. Choose from {_METHODS}")
        return name

    result: _Rule
    if isinstance(value, Mapping):
        result = {axis: method(name) for axis, name in value.items()}
        for axis in result:
            if axis == "time":
                raise ValueError("Time interpolation is always linear")
            if not isinstance(axis, str) or (
                data is not None and axis not in data.dims
            ):
                raise ValueError(f"Unknown interpolation axis {axis!r}")
    else:
        result = method(value)
    if data is not None:
        for dim in data.dims:
            x = np.asarray(data[dim], dtype=float)
            dx = np.diff(x)
            if (
                not x.size
                or not np.isfinite(x).all()
                or not (np.all(dx > 0) or np.all(dx < 0))
            ):
                raise ValueError(
                    f"Coordinate {dim!r} must be finite and strictly monotonic"
                )
    return result


def _stencil(x: np.ndarray, q: xr.Variable, method: str) -> tuple[_Term, ...]:
    """Indices and weights on an ascending axis. Hold both endpoints."""
    if not np.isfinite(q.values).all():
        raise ValueError("Interpolation coordinates must be finite")
    v = np.clip(q.values, x[0], x[-1])

    def term(index: Any, weight: Any = None) -> _Term:
        return xr.Variable(q.dims, index), (
            None if weight is None else xr.Variable(q.dims, weight)
        )

    if method == "floor" or len(x) == 1:
        return (term(np.searchsorted(x, v, side="right") - 1),)
    if method == "ceiling":
        return (term(np.searchsorted(x, v)),)

    i = np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)
    j = i + 1
    if method == "nearest":
        return (term(np.where(v <= 0.5 * (x[i] + x[j]), i, j)),)

    h = x[j] - x[i]
    t = (v - x[i]) / h
    if method == "linear":
        return term(i, 1 - t), term(j, t)

    # Match the solver's cubic Hermite slopes on irregularly spaced samples.
    left, right = np.maximum(i - 1, 0), np.minimum(j + 1, len(x) - 1)
    a = t * (1 - t) ** 2 * h / (x[j] - x[left])
    b = -(t**2) * (1 - t) * h / (x[right] - x[i])
    c = t**2 * (3 - 2 * t)
    return term(left, -a), term(i, 1 - c - b), term(j, c + a), term(right, b)


def sample(data: xr.DataArray, coords: Mapping[str, xr.DataArray]) -> xr.DataArray:
    """Evaluate the tensor product, retaining paired points and independent grid axes."""
    mode = validate(data.attrs["interpolation"], data)
    axes = {}
    for dim, query in coords.items():
        x = np.asarray(data[dim], dtype=float)
        if x[-1] < x[0]:
            data = data.isel({dim: slice(None, None, -1)})
            x = x[::-1]
        method = mode if isinstance(mode, str) else mode.get(dim, "linear")
        axes[dim] = _stencil(x, query.variable, "linear" if dim == "time" else method)

    # Gather just the corners at the requested positions, even on large 3D grids.
    result = None
    for corner in product(*axes.values()):
        indices, weights = zip(*corner)
        values = data.variable.isel(dict(zip(axes, indices)))
        for weight in weights:
            if weight is not None:
                values = values * weight
        result = values if result is None else result + values
    return xr.DataArray(result, coords=coords, name=data.name, attrs=data.attrs)
