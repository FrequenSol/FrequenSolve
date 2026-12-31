"""Coordinate alignment shared by image objectives and angle decomposition."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import xarray as xr

from .extended_image import _numbers


def physical_lags(coord: xr.DataArray, default: str = "receiver_later") -> np.ndarray:
    """Return signed receiver-later half times in seconds."""
    sign = coord.attrs.get("sign_convention", default)
    if sign not in ("source_later", "receiver_later"):
        raise ValueError(f"Unknown time shift convention {sign!r}")
    tau = _numbers(coord, "s")
    return -tau if sign == "source_later" else tau


def _labels(coord: xr.DataArray, name: str, target: xr.DataArray) -> np.ndarray:
    if name == "offset_time":
        return physical_lags(
            coord, target.attrs.get("sign_convention", "receiver_later")
        )
    if name in {"x", "y", "z", "midpoint"} or name.startswith("offset_"):
        return _numbers(coord, "m")
    return np.asarray(coord)


def align_image(
    value: xr.DataArray, dims: tuple[str, ...], coords: Mapping[Any, Any]
) -> xr.DataArray:
    """Match complete coordinate rows, retaining occurrence order for repeated picks."""
    from .controls import _coordinate_order

    if not set(value.dims) <= set(dims):
        raise ValueError(
            f"Expected image dimensions drawn from {dims}, got {value.dims}"
        )
    for dim in value.dims:
        columns = []
        for key, target in coords.items():
            if target.dims != (dim,) or key not in value.coords:
                continue
            actual = value.coords[key]
            if actual.dims != (dim,):
                raise ValueError(f"Expected {key} along {dim}")
            columns.append(
                (_labels(actual, str(key), target), _labels(target, str(key), target))
            )
        if not columns or all(np.array_equal(x, y) for x, y in columns):
            continue
        # Compare distinct labels once. Repeated components are normal in
        # paired picks and cuts. Stable sorting preserves duplicate rows.
        codes = []
        for x, y in columns:
            a, ix = np.unique(x, return_inverse=True)
            b, iy = np.unique(y, return_inverse=True)
            _coordinate_order(a, b, str(dim))
            codes.append((ix, iy))
        src, dst = (np.lexsort(tuple(c[i] for c in codes)) for i in (0, 1))
        if any(not np.array_equal(ix[src], iy[dst]) for ix, iy in codes):
            raise ValueError(f"Incompatible coordinate rows for {dim}")
        order = np.empty_like(src)
        order[dst] = src
        value = value.isel({dim: order})
    return value.transpose(*(d for d in dims if d in value.dims))
