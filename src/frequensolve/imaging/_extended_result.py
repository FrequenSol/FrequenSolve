"""Encode native half-shift plans for Cartesian extended images."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import xarray as xr

from frequensolve.imaging.extended_image import HalfShifts, _index, _numbers, _step


def plan(
    axes: Mapping[str, xr.DataArray],
    midpoints: Mapping[str, Any],
    shifts: HalfShifts,
    weights: np.ndarray | None,
) -> dict[str, Any]:
    """Group spatial pairs and keep the shared time axis implicit for dense requests."""
    steps = {d: _step(_numbers(a, "m"), d) for d, a in axes.items()}
    spatial: list[int] = []
    times: list[float] = []
    counts: list[int] = []
    for coords, tau, _ in shifts._groups():
        spatial.extend(_index(coords.get(d, 0.0), dx, d) for d, dx in steps.items())
        if shifts._paired or not times:
            times.extend(tau.tolist())
        if shifts._paired:
            counts.append(len(tau))
    spec: dict[str, Any] = {"half_steps": spatial, "half_times": times}
    if counts:
        spec["counts"] = counts
    if midpoints:
        # Native Cartesian storage is x-fast. Enumerate only the requested midpoint window.
        ids = np.array([0], dtype=np.int64)
        for d, a in reversed(tuple(axes.items())):
            positions = np.searchsorted(a.values, midpoints.get(d, a.values))
            if isinstance(midpoints.get(d), xr.DataArray):
                ids = ids * a.size + positions
            else:
                ids = (ids[:, None] * a.size + positions).ravel()
        spec["midpoints"] = (ids + 1).tolist()
    if weights is not None:
        spec["weights"] = weights.tolist()
    return spec
