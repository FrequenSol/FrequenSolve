"""Encode the native half-shift plan and label finished Sauce images."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Mapping

import h5py
import numpy as np
import xarray as xr

from frequensolve.imaging.extended_image import HalfShifts, _index, _numbers, _step
from frequensolve.simulation.artifact_contract import (
    ArtifactRequest,
    load_operation_result,
)
from frequensolve.simulation.jobs.transient import TransientJob

if TYPE_CHECKING:
    from frequensolve.imaging.extended_job import ExtendedImageJob


Condition = str | tuple[str, str]


def ordered_products(conditions: Mapping[str, Condition]) -> list[Condition]:
    """Keep the solver and reader in the same order, independent of user aliases."""
    return sorted(
        set(conditions.values()),
        key=lambda c: (c, "") if isinstance(c, str) else c,
    )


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


def image_layout(
    axes: Mapping[str, xr.DataArray], spec: Mapping[str, Any], product_count: int
) -> tuple[list[int], list[int]]:
    """Common descriptor for the native image and its dual."""
    groups = len(spec["half_steps"]) // len(axes)
    counts = spec.get("counts", [len(spec["half_times"])] * groups)
    layout = [
        *(len(a) for a in axes.values()),
        product_count,
        groups,
        *spec["half_steps"],
        *counts,
        *spec.get("midpoints", ()),
    ]
    return layout, counts


def midpoint_layout(
    axes: Mapping[str, xr.DataArray], midpoints: Mapping[str, Any]
) -> tuple[tuple[str, ...], dict[str, Any], tuple[int, ...]]:
    """Return the labeled spatial dimensions of a window or a list of picks."""
    if any(isinstance(v, xr.DataArray) for v in midpoints.values()):
        coords: dict[str, Any] = {
            d: ("cip", v.values, axes[d].attrs) for d, v in midpoints.items()
        }
        first = next(iter(midpoints.values()))
        if "cip" in first.coords:
            coords["cip"] = first.coords["cip"]
        return ("cip",), coords, (len(next(iter(midpoints.values()))),)
    spatial = tuple(axes)[::-1]
    coords = {d: (d, midpoints.get(d, axes[d].values), axes[d].attrs) for d in spatial}
    return spatial, coords, tuple(len(coords[d][1]) for d in spatial)


def open_image(job: ExtendedImageJob, site: Any) -> xr.Dataset:
    """Read the sole committed image product. No task files or wavefields are inputs."""
    native = job.native_job
    transient = isinstance(native, TransientJob)
    operation = "transient" if transient else "pack"
    if site is not None and hasattr(site, "fetch_artifacts"):
        site.fetch_artifacts(
            native,
            requests=(ArtifactRequest(role="image", retention="durable"),),
            include_defaults=False,
            operations=(operation,),
        )
    result = load_operation_result(native._result_read_path, operation)
    if result is None or not result.successful:
        raise FileNotFoundError(
            f"Missing completed {operation} result for the extended image"
        )
    records = [r for r in result.artifacts if r.role == "image"]
    if not records:
        raise RuntimeError(
            f"No extended image in {operation}. Use a Sauce build with native extended imaging."
        )
    if len(records) != 1 or records[0].path.stat().st_size != records[0].bytes:
        raise ValueError(f"Expected one intact committed {operation} image")
    shifts = job.shifts
    axes = job.coords
    spec = plan(axes, job.midpoints, shifts, job.weights)
    products = ordered_products(job.conditions)
    layout, counts = image_layout(axes, spec, len(products))
    spatial, coords, shape = midpoint_layout(axes, job.midpoints)
    for axis, a in shifts.coords.items():
        d = str(axis)
        if d == "offset":
            coords[d] = a
            continue
        coords["offset_" + d] = (
            "offset" if shifts._paired else "offset_" + d,
            a.values,
            a.attrs,
        )
    trailing = (
        ("offset",) if shifts._paired else tuple("offset_" + d for d in shifts.dims)
    )
    with h5py.File(records[0].path, "r") as h:
        if "extended/values" not in h:
            raise RuntimeError(
                "This solver did not produce an extended image. Upgrade Sauce."
            )
        definition = json.loads(np.asarray(h["extended/definition"][()]).item())
        if (
            definition.get("grid") != job.grid.to_fs()
            or definition.get("backpropagate") != job.backpropagate
            or definition.get("contributions", "all") != job.contributions
        ):
            raise ValueError(
                "Committed extended image has different coordinates, contributions or receiver forcing"
            )
        values = h["extended/values"]
        if (
            values.shape != (len(products) * sum(counts), int(np.prod(shape)))
            or not np.array_equal(h["extended/layout"][()], layout)
            or not np.array_equal(h["extended/half_times"][()], spec["half_times"])
        ):
            raise ValueError(
                "Committed extended image does not match the requested grid or shifts"
            )
        if not isinstance(native, TransientJob):
            tomography = getattr(native, "tomography", None)
            expected = (
                tomography["images"]
                if tomography is not None
                else [spec.to_fs(name) for name, spec in native.images.items()]
            )
            if definition.get("images") != expected:
                raise ValueError(
                    "Committed extended image has different imaging conditions"
                )
            hz = h["extended/frequency"][()] + 1j * h["extended/laplace"][()]
            weights = spec.get("weights", np.ones(len(native.f_list)))
            if not np.array_equal(hz, native.f_list) or not np.array_equal(
                h["extended/weights"][()], weights
            ):
                raise ValueError(
                    "Committed extended image has different frequencies or weights"
                )
        # Columns are product-major, then spatial row, then time. Restore the authored order.
        arrays = values[()].reshape(len(products), sum(counts), -1).transpose(0, 2, 1)
    if shifts._paired:
        order = [i for _, _, indices in shifts._groups() for i in indices]
        if order != list(range(len(order))):
            arrays = arrays[:, :, np.argsort(order)]
        arrays = arrays.reshape(len(products), *shape, *shifts.shape)
    else:
        order_dims = sorted(
            range(len(shifts.dims)), key=lambda i: shifts.dims[i] == "time"
        )
        arrays = arrays.reshape(
            len(products), *shape, *(shifts.shape[i] for i in order_dims)
        )
        if "time" in shifts.dims:
            arrays = np.moveaxis(arrays, -1, 1 + len(shape) + shifts.dims.index("time"))
    return xr.Dataset(
        {
            k: (
                (*spatial, *trailing),
                arrays[products.index(c)],
                (
                    {"condition": c}
                    if isinstance(c, str)
                    else {"condition": c[0], "property": c[1]}
                ),
            )
            for k, c in job.conditions.items()
        },
        coords=coords,
        attrs={
            "backpropagate": job.backpropagate,
            "input": "observed" if job.has_observations else "synthetic",
            "domain": "time" if transient else "frequency",
            "shot_reduction": (
                "sum" if transient or getattr(native, "tomography", None) else "mean"
            ),
        },
    )
