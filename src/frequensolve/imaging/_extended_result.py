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


def _mode_attributes(condition: str, dimension: int = 2) -> dict[str, str]:
    _, pair, metric, separation = condition.split(":")
    return dict(
        condition=condition,
        incident=pair[0].upper(),
        receiver=pair[1].upper(),
        metric={"dot": "velocity", "velocity": "kinetic"}.get(metric, metric),
        native_metric=metric,
        separation=separation,
        shear="SV+SH" if dimension == 3 else "SV",
        material_order="endpoint fields, interpolation, midpoint metric",
    )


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
    spatial: list[float] = []
    times: list[float] = []
    counts: list[int] = []
    for coords, tau, _ in shifts._groups():
        for d, dx in steps.items():
            h = coords.get(d, 0.0)
            try:
                spatial.append(_index(h, dx, d))
            except ValueError:
                spatial.append(h / dx)
        if shifts._paired or not times:
            times.extend(tau.tolist())
        if shifts._paired:
            counts.append(len(tau))
    spec: dict[str, Any] = {"half_times": times}
    if all(float(h).is_integer() for h in spatial):
        spec["half_steps"] = np.rint(spatial).astype(int).tolist()
    else:
        spec["linear_half_steps"] = spatial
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
    steps = spec.get("half_steps")
    if steps is None:
        values = np.asarray(spec["linear_half_steps"])
        steps = (np.sign(values) * np.ceil(np.abs(values))).astype(int).tolist()
    groups = len(steps) // len(axes)
    counts = spec.get("counts", [len(spec["half_times"])] * groups)
    layout = [
        *(len(a) for a in axes.values()),
        product_count,
        groups,
        *steps,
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


def open_image(
    job: ExtendedImageJob, site: Any, *, angles: bool = False, gradients: bool = False
) -> xr.Dataset:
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
        if "linear_half_steps" in spec or "extended/linear_half_steps" in h:
            if (
                "linear_half_steps" not in spec
                or "extended/linear_half_steps" not in h
                or not np.array_equal(
                    h["extended/linear_half_steps"][()], spec["linear_half_steps"]
                )
            ):
                raise ValueError(
                    "Committed extended image has different interpolation steps"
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
        projection: dict[str, Any] = {}
        if (
            transient
            and "images" in native.simulation_overrides["Solver"]["transient_rtm"]
        ):
            if (
                definition.get("images")
                != native.simulation_overrides["Solver"]["transient_rtm"]["images"]
            ):
                raise ValueError(
                    "Committed transient image has different imaging conditions"
                )
            if any(isinstance(c, str) and c.startswith("mode:") for c in products):
                projection["separation_method"] = "padded_cartesian"
        elif any(isinstance(c, str) and c.startswith("mode:") for c in products):
            if "extended/modal_gauge" not in h:
                raise ValueError("Missing Helmholtz projection gauge")
            penalty = float(np.asarray(h["extended/modal_gauge"][()]).item())
            if not np.isfinite(penalty) or penalty <= 0:
                raise ValueError("Invalid Helmholtz projection gauge")
            projection["gauge_penalty"] = penalty
        if gradients:
            request = (
                native.simulation_overrides["Solver"]["transient_rtm"]
                if transient
                else {}
            )
            if "image_weights" not in request:
                raise ValueError("Specify image_weights to request gradients")
            return _read_gradients(
                h,
                job.conditions,
                products,
                spatial,
                coords,
                shape,
                request["image_weights"],
            )
        if angles:
            if isinstance(native, TransientJob) or "angles_deg" not in native.extra.get(
                "extended_image", {}
            ):
                raise ValueError("Request angles when building the extended image job")
            angles_result = _read_angles(
                h,
                definition,
                native.extra["extended_image"],
                products,
                job.conditions,
                spatial,
                coords,
                shape,
            )
            angles_result.attrs.update(projection)
            return angles_result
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
                    _mode_attributes(c, len(axes))
                    if isinstance(c, str) and c.startswith("mode:")
                    else (
                        {"condition": c}
                        if isinstance(c, str)
                        else {"condition": c[0], "property": c[1]}
                    )
                ),
            )
            for k, c in job.conditions.items()
        },
        coords=coords,
        attrs={
            "backpropagate": job.backpropagate,
            **projection,
            "input": "observed" if job.has_observations else "synthetic",
            "domain": "time" if transient else "frequency",
            "shot_reduction": (
                "sum" if transient or getattr(native, "tomography", None) else "mean"
            ),
        },
    )


def _read_gradients(
    h: Any,
    conditions: Any,
    products: Any,
    spatial: Any,
    coords: Any,
    shape: Any,
    weights: Any,
) -> xr.Dataset:
    group = h["extended"]
    if not {"objective", "log_gradient", "image_weights"}.issubset(group):
        raise ValueError("Missing elastic image gradients in the committed result")
    if not np.array_equal(group["image_weights"][()], weights):
        raise ValueError("Committed gradients have different image weights")
    g = group["log_gradient"][()]
    j = group["objective"][()]
    if (
        g.shape != (len(products), int(np.prod(shape)), 2)
        or j.shape != (len(products),)
        or not np.isfinite(g).all()
        or not np.isfinite(j).all()
    ):
        raise ValueError("Invalid elastic image gradients")
    idx = [products.index(c) for c in conditions.values()]
    return xr.Dataset(
        data_vars={
            "objective": ("image", j[idx]),
            "gradient": (
                ("image", "property", *spatial),
                g[idx].transpose(0, 2, 1).reshape(len(idx), 2, *shape),
            ),
            "image_weights": (spatial, np.reshape(weights, shape)),
        },
        coords={
            "image": list(conditions),
            "property": ["vp", "vs"],
            **{d: coords[d] for d in spatial},
        },
        attrs={
            "parameterization": "log_speed",
            "objective_definition": "0.5 * sum(image_weights * image**2)",
            "spatial_pairing": "grid_sum",
        },
    )


def _read_angles(
    h: Any,
    definition: Any,
    spec: Any,
    products: Any,
    conditions: Any,
    spatial: Any,
    coords: Any,
    shape: Any,
) -> xr.Dataset:
    """Read packed native gathers without loading the extended image volume."""
    degrees = np.asarray(spec["angles_deg"])
    reduction = spec["angle_reduction"]
    if (
        definition.get("angle_reduction") != reduction
        or definition.get("angles_deg") != degrees.tolist()
        or not np.array_equal(h["angle/degrees"][()], degrees)
        or np.asarray(h["angle/reduction"][()]).item().decode().strip() != reduction
    ):
        raise ValueError("Committed angles or reduction differ from the request")
    layout = (len(products) * len(degrees), int(np.prod(shape)))
    if any(h["angle/" + k].shape != layout for k in ("values", "fold")):
        raise ValueError("Invalid angle profiles")
    values, fold = (
        h["angle/" + k][()].reshape(len(products), len(degrees), *shape)
        for k in ("values", "fold")
    )
    if (
        not np.issubdtype(fold.dtype, np.integer)
        or np.any(fold < 0)
        or not np.array_equal(fold == 0, np.isnan(values))
        or np.isinf(values).any()
    ):
        raise ValueError("Inconsistent angle support")
    axes = {d: coords[d] for d in spatial}
    axes["angle"] = ("angle", degrees, {"units": "degree"})
    dims = ("angle", *spatial)
    data: dict[str, Any] = {}
    if any(c.startswith("mode:") for c in products):
        if "angle/mode_speeds" not in h:
            raise ValueError("Missing midpoint P/S velocity map")
        speeds = h["angle/mode_speeds"][()]
        if (
            speeds.shape != (layout[1], 2)
            or not np.isfinite(speeds).all()
            or np.any(speeds < 0)
        ):
            raise ValueError("Invalid midpoint P/S velocity map")
        for k, c in enumerate(("p", "s")):
            axes["v" + c] = (spatial, speeds[:, k].reshape(shape), {"units": "m/s"})
    for key, c in conditions.items():
        i = products.index(c)
        attrs = {"condition": c, "coordinate": "apparent", "reduction": reduction}
        if c.startswith("mode:"):
            attrs.update(_mode_attributes(c), coordinate="incident")
            if np.any(fold[i][:, np.min(speeds, axis=1).reshape(shape) == 0]):
                raise ValueError("Live angle samples outside solid support")
        data[key] = (dims, values[i], attrs)
        data[key + "_fold"] = (dims, fold[i])
    return xr.Dataset(
        data, coords=axes, attrs={"reflector": "locally flat", "reduction": reduction}
    )
