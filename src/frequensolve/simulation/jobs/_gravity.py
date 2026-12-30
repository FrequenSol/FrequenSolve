"""Serialize gravity point probes, observations and material snapshots."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import xarray as xr

from frequensolve.model.property import Property
from frequensolve.seismic.receivers import PointProbe
from frequensolve.simulation.physics import GravityComponents
from frequensolve.units import Q_, default_units

CHANNELS = GravityComponents.allowed_components()


def stations(sim: Any) -> tuple[Any, ...]:
    """Preserve group order and physical axes. Stations may be exterior."""
    points, groups = [], []
    fields = labels = None
    acq = sim.acquisition
    if (
        sim.BCs
        or acq.source_geometry is not None
        or acq.boundary_loadings
        or any(k in acq.extra for k in ("impedance_sources", "equivalent_sources"))
    ):
        raise ValueError(
            "Free-space gravity uses density alone. Remove sources and boundary conditions."
        )
    for group in acq.receiver_groups:
        probe = group.device
        if not isinstance(probe, PointProbe) or not probe.components:
            raise ValueError("Gravity receivers require a nonempty PointProbe")
        if (
            group.motion
            or group.domain is not None
            or probe.transfer
            or probe.sampling_interval is not None
        ):
            raise ValueError(
                "Gravity needs stationary point probes without trace or domain settings"
            )
        for c in probe.components:
            if (
                c.direction is not None
                or c.time_derivative
                or c.weight is not None
                or c.transfer
                or c.expression
                or c.units
            ):
                raise ValueError(
                    "Use direct Cartesian gravity components without trace settings"
                )
        requested = GravityComponents.check_components(
            [str(c.field) for c in probe.components]
        )
        names = [c.name for c in probe.components]
        if len(set(requested)) != len(requested) or set(names) & {
            "station",
            "group",
            "x",
            "y",
            "z",
            "time",
        }:
            raise ValueError(
                "Specify unique gravity components with non-coordinate labels"
            )
        if fields is not None and (requested != fields or names != labels):
            raise ValueError(
                "All gravity groups must have matching point probe components"
            )
        fields, labels = requested, names
        coords = group.coordinates
        if getattr(coords, "system", None) not in (None, "global"):
            raise ValueError("Use global Cartesian gravity stations")
        xyz = np.asarray(coords.get(), dtype=float)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or not xyz.size
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Expected finite xyz station coordinates")
        units = getattr(coords, "units", None) or getattr(
            getattr(coords, "grid", None), "units", None
        )
        if not isinstance(units, (list, tuple)):
            units = [units] * 3
        scale = [
            Q_(1, unit or default_units("length")).to("m").magnitude for unit in units
        ]
        points.append(xyz * scale)
        groups.extend([group.name] * len(xyz))
    if not points:
        raise ValueError("Gravity requires at least one station")
    return np.concatenate(points), fields, labels, groups


def material_dependencies(layer: Any, roots: Any) -> set[str]:
    """Collect properties and auxiliary fields by following expression operands."""
    pending = list(roots)
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen or key not in layer.properties:
            continue
        seen.add(key)
        expression = layer.properties[key].expression
        if expression is not None:
            pending.extend(expression.depends_on())
            seen.update(expression.field_names())
    return seen


def _density_sources(layer: Any) -> Any:
    for name in material_dependencies(layer, ["rho"]):
        yield layer.properties.get(name, layer.fields.get(name))


def _epochs(model: Any) -> Any:
    times = None
    for layer in model.subdomains:
        for prop in _density_sources(layer):
            a = prop._loaded_data()
            if not isinstance(a, xr.DataArray) or "time" not in a.dims:
                continue
            t = a.coords["time"]
            values = (
                Q_(
                    np.asarray(t, dtype=float),
                    t.attrs.get("units") or default_units("time"),
                )
                .to("day")
                .magnitude
            )
            if times is not None and not np.array_equal(times, values):
                raise ValueError("Time-dependent properties must share the same epochs")
            times = values
    if times is not None and (
        len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Supply at least two strictly increasing finite epochs")
    return times


def _snapshot(layer: Any, t: Any) -> Any:
    if t is None:
        return layer
    frozen = copy.deepcopy(layer)
    for field in ("properties", "fields"):
        src = getattr(layer, field)
        # PropertyMap owns its backing dictionary. Never mutate the authored series.
        target = getattr(frozen, field)
        for name in material_dependencies(layer, ["rho"]):
            if name in src:
                p = src[name]
                a = p._loaded_data()
                if a is not None and "time" in a.dims:
                    target[name] = Property(
                        a.isel(time=t, drop=True), units=p.units, system=p.system
                    )
    return frozen


def inputs(job: Any, ctx: Any = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Stage observations and epoch models. Sauce owns the volume mesh and field evaluation."""
    sim = job.effective_simulation
    xyz, fields, _, _ = stations(sim)
    model = sim.model
    arrays = {"stations": xyz}
    cfg = {"components": fields, "action": "forward"}
    times = _epochs(model)
    if "reservoir_frames" in model.extra:
        from frequensolve.simulation.reservoir import _frame_density

        times, frames = _frame_density(
            **model.extra["reservoir_frames"], ctx=ctx, arrays=arrays
        )
        cfg["models"] = frames
    elif times is not None:
        cfg["models"] = []
        for i in range(len(times)):
            frame = copy.deepcopy(model)
            for layer in frame.subdomains:
                snapshot = _snapshot(layer, i)
                layer.properties = snapshot.properties
                layer.fields = snapshot.fields
            cfg["models"].append(frame.to_fs(ctx.child(f"epoch_{i}") if ctx else None))
    if job.reference_model is not None and _epochs(job.reference_model) is not None:
        raise ValueError("A fixed reference model must be static")
    if times is not None:
        if job.baseline is None or job.baseline >= len(times):
            raise ValueError(
                "Choose a valid zero-based baseline for gravity monitoring"
            )
        cfg.update(action="time_lapse", baseline=job.baseline)
        arrays["times"] = times
    elif job.baseline is not None:
        raise ValueError("baseline requires time-dependent density or reservoir frames")
    if job._objective is not None:
        if times is not None:
            raise ValueError("Density inversion requires static gravity data")
        arrays.update(job._objective)
        cfg.update(action="objective")
    return cfg, arrays
