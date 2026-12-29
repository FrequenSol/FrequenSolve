"""Prepare gravity cells from physical model geometry and ordinary point probes."""

from __future__ import annotations

import copy

import numpy as np
import xarray as xr

from frequensolve.mesh._volume import combine
from frequensolve.model.layered.model import LayeredModel
from frequensolve.model.property import Property
from frequensolve.seismic.receivers import PointProbe
from frequensolve.simulation.physics import GravityComponents
from frequensolve.units import Q_, default_units

from ._gravity_mesh import integration

CHANNELS = GravityComponents.allowed_components()


def stations(sim):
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
            [c.field for c in probe.components]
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


def _points(**axes):
    coords = {axis: ("cell", np.ravel(x), {"units": "m"}) for axis, x in axes.items()}
    return xr.DataArray(
        np.zeros(np.size(next(iter(axes.values())))), dims="cell", coords=coords
    )


def material_dependencies(layer, roots):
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


def _density_sources(layer):
    for name in material_dependencies(layer, ["rho"]):
        yield layer.properties.get(name, layer.fields.get(name))


def _epochs(model):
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


def _snapshot(layer, t):
    if t is None:
        return layer
    frozen = copy.copy(layer)
    for field in ("properties", "fields"):
        src = getattr(layer, field)
        # PropertyMap owns its backing dictionary. Never mutate the authored series.
        target = type(src)(dict(src))
        for name in material_dependencies(layer, ["rho"]):
            if name in src:
                p = src[name]
                a = p._loaded_data()
                if a is not None and "time" in a.dims:
                    target[name] = Property(
                        a.isel(time=t, drop=True), units=p.units, system=p.system
                    )
        setattr(frozen, field, target)
    return frozen


def sampler(sim, model):
    # The layered sampler also evaluates fields on arbitrary physical coordinates.
    if isinstance(model, LayeredModel):
        result = copy.copy(model)
    else:
        from frequensolve.model.layered.sampling import LayeredSamplingMixin

        result = LayeredSamplingMixin()
        result.__dict__.update(vars(model))
    result._coordinate_systems = sim.coordinate_systems
    return result


def material(sim, model):
    """Return independent cells, epoch-by-cell densities in SI and optional days."""
    if "reservoir_frames" in model.extra:
        from frequensolve.simulation.reservoir import _frame_density

        return _frame_density(sim=sim, **model.extra["reservoir_frames"])
    if model.dimension != 3:
        raise ValueError("Gravity requires a 3D model")
    model = sampler(sim, model)
    times = _epochs(model)
    cells = []
    densities = []
    for layer, bounds, points in integration(sim, model):
        cells.append(bounds)
        frames = []
        for t in [None] if times is None else range(len(times)):
            values = model._materialize_subdomain_property(
                _snapshot(layer, t), "rho", points
            )
            units = values.attrs.get("units") or default_units("density")
            frames.append(Q_(values.values, units).to("kg/m^3").magnitude)
        densities.append(np.stack(frames))
    density = np.concatenate(densities, axis=1)
    if not np.isfinite(density).all():
        raise ValueError("Gravity requires finite density throughout the model")
    return combine(cells), density, times


def inputs(job):
    sim = job.effective_simulation
    xyz, fields, labels, groups = stations(sim)
    cells, density, times = material(sim, sim.model)
    if job.reference_model is not None:
        if times is not None:
            raise ValueError(
                "Use baseline for a time series, or reference_model for static gravity"
            )
        reference, background, epochs = material(sim, job.reference_model)
        if epochs is not None:
            raise ValueError("A fixed reference model must be static")
        if np.array_equal(cells, reference):
            density = density - background
        else:
            cells = combine([cells, reference])
            density = np.hstack([density, -background])
    geometry = "cells" if cells.shape[1] == 6 else "elements"
    arrays = {"stations": xyz, geometry: cells, "density": density}
    cfg = {"components": fields, "action": "forward"}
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
        arrays["initial"] = arrays.pop("density")[0]
        cfg.update(action="objective")
    return cfg, arrays
