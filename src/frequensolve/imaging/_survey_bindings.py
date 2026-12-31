"""Resolve named forward jobs on one physical material model."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from frequensolve.model.property import canonical_property_name
from frequensolve.simulation.jobs._gravity import material_dependencies

from .controls import ControlSpace, GridParameters, _unit_factor
from .joint import JointProblem
from .misfit import Misfit
from .problem import ImagingProblem, _Shared


def _selected_controls(controls: ControlSpace, sim: Any) -> ControlSpace:
    """Follow each physics' material dependencies, including named fields."""
    available = set()
    for layer in sim.model.subdomains:
        if sim.physics == "gravity":
            roots = ["rho"]
        else:
            roots = [
                key for key in layer.properties if _uses_property(sim.physics, key)
            ]
        for name in material_dependencies(layer, roots):
            available.add((name, layer.name))
            available.add((name, None))
    specs = {}
    for key, spec in controls.specs.items():
        if not hasattr(spec, "subdomain"):
            raise ValueError("Joint inversion requires material controls")
        props = spec.props if isinstance(spec, GridParameters) else [spec.prop]
        used = [
            p
            for p in props
            if (canonical_property_name(p), spec.subdomain) in available
        ]
        if len(used) == len(props):
            specs[key] = spec
        elif used:
            ids = spec.block_ids(key)
            for p in used:
                specs[ids[p]] = replace(spec, props=(p,), id=ids[p])
    if not specs:
        raise ValueError(f"No material control reaches the {sim.physics} observations")
    return ControlSpace(**specs)


def _uses_property(physics: str, key: str) -> bool:
    electromagnetic = key.startswith(
        ("conductivity", "permittivity", "permeability", "resistivity", "ip_")
    )
    if physics == "em":
        return electromagnetic
    if physics.startswith(("acoustic", "elastic", "coupled")):
        return not electromagnetic
    return True


def _material_union(models: Any) -> Any:
    """Collect properties of separate physics on shared named subdomains."""
    primary = copy.deepcopy(next(iter(models.values())))
    layers = {layer.name: layer for layer in primary.model.subdomains}
    for sim in models.values():
        for other in sim.model.subdomains:
            if other.name not in layers:
                raise ValueError(
                    "Shared controls require corresponding named subdomains"
                )
            layer = layers[other.name]
            for key in ("properties", "fields"):
                target = getattr(layer, key)
                for prop, value in getattr(other, key).items():
                    if prop not in target:
                        target[prop] = copy.deepcopy(value)
    return primary


def bind_surveys(
    jobs: Any,
    *,
    simulation: Any = None,
    controls: Any,
    observed: Any,
    misfit: Any = None,
    site: Any = None,
    workdir: Any = None,
    name: str = "imaging",
    submit_options: Any = None,
    cache_capacity: Any = 2,
) -> JointProblem:
    if not jobs or not all(
        isinstance(k, str)
        and k.strip()
        and k not in {".", ".."}
        and "/" not in k
        and "\\" not in k
        for k in jobs
    ):
        raise ValueError("Name each survey with a nonempty path segment")
    for option, label in (
        (observed, "observed"),
        (misfit, "misfit"),
        (simulation, "simulation"),
    ):
        if option is not None and (
            not isinstance(option, Mapping) or set(option) != set(jobs)
        ):
            raise ValueError(
                f"{label} must have the same dataset keys as the forward jobs"
            )
    if not isinstance(controls, ControlSpace):
        controls = ControlSpace(controls)
    models = (
        {key: job.effective_simulation for key, job in jobs.items()}
        if simulation is None
        else simulation
    )
    primary = _material_union(models)
    binding = _Shared(
        primary,
        controls=controls,
        observed=None,
        misfit=Misfit.l2(),
        frequencies=None,
        site=site,
        smoothing=None,
        workdir=workdir,
        name=name,
        min_support=None,
        submit_options=submit_options,
        cache_capacity=cache_capacity,
        time_domain=True,
        steady=True,
    )
    binding.forward = jobs
    binding.survey_inputs = dict(simulation=models, observed=observed, misfit=misfit)
    if binding.sauce_owned:
        raise ValueError(
            "Joint inversion requires material controls with a common resolved basis"
        )
    datasets = {}
    survey_scales = {}
    for key, job in jobs.items():
        child = ImagingProblem.from_forward(
            job,
            simulation=None if simulation is None else simulation[key],
            controls=_selected_controls(controls, models[key]),
            observed=observed[key],
            misfit=None if misfit is None else misfit[key],
            site=site,
            workdir=Path(binding.workdir) / key,
            name=f"{name}__{key}",
            submit_options=submit_options,
            cache_capacity=cache_capacity,
        )
        if getattr(child, "propagation_domain", "frequency") == "frequency":
            child._shared.joint_survey = True
        common = binding.space.restrict(child.space.blocks)
        # Native wave jobs can bind a bare density in kg/m³ even when
        # the author's control space uses g/cm³. Transform the update
        # into each child's units and use the transpose on its covector.
        scales = {
            a.name: _unit_factor(a.value_units, b.value_units)
            for a, b in zip(common.resolved_blocks, child.space.resolved_blocks)
        }
        survey_scales[key] = scales
        factor = np.concatenate(
            [np.full(common.sizes[n], scales[n]) for n in common.blocks]
        )
        if not common.equivalent(child.space) or not all(
            np.allclose(a * factor, b)
            for a, b in zip(common.bounds, child.space.bounds)
        ):
            raise ValueError(
                f"Incompatible material bases or bounds for survey {key!r}"
            )
        datasets[key] = child
    used = {block for child in datasets.values() for block in child.space.blocks}
    if used != set(binding.space.blocks):
        raise ValueError(
            f"Unused joint controls: {sorted(set(binding.space.blocks)-used)}"
        )

    return JointProblem(
        tuple((1.0, child) for child in datasets.values()),
        names=tuple(datasets),
        binding=binding,
        scales=survey_scales,
    )
