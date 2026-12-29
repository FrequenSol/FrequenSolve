"""Sum survey objectives and pull their gradients into one physical model."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from frequensolve.model.property import canonical_property_name
from frequensolve.simulation.jobs._gravity import material_dependencies

from ._steady_problem import StationLinearization
from .controls import ControlSpace, ControlState, GridParameters, _unit_factor
from .misfit import Misfit
from .problem import ImagingProblem, _Shared


def _selected_controls(controls, sim):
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


def _uses_property(physics, key):
    electromagnetic = key.startswith(
        ("conductivity", "permittivity", "permeability", "resistivity", "ip_")
    )
    if physics == "em":
        return electromagnetic
    if physics.startswith(("acoustic", "elastic", "coupled")):
        return not electromagnetic
    return True


def _material_union(models):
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


class JointImagingProblem(ImagingProblem):
    """Use one physical parameter space, with independent survey geometry and errors."""

    propagation_domain = "joint"

    def __init__(
        self,
        jobs,
        *,
        simulation=None,
        controls,
        observed,
        misfit=None,
        site=None,
        workdir=None,
        name="imaging",
        submit_options=None,
        cache_capacity=2,
    ):
        if not jobs or not all(isinstance(k, str) and k and "/" not in k for k in jobs):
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
        self._shared = _Shared(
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
        self._shared.forward = jobs
        self._shared.survey_inputs = dict(
            simulation=models, observed=observed, misfit=misfit
        )
        self._init_view()
        if self._shared.sauce_owned:
            raise ValueError(
                "Joint inversion requires material controls with a common resolved basis"
            )
        self.datasets = {}
        self._shared.survey_scales = {}
        for key, job in jobs.items():
            child = ImagingProblem.from_forward(
                job,
                simulation=None if simulation is None else simulation[key],
                controls=_selected_controls(controls, models[key]),
                observed=observed[key],
                misfit=None if misfit is None else misfit[key],
                site=site,
                workdir=Path(self.workdir) / key,
                name=f"{name}__{key}",
                submit_options=submit_options,
                cache_capacity=cache_capacity,
            )
            if getattr(child, "propagation_domain", "frequency") == "frequency":
                child._shared.joint_survey = True
            common = self.space.restrict(child.space.blocks)
            # Native wave jobs can bind a bare density in kg/m³ even when
            # the author's control space uses g/cm³. Transform the update
            # into each child's units and use the transpose on its covector.
            scales = {
                a.name: _unit_factor(a.value_units, b.value_units)
                for a, b in zip(common.resolved_blocks, child.space.resolved_blocks)
            }
            self._shared.survey_scales[key] = scales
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
            self.datasets[key] = child
        used = {
            block for child in self.datasets.values() for block in child.space.blocks
        }
        if used != set(self.space.blocks):
            raise ValueError(
                f"Unused joint controls: {sorted(set(self.space.blocks)-used)}"
            )

    def restrict(
        self, frequencies=None, active=None, *, datasets=None, band=None, **options
    ):
        names = tuple(self.datasets) if datasets is None else tuple(datasets)
        if not names or set(names) - self.datasets.keys():
            raise ValueError("Unknown or empty joint dataset selection")
        if frequencies and not isinstance(frequencies, Mapping):
            raise ValueError("Specify joint frequencies by survey name")
        bands = frequencies or {}
        if set(bands) - set(names):
            raise ValueError("Frequency selection refers to an inactive survey")
        view = super().restrict(active=active)
        view.datasets = {}
        for key in names:
            child = self.datasets[key]
            domain = getattr(child, "propagation_domain", "frequency")
            if domain != "frequency" and key in bands:
                raise ValueError(f"{key} does not solve frequencies")
            kwargs = dict(options)
            if domain == "time":
                kwargs["band"] = band
            elif domain == "frequency":
                kwargs["frequencies"] = bands.get(key)
            view.datasets[key] = child.restrict(**kwargs)
        return view

    def _children_at(self, state):
        for key, child in self.datasets.items():
            # Include inactive coefficients retained from earlier stages.
            yield key, child, ControlState(
                child.full_space,
                np.concatenate(
                    [
                        state.values[state.space.full_slices[name]]
                        * self._shared.survey_scales[key][name]
                        for name in child.full_space.blocks
                    ]
                ),
            )

    def forward(self, v=None):
        return {
            key: child.forward(point)
            for key, child, point in self._children_at(self._state_at(v))
        }

    def observed_vector(self):
        return {key: child.observed_vector() for key, child in self.datasets.items()}

    def residual(self, v=None):
        return {
            key: child.residual(point)
            for key, child, point in self._children_at(self._state_at(v))
        }

    def identity(self):
        return {
            "datasets": {key: child.identity() for key, child in self.datasets.items()},
            "active": self.space.blocks,
        }

    def linearize(self, v=None, *, gradient=True):
        state = self._state_at(v)
        point = state.vector(self.space)
        total = 0.0
        covector = np.zeros(self.space.full_size)
        jobs = {}
        predictions = {}
        for key, child, child_state in self._children_at(state):
            lin = child.linearize(child_state, gradient=gradient)
            total += lin.value
            if gradient:
                local = lin.gradient.space
                values = local.to_sauce_vector(lin.gradient)
                for block, sl in local.full_slices.items():
                    if block in self.space.blocks:
                        covector[self.space.full_slices[block]] += (
                            values[sl] * self._shared.survey_scales[key][block]
                        )
            jobs[key] = lin.job
            if isinstance(lin, StationLinearization):
                predictions[key] = lin.predicted
        g = self.space.from_sauce_vector(covector)._as_gradient() if gradient else None
        return StationLinearization(state, point, total, g, jobs, predictions)
