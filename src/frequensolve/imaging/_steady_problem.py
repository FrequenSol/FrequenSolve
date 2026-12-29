"""Stationary observations in the same control coordinates as wave inversions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
import xarray as xr

from frequensolve.model.parameterization import ParameterizedProperty
from frequensolve.model.representation import (
    ControlRepresentation,
    TensorControlRepresentation,
)
from frequensolve.simulation.jobs import _gravity
from frequensolve.simulation.jobs.steady import SteadyJob
from frequensolve.units import (
    Q_,
    default_units,
    is_quantity,
    simulation_unit_defaults,
    using_unit_defaults,
)

from .controls import ControlVector, _model_coefficient_factor
from .misfit import Misfit
from .problem import ImagingProblem, _Shared


@dataclass
class StationLinearization:
    state: Any
    point: ControlVector
    value: float
    gradient: ControlVector
    job: Any
    predicted: Any

    @property
    def space(self):
        return self.point.space


def _observations(sim, data, misfit, uncertainty=None):
    xyz, fields, labels, groups = _gravity.stations(sim)
    norm = misfit.normalization
    if (
        misfit.explicit_terms is not None
        or misfit.weights
        or misfit.preprocess
        or misfit.group_preprocess
        or misfit.include_default_preprocess
        or getattr(misfit.projection, "kind", None) != "identity"
        or misfit.loss.kind != "l2"
        or misfit.comparison.kind != "waveform"
        or misfit.windows is not None
        or norm.kind != "explicit"
        or norm.reduction != "sum"
    ):
        raise ValueError("Gravity requires Misfit.l2 with fixed noise scales")
    if not isinstance(data, xr.Dataset) or data.sizes.get("station") != len(xyz):
        raise ValueError("Provide a gravity job or a station-indexed xarray dataset")
    for key, axis in zip("xyz", xyz.T):
        if key in data.coords:
            coord = data[key]
            metres = Q_(coord.values, coord.attrs.get("units", "m")).to("m").magnitude
            if not np.allclose(metres, axis, rtol=1.0e-10, atol=1.0e-7):
                raise ValueError(
                    "Observed station coordinates or order do not match the survey"
                )
    if "group" in data.coords and not np.array_equal(data.group.values, groups):
        raise ValueError("Observed groups differ from the survey")
    if uncertainty is not None and (
        misfit.noise_std is not None or norm.components is not None or norm.value != 1.0
    ):
        raise ValueError("Specify observation uncertainty or a misfit scale, once")
    if uncertainty is None:
        uncertainty = norm.value if norm.components is None else norm.components
    if isinstance(uncertainty, Mapping) and set(uncertainty) != set(labels):
        raise ValueError("Uncertainty must cover exactly the probe channels")
    obs = []
    errors = []
    for label, field in zip(labels, fields):
        if label not in data or data[label].dims != ("station",):
            raise ValueError(f"Missing station values for {label}")
        values = data[label]
        if values.attrs.get("field", field) != field:
            raise ValueError(f"Field mismatch for {label}")
        unit, si = ("mGal", "m/s**2") if len(field) == 2 else ("Eotvos", "1/s**2")
        obs.append(Q_(values.values, values.attrs.get("units", unit)).to(si).magnitude)
        scale = uncertainty[label] if isinstance(uncertainty, Mapping) else uncertainty
        if isinstance(scale, xr.DataArray):
            if scale.dims != ("station",) or not scale.get_index("station").equals(
                data.get_index("station")
            ):
                raise ValueError("Uncertainty station order differs from observations")
            scale = Q_(scale.values, scale.attrs.get("units", unit))
        if not is_quantity(scale):
            scale = Q_(scale, unit)
        errors.append(np.broadcast_to(scale.to(si).magnitude, len(xyz)))
    obs = np.column_stack(obs).ravel()
    errors = np.column_stack(errors).ravel()
    if (
        not np.isfinite(obs).all()
        or not np.isfinite(errors).all()
        or np.any(errors <= 0)
    ):
        raise ValueError(
            "Require finite observations and positive finite uncertainties"
        )
    return {"observed": obs, "uncertainty": errors}


def _density_partials(model, layer, points):
    # Each material expression acts pointwise. Perturb the sampled independent
    # values together to obtain its diagonal derivative in two evaluations.
    properties = {}
    fields = {}
    density = model._materialize_subdomain_property(
        layer, "rho", points, cache=properties, field_cache=fields
    )
    scale = (
        Q_(1, density.attrs.get("units") or default_units("density"))
        .to("kg/m^3")
        .magnitude
    )
    for catalog, samples, key in (
        (layer.properties, properties, "cache"),
        (layer.fields, fields, "field_cache"),
    ):
        for name, array in samples.items():
            prop = catalog[name]
            if not isinstance(prop, ParameterizedProperty):
                continue
            if name == "rho" and catalog is layer.properties:
                yield name, prop, array.values, scale
                continue
            step = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(array.values))

            def evaluate(delta):
                value = array.copy(data=array.values + delta)
                return model._materialize_subdomain_property(
                    layer, "rho", points, **{key: {name: value}}
                ).values

            yield name, prop, array.values, scale * (
                evaluate(step) - evaluate(-step)
            ) / (2 * step)


def _density_gradient(sim, space, covector):
    """Pull the cell covector back through the actual interpolation and transform."""
    model = _gravity.sampler(sim, sim.model)
    gradient = np.zeros(space.full_size)
    offset = 0
    for layer, bounds, points in _gravity.integration(sim, model):
        grad = covector[offset : offset + len(bounds)]
        offset += len(bounds)
        for name, prop, m, scale in _density_partials(model, layer, points):
            if "model." + prop.id not in space.blocks:
                continue
            sl = space.full_slices["model." + prop.id]
            coords = points
            system = prop.control.coordinate_system
            if system != "global":
                coords = model._coordinate_system_samples(
                    model._coordinate_system(system), points
                )
            if prop.control.kind == "volume_nodes":
                op = points.attrs["_volume_basis"]
            else:
                op = _sampling_operator(prop, coords)
            scale *= _model_coefficient_factor(
                name, prop.reference, prop.transform, simulation_unit_defaults(sim)
            )
            derivative = {
                "identity": 1.0,
                "log": m,
                "inverse": -m * m,
                "logit": m * (1.0 - m),
            }[prop.transform]
            gradient[sl] += op.T @ (grad * scale * derivative)
    return space.from_sauce_vector(gradient)._as_gradient()


def _sampling_operator(prop, coords):
    rep = (
        TensorControlRepresentation
        if hasattr(prop.control, "axes")
        else ControlRepresentation
    )(prop.control)
    return rep.sampling_operator(prop.evaluation_context(coords))


class SteadyImagingProblem(ImagingProblem):
    propagation_domain = "steady"

    def __init__(
        self,
        forward,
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
        if forward.baseline is not None:
            raise ValueError("Use static observations for a density inversion")
        self._shared = _Shared(
            forward.effective_simulation if simulation is None else simulation,
            controls=controls,
            observed=observed,
            misfit=misfit or Misfit.l2(),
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
        self._shared.forward = forward
        self._shared.survey_inputs = dict(
            simulation=self._shared.source_simulation, observed=observed, misfit=misfit
        )
        self._init_view()
        if self.observed_data.domain != "steady":
            raise TypeError("Expected gravity observations")
        supported = {
            "model." + p.id
            for layer in self.simulation.model.subdomains
            for key in _gravity.material_dependencies(layer, ["rho"])
            if isinstance(
                (p := layer.properties.get(key, layer.fields.get(key))),
                ParameterizedProperty,
            )
        }
        if set(self.space.blocks) - supported:
            raise ValueError(
                "Stationary gravity requires density controls in the sampled layers"
            )

    def observed_vector(self):
        source = self.observed_data._source.job
        return source.results if isinstance(source, SteadyJob) else source

    def forward(self, v=None):
        job = SteadyJob(
            "forward",
            self.simulation_at(v),
            reference_model=self._shared.forward.reference_model,
        )
        self.site.run(job, check=True, **self._shared.submit_options)
        return job.results

    def residual(self, v=None):
        prediction = self.forward(v)
        with using_unit_defaults(self.simulation.unit_defaults()):
            data = _observations(
                self.simulation,
                self.observed_vector(),
                self.misfit,
                self.observed_data.uncertainty,
            )
        observed = data["observed"].reshape(-1, len(prediction.data_vars))
        result = prediction.copy(deep=True)
        for i, key in enumerate(prediction.data_vars):
            result[key].values[:] -= observed[:, i] * (
                1.0e5 if prediction[key].attrs["units"] == "mGal" else 1.0e9
            )
        return result

    def identity(self):
        from frequensolve.simulation.jobs.steady import _digest

        with using_unit_defaults(self.simulation.unit_defaults()):
            job = SteadyJob(
                "objective",
                self.simulation,
                reference_model=self._shared.forward.reference_model,
            )
            job._objective = _observations(
                self.simulation,
                self.observed_vector(),
                self.misfit,
                self.observed_data.uncertainty,
            )
            config, arrays = _gravity.inputs(job)
        return {
            "config": config,
            "inputs": _digest(arrays),
            "active": self.space.blocks,
        }

    def linearize(self, v=None, *, gradient=True):
        state = self._state_at(v)
        point = state.vector(self.space)
        sim = self.simulation_at(state)
        template = self._shared.forward
        data = self.observed_vector()
        job = SteadyJob("objective", sim, reference_model=template.reference_model)
        with using_unit_defaults(sim.unit_defaults()):
            job._objective = _observations(
                sim, data, self.misfit, self.observed_data.uncertainty
            )
            job.save()
            key = (job.fingerprint(), self.space.blocks, state.values.tobytes())
            previous = getattr(self, "_last_station", None)
            if previous is not None and key == previous[0]:
                return previous[1]
            self.site.run(job, check=True, **self._shared.submit_options)
            with h5py.File(job.result_hdf5_file, "r") as h:
                value = float(h["history"][0, 0])
                covector = _density_gradient(sim, self.space, h["gradient"][()].ravel())
            result = StationLinearization(
                state, point, value, covector, job, job.results
            )
            self._last_station = (key, result)
            return result


def _axis_quadrature(axis, order):
    """Exact integration of products of basis derivatives on each knot span."""
    from scipy.sparse import diags

    from frequensolve.model.representation import EvaluationContext

    left, right = np.unique(axis.knots)[:-1], np.unique(axis.knots)[1:]
    node, weight = np.polynomial.legendre.leggauss(axis.degree + 1)
    half = (right - left)[:, None] / 2
    positions = (left[:, None] + half * (node + 1)).ravel()
    context = EvaluationContext(
        {axis.axis: positions}, coordinate_system=axis.coordinate_system
    )
    scale = Q_(1, axis.control.units or default_units("length")).to("km").magnitude
    root = diags(np.sqrt((half * weight * scale).ravel()))
    return [
        root @ axis.sampling_operator(context, derivative_order=k) / scale**k
        for k in (0, order)
    ]


def stationary_tikhonov(spec, space):
    """Use the actual control basis for stationary and shared model penalties."""
    from scipy.sparse import block_diag, kron, vstack

    from .regularization import Quadratic

    if not space.support.all():
        raise ValueError("Stationary Tikhonov requires full control support")
    pieces = []
    for block in space.resolved_blocks:
        c = block.control
        if c.kind == "volume_nodes":
            from frequensolve.mesh._volume import gradient_matrix

            if spec.order != 1:
                raise ValueError(
                    "Linear material elements require first-order Tikhonov regularization"
                )
            pieces.append(gradient_matrix(c))
            continue
        axes = (
            TensorControlRepresentation(c).axes_1d
            if hasattr(c, "axes")
            else [ControlRepresentation(c)]
        )
        rules = [_axis_quadrature(a, spec.order) for a in axes]
        derivatives = []
        for i in range(len(axes)):
            matrix = rules[0][int(i == 0)]
            for j, rule in enumerate(rules[1:], start=1):
                matrix = kron(rule[int(i == j)], matrix, format="csr")
            derivatives.append(matrix)
        pieces.append(vstack(derivatives))
    return Quadratic(
        block_diag(pieces, format="csr"), weight=spec.alpha, reference=spec.reference
    )
