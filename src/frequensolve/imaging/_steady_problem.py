"""Stationary observations in the same control coordinates as wave inversions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
import xarray as xr

from frequensolve.model.parameterization import ParameterizedProperty
from frequensolve.simulation.jobs import _gravity
from frequensolve.simulation.jobs.steady import SteadyJob
from frequensolve.units import (
    Q_,
    is_quantity,
    using_unit_defaults,
)

from ._artifacts import (
    ControlRegistryManifest,
    ControlStateFile,
    ControlVectorFile,
    unqualified_block_name,
)
from .controls import ControlVector
from .jobs import _check_material_controls
from .misfit import Misfit
from .problem import ImagingProblem, _control_file, _Shared, _vector_from_file


@dataclass
class StationLinearization:
    state: Any
    point: ControlVector
    value: float
    gradient: ControlVector
    job: Any
    predicted: Any

    @property
    def space(self) -> Any:
        return self.point.space


def _observations(
    sim: Any, data: Any, misfit: Any, uncertainty: Any = None
) -> dict[str, Any]:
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
    channels = []
    uncertainties = []
    for label, field in zip(labels, fields):
        if label not in data or data[label].dims != ("station",):
            raise ValueError(f"Missing station values for {label}")
        values = data[label]
        if values.attrs.get("field", field) != field:
            raise ValueError(f"Field mismatch for {label}")
        unit, si = ("mGal", "m/s**2") if len(field) == 2 else ("Eotvos", "1/s**2")
        channels.append(
            Q_(values.values, values.attrs.get("units", unit)).to(si).magnitude
        )
        scale = uncertainty[label] if isinstance(uncertainty, Mapping) else uncertainty
        if isinstance(scale, xr.DataArray):
            if scale.dims != ("station",) or not scale.get_index("station").equals(
                data.get_index("station")
            ):
                raise ValueError("Uncertainty station order differs from observations")
            scale = Q_(scale.values, scale.attrs.get("units", unit))
        if not is_quantity(scale):
            scale = Q_(scale, unit)
        uncertainties.append(np.broadcast_to(scale.to(si).magnitude, len(xyz)))
    obs = np.column_stack(channels).ravel()
    errors = np.column_stack(uncertainties).ravel()
    if (
        not np.isfinite(obs).all()
        or not np.isfinite(errors).all()
        or np.any(errors <= 0)
    ):
        raise ValueError(
            "Require finite observations and positive finite uncertainties"
        )
    return {"observed": obs, "uncertainty": errors}


class SteadyImagingProblem(ImagingProblem):
    propagation_domain = "steady"

    def __init__(
        self,
        forward: SteadyJob,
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
    ) -> None:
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
        _check_material_controls(
            self.simulation, {unqualified_block_name(k) for k in self.space.blocks}
        )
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

    def observed_vector(self) -> Any:
        source = self.observed_data._source.job
        return source.results if isinstance(source, SteadyJob) else source

    def _discover_registry(self) -> None:
        self.linearize()

    def _job(self, name: str, state: Any, *, discover: bool = False) -> SteadyJob:
        import hashlib

        job = SteadyJob(
            name, self.simulation, reference_model=self._shared.forward.reference_model
        )
        controls = {
            "active": [unqualified_block_name(k) for k in self._shared.space.blocks],
            "gradient": "gradient.h5",
        }
        if discover:
            controls.update(state_output="baseline.h5", manifest="registry.json")
        elif state is not None:
            key = hashlib.sha256(state.values.tobytes()).hexdigest()[:16]
            path = self.backend.staging_dir(key) / "current.h5"
            _control_file(self._shared.space, state.values).write(path)
            controls["current"] = str(path)
        job._controls = controls
        return job

    def forward(self, v: Any = None) -> Any:
        job = self._job("forward", self._state_at(v))
        self.backend.run(job)
        return job.results

    def residual(self, v: Any = None) -> Any:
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

    def identity(self) -> dict[str, Any]:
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
            **super().identity(),
            "reference": job.reference_model.to_fs() if job.reference_model else None,
            "config": config,
            "inputs": _digest(arrays),
            "active": self.space.blocks,
        }

    def linearize(
        self,
        v: Any = None,
        *,
        gradient: bool = True,
        receiver_diagonal: Any = None,
        receiver_blocks: Any = None,
        background: bool = False,
        reference: Any = None,
    ) -> Any:
        if (
            receiver_diagonal is not None
            or receiver_blocks is not None
            or background
            or reference is not None
        ):
            raise ValueError(
                "Wavefield and receiver preconditioner options require a wave survey"
            )
        shared = self._shared
        state = self._linearization_point(v)
        discover = shared.baseline is None and shared.sauce_owned
        job = self._job("objective", state, discover=discover)
        with using_unit_defaults(self.simulation.unit_defaults()):
            job._objective = _observations(
                self.simulation,
                self.observed_vector(),
                self.misfit,
                self.observed_data.uncertainty,
            )
            job.save()
            key = (job.fingerprint(), self.space.blocks)
            previous = getattr(self, "_last_station", None)
            if previous is not None and key == previous[0]:
                return previous[1]
            self.backend.run(job)
            if discover:
                shared.adopt_baseline(
                    ControlStateFile.read(job._artifact("control_state")),
                    ControlRegistryManifest.load(job._artifact("control_registry")),
                )
                state = shared.authored
                assert state is not None
            with h5py.File(job.result_hdf5_file, "r") as h:
                value = float(h["history"][0, 0])
            artifact = ControlVectorFile.read(
                job._artifact("control_gradient"), native=True
            )
            covector = _vector_from_file(artifact, self.space)._as_gradient()
            if state is None:
                raise RuntimeError(
                    "Station discovery did not return a baseline control state"
                )
            result = StationLinearization(
                state, state.vector(self.space), value, covector, job, job.results
            )
            self._last_station = (key, result)
            return result
