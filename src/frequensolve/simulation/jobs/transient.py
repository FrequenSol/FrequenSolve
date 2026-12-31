"""Direct physical-time wave propagation through Sauce's transient workflow."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, cast

import h5py
import numpy as np

from frequensolve.model.attenuation import _normalize_model
from frequensolve.simulation._transient_compat import _LegacyTransientJobAPI
from frequensolve.simulation.artifact_contract import (
    TaskResult,
    load_operation_result,
    operation_result_path,
    task_result_path,
)
from frequensolve.simulation.discretization import _imported_method
from frequensolve.simulation.jobs.artifacts import RunMetadata
from frequensolve.simulation.jobs.base import BaseJob, _in_simulation_units
from frequensolve.simulation.jobs.forward import _simulation_length_units
from frequensolve.simulation.jobs.run_state import SkipPolicy, TaskRunPlan
from frequensolve.simulation.jobs.serialization import _control_settings_fs
from frequensolve.simulation.outputs import JobOutputs, Output
from frequensolve.simulation.overrides import reference_overrides
from frequensolve.simulation.source_motion import SourceMotion
from frequensolve.simulation.time import (
    _CHECKPOINT_METHOD_IDS,
    _EXPLICIT_SCHEMES,
    CheckpointSchedule,
    TimeFunction,
    TimeIntegration,
    TimeOutput,
    _aligned_timestep,
    _count,
    _fields,
    _grid_integer,
    _number,
    _path,
    _schedule_quanta,
)
from frequensolve.units import (
    _known,
    contract_quantity,
    contract_value,
    contract_values,
)
from frequensolve.util.class_registry import register_class

if TYPE_CHECKING:
    from frequensolve.seismic.sources import PointSource, SourceGeometry
    from frequensolve.simulation.simulation import SeismicSimulation

__all__ = ["TransientJob"]
# Sauce's explicit checkpoint container (Drivers/Time/explicit.f90) and the
# TransientStateContainer format version recorded in its /layout.
_EXPLICIT_STATE_FILE = "explicit_state.h5"
_EXPLICIT_STATE_VERSION = 1
_DEFAULT_OUTPUTS = object()
#: ``Regularization`` keys of the ``--smooth`` callback that a transient job rejects.
_REGULARIZATION_CALLBACK_KEYS = frozenset(
    {"operation", "inputs", "outputs", "result", "tau", "metric", "lower", "upper"}
)
#: Input files of a transient ``Regularization``.
_REGULARIZATION_INPUTS = ("model", "context", "reference")


def _spectra_only(output: Output) -> bool:
    return "frequencies_hz" in output.extra and output.extra.get("spectra_only", True)


def _control_window(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one fixed interval on the shared or receiver-specific clock."""
    window = _fields(request, {"start", "end", "taper", "receiver_ids"}, "time window")
    taper = _number(window.get("taper", 0), "time window taper")
    start: float | np.ndarray
    end: float | np.ndarray
    if "receiver_ids" in window:
        ids = window["receiver_ids"]
        if not isinstance(ids, (tuple, list, np.ndarray)) or np.ndim(ids) != 1:
            raise ValueError("Time window receiver_ids must be a nonempty vector")
        receiver_ids = [_count(value, "receiver ID", 1) for value in ids]
        if not receiver_ids or len(receiver_ids) != len(set(receiver_ids)):
            raise ValueError("Time window receiver_ids must be nonempty and unique")
        if max(receiver_ids) != len(receiver_ids):
            raise ValueError(
                "Time window receiver_ids must list every acquisition receiver once"
            )
        endpoints = []
        for key in ("start", "end"):
            values = np.asarray(window.get(key), dtype=object)
            if (
                values.ndim not in (1, 2)
                or not values.size
                or values.shape[-1] != len(receiver_ids)
            ):
                raise ValueError(
                    f"Time window {key} must match receiver_ids on its last axis"
                )
            numbers = [_number(item, f"time window {key}") for item in values.flat]
            endpoints.append(np.array(numbers).reshape(values.shape))
        start, end = endpoints
        if start.shape != end.shape:
            raise ValueError("Time window start and end must have the same shape")
        window.update(receiver_ids=receiver_ids, start=start.tolist(), end=end.tolist())
    else:
        start = _number(window.get("start"), "time window start")
        end = _number(window.get("end"), "time window end")
        window.update(start=start, end=end)
    half = float(np.min(end - start)) / 2
    if half <= 0 or not 0 <= taper <= half * (1.0 + 1.0e-6):
        raise ValueError("Time window must increase and contain both tapers")
    window["taper"] = min(taper, half)
    return window


@register_class
class TransientJob(_LegacyTransientJobAPI, BaseJob):
    """Fixed-step acoustic, elastic, poroelastic or coupled wave simulation.

    ``n_modes=N`` creates N independent axisymmetric acoustic tasks, for angular
    orders 0 through N-1. Omit it for the legacy single-trajectory workflow.

    The job selects its discretization automatically and defaults to lossless attenuation.
    Cartesian 2D/3D and axisymmetric 2D (azimuthal mode 0 for elastic and coupled
    physics) also support explicitly configured GSLS attenuation.
    Supply a positive mesh ``f_adapt`` or ``time.f_max``. Source geometry and strengths remain
    in its acquisition; ``source`` supplies their shared physical-time function.
    Cartesian point loads use automatic Gaussian support; ``point_source="dirac"``
    opts out. Explicit source supports take precedence. The width uses local
    material speed and ``time.f_max`` or the inferred wavelet/mesh bandwidth.
    Set ``schedule`` on each output request. Receiver devices can provide a
    default ``sampling_interval``. Omit ``outputs`` for default traces.

    Restart paths identify complete rank-local checkpoint directories. Keep the
    original interval and physical inputs. Copy a checkpoint before restarting
    if the new run will write to that same directory.

    Set ``control_sensitivities={"observed": trace_store, "active": ["vp"]}``
    to compute a lossless acoustic, elastic or coupled objective and a native
    model-control covector (the low-level form of transient FWI; see
    ``imaging.ImagingProblem`` for the workflow API). This route uses fixed
    acquisition, Dirac sources and host checkpoint storage. Acoustic and elastic
    solves accept multiple MPI ranks. GPU builds can accelerate implicit stage
    solves and explicit centered wave volumes. Coupled physics and
    PML layers need a solver that advertises
    ``imaging.transient.fwi.<route>.<physics>[.pml]``; sites with a known
    catalog reject other setups before the run. Optional keys are
    ``current`` for a baseline control vector, ``slots`` and ``ram_slots`` for
    replay, and result-relative ``gradient`` and ``objective`` filenames. The
    optional ``misfit`` mapping selects ``comparison="focusing"``,
    ``"wasserstein"``, or the default ``"waveform"``. All accept ``band_hz``.
    Focusing uses a ``focus_half_width`` in seconds around zero lag. Wasserstein
    takes ``transport_density="softplus"`` (default) or ``"signed_energy"``,
    which transports the squared positive and negative parts separately. The
    trace comparisons accept time ``windows`` with ``start``, ``end``, and
    optional ``taper`` in seconds. Receiver-specific bounds list every
    acquisition receiver once in ``receiver_ids`` (one-based global IDs, any
    order) and give vectors shared by all shots or source-by-receiver matrices
    for shot-specific bounds. Waveform misfit accepts an imaging ``Loss`` as its
    ``objective``. Solvers that advertise ``imaging.transient.waveform`` also
    accept ``value_only`` and the registry-discovery outputs
    ``state_output``/``manifest`` with ``min_support``. Solvers that advertise
    ``imaging.transient.regularization`` accept a native model
    ``Regularization`` (added to the objective, and for Tikhonov to the
    covector; its input files ``model``, ``context`` and ``reference`` and the
    result-relative ``context_output``) and a covector ``Smoothing`` with
    ``raw_gradient``.
    """

    frequency_independent = True
    supports_trace_packing = False
    config_key = "Time"

    @property
    def max_ranks_per_task(self) -> int | None:
        """The coupled material transpose requires the entire interface on one rank."""
        if (
            self.control_sensitivities is not None
            and self.effective_simulation.physics == "coupled"
        ):
            return 1
        return None

    def __init__(
        self,
        name: Any,
        simulation: Any,
        *,
        time: TimeIntegration,
        source: TimeFunction | None = None,
        point_source: str = "auto",
        source_motion: SourceMotion | None = None,
        outputs: Any = _DEFAULT_OUTPUTS,
        n_modes: int | None = None,
        checkpoint: CheckpointSchedule | None = None,
        mass_damping: float = 0.0,
        restart: str | Path | None = None,
        control_sensitivities: Mapping[str, Any] | None = None,
        simulation_overrides: Mapping | None = None,
        **deprecated: Any,
    ) -> None:
        self._configure_legacy_schedules(deprecated)
        if not isinstance(time, TimeIntegration):
            raise TypeError("time must be TimeIntegration")
        if source is None:
            from frequensolve.simulation._acquisition_motion import source_points

            points = source_points(simulation.acquisition)
            if not points or any(p.time_function is None for p in points):
                raise ValueError(
                    "Supply source= or a time_function on every physical source"
                )
            source = TimeFunction.constant(amplitude=0)
        if not isinstance(source, TimeFunction):
            raise TypeError("source must be TimeFunction")
        self.n_modes = n_modes
        self.time = time
        self.mass_damping = mass_damping
        self.source = source
        if point_source not in {"auto", "dirac"}:
            raise ValueError("point_source must be auto or dirac")
        self.point_source = point_source
        if source_motion is not None and not isinstance(source_motion, SourceMotion):
            raise TypeError("source_motion must be SourceMotion")
        self.source_motion = source_motion
        self._acquisition_motion_compilation: tuple[str, dict[str, Any]] | None = None
        self._imported_point_source: dict[str, Any]
        self.checkpoint = checkpoint or CheckpointSchedule()
        if not isinstance(self.checkpoint, CheckpointSchedule):
            raise TypeError("Expected CheckpointSchedule")
        self._staged_observations: tuple[str, Path, tuple[int, ...] | None] | None = (
            None
        )
        self.restart = None if restart is None else _path(restart, "restart")
        self.control_sensitivities = self._control_request(
            control_sensitivities, simulation.project_path
        )
        if self.control_sensitivities is not None and outputs is _DEFAULT_OUTPUTS:
            outputs = []
        output_requests = JobOutputs(None if outputs is _DEFAULT_OUTPUTS else outputs)
        if outputs is None or isinstance(outputs, (tuple, list)) and not outputs:
            output_requests.trace_enabled = False
        super().__init__(
            name,
            simulation,
            "transient",
            [],
            output_requests,
            simulation_overrides=(
                {} if simulation_overrides is None else dict(simulation_overrides)
            ),
        )
        self.validate_outputs()

    @staticmethod
    def _control_request(
        request: Mapping[str, Any] | None, project: Path | None
    ) -> dict[str, Any] | None:
        """Normalize model-control inputs and private checkpoint budgets."""
        if request is None:
            return None
        config = _fields(
            request,
            {
                "active",
                "observed",
                "observed_source_basis",
                "observed_missing",
                "current",
                "gradient",
                "objective",
                "misfit",
                "slots",
                "ram_slots",
                "value_only",
                "state_output",
                "manifest",
                "min_support",
                "Regularization",
                "Smoothing",
                "raw_gradient",
            },
            "control_sensitivities",
        )
        root = Path.cwd() if project is None else Path(project)
        if config.get("observed_missing", "error") not in (
            "error",
            "zero",
            "zeros",
            "warn",
            "warning",
        ):
            raise ValueError("Invalid transient observed_missing policy")
        if config.get("observed_source_basis", "source_encoding") not in (
            "source_encoding",
            "source_geometry",
        ):
            raise ValueError(
                "control_sensitivities.observed_source_basis must be source_geometry or source_encoding"
            )
        for name in ("observed", "current"):
            if name in config or name == "observed":
                path = _path(config.get(name), f"control_sensitivities.{name}")
                config[name] = str((root / path).resolve())
        if "Regularization" in config:
            config["Regularization"] = TransientJob._control_regularization(
                config["Regularization"], root
            )
        if "Smoothing" in config:
            if not isinstance(config["Smoothing"], Mapping):
                raise TypeError("control_sensitivities.Smoothing must be a mapping")
            config["Smoothing"] = copy.deepcopy(dict(config["Smoothing"]))
        if "raw_gradient" in config:
            path = _path(config["raw_gradient"], "control_sensitivities.raw_gradient")
            if Path(path).is_absolute():
                raise ValueError(
                    "control_sensitivities.raw_gradient must be a result-relative HDF5 file"
                )
            config["raw_gradient"] = path
        if "active" in config:
            active = config["active"]
            if (
                not isinstance(active, (list, tuple))
                or not active
                or any(not isinstance(name, str) or not name.strip() for name in active)
            ):
                raise ValueError(
                    "control_sensitivities.active must name model controls"
                )
            config["active"] = list(active)
        for name in ("gradient", "objective"):
            path = _path(
                config.get(name, f"{name}.h5"), f"control_sensitivities.{name}"
            )
            if Path(path).is_absolute():
                raise ValueError(
                    f"control_sensitivities.{name} must be a result-relative HDF5 file"
                )
            config[name] = path
        if config["gradient"] == config["objective"]:
            raise ValueError(
                "The control gradient and objective need distinct output files"
            )
        for name in ("state_output", "manifest"):
            if name in config:
                path = _path(config[name], f"control_sensitivities.{name}")
                if Path(path).is_absolute():
                    raise ValueError(
                        f"control_sensitivities.{name} must be a result-relative file"
                    )
                config[name] = path
        if "value_only" in config:
            if not isinstance(config["value_only"], bool):
                raise ValueError("control_sensitivities.value_only must be a boolean")
        if "min_support" in config:
            support = _number(
                config["min_support"], "control_sensitivities.min_support"
            )
            if support < 0:
                raise ValueError(
                    "control_sensitivities.min_support must be nonnegative"
                )
            config["min_support"] = support
        for name, minimum in (("slots", 1), ("ram_slots", 0)):
            if name in config:
                config[name] = _count(
                    config[name], f"control_sensitivities.{name}", minimum=minimum
                )
        if "slots" in config and config.get("ram_slots", 0) > config["slots"]:
            raise ValueError("ram_slots cannot exceed slots")
        if "misfit" in config:
            config["misfit"] = TransientJob._control_misfit(config["misfit"])
        return config

    @staticmethod
    def _control_regularization(request: Any, root: Path) -> dict[str, Any]:
        """Normalize a transient ``Regularization`` (Sauce evaluates it in the job).

        Its configuration keys are those of the native regularization callback
        (``SmoothingConfig.to_control_fs()``); ``model``, ``context`` and
        ``reference`` are input control files, ``context_output`` a
        result-relative output. The callback keys are rejected: the job adds
        the energy to its own objective.
        """
        if not isinstance(request, Mapping):
            raise TypeError("control_sensitivities.Regularization must be a mapping")
        config = copy.deepcopy(dict(request))
        callback = sorted(set(config) & _REGULARIZATION_CALLBACK_KEYS)
        if callback:
            raise ValueError(
                "a transient job evaluates its Regularization itself; remove the "
                f"callback keys {callback}"
            )
        for name in ("model", "context", "reference"):
            if name in config:
                path = _path(
                    config[name], f"control_sensitivities.Regularization.{name}"
                )
                config[name] = str((root / path).resolve())
        if "context_output" in config:
            path = _path(
                config["context_output"],
                "control_sensitivities.Regularization.context_output",
            )
            if Path(path).is_absolute():
                raise ValueError(
                    "control_sensitivities.Regularization.context_output must be "
                    "result-relative"
                )
            config["context_output"] = path
        if "active" in config:
            active = config["active"]
            if (
                not isinstance(active, (list, tuple))
                or not active
                or any(not isinstance(name, str) or not name.strip() for name in active)
            ):
                raise ValueError(
                    "control_sensitivities.Regularization.active must name model controls"
                )
            config["active"] = list(active)
        return config

    @staticmethod
    def _control_misfit(request: Mapping[str, Any]) -> dict[str, Any]:
        """Serialize receiver-objective settings for the native time-domain solver."""
        config = _fields(
            request,
            {
                "comparison",
                "objective",
                "band_hz",
                "windows",
                "focus_half_width",
                "transport_density",
            },
            "transient misfit",
        )
        comparison = config.get("comparison", "waveform")
        if not isinstance(comparison, str) or comparison.lower() not in {
            "waveform",
            "wasserstein",
            "focusing",
        }:
            raise ValueError(
                "transient misfit comparison must be waveform, wasserstein, or focusing"
            )
        config["comparison"] = comparison.lower()
        if "objective" in config:
            from frequensolve.imaging.misfit import Loss

            if config["comparison"] != "waveform":
                raise ValueError("Only waveform comparison accepts an objective loss")
            config["objective"] = Loss.from_value(config["objective"]).to_fs()
        if config["comparison"] == "focusing":
            if "windows" in config:
                raise ValueError(
                    "Focusing uses a lag window defined by focus_half_width"
                )
            half_width = _number(config.get("focus_half_width"), "focus_half_width")
            if half_width < 0:
                raise ValueError("focus_half_width must be nonnegative")
            config["focus_half_width"] = half_width
        elif "focus_half_width" in config:
            raise ValueError("focus_half_width requires focusing comparison")
        if "transport_density" in config:
            density = config["transport_density"]
            if config["comparison"] != "wasserstein":
                raise ValueError("transport_density requires wasserstein comparison")
            if not isinstance(density, str) or density.lower() not in {
                "softplus",
                "signed_energy",
            }:
                raise ValueError("transport_density must be softplus or signed_energy")
            config["transport_density"] = density.lower()
        if "band_hz" in config:
            band = config["band_hz"]
            if not isinstance(band, (tuple, list)) or len(band) != 2:
                raise ValueError("band_hz must contain two frequencies")
            low, high = (_number(value, "band_hz") for value in band)
            if not 0 <= low < high:
                raise ValueError("band_hz must be nonnegative and increasing")
            config["band_hz"] = [low, high]
        if "windows" in config:
            windows = config["windows"]
            if not isinstance(windows, (tuple, list)) or not windows:
                raise ValueError("windows must contain at least one time interval")
            config["windows"] = [_control_window(window) for window in windows]
        return config

    def _validate_source_motion(self, sim: Any) -> None:
        from frequensolve.seismic.sources import _effective_source_kind

        motion = self.source_motion
        assert motion is not None
        if (
            sim.physics not in {"acoustic", "elastic", "poroelastic"}
            or sim.axisymmetric
            or self.n_modes is not None
        ):
            raise ValueError(
                "Source motion requires Cartesian acoustic, elastic or poroelastic physics"
            )
        if motion.positions.shape[1] != sim.dimension:
            raise ValueError("SourceMotion dimension must match the simulation")
        if motion.times[0] > self.time.start or motion.times[-1] < self.time.end:
            raise ValueError("SourceMotion times must cover the integration interval")
        acquisition = sim.acquisition.to_fs()
        geometry = acquisition.get("source_geometry", {})
        rows = geometry.get("sources", [])
        if geometry.get("_type") != "Inline" or len(rows) != 1:
            raise ValueError("Source motion requires one Inline physical source")
        defaults = geometry.get("defaults", {})
        basis = {**defaults, **rows[0]}
        kind = _effective_source_kind(basis, geometry.get("kind"))
        kinds = (
            {"pressure_monopole", "dipole"}
            if sim.physics == "acoustic"
            else {"force", "scalar", "isotropic_moment", "monopole", "tensor"}
        )
        if sim.physics == "elastic":
            kinds.add("gradient")
        if kind not in kinds:
            raise ValueError(
                f"{sim.physics} source motion supports {', '.join(sorted(kinds))}"
            )
        if motion.directions is not None and kind not in {"dipole", "force"}:
            raise ValueError("Time-varying directions require a dipole or force")
        if (
            motion.rotations is not None or motion.rotation_angles is not None
        ) and kind not in {"dipole", "force", "tensor"}:
            raise ValueError("Time-varying rotations require a dipole, force or tensor")
        if any(
            key in acquisition
            for key in ("source_signature", "source_encoding", "boundary_loadings")
        ):
            raise ValueError(
                "Source motion requires identity encoding without source convolution"
            )
        support = rows[0].get("support", defaults.get("support", {}))
        if support and (support.get("type") != "gaussian" or support.get("surface")):
            raise ValueError("Source motion requires Dirac or volume Gaussian support")
        if "footprint" in rows[0] or "footprint" in defaults:
            raise ValueError("Source motion does not support surface footprints")

    @_in_simulation_units
    def _simulation_overrides_payload(self) -> dict:
        """Resolve transient defaults per job, preserving explicit simulation choices.

        Bare lengths, such as acquisition motion paths, are read in the
        simulation's default units (its own, its project's, else SI), also
        when this runs outside ``to_fs``.
        """
        from frequensolve.simulation.overrides import merge_simulation_overrides

        explicit = super()._simulation_overrides_payload()
        simulation: Any = self._simulation_with_overrides(explicit)
        defaults: dict[str, Any] = {}
        # Sauce infers the required P/S parts from output and receiver fields.
        # Its legacy time-domain default is displacement; select velocity here
        # without enabling projection for jobs that do not request it.
        projection = simulation.extra.get("helmholtz_projection", {})
        if isinstance(projection, dict) and not (
            projection.get("enabled")
            or projection.get("parts")
            or projection.get("part")
        ):
            if "field" not in projection:
                defaults["helmholtz_projection"] = {"field": "velocity"}
        model = simulation.model
        if model is not None and model.attenuation_model is None:
            # An explicit attenuation reference/configuration is not an unset law.
            if model.reference_frequency is None and not model._attenuation_extra:
                defaults["Model"] = {"attenuation": {"model": "none"}}
        adapt = getattr(simulation.mesh, "adapt", None)
        if self.time.f_max is not None and (adapt is None or adapt.f_adapt is None):
            defaults["Mesh"] = {
                "adapt": {"f_adapt": contract_quantity(self.time.f_max, "Hz")}
            }
        result = merge_simulation_overrides(defaults, explicit)
        from frequensolve.simulation._acquisition_motion import (
            compile_receivers,
            has_receiver_motion,
            has_source_motion,
        )

        a = simulation.acquisition
        source_moves = has_source_motion(a)
        receiver_moves = self.outputs.trace_enabled and has_receiver_motion(a)
        if self.time.cfl is not None and (
            self.source_motion is not None or source_moves or receiver_moves
        ):
            raise ValueError(
                "Explicit time stepping requires stationary sources and receivers"
            )
        if self.time.uses_multiple_shifts and (
            self.source_motion is not None or source_moves
        ):
            raise ValueError(
                f"{self.time.method_name} requires stationary sources with a shared time function"
            )
        if self.time.adapt is not None and (
            self.source_motion is not None or source_moves
        ):
            raise ValueError("Wavefield adaptation does not support source motion")
        if not (source_moves or receiver_moves):
            return result
        if simulation.axisymmetric or self.n_modes is not None:
            raise ValueError("Acquisition motion requires Cartesian transient physics")
        if source_moves and self.source_motion is not None:
            raise ValueError(
                "Use acquisition source motion or job source_motion, not both"
            )
        key = self._hash_payload(
            dict(
                acquisition=a.to_fs(),
                physics=simulation.physics,
                dimension=simulation.dimension,
                length_units=_simulation_length_units(simulation),
                time=self._resolved_time_for(a).to_fs(),
                source=self.source.to_fs(),
                receiver_moves=receiver_moves,
                trace=(self._trace_schedule or self._output_schedule).to_fs(
                    legacy=True
                ),
                receiver_schedules={
                    name: value.to_fs()
                    for name, value in self._request_schedules(a)["receivers"].items()
                },
            )
        )
        if (
            self._acquisition_motion_compilation is not None
            and self._acquisition_motion_compilation[0] == key
        ):
            return {
                **result,
                "Acquisition": copy.deepcopy(self._acquisition_motion_compilation[1]),
            }
        a = copy.deepcopy(a)
        if source_moves:
            from frequensolve.seismic.sources import SourceEncoding
            from frequensolve.simulation._acquisition_motion import transient_sources

            transient_sources(
                a,
                self.time,
                self.source,
                simulation.physics,
                simulation.dimension,
                length_units=_simulation_length_units(simulation),
            )
            # One coherent physical experiment; ordinary stationary catalogs retain identity batching.
            a.source_encoding = SourceEncoding.dense(
                np.ones((1, a.source_geometry.point_count))
            )
        if receiver_moves:
            time = self._resolved_time_for(a)
            receiver_schedules = self._request_schedules(a)["receivers"]
            steps = {
                group.name: (
                    receiver_schedules[group.name].steps(time)
                    if group.name in receiver_schedules
                    else (self._trace_schedule or self._output_schedule).steps(
                        time, legacy=True
                    )
                )
                for group in a.receiver_groups
                if group.motion is not None
            }
            a = compile_receivers(
                a,
                {name: time.start + values * time.dt for name, values in steps.items()},
                transient=True,
                dimension=simulation.dimension,
                steps=steps,
                length_units=_simulation_length_units(simulation),
            )
        from frequensolve.util.mixins import ExportContext

        result["Acquisition"] = a.to_fs(
            ExportContext(physics=simulation.physics, dimension=simulation.dimension)
        )
        self._acquisition_motion_compilation = (
            key,
            copy.deepcopy(result["Acquisition"]),
        )
        return result

    @property
    def n_tasks(self) -> Any:
        return 1 if self.n_modes is None else self.n_modes

    def mode_for_task(self, task: Any) -> Any:
        if (
            isinstance(task, bool)
            or not isinstance(task, Integral)
            or not 1 <= int(task) <= self.n_tasks
        ):
            raise IndexError(f"Task {task} is outside 1..{self.n_tasks}")
        return (
            task - 1
            if self.n_modes is not None
            else (self.effective_simulation.azimuthal_mode or 0)
        )

    def task_manifest_file(self, task: Any = 1, *, result_path: Any = None) -> Any:
        self.mode_for_task(task)
        root = self._result_path if result_path is None else result_path
        return (
            task_result_path(root, task)
            if self.n_modes is not None
            else operation_result_path(root, "transient")
        )

    def _source_fingerprint(self, payload: dict) -> dict:
        """Compare external operators for reuse without invalidating recorded traces."""
        from frequensolve.seismic._source_basis import source_basis

        acquisition = getattr(self.effective_simulation, "acquisition", None)
        if acquisition is not None:
            external = source_basis(acquisition, external_only=True)
            if external:
                payload["external_sources"] = external
        return payload

    def fingerprint_payload(self) -> dict:
        return self._source_fingerprint(super().fingerprint_payload())

    def task_fingerprint_payload(self, task: Any) -> Any:
        payload = self._source_fingerprint(super().task_fingerprint_payload(task))
        if self.n_modes is not None:
            payload["azimuthal_mode"] = self.mode_for_task(task)
        return payload

    def _request_schedules(self, acquisition: Any) -> dict[str, dict[str, TimeOutput]]:
        """Resolve output overrides in the order output, device, legacy job schedule."""
        traces = self.outputs.traces.schedule
        receivers = {}
        if (
            self.outputs.trace_enabled
            and acquisition is not None
            and not _spectra_only(self.outputs.traces)
        ):
            for group in acquisition.receiver_groups:
                interval = group.device.sampling_interval
                if traces is not None or (
                    self._trace_schedule is None and interval is not None
                ):
                    receivers[group.name] = traces or TimeOutput(interval=interval)
        wavefields = {}
        for output in self.outputs.wavefields:
            if _spectra_only(output):
                continue
            interval = (
                output.device.sampling_interval if output.device is not None else None
            )
            if output.schedule is not None or interval is not None:
                wavefields[output.name] = output.schedule or TimeOutput(
                    interval=interval
                )
        return {
            "vtk": {
                output.name: output.schedule
                for output in self.outputs.vtk
                if output.schedule is not None
            },
            "wavefields": wavefields,
            "receivers": receivers,
        }

    def _schedule_inputs(
        self, schedules: dict[str, dict[str, TimeOutput]], acquisition: Any
    ) -> list[tuple[TimeOutput, bool]]:
        values = [
            (schedule, False)
            for outputs in schedules.values()
            for schedule in outputs.values()
        ]
        if any(
            output.name not in schedules[key]
            for key, outputs in (
                ("vtk", self.outputs.vtk),
                ("wavefields", self.outputs.wavefields),
            )
            for output in outputs
            if not _spectra_only(output)
        ):
            values.append((self._output_schedule, True))
        if (
            self.outputs.trace_enabled
            and not self.outputs.traces.schedule
            and not _spectra_only(self.outputs.traces)
        ):
            if acquisition is not None and any(
                group.name not in schedules["receivers"]
                for group in acquisition.receiver_groups
            ):
                values.append((self._trace_schedule or self._output_schedule, True))
        return values

    def _resolved_time_for(self, acquisition: Any) -> TimeIntegration:
        cap = self.time._step_cap
        if cap is None:
            return self.time
        schedules = self._request_schedules(acquisition)
        # Legacy job-level schedules remain bound to the legacy automatic grid.
        if not any(schedules.values()):
            return self.time
        quanta = _schedule_quanta(
            self.time.start, self._schedule_inputs(schedules, acquisition)
        )
        if not quanta["preferred"]:
            return self.time
        dt = _aligned_timestep(cap, quanta, self.time.end - self.time.start)
        return self.time if dt is None else self.time.with_dt(_known(dt))

    @property
    def resolved_time(self) -> TimeIntegration:
        """Integration grid known to the SDK before launching the solver."""
        if self.time._step_cap is None:
            return self.time
        return self._resolved_time_for(
            cast("SeismicSimulation", self.effective_simulation).acquisition
        )

    def result_time(self, *, result_path: Any = None, task: int = 1) -> TimeIntegration:
        """Return the resolved time grid of a completed transient task."""
        return self._result_time(
            self.operation_result(result_path=result_path, task=task)
        )

    def _result_time(self, result: Any) -> TimeIntegration:
        time = self.resolved_time
        if time.cfl is None:
            return time
        grids = [
            artifact for artifact in result.artifacts if artifact.role == "time_grid"
        ]
        if len(grids) != 1:
            raise ValueError(
                "The transient result requires one committed CFL time grid"
            )
        artifact = grids[0]
        if (
            not artifact.path.is_file()
            or artifact.path.stat().st_size != artifact.bytes
        ):
            raise ValueError(
                f"Missing or truncated transient time grid: {artifact.path}"
            )
        grid = json.loads(artifact.path.read_text())
        if (
            grid.get("schema") != "fs-transient-time-grid-1"
            or grid.get("method") != time.method_name
        ):
            raise ValueError("Transient time grid does not match the requested method")
        # The solver records seconds. Preserve that unit when another job
        # reuses the grid, for example during transient inversion.
        resolved = time.with_dt(_known(grid["time_step"]))
        assert resolved.dt is not None
        bound = float(grid["stability_bound"])
        macro_step = float(grid.get("initial_macro_step", grid["time_step"]))
        if "initial_macro_step" in grid:
            if (
                time.regional is None
                or time.adapt is None
                or not np.isfinite(macro_step)
                or macro_step <= 0
                or macro_step > grid["time_step"]
                or not _grid_integer(grid["time_step"] / macro_step)
            ):
                raise ValueError(
                    "Initial macro step must subdivide the adaptive regional clock"
                )
        cap = time.cfl * bound
        if time.max_dt is not None:
            cap = min(cap, float(time.max_dt))
        if (
            not np.isfinite(bound)
            or bound <= 0
            or macro_step > cap * (1 + 8 * np.finfo(float).eps)
            or not np.isclose(grid["cfl"], time.cfl, rtol=1e-12, atol=0)
            or not np.isclose(grid["requested_end"], time.end, rtol=1e-12, atol=0)
            or (
                time.dt is not None
                and not np.isclose(resolved.dt, time.dt, rtol=1e-12, atol=0)
            )
            or not np.isclose(grid["start"], resolved.start, rtol=1e-12, atol=0)
            or grid["steps"] != resolved.steps
            or not np.isclose(grid["end"], resolved.actual_end, rtol=1e-12, atol=1e-15)
        ):
            raise ValueError(
                "Transient time grid does not match the requested interval"
            )
        object.__setattr__(resolved, "_stability_bound", bound)
        return resolved

    def _time_payload(self) -> dict:
        acquisition = cast("SeismicSimulation", self.effective_simulation).acquisition
        schedules = self._request_schedules(acquisition)
        time = self._resolved_time_for(acquisition)
        payload = {
            **time.to_fs(),
            "source": self.source.to_fs(),
            "output": self._output_schedule.to_fs(legacy=True),
            "checkpoint": self.checkpoint.to_fs(),
        }
        damping = self.mass_damping
        if isinstance(damping, bool) or not np.isfinite(damping) or damping < 0:
            raise ValueError(
                "mass_damping must be a finite nonnegative rate in inverse seconds"
            )
        if damping:
            payload["mass_damping"] = contract_quantity(float(damping), "1/s")
        if self._trace_schedule is not None:
            payload["trace_output"] = self._trace_schedule.to_fs(legacy=True)
        if any(schedules.values()) or not self.outputs.trace_enabled:
            payload["output_requests"] = {
                key: [
                    dict(name=name, **schedule.to_fs())
                    for name, schedule in values.items()
                ]
                for key, values in schedules.items()
                if values
            }
            payload["output_requests"]["traces_enabled"] = self.outputs.trace_enabled
            payload["output_requests"]["default_fields"] = any(
                output.name not in schedules[key]
                for key, outputs in (
                    ("vtk", self.outputs.vtk),
                    ("wavefields", self.outputs.wavefields),
                )
                for output in outputs
            )
            payload["output_requests"]["default_traces"] = (
                self.outputs.trace_enabled
                and acquisition is not None
                and any(
                    group.name not in schedules["receivers"]
                    for group in acquisition.receiver_groups
                )
            )
        if time.cfl is not None and time.dt is None:
            payload["alignment"] = {
                key: contract_quantity(value, "s")
                for key, value in _schedule_quanta(
                    time.start, self._schedule_inputs(schedules, acquisition)
                ).items()
            }
        if self.n_modes is not None:
            payload["n_modes"] = self.n_modes
        if self.restart is not None:
            payload["restart"] = {"path": self.restart}
        payload["point_source"] = self._point_source_payload()
        if self.source_motion is not None:
            payload["source_motion"] = self.source_motion.to_fs()
        from frequensolve.simulation._acquisition_motion import (
            has_source_motion,
            transient_sources,
        )

        sim = cast(
            "SeismicSimulation",
            self._simulation_with_overrides(super()._simulation_overrides_payload()),
        )
        if has_source_motion(sim.acquisition):
            payload["source_motions"] = transient_sources(
                sim.acquisition,
                self.time,
                self.source,
                sim.physics,
                cast(int, sim.dimension),
                length_units=_simulation_length_units(sim),
            )
        return payload

    def _point_source_payload(self) -> dict:
        """Resolve bandwidth here; Sauce samples physical speed on the mapped source."""
        sim: Any = self.effective_simulation
        if (
            self.point_source == "dirac"
            or sim.axisymmetric
            or sim.physics.endswith("_axisym")
        ):
            return {"type": "dirac"}
        if hasattr(self, "_imported_point_source"):
            imported = copy.deepcopy(self._imported_point_source)
            if "f_max" in imported:
                imported["f_max"] = contract_quantity(imported["f_max"], "Hz")
            return imported
        if self.time.f_max is not None:
            frequency = self.time.f_max
        else:
            adapt = sim.mesh.adapt
            from frequensolve.units import _scalar_in_units

            frequency = (
                _scalar_in_units(adapt.f_adapt, "Hz", "f_adapt")
                if adapt is not None and adapt.f_adapt is not None
                else 0.0
            )
            from frequensolve.simulation._acquisition_motion import source_points

            signals = [self.source] + [
                p.time_function
                for p in source_points(sim.acquisition)
                if p.time_function is not None
            ]
            for source in signals:
                if source.kind == "ricker":
                    frequency = max(frequency, 3 * cast(float, source.frequency))
                elif source.kind == "sine":
                    frequency = max(frequency, cast(float, source.frequency))
                elif source.kind == "gaussian":
                    frequency = max(
                        frequency,
                        np.sqrt(2 * np.log(1000))
                        / (2 * np.pi * cast(float, source.width)),
                    )
                elif source.kind == "sampled":
                    assert source.wavelet is not None
                    samples = np.asarray(source.wavelet.samples)
                    spectrum = np.abs(
                        np.fft.rfft(samples, n=max(256, 4 * len(samples)))
                    )
                    frequencies = np.fft.rfftfreq(
                        2 * (len(spectrum) - 1), source.wavelet.dt
                    )
                    active = np.flatnonzero(spectrum > 1e-3 * spectrum.max())
                    if active.size:
                        frequency = max(frequency, float(frequencies[active[-1]]))
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(
                "Automatic point sources require time.f_max or a positive source/mesh bandwidth"
            )
        return {
            "type": "gaussian",
            "f_max": contract_quantity(frequency, "Hz"),
            "amplitude_ratio": 0.98,
        }

    def to_fs(self, ctx: Any = None, *, project_relative: Any = False) -> dict:
        payload = super().to_fs(ctx, project_relative=project_relative)
        payload["Time"] = self._time_payload()
        if self.control_sensitivities is not None:
            controls = copy.deepcopy(self.control_sensitivities)
            for key in ("Regularization", "Smoothing"):
                if key in controls:
                    controls[key] = _control_settings_fs(controls[key])
            if ctx is not None and project_relative:
                controls["observed"] = str(
                    ctx.relative_to_project(Path(controls["observed"]))
                )
            payload["control_sensitivities"] = controls
        from frequensolve.simulation._acquisition_motion import (
            has_receiver_motion,
            has_source_motion,
        )

        a = cast(
            "SeismicSimulation",
            self._simulation_with_overrides(super()._simulation_overrides_payload()),
        ).acquisition
        if has_source_motion(a) or has_receiver_motion(a):
            payload["acquisition_motion"] = {
                "base_overrides": super()._simulation_overrides_payload()
            }
        if selection := self.time.selection_payload():
            payload["time_selection"] = selection
        return payload

    @classmethod
    def from_fs(cls, data: Any, base_path: Any = None, project_path: Any = None) -> Any:
        if data.get("workflow") != "transient" or any(
            k in data
            for k in ("f_list", "k_list", "k_weights", "k_units", "time_reconstruction")
        ):
            raise ValueError(
                "TransientJob requires workflow transient without frequency/wavenumber settings"
            )
        config = _fields(
            data["Time"],
            {
                "schema",
                "n_modes",
                "method",
                "start",
                "end",
                "time_step",
                "max_time_step",
                "cfl",
                "regional",
                "output_requests",
                "alignment",
                "newmark",
                "generalized_alpha",
                "gauss",
                "f_0",
                "fit_band",
                "source",
                "output",
                "trace_output",
                "checkpoint",
                "restart",
                "point_source",
                "source_motion",
                "source_motions",
                "pml_frequency",
                "pml_advanced",
                "mass_damping",
                "adapt",
            },
            "Time",
        )
        n_modes = config.pop("n_modes", None)
        mass_damping = contract_values(config, {"mass_damping": "1/s"}).pop(
            "mass_damping", 0.0
        )
        config.pop("mass_damping", None)
        point_source_config = config.pop("point_source", {"type": "dirac"})
        point_source_config = _fields(
            contract_values(point_source_config, {"f_max": "Hz"}),
            {"type", "f_max", "amplitude_ratio"},
            "Time.point_source",
        )
        if point_source_config.get("type") not in {"gaussian", "dirac"}:
            raise ValueError("Unsupported Time.point_source type")
        if point_source_config["type"] == "gaussian":
            frequency = point_source_config.get("f_max", 0)
            ratio = point_source_config.get("amplitude_ratio", 0.98)
            if not np.isfinite(frequency) or frequency <= 0 or not 0 < ratio < 1:
                raise ValueError(
                    "Gaussian point_source requires f_max > 0 and 0 < amplitude_ratio < 1"
                )
        if (
            config.pop("source_motions", None) is not None
            and "acquisition_motion" not in data
        ):
            raise ValueError(
                "Reloading compiled source_motions requires acquisition_motion authoring metadata"
            )
        motion = config.pop("source_motion", None)
        source = TimeFunction.from_fs(config.pop("source", {}))
        output = TimeOutput.from_fs(config.pop("output", {}))
        requests = config.pop("output_requests", {})
        config.pop("alignment", None)
        trace_output = config.pop("trace_output", None)
        trace_schedule = (
            None if trace_output is None else TimeOutput.from_fs(trace_output)
        )
        checkpoint = CheckpointSchedule.from_fs(config.pop("checkpoint", {}))
        restart = _fields(config.pop("restart", {}), {"path"}, "Time.restart")
        sim = cls._load_simulation_for_job(
            data["simulation"],
            base_path=base_path,
            project_path=project_path or data.get("project_path"),
            source_project=data.get("project_path"),
        )
        outputs = JobOutputs.from_fs(data.get("Outputs"))
        outputs.trace_enabled = requests.get("traces_enabled", outputs.trace_enabled)
        controls = copy.deepcopy(data.get("control_sensitivities"))
        if controls is not None:
            from frequensolve.imaging.jobs import _resolve_saved_job_path

            for key in ("observed", "current"):
                if key in controls:
                    controls[key] = _resolve_saved_job_path(
                        controls[key],
                        base_path=base_path,
                        project_path=project_path or data.get("project_path"),
                        source_project=data.get("project_path"),
                    )
            regularization = controls.get("Regularization") or {}
            for key in _REGULARIZATION_INPUTS:
                if key in regularization:
                    regularization[key] = _resolve_saved_job_path(
                        regularization[key],
                        base_path=base_path,
                        project_path=project_path or data.get("project_path"),
                        source_project=data.get("project_path"),
                    )
        overrides = copy.deepcopy(
            data.get("acquisition_motion", {}).get(
                "base_overrides", reference_overrides(data.get("simulation"))
            )
        )
        # Earlier SDK versions wrote the transient default into every job.
        settings = overrides.get("Discretization")
        if isinstance(settings, dict) and settings.get("method") == "Galerkin":
            del settings["method"]
            if not settings:
                del overrides["Discretization"]
        job = cls(
            data["name"],
            sim,
            time=TimeIntegration.from_fs(
                config, selection=data.get("time_selection"), scheduled=bool(requests)
            ),
            source=source,
            source_motion=None if motion is None else SourceMotion.from_fs(motion),
            point_source=(
                "auto" if point_source_config["type"] == "gaussian" else "dirac"
            ),
            n_modes=n_modes,
            outputs=outputs,
            _saved_schedules=(output, trace_schedule),
            checkpoint=checkpoint,
            mass_damping=mass_damping,
            restart=restart.get("path"),
            control_sensitivities=controls,
            simulation_overrides=overrides,
        )
        job._job_id = data.get("job_id")
        job._imported_point_source = copy.deepcopy(point_source_config)
        if requests and job.time._step_cap is not None:
            resolved_dt = job.resolved_time.dt
            if resolved_dt is None or not np.isclose(
                contract_value(config["time_step"], "s", "time_step"),
                resolved_dt,
                rtol=1e-12,
                atol=0,
            ):
                raise ValueError(
                    "Saved time_step differs from the output-aligned integration grid"
                )
        return job

    def _validate_source_signatures(
        self, geometry: SourceGeometry, physics: str
    ) -> set[str]:
        from frequensolve.seismic.sources import (
            _effective_source_kind,
            _mechanism_to_fs,
        )

        defaults = geometry.defaults
        default_kind = _effective_source_kind(
            {
                "kind": defaults.get("kind", geometry.kind),
                "mechanism": _mechanism_to_fs(defaults.get("mechanism")),
            },
            geometry.kind,
        )
        points: tuple[PointSource | None, ...] | list[PointSource]
        if geometry.geometry_type != "Inline":
            points = (None,)
        elif geometry.is_bulk:
            points = (geometry.point(0),)
        else:
            points = geometry.sources

        kinds: set[str] = set()
        checked_shared: set[str] = set()
        for index, point in enumerate(points, start=1):
            kind = default_kind
            if point is not None and (
                point.kind is not None
                or point.mechanism is not None
                or point.direction is not None
            ):
                kind = _effective_source_kind(
                    {
                        "kind": point.kind or geometry.kind,
                        "mechanism": _mechanism_to_fs(point.mechanism),
                    },
                    geometry.kind,
                )
            kinds.add(kind)

            signature = point.time_function if point is not None else None
            if signature is None:
                if kind in checked_shared:
                    continue
                checked_shared.add(kind)
                signature = self.source

            label = "Shared source" if point is None else f"Source {index}"
            if point is not None and point.name:
                label += f" {point.name!r}"
            label += f" ({kind})"
            derivatives: tuple[int, ...]
            if kind == "volume_injection":
                derivatives = (0, 1)
            elif physics not in {"elastic", "poroelastic"} and kind in {
                "isotropic_moment",
                "monopole",
            }:
                derivatives = (2,)
            else:
                derivatives = (0,)
            if signature.kind == "step" and derivatives != (0,):
                raise ValueError(
                    f"{label} requires smooth time functions. A step waveform "
                    "has an impulsive derivative. Choose a Ricker, Gaussian, "
                    "or smoothly sampled waveform."
                )
            if self.restart is None:
                for derivative in derivatives:
                    signature.require_quiet_start(
                        self.time.start, derivative=derivative, source=label
                    )
        return kinds

    def _validate_window_layout(self, acquisition: Any) -> None:
        """Match receiver-specific windows to the receivers and sources the solver numbers."""

        misfit = (self.control_sensitivities or {}).get("misfit") or {}
        windows = [w for w in misfit.get("windows", ()) if "receiver_ids" in w]
        if not windows:
            return
        receivers = acquisition.known_receiver_count()
        sources = acquisition.known_source_field_count()
        for window in windows:
            count = len(window["receiver_ids"])
            if receivers is not None and count != receivers:
                raise ValueError(
                    f"Time window receiver_ids list {count} receivers; the acquisition "
                    f"has {receivers} and each must appear once"
                )
            rows = np.shape(window["start"])
            if sources is not None and len(rows) == 2 and rows[0] != sources:
                raise ValueError(
                    f"Shot-specific time window bounds have {rows[0]} rows; the "
                    f"acquisition has {sources} sources"
                )

    def validate_outputs(self) -> None:
        """Validate the supported physical and output boundary before export."""
        sim: Any = self.effective_simulation
        if self.control_sensitivities is not None:
            # Coupled physics and PML layers depend on the solver catalog,
            # which the site checks before the run.
            if (
                sim.physics not in {"acoustic", "elastic", "coupled"}
                or sim.axisymmetric
                or self.n_modes is not None
            ):
                raise ValueError(
                    "Transient material sensitivities require Cartesian acoustic, "
                    "elastic or coupled physics"
                )
            if self.point_source != "dirac" or self.source_motion is not None:
                raise ValueError(
                    "Transient material sensitivities require stationary Dirac sources"
                )
            if self.restart is not None or self.checkpoint.stride:
                raise ValueError(
                    "Transient material sensitivities use private checkpoint replay"
                )
            if self.outputs.trace_enabled or self.outputs.wavefields:
                raise ValueError(
                    "Transient material sensitivities write a control covector and scalar objective"
                )
            self._validate_window_layout(sim.acquisition)
        schedules = self._request_schedules(sim.acquisition)
        time = self._resolved_time_for(sim.acquisition)
        self._output_schedule.validate(time, legacy=True)
        for outputs in schedules.values():
            for schedule in outputs.values():
                schedule.validate(time)
        if self._trace_schedule is not None:
            self._trace_schedule.validate(time, legacy=True)
            # The solver configures traces from trace_output alone once it is
            # present, and wavefields ignore these knobs.
            ignored = [
                name
                for name in ("shard_samples", "rate_operator")
                if getattr(self._output_schedule._legacy, name) is not None
            ]
            if ignored:
                raise ValueError(
                    f"output_schedule {' and '.join(ignored)} would be ignored "
                    "because trace_schedule sets the receiver trace cadence; set "
                    "them on trace_schedule"
                )
        if self.time.method_name in _EXPLICIT_SCHEMES:
            physics = {
                "central_difference": {"acoustic", "elastic", "poroelastic", "coupled"},
                "central_difference4": {
                    "acoustic",
                    "elastic",
                    "poroelastic",
                    "coupled",
                },
                "explicit_generalized_alpha": {"acoustic", "elastic", "coupled"},
                "rk4": {"acoustic", "elastic", "poroelastic", "coupled", "coupled_aep"},
                "imex4": {"acoustic", "elastic", "poroelastic"},
            }[self.time.method_name]
            regional_centered = (
                self.time.method_name == "central_difference"
                and self.time.regional is not None
            )
            if regional_centered:
                physics.add("coupled_aep")
            physics.add("anisotropic_acoustic")
            axisymmetric_physics = {
                f"{family}_axisym"
                for family in physics
                & {"acoustic", "elastic", "coupled", "poroelastic"}
            }
            if regional_centered or self.time.method_name == "rk4":
                axisymmetric_physics.add("coupled_aep_axisym")
            if self.time.method_name == "explicit_generalized_alpha":
                axisymmetric_physics.clear()
            if sim.physics in axisymmetric_physics and sim.dimension == 2:
                if sim.azimuthal_mode not in {None, 0} or self.n_modes is not None:
                    raise ValueError(
                        "Explicit axisymmetric waves require a single mode-zero solve"
                    )
                if self.time.adapt is not None:
                    raise ValueError("Explicit axisymmetric waves require a fixed mesh")
                if self.time.regional is not None and not regional_centered:
                    raise ValueError(
                        "Explicit axisymmetric regional stepping requires central_difference"
                    )
                excluded_boundaries: tuple[str, ...] = ("sponge", "gravity_surface")
                if self.time.method_name != "central_difference":
                    excluded_boundaries += ("pml", "impedance")
                if _transient_attenuation_model(sim.model) != "none" or any(
                    condition.lower().startswith(excluded_boundaries)
                    for bc in sim.BCs
                    for condition in bc.to_fs().get("conditions", [])
                ):
                    raise ValueError(
                        "Explicit axisymmetric absorption requires central_difference with stretch PML or impedance, "
                        "without frame attenuation or gravity boundaries"
                    )
            elif (
                sim.axisymmetric
                or sim.dimension not in {2, 3}
                or sim.physics not in physics
            ):
                allowed = ", ".join(sorted(physics))
                raise ValueError(
                    f"{self.time.method_name} requires Cartesian 2D/3D wave physics "
                    f"({allowed})"
                )
        if sim.acquisition.extra.get("equivalent_sources") is not None:
            raise ValueError(
                "Huygens equivalent sources require a frequency-domain job"
            )
        sim._validate_azimuthal_mode()
        if self.source_motion is not None:
            self._validate_source_motion(sim)
        if self.n_modes is not None:
            if (
                isinstance(self.n_modes, bool)
                or not isinstance(self.n_modes, Integral)
                or not 1 <= self.n_modes <= 1000000
            ):
                raise ValueError(
                    "n_modes must be a positive integer no greater than 1000000"
                )
            self.n_modes = int(self.n_modes)
            if sim.azimuthal_mode is not None:
                raise ValueError(
                    "Set n_modes on TransientJob instead of simulation.azimuthal_mode"
                )
            if sim.dimension != 2 or sim.physics != "acoustic_axisym":
                raise ValueError("n_modes requires axisymmetric 2D acoustic physics")
        angular_order = (
            self.n_modes - 1 if self.n_modes is not None else sim.azimuthal_mode
        )
        physics = sim.physics.removesuffix("_axisym")
        axisymmetric = sim.axisymmetric or sim.physics.endswith("_axisym")
        method = self.time.method_name
        explicit = method in _EXPLICIT_SCHEMES
        if explicit and getattr(sim.model, "has_reduced_water", False):
            raise ValueError(
                "The bathymetric ocean requires implicit seismic time stepping. "
                'Use an implicit scheme such as scheme="newmark".'
            )
        reduced = [
            s
            for s in getattr(sim.model, "surfaces", []) or []
            if getattr(s, "is_reduced", False)
        ]
        reduced.extend(
            wall
            for well in getattr(sim.model, "boreholes", []) or []
            for wall in well.surfaces
            if wall.interface is not None
        )
        if reduced:
            if explicit and (
                physics != "elastic" or method not in {"central_difference", "rk4"}
            ):
                raise ValueError(
                    "Explicit fractures require standalone elasticity with central_difference or rk4"
                )
            if sim.dimension not in {2, 3} or physics not in {"elastic", "coupled"}:
                raise ValueError(
                    "Native reduced fractures require Cartesian 2D/3D or axisymmetric 2D elastic or coupled physics"
                )
            if self.time._custom_newmark:
                raise ValueError(
                    "Native reduced fractures require collocation, generalized-alpha "
                    "or average-acceleration Newmark"
                )
        if (
            physics
            not in {
                "acoustic",
                "anisotropic_acoustic",
                "elastic",
                "poroelastic",
                "coupled",
                "coupled_aep",
            }
            or sim.dimension not in {2, 3}
            or (axisymmetric and sim.dimension != 2)
        ):
            raise ValueError(
                "TransientJob supports Cartesian 2D/3D acoustic, elastic, poroelastic and coupled physics; axisymmetric acoustic, elastic, poroelastic and coupled jobs require 2D"
            )
        if _imported_method(sim) not in {"", "galerkin"}:
            raise ValueError(
                "TransientJob requires the default discretization. Remove the override."
            )
        if physics == "anisotropic_acoustic" and (sim.dimension != 2 or axisymmetric):
            raise ValueError("Anisotropic acoustics requires Cartesian 2D")
        if physics in {"poroelastic", "coupled_aep"} and axisymmetric:
            boundaries: tuple[str, ...] = ("sponge", "impedance2", "gravity_surface")
            if any(
                condition.lower().startswith(boundaries)
                for bc in sim.BCs
                for condition in bc.to_fs().get("conditions", [])
            ):
                raise ValueError(
                    "Axisymmetric Biot absorption supports stretch PML and characteristic impedance"
                )
        if self.time.adapt is not None:
            if self.time.adapt.elastic_modes is not None and physics in {
                "acoustic",
                "poroelastic",
            }:
                raise ValueError("adapt.elastic_modes requires elastic volumes")
            adaptive_physics = {"acoustic", "elastic", "coupled"}
            if method == "central_difference":
                adaptive_physics.add("poroelastic")
                if self.time.regional is not None:
                    adaptive_physics.add("coupled_aep")
            if (
                physics not in adaptive_physics
                or axisymmetric
                or (not explicit and sim.dimension != 2)
            ):
                allowed = ", ".join(sorted(adaptive_physics))
                dimensions = "2D/3D" if explicit else "2D"
                raise ValueError(
                    f"Wavefield adaptation requires Cartesian {dimensions} physics ({allowed})"
                )
            if self.checkpoint.stride > 0:
                raise ValueError("Wavefield adaptation does not support checkpointing")
            if self.restart is not None:
                raise ValueError("Wavefield adaptation does not support restart")
            if (
                method not in {"central_difference", "central_difference4"}
                and _transient_attenuation_model(sim.model) != "none"
            ):
                raise ValueError(
                    "Wavefield adaptation does not transfer attenuation histories"
                )
            for bc in getattr(sim, "BCs", []):
                conditions = [str(c).lower() for c in bc.to_fs().get("conditions", [])]
                has_pml = any(c.startswith("pml") for c in conditions)
                if not explicit and (
                    has_pml or any(c.startswith("sponge") for c in conditions)
                ):
                    raise ValueError(
                        "Wavefield adaptation requires boundaries without PML or sponge histories"
                    )
                if explicit and method != "central_difference" and has_pml:
                    raise ValueError(
                        "Wavefield adaptation with stretch PML requires central_difference"
                    )
        attenuation = _transient_attenuation_model(sim.model)
        if explicit and (self.restart is not None or self.checkpoint.stride):
            if reduced:
                raise ValueError("Explicit checkpoint and restart require volume waves")
            if (
                method in {"central_difference", "central_difference4"}
                and physics != "anisotropic_acoustic"
                and attenuation == "gsls"
            ):
                raise ValueError(
                    "Explicit centered GSLS histories cannot be checkpointed"
                )
        stretching_pml = any(
            condition.lower().startswith("pml")
            for bc in sim.BCs
            for condition in bc.to_fs().get("conditions", [])
        )
        if (
            physics == "anisotropic_acoustic"
            and method == "central_difference4"
            and stretching_pml
        ):
            raise ValueError(
                "Fourth-order centered anisotropic acoustics requires sponge or impedance absorption"
            )
        if (
            self.time.rho_infinity is not None
            and self.time.rho_infinity < 1
            and (stretching_pml or attenuation == "gsls")
        ):
            raise ValueError(
                "Stretching PML and GSLS require generalized-alpha rho_infinity=1"
            )
        if method == "explicit_generalized_alpha" and (
            stretching_pml or attenuation != "none"
        ):
            raise ValueError(
                "Explicit generalized-alpha excludes stretch PML and attenuation histories"
            )
        if method == "rk4" and physics in {"coupled", "coupled_aep"}:
            if attenuation != "none" or stretching_pml:
                raise ValueError(
                    "Coupled RK4 requires no GSLS attenuation or stretching PML"
                )
        if physics == "poroelastic" and attenuation != "none":
            raise ValueError("Transient poroelastic frame attenuation is unavailable")
        if attenuation == "gsls":
            if (
                physics != "anisotropic_acoustic"
                and self.time.uses_multiple_shifts
                and (
                    method not in {"radau5", "gauss6", "radau7", "gauss8"}
                    or physics not in {"acoustic", "elastic", "coupled"}
                )
            ):
                raise ValueError(
                    "Multi-shift gsls requires Radau-5/7 or Gauss-6/8 with "
                    "acoustic, elastic, or coupled acoustic–elastic physics"
                )
            # Sauce relaxes the axisymmetric hoop strain of azimuthal mode 0 only.
            if axisymmetric and physics != "acoustic" and angular_order:
                raise ValueError(
                    "gsls attenuation in axisymmetric elastic or coupled models requires azimuthal mode 0"
                )
            if self.time._custom_newmark:
                raise ValueError(
                    "gsls attenuation requires average-acceleration Newmark, Gauss or Radau"
                )
            # PML with gsls is composed in the solver (Sauce gsls-pml-qpqs change); no SDK gate.
        adapt = getattr(sim.mesh, "adapt", None)
        frequency = getattr(adapt, "f_adapt", None)
        if frequency is not None:
            from frequensolve.units import _scalar_in_units

            frequency = _scalar_in_units(frequency, "Hz", "f_adapt")
        if frequency is None or not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(
                "TransientJob requires a positive mesh bandwidth: set "
                "TimeIntegration(..., f_max=<Hz>) or mesh.set_adapt(..., f_adapt=<Hz>)"
            )
        projection = _transient_projection(sim)
        if self.time.adapt is not None and projection:
            raise ValueError("Wavefield adaptation does not support projected outputs")
        if angular_order and projection:
            raise ValueError(
                "Azimuthal acoustic modes do not support Helmholtz projection"
            )
        projection = projection or sim.extra.get("helmholtz_projection", {}).get(
            "field", "velocity"
        )
        for output in self.outputs.vtk:
            _validate_paraview(
                output.to_fs(), projection=projection, azimuthal_mode=angular_order
            )
        if self.k_list is not None or self.f_list:
            raise ValueError("TransientJob does not accept frequencies or wavenumbers")
        for bc in sim.BCs:
            payload = bc.to_fs()
            if any(c.startswith("pml") for c in payload.get("conditions", [])):
                if (
                    physics == "poroelastic"
                    and not axisymmetric
                    and method
                    not in {"central_difference", "rk4", "imex4", "generalized_alpha"}
                    and not self.time.uses_multiple_shifts
                ):
                    raise ValueError(
                        "Transient poroelastic PML requires central_difference, RK4, IMEX4, or a higher-order collocation method"
                    )
                if self.time._custom_newmark:
                    raise ValueError(
                        "Transient PML requires average-acceleration Newmark, Gauss or Radau"
                    )
        acquisition = getattr(sim, "acquisition", None)
        if acquisition is not None:
            from frequensolve.seismic.transient_validation import (
                validate_transient_acquisition,
            )

            validate_transient_acquisition(
                acquisition, dt=cast(float, time.dt), project_path=sim.project_path
            )
            if (
                acquisition.source_signature is not None
                or acquisition.boundary_loadings
            ):
                raise ValueError(
                    "TransientJob uses TimeFunction; spectral signatures and boundary loadings are unsupported"
                )
            count = acquisition.known_source_field_count()
            if (
                acquisition.max_batch is not None
                and count is not None
                and count > acquisition.max_batch
            ):
                raise ValueError(
                    "All transient encoded sources must fit in one acquisition batch"
                )
            geometry = acquisition.source_geometry
            kinds = (
                self._validate_source_signatures(geometry, physics)
                if geometry is not None
                else set()
            )
            if (
                acquisition.source_encoding is not None
                and acquisition.source_encoding.filters is not None
                and attenuation == "gsls"
                and physics not in {"elastic", "poroelastic"}
                and kinds & {"isotropic_moment", "monopole"}
            ):
                raise ValueError(
                    "Filtered acoustic isotropic moments with GSLS are unsupported; use pressure_monopole or lossless media"
                )
            if angular_order and kinds - {
                None,
                "scalar",
                "monopole",
                "volume_injection",
                "pressure_monopole",
                "isotropic_moment",
            }:
                raise ValueError(
                    "Azimuthal acoustic modes require scalar or volume-injection sources"
                )
            for group in acquisition.receiver_groups:
                group.resolve_expressions(sim.export_context())
                _validate_fields(
                    {
                        "device": {
                            "_type": type(group.device).__name__,
                            "components": [c.to_fs() for c in group.device.components],
                        }
                    },
                    projection=projection,
                    azimuthal_mode=angular_order,
                )
        for field in self.outputs.wavefields:
            _validate_fields(
                field.to_fs(), projection=projection, azimuthal_mode=angular_order
            )

    def _restart_path(self) -> Path | None:
        if self.restart is None:
            return None
        path = Path(self.restart).expanduser()
        return path if path.is_absolute() else self._result_path / path

    def restart_step(self, task: Any = 1) -> int:
        """Read the completed step from a compatible checkpoint directory."""
        path = self._restart_path()
        if path is None:
            return 0
        if self.time.method_name in _EXPLICIT_SCHEMES:
            return self._explicit_restart_step(path, task)
        if self.n_modes is not None:
            # Sauce checks the checkpoint's azimuthal-mode identity on restart.
            path = path / "modes" / f"mode_{self.mode_for_task(task):06d}"
        with h5py.File(path / "newmark_manifest_R00000.h5", "r") as h5:
            layout = np.asarray(h5["layout"][()]).reshape(-1)
            scheme = np.asarray(h5["scheme"][()]).reshape(-1)
            theta_0 = (
                float(np.asarray(h5["theta_0"][()]).item()) if "theta_0" in h5 else 0.0
            )
            theta_min = (
                float(np.asarray(h5["theta_min"][()]).item())
                if "theta_min" in h5
                else theta_0
            )
        if (
            layout.shape != (4,)
            or scheme.shape != (6,)
            or layout[0] != 2
            or layout[1] != 0
            or layout[2] != _CHECKPOINT_METHOD_IDS[self.time.method_name]
        ):
            raise ValueError("Invalid time-integration restart manifest")
        time = self.resolved_time
        expected_theta = time.theta_0
        if not np.isclose(
            theta_0, expected_theta, rtol=float(64 * np.finfo(float).eps), atol=0
        ):
            raise ValueError("Restart theta_0 differs from this job")
        if not np.isclose(
            theta_min,
            time._theta_min,
            rtol=float(64 * np.finfo(float).eps),
            atol=0,
        ):
            raise ValueError("Restart lower fitting angle differs from this job")
        step = int(layout[3])
        expected = [
            time.start + step * cast(float, time.dt),
            time.start,
            time.actual_end,
            cast(float, time.dt),
            *time._checkpoint_coefficients(),
        ]
        if not 0 <= step <= time.steps or not np.allclose(
            scheme, expected, rtol=float(64 * np.finfo(float).eps), atol=0
        ):
            raise ValueError(
                "Restart interval, step or integration method differs from this job"
            )
        return step

    def _explicit_restart_step(self, path: Path, task: Any) -> int:
        """Read the step of an explicit ``explicit_state.h5`` checkpoint.

        Sauce publishes one container per checkpoint directory (per azimuthal
        mode under ``modes/mode_XXXXXX``), replaced atomically at every
        checkpoint, so it always holds the latest accepted state. Its
        ``/layout`` is ``[version, step, ranks, dimension]`` and its
        ``/scheme`` is ``[start, end, dt, beta, gamma]``. A fixed-mesh run may
        extend the end time; Sauce checks the integrator coefficients and the
        partition when it opens the container.
        """
        if self.n_modes is not None:
            path = path / "modes" / f"mode_{self.mode_for_task(task):06d}"
        container = path / _EXPLICIT_STATE_FILE
        if not container.is_file():
            raise FileNotFoundError(
                f"Explicit restart requires {container}, the checkpoint a "
                "TransientJob with a checkpoint stride writes"
            )
        try:
            with h5py.File(container, "r") as h5:
                layout = np.asarray(h5["layout"][()]).reshape(-1)
                scheme = np.asarray(h5["scheme"][()], dtype=float).reshape(-1)
        except (OSError, KeyError) as exc:
            raise ValueError(
                f"Invalid explicit restart container {container}: {exc}"
            ) from exc
        if layout.shape != (4,) or scheme.shape != (5,):
            raise ValueError(f"Invalid explicit restart container {container}")
        version, step, ranks, dimension = (int(value) for value in layout)
        if version != _EXPLICIT_STATE_VERSION:
            raise ValueError(
                f"Explicit restart container {container} has format version "
                f"{version}; this SDK reads version {_EXPLICIT_STATE_VERSION}"
            )
        simulation = self.effective_simulation
        if dimension != simulation.dimension:
            raise ValueError(
                f"Explicit restart container {container} is {dimension}D; "
                f"this job is {simulation.dimension}D"
            )
        if ranks < 1:
            raise ValueError(f"Invalid explicit restart container {container}")
        time = self.resolved_time
        tolerance = float(64 * np.finfo(float).eps)
        saved_start, saved_end, saved_dt = (float(value) for value in scheme[:3])
        if not np.isclose(saved_start, time.start, rtol=tolerance, atol=0):
            raise ValueError(
                f"Explicit restart starts at {saved_start:g} s; this job starts "
                f"at {time.start:g} s"
            )
        if time.dt is not None and not np.isclose(
            saved_dt, time.dt, rtol=tolerance, atol=0
        ):
            raise ValueError(
                f"Explicit restart time step {saved_dt:g} s differs from this "
                f"job's {time.dt:g} s"
            )
        # A CFL-chosen step is known only after the solver's mesh setup.
        end = time.actual_end if time.dt is not None else time.end
        if saved_end > end * (1 + tolerance):
            raise ValueError(
                f"Explicit restart interval ends at {saved_end:g} s, after this "
                f"job's end {end:g} s"
            )
        if step < 0 or (time.dt is not None and step > time.steps):
            raise ValueError(
                f"Explicit restart step {step} is outside this job's interval"
            )
        return step

    def _external_input_fingerprint(self) -> Any:
        try:
            return self._refresh_external_input_fingerprint(require_inputs=True)
        except FileNotFoundError:
            # A removed checkpoint copy cannot change committed output, so the
            # digest recorded at save keeps identifying the resumed run.
            recorded = getattr(self, "_external_input_fingerprint_cache", None)
            if recorded is None:
                raise
            return dict(recorded)

    def _refresh_external_input_fingerprint_for_save(self) -> None:
        # Snapshot the submitted operator before an external file can be
        # replaced. Publish it only when this attempt produces traces.
        self._submitted_source_basis = self._recording_basis()
        try:
            self._external_input_fingerprint()
        except FileNotFoundError:
            self._external_input_fingerprint_cache = None

    def _recording_basis(self) -> dict[str, str | None] | None:
        if (
            not self.outputs.trace_enabled
            or self.control_sensitivities is not None
            or self.n_modes is not None
        ):
            return None
        from frequensolve.seismic._source_basis import source_basis

        acquisition = getattr(self.effective_simulation, "acquisition", None)
        return source_basis(acquisition) if acquisition is not None else None

    def _input_fingerprint_payload(self) -> dict:
        controls = self.control_sensitivities or {}
        inputs = {
            key: self._path_content_fingerprint(Path(value))
            for key, value in controls.items()
            if key in {"observed", "current"}
        }
        regularization = controls.get("Regularization") or {}
        for key in _REGULARIZATION_INPUTS:
            if key in regularization:
                inputs[f"regularization_{key}"] = self._path_content_fingerprint(
                    Path(regularization[key])
                )
        path = self._restart_path()
        if path is None:
            return inputs
        if self.checkpoint.stride:
            target = Path(self.checkpoint.path)
            if not target.is_absolute():
                target = self._result_path / target
            if target.resolve() == path.resolve():
                raise ValueError(
                    "Copy restart inputs or choose another checkpoint path; restart inputs must remain immutable"
                )
        for task in range(1, self.n_tasks + 1):
            self.restart_step(task)
        inputs["restart"] = self._path_content_fingerprint(path)
        return inputs

    def with_restart(
        self, path: str | Path, *, name: str | None = None
    ) -> TransientJob:
        """Return a job resuming this interval from an existing checkpoint copy."""
        restart_path = Path(_path(path, "restart")).expanduser()
        if not restart_path.is_absolute():
            restart_path = self._result_path / restart_path
        if not restart_path.is_dir():
            raise FileNotFoundError(restart_path)
        job = copy.copy(self)
        job.outputs = copy.deepcopy(self.outputs)
        resolved = self.resolved_time
        if resolved.dt != self.time.dt:
            job.time = resolved
        job.restart = str(restart_path.resolve())
        if name is not None:
            job.name = name
            job._file = None
            job._job_id = None
        job._external_input_fingerprint_cache = None
        job.validate_outputs()
        job._input_fingerprint_payload()
        return job

    @property
    def result_manifest_file(self) -> Path:
        return self.task_manifest_file(1)

    @property
    def run_metadata(self) -> RunMetadata:
        """Return solver and Python metadata, including transient artifacts.

        A single-trajectory run commits its artifacts as the ``transient``
        operation; an azimuthal-mode run commits them per task.
        """

        return RunMetadata.read(
            self._result_path,
            tasks=range(1, self.n_tasks + 1),
            operations=("transient",) if self.n_modes is None else (),
        )

    def _control_artifact(self, name: str) -> Path:
        result = self.operation_result()
        for artifact in result.artifacts:
            if artifact.id == name:
                return artifact.path
        raise FileNotFoundError(f"Transient job did not publish {name}")

    @property
    def control_gradient_file(self) -> Path:
        """Return the committed property-mesh covector artifact."""
        return self._control_artifact("control_gradient")

    @property
    def control_objective_value(self) -> float:
        """Read the committed objective: the trace misfit plus any native regularization."""
        with h5py.File(self._control_artifact("control_objective"), "r") as file:
            return float(file["value"][()])

    @property
    def control_objective_terms(self) -> dict[str, Any]:
        """Return the committed objective and its parts.

        ``value`` is the objective; ``misfit`` the trace term and
        ``regularization`` the native model regularization of a
        ``Regularization`` request (zero without one).
        ``regularization_in_gradient`` tells whether the covector holds the
        regularization gradient (Tikhonov) or the data term only (TV/TGV).
        """
        with h5py.File(self._control_artifact("control_objective"), "r") as file:
            value = float(file["value"][()])
            if "regularization" not in file:
                return {
                    "value": value,
                    "misfit": value,
                    "regularization": 0.0,
                    "regularization_in_gradient": False,
                }
            return {
                "value": value,
                "misfit": float(file["misfit"][()]),
                "regularization": float(file["regularization"][()]),
                "regularization_in_gradient": bool(
                    file["regularization_in_gradient"][()]
                ),
            }

    @property
    def control_regularization_context(self) -> Path:
        """Return the regularization context this job prepared (no ``context`` given)."""
        return self._control_artifact("regularization_context")

    @staticmethod
    def _payload_for_layout(
        payload: Any, *, source: Any, target: Any, source_projects: Any = ()
    ) -> Any:
        data = BaseJob._payload_for_layout(
            payload, source=source, target=target, source_projects=source_projects
        )
        if payload.get("Time", {}).get("restart"):
            data["Time"]["restart"]["path"] = str(
                target.job_dir / "inputs" / "transient_restart"
            )
        return data

    def remote_input_files(self, remote_project: Any) -> Any:
        files = super().remote_input_files(remote_project)
        restart = self._restart_path()
        if restart is not None:
            for task in range(1, self.n_tasks + 1):
                self.restart_step(task)
            target = (
                self._saved_layout().with_project(remote_project).job_dir
                / "inputs"
                / "transient_restart"
            )
            files.extend(
                (path, target / path.relative_to(restart))
                for path in sorted(restart.rglob("*"))
                if path.is_file()
            )
        return files

    def operation_result(self, *, result_path: Any = None, task: Any = 1) -> Any:
        """Read a committed result and require the current saved input digests.

        A rebuilt job that was never saved in this session is saved first, as
        submitting it would, so its identity is that of the job JSON it
        writes: an unchanged job reopens its completed result, a changed one
        no longer matches it.
        """
        # Bind (and if needed write) the saved documents before reading them.
        expected = self._artifact_contract_fingerprints()
        saved_inputs = (
            json.loads(self.job_file.read_text())
            .get("artifact_contract", {})
            .get("external_inputs")
        )
        if saved_inputs != self._external_input_fingerprint():
            raise ValueError("Restart inputs changed since the job was saved")
        root = self._result_path if result_path is None else result_path
        mode = self.mode_for_task(task)
        result: Any
        if self.n_modes is None:
            result = load_operation_result(root, "transient")
        else:
            result = TaskResult.read(
                self.task_manifest_file(task, result_path=root), result_path=root
            )
            partition = result.partition
            if (
                partition.task != task
                or partition.task_count != self.n_tasks
                or partition.azimuthal_mode != mode
            ):
                raise ValueError(
                    "Transient result angular partition does not match this task"
                )
        candidates = [expected] if expected is not None else []
        candidates.extend(self.downloaded_task_fingerprints())
        if not result.successful:
            raise ValueError("Transient result is failed; resubmit the job to rerun it")
        if not candidates:
            raise ValueError(
                "Transient result cannot be matched to the saved job inputs: "
                "the job changed since it was saved, or it cannot be saved; "
                "save it (job.save()) and resubmit it to rerun"
            )
        if not any(
            all(
                k in p and result.fingerprints.get(k) == p[k]
                for k in ("job", "simulation", "outputs")
            )
            for p in candidates
        ):
            raise ValueError(
                "Transient result does not match the saved job inputs; "
                "resubmit the job to rerun it"
            )
        return result

    @property
    def traces(self) -> Any:
        from frequensolve.seismic.transient import TransientOutputHandle

        return TransientOutputHandle(self, "simulated_traces")

    @property
    def wavefields(self) -> Any:
        from frequensolve.seismic.transient import TransientOutputHandle

        return TransientOutputHandle(self, "sampled_wavefield")

    def results_exist(self) -> bool:
        return all(
            self._task_results_exist(task) for task in range(1, self.n_tasks + 1)
        )

    def _task_results_exist(self, task: Any) -> bool:
        try:
            result = self.operation_result(task=task)
            for artifact in result.artifacts:
                if (
                    not artifact.path.is_file()
                    or artifact.path.stat().st_size != artifact.bytes
                ):
                    return False
            expected_series = {
                f"visualization-series:{output.name}"
                for output in self.outputs.vtk
                if output.extra.get("execute_on", "solve") != "none"
            }
            if not expected_series.issubset({a.id for a in result.artifacts}):
                return False
            spectra = {
                (a.role, a.id)
                for a in result.artifacts
                if a.schema == "fs-time-spectra-1"
            }
            expected_roles = set()
            if self.outputs.trace_enabled:
                acquisition = cast(
                    "SeismicSimulation", self.effective_simulation
                ).acquisition
                if acquisition is not None and acquisition.receiver_groups:
                    traces = self.outputs.traces
                    if "frequencies_hz" in traces.extra and not any(
                        role == "receiver_spectra" for role, _ in spectra
                    ):
                        return False
                    if not _spectra_only(traces):
                        expected_roles.add("simulated_traces")
            time_wavefields = set()
            for output in self.outputs.wavefields:
                if "frequencies_hz" in output.extra:
                    family = (Path(output.path) / output.name).as_posix()
                    if (
                        "wavefield_spectra",
                        f"wavefield:{family}/spectra",
                    ) not in spectra:
                        return False
                if not _spectra_only(output):
                    time_wavefields.add(output.name)
            if time_wavefields:
                expected_roles.add("sampled_wavefield")
            actual_roles = {
                a.role
                for a in result.artifacts
                if a.schema in ("fs-time-step-1", "fs-time-steps-1")
            }
            if not expected_roles.issubset(actual_roles):
                return False
            for handle in (self.traces, self.wavefields):
                if any(
                    a.schema in ("fs-time-step-1", "fs-time-steps-1")
                    and a.role == handle.role
                    for a in result.artifacts
                ):
                    data = handle.open(
                        mode=(
                            self.mode_for_task(task)
                            if self.n_modes is not None
                            else None
                        )
                    )
                    if (
                        handle.role == "sampled_wavefield"
                        and not time_wavefields.issubset(data.groups)
                    ):
                        return False
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def is_task_current(
        self, task: Any, *, state: Any = None, manifest: Any = None
    ) -> bool:
        state = self.run_state() if state is None else state
        if self.n_modes is not None:
            return 1 <= task <= self.n_tasks and self._task_results_exist(task)
        return (
            task == 1
            and state.get("fingerprint") == self.fingerprint()
            and (
                not state.get("source_basis")
                or state["source_basis"] == self._recording_basis()
            )
            and state.get("status") in {"completed", "skipped"}
            and self.results_exist()
        )

    def current_tasks(self) -> Any:
        return [
            task for task in range(1, self.n_tasks + 1) if self.is_task_current(task)
        ]

    def is_run_current(self) -> Any:
        return len(self.current_tasks()) == self.n_tasks

    def task_policy_fingerprint(self, task: Any, policy: Any = None) -> Any:
        return self.task_fingerprint(task)

    def plan_tasks(
        self,
        *,
        skip_policy: Any = None,
        reuse: Any = False,
        force: Any = False,
        apply: Any = False,
        residual: Any = None,
        ignore_solver_options: Any = None,
    ) -> Any:
        policy = SkipPolicy.from_value(
            skip_policy,
            residual=residual,
            ignore_solver_options=ignore_solver_options,
            reuse=False,
        )
        if policy.accept_failed or policy.ignore_solver_options:
            raise ValueError(
                "TransientJob supports strict or forced reruns; partial trajectories cannot be reused"
            )
        current = [] if force or policy.force else self.current_tasks()
        pending = [task for task in range(1, self.n_tasks + 1) if task not in current]
        removed = False
        if apply:
            for task in pending:
                path = self.task_manifest_file(task)
                path.with_name("progress.json").unlink(missing_ok=True)
                if path.exists():
                    path.unlink()
                    removed = True
        return TaskRunPlan(
            pending_indices=[task - 1 for task in pending],
            current_tasks=current,
            strict_current_tasks=current,
            reused_tasks=[],
            accepted_tasks=[],
            accepted_failed_tasks=[],
            skipped_task_records=[
                {
                    "task": task,
                    "status": "current",
                    "fingerprint": self.task_fingerprint(task),
                }
                for task in current
            ],
            skip_policy=policy,
            removed_stale_outputs=removed,
        )

    def task_run_plan(self, **kwargs: Any) -> Any:
        return self.plan_tasks(apply=True, **kwargs)

    def write_run_state(self, status: Any = "completed", **extra: Any) -> Any:
        if self.n_modes is not None:
            return self._write_modal_run_state(status, **extra)
        complete = status in {"completed", "skipped"} and self.results_exist()
        if status in {"completed", "skipped"} and not complete:
            status = "failed"
        failed = status in {"failed", "cancelled", "timeout"}
        payload = {
            "schema": "frequensolve-python-run-1",
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fingerprint": self.fingerprint(),
            "fingerprint_payload": self.fingerprint_payload(),
            "tasks": [
                {
                    "task": 1,
                    "frequency": None,
                    "status": (
                        "succeeded" if complete else ("failed" if failed else "not_run")
                    ),
                    "complete": complete,
                    "fingerprint": self.task_fingerprint(1),
                    "path": str(self.result_manifest_file),
                }
            ],
            "task_summary": {
                "total": 1,
                "complete": int(complete),
                "succeeded": int(complete),
                "failed": int(failed),
                "not_run": int(not complete and not failed),
            },
        }
        records = extra.get("tasks") or []
        if records:
            payload["tasks"][0] = {**records[0], **payload["tasks"][0]}
        payload.update(
            {
                k: v
                for k, v in extra.items()
                if k not in {"status", "tasks", "fingerprint", "task_summary"}
            }
        )
        if (
            complete
            and self.outputs.trace_enabled
            and self.control_sensitivities is None
        ):
            # Reuse must never stamp today's weights onto yesterday's traces.
            if status == "skipped":
                basis = self.run_state().get("source_basis")
            else:
                basis = (
                    getattr(self, "_submitted_source_basis", None)
                    or self._recording_basis()
                )
            if basis is not None:
                payload["source_basis"] = basis
        self._write_json_file(self.run_state_file, payload)
        return self.run_state_file

    def _write_modal_run_state(self, status: Any, **extra: Any) -> Any:
        previous = {
            r.get("task", r.get("task_id", -1) + 1): r for r in extra.pop("tasks", [])
        }
        tasks = []
        for task in range(1, self.n_tasks + 1):
            complete = self._task_results_exist(task)
            record = previous.get(task, {})
            failed = not complete and (
                record.get("status") in {"error", "failed", "cancelled", "timeout"}
            )
            tasks.append(
                {
                    **record,
                    "task": task,
                    "azimuthal_mode": task - 1,
                    "frequency": None,
                    "status": (
                        "succeeded" if complete else ("failed" if failed else "not_run")
                    ),
                    "complete": complete,
                    "fingerprint": self.task_fingerprint(task),
                    "path": str(self.task_manifest_file(task)),
                }
            )
        count = sum(t["complete"] for t in tasks)
        failed_count = sum(t["status"] == "failed" for t in tasks)
        if status in {"completed", "skipped"} and count != self.n_tasks:
            status = "failed"
        payload = {
            **extra,
            "schema": "frequensolve-python-run-1",
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fingerprint": self.fingerprint(),
            "fingerprint_payload": self.fingerprint_payload(),
            "tasks": tasks,
            "task_summary": {
                "total": self.n_tasks,
                "complete": count,
                "succeeded": count,
                "failed": failed_count,
                "not_run": self.n_tasks - count - failed_count,
            },
        }
        self._write_json_file(self.run_state_file, payload)
        return self.run_state_file

    @property
    def results(self) -> Any:
        return (
            {
                task - 1: self.operation_result(task=task)
                for task in range(1, self.n_tasks + 1)
            }
            if self.n_modes is not None
            else self.operation_result()
        )

    def _problem_size_results(self) -> list[tuple[int, Any]]:
        """Return the committed transient results (one per azimuthal mode)."""
        try:
            results = self.results
        except (OSError, ValueError):
            return []
        if isinstance(results, dict):
            return [(index + 1, result) for index, result in results.items()]
        return [(1, results)]

    def frequency_status(self) -> Any:
        """Report trajectories through the common task-status API."""
        if self.n_modes is not None:
            run = self.run_state()
            state = (
                {row["task"]: row for row in run.get("tasks", [])}
                if run.get("fingerprint") == self.fingerprint()
                else {}
            )
            rows = []
            for task in range(1, self.n_tasks + 1):
                current = self.is_task_current(task)
                metadata = state.get(task, {})
                status = "succeeded" if current else metadata.get("status", "not_run")
                if not current and status in {"succeeded", "skipped", "complete"}:
                    status = "not_run"
                rows.append(
                    dict(
                        task=task,
                        azimuthal_mode=task - 1,
                        frequency=None,
                        status=status,
                        current=current,
                        trace_exists=current,
                        trace_file=None,
                        duration_seconds=metadata.get("duration_seconds"),
                        metadata=metadata,
                    )
                )
            return rows
        current = self.is_run_current()
        state = self.run_state()
        metadata = {}
        status = "succeeded" if current else "not_run"
        if state.get("fingerprint") == self.fingerprint():
            records = state.get("tasks") or []
            metadata = records[0] if records else {}
            if not current and state.get("status") in {
                "failed",
                "cancelled",
                "timeout",
            }:
                status = "failed"
        return [
            {
                "task": 1,
                "frequency": None,
                "status": status,
                "current": current,
                "trace_exists": current,
                "trace_file": None,
                "duration_seconds": metadata.get("duration_seconds"),
                "metadata": metadata,
            }
        ]


_FIELD_NAME_KEYS = frozenset(
    {"field", "quantity", "component", "components", "operator", "expression"}
)


def _validate_fields(
    value: Any, *, projection: Any = None, azimuthal_mode: Any = None
) -> Any:
    """Reject harmonic-only receiver operations, including nested expressions."""
    if isinstance(value, Mapping):
        if value.get("_type") in {"ReceiverNode", "PointProbe"}:
            for component in value.get("components", []):
                if (
                    component.get("field")
                    in {
                        "displacement",
                        "velocity",
                        "p_velocity",
                        "s_velocity",
                        "p_displacement",
                        "s_displacement",
                    }
                    and component.get("direction") is None
                ):
                    raise ValueError(
                        "Vector receiver components require a measurement direction; use direction=[1, 0] in 2D"
                    )
        if any(value.get(key) is not None for key in ("transfer", "response")):
            raise ValueError("Transient receiver transfer functions are unsupported")
        # Only field-name strings are checked; nested mappings are reached by
        # recursion, so component names and units never match. Receiver
        # expression field nodes carry their field under "name"; ParaView
        # items use "name" as a label beside "field".
        names = (
            [value["name"]]
            if value.get("kind") == "field"
            and "field" not in value
            and isinstance(value.get("name"), str)
            else []
        )
        for key, child in value.items():
            if key not in _FIELD_NAME_KEYS:
                continue
            if key == "field" and isinstance(child, str) and projection:
                name = child.removeprefix("elastic:")
                allowed = {projection, f"p_{projection}", f"s_{projection}"}
                if projection == "displacement" and (
                    name == "velocity" or name.startswith("velocity_")
                ):
                    raise ValueError(
                        "Native velocity outputs require velocity Helmholtz projection"
                    )
                if name.startswith(
                    ("p_velocity", "s_velocity", "p_displacement", "s_displacement")
                ) and not any(name == f or name.startswith(f + "_") for f in allowed):
                    raise ValueError(
                        "Transient Helmholtz outputs must match helmholtz_projection.field"
                    )
            if isinstance(child, str):
                names.append(child)
            elif isinstance(child, (list, tuple)):
                names.extend(item for item in child if isinstance(item, str))
        for text in (name.lower() for name in names):
            if azimuthal_mode and "velocity" in text:
                raise ValueError(
                    "Positive azimuthal modes support pressure, not vector velocity output"
                )
            if any(word in text for word in ("acceleration", "frequency", "helmholtz")):
                raise ValueError(
                    "Transient receivers require primary or constitutive fields; harmonic velocity/acceleration and spectral recovery are unsupported"
                )
        for child in value.values():
            _validate_fields(
                child, projection=projection, azimuthal_mode=azimuthal_mode
            )
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_fields(
                child, projection=projection, azimuthal_mode=azimuthal_mode
            )


def _validate_paraview(
    output: Any, *, projection: Any = None, azimuthal_mode: Any = None
) -> Any:
    """Validate native time snapshots of fields, material properties and mesh info."""
    if output.get("writer", {}).get("format", "vtu") not in {"vtu", "xdmf", "xmf"}:
        raise ValueError("Transient ParaView output supports VTU and XDMF only")
    if output.get("target", {}).get("kind", "volume") not in {"volume", "surface"}:
        raise ValueError(
            "Transient ParaView output requires a volume or surface target"
        )
    if output.get("source", {}).get("kind", "solution") != "solution":
        raise ValueError("Transient ParaView output requires source.kind='solution'")
    if output.get("post_process"):
        raise ValueError("Transient ParaView output does not support post_process")
    if output.get("execute_on", "solve") not in {"solve", "final", "initial", "none"}:
        raise ValueError("Transient ParaView output uses the TimeOutput schedule")
    items = output.get("items", [])
    fields = output.get("fields", [])
    if not items and not fields and not output.get("properties"):
        raise ValueError(
            "Transient ParaView output requires explicit fields or properties"
        )
    for item in items:
        if any(part in {"im", "imag", "imaginary"} for part in item.get("parts") or []):
            raise ValueError(
                "Transient ParaView fields are real; imaginary output is unsupported"
            )
    _validate_fields(items, projection=projection, azimuthal_mode=azimuthal_mode)
    for field in fields:
        _validate_fields(
            {"field": field}, projection=projection, azimuthal_mode=azimuthal_mode
        )


def _transient_attenuation_model(model: Any) -> str:
    """Return the attenuation law a transient run applies: ``"gsls"`` or ``"none"``.

    Kjartansson, including the solver default an unset law resolves to, is a
    frequency-domain law; transient runs ignore it and propagate without
    attenuation. Validation reports that as a notice
    (``model.attenuation.ignored``), so a model file stays usable in both job
    types. Unknown law names are rejected.
    """
    name = getattr(model, "attenuation_model", None)
    if name is None or _normalize_model(name) != "gsls":
        return "none"
    build = getattr(model, "_attenuation_config", None)
    config = build() if callable(build) else None
    if config is not None:
        config.validate()
    return "gsls"


def _transient_projection(simulation: Any) -> Any:
    """Validate the native elastic Helmholtz configuration used by time outputs."""
    config = simulation.extra.get("helmholtz_projection", {})
    if not isinstance(config, Mapping):
        raise ValueError("helmholtz_projection must be a mapping")
    if not config:
        return None
    if "part" in config:
        raise ValueError(
            "TransientJob requires helmholtz_projection.parts to preserve the native field"
        )
    field = config.get("field", "displacement")
    if field not in {"displacement", "velocity"}:
        raise ValueError("helmholtz_projection.field must be displacement or velocity")
    if (
        field == "displacement"
        and simulation.physics.removesuffix("_axisym") != "elastic"
    ):
        raise ValueError(
            "Transient displacement Helmholtz projection requires standalone elastic physics"
        )
    if config.get("s_projection", "complement") != "complement":
        raise ValueError(
            "Transient Helmholtz output supports s_projection='complement' only"
        )
    if not (config.get("enabled", False) or config.get("parts")):
        return None
    parts = config.get("parts")
    if (
        not isinstance(parts, (list, tuple))
        or not parts
        or len(set(parts)) != len(parts)
        or set(parts) - {"p", "s"}
    ):
        raise ValueError("helmholtz_projection.parts must select unique p/s parts")
    return field
