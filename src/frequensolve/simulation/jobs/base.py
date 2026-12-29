"""Base job classes shared by FrequenSolve simulation workflows.

``BaseJob`` and the accompanying layout/record dataclasses provide the common
project paths, frequency metadata, output validation, serialization hooks, and
run-state mixins used by concrete forward and imaging jobs.
"""

import copy
import functools
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Union, cast

import numpy as np

from frequensolve.geometry.frame import _frames_in_scope
from frequensolve.simulation.jobs.artifacts import JobArtifactMixin
from frequensolve.simulation.jobs.records import JobRecordMixin
from frequensolve.simulation.jobs.remote import JobRemoteMixin
from frequensolve.simulation.jobs.run_state import JobRunStateMixin, SkipPolicy
from frequensolve.simulation.jobs.serialization import JobSerializationMixin
from frequensolve.simulation.jobs.timings import JobTimingMixin
from frequensolve.simulation.outputs import (
    JobOutputs,
    Output,
    OutputUnits,
    TraceOutput,
)
from frequensolve.simulation.overrides import (
    expand_simulation_override_paths,
    merge_simulation_overrides,
    simulation_reference_path,
)
from frequensolve.simulation.simulation import BaseSimulation
from frequensolve.units import (
    UnitInputs,
    UnitReport,
    _frequencies_in_hz,
    _is_dataclass_instance,
    check_units,
    is_quantity,
    unit_expression,
    ureg,
    using_unit_defaults,
)
from frequensolve.util.mixins import ExportContext
from frequensolve.util.store import SimulationStore

__all__ = [
    "JobLayout",
    "JobRecord",
    "BaseJob",
    "SkipPolicy",
]


@dataclass(frozen=True)
class JobLayout:
    """Canonical project paths described by a saved job payload.

    Args:
        project: Project root that owns simulations, jobs, logs, and results.
        simulation_name: Name of the serialized simulation.
        job_name: Name of the job.
        simulation_relpath: Optional project-relative path to the simulation
            JSON. Defaults to the standard project layout when omitted.
        result_relpath: Optional project-relative result directory. Defaults to
            the standard project layout when omitted.
        job_file_name: Optional serialized job filename.
    """

    project: Path
    simulation_name: str
    job_name: str
    simulation_relpath: Optional[Path] = None
    result_relpath: Optional[Path] = None
    job_file_name: Optional[str] = None

    @classmethod
    def from_job(cls, job: "BaseJob", project: Union[str, Path]) -> "JobLayout":
        """Create a default project layout for an in-memory job.

        Args:
            job: Job whose simulation and job names define the layout.
            project: Project root for the layout.

        Returns:
            Layout using the standard project-relative directories.
        """

        return cls(
            project=Path(project),
            simulation_name=job.simulation.name,
            job_name=job.name,
        )

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        job_file: Optional[Union[str, Path]] = None,
    ) -> "JobLayout":
        """Build a layout from paths explicitly stored in a job JSON.

        Args:
            payload: Serialized job payload containing ``project_path``,
                ``simulation``, ``name``, and optional ``result_path``.
            job_file: Optional path to the job JSON being read.

        Returns:
            Layout preserving the payload's relative path choices.
        """

        project = Path(payload["project_path"])
        job_name = str(payload["name"])
        simulation_path = simulation_reference_path(
            payload["simulation"], job_file=Path(job_file) if job_file else None
        )
        simulation_relpath = cls._project_relative(simulation_path, project)
        simulation_name = cls._layout_name(
            simulation_path.stem,
            field="simulation",
        )
        result_path = payload.get("result_path")
        result_relpath = (
            cls._project_relative(result_path, project)
            if result_path is not None
            else None
        )
        return cls(
            project=project,
            simulation_name=simulation_name,
            job_name=job_name,
            simulation_relpath=simulation_relpath,
            result_relpath=result_relpath,
            job_file_name=Path(job_file).name if job_file is not None else None,
        )

    def with_project(self, project: Union[str, Path]) -> "JobLayout":
        """Return the same relative layout rooted at another project path.

        Args:
            project: New project root.

        Returns:
            Copy of this layout with all relative paths resolved under
            ``project``.
        """

        return JobLayout(
            project=Path(project),
            simulation_name=self.simulation_name,
            job_name=self.job_name,
            simulation_relpath=self.simulation_relpath,
            result_relpath=self.result_relpath,
            job_file_name=self.job_file_name,
        )

    @property
    def simulation_dir(self) -> Path:
        """Return the directory containing the serialized simulation JSON.

        Returns:
            Absolute simulation directory path.
        """

        return self.simulation_file.parent

    @property
    def simulation_file(self) -> Path:
        """Return the absolute path to the simulation JSON used by the job.

        Returns:
            Simulation JSON path, using either the stored relative path or the
            standard project layout.
        """

        relpath = self.simulation_relpath
        if relpath is None:
            relpath = (
                Path("simulations")
                / self.simulation_name
                / (f"{self.simulation_name}.json")
            )
        return self.project / relpath

    @property
    def job_dir(self) -> Path:
        """Return the directory containing the job JSON, logs, and results.

        Returns:
            Absolute job directory path.
        """

        return self.result_dir.parent

    @property
    def job_file(self) -> Path:
        """Return the absolute path to the serialized job JSON.

        Returns:
            Job JSON path, using the stored filename or ``<job_name>.json``.
        """

        return self.job_dir / (self.job_file_name or f"{self.job_name}.json")

    @property
    def result_dir(self) -> Path:
        """Return the directory where solver outputs for this job are stored.

        Returns:
            Absolute result directory path.
        """

        relpath = self.result_relpath
        if relpath is None:
            relpath = Path("jobs") / self.simulation_name / self.job_name / "results"
        return self.project / relpath

    @property
    def logs_dir(self) -> Path:
        """Return the directory where scheduler and solver logs are stored.

        Returns:
            Absolute logs directory path.
        """

        return self.job_dir / "logs"

    @staticmethod
    def _project_relative(value: Union[str, Path], project: Path) -> Path:
        raw = str(value)
        if not raw or any(character in raw for character in ("\\", "\x00", "\n", "\r")):
            raise ValueError("Job layout path contains an unsafe character")
        path = Path(raw)
        if path.is_absolute():
            try:
                return path.relative_to(project)
            except ValueError:
                return path
        if path == Path() or ".." in path.parts:
            raise ValueError("Job layout relative path must not escape the project")
        return path

    @staticmethod
    def _layout_name(value: Any, *, field: str) -> str:
        name = str(value)
        if (
            not name
            or name in {".", ".."}
            or any(character in name for character in ("/", "\\", "\x00", "\n", "\r"))
        ):
            raise ValueError(f"Job layout {field} contains an unsafe path character")
        return name


@dataclass(frozen=True)
class JobRecord:
    """Recorded local or remote execution location for a job.

    Args:
        site: Site name that staged or ran the job.
        work_dir: Site work directory used as the remote project root.
        project_path: Project root visible to the site.
        job_dir: Directory containing the staged job JSON.
        job_file: Full path to the staged job JSON.
        result_dir: Directory where the site writes solver results.
        logs_dir: Directory where the site writes scheduler or solver logs.
        scheduler_id: Optional scheduler allocation/job id.
        status: Submission or execution status.
        submitted_at: Optional ISO timestamp for submission time.
        updated_at: Optional ISO timestamp for the last record update.
        fingerprint: Optional job fingerprint at submission time.
        fingerprint_payload: Payload used to compute ``fingerprint``.
        site_module: Optional import module used to recreate the site object.
        site_class: Optional class name used to recreate the site object.
        rel_path: Optional site configuration path.
        metadata: Additional site-specific fields.
    """

    site: str
    work_dir: Path
    project_path: Path
    job_dir: Path
    job_file: Path
    result_dir: Path
    logs_dir: Path
    scheduler_id: Optional[str] = None
    status: str = "submitted"
    submitted_at: Optional[str] = None
    updated_at: Optional[str] = None
    fingerprint: Optional[str] = None
    fingerprint_payload: Dict[str, Any] = field(default_factory=dict)
    site_module: Optional[str] = None
    site_class: Optional[str] = None
    rel_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_fs(self) -> Dict[str, Any]:
        """Serialize the run record to the job-record schema.

        Returns:
            JSON-compatible mapping describing the recorded run location.
        """

        payload = {
            "site": self.site,
            "work_dir": str(self.work_dir),
            "project_path": str(self.project_path),
            "job_dir": str(self.job_dir),
            "job_file": str(self.job_file),
            "result_dir": str(self.result_dir),
            "logs_dir": str(self.logs_dir),
            "status": self.status,
            "fingerprint_payload": self.fingerprint_payload,
            "metadata": self.metadata,
        }
        for key in (
            "scheduler_id",
            "submitted_at",
            "updated_at",
            "fingerprint",
            "site_module",
            "site_class",
            "rel_path",
        ):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "JobRecord":
        """Deserialize a run record from a serialized payload.

        Args:
            data: Mapping produced by :meth:`to_fs`.

        Returns:
            ``JobRecord`` with path fields restored as ``Path`` objects.
        """

        return cls(
            site=str(data["site"]),
            work_dir=Path(data["work_dir"]),
            project_path=Path(data["project_path"]),
            job_dir=Path(data["job_dir"]),
            job_file=Path(data["job_file"]),
            result_dir=Path(data["result_dir"]),
            logs_dir=Path(data["logs_dir"]),
            scheduler_id=data.get("scheduler_id"),
            status=str(data.get("status", "submitted")),
            submitted_at=data.get("submitted_at"),
            updated_at=data.get("updated_at"),
            fingerprint=data.get("fingerprint"),
            fingerprint_payload=dict(data.get("fingerprint_payload") or {}),
            site_module=data.get("site_module"),
            site_class=data.get("site_class"),
            rel_path=data.get("rel_path"),
            metadata=dict(data.get("metadata") or {}),
        )

    def with_updates(self, **updates: Any) -> "JobRecord":
        """Return a copy of this record with selected fields replaced.

        Args:
            **updates: Field values to replace in the serialized record.

        Returns:
            Updated ``JobRecord`` instance.
        """

        data = self.to_fs()
        data.update(updates)
        return self.from_fs(data)


def _simulation_unit_defaults(job: Any) -> Any:
    simulation = getattr(job, "simulation", None)
    defaults = getattr(simulation, "unit_defaults", None)
    return defaults() if callable(defaults) else None


def _in_simulation_units(method: Any) -> Any:
    """Run a job method with its simulation's default units in effect."""

    if getattr(method, "_in_simulation_units", False):
        return method

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with (
            using_unit_defaults(_simulation_unit_defaults(self)),
            _frames_in_scope(getattr(self, "simulation", None)),
        ):
            return method(self, *args, **kwargs)

    wrapper._in_simulation_units = True  # type: ignore[attr-defined]
    return wrapper


@dataclass
class BaseJob(
    UnitInputs,
    JobSerializationMixin,
    JobRecordMixin,
    JobArtifactMixin,
    JobRunStateMixin,
    JobTimingMixin,
    JobRemoteMixin,
):
    """Common base class for saved solver jobs.

    ``BaseJob`` owns the job name, simulation reference, frequency list,
    output configuration, serialization, run-state helpers, and artifact
    accessors shared by forward, time-domain, imaging, and FWI workflows.

    Args:
        name: Job name used in project paths and serialized payloads.
        simulation: Simulation object this job runs.
        workflow: Solver workflow identifier.
        f_list: One frequency per solver task, in Hz or as Pint quantities.
            Complex values encode Laplace damping in their imaginary component.
        outputs: Output configuration or output requests for this job.
        k_list: Optional signed physical Fourier wavenumbers for 2.5D jobs.
        k_weights: Optional quadrature weights paired with ``k_list``.
        k_units: Optional units for ``k_list`` and ``k_weights``.
        simulation_overrides: Partial Sauce simulation settings applied only to this job.

    Raises:
        ValueError: If the name, simulation, or frequency list is invalid.
    """

    _unit_inputs = {"f_list": "frequency", "k_list": "wavenumber"}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Every job payload is written with the simulation's default units,
        # including the parts a subclass adds after calling super().to_fs().
        super().__init_subclass__(**kwargs)
        for name in ("to_fs", "validate"):
            own = cls.__dict__.get(name)
            if callable(own):
                setattr(cls, name, _in_simulation_units(own))

    name: str
    simulation: BaseSimulation
    workflow: str
    f_list: List[Union[float, complex]]
    outputs: JobOutputs = field(default_factory=JobOutputs)
    k_list: Optional[List[float]] = None
    k_weights: Optional[List[float]] = None
    k_units: Optional[str] = None
    preserve_task_outputs: bool = field(default=False, kw_only=True)
    """Retain raw task outputs and reuse converged tasks across numerical solver changes."""

    simulation_overrides: Dict[str, Any] = field(default_factory=dict, kw_only=True)
    """Partial solver-JSON settings applied to this job's simulation."""

    _file: Optional[Path] = None
    _job_id: Optional[str] = None
    _result_path_override: Optional[Path] = field(default=None, repr=False)
    _cloud_result_binding: Optional[tuple[str, Path]] = field(default=None, repr=False)

    supports_trace_packing: ClassVar[bool] = True
    """Whether execution sites should run Sauce's trace-packing phase."""

    frequency_independent = False
    """Whether the solver contract omits a physical frequency list."""

    postprocess_only: ClassVar[bool] = False
    """Whether sites run only the solver postprocess step and no frequency tasks."""

    @property
    def max_ranks_per_task(self) -> Optional[int]:
        """Return the solver's limit on MPI ranks for one task, if any."""
        return None

    def __post_init__(self) -> None:
        self.simulation_overrides = expand_simulation_override_paths(
            self.simulation_overrides
        )
        if not isinstance(self.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        if not self.name:
            raise ValueError("BaseJob requires a non-empty name")
        if self.simulation is None:
            raise ValueError("BaseJob requires a simulation")
        frequencies = _frequencies_in_hz(self.f_list)
        if not frequencies and not self.frequency_independent:
            raise ValueError("BaseJob requires at least one frequency")
        self.f_list = frequencies
        for name in ("k_list", "k_weights"):
            values = getattr(self, name)
            if is_quantity(values):
                if self.k_units is None:
                    self.k_units = unit_expression(values.units)
                setattr(self, name, values.to(self.k_units).magnitude)
        self.k_list = self._normalize_optional_real_list(self.k_list, "k_list")
        self.k_weights = self._normalize_optional_real_list(self.k_weights, "k_weights")
        if self.k_weights is not None:
            if self.k_list is None:
                raise ValueError("BaseJob k_weights requires k_list")
            if len(self.k_weights) != len(self.k_list):
                raise ValueError("BaseJob k_weights must match k_list length")
        if self.k_units is not None:
            self.k_units = self._normalize_wavenumber_units(self.k_units)
        if not isinstance(self.outputs, JobOutputs):
            self.outputs = JobOutputs(self.outputs)

    def override_simulation(self, overrides=None, **sections) -> "BaseJob":
        """Update job settings from JSON-path keys or nested simulation sections."""
        overrides = merge_simulation_overrides(
            expand_simulation_override_paths({} if overrides is None else overrides),
            expand_simulation_override_paths(sections),
        )
        self.simulation_overrides = merge_simulation_overrides(
            expand_simulation_override_paths(self.simulation_overrides), overrides
        )
        return self

    def _simulation_overrides_payload(self) -> dict:
        return expand_simulation_override_paths(self.simulation_overrides)

    def _simulation_with_overrides(self, overrides) -> BaseSimulation:
        """Overlay affected sections without exporting unrelated acquisition or control data."""
        if not overrides:
            return self.simulation
        from frequensolve.mesh.boundary_conditions import BoundaryConditions
        from frequensolve.mesh.mesh_manager import MeshManager
        from frequensolve.model.model import ModelBase
        from frequensolve.seismic.acquisition import Acquisition
        from frequensolve.simulation.discretization import Discretization
        from frequensolve.simulation.solver import SolverConfig
        from frequensolve.units import UnitConfig

        simulation: Any = copy.copy(self.simulation)
        simulation.extra = dict(simulation.extra)
        sections: dict[str, tuple[str, Any]] = {
            "Model": ("model", ModelBase),
            "Mesh": ("mesh", MeshManager),
            "Solver": ("solver", SolverConfig),
            "Discretization": ("discretization", Discretization),
            "Acquisition": ("acquisition", Acquisition),
            "BCs": ("BCs", BoundaryConditions),
        }
        unit_keys = {
            "f0",
            "disable_scaling",
            "length_scale",
            "time_scale",
            "mass_scale",
            "Units",
            "units",
        }
        unit_overrides = {}
        for key, value in overrides.items():
            if key in {"name", "project_path", "_type", "schema"}:
                raise ValueError(
                    f"simulation_overrides cannot change simulation identity field {key!r}"
                )
            if key in sections:
                attribute, cls = sections[key]
                original = getattr(simulation, attribute, None)
                if value is None:
                    setattr(simulation, attribute, None)
                    continue
                if (
                    key == "Model"
                    and isinstance(value, Mapping)
                    and set(value) == {"attenuation"}
                    and original is not None
                ):
                    from frequensolve.model.attenuation import AttenuationConfig

                    model = copy.copy(original)
                    current = original._attenuation_config()
                    update = value["attenuation"]
                    attenuation = (
                        None
                        if update is None
                        else AttenuationConfig.from_fs(
                            merge_simulation_overrides(
                                current.to_fs() if current else {}, update
                            )
                        )
                    )
                    model.attenuation_model = attenuation.model if attenuation else None
                    model.reference_frequency = (
                        attenuation.reference_frequency if attenuation else None
                    )
                    model._attenuation_extra = (
                        attenuation.fs_extra() if attenuation else {}
                    )
                    simulation.model = model
                    continue
                payload = original.to_fs() if original is not None else {}
                if isinstance(value, Mapping):
                    payload = merge_simulation_overrides(payload, value)
                else:
                    payload = copy.deepcopy(value)
                load = (
                    Discretization._from_native
                    if cls is Discretization
                    else cls.from_fs
                )
                setattr(simulation, attribute, load(payload))
            elif key in unit_keys:
                unit_overrides[key] = value
            elif key in {
                "physics",
                "dimension",
                "axisymmetric",
                "azimuthal_mode",
                "line_length",
            }:
                # Serialization validates the combination once every override is applied.
                setattr(simulation, key, value)
            elif key == "global_coordinate_system":
                from frequensolve.geometry.frame import CoordinateSystem

                simulation.global_coordinate_system = (
                    None if value is None else CoordinateSystem.from_fs(value)
                )
            elif key == "coordinate_systems":
                from frequensolve.simulation.simulation import (
                    _coerce_named_coordinate_systems,
                )

                simulation.coordinate_systems = _coerce_named_coordinate_systems(value)
                if simulation.model is not None:
                    simulation.model = copy.copy(simulation.model)
                    simulation._bind_model_coordinate_systems()
            else:
                simulation.extra = merge_simulation_overrides(
                    simulation.extra, {key: value}
                )
        if unit_overrides:
            simulation.units = UnitConfig.from_fs(
                merge_simulation_overrides(simulation.units.to_fs(), unit_overrides)
            )
        return simulation

    @property
    def effective_simulation(self) -> BaseSimulation:
        """Return the merged runtime configuration; edit overrides to persist job changes."""
        return self._simulation_with_overrides(self._simulation_overrides_payload())

    @staticmethod
    def _normalize_optional_real_list(
        values: Optional[Iterable[float]], field_name: str
    ) -> Optional[List[float]]:
        if values is None:
            return None
        if isinstance(values, Iterator):
            values = list(values)
        array = np.asarray(values, dtype=float)
        if array.size == 0:
            raise ValueError(f"BaseJob {field_name} must contain at least one value")
        if array.ndim != 1:
            raise ValueError(f"BaseJob {field_name} must be a 1D list")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"BaseJob {field_name} values must be finite")
        return array.tolist()

    @staticmethod
    def _normalize_wavenumber_units(units: str) -> str:
        units = str(units).strip()
        if not units:
            raise ValueError("BaseJob k_units must be a non-empty string")
        try:
            ureg.Quantity(1.0, units).to("1/m")
        except Exception as exc:
            raise ValueError(
                "BaseJob k_units must be valid inverse-length units"
            ) from exc
        return units

    def __iadd__(self, output: Union[Output, Iterable[Output]]) -> "BaseJob":
        self.outputs += output
        return self

    def add_output(self, output: Union[Output, Iterable[Output]]) -> "BaseJob":
        """Add one or more output requests.

        Args:
            output: Single output request or iterable of output requests.

        Returns:
            This job, allowing fluent configuration.
        """

        self += output
        return self

    def output_units(self, **units) -> "BaseJob":
        """Set default units for solver outputs.

        Args:
            **units: Unit overrides accepted by ``OutputUnits``.

        Returns:
            This job, allowing fluent configuration.
        """

        self.outputs.units = OutputUnits(**units)
        return self

    def output_traces(self, path: Union[str, Path] = "traces", **kwargs) -> "BaseJob":
        """Configure receiver trace output for this job.

        Args:
            path: Output directory name or path relative to the job result
                directory.
            **kwargs: Additional ``TraceOutput`` options such as groups,
                components, or frequency selection.

        Returns:
            This job, allowing fluent configuration.
        """

        self.outputs.add(TraceOutput(path=path, **kwargs))
        return self

    def vtk(self, *args, **kwargs) -> "BaseJob":
        """Add a full-domain VTK/ParaView visualization output request.

        Args:
            *args: Positional arguments forwarded to ``outputs.vtk``.
            **kwargs: Keyword arguments forwarded to ``outputs.vtk``.

        Returns:
            This job, allowing fluent configuration.
        """

        from frequensolve.simulation.outputs import vtk

        self += vtk(*args, **kwargs)
        return self

    def paraview(self, *args, **kwargs) -> "BaseJob":
        """Add a visualization output using the historical helper name."""

        return self.vtk(*args, **kwargs)

    def wavefield(self, *args, **kwargs) -> "BaseJob":
        """Add a grid-backed wavefield output request.

        Args:
            *args: Positional arguments forwarded to ``outputs.wavefield``.
            **kwargs: Keyword arguments forwarded to ``outputs.wavefield``.

        Returns:
            This job, allowing fluent configuration.
        """

        from frequensolve.simulation.outputs import wavefield

        self += wavefield(*args, **kwargs)
        return self

    def check_units(self) -> UnitReport:
        """Find inputs of this job and its simulation given as bare numbers.

        Submitting the job applies the project's ``missing_units`` setting to
        the report's :attr:`~frequensolve.units.UnitReport.undeclared` inputs.

        Returns:
            Report of each dimensional input without units, the units
            assumed for it and where they come from. Print it to see a table.
        """

        with (
            using_unit_defaults(_simulation_unit_defaults(self)),
            _frames_in_scope(getattr(self, "simulation", None)),
        ):
            return check_units(self)

    def _unitless_inputs(self, defaults: Any) -> Iterator:
        for name, units, value in super()._unitless_inputs(defaults):
            if name != "k_list" or self.k_units is None:
                yield name, units, value

    def _unit_children(self) -> Iterator:
        """Yield job inputs held outside dataclass fields, such as ``time``."""

        declared = (
            {item.name for item in fields(self)}
            if _is_dataclass_instance(self)
            else set()
        )
        for name, value in vars(self).items():
            if name.startswith("_") or name in declared or name == "simulation":
                continue
            if isinstance(value, (UnitInputs, list, tuple, Mapping)) or (
                _is_dataclass_instance(value)
            ):
                yield name, value

    to_fs = _in_simulation_units(JobSerializationMixin.to_fs)

    @_in_simulation_units
    def validate(
        self,
        *,
        raise_errors: bool = False,
        allow_unverified_remote_files: bool = False,
    ):
        """Validate this job for common pre-run authoring mistakes.

        Args:
            raise_errors: If ``True``, raise ``ValidationError`` when blocking
                issues are found.
            allow_unverified_remote_files: Treat absolute file references
                outside the local project as target-site files that cannot be
                checked locally.

        Returns:
            ``ValidationReport`` with errors and warnings.
        """

        from frequensolve.validation import validate_job

        return validate_job(
            self,
            raise_errors=raise_errors,
            allow_unverified_remote_files=allow_unverified_remote_files,
        )

    def validate_outputs(self) -> None:
        """Validate output requests before saving or executing the job.

        Raises:
            ValueError: If an output configuration is incompatible with the job
                frequency layout.
        """

        sim = self.effective_simulation
        if (
            getattr(getattr(sim, "model", None), "has_reduced_water", False)
            and sim.physics != "em"
            and self.workflow != "mesh"
        ):
            raise ValueError(
                "The bathymetric ocean requires implicit seismic time stepping. "
                "Use a TransientJob with an implicit scheme such as Newmark."
            )
        acquisition = getattr(sim, "acquisition", None)
        if acquisition is not None:
            if getattr(acquisition.source_encoding, "filters", None) is not None or any(
                getattr(group.device, "filters", None) is not None
                for group in acquisition.receiver_groups
            ):
                raise ValueError("Acquisition convolution filters require TransientJob")
        if getattr(sim, "azimuthal_mode", None) is not None:
            raise ValueError("azimuthal_mode requires TransientJob")
        ordinary_vtk = [
            output
            for output in self.outputs.vtk
            if (output.source or {}).get("kind") != "control_gradient"
        ]
        if ordinary_vtk and len(self.f_list) != 1:
            raise ValueError(
                "VTK outputs currently require a single-frequency job. "
                "Create one FrequencyDomainJob per plotted frequency."
            )

    @property
    def job_file(self) -> Path:
        """Return the saved or default job JSON path.

        Returns:
            Absolute path to the job JSON. Unsaved jobs return the path they
            will use under the local project layout.
        """

        if self._file is not None:
            return Path(self._file).resolve()
        return (self._local_path / f"{self.name}.json").resolve()

    @property
    def simulation_file(self) -> Path:
        """Return the simulation JSON path the job references.

        :meth:`save` writes the simulation there and the job JSON names it.
        Before the simulation is saved this is the path it will use under the
        project layout (``simulations/<name>/<name>.json``).

        Raises:
            ValueError: If the simulation is not attached to a project.
        """

        file = getattr(self.simulation, "_file", None)
        if file is not None:
            return Path(file).resolve()
        from frequensolve.simulation.simulation import SeismicSimulation

        return cast(SeismicSimulation, self.simulation)._save_path()

    @property
    def result_path(self) -> Path:
        """Return the directory that holds this job's solver results.

        Solver outputs such as ``ParaView/`` files and trace packs are written
        here, next to the job JSON (``<job directory>/results``); sites fetch
        remote outputs into it. Unsaved jobs return the path they will use
        under the local project layout. The directory may not exist before the
        job runs.

        Raises:
            ValueError: If the simulation is not attached to a project.
        """

        return self._result_path

    @property
    def project_path(self) -> Path:
        """Return the absolute project path that owns this job.

        Raises:
            ValueError: If the simulation is not attached to a project.
        """

        return self._project_path()

    @property
    def n_tasks(self) -> int:
        """Return the number of one-frequency solver tasks in this job.

        Returns:
            Length of ``f_list``.
        """

        return 1 if self.frequency_independent else len(self.f_list)

    def requires_postprocess(self) -> bool:
        """Return whether frequency tasks require one solver postprocess step."""

        return False

    def postprocess_output_exists(self) -> bool:
        """Return whether the final postprocessed product exists locally."""

        return True

    def postprocess_part_outputs_exist(self) -> bool:
        """Return whether all task-local postprocess inputs exist locally."""

        return True

    def needs_postprocess(self) -> bool:
        """Return whether complete task shards still need postprocessing."""

        if not self.requires_postprocess() or not self.postprocess_part_outputs_exist():
            return False
        if not self.postprocess_output_exists():
            return True
        output = self.postprocess_file()
        try:
            output_time = output.stat().st_mtime_ns
            return any(
                self.postprocess_file(part).stat().st_mtime_ns > output_time
                for part in range(1, self.n_tasks + 1)
            )
        except OSError:
            return True

    def postprocess_file(self, part: Optional[int] = None) -> Path:
        """Return a postprocess output/input path for jobs that support it."""

        raise NotImplementedError(f"{type(self).__name__} has no postprocess product")

    def postprocess_fetch_files(self) -> List[Path]:
        """Return finalized postprocess artifacts that remote sites should fetch."""

        return [self.postprocess_file()]

    def _project_path(self) -> Path:
        project_path = getattr(self.simulation, "project_path", None)
        if project_path is None:
            raise ValueError("Job simulation is not attached to a project path")
        return Path(project_path).resolve()

    @property
    def _local_path(self) -> Path:
        project_path = Path(self.project_path)
        return project_path / "jobs" / self.simulation.name / self.name

    def export_context(self) -> ExportContext:
        """Return the job-owned context used for bulk input arrays."""

        project_path = Path(self.project_path)
        store = SimulationStore(
            self._local_path / "inputs.h5",
            project_path=project_path,
        )
        return ExportContext(
            project_path,
            self._local_path.relative_to(project_path),
            store=store,
        )

    @property
    def _stdout_path(self) -> Path:
        """Path where solver stdout is stored."""
        if self._file is None:
            return self._local_path / "logs"
        return self._file.parent / "logs"

    @property
    def _result_path(self) -> Path:
        """Path where solver results will be stored."""
        if self._result_path_override is not None:
            return self._result_path_override
        if self._file is None:
            return self._local_path / "results"
        return self._file.parent / "results"

    @property
    def _result_read_path(self) -> Path:
        """Read the selected accepted Cloud run without moving authored outputs."""
        if self._cloud_result_binding is not None:
            run_id, root = self._cloud_result_binding
            if run_id == self._job_id:
                return Path(root)
        return self._result_path

    def _remote_path(self, work_dir: Union[Path, str]) -> Path:
        """Get remote job path."""
        work_dir = Path(work_dir)
        return work_dir / "jobs" / self.simulation.name / self.name
