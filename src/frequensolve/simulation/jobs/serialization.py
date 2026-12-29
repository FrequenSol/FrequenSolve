"""Job serialization and fingerprinting helpers.

The mixin in this module loads concrete job classes from saved JSON payloads,
emits solver-contract job files, and computes stable whole-job and per-task
fingerprints used to decide whether outputs are current.
"""

from __future__ import annotations

import hashlib
import json
import os
from os import PathLike
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import blake3
import numpy as np

from frequensolve.simulation.artifact_contract import (
    ARTIFACT_CONTRACT_VERSION,
    COLLECTION_CONTRACT_VERSION,
    OPERATION_CONTRACT_VERSION,
)
from frequensolve.simulation.overrides import (
    reference_overrides,
    simulation_reference_path,
)
from frequensolve.simulation.simulation import (
    BaseSimulation,
    CustomJSONEncoder,
    _file_status,
)
from frequensolve.simulation.task_index import TASK_INDEX_VERSION
from frequensolve.units import (
    _units_or_default,
    contract_quantity,
    contract_value,
    reading_solver_input,
    tagged_quantities_enabled,
    writing_tagged_quantities,
)
from frequensolve.util.atomic import atomic_write_json
from frequensolve.util.class_registry import class_registry
from frequensolve.util.mixins import ExportContext

if TYPE_CHECKING:
    from frequensolve.simulation.jobs.base import BaseJob
    from frequensolve.simulation.outputs import JobOutputs


def _control_settings_fs(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Write fs-job-1 control wavelengths as numeric kilometres, even in tagged jobs."""

    result = dict(settings)
    if "reference_wavelength" in result:
        value = contract_value(
            result["reference_wavelength"], "km", "reference_wavelength"
        )
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError("reference_wavelength must be a positive length")
        if not np.isfinite(value) or value <= 0:
            raise ValueError("reference_wavelength must be a positive length")
        result["reference_wavelength"] = float(value)
    return result


class JobFileSource(Protocol):
    """A saved job-like object accepted by the public loader."""

    @property
    def job_file(self) -> Path: ...


_ARTIFACT_METADATA_SCHEMA = "fs-job-artifact-metadata-1"
_EXTERNAL_INPUT_SET_SCHEMA = "fs-external-input-set-1"
_OUTPUT_REQUEST_FINGERPRINT_SCHEMA = "fs-output-request-fingerprint-1"
_ARTIFACT_CONTRACT_VERSIONS = {
    "task_result": ARTIFACT_CONTRACT_VERSION,
    "operation_result": OPERATION_CONTRACT_VERSION,
    "task_index": TASK_INDEX_VERSION,
    "collection": COLLECTION_CONTRACT_VERSION,
}
# Fingerprinted JSON documents (chiefly saved simulations, O(controls) with
# inline coefficients): (resolved path, ignored keys) -> (file status, hash).
_JSON_FILE_HASHES: Dict[Tuple[str, Tuple[str, ...]], Any] = {}


class JobSerializationMixin:
    """Serialization and fingerprinting helpers shared by job classes.

    The mixin expects the concrete job to provide ``from_fs`` constructors,
    ``to_fs`` fields such as ``name`` and ``f_list``, and project path helpers
    from ``BaseJob``.
    """

    # Concrete jobs supply these members. These declarations describe the
    # existing mixin contract without adding runtime properties or defaults.
    if TYPE_CHECKING:
        name: str
        simulation: BaseSimulation
        preserve_task_outputs: bool
        _output_request_fingerprint_cache: Optional[Dict[str, str]]
        workflow: str
        f_list: list[Union[float, complex]]
        outputs: JobOutputs
        k_list: Optional[list[float]]
        k_weights: Optional[list[float]]
        k_units: Optional[str]
        _job_id: Optional[str]

        @property
        def job_file(self) -> Path: ...

        @property
        def n_tasks(self) -> int: ...

        def validate_outputs(self) -> None: ...

        def _project_path(self) -> Path: ...

        frequency_independent: bool
        _simulation_overrides_payload: Callable[[], dict[str, Any]]

        def export_context(self) -> ExportContext: ...

    @classmethod
    @reading_solver_input()
    def load(
        cls,
        path: Union[PathLike[str], str, JobFileSource],
        *,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "BaseJob":
        """Load a job from a JSON file, job directory, or existing job object.

        Args:
            path: Job JSON path, directory containing one job JSON, or job-like
                object with a ``job_file`` attribute.
            project_path: Optional project root used to resolve or remap
                relative simulation paths.

        Returns:
            Concrete ``BaseJob`` subclass reconstructed from the JSON payload.

        Raises:
            FileNotFoundError: If a directory contains no job JSON file.
            ValueError: If the JSON cannot be loaded or the directory contains
                multiple ambiguous job JSON files.
        """

        source_path = path if isinstance(path, (str, PathLike)) else path.job_file
        path = cls._job_file_from_path(source_path)
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load job JSON {path}: {e}") from e

        job = cls.from_fs(data, base_path=path.parent, project_path=project_path)
        job._file = path
        job.preserve_task_outputs = data.get("preserve_task_outputs", False)
        if not isinstance(job.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        job._job_id = data.get("job_id")
        job._restore_artifact_metadata(data.get("artifact_contract"))
        return job

    def load_saved(self) -> "BaseJob":
        """Load the saved job JSON corresponding to this job object.

        Returns:
            Fresh job instance loaded from ``self.job_file``.
        """

        return self.__class__.load(self.job_file)

    @classmethod
    @reading_solver_input()
    def from_fs(
        cls,
        d: dict,
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "BaseJob":
        """Deserialize a job payload using the registered concrete job class.

        Args:
            d: Serialized job payload containing ``_type``.
            base_path: Optional directory used to resolve relative paths.
            project_path: Optional project root used to resolve project-relative
                paths.

        Returns:
            Concrete ``BaseJob`` subclass named by ``_type``.

        Raises:
            ValueError: If the payload names an unknown job class.
        """

        data = dict(d)
        class_name = data.get("_type")
        if class_name not in class_registry:
            import frequensolve.imaging.jobs  # noqa: F401
            import frequensolve.simulation.jobs._patches  # noqa: F401
            import frequensolve.simulation.jobs.eikonal  # noqa: F401
            import frequensolve.simulation.jobs.forward  # noqa: F401
            import frequensolve.simulation.jobs.rays  # noqa: F401
            import frequensolve.simulation.jobs.transient  # noqa: F401

        if class_name not in class_registry:
            raise ValueError(f"Unknown job class: {class_name}")
        job_class = class_registry[class_name]
        return job_class.from_fs(
            data,
            base_path=base_path,
            project_path=project_path,
        )

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize this job to the job JSON contract.

        Args:
            ctx: Optional export context for job-owned bulk arrays. The base
                job has no arrays of its own.
            project_relative: When true, emit simulation and result paths
                relative to the project root where possible.

        Returns:
            JSON-compatible job payload.

        Raises:
            ValueError: If output validation fails or the simulation is not
                attached to a project.
        """

        self.validate_outputs()
        f_list = None if self.frequency_independent else self._encoded_frequencies()
        payload: Dict[str, Any] = {
            "schema": "fs-job-1",
            "_type": self.__class__.__name__,
            "name": self.name,
            "project_path": str(self._project_path()),
            "simulation": self._simulation_reference(project_relative=project_relative),
            "workflow": self.workflow,
            **(
                {"f_list": contract_quantity(f_list, "Hz")}
                if f_list is not None
                else {}
            ),
            "Outputs": self.outputs.to_fs(workflow=self.workflow),
        }
        payload.update(self._wavenumber_payload())
        if self._job_id is not None:
            payload["job_id"] = self._job_id
        artifact_metadata = self._serialized_artifact_metadata()
        if artifact_metadata is not None:
            payload["artifact_contract"] = artifact_metadata
        if not isinstance(self.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        if self.preserve_task_outputs:
            payload["preserve_task_outputs"] = True
        return payload

    def fingerprint_payload(self) -> Dict[str, Any]:
        """Return the stable payload used to determine whole-job freshness.

        Returns:
            JSON-compatible payload hashed by :meth:`fingerprint`.

        Raises:
            ValueError: If the simulation has not been saved.
        """

        job_data = self.to_fs(self.export_context())
        if self.simulation._file is None:
            raise ValueError("Simulation must be saved before fingerprinting a job")
        simulation_hash = self._hash_json_file(self.simulation._file)
        job_payload = self._fingerprint_job_payload(job_data, include_frequencies=True)
        job_payload.update(self._wavenumber_payload())
        payload = {
            "schema": "frequensolve-job-fingerprint-1",
            "job": job_payload,
            "simulation": {"hash": simulation_hash},
        }
        inputs = self._external_input_fingerprint()
        if inputs:
            payload["inputs"] = inputs
        return payload

    def fingerprint(self) -> str:
        """Return the stable hash identifying this job definition.

        Returns:
            ``blake3:...`` hash string for the whole-job fingerprint payload.
        """

        return self._hash_payload(self.fingerprint_payload())

    def task_fingerprint_payload(self, task: int) -> Dict[str, Any]:
        """Return the rerun fingerprint payload for one frequency task.

        ``task`` is one-based to match the solver task IDs and trace filenames.
        Unlike the whole-job fingerprint, this intentionally excludes the full
        frequency list.  Changing ``f_max`` or ``df`` should only invalidate
        frequencies whose own value changed.

        Args:
            task: One-based solver task number.

        Returns:
            JSON-compatible payload hashed by :meth:`task_fingerprint`.

        Raises:
            IndexError: If ``task`` is outside the job's task range.
            ValueError: If the simulation has not been saved.
        """

        if task < 1 or task > self.n_tasks:
            raise IndexError(f"Task {task} is outside 1..{self.n_tasks}")
        job_data = self.to_fs(self.export_context())
        if self.simulation._file is None:
            raise ValueError("Simulation must be saved before fingerprinting a task")
        simulation_hash = self._hash_json_file(self.simulation._file)
        job_payload = self._fingerprint_job_payload(job_data)
        job_payload.update(self._wavenumber_payload())
        payload = {
            "schema": "frequensolve-job-task-fingerprint-1",
            "job": job_payload,
            "simulation": {"hash": simulation_hash},
        }
        if "f_list" in job_data:
            payload["frequency"] = self._canonical_frequency_value(
                self.f_list[task - 1]
            )
        inputs = self._external_input_fingerprint()
        if inputs:
            payload["inputs"] = inputs
        return payload

    @staticmethod
    def _fingerprint_job_payload(
        job_data: Dict[str, Any],
        *,
        include_frequencies: bool = False,
    ) -> Dict[str, Any]:
        """Select solver-relevant job fields for stable fingerprints."""

        fields = ["_type", "workflow"]
        if include_frequencies:
            fields.append("f_list")
        fields.extend(
            [
                "Outputs",
                "Eikonal",
                "Gravity",
                "reference_model",
                "_gravity_input",
                "RayTracing",
                "Time",
                "Image",
                "control_sensitivities",
                "focus",
                "time_reconstruction",
                "derivative_order",
                "source_derivative",
            ]
        )
        payload = {field: job_data[field] for field in fields if field in job_data}
        overrides = reference_overrides(job_data.get("simulation"))
        if overrides:
            payload["simulation_overrides"] = overrides
        return payload

    def task_fingerprint(self, task: int) -> str:
        """Return the stable hash for one one-based frequency task.

        Args:
            task: One-based solver task number.

        Returns:
            ``blake3:...`` hash string for the task fingerprint payload.
        """

        return self._hash_payload(self.task_fingerprint_payload(task))

    @staticmethod
    def _job_file_from_path(path: Union[PathLike[str], str]) -> Path:
        path = Path(path).expanduser().resolve()
        if path.is_file():
            return path
        if path.is_dir():
            named = path / f"{path.name}.json"
            if named.exists():
                return named
            json_files = sorted(path.glob("*.json"))
            if len(json_files) == 1:
                return json_files[0].resolve()
            if not json_files:
                raise FileNotFoundError(f"No job JSON file found in {path}")
            names = ", ".join(file.name for file in json_files)
            raise ValueError(
                f"Multiple job JSON files found in {path}; specify one explicitly: {names}"
            )
        return path

    @staticmethod
    def _resolve_simulation_file(
        path: Union[str, Path],
        *,
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
        source_project: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Resolve a job's simulation path from explicit project/base context."""

        path = Path(path)
        if path.is_absolute():
            if source_project is not None and project_path is not None:
                try:
                    relative = path.relative_to(Path(source_project).expanduser())
                except ValueError:
                    pass
                else:
                    candidate = Path(project_path).expanduser().resolve() / relative
                    if candidate.exists():
                        return candidate
            return path

        candidates = []
        if project_path is not None:
            candidates.append(Path(project_path).expanduser().resolve() / path)
        if base_path is not None:
            candidates.append(Path(base_path).expanduser().resolve() / path)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return path

    @staticmethod
    def _load_simulation_for_job(
        path: Union[str, Path, Mapping],
        *,
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
        source_project: Optional[Union[str, Path]] = None,
    ) -> BaseSimulation:
        reference = path
        path = simulation_reference_path(
            path, job_file=Path(base_path) / "job.json" if base_path else None
        )
        sim_file = JobSerializationMixin._resolve_simulation_file(
            path,
            base_path=base_path,
            project_path=project_path,
            source_project=source_project,
        )
        if isinstance(reference, Mapping) and (
            expected := reference.get("meta", {}).get("hash")
        ):
            actual = JobSerializationMixin._sha256_file(sim_file)
            if actual.removeprefix("sha256:") != str(expected).removeprefix("sha256:"):
                raise ValueError(f"Simulation file SHA-256 mismatch: {sim_file}")
        sim = BaseSimulation.load(sim_file)
        if project_path is not None:
            project = Path(project_path).expanduser().resolve()
            sim._file = Path(sim_file).expanduser().resolve()
            sim.relocate(project)
        return sim

    def _restore_simulation_overrides(self, data: Any) -> None:
        """Keep imported job overrides separate from the loaded base simulation."""
        self.simulation_overrides = reference_overrides(data.get("simulation"))

    def _simulation_reference(self, *, project_relative: Any = False) -> Any:
        """Keep the legacy filename for unmodified jobs, otherwise emit a File reference."""
        overrides = self._simulation_overrides_payload()
        if not overrides:
            return self._simulation_path(project_relative=project_relative)
        path = Path(self._simulation_path())
        key = "absolute_path"
        if project_relative:
            key = "relative_path"
            path = Path(os.path.relpath(str(path), str(self.job_file.parent)))
        return {"type": "File", key: str(path), "overrides": overrides}

    @staticmethod
    def _decode_frequencies(value: Any) -> np.ndarray:
        array = np.asarray(contract_value(value, "Hz", "f_list"))
        if array.size == 0:
            raise ValueError("Job f_list must contain at least one frequency")
        if array.ndim == 1:
            if np.iscomplexobj(array):
                return np.asarray([f.real - 1j * abs(f.imag) for f in array])
            return array.astype(float)
        if array.ndim == 2 and array.shape[1] == 2:
            return np.asarray([f[0] - 1j * abs(f[1]) for f in array])
        raise ValueError("Job f_list must be a 1D real list or Nx2 complex list")

    def _encoded_frequencies(self) -> list[Any]:
        f_list = np.asarray(self.f_list)
        if np.iscomplexobj(f_list):
            return [[float(f.real), -abs(float(f.imag))] for f in f_list]
        return f_list.astype(float).tolist()

    def _wavenumber_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if self.k_list is not None:
            payload["k_list"] = list(self.k_list)
        if self.k_weights is not None:
            payload["k_weights"] = list(self.k_weights)
        if self.k_list is not None or self.k_units is not None:
            # Bare wavenumbers use the default wavenumber units (1/m unless set).
            payload["k_units"] = _units_or_default(self.k_units, "wavenumber")
        return payload

    def _simulation_path(self, *, project_relative: bool = False) -> str:
        if self.simulation._file is None:
            raise ValueError("Simulation has not been saved.")
        path = Path(self.simulation._file).resolve()
        if project_relative:
            try:
                return str(path.relative_to(self._project_path()))
            except ValueError:
                return str(path)
        return str(path)

    @staticmethod
    def _hash_payload(payload: Any) -> str:
        encoded = json.dumps(
            payload,
            cls=CustomJSONEncoder,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"blake3:{blake3.blake3(encoded).hexdigest()}"

    @staticmethod
    def _hash_json_file(
        path: Union[str, Path], ignored_keys: Tuple[str, ...] = ()
    ) -> str:
        """Hash a JSON document without top-level ``ignored_keys``, once per file status."""

        key = (str(Path(path).resolve()), tuple(ignored_keys))
        status = _file_status(Path(path))
        cached = _JSON_FILE_HASHES.get(key)
        if status is not None and cached is not None and cached[0] == status:
            return str(cached[1])
        with open(path, "r") as f:
            payload = json.load(f)
        if ignored_keys and isinstance(payload, Mapping):
            payload = dict(payload)
            for name in ignored_keys:
                payload.pop(name, None)
        digest = JobSerializationMixin._hash_payload(payload)
        if status is not None and _file_status(Path(path)) == status:
            _JSON_FILE_HASHES[key] = (status, digest)
        return digest

    @staticmethod
    def _sha256_file(path: Union[str, Path]) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"

    @classmethod
    def _path_content_fingerprint(cls, path: Union[str, Path]) -> Dict[str, Any]:
        """Hash one required file or a deterministic recursive directory tree."""

        path = Path(path)
        from frequensolve.util.input_hashing import file_identity

        if path.is_file():
            token = file_identity(path, cls._sha256_file)
            key = "metadata" if token.startswith("stat:") else "sha256"
            return {"kind": "file", key: token}
        if path.is_dir():
            digest = hashlib.sha256()
            nfiles = 0
            for root, directories, filenames in os.walk(path):
                directories.sort()
                for name in sorted(filenames):
                    file = Path(root) / name
                    relative = file.relative_to(path).as_posix()
                    record = json.dumps(
                        [relative, file_identity(file, cls._sha256_file)],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    digest.update(record.encode("utf-8"))
                    digest.update(b"\n")
                    nfiles += 1
            return {
                "kind": "directory",
                "sha256": f"sha256:{digest.hexdigest()}",
                "files": nfiles,
            }
        raise FileNotFoundError(f"Required job input does not exist: {path}")

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        """Return content hashes for subclass-owned external inputs."""

        return {}

    @staticmethod
    def _sha256_payload(payload: Any) -> str:
        """Return a compact SHA-256 digest of one canonical JSON payload."""

        encoded = json.dumps(
            payload,
            cls=CustomJSONEncoder,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    @staticmethod
    def effective_output_request_payload_from_fs(
        job_payload: Mapping[str, Any],
        *,
        simulation_payload: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extract the complete Sauce output request from serialized inputs."""

        request: Dict[str, Any] = {
            "schema": "fs-effective-output-request-1",
            "workflow": job_payload["workflow"],
        }
        if "Time" in job_payload:
            request["Time"] = job_payload["Time"]
        outputs = job_payload.get("Outputs")
        if outputs is None and simulation_payload is not None:
            outputs = simulation_payload.get("Outputs")
        if outputs is not None:
            request["Outputs"] = outputs
        for key in (
            "Image",
            "control_sensitivities",
            "focus",
            "k_list",
            "k_weights",
            "k_units",
        ):
            if key in job_payload:
                request[key] = job_payload[key]
        return request

    def effective_output_request_payload(self) -> Dict[str, Any]:
        """Return the live job's complete producer-facing output request."""

        # The persisted contract fingerprints project-relative output requests.
        # Keeping the live comparison in that same canonical namespace makes
        # provenance independent of local/remote project relocation while still
        # detecting every semantic output-request change.
        job_payload = self.to_fs(
            self.export_context(),
            project_relative=True,
        )
        simulation_payload = None
        simulation_file = getattr(self.simulation, "_file", None)
        if "Outputs" not in job_payload and simulation_file is not None:
            with Path(simulation_file).open("r", encoding="utf-8") as stream:
                simulation_payload = json.load(stream)
        return self.effective_output_request_payload_from_fs(
            job_payload,
            simulation_payload=simulation_payload,
        )

    def effective_output_request_fingerprint(self) -> str:
        """Return the canonical SHA-256 of the live output request.

        A job saved for a solver that reads contract-unit quantities holds
        them as ``{value, units}``; the same request written either way is the
        same request, so the form the saved digest was taken in is used.
        """

        digest = self._sha256_payload(self.effective_output_request_payload())
        saved = self._saved_output_request_digest()
        if saved is None or saved == digest:
            return digest
        with writing_tagged_quantities(not tagged_quantities_enabled()):
            other = self._sha256_payload(self.effective_output_request_payload())
        return other if other == saved else digest

    def _saved_output_request_digest(self) -> Optional[str]:
        """Return the output-request digest stored in the saved job file."""

        job_file = getattr(self, "_file", None)
        if job_file is None or not Path(job_file).is_file():
            return None
        try:
            saved = json.loads(Path(job_file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        digest = (
            saved.get("artifact_contract", {}).get("output_request", {}).get("digest")
        )
        return digest if isinstance(digest, str) else None

    def _set_output_request_fingerprint(
        self,
        job_payload: Mapping[str, Any],
        *,
        simulation_payload: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Cache the digest persisted beside one final serialized job payload."""

        request = self.effective_output_request_payload_from_fs(
            job_payload,
            simulation_payload=simulation_payload,
        )
        self._output_request_fingerprint_cache = {
            "schema": _OUTPUT_REQUEST_FINGERPRINT_SCHEMA,
            "digest": self._sha256_payload(request),
        }

    def _compute_external_input_fingerprint(self) -> Optional[Dict[str, str]]:
        """Hash subclass-owned inputs into one compact, versioned record."""

        inputs = self._input_fingerprint_payload()
        if not inputs:
            return None
        return {
            "schema": _EXTERNAL_INPUT_SET_SCHEMA,
            "digest": self._sha256_payload(inputs),
        }

    def _refresh_external_input_fingerprint(
        self,
        *,
        require_inputs: bool,
    ) -> Optional[Dict[str, str]]:
        """Refresh external-input provenance at a serialization boundary."""

        try:
            fingerprint = self._compute_external_input_fingerprint()
        except FileNotFoundError:
            if require_inputs:
                raise
            fingerprint = None
        self._external_input_fingerprint_cache = fingerprint
        return fingerprint

    def _refresh_external_input_fingerprint_for_save(self) -> None:
        """Refresh compact external-input provenance for one saved job."""

        self._refresh_external_input_fingerprint(
            require_inputs=False,
        )

    def _external_input_fingerprint(self) -> Optional[Dict[str, str]]:
        """Return provenance cached by the normal job serialization path."""

        cached = getattr(self, "_external_input_fingerprint_cache", None)
        if cached is not None and getattr(self, "_file", None) is not None:
            return dict(cached)
        fingerprint = self._refresh_external_input_fingerprint(
            require_inputs=True,
        )
        return None if fingerprint is None else dict(fingerprint)

    def _serialized_artifact_metadata(self) -> Optional[Dict[str, Any]]:
        """Return compact artifact-contract metadata for the saved job JSON."""

        output_request = getattr(self, "_output_request_fingerprint_cache", None)
        if output_request is None:
            return None
        metadata = {
            "schema": _ARTIFACT_METADATA_SCHEMA,
            "versions": dict(_ARTIFACT_CONTRACT_VERSIONS),
            "output_request": dict(output_request),
        }
        external_inputs = getattr(self, "_external_input_fingerprint_cache", None)
        if external_inputs is not None:
            metadata["external_inputs"] = dict(external_inputs)
        return metadata

    def _restore_artifact_metadata(self, value: Any) -> None:
        """Restore compact output and external-input provenance."""

        self._output_request_fingerprint_cache = None
        self._external_input_fingerprint_cache = None
        if value is None:
            return
        if (
            not isinstance(value, dict)
            or value.get("schema") != _ARTIFACT_METADATA_SCHEMA
        ):
            raise ValueError(
                f"job artifact_contract must use schema {_ARTIFACT_METADATA_SCHEMA!r}"
            )
        if not set(value) <= {
            "schema",
            "versions",
            "output_request",
            "external_inputs",
        }:
            raise ValueError("job artifact_contract contains unsupported fields")
        versions = value.get("versions")
        if versions != _ARTIFACT_CONTRACT_VERSIONS:
            raise ValueError(
                "job artifact_contract versions must match the supported "
                "Sauce artifact contract"
            )
        output_request = value.get("output_request")
        self._validate_artifact_digest(
            output_request,
            name="output_request",
            schema=_OUTPUT_REQUEST_FINGERPRINT_SCHEMA,
        )
        assert isinstance(output_request, dict)
        self._output_request_fingerprint_cache = dict(output_request)
        inputs = value.get("external_inputs")
        if inputs is None:
            return
        self._validate_artifact_digest(
            inputs,
            name="external_inputs",
            schema=_EXTERNAL_INPUT_SET_SCHEMA,
        )
        self._external_input_fingerprint_cache = dict(inputs)

    @staticmethod
    def _validate_artifact_digest(value: Any, *, name: str, schema: str) -> None:
        """Validate one compact artifact metadata digest."""

        if not isinstance(value, dict) or value.get("schema") != schema:
            raise ValueError(f"job artifact_contract {name} must use schema {schema!r}")
        if set(value) != {"schema", "digest"}:
            raise ValueError(
                f"job artifact_contract {name} contains unsupported fields"
            )
        digest = value.get("digest")
        if (
            not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or len(digest) != len("sha256:") + 64
        ):
            raise ValueError(f"job artifact_contract {name} digest must be SHA-256")
        try:
            int(digest.removeprefix("sha256:"), 16)
        except ValueError as error:
            raise ValueError(
                f"job artifact_contract {name} digest must be SHA-256"
            ) from error

    @staticmethod
    def _canonical_frequency_value(value: Any) -> Any:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, complex):
            return {
                "real": float(f"{float(value.real):.12g}"),
                "imag": float(f"{float(value.imag):.12g}"),
            }
        return float(f"{float(value):.12g}")

    @staticmethod
    def _real_frequency_value(value: Any) -> float:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, complex):
            return float(value.real)
        return float(value)

    @staticmethod
    def _write_json_file(path: Path, payload: Dict[str, Any]) -> None:
        atomic_write_json(path, payload, cls=CustomJSONEncoder, indent=3)
