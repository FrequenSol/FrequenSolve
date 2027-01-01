"""Remote-staging helpers mixed into FrequenSolve jobs.

The mixin writes local job and simulation JSON, rewrites project-rooted paths
for a remote filesystem layout, and enumerates input files that must accompany
the staged payloads on local, cloud, or HPC execution sites.
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Union,
    runtime_checkable,
)

from frequensolve.model.property import rsf_binary_path
from frequensolve.simulation.overrides import expanded_simulation_hash
from frequensolve.simulation.simulation import (
    BaseSimulation,
    CustomJSONEncoder,
    _file_status,
)
from frequensolve.util.atomic import atomic_output_path
from frequensolve.util.mixins import ExportContext
from frequensolve.util.store import compact_hdf5_file

if TYPE_CHECKING:
    from frequensolve.simulation.jobs.base import JobLayout

_PROJECT_FILE_REFERENCE_KEYS = frozenset(
    {
        "file",
        "data_path",
        "layout_file",
        "observed",
        "receiver_file",
        "relation_file",
        "source_file",
        "srf_file",
    }
)

_STAGED_PROVENANCE_SCHEMA = "fs-staged-provenance-1"

# Operation inputs that live outside every project root are staged with the
# job, below ``<job_dir>/inputs/external`` on the site, mirroring their local
# absolute path so task siblings and manifest-relative files keep their layout.
_EXTERNAL_INPUTS = ("inputs", "external")

# Saved objective states and vectors: Sauce writes them with their payloads
# (caches, vector data) into a job result directory.
_OBJECTIVE_MANIFESTS = ("fs-objective-linearization-", "fs-objective-vector-")
# Vector manifests whose payload references staging rewrites.
_OBJECTIVE_VECTORS = frozenset(
    {"fs-objective-vector-3", "fs-objective-vector-4", "fs-objective-vector-5"}
)
# Run-record states after which a site's result directory may no longer hold
# the outputs fetched from an earlier run (SLURM finalizes successful batch
# runs as "complete"; attached runs keep "running").
_FAILED_RUNS = frozenset({"failed", "cancelled", "timeout"})

# Jobs sharing an unchanged saved simulation stage one remote copy of it.
# (simulation file, mapping roots) -> (its status, staged copy, copy status, digest)
_STAGED_SIMULATIONS: Dict[Tuple[str, ...], Tuple[Any, Path, Any, str]] = {}
# Saved simulation path -> (status, payload without numbers) for input scans.
_SIMULATION_SKELETONS: Dict[str, Tuple[Any, Any]] = {}


def _reference_skeleton(value: Any) -> Any:
    """Return ``value`` without numbers, all that file and project-root scans read.

    Inline control coefficients make a simulation payload O(controls); its
    file references and project roots are strings.
    """

    if isinstance(value, Mapping):
        return {key: _reference_skeleton(item) for key, item in value.items()}
    if isinstance(value, list):
        kept = (
            _reference_skeleton(item)
            for item in value
            if not isinstance(item, (int, float))
        )
        return [item for item in kept if item != []]
    return value


def _simulation_skeleton(path: Path) -> Any:
    """Read a saved simulation's reference skeleton, once per file status."""

    status = _file_status(path)
    cached = _SIMULATION_SKELETONS.get(str(path))
    if status is not None and cached is not None and cached[0] == status:
        return cached[1]
    with open(path, "r") as f:
        skeleton = _reference_skeleton(json.load(f))
    if status is not None:
        _SIMULATION_SKELETONS[str(path)] = (status, skeleton)
    return skeleton


def _recorded_outputs(result_dir: Path) -> Dict[str, int]:
    """Return ``{relative path: bytes}`` of the outputs a result's task catalog records."""

    from frequensolve.simulation.artifact_contract import (
        ArtifactCatalog,
        ArtifactContractError,
    )
    from frequensolve.simulation.task_index import TaskIndex, task_index_path

    try:
        if task_index_path(result_dir).is_file():
            records = TaskIndex.read(result_dir).query()
        else:
            tasks = sorted(
                int(path.parent.name[len("task_") :])
                for path in (result_dir / "_fs_run" / "tasks").glob(
                    "task_*/result.json"
                )
                if path.parent.name[len("task_") :].isdigit()
            )
            records = ArtifactCatalog.read_task_results(result_dir, tasks=tasks).query()
    except (ArtifactContractError, OSError, ValueError, KeyError, TypeError):
        return {}
    return {record.relative_path: int(record.bytes) for record in records}


def _resident_output(
    local: Path, remote: Path, remote_project: Path, cache: Dict[Path, Any]
) -> bool:
    """Return whether ``local`` is a fetched copy of a solver output at ``remote``.

    True when the nearest job result directory holding ``local`` was run on
    this site's project (its latest run record there has ``work_dir`` equal
    to ``remote_project``, did not fail, and places the result directory so
    that ``local`` maps to ``remote``), and its committed task catalog, which
    records outputs of successful tasks, lists ``local`` with its current
    size. Client-written inputs beside the outputs (operator inputs under a
    linearization's directory) are not recorded and are uploaded.
    """

    result_dir = next(
        (parent for parent in local.parents if (parent / "_fs_run").is_dir()), None
    )
    if result_dir is None:
        return False
    if result_dir not in cache:
        remote_dir = None
        try:
            payload = json.loads((result_dir / "_fs_run" / "runs.json").read_text())
            records = payload.get("runs") if isinstance(payload, Mapping) else payload
            runs = sorted(
                (
                    record
                    for record in records or ()
                    if isinstance(record, Mapping)
                    and Path(str(record.get("work_dir"))) == remote_project
                ),
                key=lambda record: str(
                    record.get("updated_at") or record.get("submitted_at") or ""
                ),
            )
            if runs and runs[-1].get("status") not in _FAILED_RUNS:
                remote_dir = Path(str(runs[-1]["result_dir"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            remote_dir = None
        cache[result_dir] = (
            remote_dir,
            _recorded_outputs(result_dir) if remote_dir is not None else {},
        )
    remote_dir, recorded = cache[result_dir]
    if remote_dir is None:
        return False
    relative = local.relative_to(result_dir)
    size = recorded.get(relative.as_posix())
    try:
        return (
            remote_dir / relative == remote
            and size is not None
            and local.stat().st_size == size
        )
    except OSError:
        return False


@runtime_checkable
class _SaveableSimulation(Protocol):
    """Concrete simulations must support saving before a job can be staged."""

    def save(self) -> Path: ...


class JobRemoteMixin:
    """Save and stage job inputs for local and remote execution.

    The mixin rewrites project-rooted payload paths so locally saved jobs and
    simulations can be staged into a remote project layout without mutating the
    local job definition.
    """

    if TYPE_CHECKING:
        name: str
        simulation: BaseSimulation
        _file: Optional[Path]
        # Present only on execution-site snapshots. These declarations do not
        # add dataclass fields or change persisted authoring state.
        _frozen_staged_provenance: Dict[str, Dict[str, Any]]
        _cloud_staged_job_payload: Dict[str, Any]
        _cloud_saved_plan_inputs: bool
        _cloud_project_prefix: str
        _cloud_legacy_project_name: str
        _cloud_legacy_owner: tuple[str, str]
        _cloud_result_run_id: str
        _cloud_output_identity: str
        _frozen_artifact_fingerprints: Optional[Dict[str, str]]
        _frozen_task_fingerprints: Optional[Dict[str, str]]

        @property
        def _local_path(self) -> Path: ...

        @property
        def _result_path(self) -> Path: ...

        @property
        def project_path(self) -> Path: ...

        preserve_task_outputs: bool

        def to_fs(
            self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
        ) -> Dict[str, Any]: ...
        def _refresh_external_input_fingerprint_for_save(self) -> None: ...
        def _set_output_request_fingerprint(self, data: Dict[str, Any]) -> None: ...
        def _serialized_artifact_metadata(self) -> Optional[Dict[str, Any]]: ...
        @staticmethod
        def _sha256_file(path: Path) -> str: ...
        @staticmethod
        def _compatibility_hash_payloads(
            job_data: Dict[str, Any], simulation_data: Dict[str, Any]
        ) -> str: ...

        @staticmethod
        def _write_json_file(path: Path, payload: Dict[str, Any]) -> None: ...

        @property
        def _result_path(self) -> Path: ...

        @property
        def job_file(self) -> Path: ...

        @property
        def n_tasks(self) -> int: ...

        def export_context(self) -> ExportContext: ...

        @staticmethod
        def _sha256_file(path: Union[str, Path]) -> str: ...

        @staticmethod
        def _write_json_file(path: Path, payload: Dict[str, Any]) -> None: ...

    def save(self) -> Path:
        """Save the simulation, project-relative job JSON and project JSON.

        The project JSON lists the job's simulation, so ``Project.load`` can
        reopen a saved job before it is submitted.

        Returns:
            Path to the saved local job JSON.

        Raises:
            ValueError: If the simulation is not attached to a project or job
                output validation fails.
        """

        from frequensolve.simulation.jobs.base import JobLayout

        JobLayout._layout_name(getattr(self, "name"), field="name")
        simulation = self.simulation
        if not isinstance(simulation, _SaveableSimulation):
            raise TypeError("Job simulation must support saving before staging")
        # The job and its simulation keep one quantity form between runs.
        keeping = getattr(simulation, "_keeping_saved_form", nullcontext)
        with keeping():
            return self._write_job(simulation)

    def _write_job(self, simulation: _SaveableSimulation) -> Path:
        """Write the simulation, job and project JSON files."""

        simulation.save()
        self._refresh_external_input_fingerprint_for_save()
        file = self._local_path / f"{self.name}.json"
        self._file = file
        ctx = self.export_context()
        data = self.to_fs(ctx, project_relative=True)
        # Sauce fingerprints the exact job-file bytes, so key order must not
        # depend on whether ``to_fs`` saw a warm artifact-metadata cache.
        data.pop("artifact_contract", None)
        result_path = str(self._result_path.relative_to(self.project_path))
        data["result_path"] = result_path
        self._set_output_request_fingerprint(data)
        del data["result_path"]
        data["artifact_contract"] = self._serialized_artifact_metadata()
        data["result_path"] = result_path
        self._write_json_file(file, data)
        assert ctx.store is not None
        ctx.store.prune_unreferenced(data)
        if ctx.store.path.exists():
            compact_hdf5_file(ctx.store.path)
        project = getattr(self.simulation, "_project", None)
        if project is not None and hasattr(project, "_save_for_submission"):
            project._save_for_submission()
        return file

    @staticmethod
    def _use_run_image_directory(
        site: str, data: Dict[str, Any], layout: "JobLayout"
    ) -> None:
        """Keep the solver's output and task receipts under the same managed result root."""
        if site != "AWSSite" or data.get("_type") != "ImageKernelJob":
            return
        image = data.get("Imaging")
        if not isinstance(image, dict) or not image.get("save_path"):
            return
        legacy = data.get("Image")
        if legacy is not None and legacy != image:
            return
        results = layout.result_dir.relative_to(layout.project)
        if image["save_path"] != (results / "imaging").as_posix():
            # Strict retries use the staged descriptor verbatim. Both paths
            # resolve below the remote project, including for a custom directory.
            data["result_path"] = results.as_posix()
            return
        del image["save_path"]
        if isinstance(legacy, dict) and legacy is not image:
            del legacy["save_path"]

    def save_for_remote(
        self,
        site: str,
        remote_project: Union[Path, str],
        *,
        include_job_id: bool = True,
    ) -> tuple[Path, Path]:
        """Stage a remote job JSON without replacing the local definition.

        Project-rooted paths are mapped onto ``remote_project``; operation
        inputs outside every project root name their copies below the job's
        ``inputs/external`` directory, which :meth:`remote_input_files`
        uploads.

        Args:
            site: Site name used to choose the local staging directory.
            remote_project: Project root visible on the remote site.
            include_job_id: Include the previous execution id as descriptor metadata.
                Disable when the transport owns immutable run identity separately.

        Returns:
            Tuple ``(staged_file, remote_job_file)`` where ``staged_file`` is
            local and ``remote_job_file`` is the path expected on the site.

        Raises:
            ValueError: If staged JSON still contains local project roots that
                would not be valid remotely.
        """

        from frequensolve.simulation.jobs.base import JobLayout

        local_file = self.save()
        with open(local_file, "r") as f:
            payload = json.load(f)
        local_layout = JobLayout.from_payload(payload, job_file=local_file)
        remote_layout = local_layout.with_project(remote_project)
        source_projects = self._remote_source_projects(local_layout, payload)
        data = self._payload_for_layout(
            payload,
            source=local_layout,
            target=remote_layout,
            source_projects=source_projects,
        )
        self._use_run_image_directory(site, data, local_layout)
        external_root = self._external_input_root(remote_layout)
        external = list(
            self._external_input_locations(
                payload,
                source_roots=source_projects,
                external_root=external_root,
            )
        )
        if external:
            # Classify against the roots remote_input_files maps uploads with
            # (a superset; the simulation skeleton is read only in this case).
            staging_roots = self._remote_source_projects(
                local_layout, *self._staging_payloads(local_layout, payload)
            )
            external = list(
                self._external_input_locations(
                    payload,
                    source_roots=staging_roots,
                    external_root=external_root,
                )
            )
        # Staged external inputs are placed after the project-root check: their
        # mirrored remote path may legitimately contain local path text.
        for location, _value in external:
            self._set_payload_value(data, location, "")
        self._assert_remote_payload_has_no_local_roots(
            data,
            source_projects=source_projects,
            target_project=remote_layout.project,
            payload_name="job JSON",
        )
        for location, value in external:
            self._set_payload_value(data, location, value)

        if not include_job_id:
            data.pop("job_id", None)
        stage_dir = self._result_path / "_fs_run" / "remote" / site
        staged_file = stage_dir / Path(local_file).name
        if include_job_id:
            self._write_json_file(staged_file, data)
        else:
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            staged_file.write_text(json.dumps(data, sort_keys=True, indent=3))
        self._write_staged_provenance(
            site,
            {
                "job": {
                    "digest": self._sha256_file(staged_file),
                }
            },
        )
        return staged_file, remote_layout.job_file

    def save_simulation_for_remote(
        self, site: str, remote_project: Union[Path, str]
    ) -> tuple[Path, Path]:
        """Stage this job's simulation JSON for a remote project layout.

        Args:
            site: Site name used to choose the local staging directory.
            remote_project: Project root visible on the remote site.

        Returns:
            Tuple ``(staged_file, remote_simulation_file)`` where
            ``staged_file`` is local and ``remote_simulation_file`` is the path
            expected on the site.

        Raises:
            ValueError: If staged JSON still contains local project roots that
                would not be valid remotely.
        """

        self.save()
        local_layout = self._saved_layout()
        remote_layout = local_layout.with_project(remote_project)
        try:
            staged_relpath = remote_layout.simulation_file.relative_to(
                remote_layout.project
            )
        except ValueError:
            staged_relpath = Path(remote_layout.simulation_file.name)

        staged_file = self._result_path / "_fs_run" / "remote" / site / staged_relpath
        staged_job = (
            self._result_path / "_fs_run" / "remote" / site / local_layout.job_file.name
        )
        compatibility = self.preserve_task_outputs and staged_job.is_file()
        # The staged copy depends only on the saved file and these roots: jobs
        # sharing an unchanged simulation copy one mapping (keeping its mtime,
        # so rsync skips the remote file) instead of remapping it per job.
        key = (
            str(local_layout.simulation_file),
            str(local_layout.project),
            str(remote_layout.project),
            str(getattr(self, "project_path", None)),
            str(getattr(getattr(self, "simulation", None), "project_path", None)),
        )
        status = _file_status(local_layout.simulation_file)
        reused = None if compatibility else _STAGED_SIMULATIONS.get(key)
        if (
            reused is not None
            and status is not None
            and reused[0] == status
            and _file_status(reused[1]) == reused[2]
        ):
            digest = reused[3]
            if reused[1] != staged_file:
                with atomic_output_path(staged_file) as temporary:
                    shutil.copy2(reused[1], temporary)
        else:
            with open(local_layout.simulation_file, "r") as f:
                data = json.load(f)
            source_projects = self._remote_source_projects(local_layout, data)
            data = self._map_payload_project_roots(
                data,
                source_projects=source_projects,
                target_project=remote_layout.project,
            )
            data["project_path"] = str(remote_layout.project)
            self._assert_remote_payload_has_no_local_roots(
                data,
                source_projects=source_projects,
                target_project=remote_layout.project,
                payload_name="simulation JSON",
            )
            self._write_json_file(staged_file, data)
            digest = self._sha256_file(staged_file)
            if status is not None:
                _STAGED_SIMULATIONS[key] = (
                    status,
                    staged_file,
                    _file_status(staged_file),
                    digest,
                )
        provenance = self._read_staged_provenance(site)
        staged_job_payload = (
            json.loads(staged_job.read_text())
            if staged_job.is_file()
            else self._payload_for_layout(
                json.loads(self.job_file.read_text()),
                source=local_layout,
                target=remote_layout,
            )
        )
        if isinstance(staged_job_payload.get("simulation"), Mapping):
            staged_simulation = json.loads(staged_file.read_text())
            provenance["simulation"] = {
                "digest": expanded_simulation_hash(
                    staged_job_payload, staged_simulation, digest
                ),
                "source_digest": digest,
            }
        else:
            provenance["simulation"] = {"digest": digest}
        if compatibility:
            provenance["compatibility"] = self._compatibility_hash_payloads(
                json.loads(staged_job.read_text()), data
            )
        self._write_staged_provenance(site, provenance)
        return staged_file, remote_layout.simulation_file

    def staged_artifact_fingerprints(self, site: str) -> Optional[Dict[str, str]]:
        """Return exact staged JSON fingerprints for remote task currentness."""

        provenance = self._read_staged_provenance(site)
        job = provenance.get("job")
        simulation = provenance.get("simulation")
        if not isinstance(job, Mapping) or not isinstance(simulation, Mapping):
            return None
        job_digest = job.get("digest")
        simulation_digest = simulation.get("digest")
        if not self._valid_sha256_digest(job_digest) or not self._valid_sha256_digest(
            simulation_digest
        ):
            return None
        output_request = getattr(self, "_output_request_fingerprint_cache", None)
        output_digest = (
            output_request.get("digest")
            if isinstance(output_request, Mapping)
            else None
        )
        if not self._valid_sha256_digest(output_digest):
            return None
        return {
            "job": str(job_digest),
            "simulation": str(simulation_digest),
            "outputs": str(output_digest),
        }

    def staged_task_fingerprints(self, site: str) -> Optional[Dict[str, str]]:
        """Validate retained tasks against the actual staged retry identity."""
        if self.preserve_task_outputs:
            digest = self._read_staged_provenance(site).get("compatibility")
            if not self._valid_sha256_digest(digest):
                return None
            return {"compatibility": str(digest)}
        return self.staged_artifact_fingerprints(site)

    def downloaded_task_fingerprints(self) -> List[Dict[str, str]]:
        """Return staged identities whose inputs still match the saved local job.

        Recreate the path rewrite before trusting provenance. This also supports
        existing sidecars without accepting results from a changed simulation.
        """
        candidates: List[Dict[str, str]] = []
        try:
            local_job = json.loads(self.job_file.read_text())
            # The scheduler id is saved after submission; the staged copy predates it.
            local_job.pop("job_id", None)
            local_layout = self._saved_layout()
            local_simulation = json.loads(local_layout.simulation_file.read_text())
        except (OSError, ValueError, TypeError, AttributeError):
            return candidates
        remote_root = self._result_path / "_fs_run" / "remote"
        for provenance in sorted(remote_root.glob("*/provenance.json")):
            site = provenance.parent.name
            fingerprints = self.staged_task_fingerprints(site)
            if fingerprints is None:
                continue
            try:
                staged_file = provenance.parent / local_layout.job_file.name
                staged_job = json.loads(staged_file.read_text())
                staged_job.pop("job_id", None)
                remote_layout = local_layout.with_project(staged_job["project_path"])
                expected_job = self._payload_for_layout(
                    local_job,
                    source=local_layout,
                    target=remote_layout,
                    source_projects=self._remote_source_projects(
                        local_layout, local_job
                    ),
                )
                # Older staged jobs contain the explicit default. Keep their identities valid.
                if staged_job != expected_job:
                    self._use_run_image_directory(site, expected_job, local_layout)
                expected_simulation = self._map_payload_project_roots(
                    local_simulation,
                    source_projects=self._remote_source_projects(
                        local_layout, local_simulation
                    ),
                    target_project=remote_layout.project,
                )
                expected_simulation["project_path"] = str(remote_layout.project)
                simulation_file = (
                    provenance.parent
                    / remote_layout.simulation_file.relative_to(remote_layout.project)
                )
                staged_simulation = json.loads(simulation_file.read_text())
                recorded = self.staged_artifact_fingerprints(site)
                if recorded is None:
                    continue
                if (
                    staged_job != expected_job
                    or staged_simulation != expected_simulation
                    or self._sha256_file(staged_file) != recorded["job"]
                    or self._sha256_file(simulation_file)
                    != self._read_staged_provenance(site)["simulation"].get(
                        "source_digest", recorded["simulation"]
                    )
                ):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            candidates.append(fingerprints)
        return candidates

    @staticmethod
    def _valid_sha256_digest(value: object) -> bool:
        if not isinstance(value, str) or len(value) != len("sha256:") + 64:
            return False
        if not value.startswith("sha256:"):
            return False
        try:
            int(value.removeprefix("sha256:"), 16)
        except ValueError:
            return False
        return True

    def _staged_provenance_path(self, site: str) -> Path:
        """Return the job-scoped compact provenance sidecar path."""

        if (
            not isinstance(site, str)
            or not site
            or site in {".", ".."}
            or Path(site).name != site
            or "\\" in site
        ):
            raise ValueError("Remote site staging name must be one path component")
        return self._result_path / "_fs_run" / "remote" / site / "provenance.json"

    def _read_staged_provenance(self, site: str) -> Dict[str, Any]:
        frozen = getattr(self, "_frozen_staged_provenance", None)
        if isinstance(frozen, Mapping) and site in frozen:
            return dict(frozen[site])
        path = self._staged_provenance_path(site)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"schema": _STAGED_PROVENANCE_SCHEMA}
        if not isinstance(payload, dict):
            return {"schema": _STAGED_PROVENANCE_SCHEMA}
        if payload.get("schema") != _STAGED_PROVENANCE_SCHEMA:
            return {"schema": _STAGED_PROVENANCE_SCHEMA}
        return {
            key: value
            for key, value in payload.items()
            if key in {"schema", "job", "simulation", "compatibility"}
        }

    def _write_staged_provenance(
        self,
        site: str,
        payload: Mapping[str, Any],
    ) -> None:
        """Atomically replace compact provenance for the current staging."""

        data = {
            "schema": _STAGED_PROVENANCE_SCHEMA,
            **{
                key: dict(value)
                for key, value in payload.items()
                if key in {"job", "simulation"} and isinstance(value, Mapping)
            },
        }
        if self._valid_sha256_digest(payload.get("compatibility")):
            data["compatibility"] = payload["compatibility"]
        self._write_json_file(self._staged_provenance_path(site), data)

    def remote_input_files(
        self, remote_project: Union[Path, str]
    ) -> List[tuple[Path, Path]]:
        """Return local input files that must accompany remote job inputs.

        An objective state or vector that a job already wrote on this site
        (see :func:`_resident_output`) is read there in place: neither its
        manifest nor its cache or data file is uploaded again, so the
        producer's remote copies stay byte-identical and self-consistent.

        Operation inputs (directions, objective vectors, control states,
        linearization states, regularization inputs) outside every project
        root are staged with the job below ``<job_dir>/inputs/external`` on
        the site, together with their task-suffixed siblings and the files
        their manifests reference; :meth:`save_for_remote` points the remote
        job JSON at those copies.

        Args:
            remote_project: Project root visible on the remote site.

        Returns:
            List of ``(local_path, remote_path)`` pairs for mesh, property, and
            artifact files referenced by the staged payloads.
        """

        remote_project = Path(remote_project)
        files = []
        seen = set()
        local_layout = self._saved_layout()
        external_root = self._external_input_root(
            local_layout.with_project(remote_project)
        )
        operations: set = set()

        def add_pair(pair: Optional[tuple[Path, Path]]) -> None:
            if pair is None:
                return
            local, remote = pair
            key = (Path(local), Path(remote))
            if key in seen:
                return
            seen.add(key)
            files.append(pair)

        mesh = getattr(self.simulation, "mesh", None)
        mesh_file = getattr(mesh, "file", None)
        job_payload = None
        if local_layout.job_file.exists():
            with open(local_layout.job_file, "r") as f:
                job_payload = json.load(f)
            operations = set(self._iter_operation_references(job_payload))
        payloads = self._staging_payloads(local_layout, job_payload)
        source_projects = self._remote_source_projects(local_layout, *payloads)

        if mesh_file is not None:
            add_pair(
                self._remote_project_file_pair(
                    mesh_file,
                    source_project=local_layout.project,
                    remote_project=remote_project,
                    source_projects=source_projects,
                )
            )

        visited = set()
        residency: Dict[Path, Any] = {}

        def add_reference(
            file_ref: Union[str, Path],
            *,
            parent: Optional[Path] = None,
            external: bool = False,
        ) -> None:
            path = Path(file_ref)
            if parent is not None and not path.is_absolute():
                path = parent / path
            pair = self._remote_project_file_pair(
                path,
                source_project=local_layout.project,
                remote_project=remote_project,
                source_projects=source_projects,
                external_root=external_root if external else None,
            )
            if pair is None:
                return
            local, remote = map(Path, pair)
            if local in visited:
                return
            visited.add(local)
            # Only an externally staged file keeps its relative layout in the
            # mirror; files a project manifest names are staged as before.
            external = external and remote.is_relative_to(external_root)
            payload = (
                json.loads(local.read_text())
                if local.suffix.lower() == ".json"
                else None
            )
            if (
                isinstance(payload, Mapping)
                and str(payload.get("schema", "")).startswith(_OBJECTIVE_MANIFESTS)
                and _resident_output(local, remote, remote_project, residency)
            ):
                return
            add_pair(pair)
            for sidecar in self._rsf_sidecar_references(pair):
                add_reference(sidecar, external=external)
            if not isinstance(payload, Mapping):
                return
            schema = payload.get("schema", "")
            if not (
                schema.startswith(("fs-objective-", "fs-receiver-", "fs-background-"))
                or "terms" in payload
                or "file" in payload
            ):
                return
            for ref in self._iter_file_references(payload):
                add_reference(ref, parent=local.parent, external=external)
            # Shards are files too; generic file traversal includes them.
            if schema in _OBJECTIVE_VECTORS:
                from frequensolve.imaging.data import DataVector, canonical_json_sha256

                validated = DataVector.read_objective_manifest(local)
                for ref in self._iter_file_references(validated):
                    add_reference(ref, parent=local.parent, external=external)

                def staged_reference(reference: str) -> str:
                    if schema != "fs-objective-vector-3":
                        return self._relative_artifact_reference(reference, local)
                    # Distributed version-3 solvers read shard paths verbatim.
                    mapped = self._remote_project_file_pair(
                        reference,
                        source_project=local_layout.project,
                        remote_project=remote_project,
                        source_projects=source_projects,
                        external_root=external_root if external else None,
                    )
                    if mapped is None:
                        raise ValueError(
                            f"Objective shard cannot be staged: {reference}"
                        )
                    return str(mapped[1])

                relocated = dict(payload)
                if "file" in relocated:
                    relocated["file"] = self._relative_artifact_reference(
                        validated["file"], local
                    )
                if "shards" in relocated:
                    relocated["shards"] = [
                        dict(
                            entry,
                            file=staged_reference(resolved["file"]),
                        )
                        for entry, resolved in zip(
                            relocated["shards"], validated["shards"]
                        )
                    ]
                if relocated != payload:
                    relocated.pop("manifest_fingerprint", None)
                    relocated["manifest_fingerprint"] = canonical_json_sha256(relocated)
                    staging = (
                        local_layout.job_file.parent
                        / "staged_inputs"
                        / remote.relative_to(remote_project)
                    )
                    self._write_json_file(staging, relocated)
                    files[files.index(pair)] = (staging, remote)

        for payload in payloads:
            if not isinstance(payload, Mapping):
                continue
            for file_ref in self._iter_file_references(payload):
                path = Path(file_ref)
                external = file_ref in operations
                # Solver input stems resolve the active task sibling before the exact path.
                for task in range(1, int(self.n_tasks) + 1):
                    sibling = path.with_name(f"{path.stem}_{task}{path.suffix}")
                    probe = self._remote_project_file_pair(
                        sibling,
                        source_project=local_layout.project,
                        remote_project=remote_project,
                        source_projects=source_projects,
                        external_root=external_root if external else None,
                    )
                    add_reference(
                        sibling if probe is not None else path, external=external
                    )
        return files

    def _staging_payloads(
        self, local_layout: JobLayout, job_payload: Optional[Mapping[str, Any]]
    ) -> List[Any]:
        """Return the mesh file, job payload and simulation skeleton to stage."""

        payloads: List[Any] = []
        simulation = getattr(self, "simulation", None)
        mesh_file = getattr(getattr(simulation, "mesh", None), "file", None)
        if mesh_file is not None:
            payloads.append(mesh_file)
        if job_payload is not None:
            payloads.append(job_payload)
        if local_layout.simulation_file.exists():
            payloads.append(_simulation_skeleton(local_layout.simulation_file))
        return payloads

    @staticmethod
    def _external_input_root(layout: "JobLayout") -> Path:
        """Return the site directory holding a job's staged external inputs."""

        return layout.job_dir.joinpath(*_EXTERNAL_INPUTS)

    @staticmethod
    def _external_input_target(
        path: Union[str, Path],
        *,
        source_roots: Iterable[Path],
        external_root: Path,
    ) -> Optional[Path]:
        """Return the staged site path of an input outside every project root.

        ``None`` when ``path`` is relative or lies (literally or resolved)
        below one of ``source_roots``: those inputs keep their project layout.
        The staged copy mirrors the normalized local absolute path below
        ``external_root``, so task siblings (``<stem>_<task><ext>``) and the
        files a manifest names relative to itself map consistently.
        """

        path = Path(path)
        if not path.is_absolute():
            return None
        normalized = Path(os.path.normpath(path))
        candidates = [normalized]
        try:
            candidates.append(normalized.resolve())
        except OSError:
            pass
        for root in JobRemoteMixin._unique_paths(source_roots):
            if any(candidate.is_relative_to(root) for candidate in candidates):
                return None
        return Path(external_root).joinpath(*normalized.parts[1:])

    def _external_input_locations(
        self,
        payload: Mapping[str, Any],
        *,
        source_roots: Iterable[Path],
        external_root: Path,
    ) -> Iterable[Tuple[Tuple[Any, ...], str]]:
        """Yield ``(location, staged value)`` for each external operation input.

        Only the values :meth:`_iter_operation_references` names are moved,
        and only when the file (or one of its task siblings) exists here; an
        absent absolute path may name a file that already lives on the site.
        """

        references = set(self._iter_operation_references(payload))
        if not references:
            return
        roots = self._unique_paths(source_roots)
        tasks = int(getattr(self, "n_tasks", 1) or 1)

        def visit(value: Any, location: Tuple[Any, ...]) -> Any:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    yield from visit(item, (*location, key))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    yield from visit(item, (*location, index))
            elif isinstance(value, str):
                reference = self._strip_file_locator(value)
                if reference not in references:
                    return
                target = self._external_input_target(
                    reference, source_roots=roots, external_root=external_root
                )
                if target is None:
                    return
                path = Path(reference)
                siblings = (
                    path.with_name(f"{path.stem}_{task}{path.suffix}")
                    for task in range(1, tasks + 1)
                )
                if path.exists() or any(sibling.exists() for sibling in siblings):
                    yield location, str(target) + value[len(reference) :]

        yield from visit(payload, ())

    @staticmethod
    def _set_payload_value(data: Any, location: Tuple[Any, ...], value: Any) -> None:
        for key in location[:-1]:
            data = data[key]
        data[location[-1]] = value

    @staticmethod
    def _relative_artifact_reference(reference: str, manifest: Path) -> str:
        import os

        path = Path(reference)
        return (
            os.path.relpath(path, manifest.parent) if path.is_absolute() else reference
        )

    @staticmethod
    def _map_payload_paths(
        value: Any,
        *,
        source_project: Path,
        target_project: Path,
    ) -> Any:
        """Map absolute project paths in a JSON-like payload to another project."""

        if isinstance(value, Mapping):
            return {
                key: JobRemoteMixin._map_payload_paths(
                    item,
                    source_project=source_project,
                    target_project=target_project,
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                JobRemoteMixin._map_payload_paths(
                    item,
                    source_project=source_project,
                    target_project=target_project,
                )
                for item in value
            ]
        if isinstance(value, tuple):
            return [
                JobRemoteMixin._map_payload_paths(
                    item,
                    source_project=source_project,
                    target_project=target_project,
                )
                for item in value
            ]
        if isinstance(value, Path):
            return JobRemoteMixin._map_payload_paths(
                str(value),
                source_project=source_project,
                target_project=target_project,
            )
        if isinstance(value, str):
            source = str(source_project)
            if source and source in value:
                return value.replace(source, str(target_project))
        return value

    @staticmethod
    def _unique_paths(paths: Iterable[Union[str, Path]]) -> List[Path]:
        unique: List[Path] = []
        seen: set[str] = set()
        for value in paths:
            if value is None:
                continue
            try:
                path = Path(value).expanduser()
            except TypeError:
                continue
            candidates = [path]
            if path.is_absolute():
                try:
                    resolved = path.resolve()
                except OSError:
                    resolved = path
                candidates.append(resolved)
            for candidate in candidates:
                text = str(candidate)
                if text in {"", "."} or candidate.anchor == text:
                    continue
                if text in seen:
                    continue
                seen.add(text)
                unique.append(candidate)
        return unique

    @staticmethod
    def _project_root_from_artifact_path(value: Union[str, Path]) -> Optional[Path]:
        text = JobRemoteMixin._strip_file_locator(value)
        try:
            path = Path(text).expanduser()
        except TypeError:
            return None
        if not path.is_absolute():
            return None
        parts = path.parts
        for marker in ("simulations", "jobs"):
            if marker not in parts:
                continue
            index = parts.index(marker)
            if index <= 0:
                continue
            return Path(*parts[:index])
        return None

    @staticmethod
    def _project_root_from_job_path(value: Union[str, Path]) -> Optional[Path]:
        path = Path(value).expanduser()
        if path.suffix:
            path = path.parent
        parts = path.parts
        if "jobs" not in parts:
            return None
        index = parts.index("jobs")
        if index <= 0:
            return None
        return Path(*parts[:index])

    @staticmethod
    def _payload_project_roots(value: Any) -> List[Path]:
        roots: List[Path] = []
        if isinstance(value, Mapping):
            project_path = value.get("project_path")
            if isinstance(project_path, (str, Path)):
                roots.append(Path(project_path).expanduser())
            for item in value.values():
                roots.extend(JobRemoteMixin._payload_project_roots(item))
        elif isinstance(value, (list, tuple)):
            for item in value:
                roots.extend(JobRemoteMixin._payload_project_roots(item))
        elif isinstance(value, (str, Path)):
            root = JobRemoteMixin._project_root_from_artifact_path(value)
            if root is not None:
                roots.append(root)
        return roots

    def _remote_source_projects(
        self,
        local_layout: JobLayout,
        *payloads: Any,
    ) -> List[Path]:
        roots: List[Union[str, Path]] = [local_layout.project]
        for payload in payloads:
            roots.extend(self._payload_project_roots(payload))
        roots.append(self.project_path)
        simulation = getattr(self, "simulation", None)
        if simulation is not None:
            sim_project = getattr(simulation, "project_path", None)
            if sim_project is not None:
                roots.append(sim_project)
        return self._unique_paths(roots)

    @staticmethod
    def _map_payload_project_roots(
        payload: Mapping[str, Any],
        *,
        source_projects: Iterable[Path],
        target_project: Path,
    ) -> Dict[str, Any]:
        data: Any = dict(payload)
        source_projects = sorted(
            JobRemoteMixin._unique_paths(source_projects),
            key=lambda path: len(str(path)),
            reverse=True,
        )
        for source_project in source_projects:
            data = JobRemoteMixin._map_payload_paths(
                data,
                source_project=source_project,
                target_project=target_project,
            )
        return data

    @staticmethod
    def _assert_remote_payload_has_no_local_roots(
        payload: Mapping[str, Any],
        *,
        source_projects: Iterable[Path],
        target_project: Path,
        payload_name: str,
    ) -> None:
        text = json.dumps(payload, cls=CustomJSONEncoder)
        target_text = str(target_project)
        remaining = [
            str(path)
            for path in JobRemoteMixin._unique_paths(source_projects)
            if str(path) != target_text and str(path) in text
        ]
        if not remaining:
            return
        compact = ", ".join(remaining[:3])
        if len(remaining) > 3:
            compact = f"{compact}, ..."
        raise ValueError(
            f"Remote-staged {payload_name} still contains local project path(s): "
            f"{compact}. The job was not submitted because the solver would try "
            "to open local files on the remote site."
        )

    @staticmethod
    def _payload_for_layout(
        payload: Mapping[str, Any],
        *,
        source: JobLayout,
        target: JobLayout,
        source_projects: Iterable[Path] = (),
    ) -> Dict[str, Any]:
        data = JobRemoteMixin._map_payload_project_roots(
            payload,
            source_projects=[source.project, *source_projects],
            target_project=target.project,
        )
        data["project_path"] = str(target.project)
        reference = data.get("simulation")
        if isinstance(reference, Mapping):
            reference = dict(reference)
            data["simulation"] = reference
            reference.pop("relative_path", None)
            reference["absolute_path"] = str(target.simulation_file)
        else:
            data["simulation"] = str(target.simulation_file)
        data["result_path"] = str(target.result_dir)
        return data

    def _saved_layout(self) -> JobLayout:
        from frequensolve.simulation.jobs.base import JobLayout

        job_file = self._file if self._file is not None else self.save()
        with open(job_file, "r") as f:
            payload = json.load(f)
        return JobLayout.from_payload(payload, job_file=job_file)

    @staticmethod
    def _iter_file_references(value: Any) -> Iterable[str]:
        if isinstance(value, Mapping):
            yield from JobRemoteMixin._operation_references_here(value)
            derivatives = value.get("observed_derivatives")
            if isinstance(derivatives, Mapping):
                df = derivatives.get("df")
                if isinstance(df, (str, Path)):
                    yield JobRemoteMixin._strip_file_locator(df)
            for key, item in value.items():
                if key in _PROJECT_FILE_REFERENCE_KEYS and isinstance(
                    item, (str, Path)
                ):
                    yield JobRemoteMixin._strip_file_locator(item)
                yield from JobRemoteMixin._iter_file_references(item)
        elif isinstance(value, list):
            for item in value:
                yield from JobRemoteMixin._iter_file_references(item)

    @staticmethod
    def _iter_operation_references(value: Any) -> Iterable[str]:
        """Yield the operator and regularization inputs a payload names.

        These are the per-call files (directions, objective vectors, control
        states, linearization states and backgrounds, regularization inputs)
        that :meth:`remote_input_files` stages with the job when they lie
        outside the project; data and geometry references are not included.
        """

        if isinstance(value, Mapping):
            yield from JobRemoteMixin._operation_references_here(value)
            for item in value.values():
                yield from JobRemoteMixin._iter_operation_references(item)
        elif isinstance(value, list):
            for item in value:
                yield from JobRemoteMixin._iter_operation_references(item)

    @staticmethod
    def _operation_references_here(value: Mapping[str, Any]) -> Iterable[str]:
        """Yield operation inputs of the sections held directly by ``value``."""

        for section, input_keys in (
            ("control_sensitivities", ("direction", "current", "input", "observed")),
            ("Image", ("direction",)),
        ):
            config = value.get(section)
            if isinstance(config, Mapping):
                for key in input_keys:
                    path = config.get(key)
                    if isinstance(path, (str, Path)):
                        yield JobRemoteMixin._strip_file_locator(path)
        operator = value.get("fwi_operator")
        if isinstance(operator, Mapping):
            keys = ["model_direction"]
            if operator.get("action") != "linearize" and not (
                operator.get("action") == "solve" and "reflectivity" in operator
            ):
                keys.append("state")
                keys.append("background")
            if operator.get("action") in {"jvp", "normal", "solve", "wri"}:
                keys.append("direction")
            if operator.get("action") in {"jvp", "normal", "receiver_jvp", "solve"}:
                keys.append("direction_set")
            if operator.get("action") == "vjp":
                keys.append("objective_vector")
            for key in keys:
                path = operator.get(key)
                if isinstance(path, (str, Path)):
                    yield JobRemoteMixin._strip_file_locator(path)
            if operator.get("action") == "normal":
                for path in operator.get("directions") or ():
                    if isinstance(path, (str, Path)):
                        yield JobRemoteMixin._strip_file_locator(path)
            for section, key in (("controls", "state"), ("extension", "direction")):
                path = operator.get(section, {}).get(key)
                if isinstance(path, (str, Path)):
                    yield JobRemoteMixin._strip_file_locator(path)
        regularization = value.get("Regularization")
        if isinstance(regularization, Mapping):
            keys = ["metric", "lower", "upper"]
            if regularization.get("operation") != "prepare":
                keys.append("context")
            for key in keys:
                path = regularization.get(key)
                if isinstance(path, (str, Path)):
                    yield JobRemoteMixin._strip_file_locator(path)
            for path in regularization.get("inputs") or ():
                if isinstance(path, (str, Path)):
                    yield JobRemoteMixin._strip_file_locator(path)

    @staticmethod
    def _strip_file_locator(value: Union[str, Path]) -> str:
        text = str(value)
        if ":" not in text:
            return text
        file_part, _ = text.split(":", 1)
        if Path(file_part).suffix:
            return file_part
        return text

    @staticmethod
    def _rsf_sidecar_references(pair: Optional[tuple[Path, Path]]) -> Iterable[Path]:
        if pair is None:
            return []
        local, _remote = pair
        local = Path(local)
        if local.suffix.lower() != ".rsf" or not local.exists():
            return []
        sidecar = rsf_binary_path(local)
        if sidecar is None or not sidecar.exists():
            return []
        return [sidecar]

    def _remote_project_file_pair(
        self,
        value: Union[str, Path],
        *,
        source_project: Path,
        remote_project: Path,
        source_projects: Iterable[Path] = (),
        external_root: Optional[Path] = None,
    ) -> Optional[tuple[Path, Path]]:
        path = Path(value)
        source_roots = self._unique_paths([source_project, *source_projects])
        relative: Optional[Path] = None
        if path.is_absolute():
            for root in source_roots:
                try:
                    relative = path.relative_to(root)
                    break
                except ValueError:
                    continue
            if relative is None:
                if external_root is None:
                    return None
                target = self._external_input_target(
                    path, source_roots=source_roots, external_root=external_root
                )
                local = Path(os.path.normpath(path))
                if target is None or not local.exists():
                    return None
                return local, target
            local_candidates = [root / relative for root in source_roots]
            if path not in local_candidates:
                local_candidates.append(path)
        else:
            relative = path
            local_candidates = [root / relative for root in source_roots]
        for local in local_candidates:
            if local.exists():
                return local, remote_project / relative
        return None
