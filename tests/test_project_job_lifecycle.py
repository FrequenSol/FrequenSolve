import json
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import sympy as sp

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.orchestrator.sites.base import JobStatus, RunHandle, RunResult
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project.project import Project
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.artifact_contract import ArtifactRecord, task_result_path
from frequensolve.simulation.jobs import (
    BaseJob,
    FrequencyDomainJob,
    JobLayout,
    TimeDomainJob,
)
from frequensolve.simulation.jobs.artifacts import RunMetadata, TraceManifest
from frequensolve.simulation.solver import SolverConfig


def _run_artifact(result_path, relative_path, *, representation):
    return ArtifactRecord.from_fs(
        {
            "id": str(relative_path),
            "role": "visualization" if representation == "vtk" else "trace",
            "representation": representation,
            "schema": "test-artifact-1",
            "path": str(relative_path),
            "retention": "durable",
            "bytes": 0,
        },
        result_path=result_path,
    )


def _project_with_trace_simulation(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    return project, sim


@pytest.mark.parametrize("frequencies", [[3], [3, 7.5], [3 - 0.5j]])
@pytest.mark.parametrize("grading", [{}, {"adapt_sources": 0, "adapt_receivers": 2}])
def test_saved_job_reload_preserves_exact_input_fingerprints(
    tmp_path, frequencies, grading
):
    _, simulation = _project_with_trace_simulation(tmp_path)
    simulation.mesh.set_adapt(elems_per_wave=0.5, order=2, **grading)
    job = FrequencyDomainJob("stable", simulation, frequencies)
    job.save()
    _commit_task_result(job, 1)
    fingerprints = job._artifact_contract_fingerprints()
    simulation_bytes = simulation._file.read_bytes()
    job_bytes = job.job_file.read_bytes()

    restored = FrequencyDomainJob.load(job.job_file)
    restored.save()

    assert restored.simulation._file.read_bytes() == simulation_bytes
    assert restored.job_file.read_bytes() == job_bytes
    assert restored._artifact_contract_fingerprints() == fingerprints
    assert restored.plan_tasks()["strict_current_tasks"] == [1]
    restored.simulation.mesh.adapt.order += 1
    restored.save()
    assert restored.plan_tasks()["strict_current_tasks"] == []


def _commit_task_result(
    job,
    task,
    *,
    state="success",
    code=0,
    artifact=True,
    solver=None,
    timings=None,
    resources=None,
):
    """Commit one exact v2 task result for lifecycle tests."""

    fingerprints = job._artifact_contract_fingerprints()
    assert fingerprints is not None
    records = []
    if artifact:
        relative = f"opaque/task-{task}.h5"
        payload = job._result_path / relative
        payload.parent.mkdir(parents=True, exist_ok=True)
        payload.touch()
        records.append(
            {
                "id": "traces",
                "role": "simulated_traces",
                "representation": "hdf5_shard",
                "schema": "fs-trace-shard-2",
                "path": relative,
                "retention": "durable",
                "bytes": payload.stat().st_size,
            }
        )
    result = task_result_path(job._result_path, task)
    result.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "schema": "fs-task-result-2",
        "partition": {
            "task": task,
            "task_count": job.n_tasks,
            "frequency": {
                "real": float(np.real(job.f_list[task - 1])),
                "imag": float(np.imag(job.f_list[task - 1])),
            },
        },
        "fingerprints": fingerprints,
        "status": {"state": state, "code": code},
        "artifacts": records,
    }
    for key, value in (
        ("solver", solver),
        ("timings", timings),
        ("resources", resources),
    ):
        if value:
            document[key] = value
    result.write_text(json.dumps(document))
    return job._result_path / records[0]["path"] if records else None


def test_project_save_load_uses_relative_simulation_paths(tmp_path):
    project, sim = _project_with_trace_simulation(tmp_path)

    project_file = project.save()
    payload = json.loads(project_file.read_text())
    loaded = Project.load(project_file)

    assert payload["simulations"] == ["simulations/simple/simple.json"]
    assert loaded.path == project.path
    assert loaded.simulations["simple"].name == sim.name
    assert loaded.simulations["simple"]._project is loaded


def test_job_layout_uses_base_only_for_relative_paths():
    relative = JobLayout.from_payload(
        {
            "project_path": "/shared/frequensolve",
            "simulation": "simulations/simple/simple.json",
            "result_path": "jobs/simple/freq/results",
            "name": "freq",
        }
    )
    absolute = JobLayout.from_payload(
        {
            "project_path": "/shared/frequensolve",
            "simulation": "/models/simple/simple.json",
            "result_path": "/scratch/results/simple/freq",
            "name": "freq",
        }
    )

    assert relative.simulation_file == Path(
        "/shared/frequensolve/simulations/simple/simple.json"
    )
    assert relative.result_dir == Path("/shared/frequensolve/jobs/simple/freq/results")
    assert absolute.simulation_file == Path("/models/simple/simple.json")
    assert absolute.result_dir == Path("/scratch/results/simple/freq")


def test_generic_load_dispatches_saved_project_job_and_simulation(tmp_path):
    project, sim = _project_with_trace_simulation(tmp_path)
    project_file = project.save()
    sim_file = sim.save()
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job_file = job.save()

    loaded_project = fs.load(project_file)
    loaded_sim = fs.load(sim_file)
    loaded_job = fs.load(job_file)

    assert isinstance(loaded_project, Project)
    assert loaded_project.path == project.path
    assert loaded_sim.name == sim.name
    assert isinstance(loaded_job, FrequencyDomainJob)
    assert loaded_job.name == job.name
    assert loaded_job.simulation.name == sim.name


def test_generic_load_infers_trace_store(tmp_path):
    trace_file = tmp_path / "traces.h5"
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(trace_file, "w") as h5:
        h5.create_dataset("frequency", data=np.array([10.0]))
        dset = h5.create_dataset(
            "surface",
            data=np.zeros((1, 1, 1, 1), dtype=np.float32),
        )
        dset.attrs["dims"] = ["receiver", "component", "shot", "frequency"]
        dset.attrs["layout_kind"] = ["dense_trace_v1"]
        dset.attrs["receiver"] = np.array([101], dtype=np.int32)
        dset.attrs["component"] = np.array(["p"], dtype=string_dtype)
        dset.attrs["shot"] = np.array([1], dtype=np.int32)

    traces = fs.load(trace_file)

    assert isinstance(traces, TraceDataset)
    assert traces.manifest.groups == ["surface"]
    assert traces.manifest.frequencies == {1: 10.0}


def test_successful_run_result_opens_images_through_its_site():
    expected = object()
    job = SimpleNamespace(load_images=lambda: None)
    site = SimpleNamespace(fetch_image=lambda requested: expected)
    result = RunResult(
        job=job,
        status=JobStatus(state="completed", return_code=0),
        site=site,
    )

    assert result.images() is expected


def test_project_save_serializes_solver_hp_sympy_policy(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    epw = sp.Symbol("epw")
    sim += SolverConfig(
        refinements=["h", "h", "h", "a"],
        hp={
            "order": sp.Piecewise(
                (4, epw < 2.0),
                (3, True),
            ),
            "overrides": [
                {
                    "classifier": "physics",
                    "value": "acoustic",
                    "order": sp.Piecewise(
                        (5, epw < 1.5),
                        (4, True),
                    ),
                },
            ],
            "order_x": {"min": 2, "max": 4},
        },
    )

    project_file = project.save()
    payload = json.loads(project_file.read_text())
    sim_payload = json.loads((project.path / payload["simulations"][0]).read_text())

    assert sim_payload["Solver"]["hp"] == {
        "order": {
            "op": "case",
            "branches": [
                {
                    "if": {"op": "<", "args": [{"var": "epw"}, {"value": 2.0}]},
                    "then": 4,
                }
            ],
            "else": 3,
        },
        "overrides": [
            {
                "classifier": "physics",
                "value": "acoustic",
                "order": {
                    "op": "case",
                    "branches": [
                        {
                            "if": {
                                "op": "<",
                                "args": [{"var": "epw"}, {"value": 1.5}],
                            },
                            "then": 5,
                        }
                    ],
                    "else": 4,
                },
            },
        ],
        "order_x": {"min": 2, "max": 4},
    }


def test_project_api_rejects_auto_migrate_option(tmp_path):
    project, _ = _project_with_trace_simulation(tmp_path)
    project_file = project.save()

    with pytest.raises(TypeError):
        Project.load(project_file, auto_migrate=True)
    with pytest.raises(TypeError):
        Project(name="project", path=tmp_path / "other", auto_migrate=True)


def test_loaded_copied_job_uses_explicit_project_override(tmp_path):
    original = Project(name="project", path=tmp_path / "original")
    sim = original.new_simulation(name="simple", physics="acoustic", dimension=2)
    mesh_file = original.path / "simulations" / "simple" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()

    copied_root = tmp_path / "copied"
    shutil.copytree(original.path, copied_root)
    copied_job_file = copied_root / "jobs" / "simple" / "freq" / "freq.json"
    copied_sim_file = copied_root / "simulations" / "simple" / "simple.json"

    job_payload = json.loads(copied_job_file.read_text())
    job_payload["project_path"] = str(original.path)
    job_payload["simulation"] = str(
        original.path / "simulations" / "simple" / "simple.json"
    )
    copied_job_file.write_text(json.dumps(job_payload))

    sim_payload = json.loads(copied_sim_file.read_text())
    sim_payload["project_path"] = str(original.path)
    copied_sim_file.write_text(json.dumps(sim_payload))

    loaded = BaseJob.load(copied_job_file, project_path=copied_root)
    assert loaded.project_path == copied_root.resolve()
    assert loaded.simulation._file == copied_sim_file.resolve()

    loaded.save()
    job_payload = json.loads(copied_job_file.read_text())
    sim_payload = json.loads(copied_sim_file.read_text())

    assert job_payload["project_path"] == str(copied_root.resolve())
    assert job_payload["simulation"] == "simulations/simple/simple.json"
    assert sim_payload["project_path"] == str(copied_root.resolve())
    assert str(original.path) not in json.dumps(job_payload)
    assert str(original.path) not in json.dumps(sim_payload)

    staged_job, remote_job = loaded.save_for_remote("Dummy", Path("/scratch/run"))
    staged_sim, remote_sim = loaded.save_simulation_for_remote(
        "Dummy", Path("/scratch/run")
    )
    staged_job_payload = json.loads(Path(staged_job).read_text())
    staged_sim_payload = json.loads(Path(staged_sim).read_text())

    assert remote_job == Path("/scratch/run/jobs/simple/freq/freq.json")
    assert remote_sim == Path("/scratch/run/simulations/simple/simple.json")
    assert staged_job_payload["project_path"] == "/scratch/run"
    assert staged_job_payload["simulation"] == str(remote_sim)
    assert staged_sim_payload["project_path"] == "/scratch/run"
    assert str(original.path) not in json.dumps(staged_job_payload)
    assert str(original.path) not in json.dumps(staged_sim_payload)
    assert str(copied_root.resolve()) not in json.dumps(staged_job_payload)
    assert str(copied_root.resolve()) not in json.dumps(staged_sim_payload)


def test_remote_staging_rewrites_stale_absolute_artifact_roots(tmp_path, monkeypatch):
    original = Project(name="project", path=tmp_path / "original")
    sim = original.new_simulation(name="simple", physics="acoustic", dimension=2)
    mesh_file = original.path / "simulations" / "simple" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()

    copied_root = tmp_path / "copied"
    shutil.copytree(original.path, copied_root)
    copied_job_file = copied_root / "jobs" / "simple" / "freq" / "freq.json"
    copied_sim_file = copied_root / "simulations" / "simple" / "simple.json"
    loaded = BaseJob.load(copied_job_file, project_path=copied_root)
    loaded.save()

    sim_payload = json.loads(copied_sim_file.read_text())
    sim_payload["Mesh"]["file"] = str(mesh_file)
    copied_sim_file.write_text(json.dumps(sim_payload))
    monkeypatch.setattr(loaded.simulation, "save", lambda: copied_sim_file)
    staged_sim, _ = loaded.save_simulation_for_remote("Dummy", Path("/scratch/run"))
    staged_payload = json.loads(Path(staged_sim).read_text())

    assert staged_payload["Mesh"]["file"] == "/scratch/run/simulations/simple/mesh.gmp"
    assert str(original.path) not in json.dumps(staged_payload)
    assert str(copied_root.resolve()) not in json.dumps(staged_payload)


def test_remote_input_files_maps_stale_absolute_refs_to_copied_inputs(tmp_path):
    original = Project(name="project", path=tmp_path / "original")
    sim = original.new_simulation(name="simple", physics="acoustic", dimension=2)
    mesh_file = original.path / "simulations" / "simple" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()

    copied_root = tmp_path / "copied"
    shutil.copytree(original.path, copied_root)
    copied_job_file = copied_root / "jobs" / "simple" / "freq" / "freq.json"
    copied_sim_file = copied_root / "simulations" / "simple" / "simple.json"
    loaded = BaseJob.load(copied_job_file, project_path=copied_root)
    loaded.save()

    sim_payload = json.loads(copied_sim_file.read_text())
    sim_payload["Mesh"]["file"] = str(mesh_file)
    copied_sim_file.write_text(json.dumps(sim_payload))
    shutil.rmtree(original.path)

    pairs = loaded.remote_input_files(Path("/scratch/run"))

    assert (
        copied_root.resolve() / "simulations" / "simple" / "mesh.gmp",
        Path("/scratch/run/simulations/simple/mesh.gmp"),
    ) in pairs


def test_remote_input_files_include_external_acquisition_contract_files(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()

    input_names = {
        "layout_file": "survey-layout.h5",
        "source_file": "survey.sps",
        "receiver_file": "survey.rps",
        "relation_file": "survey.xps",
    }
    input_dir = project.path / "inputs"
    input_dir.mkdir()
    for name in input_names.values():
        (input_dir / name).write_text(name)

    simulation_file = project.path / "simulations" / "simple" / "simple.json"
    payload = json.loads(simulation_file.read_text())
    payload["Acquisition"] = {
        "surveys": [{key: str(input_dir / name) for key, name in input_names.items()}]
    }
    simulation_file.write_text(json.dumps(payload))

    pairs = job.remote_input_files(Path("/remote/project"))

    for name in input_names.values():
        assert (
            input_dir / name,
            Path("/remote/project/inputs") / name,
        ) in pairs


def test_project_copy_rewrites_saved_job_and_simulation_roots(tmp_path):
    original = Project(name="project", path=tmp_path / "original")
    sim = original.new_simulation(name="simple", physics="acoustic", dimension=2)
    mesh_file = original.path / "simulations" / "simple" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0]).save()
    original.save()
    stale_root = tmp_path / "stale"
    original_job_file = original.path / "jobs" / "simple" / "freq" / "freq.json"
    original_sim_file = original.path / "simulations" / "simple" / "simple.json"
    job_payload = json.loads(original_job_file.read_text())
    job_payload["project_path"] = str(stale_root)
    job_payload["simulation"] = str(stale_root / "simulations/simple/simple.json")
    job_payload["result_path"] = str(stale_root / "jobs/simple/freq/results")
    original_job_file.write_text(json.dumps(job_payload))
    sim_payload = json.loads(original_sim_file.read_text())
    sim_payload["project_path"] = str(stale_root)
    original_sim_file.write_text(json.dumps(sim_payload))

    copied = Project.copy(original.path, tmp_path / "copied")
    copied_job_file = copied.path / "jobs" / "simple" / "freq" / "freq.json"
    copied_sim_file = copied.path / "simulations" / "simple" / "simple.json"
    job_payload = json.loads(copied_job_file.read_text())
    sim_payload = json.loads(copied_sim_file.read_text())

    assert job_payload["project_path"] == str(copied.path)
    assert job_payload["simulation"] == "simulations/simple/simple.json"
    assert job_payload["result_path"] == "jobs/simple/freq/results"
    assert sim_payload["project_path"] == str(copied.path)
    assert str(original.path) not in json.dumps(job_payload)
    assert str(original.path) not in json.dumps(sim_payload)
    assert str(stale_root) not in json.dumps(job_payload)
    assert str(stale_root) not in json.dumps(sim_payload)


def test_run_metadata_filters_output_files(tmp_path):
    result_path = tmp_path / "results"
    metadata = RunMetadata(
        result_path=result_path,
        artifacts=tuple(
            _run_artifact(
                result_path,
                relative,
                representation=("vtk" if relative.endswith(".vtu") else "hdf5"),
            )
            for relative in (
                "ParaView/pv_00000.vtu",
                "ParaView/pv_coarse_00000.vtu",
                "ParaView/pv_coarse_00001.vtu",
                "ParaView/pv_fine_00000.vtu",
                "ParaView/pressure_1.vtu",
                "ParaView/pressure_2.vtu",
                "traces/traces_1.h5",
                "ParaView/pv.xmf",
                "ParaView/legacy.xmdf",
            )
        ),
    )

    assert metadata.output_files(kind="vtk", suffix=".vtu") == [
        result_path / "ParaView/pv_00000.vtu",
        result_path / "ParaView/pv_coarse_00000.vtu",
        result_path / "ParaView/pv_coarse_00001.vtu",
        result_path / "ParaView/pv_fine_00000.vtu",
        result_path / "ParaView/pressure_1.vtu",
        result_path / "ParaView/pressure_2.vtu",
    ]
    assert metadata.output_files(kind="vtk", suffix=".vtu", base="pv_coarse") == [
        result_path / "ParaView/pv_coarse_00000.vtu",
        result_path / "ParaView/pv_coarse_00001.vtu",
    ]
    assert metadata.output_files(kind="vtk", suffix=".vtu", base="pv_fine") == [
        result_path / "ParaView/pv_fine_00000.vtu"
    ]
    assert metadata.output_files(kind="vtk", suffix=".vtu", base="pv") == [
        result_path / "ParaView/pv_00000.vtu"
    ]
    assert metadata.output_files(kind="vtk", suffix=".vtu", base="pressure_2") == [
        result_path / "ParaView/pressure_2.vtu"
    ]
    assert metadata.output_files(
        kind="vtk",
        suffix=".vtu",
        base="pressure_2.vtu",
    ) == [result_path / "ParaView/pressure_2.vtu"]
    assert metadata.output_files(kind="xmf") == [result_path / "ParaView/pv.xmf"]
    assert metadata.output_files(kind="xdmf") == [result_path / "ParaView/pv.xmf"]
    assert metadata.output_files(suffix=".xmf") == [result_path / "ParaView/pv.xmf"]
    assert metadata.output_files(kind="xmdf") == [result_path / "ParaView/legacy.xmdf"]
    result = RunResult(
        job=object(),
        status=JobStatus(state="completed", return_code=0),
        run_metadata=metadata,
    )
    assert result.output_files(kind="vtk", suffix=".vtu", base="pressure_1") == [
        result_path / "ParaView/pressure_1.vtu"
    ]


def test_output_file_requires_a_unique_local_match(tmp_path):
    files = [
        "ParaView/field_00000.vtu",
        "ParaView/field_00001.vtu",
        "ParaView/field.pvd",
        "ParaView/field_other_00000.vtu",
    ]
    artifacts = tuple(_run_artifact(tmp_path, p, representation="vtk") for p in files)
    result = RunResult(
        job=object(),
        status=JobStatus(state="completed", return_code=0),
        run_metadata=RunMetadata(result_path=tmp_path, artifacts=artifacts),
    )
    (tmp_path / "ParaView").mkdir()
    for path in (files[0], files[2], files[3]):
        (tmp_path / path).touch()

    assert result.run_metadata.output_file("field_other") == tmp_path / files[3]
    assert result.output_file("field_other") == tmp_path / files[3]
    assert result.output_file("field", suffix=".pvd") == tmp_path / files[2]
    assert result.output_file(suffix=".pvd") == tmp_path / files[2]
    with pytest.raises(FileNotFoundError, match="missing"):
        result.output_file("missing")
    with pytest.raises(ValueError, match="3 files.*output_files"):
        result.output_file("field")
    # A local subset of a remote series is still ambiguous.
    with pytest.raises(ValueError, match="2 files"):
        result.output_file("field", suffix=".vtu")


@pytest.mark.parametrize("known", [False, True])
def test_output_file_fetches_once_and_refreshes_inventory(tmp_path, known):
    path = tmp_path / "mesh_00000.vtu"
    artifact = _run_artifact(tmp_path, path.name, representation="vtk")
    metadata = RunMetadata(result_path=tmp_path, artifacts=(artifact,))
    calls = []

    def fetch(job, *, kind, suffix):
        calls.append((kind, suffix))
        path.touch()
        job.run_metadata = metadata

    result = RunResult(
        job=SimpleNamespace(),
        status=JobStatus(state="completed", return_code=0),
        site=SimpleNamespace(fetch_output_files=fetch),
        run_metadata=metadata if known else RunMetadata(result_path=tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="mesh"):
        result.output_file("mesh", fetch_missing=False)
    assert result.output_file("mesh", kind="vtk", suffix=".vtu") == path
    assert result.output_file("mesh") == path
    assert result.output_files(base="mesh", existing=True) == [path]
    assert calls == [("vtk", ".vtu")]


def test_run_device_reports_whether_any_committed_solve_ran_on_a_gpu(tmp_path):
    def commit(path, misc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": {"state": "success"}, "misc": misc}))

    operation = tmp_path / "_fs_run" / "operations" / "transient" / "result.json"
    commit(task_result_path(tmp_path, 1), {"mg_grids": 3})
    commit(task_result_path(tmp_path, 2), {"gpu_solve_start_ranks": 0})
    commit(operation, {"transient_device_state_rank0": 0})

    def device(tasks=(), operations=()):
        metadata = RunMetadata(
            result_path=tmp_path,
            task_status={task: "success" for task in tasks},
            operation_status={name: "success" for name in operations},
        )
        return RunResult(
            job=object(),
            status=JobStatus(state="completed", return_code=0),
            run_metadata=metadata,
        ).device

    assert device(tasks=(1, 2), operations=("transient",)) == "cpu"
    assert device(tasks=(3,)) is None  # nothing committed
    commit(task_result_path(tmp_path, 2), {"gpu_solve_start_ranks": 1})
    assert device(tasks=(1, 2)) == "gpu"
    commit(operation, {"transient_device_state_rank0": 1})
    assert device(operations=("transient",)) == "gpu"
    commit(operation, {"transient_gpu_volume": 1})
    assert device(operations=("transient",)) == "gpu"
    assert RunResult(job=object(), status=JobStatus(state="completed")).device is None

    # Solvers that record their execution choice are read from that record,
    # even when a GPU counter of another solve kind is nonzero.
    commit(
        operation,
        {
            "transient_gpu_volume": 1,
            "execution_transient": "cpu",
            "execution_transient_reason": "PML histories are host-resident",
        },
    )
    metadata = RunMetadata(result_path=tmp_path, operation_status={"transient": "ok"})
    result = RunResult(
        job=object(), status=JobStatus(state="completed"), run_metadata=metadata
    )
    assert result.device == "cpu"
    assert result.device_reasons == {"transient": "PML histories are host-resident"}
    commit(operation, {"execution_transient": "gpu", "execution_mg": "cpu"})
    assert result.device == "gpu" and result.device_reasons == {}


def test_trace_manifest_prefers_producer_reported_task_artifact(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    reported = _commit_task_result(job, 1)

    manifest = TraceManifest.from_job(job)

    assert manifest.files == [reported]
    assert manifest.artifacts[0].path == reported


def test_run_metadata_does_not_discover_unregistered_vtu_files(tmp_path):
    result_path = tmp_path / "results"
    paraview = result_path / "ParaView"
    paraview.mkdir(parents=True)
    (paraview / "pv_coarse_00000.vtu").touch()
    (paraview / "pv_fine_00000.vtu").touch()
    metadata = RunMetadata(
        result_path=result_path,
        artifacts=(
            _run_artifact(
                result_path,
                "traces/traces.h5",
                representation="hdf5",
            ),
        ),
    )

    assert metadata.output_files(base="pv_coarse", suffix=".vtu") == []
    assert metadata.output_files(kind="vtu", base="pv_fine") == []
    assert metadata.output_files(kind="vtk", suffix=".vtu", base="pv_coarse") == []


def test_run_metadata_deduplicates_existing_output_file_aliases(tmp_path):
    result_path = tmp_path / "results"
    paraview = result_path / "ParaView"
    lower_paraview = result_path / "paraview"
    paraview.mkdir(parents=True)
    canonical = paraview / "pv_00000.vtu"
    alias = lower_paraview / "pv_00000.vtu"
    canonical.write_text("<VTKFile></VTKFile>")
    if not alias.exists():
        lower_paraview.mkdir(parents=True, exist_ok=True)
        try:
            os.link(canonical, alias)
        except OSError as exc:
            pytest.skip(f"filesystem does not support hard links: {exc}")

    metadata = RunMetadata(
        result_path=result_path,
        artifacts=(
            _run_artifact(
                result_path,
                "ParaView/pv_00000.vtu",
                representation="vtk",
            ),
            _run_artifact(
                result_path,
                "paraview/pv_00000.vtu",
                representation="vtk",
            ),
        ),
    )

    assert metadata.output_files(base="pv", suffix=".vtu", existing=True) == [canonical]


def test_job_vtk_outputs_resolve_under_result_directory(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.vtk("quicklook", path="paraview/qc", fields="pressure")
    job.save()

    assert job.vtk_outputs == {"quicklook": job._result_path / "paraview/qc"}
    assert job.paraview_outputs == job.vtk_outputs


@pytest.mark.parametrize("suffix", ["00000", "000000000012"])
def test_vtk_requests_share_the_default_folder_and_split_by_name(tmp_path, suffix):
    # vtk_outputs names folders; output_files(base=name) names one request's files.
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.vtk("model", properties=["vp"])
    job.vtk("pressure", fields="pressure")
    job.save()
    folder = job._result_path / "ParaView"

    assert job.vtk_outputs == {"model": folder, "pressure": folder}
    metadata = RunMetadata(
        result_path=job._result_path,
        artifacts=tuple(
            _run_artifact(
                job._result_path, f"ParaView/{name}_{suffix}.vtu", representation="vtk"
            )
            for name in ("model", "pressure")
        ),
    )
    assert metadata.output_files(base="pressure") == [folder / f"pressure_{suffix}.vtu"]


def test_job_save_load_persists_required_simulation_inputs(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0, 2.0])

    job_file = job.save()
    payload = json.loads(job_file.read_text())
    loaded = BaseJob.load(job_file)

    assert sim._file.exists()
    assert job_file.exists()
    assert payload["simulation"] == "simulations/simple/simple.json"
    assert payload["Outputs"]["traces"]["path"] == "traces"
    assert "overwrite" not in payload
    assert "max_versions" not in payload
    assert not (job_file.parent / "manifest.json").exists()
    assert loaded.name == "freq"
    assert loaded.simulation.name == "simple"
    assert loaded.f_list == [1.0, 2.0]
    assert loaded._file == job_file


def test_saved_job_names_its_simulation_file_and_reloads_with_its_project(tmp_path):
    project, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])
    expected = (tmp_path / "project/simulations/simple/simple.json").resolve()
    assert job.simulation_file == expected and not expected.exists()

    job.save()

    assert job.simulation_file == sim._file == expected
    # A saved job is reloadable before any submission: the project JSON exists.
    reloaded = Project.load(tmp_path / "project")
    assert reloaded.load_job("freq").simulation_file == expected


def test_reloaded_simulation_resaves_byte_identically(tmp_path):
    # Integer inputs stay integers through a reload, so a job rebuilt on a
    # loaded project has the digest of the result it produced before.
    project, sim = _project_with_trace_simulation(tmp_path)
    sim.mesh.set_adapt(elems_per_wave=2, order=3, f_adapt=20, f_low=5)
    project.save()
    saved = sim._file.read_bytes()
    reloaded = Project.load(tmp_path / "project").simulations["simple"]
    assert reloaded.save().read_bytes() == saved


def test_local_retry_requires_an_earlier_run(tmp_path, monkeypatch):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    site = LocalSite(solver_policy="off")
    with pytest.raises(ValueError, match="no earlier run"):
        site.submit(job, retry=True, validate=False)
    with pytest.raises(ValueError, match="reuse=False"):
        site.submit(job, retry=True, reuse=False, validate=False)


def test_model_properties_can_be_removed_per_layer_or_model_wide(tmp_path):
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0.0, 1.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="water", properties={"vp": 1500.0, "rho": 1000.0})
    model.add_surface(name="seabed", depth=0.5)
    model.add_layer(name="rock", properties={"vp": 3000.0, "vs": 1500.0, "rho": 2400.0})
    model.add_surface(name="bottom", depth=1.0)

    removed = model.layers["rock"].remove_property("Vs")
    assert removed.get() == 1500.0 and "vs" not in model.layers["rock"].properties
    with pytest.raises(KeyError, match="has no property 'vs'"):
        model.layers["rock"].remove_property("vs")
    assert model.remove_property("vp") == ["water", "rock"]
    assert all("vp" not in layer.properties for layer in model.layers)
    with pytest.raises(KeyError, match="No subdomain"):
        model.remove_property("vp")


def test_job_loading_accepts_job_object_and_job_directory(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = TimeDomainJob(name="time", simulation=sim, f_max=5.0, T_max=1.0)

    job_file = job.save()
    loaded_from_object = BaseJob.load(job)
    loaded_from_method = job.load_saved()
    loaded_from_dir = BaseJob.load(job_file.parent)

    assert job.job_file == job_file
    assert loaded_from_object._file == job_file
    assert loaded_from_method._file == job_file
    assert loaded_from_dir._file == job_file
    assert loaded_from_object.name == "time"
    assert loaded_from_object.simulation.name == sim.name


def test_project_load_job_finds_saved_job_by_simulation_and_unique_name(tmp_path):
    project, sim = _project_with_trace_simulation(tmp_path)
    time_job = TimeDomainJob(name="time", simulation=sim, f_max=5.0, T_max=1.0)
    freq_job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])

    time_file = time_job.save()
    freq_file = freq_job.save()

    assert project.job_file("time") == time_file
    assert project.job_file("freq", simulation=sim) == freq_file
    assert project.job_file("freq", simulation="simple") == freq_file
    assert project.load_job("time")._file == time_file
    loaded = project.load_job("freq", simulation="simple")
    assert loaded._file == freq_file
    assert loaded.simulation is project.simulations["simple"]
    assert loaded.simulation is sim
    assert loaded.simulation._project is project
    loaded.simulation.dimension = 3
    project.save()
    assert json.loads(sim._file.read_text())["dimension"] == 3


def test_project_list_jobs_reports_result_status(tmp_path):
    project, sim = _project_with_trace_simulation(tmp_path)
    freq_job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])

    job_file = freq_job.save()
    [row] = project.list_jobs()

    assert row["name"] == "freq"
    assert row["simulation"] == "simple"
    assert row["job_type"] == "FrequencyDomainJob"
    assert row["workflow"] == "forward"
    assert row["n_tasks"] == 1
    assert row["job_file"] == str(job_file)
    assert row["relative_job_file"] == "jobs/simple/freq/freq.json"
    assert row["loaded"] is True
    assert row["results_exist"] is False
    assert row["results_current"] is False

    _commit_task_result(freq_job, 1)
    freq_job.write_run_state(status="completed")

    [row] = project.list_jobs(simulation=sim)
    assert row["results_exist"] is True
    assert row["trace_outputs_exist"] is True
    assert row["results_current"] is True
    assert row["run_status"] == "completed"
    assert row["task_summary"]["complete"] == 1


def test_frequency_domain_job_normalizes_laplace_sign(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)

    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0 + 0.25j])

    assert job.f_list == [1.0 - 0.25j]


def test_time_domain_job_requires_valid_sampling(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)

    with pytest.raises(ValueError, match="either df or T_max"):
        TimeDomainJob(name="td", simulation=sim, f_max=5.0)
    with pytest.raises(ValueError, match="df must be positive"):
        TimeDomainJob(name="td", simulation=sim, f_max=5.0, df=0.0)
    with pytest.raises(ValueError, match="f_max must be greater"):
        TimeDomainJob(name="td", simulation=sim, f_min=5.0, f_max=5.0, df=1.0)
    with pytest.raises(ValueError, match="damping_factor"):
        TimeDomainJob(
            name="td", simulation=sim, f_max=5.0, T_max=1.0, damping_factor=0.5
        )
    with pytest.raises(ValueError, match="only one of damping_factor or laplace"):
        TimeDomainJob(
            name="td",
            simulation=sim,
            f_max=5.0,
            T_max=1.0,
            damping_factor=10.0,
            laplace=-0.1,
        )


def test_time_domain_job_supports_damping_factor_and_direct_laplace(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)

    job = TimeDomainJob(
        name="td",
        simulation=sim,
        f_min=0.0,
        f_max=1.0,
        T_max=2.0,
        damping_factor=10.0,
    )
    expected_laplace = -math.log(10.0) / (2.0 * math.pi * 2.0)

    # Damped sweeps keep the regular zero-frequency sample f = -i*sigma.
    assert [freq.real for freq in job.f_list] == [0.0, 0.5, 1.0]
    assert [freq.imag for freq in job.f_list] == pytest.approx([expected_laplace] * 3)

    direct = TimeDomainJob(
        name="td_direct",
        simulation=sim,
        f_min=0.0,
        f_max=1.0,
        df=0.5,
        laplace=0.25,
    )

    assert [freq.real for freq in direct.f_list] == [0.0, 0.5, 1.0]
    assert [freq.imag for freq in direct.f_list] == pytest.approx([-0.25] * 3)


def test_time_domain_job_exports_half_dimension_wavenumber_contract(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(
        name="acoustic_25d",
        physics="acoustic",
        dimension=2.5,
    )
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    sim.save()
    job = TimeDomainJob(
        name="time",
        simulation=sim,
        f_min=0.0,
        f_max=1.0,
        T_max=2.0,
        k_list=[-0.01, 0.0, 0.01],
        k_weights=[0.5, 1.0, 0.5],
        k_units="1/km",
    )

    payload = job.to_fs(project_relative=True)
    loaded = BaseJob.from_fs(payload, project_path=project.path)

    assert payload["k_list"] == [-0.01, 0.0, 0.01]
    assert payload["k_weights"] == [0.5, 1.0, 0.5]
    assert payload["k_units"] == "1/km"
    assert loaded.k_list == [-0.01, 0.0, 0.01]
    assert loaded.k_weights == [0.5, 1.0, 0.5]
    assert loaded.k_units == "1/km"


def test_job_materializes_wavenumber_generators(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    sim.save()
    job = FrequencyDomainJob(
        name="freq",
        simulation=sim,
        f_list=[1.0],
        k_list=(value for value in [-0.01, 0.0, 0.01]),
        k_weights=(value for value in [0.5, 1.0, 0.5]),
    )
    payload = job.to_fs(project_relative=True)

    assert job.k_list == [-0.01, 0.0, 0.01]
    assert job.k_weights == [0.5, 1.0, 0.5]
    assert payload["k_list"] == [-0.01, 0.0, 0.01]
    assert payload["k_weights"] == [0.5, 1.0, 0.5]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k_list": []}, "must contain at least one"),
        ({"k_list": "123"}, "must be a 1D list"),
        ({"k_list": [[-0.01, 0.0, 0.01]]}, "must be a 1D list"),
        ({"k_list": [0.0, float("nan")]}, "must be finite"),
        ({"k_weights": [1.0]}, "requires k_list"),
        (
            {"k_list": [-0.01, 0.0, 0.01], "k_weights": [1.0]},
            "must match k_list length",
        ),
        ({"k_list": [0.0], "k_units": "  "}, "must be a non-empty string"),
        (
            {"k_list": [0.0], "k_units": "m"},
            "must be valid inverse-length units",
        ),
        (
            {"k_list": [0.0], "k_units": "not-a-unit"},
            "must be valid inverse-length units",
        ),
    ],
)
def test_job_rejects_invalid_wavenumber_contract(tmp_path, kwargs, message):
    _, sim = _project_with_trace_simulation(tmp_path)

    with pytest.raises(ValueError, match=message):
        FrequencyDomainJob(
            name="freq",
            simulation=sim,
            f_list=[1.0],
            **kwargs,
        )


def test_time_domain_job_supports_sparse_hermite_reconstruction(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = TimeDomainJob(
        name="td_hermite",
        simulation=sim,
        f_min=1.0,
        f_max=25.0,
        df=1.0,
        reconstruction="hermite",
        sample_every=4,
        high_frequency_taper=4.0,
        interpolation_time_shift=0.35,
    )

    assert job.workflow == "forward_df"
    assert job.phase_derivatives == 1
    assert job.f_list == [1.0, 5.0, 9.0, 13.0, 17.0, 21.0, 25.0]
    assert len(job.f_list) < 0.3 * 25
    assert job.time_reconstruction == {
        "method": "hermite",
        "target_df": 1.0,
        "sample_every": 4,
        "high_frequency_taper": 4.0,
        "interpolation_time_shift": 0.35,
    }

    job_file = job.save()
    payload = json.loads(job_file.read_text())
    loaded = BaseJob.load(job_file)

    assert payload["workflow"] == "forward_df"
    assert payload["derivative_order"] == 1
    assert payload["time_reconstruction"] == job.time_reconstruction
    assert loaded.f_list == job.f_list
    assert loaded.phase_derivatives == 1
    assert loaded.time_reconstruction == job.time_reconstruction

    legacy_payload = json.loads(job_file.read_text())
    legacy_reconstruction = legacy_payload["time_reconstruction"]
    legacy_reconstruction["frequency_reduction"] = legacy_reconstruction.pop(
        "sample_every"
    )
    job_file.write_text(json.dumps(legacy_payload))
    legacy_loaded = BaseJob.load(job_file)

    assert legacy_loaded.sample_every == 4
    assert legacy_loaded.time_reconstruction["sample_every"] == 4
    assert "frequency_reduction" not in legacy_loaded.time_reconstruction


def test_time_domain_job_hermite_frequencies_are_exact_fine_grid_subset(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    fine = TimeDomainJob(
        name="td_fine",
        simulation=sim,
        f_min=0.0,
        f_max=35.0,
        T_max=3.0,
    )
    quarter = TimeDomainJob(
        name="td_quarter",
        simulation=sim,
        f_min=0.0,
        f_max=25.0,
        T_max=3.0,
        reconstruction="hermite",
        sample_every=4,
    )

    fine_through_25 = [frequency for frequency in fine.f_list if frequency <= 25.0]
    expected = fine_through_25[::4]
    if expected[-1] != fine_through_25[-1]:
        expected.append(fine_through_25[-1])

    assert quarter.f_list == expected
    assert all(frequency in fine.f_list for frequency in quarter.f_list)


def test_local_submit_autosaves_job_and_simulation(monkeypatch, tmp_path):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])
    site = LocalSite(solver_policy="off")

    monkeypatch.setattr(site, "_submit_local_tasks", lambda job, **kwargs: [])

    run = site.submit(job)

    assert run.job is job
    assert sim._file.exists()
    assert job._file.exists()


def test_local_fetch_logs_selects_task_and_frequency(monkeypatch, tmp_path):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0, 20.0])
    job.save()
    job._stdout_path.mkdir(parents=True)
    first = job._stdout_path / "task_1.log"
    second = job._stdout_path / "task_2.log"
    first.write_text("ten hertz")
    second.write_text("twenty hertz")

    site = LocalSite(solver_policy="off")

    assert site.fetch_logs(job) == job._stdout_path
    assert site.fetch_logs(job, task=2) == second
    assert site.fetch_logs(job, frequency=10.0) == first
    assert site.fetch_logs([job], frequency=20.0) == {"freq": second}


def test_job_frequency_status_summary_and_task_timings(tmp_path, capsys):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0, 2.0, 3.0])
    job.save()

    trace_file = _commit_task_result(
        job,
        1,
        timings={"solve_forward": 1.25},
    )
    _commit_task_result(
        job,
        2,
        state="failed",
        code=1,
        artifact=False,
        timings={"solve_forward": 2.5},
    )

    rows = job.frequency_status()

    assert [row["status"] for row in rows] == ["succeeded", "failed", "not_run"]
    assert rows[0]["task"] == 1
    assert rows[0]["frequency"] == 1.0
    assert rows[1]["duration_seconds"] == 2.5
    assert job.frequency_summary() == {
        "total": 3,
        "succeeded": 1,
        "failed": 1,
        "not_run": 1,
    }

    assert job.print_frequency_summary() is None
    captured = capsys.readouterr()

    assert "Job freq: 1/3 frequencies succeeded; 1 failed; 1 not run." in captured.out
    assert job.task_timings() == [
        {
            "task": 1,
            "frequency": 1.0,
            "duration_seconds": 1.25,
            "core_count": None,
            "core_hours": None,
            "status": "succeeded",
            "trace_file": trace_file,
            "dofs": None,
        },
        {
            "task": 2,
            "frequency": 2.0,
            "duration_seconds": 2.5,
            "core_count": None,
            "core_hours": None,
            "status": "failed",
            "trace_file": None,
            "dofs": None,
        },
    ]


def test_job_failed_tasks_reports_reasons(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0, 2.0, 3.0])
    job.save()

    job.write_run_state(
        status="completed",
        tasks=[
            {
                "task_id": 0,
                "status": "error",
                "complete": True,
                "error": "mesh generation failed",
            },
            {
                "task_id": 1,
                "status": "success",
                "complete": True,
                "solver": {
                    "convergence": {
                        "converged": True,
                        "status": "converged",
                        "solve_count": 1,
                        "failure_count": 0,
                        "worst_code": 0,
                        "solves": [
                            {
                                "converged": True,
                                "iterations": 24,
                                "residual": 2.0e-3,
                                "status": "converged",
                            }
                        ],
                    }
                },
            },
        ],
    )

    failures = job.failed_tasks()

    assert [row["task"] for row in failures] == [1, 2]
    assert job.list_failed_tasks() == failures
    assert failures[0]["frequency"] == 1.0
    assert failures[0]["reason"] == "mesh generation failed"
    assert failures[1]["frequency"] == 2.0
    assert failures[1]["reason"] == (
        "Solver residual 0.002 exceeded failure threshold 0.001 after 24 iterations."
    )
    assert failures[1]["solver"]["convergence"]["residual"] == 0.002


def test_job_plot_task_timings(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0, 2.0])
    job.save()
    job.write_run_state(
        status="completed",
        tasks=[
            {"task_id": 0, "status": "success", "duration_seconds": 1.0},
            {"task_id": 1, "status": "success", "duration_seconds": 2.0},
        ],
    )

    ax = job.plot_task_timings()

    assert ax.get_xlabel() == "Frequency (Hz)"
    assert ax.get_ylabel() == "Runtime (s)"
    assert len(ax.patches) == 2


def test_job_task_timings_accepts_native_elapsed_s(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0, 10.0])
    job.save()
    for task, elapsed in enumerate((0.5, 1.25), 1):
        file = job._result_path / f"_fs_run/tasks/task_{task:06d}/result.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(
            json.dumps(
                {
                    "schema": "fs-task-result-2",
                    "partition": {
                        "task": task,
                        "task_count": 2,
                        "frequency": {"real": job.f_list[task - 1], "imag": 0.0},
                    },
                    "fingerprints": job._artifact_contract_fingerprints(),
                    "status": {"state": "success", "code": 0},
                    "timings": {"elapsed": elapsed},
                    "artifacts": [],
                }
            )
        )

    assert [row["duration_seconds"] for row in job.task_timings()] == [0.5, 1.25]


def test_job_plot_task_timings_uses_sparse_ticks(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(
        name="freq",
        simulation=sim,
        f_list=[float(i) for i in range(1, 41)],
    )
    job.save()
    job.write_run_state(
        status="completed",
        tasks=[
            {
                "task_id": index,
                "status": "success",
                "duration_seconds": 10.0,
            }
            for index in range(40)
        ],
    )

    ax = job.plot_task_timings(max_xticks=6)

    assert ax.get_xlabel() == "Frequency (Hz)"
    assert len(ax.get_xticks()) <= 8


def test_job_plot_task_timings_switches_to_lines_for_large_sweeps(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(
        name="freq",
        simulation=sim,
        f_list=[float(i) for i in range(1, 121)],
    )
    job.save()
    job.write_run_state(
        status="completed",
        tasks=[
            {"task_id": index, "status": "success", "duration_seconds": index + 1.0}
            for index in range(120)
        ],
    )

    ax = job.plot_task_timings(max_xticks=6)

    assert len(ax.lines) == 1
    assert len(ax.patches) == 0
    assert len(ax.get_xticks()) <= 8


def test_job_plot_task_timings_supports_core_hours(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0, 20.0])
    job.save()
    job.write_run_state(
        status="completed",
        tasks=[
            {
                "task_id": 0,
                "status": "success",
                "duration_seconds": 1800.0,
                "n_ranks": 2,
                "threads_per_rank": 4,
            },
            {
                "task_id": 1,
                "status": "success",
                "duration_seconds": 3600.0,
                "n_ranks": 1,
                "threads_per_rank": 16,
            },
        ],
    )

    timings = job.task_timings()
    assert timings[0]["core_count"] == 8.0
    assert timings[0]["core_hours"] == 4.0
    assert timings[1]["core_count"] == 16.0
    assert timings[1]["core_hours"] == 16.0

    ax = job.plot_task_timings(unit="core-hours")

    assert ax.get_ylabel() == "Runtime (core-hours)"
    assert [patch.get_height() for patch in ax.patches] == [4.0, 16.0]


def test_job_phase_timings_and_plot(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0, 10.0])
    job.save()
    _commit_task_result(
        job,
        1,
        timings={"setup": 0.2, "assembly": 1.0, "solve_forward": 2.0},
    )
    _commit_task_result(
        job,
        2,
        timings={"setup": 0.3, "assembly": 1.5, "solve_forward": 3.0},
    )

    rows = job.phase_timings(phases=["setup", "assembly", "solve_forward"])

    assert rows == [
        {
            "task": 1,
            "frequency": 5.0,
            "status": "succeeded",
            "total_seconds": 3.2,
            "setup": 0.2,
            "assembly": 1.0,
            "solve_forward": 2.0,
        },
        {
            "task": 2,
            "frequency": 10.0,
            "status": "succeeded",
            "total_seconds": 4.8,
            "setup": 0.3,
            "assembly": 1.5,
            "solve_forward": 3.0,
        },
    ]

    ax = job.plot_phase_timings(phases=["assembly", "solve_forward"])

    assert ax.get_xlabel() == "Frequency (Hz)"
    assert ax.get_ylabel() == "Runtime (s)"
    assert len(ax.patches) == 4


def test_run_result_logs_reuses_fetched_local_logs(tmp_path):
    logs_path = tmp_path / "logs"
    logs_path.mkdir()
    (logs_path / "task_1.log").write_text("completed\n")

    class FetchingSite:
        def fetch_logs(self, job, **kwargs):
            raise AssertionError("existing local logs must not be fetched again")

    result = RunResult(
        job=object(),
        status=JobStatus(state="completed", return_code=0),
        site=FetchingSite(),
        logs_path=logs_path,
    )

    assert result.logs() == logs_path


def test_remote_run_result_refreshes_preexisting_logs_once(tmp_path):
    stale_logs = tmp_path / "logs"
    stale_logs.mkdir()
    (stale_logs / "old.log").write_text("old run\n")
    calls = []

    class FetchingSite:
        def fetch_logs(self, job, **kwargs):
            calls.append((job, kwargs))
            (stale_logs / "old.log").unlink()
            (stale_logs / "current.log").write_text("current run\n")
            return stale_logs

    job = SimpleNamespace(_stdout_path=stale_logs, run_metadata=None)
    site = FetchingSite()
    result = RunHandle(site=site, job=job, mode="batch")._make_result(
        JobStatus(state="completed", return_code=0)
    )

    assert result.logs_path is None
    assert result.logs() == stale_logs
    assert result.logs() == stale_logs
    assert calls == [(job, {})]
    assert [path.name for path in stale_logs.iterdir()] == ["current.log"]


@pytest.mark.parametrize(
    ("cache_state", "kwargs"),
    [
        ("missing", {}),
        ("empty", {}),
        ("populated", {"task": 1}),
    ],
)
def test_run_result_logs_delegates_when_local_cache_cannot_answer(
    tmp_path, cache_state, kwargs
):
    logs_path = tmp_path / "logs"
    if cache_state != "missing":
        logs_path.mkdir()
    if cache_state == "populated":
        (logs_path / "task_1.log").write_text("completed\n")

    job = object()
    fetched = tmp_path / "fetched-logs"
    calls = []

    class FetchingSite:
        def fetch_logs(self, requested_job, **requested_kwargs):
            calls.append((requested_job, requested_kwargs))
            return fetched

    result = RunResult(
        job=job,
        status=JobStatus(state="completed", return_code=0),
        site=FetchingSite(),
        logs_path=logs_path,
    )

    assert result.logs(**kwargs) == fetched
    assert calls == [(job, kwargs)]


def test_native_task_timings_stay_bound_to_the_completed_cloud_run(tmp_path):
    from frequensolve.orchestrator.sites.aws.aws import AWSSite

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    _, sim = _project_with_trace_simulation(tmp_path)
    authored = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0, 10.0])
    authored.save()
    first = AWSSite._snapshot_run_job(authored, "synthetic-first-run")
    second = AWSSite._snapshot_run_job(authored, "synthetic-second-run")
    for run, durations in [(first, [0.5, 1.25]), (second, [7.0, 9.0])]:
        for task, elapsed in enumerate(durations, 1):
            _commit_task_result(
                run,
                task,
                timings={"setup": elapsed / 4, "solve_forward": elapsed * 3 / 4},
            )
        run.collect_task_results()
    assert authored.task_timings() == []  # Authored jobs never select a sibling run.
    assert [r["duration_seconds"] for r in first.task_timings()] == [0.5, 1.25]
    assert [r["duration_seconds"] for r in second.task_timings()] == [7.0, 9.0]
    assert first.frequency_summary() == {
        "total": 2,
        "succeeded": 2,
        "failed": 0,
        "not_run": 0,
    }
    assert [r["total_seconds"] for r in first.phase_timings()] == [0.5, 1.25]
    assert [p.get_height() for p in first.plot_task_timings().patches] == [0.5, 1.25]
    assert len(first.plot_phase_timings().patches) == 4
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "fs-timings-1", "task": 2, "elapsed_s": 50},
        {"schema": "unknown", "task": 1, "elapsed_s": 50},
        {"schema": "fs-timings-1", "task": 1},
        [],
        None,
    ],
)
def test_per_task_timing_reader_does_not_invent_or_misattribute_durations(
    tmp_path, payload
):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0])
    job.save()
    path = task_result_path(job._result_path, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    assert job.task_timings() == []


def test_per_task_timings_reject_stale_metadata_after_job_frequency_edit(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0])
    job.save()
    _commit_task_result(job, 1, timings={"solve_forward": 2.0})
    assert job.task_timings()[0]["duration_seconds"] == 2.0
    job.f_list = [10.0]
    job.plan_tasks(apply=True)
    assert job.task_timings() == []
    assert job.phase_timings() == []


@pytest.mark.parametrize(
    "manifest_payload",
    [
        None,
        [],
        {"execution": {"command_line": ["solver", "--task", "2"]}},
        {"inputs": {"task": {"frequency": 5.0, "outputs_hash": "stale"}}},
    ],
)
def test_per_task_timings_require_a_matching_task_manifest(tmp_path, manifest_payload):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0])
    job.save()
    _commit_task_result(job, 1, timings={"solve_forward": 2.0})
    path = task_result_path(job._result_path, 1)
    document = json.loads(path.read_text())
    document["fingerprints"] = manifest_payload
    path.write_text(json.dumps(document))
    assert job.task_timings() == []
    assert job.phase_timings() == []


def test_per_task_timings_accept_matching_first_task_planner_metadata(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[5.0])
    job.save()
    _commit_task_result(job, 1, timings={"solve_forward": 2.0}, artifact=False)
    assert job.task_timings()[0]["duration_seconds"] == 2.0
    assert job.phase_timings()[0]["total_seconds"] == 2.0


def test_job_result_path_names_the_results_directory(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])

    before_save = job.result_path
    job_file = job.save()
    completed = RunResult(job=job, status=JobStatus(state="completed", return_code=0))

    assert before_save == job_file.parent / "results"
    assert job.result_path == job_file.parent / "results"
    assert BaseJob.load(job_file).result_path == job.result_path
    assert completed.result_path == job.result_path
    with pytest.raises(AttributeError):
        job.result_path = tmp_path


def test_job_loading_accepts_a_structural_saved_job_source(tmp_path):
    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])
    job_file = job.save()
    loaded = BaseJob.load(SimpleNamespace(job_file=job_file))
    assert loaded.job_file == job_file
    assert loaded.f_list == [1.0]


def test_job_staging_rejects_a_simulation_without_save_before_writing(tmp_path):
    job = BaseJob(
        name="unsaveable",
        simulation=SimpleNamespace(),
        workflow="forward",
        f_list=[1.0],
    )
    with pytest.raises(TypeError, match="must support saving before staging"):
        job.save()
    assert job._file is None
    assert not list(tmp_path.iterdir())


def test_timing_axis_preserves_all_rows_when_one_frequency_is_unknown():
    from frequensolve.simulation.jobs.timings import JobTimingMixin

    labels = []
    axes = SimpleNamespace(set_xlabel=labels.append)
    rows = [
        {"task": 1, "frequency": 2.0},
        {"task": 2, "frequency": None},
        {"task": 3, "frequency": 1.0},
    ]
    xs, actual, integer_axis = JobTimingMixin._timing_x_values(
        rows, x="frequency", ax=axes
    )
    assert xs.tolist() == [1.0, 2.0, 3.0]
    assert actual == rows
    assert integer_axis
    assert labels == ["Frequency task"]
    rows[1]["frequency"] = 3.0
    xs, actual, integer_axis = JobTimingMixin._timing_x_values(
        rows, x="frequency", ax=axes
    )
    assert xs.tolist() == [1.0, 2.0, 3.0]
    assert [row["task"] for row in actual] == [3, 1, 2]
    assert not integer_axis


@pytest.mark.parametrize(
    "loader", [BaseJob.load, lambda path: fs.load(path, kind="job")]
)
@pytest.mark.parametrize("path_kind", ["pure", "custom"])
def test_job_loading_preserves_generic_pathlike_inputs(tmp_path, loader, path_kind):
    from pathlib import PurePath

    _, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[1.0])
    job_file = job.save()

    class SavedPath:
        def __fspath__(self):
            return str(job_file)

    source = PurePath(job_file) if path_kind == "pure" else SavedPath()
    loaded = loader(source)
    assert loaded.job_file == job_file
    assert loaded.f_list == [1.0]


def test_rebuilt_job_save_keeps_committed_tasks_current(tmp_path):
    """A fresh job object must save the exact bytes Sauce fingerprinted."""

    project, sim = _project_with_trace_simulation(tmp_path)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0, 12.0])
    job.save()
    job.save()
    committed_bytes = job._file.read_bytes()
    _commit_task_result(job, 1)
    _commit_task_result(job, 2)
    assert job.current_tasks() == [1, 2]

    rebuilt = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0, 12.0])
    rebuilt.save()

    assert rebuilt._file.read_bytes() == committed_bytes
    assert rebuilt.current_tasks() == [1, 2]


def test_successful_run_without_receivers_needs_no_trace_artifacts(tmp_path):
    from types import SimpleNamespace

    from frequensolve.orchestrator.sites.base import JobStatus, RunHandle
    from frequensolve.simulation.artifact_contract import task_result_path

    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition.add_sources(kind="scalar", coords=[[0.25, 0.025]])
    job = fs.FrequencyDomainJob(
        name="vtk",
        simulation=sim,
        f_list=[5.0],
        outputs=fs.VtkOutput.domain(name="pv", fields=["pressure"]),
    )
    job.save()
    assert job.trace_outputs.groups == []
    # The committed task lists only its ParaView output, as Sauce writes it.
    vtu = job._result_path / "ParaView" / "pv_00000.vtu"
    vtu.parent.mkdir(parents=True)
    vtu.write_text("vtk")
    result_file = task_result_path(job._result_path, 1)
    result_file.parent.mkdir(parents=True)
    result_file.write_text(
        json.dumps(
            {
                "schema": "fs-task-result-2",
                "partition": {
                    "task": 1,
                    "task_count": 1,
                    "frequency": {"real": 5.0, "imag": 0.0},
                },
                "fingerprints": job._artifact_contract_fingerprints(),
                "status": {"state": "success", "code": 0},
                "artifacts": [
                    {
                        "id": "visualization:pv:0",
                        "role": "visualization",
                        "representation": "vtu",
                        "schema": "vtk-unstructured-grid-1",
                        "path": "ParaView/pv_00000.vtu",
                        "retention": "durable",
                        "bytes": 3,
                    }
                ],
            }
        )
    )

    run = RunHandle(site=SimpleNamespace(), job=job, id="run", mode="local")
    result = run._make_result(JobStatus(state="completed", return_code=0))
    assert result.status.is_successful
    assert result.trace_manifest is None
    assert result.output_files(suffix=".vtu") == [vtu]


def test_preparing_a_job_writes_a_loadable_project(tmp_path):
    from frequensolve.orchestrator.sites.base import BaseSite

    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="w", physics="acoustic", dimension=2)
    job = fs.FrequencyDomainJob(name="j", simulation=sim, f_list=[5.0])
    BaseSite().prepare_job(job, validate=False)
    assert [s.name for s in fs.Project.load(project.path).simulations] == ["w"]

    custom = tmp_path / "custom"
    project = fs.Project(name="q", path=custom)
    sim = project.new_simulation(name="w", physics="acoustic", dimension=2)
    project.save(file="survey.json")
    BaseSite().prepare_job(
        fs.FrequencyDomainJob(name="j", simulation=sim, f_list=[5.0]), validate=False
    )
    assert sorted(path.name for path in custom.glob("*.json")) == ["survey.json"]
