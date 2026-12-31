"""Problem size (DOFs, elements) reported from committed solver results."""

import json
from types import SimpleNamespace

import pytest

import frequensolve as fs
from frequensolve.orchestrator.sites.base import JobStatus, RunResult
from frequensolve.simulation.artifact_contract import task_result_path
from frequensolve.simulation.jobs.transient import TransientJob


def _commit(job, task, frequency, *, dofs, elements):
    path = task_result_path(job._result_path, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "fs-task-result-2",
                "partition": {
                    "task": task,
                    "task_count": job.n_tasks,
                    "frequency": {"real": frequency, "imag": 0.0},
                },
                "fingerprints": job._artifact_contract_fingerprints(),
                "status": {"state": "success", "code": 0},
                "artifacts": [],
                "timings": {"solve_forward": 0.5},
                "misc": {"fine_grid_dofs": dofs, "fine_grid_elements": elements},
            }
        )
    )


def _job(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition.add_sources(kind="scalar", coords=[[0.25, 0.025]])
    job = fs.FrequencyDomainJob(name="sizes", simulation=sim, f_list=[2.0, 4.0, 8.0])
    job.save()
    return job


def test_frequency_job_reports_dofs_per_task_and_largest_on_the_result(tmp_path):
    job = _job(tmp_path)
    _commit(job, 1, 2.0, dofs=10721, elements=168)
    _commit(job, 2, 4.0, dofs=38214, elements=610)

    assert job.task_dofs() == {1: 10721, 2: 38214}
    rows = job.frequency_status()
    assert [(row["dofs"], row["elements"]) for row in rows] == [
        (10721, 168),
        (38214, 610),
        (None, None),
    ]
    assert [row["dofs"] for row in job.task_timings()] == [10721, 38214]

    result = RunResult(job=job, status=JobStatus(state="completed", return_code=0))
    assert result.dofs == 38214


def test_run_without_committed_results_has_no_size(tmp_path):
    job = _job(tmp_path)

    assert job.task_dofs() == {}
    assert RunResult(job=job, status=JobStatus(state="failed")).dofs is None
    assert RunResult(job=object(), status=JobStatus(state="completed")).dofs is None


def test_transient_job_reads_dofs_from_its_operation_result(monkeypatch):
    stepping = SimpleNamespace(metadata={"misc": {"fine_grid_dofs": 52_000}})
    monkeypatch.setattr(TransientJob, "results", property(lambda self: stepping))
    job = object.__new__(TransientJob)

    assert job.task_dofs() == {1: 52_000}
    assert RunResult(job=job, status=JobStatus(state="completed")).dofs == 52_000


def test_transient_job_without_a_committed_result_has_no_size(monkeypatch):
    def missing(self):
        raise FileNotFoundError("no committed transient result")

    monkeypatch.setattr(TransientJob, "results", property(missing))

    assert object.__new__(TransientJob).task_dofs() == {}


@pytest.mark.parametrize("legacy", [False, True])
def test_task_summary_reports_only_aggregate_measurements(tmp_path, legacy):
    job = _job(tmp_path)
    _commit(job, 2, 4.0, dofs=10721, elements=72)
    path = task_result_path(job._result_path, 2)
    payload = json.loads(path.read_text())
    reading = {"max_per_rank_bytes": 238_000_000, "min_per_rank_bytes": 123}
    payload["resources"] = {"memory": {"before_solve": reading} if legacy else reading}
    payload["timings"]["elapsed"] = 5.3
    payload["solver"] = {
        "convergence": {"solves": [{"iterations": 121, "residual": 4.9e-5}]}
    }
    path.write_text(json.dumps(payload))
    result = job.task_summary(2)
    assert result.memory_bytes == 238_000_000
    assert result.solve_seconds == 5.3
    assert result.iterations == 121
    assert str(result).splitlines()[1:] == [
        "Wall time    5.30 s",
        "Memory       238 MB",
        "Iterations   121",
        "Residual     4.90e-05",
    ]
    assert str(job.task_summary()) == "Task 1  ·  2 Hz  ·  Not run"
    with pytest.raises(IndexError):
        job.task_summary(0)
