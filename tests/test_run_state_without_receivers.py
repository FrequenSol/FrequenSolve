"""Run state of frequency-domain jobs whose simulation has no receivers."""

import json

import frequensolve as fs
from frequensolve.seismic import ReceiverNode
from frequensolve.simulation.artifact_contract import task_result_path


def _job(tmp_path, *, receivers=False):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition.add_sources(kind="scalar", coords=[[0.25, 0.025]])
    if receivers:
        sim.acquisition.add_receiver_group(
            "line", ReceiverNode(name="pressure"), [[0.5, 0.025]]
        )
    job = fs.FrequencyDomainJob(
        name="vtk",
        simulation=sim,
        f_list=[5.0],
        outputs=fs.VtkOutput.domain(name="pv", fields=["pressure"]),
    )
    job.save()
    return job


def _commit_vtu_only_task(job, *, state="success"):
    """Commit task 1 with only its ParaView file, as Sauce does without receivers."""

    vtu = job._result_path / "ParaView" / "pv_00000.vtu"
    vtu.parent.mkdir(parents=True, exist_ok=True)
    vtu.write_text("vtk")
    result_file = task_result_path(job._result_path, 1)
    result_file.parent.mkdir(parents=True, exist_ok=True)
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
                "status": {"state": state, "code": 0 if state == "success" else 1},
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
    return vtu


def test_committed_task_without_receivers_is_current(tmp_path):
    job = _job(tmp_path)
    assert not job.is_run_current()
    _commit_vtu_only_task(job)

    assert job.current_tasks() == [1]
    assert job.is_run_current()
    plan = job.plan_tasks()
    assert plan["pending_indices"] == []
    assert [record["task"] for record in plan["skipped_task_records"]] == [1]
    assert plan["skipped_task_records"][0]["path"] is None
    (row,) = job.frequency_status()
    assert row["current"] and row["status"] == "succeeded"
    assert row["trace_file"] is None and not row["trace_exists"]


def test_run_state_without_receivers_records_success(tmp_path):
    job = _job(tmp_path)
    _commit_vtu_only_task(job)

    job.write_run_state(
        status="completed",
        tasks=[{"task_id": 0, "status": "success", "complete": True}],
    )

    state = job.run_state()
    assert state["status"] == "completed"
    assert state["task_summary"]["succeeded"] == 1
    assert state["task_summary"]["failed"] == 0
    assert state["tasks"][0]["path"] is None


def test_task_without_receivers_is_stale_when_its_output_is_gone(tmp_path):
    job = _job(tmp_path)
    vtu = _commit_vtu_only_task(job)
    vtu.unlink()

    assert job.current_tasks() == []
    assert job.plan_tasks()["pending_indices"] == [0]


def test_failed_task_without_receivers_is_not_current(tmp_path):
    job = _job(tmp_path)
    _commit_vtu_only_task(job, state="error")

    assert job.current_tasks() == []


def test_job_with_receivers_still_requires_trace_artifacts(tmp_path):
    job = _job(tmp_path, receivers=True)
    _commit_vtu_only_task(job)

    assert job.current_tasks() == []
    assert not job.is_run_current()
