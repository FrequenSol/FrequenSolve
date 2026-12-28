import asyncio
import io
import json
import logging
import os
import signal
import sys
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from frequensolve.orchestrator.sites.base import (
    JobStatus,
    RunFailedError,
    RunHandle,
    RunResult,
)
from frequensolve.orchestrator.sites.local import LocalSite, run_task
from frequensolve.orchestrator.sites.local import site as local_module
from frequensolve.orchestrator.sites.local.dask_logging import (
    configure_dependency_logging,
)
from frequensolve.orchestrator.utils.progress import status_table_html


class DummyFuture:
    def __init__(self, result=None):
        self._result = result or {"status": "success"}
        self.status = "finished"
        self.cancelled = False
        self.released = False

    def add_done_callback(self, callback):
        callback(self)

    def result(self):
        return self._result

    def cancel(self):
        self.cancelled = True
        self.status = "cancelled"

    def release(self):
        self.released = True


class OneShotFuture(DummyFuture):
    def __init__(self, result=None):
        super().__init__(result)
        self.result_calls = 0

    def result(self):
        self.result_calls += 1
        if self.result_calls > 1:
            raise RuntimeError("future result requested after terminal poll")
        return self._result


class DummyJob:
    name = "local-job"
    trace_manifest = None
    _stdout_path = None
    run_metadata = None

    def __init__(self):
        self.states = []
        self.removed_packed = False
        self.trace_outputs_ok = True

    def write_run_state(self, status="completed", **extra):
        self.states.append((status, extra))

    def remove_packed_trace_products(self):
        self.removed_packed = True
        return True

    def trace_outputs_exist(self):
        return self.trace_outputs_ok


def make_site(monkeypatch):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    site = LocalSite(solver_policy="off")
    closed = []
    site.close = lambda **kwargs: closed.append(kwargs)
    return site, closed


def make_run(site, job, futures, shutdown_on_completion=True):
    run = RunHandle(site=site, job=job, id="local:test")
    run.backend["futures"] = futures
    run.backend["shutdown_on_completion"] = shutdown_on_completion
    site._futures.extend(futures)
    return run


def test_local_solver_uses_configured_path(tmp_path):
    configured_solver = tmp_path / "configured-solver"
    configured_solver.touch()
    site = object.__new__(LocalSite)
    site.solver = configured_solver

    assert LocalSite._get_solver_path(site) == str(configured_solver)


def test_local_site_uses_profile_environment_without_forwarding_credentials(
    monkeypatch,
):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    monkeypatch.setenv("HPC_PASSWORD", "secret")

    site = LocalSite(environment={"OMP_NUM_THREADS": 2})

    assert site.env["OMP_NUM_THREADS"] == "2"
    assert site.env["MKL_DYNAMIC"] == "FALSE"
    assert site.env["MKL_NUM_THREADS"] == "1"
    assert site.env["VECLIB_MAXIMUM_THREADS"] == "1"
    assert "HPC_PASSWORD" not in site.env


def test_local_site_rejects_credentials_in_profile_environment(monkeypatch):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")

    with pytest.raises(ValueError, match="Credential variable"):
        LocalSite(environment={"HPC_PASSWORD": "secret"})


def test_local_site_profile_can_override_numeric_runtime_defaults(monkeypatch):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")

    site = LocalSite(environment={"MKL_NUM_THREADS": 2})

    assert site.env["MKL_NUM_THREADS"] == "2"


def test_local_task_status_counts_submitted_futures_as_running():
    assert local_module._local_task_status(["pending", "lost", "finished"]) == {
        "successful": 1,
        "failed": 0,
        "running": 2,
        "pending": 0,
        "total": 3,
    }


def test_local_poll_reports_dask_pending_futures_as_running(monkeypatch):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    futures = [DummyFuture(), DummyFuture()]
    for future in futures:
        future.status = "pending"
    run = make_run(site, job, futures, shutdown_on_completion=False)

    status = site._poll_local_run(run)
    panel = status_table_html([run], {0: status})

    assert status.state == "running"
    assert status.message == (
        "tasks: 0 successful, 0 failed, 2 running, 0 pending, 2 total"
    )
    assert status.raw["task_status"] == {
        "successful": 0,
        "failed": 0,
        "running": 2,
        "pending": 0,
        "total": 2,
    }
    assert "running" in panel
    assert "pending" not in panel


def test_local_poll_includes_already_current_tasks_in_progress(monkeypatch):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    job.n_tasks = 90
    futures = [DummyFuture(), *[DummyFuture() for _ in range(70)]]
    for future in futures[1:]:
        future.status = "pending"
    run = make_run(site, job, futures, shutdown_on_completion=False)
    run.backend["task_plan"] = {
        "current_tasks": list(range(1, 20)),
        "pending_indices": list(range(19, 90)),
        "reused_tasks": [],
    }

    status = site._poll_local_run(run)

    assert status.message == (
        "tasks: 20 successful, 0 failed, 70 running, 0 pending, 90 total"
    )
    assert status.raw["task_status"] == {
        "successful": 20,
        "succeeded": 20,
        "failed": 0,
        "running": 70,
        "pending": 0,
        "total": 90,
        "current": 19,
        "submitted_total": 71,
        "includes_current_tasks": True,
    }


def test_local_poll_reports_finished_futures_without_failed_count(monkeypatch):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    run = make_run(site, job, [DummyFuture(), DummyFuture()])

    status = site._poll_local_run(run)

    assert status.state == "completed"
    assert status.raw["task_status"] == {
        "successful": 2,
        "failed": 0,
        "running": 0,
        "pending": 0,
        "total": 2,
    }


@pytest.mark.parametrize("workflow", ["transient", "frequency"])
def test_local_failed_run_reports_the_solver_error_and_log_directory(
    monkeypatch, tmp_path, workflow
):
    # Jobs without a postprocess step (a TransientJob) used to report only counts.
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    job.workflow = workflow
    log = tmp_path / "logs" / "task_1.log"
    failed = {
        "task_id": 0,
        "status": "error",
        "error": "Sauce task reported failed status with code 3: bad mechanism",
        "stdout": str(log),
    }
    run = make_run(site, job, [DummyFuture(failed)], shutdown_on_completion=False)

    status = site._poll_local_run(run)

    assert status.state == "failed"
    assert "bad mechanism" in status.message
    assert str(log.parent) in status.message
    with pytest.raises(RunFailedError, match="bad mechanism"):
        RunResult(job=job, status=status).raise_for_status()


def test_ensure_dask_retains_finished_futures_until_run_finalization(monkeypatch):
    site, _closed = make_site(monkeypatch)
    site.n_workers = 1
    site.threads_per_worker = 2
    site.memory_per_worker = 4096
    site._dask_client = object()
    site._active_n_workers = 1
    site._active_threads_per_worker = 2
    site._active_memory_per_worker = 4096
    future = DummyFuture()
    site._futures = [future]

    site._ensure_dask_for_tasks(1)

    assert site._futures == [future]
    assert not future.released


@pytest.mark.parametrize("outcome", ["completed", "cancelled", "timeout"])
def test_local_shutdown_waits_for_other_submitted_runs(monkeypatch, outcome):
    site, closed = make_site(monkeypatch)
    first = make_run(site, DummyJob(), [DummyFuture()])
    second = make_run(site, DummyJob(), [DummyFuture()])
    pending = second.backend["futures"][0]
    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    if outcome == "cancelled":
        site._cancel_local_run(first)
    elif outcome == "timeout":
        site._timeout_local_run(first, JobStatus(state="timeout", job_id=first.id))
    else:
        assert site._wait_local_run(first).successful

    assert not closed
    assert site._futures == [pending]
    assert not pending.released
    assert site._wait_local_run(second).successful
    assert pending.released
    assert closed == [{"wait": True, "retire": True}]


def test_local_wait_releases_futures_and_closes_by_default(monkeypatch, capsys):
    site, closed = make_site(monkeypatch)
    job = DummyJob()
    futures = [DummyFuture(), DummyFuture()]
    run = make_run(site, job, futures)

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.successful
    assert job.states[-1][0] == "completed"
    assert all(future.released for future in futures)
    assert site._futures == []
    assert closed == [{"wait": True, "retire": True}]
    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.parametrize("tolerate_failures", [0, 4])
def test_local_wait_names_failed_task_errors_and_logs(
    monkeypatch, tmp_path, tolerate_failures
):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    log = tmp_path / "logs" / "task_1.log"
    failed = {
        "task_id": 0,
        "status": "error",
        "error": "Sauce task reported failed status with code 3: bad mechanism",
        "stdout": str(log),
    }
    run = make_run(site, job, [DummyFuture(failed)])
    run.backend["tolerate_failures"] = tolerate_failures
    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    # Exceeding the tolerance fails the run; within it, the run completes.
    assert result.successful == bool(tolerate_failures)
    assert "bad mechanism" in result.status.message
    assert str(log.parent) in result.status.message


def test_wait_all_uses_custom_wait_finalizer(monkeypatch):
    site, _ = make_site(monkeypatch)
    job = DummyJob()
    calls = []

    def wait_fn(run, timeout=None, poll_interval=None):
        calls.append((timeout, poll_interval))
        return run._make_result(
            JobStatus(state="completed", return_code=0, job_id=run.id)
        )

    run = RunHandle(
        site=site,
        job=job,
        id="local:custom",
        _status_fn=lambda run: JobStatus(
            state="completed",
            return_code=0,
            job_id=run.id,
        ),
        _wait_fn=wait_fn,
    )

    [result] = site.wait_all([run], poll_interval=0.0)

    assert result.successful
    assert calls == [(0, 0)]


def test_run_task_supports_solver_pack_mode(monkeypatch, tmp_path):
    captured = {}

    class FakeProcess:
        def wait(self):
            return 0

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        kwargs["stdout"].write("solver output\n")
        return FakeProcess()

    job_file = tmp_path / "job.json"
    job_file.write_text("{}")
    monkeypatch.setattr(local_module.subprocess, "Popen", fake_popen)

    result = run_task(
        str(job_file),
        local_module.PACK_TASK_ID,
        "/solver",
        {},
        n_threads=2,
        stdout_dir=str(tmp_path / "logs"),
    )

    assert result["status"] == "success"
    assert result["stdout"].endswith("pack.log")
    assert captured["args"] == [
        "/solver",
        "-nthreads",
        "2",
        "--job",
        str(job_file),
        "--pack",
    ]
    assert (tmp_path / "logs" / "pack.log").read_text() == (
        f"[INFO] {local_module.logger.name}: Executing: "
        f"/solver -nthreads 2 --job {job_file} --pack\n"
        "solver output\n"
    )


@pytest.mark.parametrize("mesh_only", [False, True])
def test_run_task_local_preparation_skips_sizing(monkeypatch, tmp_path, mesh_only):
    captured = {}

    class FakeProcess:
        def wait(self):
            return 0

    def fake_popen(args, **kwargs):
        captured["args"] = args
        return FakeProcess()

    job_file = tmp_path / "job.json"
    job_file.write_text("{}")
    monkeypatch.setattr(local_module.subprocess, "Popen", fake_popen)

    result = run_task(
        str(job_file),
        local_module.MESH_TASK_ID,
        "/solver",
        {},
        stdout_dir=None,
        mesh_only=mesh_only,
    )

    assert result["status"] == "success"
    assert captured["args"] == [
        "/solver",
        "-nthreads",
        "1",
        "--job",
        str(job_file),
        "--mesh" if mesh_only else "--init-no-size",
    ]


@pytest.mark.parametrize(
    ("platform", "clock"), [("darwin", "CLOCK_MONOTONIC"), ("linux", "CLOCK_BOOTTIME")]
)
def test_task_durations_use_a_clock_that_counts_sleep(monkeypatch, platform, clock):
    # time.monotonic/perf_counter stop while macOS sleeps or Linux suspends.
    clock_id = getattr(local_module.time, clock, 7)
    monkeypatch.setattr(local_module.sys, "platform", platform)
    monkeypatch.setattr(local_module.time, clock, clock_id, raising=False)
    calls = []
    monkeypatch.setattr(
        local_module.time, "clock_gettime", lambda which: calls.append(which) or 5.0
    )

    assert local_module._elapsed_clock() == 5.0
    assert calls == [clock_id]


def test_run_task_reports_elapsed_clock_duration(monkeypatch, tmp_path):
    ticks = iter([100.0, 1379.0])

    class FakeProcess:
        def wait(self):
            return 0

    job_file = tmp_path / "job.json"
    job_file.write_text("{}")
    monkeypatch.setattr(
        local_module.subprocess, "Popen", lambda args, **_: FakeProcess()
    )
    monkeypatch.setattr(local_module, "_elapsed_clock", lambda: next(ticks))

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None)

    assert result["duration_seconds"] == pytest.approx(1279.0)


def test_run_task_adds_fresh_flag(monkeypatch, tmp_path):
    captured = {}

    class FakeProcess:
        def wait(self):
            return 0

    def fake_popen(args, **kwargs):
        captured["args"] = args
        return FakeProcess()

    job_file = tmp_path / "job.json"
    job_file.write_text("{}")
    monkeypatch.setattr(local_module.subprocess, "Popen", fake_popen)

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None, fresh=True)

    assert result["status"] == "success"
    assert captured["args"] == [
        "/solver",
        "-nthreads",
        "1",
        "--job",
        str(job_file),
        "--fresh",
        "--task",
        "1",
    ]


def _task_result_payload(
    *,
    state="success",
    code=0,
    real=2.5,
    imag=-0.05,
    artifacts=None,
):
    return {
        "schema": "fs-task-result-2",
        "partition": {
            "task": 1,
            "task_count": 1,
            "frequency": {"real": real, "imag": imag},
        },
        "fingerprints": {
            "job": f"sha256:{'1' * 64}",
            "simulation": f"sha256:{'2' * 64}",
            "outputs": f"sha256:{'3' * 64}",
        },
        "status": {"state": state, "code": code},
        "solver": {
            "convergence": {
                "converged": state == "success",
                "iterations": 16,
                "residual": 2.2e-3,
            }
        },
        "artifacts": list(artifacts or []),
    }


def _write_local_task_result(tmp_path, payload):
    task_result = tmp_path / "results/_fs_run/tasks/task_000001/result.json"
    task_result.parent.mkdir(parents=True, exist_ok=True)
    task_result.write_text(json.dumps(payload), encoding="utf-8")
    return task_result


@pytest.mark.parametrize("missing", [False, True])
def test_shared_frequency_launcher_checks_each_contract(monkeypatch, tmp_path, missing):
    captured = {}

    class FakeProcess:
        def wait(self):
            return 0

    def popen(args, **kwargs):
        captured["args"] = args
        return FakeProcess()

    monkeypatch.setattr(local_module.subprocess, "Popen", popen)
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [[2.5, -0.05], [3.0, -0.05]],
            }
        )
    )
    for task, frequency in enumerate((2.5, 3.0), 1):
        if missing and task == 2:
            continue
        payload = _task_result_payload(real=frequency)
        payload["partition"].update(task=task, task_count=2)
        path = tmp_path / f"results/_fs_run/tasks/task_{task:06d}/result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload))
    result = run_task(
        str(job), 0, "/solver", {}, n_ranks=4, n_threads=8, frequency_groups=2
    )
    assert captured["args"][:3] == ["mpirun", "-np", "4"]
    assert captured["args"][-2:] == ["--frequency-groups", "2"]
    assert "--task" not in captured["args"]
    assert result["status"] == ("error" if missing else "success")
    rows, errors = local_module._collect_future_results([DummyFuture(result)])
    assert not errors and len(rows) == 2
    assert rows[0]["status"] == "success"
    assert rows[1]["status"] == ("error" if missing else "success")
    assert all(row["n_ranks"] == 2 and row["threads_per_rank"] == 2 for row in rows)


def test_shared_frequency_launcher_requires_equal_groups(tmp_path):
    job = tmp_path / "job.json"
    job.write_text("{}")
    with pytest.raises(ValueError, match="divisible"):
        run_task(str(job), 0, "/solver", {}, n_ranks=3, frequency_groups=2)


def test_shared_fit_poll_does_not_hide_worker_failure(monkeypatch):
    site, _ = make_site(monkeypatch)
    job = DummyJob()
    job.frequency_groups = 2
    future = DummyFuture(
        {
            "group_tasks": [
                {"task_id": 0, "status": "success"},
                {"task_id": 1, "status": "error", "error": "Missing contract"},
            ],
            "status": "error",
        }
    )
    status = site._poll_local_run(make_run(site, job, [future]))
    assert status.state == "failed" and status.return_code == 1
    assert len(status.raw["tasks"]) == 2
    assert status.raw["task_status"]["failed"] == 1
    assert status.raw["task_status"]["successful"] == 1


@pytest.mark.parametrize("threads", [2, 8])
@pytest.mark.parametrize("key", ["ranks_per_task", "procs_per_job"])
def test_shared_fit_submission_is_one_indivisible_band(
    monkeypatch, tmp_path, threads, key
):
    site, _ = make_site(monkeypatch)
    site.executable = "/solver"
    site.threads_per_worker = threads
    calls = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            calls.append((task_id, kwargs))
            return DummyFuture({"task_id": task_id, "status": "success"})

    class BandJob(DummyJob):
        frequency_groups = 2

        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def task_run_plan(self, reuse=True, force=False):
            return {
                "pending_indices": [0, 1] if force else [1],
                "current_tasks": [],
                "reused_tasks": [],
            }

    site._dask_client = FakeClient()
    monkeypatch.setattr(site, "_ensure_dask_for_tasks", lambda count: None)
    with pytest.raises(ValueError, match="Pass either"):
        site._submit_local_tasks(BandJob(), ranks_per_task=2, procs_per_job=1)
    if threads < 4:
        with pytest.raises(ValueError, match="at least 4"):
            site._submit_local_tasks(BandJob(), **{key: 2})
        assert not calls  # Refuse insufficient resources before even meshing.
        return
    submission = site._submit_local_tasks(BandJob(), **{key: 2})
    assert submission.task_plan["pending_indices"] == [0, 1]
    assert len(submission.futures) == 1
    assert [task for task, _ in calls] == [local_module.MESH_TASK_ID, 0]
    launch = calls[1][1]
    assert launch["n_ranks"] == 4 and launch["n_threads"] == 8
    assert launch["frequency_groups"] == 2
    assert launch["retries"] == 0 and launch["fresh"] is True


def test_run_task_reports_failed_producer_task_result(monkeypatch, tmp_path):
    class FakeProcess:
        def wait(self):
            return 0

    monkeypatch.setattr(
        local_module.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(),
    )
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [[2.5, -0.05]],
            }
        )
    )
    task_result = _write_local_task_result(
        tmp_path,
        _task_result_payload(state="failed", code=9),
    )

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None)

    assert result["status"] == "error"
    assert result["complete"] is True
    assert result["task_result"] == str(task_result)
    assert result["error"] == "Sauce task reported failed status with code 9"
    convergence = result["solver"]["convergence"]
    assert convergence["iterations"] == 16
    assert convergence["residual"] == 0.0022


def test_run_task_returns_producer_authored_artifacts(monkeypatch, tmp_path):
    class FakeProcess:
        def wait(self):
            return 0

    monkeypatch.setattr(
        local_module.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(),
    )
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [[2.5, -0.05]],
            }
        )
    )
    artifacts = [
        {
            "id": "receivers",
            "role": "simulated_traces",
            "representation": "hdf5_shard",
            "schema": "fs_trace_payload_shard_v1",
            "path": "traces/opaque-generation-a.h5",
            "retention": "durable",
            "generation": "a",
            "bytes": 4096,
        }
    ]
    task_result = _write_local_task_result(
        tmp_path,
        _task_result_payload(artifacts=artifacts),
    )

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None)

    assert result["status"] == "success"
    assert result["task_result"] == str(task_result)
    assert result["partition"] == {
        "task": 1,
        "task_count": 1,
        "frequency": {"real": 2.5, "imag": -0.05},
    }
    assert result["artifacts"] == artifacts


@pytest.mark.parametrize("contents", [None, "{not-json"])
def test_run_task_rejects_missing_or_malformed_task_result(
    monkeypatch, tmp_path, contents
):
    class FakeProcess:
        def wait(self):
            return 0

    monkeypatch.setattr(
        local_module.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(),
    )
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [2.5],
            }
        )
    )
    if contents is not None:
        task_result = tmp_path / "results/_fs_run/tasks/task_000001/result.json"
        task_result.parent.mkdir(parents=True)
        task_result.write_text(contents, encoding="utf-8")

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None)

    assert result["status"] == "error"
    assert result["complete"] is False
    assert "task_result" not in result
    if contents is None:
        assert "result.json" in result["error"]
    else:
        assert "invalid task result JSON" in result["error"]


def test_run_task_rejects_task_result_for_different_exact_frequency(
    monkeypatch, tmp_path
):
    class FakeProcess:
        def wait(self):
            return 0

    monkeypatch.setattr(
        local_module.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(),
    )
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [[2.5, -0.05]],
            }
        )
    )
    _write_local_task_result(
        tmp_path,
        _task_result_payload(real=2.5, imag=0.0),
    )

    result = run_task(str(job_file), 0, "/solver", {}, stdout_dir=None)

    assert result["status"] == "error"
    assert result["complete"] is False
    assert "reports frequency (2.5+0j), expected (2.5-0.05j)" in result["error"]


@pytest.mark.parametrize("frequency_independent", [False, True])
def test_submit_local_tasks_captures_init_log(
    monkeypatch, tmp_path, frequency_independent
):
    site, _closed = make_site(monkeypatch)
    site.executable = "/solver"
    site.threads_per_worker = 2
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append(
                {
                    "func": func,
                    "job_file": job_file,
                    "task_id": task_id,
                    "args": args,
                    "kwargs": kwargs,
                }
            )
            return DummyFuture(
                {
                    "task_id": task_id,
                    "status": "success",
                    "stdout": str(
                        tmp_path / "logs" / local_module._task_log_name(task_id)
                    ),
                }
            )

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def save(self):
            return self._file

        def task_run_plan(self, reuse=True, force=False):
            return {
                "pending_indices": [0],
                "current_tasks": [],
                "reused_tasks": [],
            }

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "init.log").write_text("stale init log")
    site._dask_client = FakeClient()

    job = FakeJob()
    job.frequency_independent = frequency_independent
    job.workflow = "eikonal"
    submission = site._submit_local_tasks(job)

    assert isinstance(submission, local_module.LocalTaskSubmission)
    assert submissions[0]["task_id"] == local_module.MESH_TASK_ID
    assert submissions[0]["kwargs"]["mesh_only"] is frequency_independent
    assert submissions[0]["kwargs"]["n_threads"] == 2
    assert submissions[0]["kwargs"]["resources"] == {"CPU": 2}
    assert submissions[0]["kwargs"]["stdout_dir"] == str(tmp_path / "logs")
    assert submissions[1]["task_id"] == 0
    assert submissions[1]["kwargs"]["operation"] == (
        "eikonal" if frequency_independent else None
    )
    assert submissions[1]["kwargs"]["stdout_dir"] == str(tmp_path / "logs")
    assert not (tmp_path / "logs" / "init.log").exists()


def test_submit_local_tasks_runs_init_with_all_auto_threads(monkeypatch, tmp_path):
    site, _closed = make_site(monkeypatch)
    site.executable = "/solver"
    site.config.cores = 8
    site.config.memory = 8000
    submissions = []
    initialized = []
    closed = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    def fake_initialize(n_workers=None):
        initialized.append(n_workers)
        (
            site._active_n_workers,
            site._active_threads_per_worker,
            site._active_memory_per_worker,
        ) = site._cluster_settings(n_workers)
        site._dask_client = FakeClient()

    def fake_close(**kwargs):
        closed.append(kwargs)
        site._dask_client = None
        site._active_n_workers = None
        site._active_threads_per_worker = None
        site._active_memory_per_worker = None

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def save(self):
            return self._file

        def task_run_plan(self, reuse=True, force=False):
            return {
                "pending_indices": [0, 1, 2, 3],
                "current_tasks": [],
                "reused_tasks": [],
            }

    site.close = fake_close
    monkeypatch.setattr(site, "_initialize_dask", fake_initialize)

    site._submit_local_tasks(FakeJob())

    assert initialized == [1, 4]
    assert closed == [{"wait": True, "retire": True}]
    assert submissions[0]["task_id"] == local_module.MESH_TASK_ID
    assert submissions[0]["kwargs"]["n_threads"] == 8
    assert submissions[0]["kwargs"]["resources"] == {"CPU": 8}
    assert [item["kwargs"]["n_threads"] for item in submissions[1:]] == [2, 2, 2, 2]


def test_submit_local_tasks_preserves_explicit_n_workers(monkeypatch, tmp_path):
    site, _closed = make_site(monkeypatch)
    site.executable = "/solver"
    site.n_workers = 4
    site.config.cores = 8
    submissions = []
    initialized = []
    closed = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    def fake_initialize(n_workers=None):
        initialized.append(n_workers)
        (
            site._active_n_workers,
            site._active_threads_per_worker,
            site._active_memory_per_worker,
        ) = site._cluster_settings(n_workers)
        site._dask_client = FakeClient()

    def fake_close(**kwargs):
        closed.append(kwargs)
        site._dask_client = None
        site._active_n_workers = None
        site._active_threads_per_worker = None
        site._active_memory_per_worker = None

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def save(self):
            return self._file

        def task_run_plan(self, reuse=True, force=False):
            return {
                "pending_indices": [0, 1],
                "current_tasks": [],
                "reused_tasks": [],
            }

    site.close = fake_close
    monkeypatch.setattr(site, "_initialize_dask", fake_initialize)

    site._submit_local_tasks(FakeJob())

    assert initialized == [4]
    assert closed == []
    assert site._active_n_workers == 4
    assert submissions[0]["task_id"] == local_module.MESH_TASK_ID
    assert submissions[0]["kwargs"]["n_threads"] == 2
    assert [item["kwargs"]["n_threads"] for item in submissions[1:]] == [2, 2]


def test_submit_local_tasks_fresh_run_disables_reuse_and_passes_fresh(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.executable = "/solver"
    site.threads_per_worker = 2
    submissions = []
    plan_calls = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def save(self):
            return self._file

        def task_run_plan(self, reuse=True, force=False):
            plan_calls.append({"reuse": reuse, "force": force})
            return {
                "pending_indices": [0],
                "current_tasks": [],
                "reused_tasks": [],
            }

    site._dask_client = FakeClient()

    site._submit_local_tasks(FakeJob(), fresh_run=True)

    assert plan_calls == [{"reuse": False, "force": True}]
    assert [item["task_id"] for item in submissions] == [local_module.MESH_TASK_ID, 0]
    assert submissions[0]["kwargs"]["fresh"] is True
    assert submissions[1]["kwargs"]["fresh"] is True


def test_auto_dask_sizing_refreshes_for_larger_later_job(monkeypatch):
    site, _closed = make_site(monkeypatch)
    site.config.cores = 16
    site.config.memory = 16000
    site._dask_client = object()
    site._active_n_workers = 1
    site._active_threads_per_worker = 16
    site._active_memory_per_worker = 14400
    closed = []
    initialized = []

    def fake_close(**kwargs):
        closed.append(kwargs)
        site._dask_client = None
        site._active_n_workers = None
        site._active_threads_per_worker = None
        site._active_memory_per_worker = None

    def fake_initialize(n_workers=None):
        initialized.append(n_workers)
        (
            site._active_n_workers,
            site._active_threads_per_worker,
            site._active_memory_per_worker,
        ) = site._cluster_settings(n_workers)
        site._dask_client = object()

    site.close = fake_close
    monkeypatch.setattr(site, "_initialize_dask", fake_initialize)

    site._ensure_dask_for_tasks(16)

    assert closed == [{"wait": True, "retire": True}]
    assert initialized == [16]
    assert site.n_workers is None
    assert site.threads_per_worker is None
    assert site._active_n_workers == 16
    assert site._active_threads_per_worker == 1


@pytest.mark.parametrize("custom_directory", [False, True])
def test_initialize_dask_preserves_auto_requested_settings(
    monkeypatch, tmp_path, custom_directory
):
    captured = {}

    class FakeCluster:
        dashboard_link = "http://127.0.0.1:12345/status"

        def __init__(self, **kwargs):
            captured["cluster"] = kwargs

        def scale(self, _workers):
            pass

        def close(self, timeout=30.0, fast=False):
            captured["cluster_closed"] = {"timeout": timeout, "fast": fast}

    class FakeClient:
        def __init__(self, cluster, timeout):
            captured["client"] = {"cluster": cluster, "timeout": timeout}

        def close(self, timeout=30.0):
            captured["client_closed"] = {"timeout": timeout}

    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    monkeypatch.setattr(local_module, "LocalCluster", FakeCluster)
    monkeypatch.setattr(local_module, "Client", FakeClient)

    directory = tmp_path / "workers" if custom_directory else None
    site = LocalSite(local_directory=directory)
    site.config.cores = 16
    site.config.memory = 16000

    site._initialize_dask(1)

    assert site.n_workers is None
    assert site.threads_per_worker is None
    assert site.memory_per_worker is None
    assert site._active_n_workers == 1
    assert site._active_threads_per_worker == 16
    assert site._active_memory_per_worker == 14400
    assert captured["cluster"]["n_workers"] == 1
    assert captured["cluster"]["threads_per_worker"] == 16
    assert captured["cluster"]["memory_limit"] == "14400MB"
    assert captured["cluster"]["local_directory"] == (
        str(directory) if custom_directory else "/tmp/dask-worker-space"
    )


def test_close_uses_cluster_close_without_retiring_workers(monkeypatch):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    site = LocalSite()
    calls = []

    class FakeClient:
        def cancel(self, futures, force=False):
            calls.append(("cancel", list(futures), force))

        def retire_workers(self, *args, **kwargs):
            raise AssertionError("close should not explicitly retire local workers")

        def close(self, timeout=30.0):
            calls.append(("client.close", timeout))

    class FakeCluster:
        def scale(self, workers):
            raise AssertionError("close should not scale local cluster to zero")

        def close(self, timeout=30.0):
            calls.append(("cluster.close", timeout))

    future = DummyFuture()
    site._dask_client = FakeClient()
    site._dask_cluster = FakeCluster()
    site._futures = [future]
    site._closed = False
    site._active_n_workers = 1
    site._active_threads_per_worker = 16
    site._active_memory_per_worker = 14400

    site.close(wait=True, retire=True, timeout=7.0)

    assert calls == [
        ("cancel", [future], True),
        ("client.close", 7.0),
        ("cluster.close", 7.0),
    ]
    assert site._dask_client is None
    assert site._dask_cluster is None
    assert site._futures == []
    assert site._active_n_workers is None


@pytest.mark.integration
def test_close_stops_a_worker_heartbeat_before_closing_rpc(tmp_path, monkeypatch):
    def capture_worker_errors(path, dask_worker):
        handler = logging.FileHandler(path)
        handler.setLevel(logging.ERROR)
        logging.getLogger("distributed.worker").addHandler(handler)

    def pause_heartbeats(marker, dask_scheduler):
        original = dask_scheduler.handlers["heartbeat_worker"]

        async def heartbeat(comm=None, **kwargs):
            Path(marker).touch()
            await asyncio.sleep(12)
            return original(comm=comm, **kwargs)

        dask_scheduler.handlers["heartbeat_worker"] = heartbeat

    errors = tmp_path / "worker.log"
    marker = tmp_path / "heartbeat-in-flight"
    monkeypatch.setenv("JUPYTER_PLATFORM_DIRS", "1")
    with LocalSite(
        solver=sys.executable,
        n_workers=1,
        threads_per_worker=1,
        memory_per_worker=512,
        dashboard_host="127.0.0.1",
        local_directory=tmp_path / "workers",
    ) as site:
        site._initialize_dask()
        client = site._dask_client_or_raise()
        assert client.submit(sum, [1, 2]).result(timeout=10) == 3
        client.run(capture_worker_errors, str(errors))
        client.run_on_scheduler(pause_heartbeats, str(marker))
        deadline = monotonic() + 12
        while not marker.exists() and monotonic() < deadline:
            sleep(0.02)
        assert marker.exists(), "Expected a heartbeat in flight before shutdown"

    assert (
        "Failed to communicate with scheduler during heartbeat"
        not in errors.read_text()
    )


@pytest.mark.parametrize("skip", [False, "false"])
def test_local_submit_skip_false_bypasses_current_skip(monkeypatch, skip):
    site, _closed = make_site(monkeypatch)
    seen = {}

    class CurrentJob(DummyJob):
        name = "current-job"

        def is_run_current(self):
            return True

    def fake_submit(job, **kwargs):
        seen["kwargs"] = kwargs
        return local_module.LocalTaskSubmission(
            futures=[DummyFuture()], task_plan={"pending_indices": [0]}
        )

    monkeypatch.setattr(site, "_submit_local_tasks", fake_submit)

    run = site.submit(CurrentJob(), skip=skip)

    assert run.mode == "local"
    assert seen["kwargs"]["fresh_run"] is True
    assert run.backend["fresh"] is True


def test_local_submit_force_run_alias_bypasses_current_skip(monkeypatch):
    site, _closed = make_site(monkeypatch)
    seen = {}

    class CurrentJob(DummyJob):
        name = "current-job"

        def is_run_current(self):
            return True

    def fake_submit(job, **kwargs):
        seen["kwargs"] = kwargs
        return local_module.LocalTaskSubmission(
            futures=[DummyFuture()], task_plan={"pending_indices": [0]}
        )

    monkeypatch.setattr(site, "_submit_local_tasks", fake_submit)

    run = site.submit(CurrentJob(), force_run=True)

    assert run.mode == "local"
    assert seen["kwargs"]["fresh_run"] is True
    assert run.backend["fresh"] is True


@pytest.mark.parametrize("options", [{"retry": "true"}, {"retry": True, "force": True}])
def test_local_retry_option_rejects_invalid_or_conflicting_requests(
    monkeypatch, options
):
    site, _closed = make_site(monkeypatch)
    with pytest.raises(ValueError, match="retry"):
        site.submit(DummyJob(), **options)


def test_submit_local_tasks_reports_init_log_on_failure(monkeypatch, tmp_path):
    site, _closed = make_site(monkeypatch)
    site.executable = "/solver"
    site.threads_per_worker = 2
    init_log = tmp_path / "logs" / "init.log"

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            return DummyFuture(
                {
                    "task_id": task_id,
                    "status": "error",
                    "error": "bad mesh",
                    "stdout": str(init_log),
                }
            )

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def save(self):
            return self._file

        def task_run_plan(self, reuse=True, force=False):
            return {
                "pending_indices": [0],
                "current_tasks": [],
                "reused_tasks": [],
            }

    job = FakeJob()
    site._dask_client = FakeClient()

    try:
        site._submit_local_tasks(job)
    except RuntimeError as exc:
        assert "Mesh task failed: bad mesh" in str(exc)
        assert str(init_log) in str(exc)
    else:
        raise AssertionError("Expected mesh failure")
    assert job.states[-1][0] == "failed"
    assert job.states[-1][1]["mesh"]["stdout"] == str(init_log)


def test_local_wait_runs_pack_after_frequency_tasks(monkeypatch, tmp_path):
    site, closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append(
                {
                    "func": func,
                    "job_file": job_file,
                    "task_id": task_id,
                    "args": args,
                    "kwargs": kwargs,
                }
            )
            return DummyFuture({"task_id": task_id, "status": "success"})

    site._dask_client = FakeClient()
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.successful
    assert submissions[-1]["func"] is run_task
    assert submissions[-1]["task_id"] == local_module.PACK_TASK_ID
    assert submissions[-1]["kwargs"]["stdout_dir"] == str(job._stdout_path)
    assert not job.removed_packed
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["pack"]["task_id"] == local_module.PACK_TASK_ID
    assert closed == [{"wait": True, "retire": True}]


def test_local_wait_reports_failed_task_instead_of_packing(monkeypatch, tmp_path):
    site, closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append(task_id)
            return DummyFuture({"task_id": task_id, "status": "success"})

    site._dask_client = FakeClient()
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    reason = (
        "Sauce task reported failed status with code 2: Linear solve did not "
        "converge: FS_MG (primal) stopped with status max_iter"
    )
    futures = [DummyFuture({"task_id": 0, "status": "error", "error": reason})]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.status.state == "failed"
    assert local_module.PACK_TASK_ID not in submissions
    assert f"task 1 ({reason})" in result.status.message
    assert result.status.message.endswith("trace packing not started")
    assert job.states[-1][0] == "failed"
    assert closed == [{"wait": True, "retire": True}]


def test_local_wait_smooth_only_runs_imaging_postprocess(monkeypatch, tmp_path):
    site, closed = make_site(monkeypatch)
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    def fake_ensure(task_count):
        site._active_threads_per_worker = 3
        site._dask_client = FakeClient()

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

    monkeypatch.setattr(site, "_ensure_dask_for_tasks", fake_ensure)
    job = FakeJob()
    run = make_run(site, job, futures=[])
    run.backend["smooth_only"] = True
    run.backend["task_plan"] = {
        "skipped_task_records": [{"task": 1, "status": "succeeded"}]
    }

    result = site._wait_local_run(run)

    assert result.status.state == "completed"
    assert submissions[0]["task_id"] == local_module.SMOOTH_TASK_ID
    assert submissions[0]["kwargs"]["n_threads"] == 3
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["smooth"]["status"] == "success"
    assert closed == [{"wait": True, "retire": True}]


def test_local_submit_postprocess_only_never_plans_frequency_tasks(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    submitted = []

    class PostprocessJob(DummyJob):
        name = "postprocess-only"
        n_tasks = 1

        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def is_run_current(self):
            return False

        def requires_postprocess(self):
            return True

        def postprocess_part_outputs_exist(self):
            return True

        def postprocess_output_exists(self):
            return False

        def needs_postprocess(self):
            return True

    monkeypatch.setattr(site, "check_solver_compatibility", lambda **_: None)
    monkeypatch.setattr(site, "prepare_job", lambda *_, **__: None)
    monkeypatch.setattr(
        site,
        "_submit_local_tasks",
        lambda *args, **kwargs: submitted.append((args, kwargs)),
    )

    run = site.submit(
        PostprocessJob(),
        postprocess_only=True,
        shutdown_on_completion=False,
    )

    assert submitted == []
    assert run.backend["futures"] == []
    assert run.backend["task_plan"]["pending_indices"] == []
    assert run.backend["smooth_only"] is True


def test_local_submit_force_runs_current_postprocess(monkeypatch, tmp_path):
    site, _closed = make_site(monkeypatch)

    class PostprocessJob(DummyJob):
        name = "postprocess-only"
        n_tasks = 1

        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._file.write_text("{}")
            self._stdout_path = tmp_path / "logs"

        def requires_postprocess(self):
            return True

        def postprocess_part_outputs_exist(self):
            return True

        def needs_postprocess(self):
            return False

    monkeypatch.setattr(site, "check_solver_compatibility", lambda **_: None)
    monkeypatch.setattr(site, "prepare_job", lambda *_, **__: None)

    run = site.submit(
        PostprocessJob(),
        postprocess_only=True,
        force_run=True,
        shutdown_on_completion=False,
    )

    assert run.backend["smooth_only"] is True
    assert run.backend["fresh"] is True


def test_local_watch_reuses_terminal_smooth_only_result(monkeypatch, tmp_path):
    site, _closed = make_site(monkeypatch)
    smooth_future = OneShotFuture(
        {"task_id": local_module.SMOOTH_TASK_ID, "status": "success"}
    )

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            return smooth_future

    def fake_ensure(task_count):
        site._active_threads_per_worker = 3
        site._dask_client = FakeClient()

    class FakeJob(DummyJob):
        def __init__(self):
            super().__init__()
            self._file = tmp_path / "job.json"
            self._stdout_path = tmp_path / "logs"

    monkeypatch.setattr(site, "_ensure_dask_for_tasks", fake_ensure)
    job = FakeJob()
    run = RunHandle(
        site=site,
        job=job,
        id="local:test",
        poll_interval=0.0,
        _status_fn=site._poll_local_run,
        _wait_fn=site._wait_local_run,
        _finalize_fn=site._finalize_local_run,
    )
    run.backend["futures"] = []
    run.backend["smooth_only"] = True
    run.backend["task_plan"] = {
        "skipped_task_records": [{"task": 1, "status": "succeeded"}]
    }
    run.backend["shutdown_on_completion"] = False

    statuses = list(run.watch(timeout=1.0, poll_interval=0.0))

    assert [status.state for status in statuses] == ["completed"]
    assert smooth_future.result_calls == 1
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["tasks"] == [{"task": 1, "status": "succeeded"}]
    assert job.states[-1][1]["smooth"] == {
        "task_id": local_module.SMOOTH_TASK_ID,
        "status": "success",
    }


def test_local_wait_runs_smooth_after_imaging_frequency_tasks(monkeypatch, tmp_path):
    site, closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append(
                {
                    "func": func,
                    "job_file": job_file,
                    "task_id": task_id,
                    "args": args,
                    "kwargs": kwargs,
                }
            )
            return DummyFuture({"task_id": task_id, "status": "success"})

    class FakeImagingJob(DummyJob):
        def requires_postprocess(self):
            return True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )
    site._dask_client = FakeClient()
    job = FakeImagingJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = False

    result = site._wait_local_run(run)

    assert result.successful
    assert submissions[-1]["func"] is run_task
    assert submissions[-1]["task_id"] == local_module.SMOOTH_TASK_ID
    assert submissions[-1]["kwargs"]["stdout_dir"] == str(job._stdout_path)
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["smooth"]["task_id"] == local_module.SMOOTH_TASK_ID
    assert result.status.raw["smooth"]["task_id"] == local_module.SMOOTH_TASK_ID
    assert closed == [{"wait": True, "retire": True}]


def test_local_watch_runs_smooth_before_yielding_imaging_completion(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"func": func, "task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    class FakeImagingJob(DummyJob):
        def requires_postprocess(self):
            return True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )
    site._dask_client = FakeClient()
    job = FakeImagingJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = RunHandle(
        site=site,
        job=job,
        id="local:test",
        poll_interval=0.0,
        _status_fn=site._poll_local_run,
        _wait_fn=site._wait_local_run,
        _finalize_fn=site._finalize_local_run,
    )
    run.backend["futures"] = futures
    run.backend["pack_after_tasks"] = False
    run.backend["shutdown_on_completion"] = False
    site._futures.extend(futures)

    statuses = list(run.watch(timeout=1.0, poll_interval=0.0))

    assert [status.state for status in statuses] == ["completed"]
    assert [item["task_id"] for item in submissions] == [local_module.SMOOTH_TASK_ID]
    assert statuses[-1].raw["smooth"]["task_id"] == local_module.SMOOTH_TASK_ID
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["smooth"]["task_id"] == local_module.SMOOTH_TASK_ID


def test_local_watch_reuses_terminal_poll_results_when_finalizing_imaging(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []
    smooth_future = OneShotFuture(
        {"task_id": local_module.SMOOTH_TASK_ID, "status": "success"}
    )

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"func": func, "task_id": task_id, "kwargs": kwargs})
            return smooth_future

    class FakeImagingJob(DummyJob):
        def requires_postprocess(self):
            return True

    site._dask_client = FakeClient()
    job = FakeImagingJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    frequency_future = OneShotFuture({"task_id": 0, "status": "success"})
    run = RunHandle(
        site=site,
        job=job,
        id="local:test",
        poll_interval=0.0,
        _status_fn=site._poll_local_run,
        _wait_fn=site._wait_local_run,
        _finalize_fn=site._finalize_local_run,
    )
    run.backend["futures"] = [frequency_future]
    run.backend["pack_after_tasks"] = False
    run.backend["shutdown_on_completion"] = False
    site._futures.append(frequency_future)

    statuses = list(run.watch(timeout=1.0, poll_interval=0.0))

    assert [status.state for status in statuses] == ["completed"]
    assert frequency_future.result_calls == 1
    assert smooth_future.result_calls == 1
    assert [item["task_id"] for item in submissions] == [local_module.SMOOTH_TASK_ID]
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["tasks"] == [{"task_id": 0, "status": "success"}]
    assert job.states[-1][1]["smooth"] == {
        "task_id": local_module.SMOOTH_TASK_ID,
        "status": "success",
    }


_FAILING_SOLVER = """\
#!{python}
import json
import sys
from pathlib import Path

args = sys.argv[1:]
job_file = Path(args[args.index("--job") + 1])
job = json.loads(job_file.read_text())
if "--task" not in args:
    Path(job["project_path"], "postprocess-ran").touch()
    sys.exit(0)
task = int(args[args.index("--task") + 1])
real, imag = job["f_list"][task - 1]
task_dir = Path(job["project_path"], job["result_path"], "_fs_run", "tasks")
task_dir = task_dir / f"task_{{task:06d}}"
task_dir.mkdir(parents=True, exist_ok=True)
(task_dir / "result.json").write_text(json.dumps({{
    "schema": "fs-task-result-2",
    "partition": {{
        "task": task,
        "task_count": len(job["f_list"]),
        "frequency": {{"real": real, "imag": imag}},
    }},
    "fingerprints": {{
        "job": "sha256:" + "1" * 64,
        "simulation": "sha256:" + "2" * 64,
        "outputs": "sha256:" + "3" * 64,
    }},
    "status": {{"state": "failed", "code": 1}},
    "artifacts": [],
}}))
(task_dir / "error.json").write_text(json.dumps({{
    "schema": "fs-error-1",
    "message": "Objective-term normalization requires observed data: surface",
}}))
print("ERROR STOP Job failed")
sys.exit({exit_code})
"""


def _write_failing_solver(tmp_path, *, exit_code):
    solver = tmp_path / "fake_solver"
    solver.write_text(
        _FAILING_SOLVER.format(python=sys.executable, exit_code=exit_code)
    )
    solver.chmod(0o755)
    return solver


def _write_imaging_job_file(tmp_path, n_tasks):
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "project_path": str(tmp_path),
                "result_path": "results",
                "f_list": [[float(task + 2), 0.0] for task in range(n_tasks)],
            }
        )
    )
    return job_file


@pytest.mark.parametrize("exit_code", [0, 1])
def test_run_task_names_failed_solver_task_and_its_diagnostic(tmp_path, exit_code):
    solver = _write_failing_solver(tmp_path, exit_code=exit_code)
    job_file = _write_imaging_job_file(tmp_path, 1)

    result = run_task(str(job_file), 0, str(solver), dict(os.environ))

    assert result["status"] == "error"
    assert result["complete"] is True
    assert result["returncode"] == exit_code
    assert result["error"] == (
        ("solver exited with status 1; " if exit_code else "")
        + "Sauce task reported failed status with code 1: "
        "Objective-term normalization requires observed data: surface"
    )


@pytest.mark.parametrize("poll_first", [True, False])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_local_imaging_run_fails_on_failed_tasks_without_postprocess(
    monkeypatch, tmp_path, exit_code, poll_first
):
    """Finished Dask futures carrying failed task results must fail the run."""

    site, _closed = make_site(monkeypatch)
    site.executable = str(_write_failing_solver(tmp_path, exit_code=exit_code))
    submitted_task_ids = []

    class InlineClient:
        def submit(self, func, job_file, task_id, *args, resources=None, **kwargs):
            submitted_task_ids.append(task_id)
            return DummyFuture(func(job_file, task_id, *args, **kwargs))

    class FakeImagingJob(DummyJob):
        name = "contracts_kernel_0007"

        def requires_postprocess(self):
            return True

    site._dask_client = InlineClient()
    monkeypatch.setattr(site, "_solver_executable", lambda: site.executable)
    job = FakeImagingJob()
    job._file = _write_imaging_job_file(tmp_path, 3)
    job._stdout_path = tmp_path / "logs"
    futures = [
        site._dask_client.submit(
            run_task,
            str(job._file),
            task_id,
            site.executable,
            dict(os.environ),
            stdout_dir=str(job._stdout_path),
        )
        for task_id in range(3)
    ]
    # Dask marks a future finished whenever run_task returned a record.
    assert {future.status for future in futures} == {"finished"}
    run = RunHandle(
        site=site,
        job=job,
        id="local:contracts_kernel_0007",
        poll_interval=0.0,
        _status_fn=site._poll_local_run,
        _wait_fn=site._wait_local_run,
        _finalize_fn=site._finalize_local_run,
    )
    run.backend["futures"] = futures
    run.backend["pack_after_tasks"] = False
    run.backend["shutdown_on_completion"] = False
    site._futures.extend(futures)
    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    if poll_first:
        polled = site._poll_local_run(run)
        assert polled.state == "failed"
        assert polled.raw["task_status"]["successful"] == 0
        assert polled.raw["task_status"]["failed"] == 3
        assert polled.message.startswith(
            "tasks: 0 successful, 3 failed, 0 running, 0 pending, 3 total"
        )

    with pytest.raises(RunFailedError) as excinfo:
        run.wait(check=True)

    assert submitted_task_ids == [0, 1, 2]
    assert local_module.SMOOTH_TASK_ID not in submitted_task_ids
    assert "smooth_future" not in run.backend
    assert not (tmp_path / "postprocess-ran").exists()
    message = str(excinfo.value)
    assert "job=contracts_kernel_0007" in message
    for task in (1, 2, 3):
        assert f"task {task} (" in message
    assert "Objective-term normalization requires observed data: surface" in message
    assert "solver postprocess not started" in message
    assert "Solver postprocess task failed" not in message
    assert job.states[-1][0] == "failed"
    assert len(job.states[-1][1]["errors"]) == 3


_STEP_SOLVER = """\
#!{python}
import json
import os
import signal
import sys
from pathlib import Path

args = sys.argv[1:]
job = json.loads(Path(args[args.index("--job") + 1]).read_text())
step = {{"--init-no-size": "init", "--smooth": "smooth", "--pack": "pack"}}
name = next(step[arg] for arg in args if arg in step)
run_dir = Path(job["project_path"], job["result_path"], "_fs_run", "operations", name)
mode = {mode!r}
if mode == "error_json":
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "error.json").write_text(json.dumps({{
        "schema": "fs-error-1",
        "message": name + " step could not read its inputs",
    }}))
print("Error: " + name + " step log fallback")
print("   at: src/fake.f90:1")
print("ERROR STOP Job failed")
sys.stdout.flush()
if mode == "signal":
    os.kill(os.getpid(), signal.SIGSEGV)
sys.exit(1)
"""


def _write_step_solver(tmp_path, mode):
    solver = tmp_path / "fake_step_solver"
    solver.write_text(_STEP_SOLVER.format(python=sys.executable, mode=mode))
    solver.chmod(0o755)
    return solver


_OPERATION_STEPS = [
    (local_module.MESH_TASK_ID, "init"),
    (local_module.SMOOTH_TASK_ID, "smooth"),
    (local_module.PACK_TASK_ID, "pack"),
]


@pytest.mark.parametrize(("task_id", "name"), _OPERATION_STEPS)
def test_run_task_reports_operation_error_json_reason(tmp_path, task_id, name):
    solver = _write_step_solver(tmp_path, "error_json")
    job_file = _write_imaging_job_file(tmp_path, 1)

    result = run_task(
        str(job_file),
        task_id,
        str(solver),
        dict(os.environ),
        stdout_dir=str(tmp_path / "logs"),
    )

    assert result["status"] == "error"
    assert result["error"] == (
        f"solver exited with status 1: {name} step could not read its inputs"
    )
    assert result["stdout"] == str(
        tmp_path / "logs" / local_module._task_log_name(task_id)
    )


def test_run_task_falls_back_to_log_error_line_and_ignores_stale_error_json(
    tmp_path,
):
    solver = _write_step_solver(tmp_path, "log_only")
    job_file = _write_imaging_job_file(tmp_path, 1)
    stale = tmp_path / "results/_fs_run/operations/smooth/error.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"message": "stale failure from an earlier run"}))
    os.utime(stale, (0, 0))

    result = run_task(
        str(job_file),
        local_module.SMOOTH_TASK_ID,
        str(solver),
        dict(os.environ),
        stdout_dir=str(tmp_path / "logs"),
    )

    assert result["error"] == "solver exited with status 1: smooth step log fallback"


def test_run_task_names_signal_that_killed_the_solver(tmp_path):
    solver = _write_step_solver(tmp_path, "signal")
    job_file = _write_imaging_job_file(tmp_path, 1)

    result = run_task(
        str(job_file),
        local_module.PACK_TASK_ID,
        str(solver),
        dict(os.environ),
        stdout_dir=str(tmp_path / "logs"),
    )

    assert result["returncode"] == -signal.SIGSEGV
    assert result["error"] == ("solver terminated by SIGSEGV: pack step log fallback")


def test_run_task_caps_long_solver_reasons(tmp_path):
    log = tmp_path / "step.log"
    log.write_text("noise\nError: " + "x" * 1000 + "\n   at: f.f90:1\n")

    reason = local_module._step_failure_reason(
        tmp_path / "missing.json", 0, str(log), not_before=0.0
    )

    assert reason is not None
    assert len(reason) == local_module._FAILURE_REASON_LIMIT
    assert reason.endswith("...")


@pytest.mark.parametrize("step", ["postprocess", "pack"])
def test_local_run_failure_names_operation_reason_and_log(monkeypatch, tmp_path, step):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    step_id = (
        local_module.SMOOTH_TASK_ID
        if step == "postprocess"
        else local_module.PACK_TASK_ID
    )
    log = str(tmp_path / "logs" / local_module._task_log_name(step_id))
    reason = "solver exited with status 1: Committed image is unavailable: kernel"

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            return DummyFuture(
                {"task_id": task_id, "status": "error", "error": reason, "stdout": log}
            )

    class FakeJob(DummyJob):
        def requires_postprocess(self):
            return step == "postprocess"

    site._dask_client = FakeClient()
    site.executable = "/solver"
    job = FakeJob()
    job.trace_outputs_ok = False
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    run = make_run(site, job, [DummyFuture({"task_id": 0, "status": "success"})])
    run.backend["pack_after_tasks"] = step == "pack"
    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    label = (
        "Solver postprocess task failed"
        if step == "postprocess"
        else ("Packing task failed")
    )
    assert result.status.state == "failed"
    assert result.status.message == f"{label}: {reason}; log: {log}"
    with pytest.raises(RunFailedError, match="Committed image is unavailable"):
        result.raise_for_status()


def test_local_watch_finalizes_without_zero_timeout_before_packing(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2
    submissions = []
    wait_timeouts = []

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            submissions.append({"func": func, "task_id": task_id, "kwargs": kwargs})
            return DummyFuture({"task_id": task_id, "status": "success"})

    site._dask_client = FakeClient()
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = RunHandle(
        site=site,
        job=job,
        id="local:test",
        poll_interval=0.0,
        _status_fn=site._poll_local_run,
        _wait_fn=site._wait_local_run,
        _finalize_fn=site._finalize_local_run,
    )
    run.backend["futures"] = futures
    run.backend["pack_after_tasks"] = True
    run.backend["shutdown_on_completion"] = False
    site._futures.extend(futures)

    def wait_for_finished_futures(futures, timeout=None):
        wait_timeouts.append(timeout)
        if timeout == 0:
            raise TimeoutError
        return SimpleNamespace(not_done=[])

    monkeypatch.setattr(local_module, "wait", wait_for_finished_futures)

    statuses = list(run.watch(timeout=1.0, poll_interval=0.0))

    assert [status.state for status in statuses] == ["completed"]
    assert submissions[-1]["func"] is run_task
    assert submissions[-1]["task_id"] == local_module.PACK_TASK_ID
    assert not job.removed_packed
    assert statuses[-1].raw["pack"]["task_id"] == local_module.PACK_TASK_ID
    assert job.states[-1][0] == "completed"
    assert 0 not in wait_timeouts


def test_local_finalize_does_not_zero_timeout_dask_wait(monkeypatch):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    run = make_run(site, job, [DummyFuture()])
    seen = []

    def fake_wait(futures, timeout=None):
        seen.append(timeout)
        return SimpleNamespace(not_done=[])

    monkeypatch.setattr(local_module, "wait", fake_wait)

    result = site._finalize_local_run(
        run,
        JobStatus(state="completed", return_code=0, job_id=run.id),
    )

    assert result.successful
    assert seen == [None]


def test_local_wait_reports_failed_frequency_tasks_without_failing_run(
    monkeypatch, tmp_path
):
    site, closed = make_site(monkeypatch)
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [
        DummyFuture({"task_id": 0, "status": "success", "complete": True}),
        DummyFuture({"task_id": 1, "status": "error", "complete": True}),
    ]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = False

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.successful
    assert result.status.state == "completed"
    assert result.status.message == (
        "tasks: 1 succeeded, 1 failed, 2 complete, 2 total; failed tasks: task 2"
    )
    assert result.status.raw["task_summary"] == {
        "total": 2,
        "complete": 2,
        "succeeded": 1,
        "failed": 1,
        "not_run": 0,
    }
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["tasks"] == [
        {"task_id": 0, "status": "success", "complete": True},
        {"task_id": 1, "status": "error", "complete": True},
    ]
    assert job.states[-1][1]["errors"] == [
        {"task_id": 1, "status": "error", "complete": True}
    ]
    assert closed == [{"wait": True, "retire": True}]


def test_local_wait_fails_when_frequency_failures_exceed_tolerance(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [
        DummyFuture({"task_id": 0, "status": "success", "complete": True}),
        DummyFuture({"task_id": 1, "status": "error", "complete": True}),
    ]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = False
    run.backend["tolerate_failures"] = 0

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.status.state == "failed"
    assert "failure tolerance exceeded" in result.status.message
    assert result.status.raw["tolerate_failures"] == 0
    assert job.states[-1][0] == "failed"


def test_local_wait_keeps_successful_solve_completed_when_pack_fails(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            return DummyFuture({"task_id": task_id, "status": "error"})

    site._dask_client = FakeClient()
    job = DummyJob()
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.status.state == "completed"
    assert "packing failed" in result.status.message
    assert job.states[-1][0] == "completed"
    assert job.states[-1][1]["pack_error"]["task_id"] == local_module.PACK_TASK_ID


def test_local_wait_marks_pack_failure_as_run_failure_when_outputs_are_missing(
    monkeypatch, tmp_path
):
    site, _closed = make_site(monkeypatch)
    site.threads_per_worker = 2

    class FakeClient:
        def submit(self, func, job_file, task_id, *args, **kwargs):
            return DummyFuture({"task_id": task_id, "status": "error"})

    site._dask_client = FakeClient()
    job = DummyJob()
    job.trace_outputs_ok = False
    job._file = tmp_path / "job.json"
    job._stdout_path = tmp_path / "logs"
    futures = [DummyFuture({"task_id": 0, "status": "success"})]
    run = make_run(site, job, futures)
    run.backend["pack_after_tasks"] = True

    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )

    result = site._wait_local_run(run)

    assert result.status.state == "failed"
    assert result.status.message == "Packing task failed"
    assert job.states[-1][0] == "failed"
    assert job.states[-1][1]["pack"]["task_id"] == local_module.PACK_TASK_ID


def test_local_wait_timeout_cancels_and_releases_futures(monkeypatch):
    site, closed = make_site(monkeypatch)
    job = DummyJob()
    future = DummyFuture()
    future.status = "pending"
    run = make_run(site, job, [future])

    monkeypatch.setattr(
        local_module,
        "wait",
        lambda futures, timeout=None: SimpleNamespace(not_done=list(futures)),
    )

    result = site._wait_local_run(run, timeout=0.01)

    assert result.status.state == "timeout"
    assert job.states[-1][0] == "timeout"
    assert future.cancelled
    assert future.released
    assert site._futures == []
    assert closed == [{"wait": True, "retire": True}]


def test_local_dask_dashboard_uses_loopback_without_wildcard_origin(monkeypatch):
    captured = {}

    class FakeCluster:
        dashboard_link = "http://127.0.0.1:12345/status"

        def __init__(self, **kwargs):
            captured["cluster"] = kwargs

    class FakeClient:
        def __init__(self, cluster, timeout):
            captured["client"] = {"cluster": cluster, "timeout": timeout}

    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    monkeypatch.setattr(local_module, "LocalCluster", FakeCluster)
    monkeypatch.setattr(local_module, "Client", FakeClient)
    monkeypatch.setattr(
        logging.getLogger("distributed"),
        "_frequensolve_dependency_level",
        logging.WARNING,
        raising=False,
    )

    def fake_update(current, config, priority="new"):
        captured["config"] = config
        captured["priority"] = priority
        return current

    monkeypatch.setattr(local_module.dask_config, "update", fake_update)

    site = LocalSite(n_workers=1, threads_per_worker=1)
    site.config.cores = 1
    site.config.memory = 4096

    site._initialize_dask()

    assert captured["cluster"]["dashboard_address"] == "localhost:0"
    assert captured["cluster"]["host"] == "localhost"
    assert captured["cluster"]["silence_logs"] == logging.WARNING
    assert local_module.DASK_LOGGING_PRELOAD in captured["cluster"]["preload"]
    assert local_module.DASK_LOGGING_PRELOAD in captured["cluster"]["preload_nanny"]
    assert (
        local_module.DASK_LOGGING_PRELOAD
        in captured["cluster"]["scheduler_kwargs"]["preload"]
    )
    assert captured["priority"] == "new"
    assert (
        captured["config"]["distributed"]["scheduler"]["dashboard"][
            "bokeh-application"
        ]["allow_websocket_origin"]
        == []
    )
    assert captured["config"]["distributed"]["logging"]["distributed"] == "WARNING"
    assert captured["config"]["distributed"]["logging"]["distributed.core"] == "WARNING"
    assert (
        local_module.DASK_LOGGING_PRELOAD
        in captured["config"]["distributed"]["worker"]["preload"]
    )
    assert (
        local_module.DASK_LOGGING_PRELOAD
        in captured["config"]["distributed"]["scheduler"]["preload"]
    )
    assert (
        local_module.DASK_LOGGING_PRELOAD
        in captured["config"]["distributed"]["nanny"]["preload"]
    )
    assert site.dashboard_url == "http://localhost:12345/status"


def test_dask_logging_preload_quiets_distributed_core_connection_noise():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.INFO)
    logger = logging.getLogger("distributed.core")
    old_level = logger.level
    old_handlers = list(logger.handlers)
    old_propagate = logger.propagate
    try:
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(logging.INFO)

        configure_dependency_logging(logging.WARNING)
        logger.info("Connection to tcp://127.0.0.1:12345 has been closed.")
        logger.warning("warning still visible")

        output = stream.getvalue()
        assert "Connection to tcp://127.0.0.1:12345 has been closed." not in output
        assert "warning still visible" in output
    finally:
        logger.handlers = old_handlers
        logger.propagate = old_propagate
        logger.setLevel(old_level)


def test_selected_dispatcher_overrides_inherited_installation(monkeypatch, tmp_path):
    selected = tmp_path / "selected" / "FS_seismic"
    selected.parent.mkdir()
    selected.touch()
    monkeypatch.setenv("FS_SOLVER_PATH", "/old/install")

    site = LocalSite(solver=selected)

    assert site.env["FS_SOLVER_PATH"] == str(selected.parent)


def test_selected_dispatcher_allows_explicit_backend_directory(tmp_path):
    selected = tmp_path / "FS_seismic"
    selected.touch()
    site = LocalSite(
        solver=selected, environment={"FS_SOLVER_PATH": "/custom/backends"}
    )

    assert site.env["FS_SOLVER_PATH"] == "/custom/backends"


def test_transient_submission_cannot_tolerate_failed_trajectory(monkeypatch):
    site, _closed = make_site(monkeypatch)

    class Transient(DummyJob):
        workflow = "transient"
        supports_trace_packing = False
        name = "transient"

        def is_run_current(self):
            return False

    monkeypatch.setattr(
        site,
        "_submit_local_tasks",
        lambda *args, **kwargs: local_module.LocalTaskSubmission(
            futures=[DummyFuture({"task_id": 0, "status": "error", "complete": False})],
            task_plan={"pending_indices": [0]},
        ),
    )
    run = site.submit(Transient())
    assert run.backend["tolerate_failures"] == 0
    assert run.backend["pack_after_tasks"] is False
    monkeypatch.setattr(
        local_module, "wait", lambda futures, timeout=None: SimpleNamespace(not_done=[])
    )
    assert not site._wait_local_run(run).successful
    with pytest.raises(ValueError, match="tolerate_failures=0"):
        site.submit(Transient(), tolerate_failures=1)
