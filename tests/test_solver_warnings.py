"""Solver warnings recorded under ``results/_fs_run`` reach SDK users once."""

import json
import pickle
import shutil
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import frequensolve as fs
from frequensolve.orchestrator.sites.base import (
    BaseSite,
    JobStatus,
    RunFailedError,
    RunHandle,
)
from frequensolve.orchestrator.sites.hpc.site import SlurmSite
from frequensolve.orchestrator.sites.local.site import LocalSite
from frequensolve.solver_warnings import (
    SolverWarning,
    read_solver_warnings,
    select_warning_files,
    warn,
)

pytestmark = pytest.mark.unit

SOFT_MAX = "Property above soft_max: rho 2000 g/cc > 25 g/cc in layer: sediment"
STARTED = "2026-12-10T10:00:00-0600"
WARNED = "2026-12-10T10:00:05-0600"


def entry(message, *, code="FS_WARNING", timestamp=WARNED):
    return {"code": code, "message": message, "timestamp": timestamp}


def record(directory, entries, *, name="warnings.json", started=STARTED):
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "fs-warnings-1", "warnings": entries}
    (directory / name).write_text(json.dumps(payload))
    if started is not None:
        result = {"schema": "fs-task-result-2", "timestamps": {"start": started}}
        (directory / "result.json").write_text(json.dumps(result))


def task_dir(root, task):
    return root / "_fs_run" / "tasks" / f"task_{task:06d}"


def operation_dir(root, name):
    return root / "_fs_run" / "operations" / name


@pytest.fixture
def results(tmp_path):
    """A run whose solver warned once in init and on every one of 8 tasks."""

    root = tmp_path / "results"
    record(operation_dir(root, "init"), [entry("Coarse mesh near receivers")])
    for task in range(1, 9):
        record(task_dir(root, task), [entry(SOFT_MAX)])
    return root


class Job:
    name = "survey"
    trace_manifest = None
    _stdout_path = None
    run_metadata = None

    def __init__(self, result_path):
        self._result_path = result_path


def local_run(results, state="completed"):
    site = object.__new__(LocalSite)
    return RunHandle(
        site=site,
        job=Job(results),
        id="local:survey",
        poll_interval=0.0,
        check=False,
        _status_fn=lambda run: JobStatus(
            state=state, return_code=0 if state == "completed" else 1
        ),
    )


def test_distinct_messages_are_counted_with_their_sources(results):
    record(task_dir(results, 3), [entry(SOFT_MAX)], name="warnings_R00001.json")
    record(task_dir(results, 10), [entry(SOFT_MAX), entry(SOFT_MAX)])

    init, soft_max = read_solver_warnings(results)

    assert (init.message, init.code, init.count, init.sources) == (
        "Coarse mesh near receivers",
        "FS_WARNING",
        1,
        ("init",),
    )
    assert soft_max.count == 11
    assert soft_max.sources == tuple(f"task {task}" for task in (*range(1, 9), 10))
    assert str(init) == "Coarse mesh near receivers (in init)"
    assert str(soft_max) == f"{SOFT_MAX} (11 times in tasks 1-8, 10)"


def test_codes_keep_equal_messages_apart(tmp_path):
    record(
        task_dir(tmp_path, 2),
        [entry("Reuse missed", code="FS_BACKGROUND_REUSE_MISS"), entry("Reuse missed")],
    )

    codes = [warning.code for warning in read_solver_warnings(tmp_path)]

    assert codes == ["FS_BACKGROUND_REUSE_MISS", "FS_WARNING"]
    assert str(read_solver_warnings(tmp_path)[0]) == "Reuse missed (in task 2)"


def test_warnings_left_by_an_earlier_attempt_are_ignored(tmp_path):
    earlier = "2026-12-09T09:00:00-0600"
    # The rerun after a fix warned about nothing new, so the old file remains.
    record(task_dir(tmp_path, 1), [entry(SOFT_MAX, timestamp=earlier)])
    record(task_dir(tmp_path, 2), [entry(SOFT_MAX, timestamp=STARTED)])
    # Without a run result (killed run) every entry is kept.
    record(task_dir(tmp_path, 3), [entry(SOFT_MAX, timestamp=earlier)], started=None)

    (warning,) = read_solver_warnings(tmp_path)

    assert warning.sources == ("task 2", "task 3")


def test_unreadable_files_and_entries_are_skipped(tmp_path):
    broken = task_dir(tmp_path, 1)
    broken.mkdir(parents=True)
    (broken / "warnings.json").write_text("{")
    record(task_dir(tmp_path, 2), [None, {"message": "  "}, entry(SOFT_MAX)])
    record(operation_dir(tmp_path, "pack"), {"0": entry(SOFT_MAX)})

    (warning,) = read_solver_warnings(tmp_path)

    assert (warning.count, warning.sources) == (1, ("task 2",))
    assert read_solver_warnings(tmp_path / "missing") == ()


def test_solver_warning_is_a_public_picklable_category():
    warning = SolverWarning(SOFT_MAX, code="FS_WARNING", count=2, sources=("task 4",))

    assert fs.SolverWarning is SolverWarning
    assert issubclass(SolverWarning, UserWarning)
    assert pickle.loads(pickle.dumps(warning)) == warning
    assert str(SolverWarning("Plain")) == "Plain"
    assert str(SolverWarning("Repeated", count=3)) == "Repeated (3 times)"


def test_remote_listing_selects_warning_files_and_their_results():
    listing = [
        "_fs_run/tasks/task_000001/warnings.json",
        "_fs_run/tasks/task_000001/result.json",
        "_fs_run/tasks/task_000002/result.json",
        "_fs_run/tasks/task_000003/warnings_R00002.json",
        "_fs_run/operations/init/warnings.json",
        "_fs_run/cache/warnings.json",
        "_fs_run/tasks/../warnings.json",
        "",
    ]

    assert select_warning_files(listing) == [
        "_fs_run/operations/init/warnings.json",
        "_fs_run/tasks/task_000001/result.json",
        "_fs_run/tasks/task_000001/warnings.json",
        "_fs_run/tasks/task_000003/warnings_R00002.json",
    ]


def test_finished_run_emits_each_message_once_at_the_callers_line(results):
    run = local_run(results)

    with pytest.warns(SolverWarning) as emitted:
        result = run.wait()

    assert [str(item.message) for item in emitted] == [
        "Coarse mesh near receivers (in init)",
        f"{SOFT_MAX} (8 times in tasks 1-8)",
    ]
    assert {item.filename for item in emitted} == {__file__}
    assert result.solver_warnings == tuple(item.message for item in emitted)
    # The result keeps them; waiting again does not repeat them.
    assert run.wait() is result


def test_failed_run_reports_warnings_before_raising(results):
    run = local_run(results, state="failed")

    with pytest.warns(SolverWarning) as emitted:
        with pytest.raises(RunFailedError) as failure:
            run.wait(check=True)

    assert failure.value.result.solver_warnings == tuple(
        item.message for item in emitted
    )
    assert len(emitted) == 2


@pytest.mark.parametrize("severity", [None, "warning", "info", "diagnostic"])
def test_ignored_material_properties_are_log_only(tmp_path, monkeypatch, severity):
    monkeypatch.setenv("FS_WARNING_LEVEL", "info")
    root = tmp_path / "results"
    ignored = (
        "Material layer 'overburden' provides properties unsupported by requested "
        "physics 'acoustic'. Active properties: vp, rho, vs. Using physics kind: "
        "'acoustic' and ignoring unsupported properties: vs."
    )
    detail = entry(ignored, code="FS_MATERIAL_PHYSICS_SUPERSET")
    if severity is not None:
        detail["severity"] = severity
    for task in (1, 2):
        record(task_dir(root, task), [detail, entry(SOFT_MAX)])

    with pytest.warns(SolverWarning) as emitted:
        result = local_run(root).wait()

    assert [str(item.message) for item in emitted] == [
        f"{SOFT_MAX} (2 times in tasks 1-2)"
    ]
    assert [warning.code for warning in result.solver_warnings] == ["FS_WARNING"]


def test_grouped_gemm_profiling_is_excluded_from_user_warnings(tmp_path):
    record(
        task_dir(tmp_path, 1),
        [
            entry(
                "Grouped GEMM submitted 41 requests.",
                code="FS_GPU_GEMM_BATCHING",
            ),
            entry("Device failed. Falling back to the CPU.", code="FS_WARNING"),
        ],
    )

    with pytest.warns(SolverWarning) as emitted:
        result = local_run(tmp_path).wait()

    (warning,) = result.solver_warnings
    assert warning.message == "Device failed. Falling back to the CPU."
    assert [item.message for item in emitted] == [warning]


def test_users_can_silence_the_category_and_still_read_the_result(results):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SolverWarning)
        result = local_run(results).wait()

    assert [warning.count for warning in result.solver_warnings] == [1, 8]


@pytest.mark.parametrize("state", ["skipped", "timeout"])
def test_runs_where_the_solver_did_not_finish_report_nothing(results, state):
    if state == "skipped":
        run = RunHandle.skipped(object.__new__(LocalSite), Job(results))
        result = run.wait()
    else:
        result = local_run(results, state="running").wait(timeout=0, check=False)

    assert result.status.state == state
    assert result.solver_warnings == ()


def test_collection_failure_never_fails_the_wait(results):
    class UnreachableSite(BaseSite):
        def _solver_warnings(self, job):
            raise OSError("login node unavailable")

    run = local_run(results)
    run.site = UnreachableSite()

    result = run.wait()

    assert result.successful
    assert result.solver_warnings == ()


def test_slurm_site_lists_and_fetches_only_warning_files(results, tmp_path):
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("POSIX shell unavailable")
    record(task_dir(results, 4), [entry("Rank-only note")], name="warnings_R00003.json")
    (task_dir(results, 5) / "traces.h5").write_bytes(b"payload")
    fetched = []

    class Transfer:
        def get_files(self, remote_root, local_root, paths, *, missing_ok=False):
            fetched.extend(paths)
            for path in paths:
                target = Path(local_root, path)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(remote_root, path), target)

    def run_login(command):
        # The login node runs the listing command in a POSIX shell.
        completed = subprocess.run(
            [shell, "-c", command], capture_output=True, text=True, check=True
        )
        return completed.stdout

    site = object.__new__(SlurmSite)
    site._remote_result_dir = lambda job: results
    site.run_login = run_login
    site._transfer = Transfer()

    warnings_read = site._solver_warnings(Job(tmp_path / "local"))

    assert [warning.message for warning in warnings_read] == [
        "Coarse mesh near receivers",
        SOFT_MAX,
        "Rank-only note",
    ]
    assert {Path(path).name for path in fetched} == {
        "warnings.json",
        "warnings_R00003.json",
        "result.json",
    }
    assert not (tmp_path / "local").exists()


def test_slurm_site_without_warning_files_fetches_nothing(tmp_path):
    site = object.__new__(SlurmSite)
    site._remote_result_dir = lambda job: tmp_path
    site.run_login = lambda command: ""
    site._transfer = None

    assert site._solver_warnings(Job(tmp_path)) == ()


def test_aws_site_lists_run_prefixes_and_downloads_warning_objects(results):
    pytest.importorskip("boto3")
    from frequensolve.orchestrator.sites.aws.aws import AWSSite

    prefix = "project/results/simulation-1"
    objects = {
        f"{prefix}/{path.relative_to(results).as_posix()}": path
        for path in results.rglob("*")
        if path.is_file()
    }
    downloaded = []

    class Paginator:
        def paginate(self, *, Bucket, Prefix):
            assert Bucket == "bucket"
            yield {
                "Contents": [{"Key": key} for key in objects if key.startswith(Prefix)]
            }

    class S3:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return Paginator()

        def download_file(self, bucket, key, filename):
            downloaded.append(key)
            shutil.copyfile(objects[key], filename)

    site = AWSSite.__new__(AWSSite)
    site.config = SimpleNamespace(s3_bucket="bucket")
    site.s3_client = S3()
    site._s3_result_prefix = lambda job: prefix

    warnings_read = site._solver_warnings(Job(results))

    assert [warning.count for warning in warnings_read] == [1, 8]
    assert len(downloaded) == 18
    assert all(key.endswith(("warnings.json", "result.json")) for key in downloaded)


@pytest.mark.parametrize(
    "threshold, shown",
    [
        ("info", ["info", "warning", "severe"]),
        ("warning", ["warning", "severe"]),
        ("severe", ["severe"]),
        ("unknown", ["warning", "severe"]),
        ("diagnostic", ["warning", "severe"]),
    ],
)
def test_display_threshold_preserves_user_warnings_and_excludes_diagnostics(
    tmp_path, monkeypatch, threshold, shown
):
    monkeypatch.setenv("FS_WARNING_LEVEL", threshold)
    levels = ["info", "warning", "severe"]
    record(
        task_dir(tmp_path, 1),
        [dict(entry(s), severity=s) for s in ["diagnostic", *levels]],
    )
    with pytest.warns(SolverWarning) as emitted:
        result = local_run(tmp_path).wait()
    assert [w.message.severity for w in emitted] == shown
    assert [w.severity for w in result.solver_warnings] == levels
    assert pickle.loads(pickle.dumps(result.solver_warnings)) == result.solver_warnings


def test_diagnostic_is_never_emitted_even_by_a_custom_site(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("FS_WARNING_LEVEL", "info")
    detail = SolverWarning("kernel detail", severity="diagnostic")
    run = local_run(tmp_path)
    monkeypatch.setattr(run.site, "_solver_warnings", lambda job: (detail,))
    with warnings.catch_warnings():
        warnings.simplefilter("error", SolverWarning)
        warn([detail])
        result = run.wait()
    assert result.solver_warnings == ()
    out, err = capsys.readouterr()
    assert "kernel detail" not in out + err


def test_diagnostic_does_not_change_public_rank_counts(tmp_path):
    root = task_dir(tmp_path, 1)
    record(root, [dict(entry("risk"), severity="diagnostic")])
    record(root, [dict(entry("risk"), severity="severe")], name="warnings_R00001.json")
    (warning,) = read_solver_warnings(tmp_path)
    assert (warning.severity, warning.count) == ("severe", 1)


def test_aggregation_keeps_most_severe_rank(tmp_path):
    for rank, level in enumerate(("info", "severe", "warning")):
        record(
            task_dir(tmp_path, 1),
            [dict(entry("risk"), severity=level)],
            name=f"warnings_R{rank:05d}.json",
        )
    with pytest.warns(SolverWarning, match="Severe: risk") as emitted:
        local_run(tmp_path).wait()
    assert len(emitted) == 1
    assert emitted[0].message.count == 3
