"""Local execution site using Dask workers and local filesystem artifacts."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from logging import ERROR
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Tuple, Union
from urllib.parse import urlparse

from frequensolve._optional import optional_dependency_error

try:
    from dask import config as dask_config
    from dask.distributed import Client, Future, LocalCluster, wait
except ModuleNotFoundError as exc:
    raise optional_dependency_error(
        "LocalSite",
        extra="parallel",
        dependencies=("dask", "distributed"),
        error=exc,
    ) from exc


from frequensolve.orchestrator.sites.base import (
    BaseSite,
    JobStatus,
    RunHandle,
    RunResult,
    _background_layout,
    _merge_task_status_with_plan,
    _pack_enabled,
    _remove_emptied_directories,
    _result_relative_paths,
    _wait_for_path,
)
from frequensolve.orchestrator.sites.curvature import (
    OPEN_MPI_UNBOUND,
    dispatcher_hint,
    positive_count,
    read_request,
    single_rank,
)
from frequensolve.orchestrator.sites.execution import normalize_rank_options
from frequensolve.orchestrator.sites.local.config import LocalSiteConfig
from frequensolve.orchestrator.sites.local.dask_logging import (
    configure_dependency_logging,
)
from frequensolve.orchestrator.sites.local.dask_worker import LocalSiteNanny
from frequensolve.orchestrator.sites.partition import TaskPartition, task_partitions
from frequensolve.orchestrator.utils.environment import (
    NUMERIC_RUNTIME_DEFAULTS,
    build_subprocess_environment,
    solver_environment,
    validate_environment,
)
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.artifact_contract import (
    ArtifactContractError,
    OperationResult,
    TaskResult,
    load_operation_result,
    task_result_path,
)
from frequensolve.simulation.jobs import BaseJob, SkipPolicy
from frequensolve.solver import (
    SolverCapabilities,
    SolverCompatibility,
    check_solver_compatibility,
    query_local_solver_capabilities,
    resolve_solver_policy,
    solver_backend_name,
)
from frequensolve.solver_warnings import SolverWarning, read_solver_warnings
from frequensolve.units import contract_value

logger = logging.getLogger(__name__)

__all__ = ["LocalSite", "run_task"]

PACK_TASK_ID = -3
SMOOTH_TASK_ID = -2
MESH_TASK_ID = -1
DASK_LOGGING_PRELOAD = "frequensolve.orchestrator.sites.local.dask_logging"

# TODO: print this when running job
# print("Dask dashboard:", site.dashboard_url or "not available")


def _elapsed_clock() -> float:
    """Return monotonic seconds that keep counting while the machine sleeps.

    Task durations are wall-clock times, as the solver reports them. On macOS
    and Linux ``time.monotonic`` and ``time.perf_counter`` stop during system
    sleep, so a task frozen by a laptop sleep would report only its awake time.
    """

    if sys.platform == "darwin":
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    boottime = getattr(time, "CLOCK_BOOTTIME", None)
    if boottime is not None:
        return time.clock_gettime(boottime)
    return time.monotonic()


def _task_log_name(task_id: int) -> str:
    if task_id == PACK_TASK_ID:
        return "pack.log"
    if task_id == SMOOTH_TASK_ID:
        return "smooth.log"
    if task_id == MESH_TASK_ID:
        return "init.log"
    return f"task_{task_id + 1}.log"


def _job_result_path(job_file: Union[str, Path]) -> Optional[Path]:
    try:
        job_file = Path(job_file)
        data = json.loads(job_file.read_text())
    except Exception:
        return None
    result_path = data.get("result_path")
    if not result_path:
        return None
    path = Path(str(result_path))
    if path.is_absolute():
        return path
    project_path = data.get("project_path")
    if project_path:
        return Path(str(project_path)) / path
    return job_file.parent / path


def _task_result_path(job_file: Union[str, Path], task_id: int) -> Optional[Path]:
    if task_id < 0:
        return None
    result_path = _job_result_path(job_file)
    if result_path is None:
        return None
    return result_path / "_fs_run" / "tasks" / f"task_{task_id + 1:06d}" / "result.json"


def _read_task_solver_convergence(
    job_file: Union[str, Path], task_id: int
) -> tuple[Optional[Path], Optional[Dict[str, object]]]:
    result_path = _task_result_path(job_file, task_id)
    if result_path is None or not result_path.exists():
        return result_path, None
    try:
        result = json.loads(result_path.read_text())
    except json.JSONDecodeError:
        return result_path, None
    return result_path, BaseJob.solver_convergence_summary(result)


_OPERATION_STEP_NAMES = {
    MESH_TASK_ID: "init",
    SMOOTH_TASK_ID: "smooth",
    PACK_TASK_ID: "pack",
}
_FAILURE_REASON_LIMIT = 300
_LOG_TAIL_BYTES = 64 * 1024
_LOG_ERROR_LINE = re.compile(r"^\s*(?:Error|Fortran runtime error)\s*:\s*(\S.*)$")


def _compact_reason(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _FAILURE_REASON_LIMIT:
        text = text[: _FAILURE_REASON_LIMIT - 3].rstrip() + "..."
    return text


def _step_run_dir(job_file: Union[str, Path], task_id: int) -> Optional[Path]:
    """Return the solver run directory where one step writes ``error.json``."""

    result_path = _job_result_path(job_file)
    if result_path is None:
        return None
    if task_id >= 0:
        return result_path / "_fs_run" / "tasks" / f"task_{task_id + 1:06d}"
    name = _OPERATION_STEP_NAMES.get(task_id)
    if name is None:
        return None
    return result_path / "_fs_run" / "operations" / name


def _read_step_error_json(
    job_file: Union[str, Path], task_id: int, *, not_before: float
) -> Optional[str]:
    run_dir = _step_run_dir(job_file, task_id)
    if run_dir is None:
        return None
    error_path = run_dir / "error.json"
    try:
        # A diagnostic left by an earlier attempt must not explain this one;
        # allow for filesystems that store whole-second mtimes.
        if error_path.stat().st_mtime < not_before - 1.0:
            return None
        data = json.loads(error_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, Mapping):
        return None
    message = str(data.get("message") or "").strip()
    return message or None


def _read_log_error_line(log_file: Optional[str]) -> Optional[str]:
    """Return the last solver ``Error:`` line from the tail of a step log."""

    if not log_file:
        return None
    try:
        with open(log_file, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - _LOG_TAIL_BYTES))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        match = _LOG_ERROR_LINE.match(line)
        if match:
            return match.group(1)
    return None


def _step_failure_reason(
    job_file: Union[str, Path],
    task_id: int,
    log_file: Optional[str],
    *,
    not_before: float,
) -> Optional[str]:
    """Return the solver's compact reason for a failed step, if it left one."""

    reason = _read_step_error_json(
        job_file, task_id, not_before=not_before
    ) or _read_log_error_line(log_file)
    return _compact_reason(reason) if reason else None


def _exit_description(return_code: int) -> str:
    if return_code < 0:
        try:
            return f"solver terminated by {signal.Signals(-return_code).name}"
        except ValueError:
            pass
    return f"solver exited with status {return_code}"


def _job_task_frequency(job_file: Union[str, Path], task_id: int) -> Optional[complex]:
    """Return the exact frequency encoded for a zero-based local task."""

    try:
        data = json.loads(Path(job_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    frequencies = data.get("f_list")
    if frequencies is None:
        return None
    frequencies = contract_value(frequencies, "Hz", "f_list")
    if not isinstance(frequencies, list) or task_id >= len(frequencies):
        raise ArtifactContractError(
            f"job f_list does not define local task {task_id + 1}"
        )
    value = frequencies[task_id]
    try:
        if isinstance(value, list) and len(value) == 2:
            return complex(float(value[0]), float(value[1]))
        return complex(float(value), 0.0)
    except (TypeError, ValueError) as exc:
        raise ArtifactContractError(
            f"job f_list contains an invalid frequency for task {task_id + 1}"
        ) from exc


def _read_task_result(
    job_file: Union[str, Path], task_id: int, *, operation: Optional[str] = None
) -> Optional[Union[TaskResult, OperationResult]]:
    """Read the fixed-path result appropriate to the launched job."""

    if task_id < 0:
        return None
    result_path = _job_result_path(job_file)
    if result_path is None:
        return None
    if operation is not None:
        return load_operation_result(result_path, operation)
    job_data = json.loads(Path(job_file).read_text(encoding="utf-8"))
    modal = job_data.get("workflow") == "transient" and "n_modes" in job_data.get(
        "Time", {}
    )
    if job_data.get("workflow") in {"patch_prepare", "transient"} and not modal:
        if task_id != 0:
            raise ArtifactContractError("This workflow has exactly one operation")
        return load_operation_result(result_path, job_data["workflow"])
    path = task_result_path(result_path, task_id + 1)
    task_result = TaskResult.read(path, result_path=result_path)
    if task_result.partition.task != task_id + 1:
        raise ArtifactContractError(
            f"task result {path} reports task {task_result.partition.task}, "
            f"expected {task_id + 1}"
        )
    if modal and (
        task_result.partition.azimuthal_mode != task_id
        or task_result.partition.task_count != job_data["Time"]["n_modes"]
    ):
        raise ArtifactContractError(
            "Transient task result has the wrong angular partition"
        )
    expected_frequency = _job_task_frequency(job_file, task_id)
    if (
        expected_frequency is not None
        and task_result.partition.frequency != expected_frequency
    ):
        raise ArtifactContractError(
            f"task result {path} reports frequency "
            f"{task_result.partition.frequency!r}, expected {expected_frequency!r}"
        )
    return task_result


def _attach_task_result(
    result: Dict[str, Any],
    task_result: Optional[Union[TaskResult, OperationResult]],
) -> None:
    """Attach producer-authored task or operation metadata."""

    if task_result is None:
        return
    result["task_result"] = str(task_result.path)
    if isinstance(task_result, OperationResult):
        result["operation"] = {
            "name": task_result.name,
            "generation": task_result.generation,
        }
    else:
        result["partition"] = task_result.partition.to_fs()
    result["artifacts"] = [artifact.to_fs() for artifact in task_result.artifacts]


def _fallback_task_summary(records: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    summary = {
        "total": 0,
        "complete": 0,
        "succeeded": 0,
        "failed": 0,
        "not_run": 0,
    }
    for record in records:
        summary["total"] += 1
        status = BaseJob._normalized_task_status(record.get("status"))
        if record.get("complete") or status in {"succeeded", "current", "skipped"}:
            summary["complete"] += 1
        if status == "succeeded":
            summary["succeeded"] += 1
        elif status == "failed":
            summary["failed"] += 1
        elif status == "not_run":
            summary["not_run"] += 1
    return summary


def _job_task_summary(
    job: BaseJob, task_records: Iterable[Mapping[str, Any]]
) -> Dict[str, int]:
    if hasattr(job, "run_state"):
        try:
            state = job.run_state()
        except Exception:
            state = {}
        summary = state.get("task_summary") if isinstance(state, Mapping) else None
        if isinstance(summary, Mapping):
            return {
                key: int(summary.get(key, 0))
                for key in ("total", "complete", "succeeded", "failed", "not_run")
            }
    return _fallback_task_summary(task_records)


def _task_summary_message(summary: Mapping[str, int]) -> str:
    parts = [
        f"{int(summary.get('succeeded', 0))} succeeded",
        f"{int(summary.get('failed', 0))} failed",
        f"{int(summary.get('complete', 0))} complete",
    ]
    not_run = int(summary.get("not_run", 0))
    if not_run:
        parts.append(f"{not_run} not run")
    total = int(summary.get("total", 0))
    if total:
        parts.append(f"{total} total")
    return "tasks: " + ", ".join(parts)


def _local_task_state(status: Any) -> str:
    status = str(status).strip().lower().replace(" ", "_")
    if status in {
        "accepted",
        "accepted_failed",
        "finished",
        "success",
        "successful",
        "succeeded",
        "complete",
        "completed",
        "done",
        "current",
        "reused",
        "skipped",
    }:
        return "successful"
    if status in {
        "error",
        "failed",
        "failure",
        "cancelled",
        "canceled",
        "killed",
        "timeout",
    }:
        return "failed"
    if status in {"not_run", "not-run", "created"}:
        return "pending"
    return "running"


def _task_result_successful(result: Mapping[str, Any]) -> bool:
    return _local_task_state(result.get("status")) == "successful"


def _step_failed_message(label: str, result: Optional[Mapping[str, Any]]) -> str:
    """Return ``label`` with the step's reason and log when they are known."""

    if not result:
        return label
    message = label
    if result.get("error"):
        message = f"{message}: {result['error']}"
    if result.get("stdout"):
        message = f"{message}; log: {result['stdout']}"
    return message


def _failed_tasks_message(
    failed_results: Iterable[Mapping[str, Any]], *, limit: int = 5
) -> str:
    """Name failed frequency tasks (one-based) and their reported errors."""

    failed = list(failed_results)
    parts = []
    for result in failed[:limit]:
        task_id = result.get("task_id")
        label = (
            f"task {task_id + 1}"
            if isinstance(task_id, int) and task_id >= 0
            else "task ?"
        )
        error = result.get("error")
        parts.append(f"{label} ({error})" if error else label)
    if len(failed) > limit:
        parts.append(f"{len(failed) - limit} more")
    message = "failed tasks: " + ", ".join(parts)
    logs = next((result["stdout"] for result in failed if result.get("stdout")), None)
    if logs:
        message = f"{message}; logs: {os.path.dirname(logs)}"
    return message


def _failed_run_message(
    task_status: Mapping[str, Any], task_results: Iterable[Mapping[str, Any]]
) -> str:
    """Return the task counts, plus each failed task's error and the log directory."""

    message = _local_task_status_message(task_status)
    failed = [result for result in task_results if not _task_result_successful(result)]
    return f"{message}; {_failed_tasks_message(failed)}" if failed else message


def _job_requires_postprocess(job: Any) -> bool:
    """Return a job's optional frequency-postprocess capability."""

    requires = getattr(job, "requires_postprocess", None)
    if callable(requires):
        return bool(requires())
    return False


def _image_jobs(job: Any) -> tuple[List[Any], bool]:
    """Return ``(jobs, was_single)`` for jobs that expose ``load_images``."""

    if hasattr(job, "load_images"):
        return [job], True
    jobs = list(job)
    for item in jobs:
        if not hasattr(item, "load_images"):
            raise TypeError(
                f"{type(item).__name__} has no images; expected an ImageKernelJob"
            )
    return jobs, False


FutureResultCache = Dict[int, tuple[bool, Dict[str, Any]]]


def _resolve_future(
    index: int, future: Future, cache: Optional[FutureResultCache] = None
) -> tuple[bool, Dict[str, Any]]:
    """Return ``(ok, payload)`` for a terminal future, gathering it at most once."""

    if cache is not None and index in cache:
        return cache[index]
    resolved: tuple[bool, Dict[str, Any]]
    try:
        result = future.result()
    except Exception as exc:
        resolved = (
            False,
            {
                "future_index": index,
                "status": getattr(future, "status", None),
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
        )
    else:
        if isinstance(result, Mapping):
            resolved = (True, dict(result))
        else:
            resolved = (True, {"status": "success", "result": result})
    if cache is not None:
        cache[index] = resolved
    return resolved


def _collect_future_results(
    futures: Iterable[Future], cache: Optional[FutureResultCache] = None
) -> tuple[List[Mapping[str, Any]], List[Dict[str, Any]]]:
    results: List[Mapping[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for index, future in enumerate(futures):
        ok, payload = _resolve_future(index, future, cache)
        if ok and "group_tasks" in payload:
            results.extend(dict(row) for row in payload["group_tasks"])
        else:
            (results if ok else errors).append(dict(payload))
    return results, errors


def _future_task_states(
    futures: Iterable[Future], cache: FutureResultCache
) -> List[str]:
    """Return task states, reading each finished future's task result.

    Dask reports a future ``finished`` whenever ``run_task`` returned, including
    when the returned record describes a failed solver task.
    """

    states = []
    for index, future in enumerate(futures):
        state = _local_task_state(getattr(future, "status", "unknown"))
        if state in {"successful", "failed"}:
            ok, payload = _resolve_future(index, future, cache)
            state = (
                "successful" if ok and _task_result_successful(payload) else "failed"
            )
        states.append(state)
    return states


def _local_task_status(statuses: Iterable[Any]) -> Dict[str, int]:
    states = [_local_task_state(status) for status in statuses]
    total = len(states)
    failed = sum(state == "failed" for state in states)
    successful = sum(state == "successful" for state in states)
    running = sum(state == "running" for state in states)
    pending = sum(state == "pending" for state in states)
    return {
        "successful": successful,
        "failed": failed,
        "running": running,
        "pending": pending,
        "total": total,
    }


def _local_task_status_message(status: Mapping[str, int]) -> str:
    return (
        "tasks: "
        f"{int(status.get('successful', 0))} successful, "
        f"{int(status.get('failed', 0))} failed, "
        f"{int(status.get('running', 0))} running, "
        f"{int(status.get('pending', 0))} pending, "
        f"{int(status.get('total', 0))} total"
    )


def _summary_task_status(summary: Mapping[str, int]) -> Dict[str, int]:
    return {
        "successful": int(summary.get("succeeded", 0)),
        "failed": int(summary.get("failed", 0)),
        "running": 0,
        "pending": int(summary.get("not_run", 0)),
        "total": int(summary.get("total", 0)),
    }


def _normalize_failure_tolerance(
    value: Any, *, default: Optional[int] = 4
) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return default if value else 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "default"}:
            return default
        if text in {"none", "unlimited", "inf", "infinite"}:
            return None
        if text in {"false", "off", "no"}:
            return 0
        if text in {"true", "on", "yes"}:
            return default
    count = int(value)
    if count < 0:
        return None
    return count


def _failure_tolerance_exceeded(
    summary: Mapping[str, int],
    tolerate_failures: Optional[int],
) -> bool:
    return tolerate_failures is not None and int(summary.get("failed", 0)) > int(
        tolerate_failures
    )


def run_task(
    job_file: str,
    task_id: int,
    executable: str,
    env: Dict[str, str],
    n_ranks: int = 1,
    n_threads: int = 1,
    stdout_dir: Optional[str] = None,
    fresh: bool = False,
    mesh_only: bool = False,
    operation: Optional[str] = None,
    frequency_groups: int = 1,
) -> Dict[str, Any]:
    """Run a single task and return its results.

    Args:
        job_file: Path to the job file
        task_id: Task ID to run
        executable: Path to the solver executable
        env: Environment variables
        n_ranks: Number of MPI ranks
        n_threads: Total thread budget across MPI ranks
        stdout_dir: Directory to store task logs
        fresh: Pass --fresh to the solver to disable solver-side output reuse
        mesh_only: Generate the mesh without frequency-task initialization
        operation: Fixed-path operation result expected for a frequency-independent job
        frequency_groups: Number of simultaneous frequency task groups

    Returns:
        Dict containing task results
    """
    _wait_for_path(job_file)
    if n_ranks < 1:
        raise ValueError("n_ranks must be at least 1")
    if frequency_groups < 1 or n_ranks % frequency_groups:
        raise ValueError("n_ranks must be divisible by frequency_groups")
    if frequency_groups > 1 and task_id != 0:
        raise ValueError("A frequency band must start at task zero")
    threads_per_rank = max(1, n_threads // n_ranks)
    core_count = n_ranks * threads_per_rank
    if n_ranks > 1:
        args = [
            "mpirun",
            "-np",
            f"{n_ranks}",
        ]
        # Open MPI binds each rank, and all of its threads, to one core, and
        # concurrent local launches would bind to the same cores. Leave ranks
        # unbound unless the environment already chose a binding policy.
        env = {**OPEN_MPI_UNBOUND, **env}
    else:
        args = []

    args += [
        executable,
        "-nthreads",
        f"{threads_per_rank}",
        "--job",
        f"{job_file}",
    ]
    if fresh:
        args += ["--fresh"]
    if task_id == PACK_TASK_ID:
        args += ["--pack"]
    elif task_id == SMOOTH_TASK_ID:
        args += ["--smooth"]
    elif task_id == MESH_TASK_ID:
        args += ["--mesh" if mesh_only else "--init-no-size"]
    elif frequency_groups > 1:
        args += ["--frequency-groups", str(frequency_groups)]
    else:
        args += ["--task", f"{task_id + 1}"]
    command = shlex.join(args)
    logger.info("Executing: %s", command)

    if stdout_dir:
        os.makedirs(stdout_dir, exist_ok=True)
        stdout_file = os.path.join(stdout_dir, _task_log_name(task_id))
    else:
        stdout_file = None
    started = _elapsed_clock()
    started_at = time.time()
    manifest_path: Optional[Path] = None
    solver_convergence: Optional[Dict[str, object]] = None
    task_result: Optional[Union[TaskResult, OperationResult]] = None
    return_code: Optional[int] = None
    try:
        stdout_path = stdout_file if stdout_file else os.devnull
        with open(stdout_path, "w") as stdout:
            if stdout_file:
                stdout.write(f"[INFO] {logger.name}: Executing: {command}\n")
                stdout.flush()
            proc = subprocess.Popen(
                args, stdout=stdout, stderr=stdout, env=env, text=True
            )
            return_code = proc.wait()

        if frequency_groups > 1:
            rows = []
            for index in range(frequency_groups):
                contract = None
                contract_error = None
                try:
                    contract = _read_task_result(job_file, index)
                except (ArtifactContractError, OSError) as contract_exc:
                    contract_error = str(contract_exc)
                successful = (
                    return_code == 0 and contract is not None and contract.successful
                )
                row = {
                    "task_id": index,
                    "status": "success" if successful else "error",
                    "complete": contract is not None,
                    "returncode": return_code,
                    "duration_seconds": _elapsed_clock() - started,
                    "n_ranks": n_ranks // frequency_groups,
                    "threads_per_rank": threads_per_rank,
                    "core_count": core_count // frequency_groups,
                    "stdout": stdout_file,
                }
                _attach_task_result(row, contract)
                if not successful:
                    row["error"] = (
                        contract_error
                        or "Shared frequency solve failed or did not publish a successful task contract"
                    )
                rows.append(row)
            return {
                "group_tasks": rows,
                "status": (
                    "success"
                    if all(r["status"] == "success" for r in rows)
                    else "error"
                ),
            }

        task_result = _read_task_result(job_file, task_id, operation=operation)
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, args)
        if task_result is None:
            manifest_path, solver_convergence = _read_task_solver_convergence(
                job_file, task_id
            )
            solver_failed = bool(
                solver_convergence is not None and solver_convergence.get("failed")
            )
        else:
            solver_failed = not task_result.successful

        result: Dict[str, Any] = {
            "task_id": task_id,
            "status": "error" if solver_failed else "success",
            "complete": True,
            "returncode": return_code,
            "duration_seconds": _elapsed_clock() - started,
            "n_ranks": n_ranks,
            "threads_per_rank": threads_per_rank,
            "core_count": core_count,
            "stdout": (
                os.path.join(stdout_dir, _task_log_name(task_id))
                if stdout_dir
                else None
            ),
        }
        if manifest_path is not None:
            result["run_manifest"] = str(manifest_path)
        if task_result is not None and task_result.solver:
            result["solver"] = dict(task_result.solver)
        elif solver_convergence is not None:
            result["solver"] = {"convergence": solver_convergence}
        _attach_task_result(result, task_result)
        if solver_failed:
            if task_result is not None:
                result["error"] = (
                    f"Sauce task reported {task_result.state} status "
                    f"with code {task_result.code}"
                )
                diagnostic = _step_failure_reason(
                    job_file, task_id, stdout_file, not_before=started_at
                )
                if diagnostic:
                    result["error"] += f": {diagnostic}"
            else:
                assert solver_convergence is not None
                residual = solver_convergence.get(
                    "residual", solver_convergence.get("final_residual")
                )
                result["error"] = "Solver convergence failed" + (
                    f"; residual {residual}" if residual is not None else ""
                )
        return result
    except Exception as e:
        if task_result is None:
            try:
                task_result = _read_task_result(job_file, task_id, operation=operation)
            except (ArtifactContractError, OSError):
                task_result = None
        if task_result is None and task_id < 0:
            manifest_path, solver_convergence = _read_task_solver_convergence(
                job_file, task_id
            )
        if isinstance(e, subprocess.CalledProcessError):
            error = _exit_description(e.returncode)
            if task_result is not None and not task_result.successful:
                error += (
                    f"; Sauce task reported {task_result.state} status "
                    f"with code {task_result.code}"
                )
            diagnostic = _step_failure_reason(
                job_file, task_id, stdout_file, not_before=started_at
            )
            if diagnostic:
                error += f": {diagnostic}"
        else:
            error = str(e)
        result = {
            "task_id": task_id,
            "status": "error",
            "complete": task_result is not None,
            "error": error,
            "duration_seconds": _elapsed_clock() - started,
            "n_ranks": n_ranks,
            "threads_per_rank": threads_per_rank,
            "core_count": core_count,
            "stdout": (
                os.path.join(stdout_dir, _task_log_name(task_id))
                if stdout_dir
                else None
            ),
        }
        if return_code is not None:
            result["returncode"] = return_code
        if manifest_path is not None:
            result["run_manifest"] = str(manifest_path)
        if task_result is not None and task_result.solver:
            result["solver"] = dict(task_result.solver)
        elif solver_convergence is not None:
            result["solver"] = {"convergence": solver_convergence}
        _attach_task_result(result, task_result)
        return result


class _HintedProcessError(subprocess.CalledProcessError):
    """A failed solver process whose message carries an actionable hint."""

    def __init__(self, error: subprocess.CalledProcessError, hint: str) -> None:
        super().__init__(error.returncode, error.cmd, error.output, error.stderr)
        self.hint = hint

    def __str__(self) -> str:
        return f"{super().__str__()} Hint: {self.hint}."


@dataclass
class LocalTaskSubmission:
    """Dask futures and task-plan metadata for one local job submission.

    Args:
        futures: Dask futures representing submitted mesh/frequency tasks.
        task_plan: Serialized task plan used by status reporting and run
            metadata.
    """

    futures: List["Future"]
    task_plan: Dict[str, object]
    mesh_result: Optional[Dict[str, Any]] = None


def _require_retry_target(job: Any, *, reuse: bool) -> None:
    """Check a local ``retry=True`` submission has an earlier run to retry.

    A retry reuses the earlier run's completed tasks and reruns the failed,
    missing or invalid ones, as every local submission without ``force``
    does; the flag adds the guarantee that there is such a run.
    """

    if not reuse:
        raise ValueError(
            "retry=True reuses completed tasks; drop reuse=False, or pass "
            "force=True to rerun every task"
        )
    result_path = Path(job.result_path)
    earlier = Path(job.run_state_file).is_file() or (result_path / "_fs_run").is_dir()
    if not earlier:
        raise ValueError(
            f"retry=True found no earlier run of job {job.name!r} in "
            f"{result_path}; submit it without retry"
        )


@dataclass(kw_only=True)
class LocalSite(BaseSite):
    """Site for local execution using a Dask local cluster.

    Args:
        verbose: Whether to print site status messages in addition to logging.
        n_workers: Optional Dask worker count.
        threads_per_worker: Optional thread count per Dask worker.
        memory_per_worker: Optional worker memory limit.
        solver: Path to the local solver executable.
        environment: Non-secret environment values added to worker and solver
            subprocesses.
        solver_policy: Compatibility behavior: ``"warn"`` (default),
            ``"strict"``, or ``"off"``.
        shutdown_on_completion: Whether to close the Dask cluster after a run
            completes.
        dashboard_host: Hostname used for the Dask dashboard.
        dashboard_port: Dashboard port, or ``0`` to let Dask choose.
        local_directory: Optional directory for Dask worker temporary files.
        curvature_ranks: MPI ranks for row-distributed Sauce curvature
            operations; they share the worker thread budget.
        background_layout: Files of a background capture, ``"rank"``
            (default) or ``"shared"`` (see :attr:`BaseSite.background_layout`).
    """

    supports_frequency_groups = True
    supports_curvature = True
    # Results stay in place; consumers run each task on its producer's ranks.
    supports_background_reuse = True

    def _solver_warnings(self, job: Any) -> tuple[SolverWarning, ...]:
        """Read the solver's warning files from ``job``'s local result directory."""

        return read_solver_warnings(job._result_path)

    def remove_result_files(self, job: Any, relative_paths: Iterable[str]) -> None:
        """Unlink files below ``job``'s local result directory.

        Paths follow :meth:`BaseSite.remove_result_files`; a path whose
        parent resolves outside the result directory (through a symbolic
        link) is rejected as well. Every path is checked before any file is
        removed; missing files are skipped, directories raise
        :class:`IsADirectoryError` and emptied parent directories are removed.
        """

        relative = _result_relative_paths(relative_paths)
        if not relative:
            return
        root = Path(job._result_path)
        resolved_root = root.resolve()
        targets = []
        for path in relative:
            target = root.joinpath(*path.parts)
            parent = target.parent.resolve()
            if parent != resolved_root and resolved_root not in parent.parents:
                raise ValueError(f"Result file path {str(path)!r} leaves {root}")
            if target.is_dir() and not target.is_symlink():
                raise IsADirectoryError(f"Result path {target} is a directory")
            targets.append(target)
        for target in targets:
            target.unlink(missing_ok=True)
        _remove_emptied_directories(root, relative)

    def run_curvature(
        self,
        request: Path,
        *,
        ranks: Optional[int] = None,
        threads_per_rank: Optional[int] = None,
    ) -> None:
        """Run one Sauce curvature request on this machine.

        Row-distributed methods launch ``ranks`` MPI processes (default
        ``curvature_ranks``) through the local MPI launcher, each with
        ``threads_per_rank`` threads (default: the worker thread budget
        divided among the ranks). Mesh transfer and sampling always run on one
        rank with the whole budget. Open MPI's default one-core rank binding is
        disabled unless the environment configures a binding policy. Sauce
        writes the declared output and ``solver.log`` beside the request;
        failures raise :class:`subprocess.CalledProcessError`.
        """

        request = Path(request)
        payload = read_request(request)
        count = positive_count(
            self.curvature_ranks if ranks is None else ranks, "ranks"
        )
        if threads_per_rank is None:
            budget = self._current_threads_per_worker()
            per_rank = max(1, budget // count)
        else:
            per_rank = positive_count(threads_per_rank, "threads_per_rank")
            budget = count * per_rank
        processes, threads = (1, budget) if single_rank(payload) else (count, per_rank)
        thread_count = str(threads)
        environment = self.env.copy()
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ):
            if name not in self._explicit_environment_keys:
                environment[name] = thread_count
        executable = self._solver_executable()
        command = [executable, "-nthreads", thread_count, "--curvature", str(request)]
        if processes > 1:
            # One-core rank binding would squash every rank's threads.
            for name, value in OPEN_MPI_UNBOUND.items():
                environment.setdefault(name, value)
            command = [self.config.mpi_wrapper, "-np", str(processes), *command]
        log_path = request.parent / "solver.log"
        try:
            with log_path.open("w") as log:
                subprocess.run(
                    command,
                    cwd=request.parent,
                    env=environment,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        except subprocess.CalledProcessError as error:
            hint = dispatcher_hint(executable, log_path.read_text(errors="replace"))
            if hint is None:
                raise
            raise _HintedProcessError(error, hint) from error

    config: LocalSiteConfig = field(init=False)
    executable: Optional[str] = field(init=False)
    env: Dict[str, str] = field(default_factory=dict)
    solver: Optional[Union[str, Path]] = None
    solver_policy: Optional[str] = None
    environment: Mapping[str, object] = field(default_factory=dict)
    n_workers: Optional[int] = None
    threads_per_worker: Optional[int] = None
    memory_per_worker: Optional[int] = None
    shutdown_on_completion: bool = True
    dashboard_host: str = "localhost"
    dashboard_port: int = 0
    local_directory: Optional[Union[str, Path]] = None
    curvature_ranks: int = 1
    background_layout: str = "rank"

    _dask_client: Optional[Client] = field(default=None, init=False)
    _dask_cluster: Optional[LocalCluster] = field(default=None, init=False)
    _futures: List["Future"] = field(default_factory=list, init=False)
    _dashboard_port: Optional[str] = field(default=None, init=False)
    _dashboard_url: Optional[str] = field(default=None, init=False)
    _active_n_workers: Optional[int] = field(default=None, init=False)
    _active_threads_per_worker: Optional[int] = field(default=None, init=False)
    _active_memory_per_worker: Optional[int] = field(default=None, init=False)
    _closed: bool = field(default=True, init=False)
    _solver_compatibility_result: Optional[SolverCompatibility] = field(
        default=None, init=False
    )
    _solver_compatibility_policy: Optional[str] = field(default=None, init=False)
    _solver_capabilities: Dict[Tuple[str, str], SolverCapabilities] = field(
        default_factory=dict, init=False, repr=False
    )
    # ----------------- lifecycle -----------------

    def __post_init__(self) -> None:
        self.curvature_ranks = positive_count(self.curvature_ranks, "curvature_ranks")
        self.background_layout = _background_layout(self.background_layout)
        self._explicit_environment_keys = frozenset(self.env) | frozenset(
            self.environment
        )
        self.config = LocalSiteConfig()
        self.executable = self._get_solver_path()
        explicit_environment = solver_environment(
            self.executable,
            {
                **self.env,
                **validate_environment(self.environment),
            },
        )
        self.env = build_subprocess_environment(
            overrides={
                **NUMERIC_RUNTIME_DEFAULTS,
                "VECLIB_MAXIMUM_THREADS": "1",
                **explicit_environment,
            }
        )
        self._quiet_dependency_loggers()

    def submit(self, job: BaseJob, **kwargs: Any) -> RunHandle:
        """Submit job and return an awaitable run handle.

        Args:
            job: The simulation job to run
            **kwargs: Use ``ranks_per_task`` to set the MPI ranks per task. Pass
                ``check=True`` to make ``wait()`` raise by default for failed
                runs, or ``validate=False`` to skip SDK pre-run validation.
                ``postprocess_only=True`` runs only the solver postprocess
                step; jobs whose class sets ``postprocess_only`` (such as
                :class:`~frequensolve.imaging.SmoothJob`) do so by default.

        Returns:
            RunHandle for the submitted tasks
        """
        if getattr(job, "_cloud_result_run_id", None) is not None:
            raise ValueError("Use the authored job to submit a local run")
        binding = getattr(job, "_cloud_result_binding", None)
        if binding is None:
            return self._submit_local_job(job, **kwargs)

        # Local planning and reads must see the authored result directory. Keep
        # the previous Cloud selection if the local submission is rejected.
        previous_id = job._job_id
        job._cloud_result_binding = None
        if previous_id == binding[0]:
            job._job_id = None
        try:
            return self._submit_local_job(job, **kwargs)
        except Exception:
            job._job_id = previous_id
            job._cloud_result_binding = binding
            raise

    def _submit_local_job(self, job: BaseJob, **kwargs: Any) -> RunHandle:
        from frequensolve.simulation.jobs.forward import FrequencyDomainJob

        if isinstance(job, FrequencyDomainJob) and job.reference_model is not None:
            self.run(job._reference_job(), **{**kwargs, "check": True})
        progress_not_before = int(time.time())
        check = bool(kwargs.pop("check", False))
        retry = kwargs.pop("retry", False)
        if type(retry) is not bool:
            raise ValueError("retry must be a boolean")
        postprocess_only = bool(kwargs.pop("postprocess_only", False)) or bool(
            getattr(job, "postprocess_only", False)
        )
        solver_policy = kwargs.pop("solver_policy", self.solver_policy)
        fresh_run = bool(
            kwargs.pop("force_run", False)
            or kwargs.pop("force", False)
            or kwargs.pop("rerun", False)
        )
        skip_policy_value = kwargs.pop("skip", kwargs.pop("skip_policy", None))
        residual = kwargs.pop("residual", None)
        ignore_solver_options = kwargs.pop("ignore_solver_options", None)
        reuse = bool(kwargs.pop("reuse", True))
        skip_policy = SkipPolicy.from_value(
            skip_policy_value,
            residual=residual,
            ignore_solver_options=ignore_solver_options,
            reuse=reuse and not fresh_run,
        )
        plan_skip_policy = (
            skip_policy
            if (
                skip_policy_value is not None
                or residual is not None
                or ignore_solver_options is not None
            )
            else None
        )
        fresh_run = bool(fresh_run or skip_policy.force)
        if retry and fresh_run:
            raise ValueError("Choose retry=True or force=True, not both")
        if retry:
            _require_retry_target(job, reuse=reuse)
        validate = kwargs.pop("validate", True)
        pack = _pack_enabled(job, bool(kwargs.pop("pack", True)))
        tolerate_failures = _normalize_failure_tolerance(
            kwargs.pop(
                "tolerate_failures",
                0 if getattr(job, "workflow", None) == "transient" else 4,
            ),
            default=4,
        )
        if getattr(job, "workflow", None) == "transient" and tolerate_failures != 0:
            raise ValueError(
                "TransientJob requires tolerate_failures=0; incomplete trajectories are failures"
            )
        shutdown_on_completion = bool(
            kwargs.pop("shutdown_on_completion", self.shutdown_on_completion)
        )
        self.check_solver_compatibility(policy=solver_policy)
        self.prepare_job(job, validate=validate)
        if postprocess_only:
            if not _job_requires_postprocess(job):
                raise ValueError(
                    "postprocess_only requires a job with solver postprocessing"
                )
            if not job.postprocess_part_outputs_exist():
                raise FileNotFoundError(
                    "postprocess_only requires every task-local postprocess input"
                )
            if not fresh_run and not job.needs_postprocess():
                job.write_run_state(status="skipped")
                return RunHandle.skipped(
                    self,
                    job,
                    "Solver postprocess output is already current",
                )
            handle = RunHandle(
                site=self,
                job=job,
                id=f"local:{job.name}",
                mode="local",
                poll_interval=0.5,
                check=check,
                _status_fn=self._poll_local_run,
                _wait_fn=self._wait_local_run,
                _finalize_fn=self._finalize_local_run,
                _timeout_fn=self._timeout_local_run,
                _cancel_fn=self._cancel_local_run,
            )
            handle.backend["futures"] = []
            handle.backend["task_plan"] = {
                "pending_indices": [],
                "current_tasks": [],
                "reused_tasks": [],
                "skipped_task_records": [],
            }
            handle.backend["pack_after_tasks"] = False
            handle.backend["fresh"] = fresh_run
            handle.backend["smooth_only"] = True
            handle.backend["tolerate_failures"] = tolerate_failures
            handle.backend["shutdown_on_completion"] = shutdown_on_completion
            return handle
        if not fresh_run and job.is_run_current():
            logger.info(
                "Skipping job %s; fingerprint matches and expected trace outputs exist.",
                job.name,
            )
            job.write_run_state(status="skipped")
            return RunHandle.skipped(self, job)

        try:
            submission = self._submit_local_tasks(
                job,
                fresh_run=fresh_run,
                skip_policy=plan_skip_policy,
                reuse=reuse,
                **kwargs,
            )
        except Exception:
            if shutdown_on_completion and not self._futures:
                self.close(wait=False, retire=False)
            raise
        if isinstance(submission, LocalTaskSubmission):
            futures = submission.futures
            task_plan = submission.task_plan
        else:
            futures = submission
            task_plan = {}
        smooth_only = (
            _job_requires_postprocess(job)
            and not futures
            and task_plan
            and job.needs_postprocess()
        )
        if not futures and task_plan and not smooth_only:
            skipped = task_plan.get(
                "skipped_task_records",
                task_plan.get("reused_tasks", []),
            )
            job.write_run_state(status="skipped", tasks=skipped)
            return RunHandle.skipped(self, job, "No frequency tasks need to run")
        handle = RunHandle(
            backend={"progress_not_before": progress_not_before},
            site=self,
            job=job,
            id=f"local:{job.name}",
            mode="local",
            poll_interval=0.5,
            check=check,
            _status_fn=self._poll_local_run,
            _wait_fn=self._wait_local_run,
            _finalize_fn=self._finalize_local_run,
            _timeout_fn=self._timeout_local_run,
            _cancel_fn=self._cancel_local_run,
        )
        handle.backend["futures"] = futures
        if isinstance(submission, LocalTaskSubmission):
            handle.backend["mesh_result"] = submission.mesh_result
        handle.backend["task_plan"] = task_plan
        handle.backend["pack_after_tasks"] = pack
        handle.backend["fresh"] = fresh_run
        handle.backend["smooth_only"] = smooth_only
        handle.backend["tolerate_failures"] = tolerate_failures
        handle.backend["shutdown_on_completion"] = shutdown_on_completion
        return handle

    def check_solver_compatibility(
        self,
        *,
        policy: Optional[str] = None,
        force: bool = False,
    ) -> SolverCompatibility:
        """Check the local solver once before this site submits work."""

        selected = resolve_solver_policy(
            policy if policy is not None else self.solver_policy
        )
        if (
            not force
            and self._solver_compatibility_result is not None
            and self._solver_compatibility_policy == selected
        ):
            return self._solver_compatibility_result
        result = check_solver_compatibility(
            self.executable or self.solver or "",
            policy=selected,
            environment=self.env,
        )
        self._solver_compatibility_result = result
        self._solver_compatibility_policy = selected
        return result

    def solver_capabilities(
        self, *, dimension: Any = 2, precision: str = "single"
    ) -> Optional[SolverCapabilities]:
        """Return the local backend's operation catalog, queried once per backend.

        The policy of the last compatibility check (else ``solver_policy``)
        applies: ``off`` skips the query and returns ``None``.
        """

        policy = self._solver_compatibility_policy or resolve_solver_policy(
            self.solver_policy
        )
        executable = str(self.executable or self.solver or "")
        if policy == "off" or not executable:
            return None
        key = (executable, solver_backend_name(dimension, precision))
        catalog = self.__dict__.setdefault("_solver_capabilities", {})
        cached = catalog.get(key)
        if cached is None:
            cached = query_local_solver_capabilities(
                executable,
                dimension=dimension,
                precision=precision,
                environment=self.env,
            )
            if cached.operations is not None:
                catalog[key] = cached
        return cached

    def _submit_local_smooth_task(
        self,
        run: RunHandle,
        all_futures: Optional[List[Future]] = None,
    ) -> Future:
        """Submit the solver postprocess task once and return its future."""

        smooth_future = run.backend.get("smooth_future")
        if smooth_future is not None:
            if all_futures is not None and smooth_future not in all_futures:
                all_futures.append(smooth_future)
            return smooth_future

        if self._dask_client is None:
            self._ensure_dask_for_tasks(1)
        client = self._dask_client_or_raise()
        smooth_future = client.submit(
            run_task,
            run.job._file,
            SMOOTH_TASK_ID,
            self._solver_executable(),
            self.env,
            n_ranks=1,
            n_threads=self._current_threads_per_worker(),
            stdout_dir=str(run.job._stdout_path),
            fresh=bool(run.backend.get("fresh", False)),
            resources={"CPU": self._current_threads_per_worker()},
        )
        run.backend["smooth_future"] = smooth_future
        self._futures.append(smooth_future)
        if all_futures is not None:
            all_futures.append(smooth_future)
        return smooth_future

    def _poll_local_smooth_task(
        self,
        run: RunHandle,
        smooth_future: Future,
        *,
        raw: Optional[Dict[str, Any]] = None,
    ) -> JobStatus:
        """Poll a solver postprocess task as part of local run status."""

        raw = dict(raw or {})
        smooth_state = _local_task_state(getattr(smooth_future, "status", "unknown"))
        if smooth_state == "successful":
            smooth_result = smooth_future.result()
            if isinstance(smooth_result, Mapping):
                smooth_result = dict(smooth_result)
            else:
                smooth_result = {"status": "success", "result": smooth_result}
            run.backend["smooth_result"] = smooth_result
            raw["smooth"] = smooth_result
            if not _task_result_successful(smooth_result):
                return JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message=_step_failed_message(
                        "Solver postprocess task failed", smooth_result
                    ),
                    raw=raw,
                )
            return JobStatus(
                state="completed",
                return_code=0,
                job_id=run.id,
                message="Solver postprocess task completed",
                raw=raw,
            )
        if smooth_state == "failed":
            try:
                raw["smooth"] = smooth_future.result()
            except Exception as exc:
                raw["smooth_error"] = str(exc)
                run.backend["smooth_error"] = {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            return JobStatus(
                state="failed",
                return_code=1,
                job_id=run.id,
                message=_step_failed_message(
                    "Solver postprocess task failed",
                    raw.get("smooth") or run.backend.get("smooth_error"),
                ),
                raw=raw,
            )
        return JobStatus(
            state="running",
            job_id=run.id,
            message="Solver postprocess task running",
            raw=raw,
        )

    def _read_transient_progress(self, run: RunHandle) -> Dict[int, Any]:
        from frequensolve.orchestrator.utils.transient_progress import (
            read_local_progress,
        )

        return read_local_progress(run.job)

    def _poll_local_run(self, run: RunHandle) -> JobStatus:
        futures = run.backend.get("futures", [])
        if not futures:
            if run.backend.get("smooth_only", False):
                smooth_future = self._submit_local_smooth_task(run)
                return self._poll_local_smooth_task(run, smooth_future)
            return JobStatus(state="skipped", return_code=0, job_id=run.id)
        statuses = [getattr(future, "status", "unknown") for future in futures]
        future_cache = run.backend.setdefault("future_results", {})
        states = _future_task_states(futures, future_cache)
        frequency_groups = getattr(run.job, "frequency_groups", 1)
        task_status = _merge_task_status_with_plan(
            _local_task_status(states * frequency_groups),
            run.backend.get("task_plan"),
            job=run.job,
        )
        terminal = {"successful", "failed"}
        if frequency_groups > 1 and all(state in terminal for state in states):
            rows, errors = _collect_future_results(futures, future_cache)
            if rows and not errors:
                task_status = _merge_task_status_with_plan(
                    _local_task_status(row.get("status") for row in rows),
                    run.backend.get("task_plan"),
                    job=run.job,
                )
        if all(state in terminal for state in states) and _job_requires_postprocess(
            run.job
        ):
            task_results, task_result_errors = _collect_future_results(
                futures, future_cache
            )
            run.backend["task_results"] = task_results
            failed_tasks = [
                result for result in task_results if not _task_result_successful(result)
            ]
            if failed_tasks and not task_result_errors:
                return JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message=(
                        f"{_local_task_status_message(task_status)}; "
                        f"{_failed_tasks_message(failed_tasks)}; "
                        "solver postprocess not started"
                    ),
                    raw={
                        "statuses": statuses,
                        "task_states": states,
                        "task_status": task_status,
                        "tasks": task_results,
                        "errors": failed_tasks,
                    },
                )
            if task_result_errors:
                run.backend["task_result_errors"] = task_result_errors
                raw = {
                    "statuses": statuses,
                    "task_states": states,
                    "task_status": task_status,
                    "tasks": task_results,
                    "task_result_errors": task_result_errors,
                }
                return JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message="One or more local task results could not be read",
                    raw=raw,
                )
            smooth_future = self._submit_local_smooth_task(run)
            return self._poll_local_smooth_task(
                run,
                smooth_future,
                raw={
                    "statuses": statuses,
                    "task_states": states,
                    "task_status": task_status,
                    "tasks": task_results,
                },
            )
        if all(state in terminal for state in states) and any(
            state == "failed" for state in states
        ):
            task_results, task_result_errors = _collect_future_results(
                futures, future_cache
            )
            run.backend["task_results"] = task_results
            if task_result_errors:
                run.backend["task_result_errors"] = task_result_errors
            return JobStatus(
                state="failed",
                return_code=1,
                job_id=run.id,
                message=_failed_run_message(task_status, task_results),
                raw={
                    "statuses": statuses,
                    "task_states": states,
                    "task_status": task_status,
                    "tasks": task_results,
                    **(
                        {"task_result_errors": task_result_errors}
                        if task_result_errors
                        else {}
                    ),
                },
            )
        if all(state == "successful" for state in states):
            task_results, task_result_errors = _collect_future_results(
                futures, future_cache
            )
            run.backend["task_results"] = task_results
            if task_result_errors:
                run.backend["task_result_errors"] = task_result_errors
                return JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message="One or more local task results could not be read",
                    raw={
                        "statuses": statuses,
                        "task_states": states,
                        "task_status": task_status,
                        "tasks": task_results,
                        "task_result_errors": task_result_errors,
                    },
                )
            task_failed = any(not _task_result_successful(row) for row in task_results)
            task_status = _merge_task_status_with_plan(
                _local_task_status(row.get("status") for row in task_results),
                run.backend.get("task_plan"),
                job=run.job,
            )
            return JobStatus(
                state="failed" if task_failed else "completed",
                return_code=1 if task_failed else 0,
                job_id=run.id,
                message=_failed_run_message(task_status, task_results),
                raw={
                    "statuses": statuses,
                    "task_states": states,
                    "task_status": task_status,
                    "tasks": task_results,
                },
            )
        return JobStatus(
            state="running",
            job_id=run.id,
            message=_local_task_status_message(task_status),
            raw={
                "statuses": statuses,
                "task_states": states,
                "task_status": task_status,
            },
        )

    def _should_close_after(self, run: RunHandle) -> bool:
        # A second submitted run may still need the client, even when its
        # futures have finished. Only finalization releases those futures.
        return not self._futures and run.backend.get(
            "shutdown_on_completion", self.shutdown_on_completion
        )

    def _wait_local_run(
        self,
        run: RunHandle,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
    ) -> RunResult:
        futures = run.backend.get("futures", [])
        if not futures:
            if run.backend.get("smooth_only", False):
                return self._wait_local_smooth_only(run)
            skipped = run.backend.get("task_plan", {}).get(
                "skipped_task_records",
                run.backend.get("task_plan", {}).get("reused_tasks", []),
            )
            if skipped:
                run.job.write_run_state(status="skipped", tasks=skipped)
            status = JobStatus(state="skipped", return_code=0, job_id=run.id)
            self._emit_status(status)
            return run._make_result(status)

        smooth_future = None
        pack_future = None
        all_futures = list(futures)

        try:
            cached_task_results = run.backend.get("task_results")
            if cached_task_results is None:
                wait_result = wait(futures, timeout=timeout)
                not_done = list(getattr(wait_result, "not_done", []))
                if not_done:
                    self._cancel_futures(not_done)
                    status = JobStatus(
                        state="timeout",
                        return_code=1,
                        job_id=run.id,
                        message=(
                            f"Timed out waiting for local run after {timeout} seconds"
                        ),
                        raw={"unfinished": len(not_done)},
                    )
                    run.job.write_run_state(status="timeout")
                    return run._make_result(status)

                task_results, task_result_errors = _collect_future_results(
                    futures, run.backend.setdefault("future_results", {})
                )
                run.backend["task_results"] = task_results
                if task_result_errors:
                    run.backend["task_result_errors"] = task_result_errors
                    status = JobStatus(
                        state="failed",
                        return_code=1,
                        job_id=run.id,
                        message="One or more local task results could not be read",
                        raw={
                            "tasks": task_results,
                            "task_result_errors": task_result_errors,
                        },
                    )
                    run.job.write_run_state(
                        status="failed",
                        tasks=task_results,
                        errors=task_result_errors,
                    )
                    return run._make_result(status)
            else:
                task_results = [dict(result) for result in cached_task_results]
                task_result_errors = list(run.backend.get("task_result_errors", []))
                if task_result_errors:
                    status = JobStatus(
                        state="failed",
                        return_code=1,
                        job_id=run.id,
                        message="One or more local task results could not be read",
                        raw={
                            "tasks": task_results,
                            "task_result_errors": task_result_errors,
                        },
                    )
                    run.job.write_run_state(
                        status="failed",
                        tasks=task_results,
                        errors=task_result_errors,
                    )
                    return run._make_result(status)
            skipped_tasks = run.backend.get("task_plan", {}).get(
                "skipped_task_records",
                run.backend.get("task_plan", {}).get("reused_tasks", []),
            )
            state_tasks = [*task_results, *skipped_tasks]
            if hasattr(run.job, "invalidate_trace_cache"):
                run.job.invalidate_trace_cache()
            task_errors = [
                result for result in task_results if not _task_result_successful(result)
            ]

            smooth_result = None
            requires_postprocess = _job_requires_postprocess(run.job)
            if task_errors and (
                requires_postprocess or run.backend.get("pack_after_tasks", False)
            ):
                # The postprocess and the trace pack consume every committed
                # frequency product; running them after a failed task only
                # masks the task failure behind their own.
                run.job.write_run_state(
                    status="failed", tasks=state_tasks, errors=task_errors
                )
                task_summary = _job_task_summary(run.job, state_tasks)
                step = "solver postprocess" if requires_postprocess else "trace packing"
                status = JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message=(
                        f"{_task_summary_message(task_summary)}; "
                        f"{_failed_tasks_message(task_errors)}; "
                        f"{step} not started"
                    ),
                    raw={
                        "tasks": task_results,
                        "task_summary": task_summary,
                        "task_status": _summary_task_status(task_summary),
                        "errors": task_errors,
                    },
                )
                return run._make_result(status)
            if requires_postprocess:
                smooth_future = self._submit_local_smooth_task(run, all_futures)
                cached_smooth_result = run.backend.get("smooth_result")
                if cached_smooth_result is None:
                    smooth_result = smooth_future.result()
                    if isinstance(smooth_result, Mapping):
                        smooth_result = dict(smooth_result)
                    else:
                        smooth_result = {"status": "success", "result": smooth_result}
                    run.backend["smooth_result"] = smooth_result
                else:
                    smooth_result = dict(cached_smooth_result)
                if not _task_result_successful(smooth_result):
                    status = JobStatus(
                        state="failed",
                        return_code=1,
                        job_id=run.id,
                        message=_step_failed_message(
                            "Solver postprocess task failed", smooth_result
                        ),
                        raw={"smooth": smooth_result, "tasks": task_results},
                    )
                    run.job.write_run_state(
                        status="failed", tasks=state_tasks, smooth=smooth_result
                    )
                    return run._make_result(status)

            pack_result = None
            if run.backend.get("pack_after_tasks", False):
                if self._dask_client is None:
                    raise RuntimeError("Cannot run solver packing task without Dask")
                pack_future = self._dask_client.submit(
                    run_task,
                    run.job._file,
                    PACK_TASK_ID,
                    self.executable,
                    self.env,
                    n_ranks=1,
                    n_threads=self._current_threads_per_worker(),
                    stdout_dir=str(run.job._stdout_path),
                    # Pack inputs are the newly committed task generations.
                    # Always execute the immutable incremental publisher after
                    # frequency work instead of invalidating its prior catalog.
                    fresh=True,
                    resources={"CPU": self._current_threads_per_worker()},
                )
                all_futures.append(pack_future)
                pack_result = pack_future.result()
                if isinstance(pack_result, Mapping):
                    pack_result = dict(pack_result)
                else:
                    pack_result = {"status": "success", "result": pack_result}
                if not _task_result_successful(pack_result):
                    outputs_exist = False
                    if hasattr(run.job, "trace_outputs_exist"):
                        try:
                            outputs_exist = bool(run.job.trace_outputs_exist())
                        except Exception:
                            outputs_exist = False
                    if outputs_exist and not task_errors:
                        run.job.write_run_state(
                            status="completed",
                            tasks=state_tasks,
                            pack=pack_result,
                            pack_error=pack_result,
                        )
                        task_summary = _job_task_summary(run.job, state_tasks)
                        message = _task_summary_message(task_summary)
                        pack_error = pack_result.get("error") or pack_result.get(
                            "stderr"
                        )
                        if pack_error:
                            message = f"{message}; packing failed: {pack_error}"
                        else:
                            message = f"{message}; packing failed"
                        raw = {
                            "tasks": task_results,
                            "task_summary": task_summary,
                            "task_status": _summary_task_status(task_summary),
                            "pack": pack_result,
                            "pack_error": pack_result,
                        }
                        if smooth_result is not None:
                            raw["smooth"] = smooth_result
                        status = JobStatus(
                            state="completed",
                            return_code=0,
                            job_id=run.id,
                            message=message,
                            raw=raw,
                        )
                        return run._make_result(status)
                    raw = {"pack": pack_result, "tasks": task_results}
                    if smooth_result is not None:
                        raw["smooth"] = smooth_result
                    status = JobStatus(
                        state="failed",
                        return_code=1,
                        job_id=run.id,
                        message=_step_failed_message(
                            "Packing task failed", pack_result
                        ),
                        raw=raw,
                    )
                    run.job.write_run_state(
                        status="failed",
                        tasks=state_tasks,
                        pack=pack_result,
                        **(
                            {"smooth": smooth_result}
                            if smooth_result is not None
                            else {}
                        ),
                    )
                    return run._make_result(status)

            run.job.write_run_state(
                status="completed",
                tasks=state_tasks,
                **({"errors": task_errors} if task_errors else {}),
                **({"smooth": smooth_result} if smooth_result is not None else {}),
                **({"pack": pack_result} if pack_result is not None else {}),
            )
            task_summary = _job_task_summary(run.job, state_tasks)
            tolerate_failures = run.backend.get("tolerate_failures", 4)
            if _failure_tolerance_exceeded(task_summary, tolerate_failures):
                run.job.write_run_state(
                    status="failed",
                    tasks=state_tasks,
                    **({"errors": task_errors} if task_errors else {}),
                    **({"smooth": smooth_result} if smooth_result is not None else {}),
                    **({"pack": pack_result} if pack_result is not None else {}),
                    failure_tolerance=tolerate_failures,
                )
                task_summary = _job_task_summary(run.job, state_tasks)
                failed = int(task_summary.get("failed", 0))
                status = JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message=(
                        f"{_task_summary_message(task_summary)}; failure tolerance "
                        f"exceeded ({failed} failed, tolerate_failures="
                        f"{tolerate_failures})"
                        + (
                            f"; {_failed_tasks_message(task_errors)}"
                            if task_errors
                            else ""
                        )
                    ),
                    raw={
                        "tasks": task_results,
                        "task_summary": task_summary,
                        "task_status": _summary_task_status(task_summary),
                        "tolerate_failures": tolerate_failures,
                        **({"errors": task_errors} if task_errors else {}),
                        **(
                            {"smooth": smooth_result}
                            if smooth_result is not None
                            else {}
                        ),
                        **({"pack": pack_result} if pack_result is not None else {}),
                    },
                )
                return run._make_result(status)
            raw = {
                "tasks": task_results,
                "task_summary": task_summary,
                "task_status": _summary_task_status(task_summary),
                **({"errors": task_errors} if task_errors else {}),
                **({"pack": pack_result} if pack_result is not None else {}),
            }
            if smooth_result is not None:
                raw["smooth"] = smooth_result
            message = _task_summary_message(task_summary)
            if task_errors:
                # Tolerated failures complete the run but still name their errors.
                message = f"{message}; {_failed_tasks_message(task_errors)}"
            status = JobStatus(
                state="completed",
                return_code=0,
                job_id=run.id,
                message=message,
                raw=raw,
            )
            return run._make_result(status)
        except Exception as exc:
            self._cancel_futures(all_futures)
            try:
                cached_tasks = run.backend.get("task_results")
                run.job.write_run_state(
                    status="failed",
                    **({"tasks": cached_tasks} if cached_tasks is not None else {}),
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
            except Exception:
                logger.debug("Could not write failed run state", exc_info=True)
            status = JobStatus(
                state="failed",
                return_code=1,
                job_id=run.id,
                message=str(exc),
                raw={"error_type": type(exc).__name__},
            )
            return run._make_result(status)
        finally:
            self._release_futures(all_futures)
            if self._should_close_after(run):
                self.close(wait=True, retire=True)

    def _wait_local_smooth_only(self, run: RunHandle) -> RunResult:
        """Run only the solver postprocess for current frequency shards."""

        all_futures: List[Future] = []
        try:
            smooth_future = self._submit_local_smooth_task(run, all_futures)
            cached_smooth_result = run.backend.get("smooth_result")
            if cached_smooth_result is None:
                smooth_result = smooth_future.result()
                if isinstance(smooth_result, Mapping):
                    smooth_result = dict(smooth_result)
                else:
                    smooth_result = {"status": "success", "result": smooth_result}
                run.backend["smooth_result"] = smooth_result
            else:
                smooth_result = dict(cached_smooth_result)
            skipped = run.backend.get("task_plan", {}).get(
                "skipped_task_records",
                run.backend.get("task_plan", {}).get("reused_tasks", []),
            )
            if not _task_result_successful(smooth_result):
                status = JobStatus(
                    state="failed",
                    return_code=1,
                    job_id=run.id,
                    message=_step_failed_message(
                        "Solver postprocess task failed", smooth_result
                    ),
                    raw={"smooth": smooth_result},
                )
                run.job.write_run_state(
                    status="failed",
                    tasks=skipped,
                    smooth=smooth_result,
                )
                return run._make_result(status)

            run.job.write_run_state(
                status="completed",
                tasks=skipped,
                smooth=smooth_result,
            )
            status = JobStatus(
                state="completed",
                return_code=0,
                job_id=run.id,
                message="Solver postprocess task completed",
                raw={"smooth": smooth_result},
            )
            return run._make_result(status)
        except Exception as exc:
            self._cancel_futures(all_futures)
            try:
                run.job.write_run_state(
                    status="failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
            except Exception:
                logger.debug("Could not write failed smooth run state", exc_info=True)
            status = JobStatus(
                state="failed",
                return_code=1,
                job_id=run.id,
                message=str(exc),
                raw={"error_type": type(exc).__name__},
            )
            return run._make_result(status)
        finally:
            self._release_futures(all_futures)
            if self._should_close_after(run):
                self.close(wait=True, retire=True)

    def _finalize_local_run(self, run: RunHandle, status: JobStatus) -> RunResult:
        # Polling already established terminal futures; a zero-timeout Dask wait
        # can still time out before its event loop observes those finished states.
        return self._wait_local_run(run, timeout=None, poll_interval=0)

    def _timeout_local_run(self, run: RunHandle, status: JobStatus) -> RunResult:
        futures = run.backend.get("futures", [])
        self._cancel_futures(futures)
        try:
            run.job.write_run_state(status="timeout", error=status.message)
        except Exception:
            logger.debug("Could not write timed-out run state", exc_info=True)
        self._release_futures(futures)
        if self._should_close_after(run):
            self.close(wait=False, retire=False)
        return run._make_result(status)

    def _cancel_local_run(self, run: RunHandle) -> None:
        self._cancel_futures(run.backend.get("futures", []))
        self._release_futures(run.backend.get("futures", []))
        if self._should_close_after(run):
            self.close(wait=False, retire=False)

    def _submit_local_tasks(
        self,
        job: BaseJob,
        fresh_run: bool = False,
        *,
        skip_policy: Optional[Any] = None,
        reuse: bool = True,
        residual: Optional[float] = None,
        ignore_solver_options: Optional[bool] = None,
        **kwargs: Any,
    ) -> LocalTaskSubmission:
        """Submit job tasks to the local Dask executor.

        Args:
            job: The simulation job to run
            **kwargs: Additional arguments for task configuration

        Returns:
            LocalTaskSubmission containing Dask futures and the task plan.
        """
        executable = self._solver_executable()

        job_file = getattr(job, "_file", None)
        if job_file is None or not Path(job_file).is_file():
            raise FileNotFoundError(
                "Local job inputs were not persisted before submission"
            )
        plan_kwargs = {}
        if skip_policy is not None:
            plan_kwargs["skip_policy"] = skip_policy
        if residual is not None:
            plan_kwargs["residual"] = residual
        if ignore_solver_options is not None:
            plan_kwargs["ignore_solver_options"] = ignore_solver_options
        task_plan = job.task_run_plan(
            reuse=bool(reuse) and not fresh_run,
            force=fresh_run,
            **plan_kwargs,
        )
        pending_indices = list(task_plan["pending_indices"])
        if not pending_indices:
            return LocalTaskSubmission(futures=[], task_plan=task_plan)
        frequency_groups = getattr(job, "frequency_groups", 1)
        if frequency_groups > 1:
            # One coupled iteration cannot reuse or retry a subset of the band.
            task_plan = job.task_run_plan(reuse=False, force=True)
            pending_indices = list(task_plan["pending_indices"])

        n_ranks = normalize_rank_options(kwargs).get("ranks_per_task") or 1
        max_ranks = getattr(job, "max_ranks_per_task", None)
        if max_ranks is not None and n_ranks > max_ranks:
            raise ValueError(
                f"{type(job).__name__} supports at most {max_ranks} MPI rank "
                f"per task; received {n_ranks}"
            )
        task_ranks = {
            index: pin.ranks
            for index, pin in self._partition_task_ranks(
                job, pending_indices, n_ranks
            ).items()
        }
        if frequency_groups > 1 and task_ranks:
            # One shared launch gives every frequency group the same ranks.
            counts = set(task_ranks.values())
            if len(counts) > 1:
                raise ValueError(
                    f"{job.name} reads inputs written on different MPI rank "
                    f"counts ({', '.join(map(str, sorted(counts)))}); a shared "
                    "frequency fit runs every frequency on one count"
                )
            n_ranks = counts.pop()

        self._ensure_dask_for_tasks(1)
        client = self._dask_client_or_raise()

        total_ranks = n_ranks * frequency_groups
        total_threads = self._current_threads_per_worker()
        if frequency_groups > 1 and total_threads < total_ranks:
            raise ValueError(
                f"Shared frequency fit needs at least {total_ranks} local worker threads "
                f"({frequency_groups} frequencies × {n_ranks} ranks)"
            )

        stdout_dir = str(job._stdout_path)
        os.makedirs(stdout_dir, exist_ok=True)
        try:
            os.remove(os.path.join(stdout_dir, _task_log_name(MESH_TASK_ID)))
        except FileNotFoundError:
            pass
        for index in pending_indices:
            try:
                os.remove(os.path.join(stdout_dir, f"task_{index + 1}.log"))
            except FileNotFoundError:
                pass

        futures = []

        # Passive integral operators have no initialization or mesh task.
        mesh_only = getattr(job, "frequency_independent", False)
        operation = getattr(job, "workflow", None) if mesh_only else None
        mesh_result = None
        if getattr(job, "requires_mesh", True):
            init_threads = self._current_threads_per_worker()
            future = client.submit(
                run_task,
                job_file,
                MESH_TASK_ID,
                executable,
                self.env,
                n_ranks=1,
                n_threads=init_threads,
                stdout_dir=stdout_dir,
                fresh=fresh_run,
                mesh_only=mesh_only,
                resources={"CPU": init_threads},
            )
            try:
                mesh_result = future.result()
                if not _task_result_successful(mesh_result):
                    log_path = mesh_result.get("stdout")
                    message = f"Mesh task failed: {mesh_result.get('error')}"
                    if log_path:
                        message = f"{message}. Log: {log_path}"
                    try:
                        job.write_run_state(
                            status="failed",
                            mesh=mesh_result,
                            errors=[mesh_result],
                        )
                    except Exception:
                        logger.debug(
                            "Could not write failed mesh run state", exc_info=True
                        )
                    raise RuntimeError(message)
            finally:
                self._release_futures([future])

        if frequency_groups > 1:
            future = client.submit(
                run_task,
                job_file,
                0,
                executable,
                self.env,
                n_ranks=total_ranks,
                n_threads=total_threads,
                frequency_groups=frequency_groups,
                stdout_dir=stdout_dir,
                fresh=True,
                retries=0,
                pure=False,
                resources={"CPU": total_threads},
            )
            self._futures.append(future)
            return LocalTaskSubmission(
                futures=[future], task_plan=task_plan, mesh_result=mesh_result
            )

        self._ensure_dask_for_tasks(len(pending_indices))
        client = self._dask_client_or_raise()

        # Loop tasks in reverse order for improved load balancing.
        for i in sorted(pending_indices, reverse=True):
            try:
                future = client.submit(
                    run_task,
                    job_file,
                    i,
                    executable,
                    self.env,
                    n_ranks=task_ranks.get(i, n_ranks),
                    n_threads=self._current_threads_per_worker(),
                    stdout_dir=stdout_dir,
                    fresh=fresh_run,
                    operation=operation,
                    retries=0,
                    priority=i,
                    actor=False,
                    pure=True,
                    resources={"CPU": self._current_threads_per_worker()},
                )
                futures.append(future)
            except Exception as e:
                logger.error("Failed to submit task %s: %s", i, str(e))
                raise

        self._futures.extend(futures)
        return LocalTaskSubmission(
            futures=futures, task_plan=task_plan, mesh_result=mesh_result
        )

    def _partition_task_ranks(
        self, job: BaseJob, pending_indices: Iterable[int], n_ranks: int
    ) -> Dict[int, TaskPartition]:
        """Return the producer's rank count for tasks reading partitioned inputs.

        Keys are zero-based task indices. Sauce reads a saved input that
        records its rank partition (see
        :mod:`frequensolve.orchestrator.sites.partition`) only on the rank
        count that wrote it, so these tasks ignore ``ranks_per_task``.

        Raises:
            ValueError: If a required count exceeds ``max_ranks_per_task``.
        """

        max_ranks = getattr(job, "max_ranks_per_task", None)
        pins: Dict[int, TaskPartition] = {}
        for task, partition in task_partitions(
            job, [index + 1 for index in pending_indices]
        ).items():
            if max_ranks is not None and partition.ranks > max_ranks:
                message = (
                    f"{job.name} task {task} reads {', '.join(partition.inputs)} "
                    f"written on {partition.ranks} MPI ranks, above the job's "
                    f"limit of {max_ranks}"
                )
                if partition.required:
                    raise ValueError(message)
                self._emit(f"{message}; not pinned", level=logging.WARNING)
                continue
            pins[task - 1] = partition
        moved = sorted(index + 1 for index, pin in pins.items() if pin.ranks != n_ranks)
        if moved:
            self._emit(
                f"{job.name}: running task(s) {', '.join(map(str, moved))} on the "
                "MPI rank counts that wrote their saved inputs"
            )
        return pins

    def fetch_traces(
        self,
        job: Union[BaseJob, List[BaseJob]],
        upscale: int = 1,
        path: Optional[Union[str, Path]] = None,
        combine: bool = False,
    ) -> Union[TraceDataset, Dict[str, TraceDataset]]:
        """Open trace outputs from completed local jobs.

        Args:
            job: Single job or list of jobs.
            upscale: Optional time/frequency upscaling factor for trace reads.
            path: Optional project path used to resolve relative artifacts.
            combine: Whether to combine multiple jobs into one dataset.

        Returns:
            ``TraceDataset`` for a single job or combined reads, otherwise a
            mapping keyed by job name.
        """

        project_path = Path(path).resolve() if path is not None else None
        if isinstance(job, BaseJob):
            if getattr(job, "workflow", None) == "transient":
                # Transient traces are native time samples, not a frequency pack.
                return job.traces.open(upscale, project_path=project_path)
            db = TraceDataset.from_job(job, upscale, project_path=project_path)
            return db
        if combine:
            return TraceDataset.from_jobs(job, upscale, project_path=project_path)
        else:
            db_map = {}
            for j in job:
                db = TraceDataset.from_job(j, upscale, project_path=project_path)
                db_map[j.name] = db
            return db_map

    def fetch_wavefields(
        self,
        job: Union[BaseJob, List[BaseJob]],
        upscale: int = 1,
        path: Optional[Union[str, Path]] = None,
        *,
        project_path: Optional[Union[str, Path]] = None,
        **_: Any,
    ) -> Union[TraceDataset, Dict[str, TraceDataset]]:
        """Open wavefield outputs from completed local jobs.

        Args:
            job: Single job or list of jobs.
            upscale: Optional upscaling factor for wavefield trace reads.
            path: Optional project path used to resolve relative artifacts.

        Returns:
            Wavefield dataset for a single job or a mapping keyed by job name.
        """

        selected_path = project_path if project_path is not None else path
        project_path = (
            Path(selected_path).resolve() if selected_path is not None else None
        )
        if isinstance(job, BaseJob):
            return job.wavefields.open(upscale=upscale, project_path=project_path)
        db_map = {}
        for j in job:
            db_map[j.name] = j.wavefields.open(
                upscale=upscale,
                project_path=project_path,
            )
        return db_map

    def fetch_image(self, job: Any) -> Any:
        """Open committed image kernels through the job's artifact catalog.

        Args:
            job: :class:`~frequensolve.imaging.ImageKernelJob` or a list of
                them.

        Returns:
            :class:`~frequensolve.imaging.ImageSet` for a single job, or a
            mapping keyed by job name.
        """

        jobs, single = _image_jobs(job)
        images: Dict[str, Any] = {item.name: item.load_images() for item in jobs}
        if single:
            return images[jobs[0].name]
        return images

    def fetch_vtk(
        self, job: BaseJob, path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """Return the local VTK/visualization output folders for a job.

        Args:
            job: Completed job.
            path: Accepted for API compatibility; local paths are already
                resolved by the job artifact handle.

        Returns:
            ``job.vtk_outputs``: each request name mapped to its output folder.
            Requests can share a folder; their files start with the name.
        """
        return job.vtk_outputs

    def fetch_paraview(
        self, job: BaseJob, path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """Fetch visualization files using the historical method name."""

        return self.fetch_vtk(job, path=path)

    @property
    def provisioned(self) -> bool:
        """Local execution is always immediately available."""
        return True

    def sync(self, project: Any) -> Any:
        """Return ``project`` because local execution needs no synchronization.

        Args:
            project: Project object.

        Returns:
            The same project object.
        """
        return project

    def _sync_project(self, project: Any) -> Any:
        """Local execution does not require explicit synchronization."""
        return project

    def get(
        self,
        remote_path: Union[str, Path],
        local_path: Union[str, Path],
        overwrite: bool = False,
    ) -> Path:
        """Copy a local file or directory.

        Args:
            remote_path: Source path in the local-site namespace.
            local_path: Destination path.
            overwrite: Whether to replace an existing destination.

        Returns:
            Destination path.

        Raises:
            FileNotFoundError: If ``remote_path`` does not exist.
        """
        remote_path = Path(remote_path)
        local_path = Path(local_path)
        if not remote_path.exists():
            raise FileNotFoundError(remote_path)
        if local_path.exists() and not overwrite:
            return local_path
        if remote_path.is_dir():
            if local_path.exists():
                shutil.rmtree(local_path)
            shutil.copytree(remote_path, local_path)
        else:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(remote_path, local_path)
        return local_path

    def put(self, local_path: Union[str, Path], remote_path: Union[str, Path]) -> Path:
        """Copy a file or directory into the local-site namespace.

        Args:
            local_path: Source path.
            remote_path: Destination path in the local-site namespace.

        Returns:
            Destination path.
        """
        return self.get(local_path, remote_path, overwrite=True)

    @property
    def dashboard_url(self) -> Optional[str]:
        """Get the URL for the Dask dashboard.

        Returns:
            URL string if dashboard is available, None otherwise
        """
        return self._dashboard_url

    def cancel_job(self, job_id: str) -> None:
        """Cancel a running job.

        Args:
            job_id: The ID of the job to cancel
        """
        try:
            os.kill(int(job_id), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except ValueError:
            raise ValueError(f"Invalid process ID: {job_id}")

    def _initialize_dask(self, n_workers: Optional[int] = None) -> None:
        """Initialize Dask client and cluster."""

        if self._dask_client is not None:
            return
        self._quiet_dependency_loggers()

        n_workers, threads_per_worker, memory_per_worker = self._cluster_settings(
            n_workers
        )

        total_threads = n_workers * threads_per_worker
        total_memory = n_workers * memory_per_worker
        if total_threads > self.config.cores:
            raise ValueError(
                f"Total threads ({total_threads}) exceed available cores ({self.config.cores})"
            )
        if self.config.memory:
            if total_memory > self.config.memory:
                raise ValueError(
                    f"Total memory ({total_memory}MB) exceed available memory ({self.config.memory}MB)"
                )

        logger.info(
            "Initializing Dask with %d workers, %d threads per worker, %dMB memory per worker",
            n_workers,
            threads_per_worker,
            memory_per_worker,
        )

        try:
            self._active_n_workers = n_workers
            self._active_threads_per_worker = threads_per_worker
            self._active_memory_per_worker = memory_per_worker
            dependency_log_level = self._dependency_log_level()
            dependency_log_name = logging.getLevelName(dependency_log_level)
            worker_preload = self._with_dask_logging_preload(
                dask_config.get("distributed.worker.preload", default=[])
            )
            nanny_preload = self._with_dask_logging_preload(
                dask_config.get("distributed.nanny.preload", default=[])
            )
            scheduler_preload = self._with_dask_logging_preload(
                dask_config.get("distributed.scheduler.preload", default=[])
            )
            dask_config.update(
                dask_config.config,
                {
                    "distributed": {
                        "worker": {
                            "memory": {"target": 0.6, "pause": 0.8},
                            "threads": threads_per_worker,
                            "preload": worker_preload,
                        },
                        "scheduler": {
                            "work-stealing": True,
                            "work-stealing-interval": "1s",
                            "bandwidth": 1,
                            "preload": scheduler_preload,
                            "dashboard": {
                                "bokeh-application": {"allow_websocket_origin": []}
                            },
                        },
                        "nanny": {"preload": nanny_preload},
                        "comm": {"timeouts": {"connect": "10s", "tcp": "30s"}},
                        "logging": {
                            "distributed": dependency_log_name,
                            "distributed.client": dependency_log_name,
                            "distributed.core": dependency_log_name,
                            "distributed.nanny": dependency_log_name,
                            "distributed.scheduler": dependency_log_name,
                            "distributed.worker": dependency_log_name,
                            "tornado": "CRITICAL",
                            "tornado.application": "ERROR",
                            "bokeh": "ERROR",
                        },
                    },
                },
                priority="new",
            )
            self._quiet_dependency_loggers()

            dashboard_address = f"{self.dashboard_host}:{self.dashboard_port}"
            self._dask_cluster = LocalCluster(
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                memory_limit=f"{memory_per_worker}MB",
                dashboard_address=dashboard_address,
                host=self.dashboard_host,
                local_directory=(
                    str(self.local_directory)
                    if self.local_directory is not None
                    else "/tmp/dask-worker-space"
                ),
                scheduler_port=0,
                silence_logs=dependency_log_level,
                preload=worker_preload,
                preload_nanny=nanny_preload,
                scheduler_kwargs={"preload": scheduler_preload},
                processes=True,
                worker_class=LocalSiteNanny,
                resources={"CPU": threads_per_worker},
            )
            self._dask_client = Client(self._dask_cluster, timeout="20s")
            self._closed = False
            self._quiet_dependency_loggers()

            try:
                dashboard_url = str(self._dask_cluster.dashboard_link)
                parsed = urlparse(dashboard_url)
                if parsed.port and self.dashboard_host in {"localhost", "127.0.0.1"}:
                    parsed = parsed._replace(
                        netloc=f"{self.dashboard_host}:{parsed.port}"
                    )
                    dashboard_url = parsed.geturl()
                self._dashboard_url = dashboard_url
                self._dashboard_port = str(parsed.port) if parsed.port else None
                logger.info("Dask dashboard available at %s", self.dashboard_url)
            except Exception:
                self._dashboard_port = None
                self._dashboard_url = None

        except Exception as e:
            logger.error("Failed to initialize Dask cluster: %s", str(e))
            self.close(wait=False, retire=False)
            raise

    def _ensure_dask_for_tasks(self, task_count: int) -> None:
        n_workers = self._worker_count_for_task_count(task_count)
        if self._dask_client is not None:
            if self._active_cluster_matches(n_workers):
                return
            if self._futures:
                logger.debug(
                    "Keeping active Dask cluster while %d futures are still active",
                    len(self._futures),
                )
                return
            logger.info("Refreshing Dask cluster for %d pending tasks", task_count)
            self.close(wait=True, retire=True)
        self._initialize_dask(n_workers)

    def _dask_client_or_raise(self) -> Client:
        client = self._dask_client
        if client is None:
            raise RuntimeError("Dask client initialization did not complete")
        return client

    def _solver_executable(self) -> str:
        executable = self.executable
        if not executable:
            raise RuntimeError("Solver executable not found, cannot submit job")
        return executable

    def _worker_count_for_task_count(self, task_count: int) -> int:
        if self.n_workers is not None:
            return max(1, int(self.n_workers))

        n_workers = self.config.cores
        n_workers = max(1, int(n_workers))
        if task_count < n_workers:
            while n_workers > task_count and n_workers > 1:
                n_workers = n_workers // 2
        return max(1, n_workers)

    def _cluster_settings(
        self, n_workers: Optional[int] = None
    ) -> tuple[int, int, int]:
        if n_workers is None:
            n_workers = (
                self.n_workers if self.n_workers is not None else self.config.cores
            )
        n_workers = max(1, int(n_workers))
        if self.threads_per_worker is None:
            threads_per_worker = max(1, self.config.cores // n_workers)
        else:
            threads_per_worker = int(self.threads_per_worker)
        if self.memory_per_worker is None:
            if self.config.memory:
                memory_per_worker = int((0.9 * self.config.memory) / n_workers)
            else:
                memory_per_worker = 4096
        else:
            memory_per_worker = int(self.memory_per_worker)
        return n_workers, threads_per_worker, memory_per_worker

    def _active_cluster_matches(self, n_workers: int) -> bool:
        expected = self._cluster_settings(n_workers)
        active = (
            self._active_n_workers,
            self._active_threads_per_worker,
            self._active_memory_per_worker,
        )
        return active == expected

    def _current_threads_per_worker(self) -> int:
        if self._active_threads_per_worker is not None:
            return self._active_threads_per_worker
        if self.threads_per_worker is not None:
            return int(self.threads_per_worker)
        return 1

    @staticmethod
    def _with_dask_logging_preload(
        value: Optional[Union[str, Iterable[str]]],
    ) -> List[str]:
        if value is None:
            modules = []
        elif isinstance(value, str):
            modules = [value]
        else:
            modules = list(value)
        if DASK_LOGGING_PRELOAD not in modules:
            modules.append(DASK_LOGGING_PRELOAD)
        return modules

    @staticmethod
    def _dependency_log_level() -> int:
        for name in ("distributed", "dask", "tornado", "bokeh"):
            level = getattr(
                logging.getLogger(name), "_frequensolve_dependency_level", None
            )
            if level is not None:
                return int(level)
        return ERROR

    @classmethod
    def _quiet_dependency_loggers(cls) -> None:
        level = cls._dependency_log_level()
        configure_dependency_logging(level)

    def __del__(self) -> None:
        """Cleanup when object is destroyed."""
        try:
            self.close(wait=False, retire=False, timeout=2.0)
        except Exception:
            pass

    def __enter__(self) -> "LocalSite":
        """Enter a context manager without changing site state."""

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        """Close the local cluster when leaving a context manager."""

        self.close()
        return False

    def close(
        self, *, wait: bool = True, retire: bool = True, timeout: float = 30.0
    ) -> None:
        """Close Dask client/cluster resources owned by this site.

        Args:
            wait: Retained for compatibility; current Dask owns orderly teardown.
            retire: Retained for compatibility with older shutdown semantics.
            timeout: Maximum Dask close timeout in seconds.
        """

        if self._closed and self._dask_client is None and self._dask_cluster is None:
            return
        self._closed = True

        # Cancel outstanding futures
        if self._dask_client is not None and self._futures:
            try:
                self._dask_client.cancel(self._futures, force=True)
            except Exception:
                pass
            self._futures.clear()

        # LocalCluster.close() already owns orderly worker/scheduler teardown.
        # Explicit retire/remove or scale-to-zero can race with worker heartbeat
        # callbacks and emit noisy "unregistered worker" shutdown warnings.
        try:
            if self._dask_client is not None:
                self._dask_client.close(timeout=timeout)
        except Exception:
            pass
        finally:
            self._dask_client = None

        try:
            if self._dask_cluster is not None:
                self._dask_cluster.close(timeout=timeout)
        except Exception:
            pass
        finally:
            self._dask_cluster = None
            self._dashboard_port = None
            self._dashboard_url = None
            self._active_n_workers = None
            self._active_threads_per_worker = None
            self._active_memory_per_worker = None

    def stop(self) -> None:
        """Alias for ``close()`` used by interactive workflows."""

        self.close()

    def _cancel_futures(self, futures: Iterable[Future]) -> None:
        futures = list(futures)
        if not futures:
            return
        if self._dask_client is not None:
            try:
                self._dask_client.cancel(futures, force=True)
                return
            except Exception:
                logger.debug("Dask future cancellation failed", exc_info=True)
        for future in futures:
            try:
                future.cancel()
            except Exception:
                logger.debug("Future cancellation failed", exc_info=True)

    def _release_futures(self, futures: Iterable[Future]) -> None:
        future_set = set(futures)
        for future in future_set:
            try:
                future.release()
            except Exception:
                logger.debug("Future release failed", exc_info=True)
        if future_set:
            self._futures = [
                future for future in self._futures if future not in future_set
            ]

    def _get_solver_path(self) -> Optional[str]:
        """Get the solver path."""
        executable = self.solver
        if not executable:
            warnings.warn(
                "Solver executable not configured; set solver in site.toml "
                "or pass solver= explicitly",
                stacklevel=2,
            )
            return None
        executable = str(Path(executable).expanduser())
        if not Path(executable).exists():
            warnings.warn(f"Solver executable not found at {executable}", stacklevel=2)
            return None
        return executable
