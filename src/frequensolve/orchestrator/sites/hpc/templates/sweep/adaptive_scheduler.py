#!/usr/bin/env python3
"""Standalone adaptive task scheduler transferred with an HPC sweep."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import signal
import subprocess
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, NoReturn, Optional, Union

_FAILURE_REASON_LIMIT = 300
_LOG_TAIL_BYTES = 64 * 1024
_LOG_ERROR_LINE = re.compile(r"^\s*(?:Error|Fortran runtime error)\s*:\s*(\S.*)$")
# error.json older than the step (beyond clock skew) belongs to an earlier run.
_STALE_ERROR_SLACK_SECONDS = 5.0
_MAX_RECORDED_REASONS = 10
_STEP_LABELS = {
    "mpi_startup": "MPI startup check",
    "init": "Mesh preparation",
    "tasks": "Adaptive scheduler",
    "smooth": "Solver postprocess",
    "pack": "Packing",
}
_MPIRUN_LAUNCHERS = frozenset({"mpiexec", "mpirun"})
# "cores": map each mpirun/mpiexec rank onto its OpenMP threads' cores (Open MPI
# on Linux); "none": ranks stay unbound; "launcher"/"explicit": add nothing.
RANK_BINDINGS = ("launcher", "cores", "none", "explicit")
# Rank zero signals that Slurm has actually started the step, before exec.
# No Python interpreter or controller query is needed on the worker ranks.
_SLURM_START = (
    'if [ "${SLURM_PROCID:-}" = 0 ]; then '
    'printf \'%s\\n\' "${SLURM_STEP_ID:-unknown}" > "$1.tmp" '
    '&& mv "$1.tmp" "$1" || exit 1; fi; shift; exec "$@"'
)
# GPU nodes: concurrent tasks are separate MPI jobs whose ranks all start at
# local rank 0, so the solver's local-rank device choice would stack them on
# the same GPUs. Each rank instead selects the device under its allocation slot
# (task offset + rank, block-placed by ibrun -o and srun's arbitrary hostfile)
# through the solver's FS_GPU_DEVICE override. Arguments: offset, ranks per
# node, GPUs per node.
_GPU_PLACE = (
    "slot=$(($1 + ${PMI_RANK:-${SLURM_PROCID:-0}})); "
    "FS_GPU_DEVICE=$((slot % $2 * $3 / $2)); export FS_GPU_DEVICE; "
    'shift 3; exec "$@"'
)


def write_gpu_place_script(directory: Union[str, Path]) -> str:
    """Write the executable ``fs-gpu-place`` wrapper and return its path.

    Launch commands carry only words: TACC's ibrun re-splits its arguments,
    so an inline ``sh -c`` script would reach the shell broken.
    """

    path = Path(directory) / "fs-gpu-place"
    text = f"#!/bin/sh\n{_GPU_PLACE}\n"
    try:
        if path.read_text() == text and os.access(path, os.X_OK):
            return str(path)
    except OSError:
        pass
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    temporary.chmod(0o755)
    os.replace(temporary, path)
    return str(path)


def _slurm_counts(value: str, nodes: int) -> list[int]:
    """Expand Slurm's per-node counts, e.g. ``8(x3),4``; never guess a layout."""
    counts: list[int] = []
    for item in value.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\(x(\d+)\))?\s*", item)
        if match is None:
            raise ValueError(f"Invalid Slurm per-node counts: {value!r}")
        count, repeat = int(match[1]), int(match[2] or 1)
        if repeat < 1 or len(counts) + repeat > nodes:
            raise ValueError("Slurm per-node counts do not match the node list")
        counts.extend([count] * repeat)
    if len(counts) != nodes:
        raise ValueError("Slurm per-node counts do not match the node list")
    return counts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-sizing", nargs=2, metavar=("PATH", "TASKS"))
    parser.add_argument("--record-failure", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--job")
    parser.add_argument("--output")
    parser.add_argument("--status")
    parser.add_argument("--tasks", type=int, default=0)
    parser.add_argument("--step", default="")
    parser.add_argument("--log", default="")
    parser.add_argument("--return-code", type=int, default=1)
    parser.add_argument("--not-before", type=float, default=0.0)
    parser.add_argument(
        "--rank-binding",
        choices=RANK_BINDINGS,
        default="explicit",
        help="How the sweep places mpirun/mpiexec ranks (see adaptive_sweep.sh)",
    )
    args = parser.parse_args()
    if args.record_failure:
        if args.status is None:
            parser.error("--record-failure requires --status")
    elif args.validate_sizing is None:
        missing = [
            name
            for name in ("config", "job", "output", "status")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(
                "the following arguments are required: "
                + ", ".join(f"--{name}" for name in missing)
            )
    return args


def _parse_mem_to_gib(value: str) -> float:
    match = re.match(r"([0-9]*\.?[0-9]+)\s*(KB|MB|GB|TB)", value.strip(), re.I)
    if not match:
        raise ValueError(f"Unrecognized memory string: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2).upper()
    return {
        "KB": amount / (1024**2),
        "MB": amount / 1024,
        "GB": amount,
        "TB": amount * 1024,
    }[unit]


def _load_task_memory_file(
    path: str, *, expected_tasks: Optional[int] = None
) -> list[float]:
    with open(path) as file:
        tasks = json.load(file).get("task")
    if not isinstance(tasks, list) or not tasks:
        raise SystemExit(f"Could not find non-empty JSON['task'] list in {path}")
    if expected_tasks is not None and len(tasks) < expected_tasks:
        raise SystemExit(
            f"missing task estimates in {path}: "
            f"found {len(tasks)}, expected {expected_tasks}"
        )
    memory = []
    for index, task in enumerate(tasks, start=1):
        try:
            memory.append(_parse_mem_to_gib(task["memory"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"task {index} missing valid memory estimate in {path}"
            ) from exc
    return memory


def validate_sizing_checkpoint(path: str, expected_tasks: int) -> list[float]:
    with open(path) as file:
        payload = json.load(file)
    if payload.get("schema") != "fs-sizing-2":
        raise SystemExit(f"invalid sizing schema in {path}")
    if payload.get("sweep_status", "complete") not in {
        "forward_sweep_checkpoint",
        "complete",
    }:
        raise SystemExit(f"invalid sizing status in {path}")
    return _load_task_memory_file(path, expected_tasks=expected_tasks)


def _job_result_path(job_file: Union[str, Path]) -> Optional[Path]:
    try:
        job_file = Path(job_file)
        with open(job_file) as file:
            data = json.load(file)
    except Exception:
        return None
    result_path = data.get("result_path") if isinstance(data, dict) else None
    if not result_path:
        return None
    path = Path(str(result_path))
    # Sauce honors an existing launch-relative result directory before
    # resolving a relative path under the project (including staged jobs).
    if path.is_absolute() or path.is_dir():
        return path
    project_path = data.get("project_path")
    if project_path:
        return Path(str(project_path)) / path
    return job_file.parent / path


def _step_run_dir(job_file: Union[str, Path], step: Union[int, str]) -> Optional[Path]:
    """Return the solver run directory where one step writes ``error.json``."""

    result_path = _job_result_path(job_file)
    if result_path is None:
        return None
    if isinstance(step, int):
        return result_path / "_fs_run" / "tasks" / f"task_{step:06d}"
    if step in {"init", "smooth", "pack"}:
        return result_path / "_fs_run" / "operations" / step
    return None


def _task_result_error(
    root: Path,
    task: int,
    task_count: int,
    job_digest: Optional[str],
    require_image: bool,
    retry_identities: set[str],
) -> Optional[str]:
    """A normal process exit can still publish a failed numerical solve."""
    folder = root / "_fs_run" / "tasks" / f"task_{task:06d}"
    try:
        receipt = json.loads((folder / "result.json").read_bytes())
        if receipt["schema"] != "fs-task-result-2":
            return "unsupported task result"
        status = receipt["status"]
        if status["state"] != "success" or status["code"] != 0:
            return _read_error_json(folder, 0) or "task result reports failure"
        partition = receipt["partition"]
        if partition["task"] != task or partition["task_count"] != task_count:
            return "task result belongs to a different partition"
        if job_digest and receipt["fingerprints"]["job"] != job_digest:
            return "task result belongs to a different job"
        if job_digest is None:
            # A retry may legitimately change solver controls. Every restored
            # and newly solved frequency must still share the physical inputs.
            identity = receipt["fingerprints"]["compatibility"]
            if not isinstance(identity, str) or not re.fullmatch(
                "sha256:[0-9a-f]{64}", identity
            ):
                return "invalid task compatibility fingerprint"
            if retry_identities and identity not in retry_identities:
                return "incompatible task inputs across frequencies"
            retry_identities.add(identity)
        convergence = receipt["solver"]["convergence"]
        if (
            convergence["converged"] is not True
            or convergence["failure_count"] != 0
            or convergence["status"] not in ("converged", "not_run")
        ):
            return "task solver did not converge"
        artifacts = receipt["artifacts"]
        if not isinstance(artifacts, list):
            return "invalid task artifacts"
        has_image = False
        for artifact in artifacts:
            image = artifact["role"] == "image"
            if not image and artifact["retention"] != "durable":
                continue
            relative = Path(artifact["path"])
            if relative.is_absolute() or ".." in relative.parts:
                return "invalid task artifact path"
            payload = root / relative
            if not payload.resolve().is_relative_to(root.resolve()):
                return "task artifact resolves outside the results"
            size = artifact["bytes"]
            if type(size) is not int or (image and size <= 0):
                return "invalid task artifact size"
            if not payload.is_file() or payload.stat().st_size != size:
                return "missing or truncated task artifact"
            has_image |= image
        if require_image and not has_image:
            return "task result does not declare an image"
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return "missing or invalid task result"
    return None


def _read_error_json(run_dir: Optional[Path], not_before: float) -> Optional[str]:
    if run_dir is None:
        return None
    path = run_dir / "error.json"
    try:
        if path.stat().st_mtime < not_before - _STALE_ERROR_SLACK_SECONDS:
            return None
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return str(data.get("message") or "").strip() or None


def _read_log_error_line(log_file: Optional[Union[str, Path]]) -> Optional[str]:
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


def _compact_reason(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _FAILURE_REASON_LIMIT:
        text = text[: _FAILURE_REASON_LIMIT - 3].rstrip() + "..."
    return text


def _exit_description(return_code: int) -> str:
    # Shells report a signal death as 128+N; subprocess reports it as -N.
    signum = -return_code if return_code < 0 else return_code - 128
    if return_code < 0 or return_code > 128:
        try:
            return f"solver terminated by {signal.Signals(signum).name}"
        except ValueError:
            pass
    return f"solver exited with status {return_code}"


def step_failure_reason(
    job_file: Union[str, Path],
    step: Union[int, str],
    log_file: Optional[Union[str, Path]],
    return_code: int,
    *,
    not_before: float,
) -> str:
    """Return a compact reason for one failed solver step.

    Mirrors the local site: the step's ``error.json`` message, else the last
    ``Error:`` line in its log, after the exit description.
    """

    detail = _read_error_json(
        _step_run_dir(job_file, step), not_before
    ) or _read_log_error_line(log_file)
    reason = _exit_description(return_code)
    if detail:
        reason = f"{reason}: {detail}"
    return _compact_reason(reason)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as file:
        json.dump(payload, file, separators=(",", ":"))
        file.write("\n")
    os.replace(temporary, path)


def record_step_failure(
    status_file: Union[str, Path],
    *,
    job_file: Union[str, Path],
    n_tasks: int,
    step: str,
    log_file: str,
    return_code: int,
    not_before: float,
) -> None:
    """Mark the sweep failed and name the failing step and its reason.

    A reason already recorded by the scheduler or MPI check is kept.
    """

    status_file = Path(status_file)
    try:
        with open(status_file) as file:
            payload = json.load(file)
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    for key, value in (
        ("total", n_tasks),
        ("successful", 0),
        ("failed", 0),
        ("running", 0),
        ("pending", n_tasks),
        ("complete", 0),
    ):
        payload.setdefault(key, value)
    payload["state"] = "failed"
    payload["return_code"] = return_code
    if step:
        payload.setdefault("phase", step)
    if not payload.get("abort_reason") and step:
        label = _STEP_LABELS.get(step, step)
        if step == "tasks":
            reason = f"exited with status {return_code}"
        elif job_file:
            reason = step_failure_reason(
                job_file, step, log_file, return_code, not_before=not_before
            )
        else:
            reason = _exit_description(return_code)
        payload["abort_reason"] = f"{label} failed: {reason}" + (
            f"; see {Path(log_file).name}" if log_file else ""
        )
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json_atomic(status_file, payload)


def _round_up(value: int, base: int) -> int:
    return value if base <= 1 else int(math.ceil(value / base) * base)


def _total_free_ranks(intervals) -> int:
    return sum(length for _, length in intervals)


def _allocate_interval(intervals, ranks: int):
    for index, (start, length) in enumerate(intervals):
        if length < ranks:
            continue
        updated = list(intervals)
        if length == ranks:
            del updated[index]
        else:
            updated[index] = (start + ranks, length - ranks)
        return start, updated
    return None, intervals


def _free_interval(intervals, offset: int, ranks: int):
    merged = []
    for start, length in sorted(intervals + [(offset, ranks)]):
        end = start + length
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end - start) for start, end in merged]


class AdaptiveScheduler:
    def __init__(
        self,
        config,
        *,
        job_file: str,
        output: str,
        status: str,
        rank_binding: str = "explicit",
    ):
        if config.get("version", "adaptive-scheduler.v1") != "adaptive-scheduler.v1":
            raise ValueError("Unsupported adaptive scheduler version")
        self.config = config
        self.job_file = job_file
        self.output = Path(output)
        self.status_file = Path(status)
        self.executable = str(config["executable"])
        self.mpi = str(config.get("mpi", "ibrun"))
        self.mpi_args = [str(value) for value in config.get("mpi_args", [])]
        self.mpi_launcher = Path(self.mpi).name
        if rank_binding not in RANK_BINDINGS:
            raise ValueError(f"unsupported rank binding: {rank_binding}")
        self.rank_binding = rank_binding
        self.fresh_flag = ["--fresh"] if config.get("fresh") else []
        self.total_ranks = int(config["total_ranks"])
        self.omp_threads = int(config["omp_threads"])
        self.mem_per_rank = float(config["mem_per_rank_gib"])
        self.job_task_count = int(config.get("job_task_count", 0))
        self.task_indices = [int(value) for value in config.get("task_indices", [])]
        self.skip_sizing = bool(config.get("skip_sizing", False))
        self.min_ranks = int(config.get("min_ranks", 1))
        if self.min_ranks < 1:
            raise ValueError("min_ranks must be positive")
        self.round_to = int(config.get("round_to", 1))
        self.cap_fraction = float(config.get("cap_fraction", 1.0))
        self.mem_cushion = float(config.get("mem_cushion", 1.5))
        self.boost_max_factor = float(config.get("boost_max_factor", 8.0))
        self.failure_tolerance = config.get("failure_tolerance")
        if self.failure_tolerance is not None:
            self.failure_tolerance = int(self.failure_tolerance)
        self.sizing_json = str(config.get("sizing_json", "FS_sizing.json"))
        # A frequency postprocess consumes every task, so any failure is fatal.
        self.require_all_tasks = bool(config.get("require_all_tasks", False))
        self.launch_delay = float(config.get("launch_delay_seconds", 0.25))
        self.ranks_per_node = int(config.get("ranks_per_node", 0))
        self.gpus_per_node = int(config.get("gpus_per_node", 0))
        if self.ranks_per_node < 0 or self.gpus_per_node < 0:
            raise ValueError("ranks_per_node and gpus_per_node must not be negative")
        self.max_ranks_per_task = (
            self.total_ranks
            if self.skip_sizing
            else max(1, int(self.total_ranks * self.cap_fraction))
        )
        rank_limit = int(config.get("max_ranks_per_task", self.total_ranks))
        if rank_limit < 1 or self.min_ranks > rank_limit:
            raise ValueError("max_ranks_per_task must be positive and >= min_ranks")
        self.max_ranks_per_task = min(self.max_ranks_per_task, rank_limit)
        if self.mpi_launcher in _MPIRUN_LAUNCHERS:
            # These launchers cannot isolate concurrent steps within an allocation.
            self.max_ranks_per_task = min(self.total_ranks, rank_limit)
        # Tasks that restore a background checkpoint run on exactly the rank
        # count that wrote it; sizing, boosts and leftover ranks never apply.
        self.task_ranks: Dict[int, int] = {
            int(task): int(ranks)
            for task, ranks in dict(config.get("task_ranks") or {}).items()
        }
        pin_limit = min(self.total_ranks, rank_limit)
        for task, ranks in sorted(self.task_ranks.items()):
            if not 1 <= ranks <= pin_limit:
                raise ValueError(
                    f"task {task} is pinned to {ranks} ranks; this sweep runs "
                    f"tasks on 1 to {pin_limit} ranks"
                )
        self.running = []
        self.successful_tasks = []
        self.failed_tasks = []
        self.failed_reasons: Dict[int, str] = {}
        self.launched_at: Dict[int, float] = {}
        self.launched_ranks: Dict[int, int] = {}
        self._slurm_hosts: Optional[list[str]] = None
        self._start_files: Dict[int, Path] = {}
        self._started_steps: Dict[int, str] = {}
        self._launch_clocks: Dict[int, float] = {}
        self._wait_warnings: Dict[int, float] = {}
        self.free_intervals = [(0, self.total_ranks)]
        if self.mpi_launcher in _MPIRUN_LAUNCHERS:
            self.free_intervals = [(0, self.max_ranks_per_task)]

    def _load_task_memory(self):
        if self.skip_sizing:
            return [0.0] * max(self.job_task_count, max(self.task_indices, default=1))
        return _load_task_memory_file(self.sizing_json)

    def _choose_base_ranks(self, task_memory: float, task: Optional[int] = None) -> int:
        if self.mpi_launcher in _MPIRUN_LAUNCHERS:
            return self.max_ranks_per_task
        if task in self.task_ranks:
            return self.task_ranks[task]
        ranks = int(math.ceil(task_memory * self.mem_cushion / self.mem_per_rank))
        ranks = max(ranks, self.min_ranks)
        ranks = min(ranks, self.max_ranks_per_task, self.total_ranks)
        ranks = _round_up(ranks, self.round_to)
        return min(
            max(ranks, self.min_ranks), self.total_ranks, self.max_ranks_per_task
        )

    def _balanced_idle_plan(self, candidates):
        """Reserve every pending minimum, then balance estimated work per rank.

        Memory is a cost proxy, not a runtime prediction. Only rebalance a fully
        idle allocation when the whole pending cohort fits; running tasks retain
        their ranks and the existing backfilling policy.
        """
        if (
            not candidates
            or self.running
            or self.mpi_launcher in _MPIRUN_LAUNCHERS
            or self.free_intervals != [(0, self.total_ranks)]
        ):
            return None
        ranks = [minimum for _, minimum, _, _ in candidates]
        spare = self.total_ranks - sum(ranks)
        if spare < 0:
            return None
        limits = []
        weights = []
        for task, minimum, _, memory in candidates:
            limit = self.max_ranks_per_task
            if task in self.task_ranks:
                limit = minimum
            elif len(candidates) > 1:
                limit = min(limit, math.ceil(max(2.0, self.boost_max_factor) * minimum))
            limits.append(limit)
            weights.append(memory if memory > 0 else 1.0)
        # Grant the next rank quantum to the task with the largest work/rank.
        # The heap costs O(granted ranks * log(tasks)); no rank-count search.
        heap = [
            (-weights[i] / ranks[i], i)
            for i in range(len(ranks))
            if ranks[i] < limits[i]
        ]
        heapq.heapify(heap)
        while spare and heap:
            _, i = heapq.heappop(heap)
            increment = (
                min(_round_up(ranks[i] + 1, self.round_to), limits[i]) - ranks[i]
            )
            if increment > spare:
                continue
            ranks[i] += increment
            spare -= increment
            if ranks[i] < limits[i]:
                heapq.heappush(heap, (-weights[i] / ranks[i], i))
        plan = []
        offset = 0
        for (task, _, _, memory), count in zip(candidates, ranks):
            plan.append((task, offset, count, memory))
            offset += count
        return plan

    def _plan_launches(self, candidates):
        """Balance an idle cohort, otherwise preserve greedy interval backfilling."""
        balanced = self._balanced_idle_plan(candidates)
        if balanced is not None:
            return balanced
        simulated = list(self.free_intervals)
        plan = []
        chosen = set()
        boost_pool = sorted(
            candidates, key=lambda item: (item[2], item[3]), reverse=True
        )
        while True:
            best = None
            best_metric = None
            for task, _, maximum, task_memory in boost_pool:
                if task in chosen:
                    continue
                offset, updated = _allocate_interval(simulated, maximum)
                if offset is None:
                    continue
                metric = (
                    _total_free_ranks(updated),
                    max((length for _, length in updated), default=0),
                )
                if best is None or metric < best_metric:
                    best = (task, offset, maximum, task_memory, updated)
                    best_metric = metric
            if best is None:
                break
            task, offset, maximum, task_memory, simulated = best
            plan.append((task, offset, maximum, task_memory))
            chosen.add(task)
        for task, minimum, _, task_memory in sorted(
            (item for item in candidates if item[0] not in chosen),
            key=lambda item: item[1],
            reverse=True,
        ):
            offset, updated = _allocate_interval(simulated, minimum)
            if offset is not None:
                plan.append((task, offset, minimum, task_memory))
                simulated = updated
        return plan

    def _write_status(
        self,
        state: str,
        *,
        aborted: Optional[Iterable[int]] = None,
        reason: Optional[str] = None,
    ) -> None:
        active = [entry[3] for entry in self.running]
        launching = []
        waiting = []
        now = time.monotonic()
        for task in active:
            if self.mpi_launcher != "srun" or task in self._started_steps:
                continue
            try:
                self._started_steps[task] = self._start_files[task].read_text().strip()
                continue
            except FileNotFoundError:
                pass
            launching.append(task)
            elapsed = now - self._launch_clocks[task]
            if elapsed >= 60:
                waiting.append(task)
                if now - self._wait_warnings.get(task, self._launch_clocks[task]) >= 60:
                    print(
                        f"[scheduler] task={task} waiting for Slurm step startup "
                        f"for {elapsed:.0f}s; see task_{task}.log",
                        flush=True,
                    )
                    self._wait_warnings[task] = now
        running = [task for task in active if task not in launching]
        complete = len(self.successful_tasks) + len(self.failed_tasks)
        payload = {
            "state": state,
            "total": len(self.task_indices),
            "successful": len(self.successful_tasks),
            "failed": len(self.failed_tasks),
            "running": len(running),
            "pending": max(0, len(self.task_indices) - complete - len(active)),
            "launching": len(launching),
            "launching_tasks": launching,
            "waiting_for_step_tasks": waiting,
            "step_ids": {str(task): step for task, step in self._started_steps.items()},
            "complete": complete,
            "running_tasks": running,
            "successful_tasks": self.successful_tasks,
            "failed_tasks": self.failed_tasks,
            "aborted_tasks": list(aborted or []),
            "tolerate_failures": self.failure_tolerance,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if self.failed_reasons:
            payload["failed_reasons"] = {
                str(task): reason for task, reason in self.failed_reasons.items()
            }
        if self.launched_ranks:
            # MPI ranks each launched task ran on, for run records.
            payload["task_ranks"] = {
                str(task): ranks for task, ranks in self.launched_ranks.items()
            }
        if reason:
            payload["abort_reason"] = reason
        _write_json_atomic(self.status_file, payload)

    def _launch_ranks(self, task_id: int, ranks: int) -> int:
        """Return the ranks a task runs on within its ``ranks`` allocated slots.

        mpirun/mpiexec tasks hold the whole allocation, even when pinned to
        fewer ranks; other launchers allocate exactly the pinned count.
        """

        if self.mpi_launcher in _MPIRUN_LAUNCHERS:
            return min(ranks, self.task_ranks.get(task_id, ranks))
        return ranks

    def _slurm_rank_hosts(self, offset: int, ranks: int) -> list[str]:
        """Map logical slots to allocation hosts once, including unequal capacities.

        Pending launches retain their slots. Slurm assigns disjoint CPUs within
        each host with --exclusive --exact; completed steps release the same slots.
        """
        if self._slurm_hosts is None:
            if int(os.environ.get("SLURM_HET_SIZE", "1")) > 1:
                raise ValueError("Adaptive scheduling requires one Slurm job component")
            nodelist = os.environ.get("SLURM_JOB_NODELIST")
            if not nodelist:
                raise ValueError("srun adaptive scheduling requires SLURM_JOB_NODELIST")
            hosts = subprocess.check_output(
                ["scontrol", "show", "hostnames", nodelist], text=True, timeout=30
            ).split()
            if not hosts or len(set(hosts)) != len(hosts):
                raise ValueError("Slurm allocation has an empty or duplicate node list")
            if os.environ.get("SLURM_TASKS_PER_NODE"):
                counts = _slurm_counts(os.environ["SLURM_TASKS_PER_NODE"], len(hosts))
            elif os.environ.get("SLURM_NTASKS_PER_NODE"):
                counts = [int(os.environ["SLURM_NTASKS_PER_NODE"])] * len(hosts)
            else:
                raise ValueError("Slurm allocation is missing per-node task counts")
            if any(count < 0 for count in counts) or sum(counts) != self.total_ranks:
                raise ValueError("Slurm allocation does not match scheduler rank slots")
            if os.environ.get("SLURM_JOB_CPUS_PER_NODE"):
                cpus = _slurm_counts(os.environ["SLURM_JOB_CPUS_PER_NODE"], len(hosts))
                if any(n * self.omp_threads > c for n, c in zip(counts, cpus)):
                    raise ValueError(
                        "Slurm allocation has insufficient CPUs for task threads"
                    )
            self._slurm_hosts = [
                host for host, n in zip(hosts, counts) for _ in range(n)
            ]
        if offset < 0 or ranks < 1 or offset + ranks > len(self._slurm_hosts):
            raise ValueError("Task rank interval is outside the Slurm allocation")
        return self._slurm_hosts[offset : offset + ranks]

    def _launch_environment(self):
        env = os.environ.copy()
        if self.mpi_launcher == "srun":
            # Do not inherit allocation-wide constraints into a sub-allocation.
            # Keep job identity, CPU binding, MPI transport and memory settings.
            for name in (
                "SLURM_NNODES",
                "SLURM_JOB_NUM_NODES",
                "SLURM_NODELIST",
                "SLURM_NTASKS",
                "SLURM_NPROCS",
                "SLURM_NTASKS_PER_NODE",
                "SLURM_TASKS_PER_NODE",
                "SLURM_NTASKS_PER_SOCKET",
                "SLURM_NTASKS_PER_CORE",
                "SLURM_HOSTFILE",
                "SLURM_DISTRIBUTION",
                "SLURM_DIST_PLANESIZE",
                "SLURM_RELATIVE",
                "SLURM_EXCLUDE",
                "SLURM_OVERLAP",
                "SLURM_NODEFILE",
            ):
                env.pop(name, None)
        return env

    def _launch_command(self, task_id: int, offset: int, ranks: int) -> list[str]:
        if self.mpi_launcher == "ibrun":
            prefix = [self.mpi, "-n", str(ranks), "-o", str(offset), "task_affinity"]
        elif self.mpi_launcher == "srun":
            for arg in self.mpi_args:
                if (
                    arg.split("=", 1)[0]
                    in {
                        "--nodes",
                        "--nodelist",
                        "--nodefile",
                        "--exclude",
                        "--relative",
                        "--ntasks-per-node",
                        "--ntasks-per-socket",
                        "--ntasks-per-core",
                        "--overlap",
                        "--overcommit",
                    }
                    or arg.startswith(("-N", "-w", "-x", "-r"))
                    or arg == "-O"
                ):
                    raise ValueError(
                        f"mpi_args conflicts with adaptive Slurm placement: {arg}"
                    )
            hosts = self._slurm_rank_hosts(offset, ranks)
            hostfile = (self.output / f"task_{task_id}.hosts").resolve()
            hostfile.write_text("\n".join(hosts) + "\n")
            self._start_files.setdefault(
                task_id,
                (self.output / f"task_{task_id}.{uuid.uuid4().hex}.started").resolve(),
            )
            prefix = [
                self.mpi,
                "--exclusive",
                "--exact",
                "--distribution=arbitrary",
                "--nodelist=" + str(hostfile),
                "--ntasks",
                str(ranks),
                "--cpus-per-task",
                str(self.omp_threads),
            ]
        elif self.mpi_launcher in _MPIRUN_LAUNCHERS:
            if offset != 0 or ranks != self.max_ranks_per_task:
                raise SystemExit(
                    f"{self.mpi_launcher} task launch requires exclusive use of the allocation"
                )
            prefix = [self.mpi, "-n", str(self._launch_ranks(task_id, ranks))]
            if self.rank_binding == "cores":
                # Open MPI binds each rank to one core by default, squashing
                # its OpenMP threads; give every rank omp_threads cores.
                prefix += [
                    "--map-by",
                    f"slot:PE={self.omp_threads}",
                    "--bind-to",
                    "core",
                ]
        else:
            raise SystemExit(f"unsupported MPI launcher: {self.mpi_launcher}")
        startup = (
            [
                "/bin/sh",
                "-c",
                _SLURM_START,
                "fs-task-start",
                str(self._start_files[task_id]),
            ]
            if self.mpi_launcher == "srun"
            else []
        )
        # mpirun/mpiexec tasks hold the whole allocation, so local ranks already
        # map onto distinct GPUs.
        placement = (
            [
                write_gpu_place_script(self.output),
                str(offset),
                str(self.ranks_per_node),
                str(self.gpus_per_node),
            ]
            if self.gpus_per_node > 0
            and self.ranks_per_node > 0
            and self.mpi_launcher not in _MPIRUN_LAUNCHERS
            else []
        )
        return [
            prefix[0],
            *self.mpi_args,
            *prefix[1:],
            *startup,
            *placement,
            self.executable,
            "-nthreads",
            str(self.omp_threads),
            "--job",
            self.job_file,
            *self.fresh_flag,
            "--task",
            str(task_id),
        ]

    def _record_task_failure(self, task: int, return_code: int) -> None:
        reason = step_failure_reason(
            self.job_file,
            task,
            self.output / f"task_{task}.log",
            return_code,
            not_before=self.launched_at.get(task, 0.0),
        )
        self._record_reason(task, reason)

    def _record_reason(self, task: int, reason: str) -> None:
        print(f"[scheduler] task={task} failed: {reason}", flush=True)
        if len(self.failed_reasons) < _MAX_RECORDED_REASONS:
            self.failed_reasons[task] = reason

    def _launch(self, task_id: int, offset: int, ranks: int, memory: float):
        self.launched_at[task_id] = time.time()
        self._launch_clocks[task_id] = time.monotonic()
        command = self._launch_command(task_id, offset, ranks)
        output = open(self.output / f"task_{task_id}.log", "ab", buffering=0)
        try:
            process = subprocess.Popen(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=self._launch_environment(),
            )
        except Exception:
            output.close()
            raise
        self.running.append((process, offset, ranks, task_id, memory, output))
        self.launched_ranks[task_id] = self._launch_ranks(task_id, ranks)
        print(
            f"[scheduler] launch task={task_id} mem≈{memory:.2f}GiB "
            f"offset={offset} ranks={self.launched_ranks[task_id]}"
            + (" (pinned)" if task_id in self.task_ranks else ""),
            flush=True,
        )
        time.sleep(self.launch_delay)
        self._write_status("running")

    def _abort(self, reason: str) -> NoReturn:
        aborted = []
        for process, _, _, task_id, _, output in self.running:
            aborted.append(task_id)
            try:
                process.terminate()
                process.wait(timeout=10)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            finally:
                try:
                    output.close()
                except Exception:
                    pass
        self.running = []
        self._write_status("failed", aborted=aborted, reason=reason)
        raise SystemExit(reason)

    def run(self):
        memory = self._load_task_memory()
        if self.job_task_count <= 0:
            self.job_task_count = len(memory)
        if len(memory) < self.job_task_count:
            raise SystemExit(
                f"missing task estimates in {self.sizing_json}: "
                f"found {len(memory)}, expected {self.job_task_count}"
            )
        if not self.task_indices:
            self.task_indices = list(range(1, self.job_task_count + 1))
        bad = [
            task for task in self.task_indices if task < 1 or task > self.job_task_count
        ]
        if bad:
            raise SystemExit(f"invalid task indices: {bad}")
        if (
            self.skip_sizing
            and len(self.task_indices) != 1
            and not set(self.task_indices) <= set(self.task_ranks)
        ):
            raise SystemExit(
                "--init-no-size scheduling requires exactly one submitted task "
                "or pinned ranks for every task"
            )

        result_root = None
        job_digest = None
        require_image = False
        retry_identities: set[str] = set()
        if self.require_all_tasks:
            result_root = _job_result_path(self.job_file)
            if result_root is None:
                self._abort("Cannot resolve task results for postprocessing")
            descriptor = Path(self.job_file).read_bytes()
            job = json.loads(descriptor)
            if job.get("_type") == "ImageKernelJob":
                # External exports have no registry entry. Managed images must
                # appear in the task catalog before the reducer can use them.
                image = job.get("Imaging", job.get("Image", {}))
                save_path = image.get("save_path")
                require_image = not save_path or (
                    Path(job.get("project_path") or Path(self.job_file).parent)
                    / save_path
                ).resolve().is_relative_to(result_root.resolve())
            # A preserved-task retry may use a compatible descriptor with a
            # different raw digest. Its restoration validates the input identity.
            if self.fresh_flag or not job.get("preserve_task_outputs"):
                job_digest = "sha256:" + hashlib.sha256(descriptor).hexdigest()
            submitted = set(self.task_indices)
            for task in range(1, self.job_task_count + 1):
                if task in submitted:
                    continue
                error = _task_result_error(
                    result_root,
                    task,
                    self.job_task_count,
                    job_digest,
                    require_image,
                    retry_identities,
                )
                if error:
                    self._abort(f"Restored task {task}: {error}")

        queue = deque(
            sorted(self.task_indices, key=lambda task: memory[task - 1], reverse=True)
        )
        self._write_status("running")
        while queue or self.running:
            launched = False
            free_ranks = _total_free_ranks(self.free_intervals)
            remaining_memory = sum(memory[task - 1] for task in queue) + sum(
                entry[4] for entry in self.running
            )
            candidates = []
            remaining = len(queue) + len(self.running)
            for task in list(queue):
                base = self._choose_base_ranks(memory[task - 1], task)
                if task in self.task_ranks and self.mpi_launcher not in (
                    _MPIRUN_LAUNCHERS
                ):
                    candidates.append((task, base, base, memory[task - 1]))
                    continue
                maximum = base
                if len(queue) == 1:
                    maximum = free_ranks
                elif remaining < self.total_ranks and remaining_memory > 0:
                    share = int(
                        math.ceil(
                            self.total_ranks * memory[task - 1] / remaining_memory
                        )
                    )
                    maximum = min(
                        max(base, share),
                        int(math.ceil(max(2.0, self.boost_max_factor) * base)),
                    )
                minimum = min(
                    max(base, self.min_ranks), self.total_ranks, self.max_ranks_per_task
                )
                maximum = min(
                    max(maximum, minimum), self.max_ranks_per_task, self.total_ranks
                )
                candidates.append((task, minimum, maximum, memory[task - 1]))

            plan = self._plan_launches(candidates)
            for task, _, ranks, task_memory in plan:
                queue.remove(task)
                offset, self.free_intervals = _allocate_interval(
                    self.free_intervals, ranks
                )
                if offset is None:
                    raise RuntimeError("Adaptive scheduler allocation mismatch")
                try:
                    self._launch(task, offset, ranks, task_memory)
                except Exception as exc:
                    self._abort(f"task {task} launch failed: {exc}")
                launched = True

            if self.running:
                time.sleep(1)
                active = []
                for process, offset, ranks, task, task_memory, output in self.running:
                    return_code = process.poll()
                    if return_code is None:
                        active.append(
                            (process, offset, ranks, task, task_memory, output)
                        )
                        continue
                    output.close()
                    if return_code != 0:
                        self.failed_tasks.append(task)
                        self._record_task_failure(task, return_code)
                    else:
                        error = (
                            _task_result_error(
                                result_root,
                                task,
                                self.job_task_count,
                                job_digest,
                                require_image,
                                retry_identities,
                            )
                            if result_root is not None
                            else None
                        )
                        if error:
                            self.failed_tasks.append(task)
                            self._record_reason(task, _compact_reason(error))
                        else:
                            self.successful_tasks.append(task)
                    self.free_intervals = _free_interval(
                        self.free_intervals, offset, ranks
                    )
                self.running = active
                if (
                    self.failure_tolerance is not None
                    and len(self.failed_tasks) > self.failure_tolerance
                ):
                    self._abort(
                        f"failure tolerance exceeded: {len(self.failed_tasks)} "
                        f"failed tasks (tolerate_failures={self.failure_tolerance})"
                    )
                self._write_status(
                    "running"
                    if queue or self.running
                    else ("failed" if self.failed_tasks else "complete")
                )
            elif not launched:
                self._write_status("running")
                time.sleep(1)

        if self.failed_tasks and self.require_all_tasks:
            failed = ", ".join(str(task) for task in sorted(self.failed_tasks))
            reason = (
                f"{len(self.failed_tasks)} of {len(self.task_indices)} tasks failed "
                f"(tasks {failed}); solver postprocess not started"
            )
            self._write_status("failed", reason=reason)
            raise SystemExit(reason)
        self._write_status("failed" if self.failed_tasks else "complete")
        print("[scheduler] all tasks done", flush=True)


def main() -> None:
    args = _parse_args()
    if args.record_failure:
        record_step_failure(
            args.status,
            job_file=args.job,
            n_tasks=args.tasks,
            step=args.step,
            log_file=args.log,
            return_code=args.return_code,
            not_before=args.not_before,
        )
        return
    if args.validate_sizing is not None:
        path, expected_tasks = args.validate_sizing
        validate_sizing_checkpoint(path, int(expected_tasks))
        return
    with open(args.config) as file:
        config = json.load(file)
    AdaptiveScheduler(
        config,
        job_file=args.job,
        output=args.output,
        status=args.status,
        rank_binding=args.rank_binding,
    ).run()


if __name__ == "__main__":
    main()
