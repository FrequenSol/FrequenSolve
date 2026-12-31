"""Warnings the solver reports while it runs a job.

The solver records each warning in a ``warnings.json`` file (one per MPI rank
that warned, ``warnings_R00001.json`` and so on for ranks above zero) in the
run directory of every task and operation under ``results/_fs_run``.  When a
run finishes, sites collect these files and the run handle emits each
distinct message once as a :class:`SolverWarning`, with how often and where
the solver reported it.

The minimum display level is set by ``FS_WARNING_LEVEL`` (info, warning or
severe). It defaults to warning. Diagnostic entries stay in the native log
and never enter the SDK warning stream or run results.
"""

from __future__ import annotations

import json
import os
import re
import sys
import warnings
from datetime import datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

__all__ = [
    "SolverWarning",
    "read_solver_warnings",
    "select_warning_files",
    "warn",
]

_RUN_DIRECTORY = r"_fs_run/(?:operations/[A-Za-z0-9_.-]+|tasks/task_[0-9]+)"
_WARNING_FILE = re.compile(_RUN_DIRECTORY + r"/warnings(?:_R[0-9]+)?\.json")
_RESULT_FILE = re.compile(_RUN_DIRECTORY + r"/result\.json")
_TASK_SOURCE = re.compile(r"task ([0-9]+)")
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
_DISPLAY_LEVELS = {"info": 1, "warning": 2, "severe": 3}
# Older solvers logged these internal details as ordinary warnings or info.
_LEGACY_DIAGNOSTICS = frozenset(
    {"FS_MATERIAL_PHYSICS_SUPERSET", "FS_GPU_GEMM_BATCHING"}
)


def _level(value: object, code: str = "") -> str:
    level = str(value).strip().lower()
    if level == "diagnostic" or (code in _LEGACY_DIAGNOSTICS and level != "severe"):
        return "diagnostic"
    return level if level in _DISPLAY_LEVELS else "warning"


class SolverWarning(UserWarning):
    """A warning the solver reported while running a job.

    Each distinct solver message is emitted once when a run finishes, for
    example::

        Property above soft_max: rho 2000 g/cc > 25 g/cc in layer: sediment (8 times in tasks 1-8)

    Silence or escalate them like any other warning category::

        warnings.filterwarnings("ignore", category=fs.SolverWarning)
        warnings.filterwarnings("error", category=fs.SolverWarning)

    The same objects are available afterwards from
    :attr:`RunResult.solver_warnings
    <frequensolve.orchestrator.sites.base.RunResult.solver_warnings>`, including
    warnings below the display threshold. Diagnostic records stay in the
    solver's per-rank JSON files.

    Args:
        message: Warning text written by the solver.
        code: Solver diagnostic code, such as ``"FS_WARNING"``.
        severity: Diagnostic (log only), info, warning or severe.
        count: How many times the solver reported the message in the run.
        sources: Where the solver reported it: operation names such as
            ``"init"`` and task labels such as ``"task 3"``.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        severity: str = "warning",
        count: int = 1,
        sources: Sequence[str] = (),
    ) -> None:
        self.message = message
        self.code = code
        self.severity = _level(severity, code)
        self.count = count
        self.sources = tuple(sources)
        where = _describe_sources(self.sources)
        if count > 1:
            where = f"{count} times in {where}" if where else f"{count} times"
        elif where:
            where = f"in {where}"
        if self.severity != "warning":
            message = f"{self.severity.capitalize()}: {message}"
        super().__init__(f"{message} ({where})" if where else message)

    def __reduce__(self) -> Tuple[Any, Tuple[()]]:
        return (
            partial(
                type(self),
                self.message,
                code=self.code,
                severity=self.severity,
                count=self.count,
                sources=self.sources,
            ),
            (),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SolverWarning):
            return NotImplemented
        return (self.message, self.code, self.severity, self.count, self.sources) == (
            other.message,
            other.code,
            other.severity,
            other.count,
            other.sources,
        )

    def __hash__(self) -> int:
        return hash((self.message, self.code, self.severity, self.count, self.sources))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.message!r}, code={self.code!r}, "
            f"severity={self.severity!r}, count={self.count!r}, sources={self.sources!r})"
        )


def select_warning_files(relative_paths: Iterable[str]) -> List[str]:
    """Pick the files :func:`read_solver_warnings` needs from a remote listing.

    Args:
        relative_paths: Result-relative POSIX paths that exist remotely, such
            as a listing of the files in ``_fs_run/operations/*/`` and
            ``_fs_run/tasks/*/``.

    Returns:
        Every warning file, plus the ``result.json`` beside each one when it
        exists, sorted. Empty when the run recorded no warnings.
    """

    paths = {str(path).strip() for path in relative_paths}
    warning_files = {path for path in paths if _WARNING_FILE.fullmatch(path)}
    directories = {str(PurePosixPath(path).parent) for path in warning_files}
    results = {
        path
        for path in paths
        if _RESULT_FILE.fullmatch(path)
        and str(PurePosixPath(path).parent) in directories
    }
    return sorted(warning_files | results)


def read_solver_warnings(
    result_path: Union[str, Path],
) -> Tuple[SolverWarning, ...]:
    """Read the warnings recorded in a result directory, one per distinct message.

    Operations are read before tasks, and tasks in number order.  An entry
    older than the start of the run recorded in the same directory's
    ``result.json`` was left there by an earlier attempt and is ignored.

    Args:
        result_path: Job result directory, the parent of ``_fs_run``.

    Returns:
        One :class:`SolverWarning` per distinct ``(code, message)``, in order
        of first appearance.
    """

    found: Dict[Tuple[str, str], Tuple[int, List[str], str]] = {}
    for directory, source in _run_directories(Path(result_path) / "_fs_run"):
        started = _run_start(directory)
        for path in sorted(directory.glob("warnings*.json")):
            for code, message, stamp, severity in _entries(path):
                # Exclude log-only details before counting messages across ranks.
                if severity == "diagnostic":
                    continue
                if started is not None and stamp is not None and stamp < started:
                    continue
                count, sources, previous = found.get((code, message), (0, [], severity))
                if source not in sources:
                    sources.append(source)
                # Identical diagnostics on several ranks surface once at the highest level.
                highest = max(previous, severity, key=_DISPLAY_LEVELS.__getitem__)
                found[(code, message)] = (count + 1, sources, highest)
    return tuple(
        SolverWarning(
            message, code=code, severity=severity, count=count, sources=sources
        )
        for (code, message), (count, sources, severity) in found.items()
    )


def warn(solver_warnings: Iterable[SolverWarning]) -> None:
    """Emit solver warnings at the first caller outside FrequenSolve.

    The minimum display level follows the native solver's FS_WARNING_LEVEL.
    """

    level = os.getenv("FS_WARNING_LEVEL", "").strip().lower()
    threshold = _DISPLAY_LEVELS.get(level, _DISPLAY_LEVELS["warning"])
    stacklevel = _external_stacklevel()
    for warning in solver_warnings:
        if _DISPLAY_LEVELS.get(warning.severity, 0) >= threshold:
            warnings.warn(warning, stacklevel=stacklevel)


def _run_directories(run_root: Path) -> Iterator[Tuple[Path, str]]:
    operations = run_root / "operations"
    if operations.is_dir():
        for directory in sorted(operations.iterdir()):
            if directory.is_dir():
                yield directory, directory.name
    tasks = run_root / "tasks"
    if tasks.is_dir():
        numbered = []
        for directory in tasks.glob("task_*"):
            suffix = directory.name.removeprefix("task_")
            if directory.is_dir() and suffix.isdigit():
                numbered.append((int(suffix), directory))
        for task, directory in sorted(numbered):
            yield directory, f"task {task}"


def _run_start(directory: Path) -> Optional[datetime]:
    payload = _read_json(directory / "result.json")
    timestamps = payload.get("timestamps") if payload else None
    if not isinstance(timestamps, dict):
        return None
    return _timestamp(timestamps.get("start"))


def _entries(path: Path) -> Iterator[Tuple[str, str, Optional[datetime], str]]:
    payload = _read_json(path)
    entries = payload.get("warnings") if payload else None
    if not isinstance(entries, list):
        return
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        message = str(entry.get("message") or "").strip()
        if message:
            code = str(entry.get("code") or "")
            severity = _level(entry.get("severity"), code)
            yield code, message, _timestamp(entry.get("timestamp")), severity


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _timestamp(value: Any) -> Optional[datetime]:
    try:
        return datetime.strptime(str(value), _TIMESTAMP_FORMAT)
    except ValueError:
        return None


def _describe_sources(sources: Sequence[str]) -> str:
    """Join sources, folding consecutive tasks into ranges such as ``tasks 1-8``."""

    names: List[str] = []
    tasks: List[int] = []
    for source in sources:
        match = _TASK_SOURCE.fullmatch(source)
        if match:
            tasks.append(int(match.group(1)))
        else:
            names.append(source)
    if tasks:
        tasks.sort()
        ranges: List[str] = []
        start = previous = tasks[0]
        for task in [*tasks[1:], None]:
            if task is not None and task == previous + 1:
                previous = task
                continue
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            if task is not None:
                start = previous = task
        label = "task" if len(tasks) == 1 else "tasks"
        names.append(f"{label} {', '.join(ranges)}")
    return ", ".join(names)


def _external_stacklevel() -> int:
    """Return the ``stacklevel`` of the first frame outside this package.

    The level is relative to the function that calls :func:`warnings.warn`,
    so the warning points at the user's ``wait()`` or ``run()`` line.
    """

    frame = sys._getframe(2)
    level = 2
    while frame.f_back is not None and _is_package_frame(frame.f_globals):
        frame = frame.f_back
        level += 1
    return level


def _is_package_frame(module_globals: Dict[str, Any]) -> bool:
    name = str(module_globals.get("__name__", ""))
    return name == "frequensolve" or name.startswith("frequensolve.")
