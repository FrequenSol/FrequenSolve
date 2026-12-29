"""Shared run-handle and site abstractions for local, cloud, and HPC execution."""

import asyncio
import builtins
import html
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import (
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Dict,
    Generator,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Union,
    cast,
)

from frequensolve.simulation.jobs.run_state import SkipPolicy
from frequensolve.solver import (
    BOREHOLE_MATERIAL_SECTORS,
    BOREHOLE_RADIAL_CRACKS,
    UNIT_TAGGED_QUANTITIES,
    SolverCapabilities,
    SolverFeatureError,
    require_angle_unit_support,
    require_control_axis_unit_support,
    require_held_control_support,
    solver_backend_selection,
)
from frequensolve.solver_warnings import SolverWarning
from frequensolve.solver_warnings import warn as warn_solver_warnings
from frequensolve.units import MISSING_UNITS_DEFAULT, writing_tagged_quantities

from .execution import ExecutionDetails

TERMINAL_STATES = {
    "completed",
    "complete",
    "failed",
    "cancelled",
    "timeout",
    "skipped",
}

SUCCESS_STATES = {
    "completed",
    "complete",
    "skipped",
}

# Terminal states reached by a run in which the solver executed.
_SOLVER_RUN_STATES = TERMINAL_STATES - {"skipped", "timeout"}

STATUS_COLORS = {
    "pending": "\033[38;5;27m",
    "running": "\033[38;5;28m",
    "complete": "\033[38;5;40m",
    "completed": "\033[38;5;40m",
    "timeout": "\033[38;5;202m",
    "failed": "\033[38;5;160m",
    "cancelled": "\033[38;5;160m",
    "canceled": "\033[38;5;160m",
    "skipped": "\033[38;5;244m",
    "unknown": "\033[38;5;244m",
}
STATUS_PREFIX_COLOR = "\033[38;5;244m"
STATUS_RESET = "\033[0m"


def _pack_enabled(job: Any, requested: bool) -> bool:
    """Schedule solver reductions independently of optional trace packaging."""
    if getattr(type(job), "requires_pack", None) is not None and job.requires_pack:
        if not requested:
            raise ValueError("This job requires the solver pack operation")
        return True
    return requested and bool(getattr(job, "supports_trace_packing", True))


class _TraceFetchingSite(Protocol):
    """Optional receiver-trace capability implemented by concrete sites."""

    def fetch_traces(self, job: Any, upscale: int = 1) -> Any: ...


class _ImageFetchingSite(Protocol):
    """Optional imaging capability implemented by concrete sites."""

    def fetch_image(self, job: Any) -> Any: ...


POSTPROCESS_ARTIFACT_ROLES: tuple[str, ...] = (
    "image",
    "gradient",
    "objective",
    "focus_objective",
    "state",
    "objective_vector",
    "extension",
)
"""Catalog roles a postprocessed imaging job can publish; remote sites fetch them all."""


__all__ = [
    "POSTPROCESS_ARTIFACT_ROLES",
    "BaseSite",
    "JobStatus",
    "RunFailedError",
    "RunHandle",
    "RunResult",
    "SubmitPlan",
    "_check_if_notebook",
]


def _merge_task_status_with_plan(
    payload: Mapping[str, Any],
    task_plan: Optional[Mapping[str, Any]],
    *,
    job: Any = None,
) -> Dict[str, Any]:
    """Fold already-current task-plan rows into submitted-task status counts."""

    out = dict(payload)
    if not isinstance(task_plan, Mapping) or out.get("includes_current_tasks"):
        return out

    current_tasks = _task_plan_current_tasks(task_plan)
    if not current_tasks:
        return out

    submitted_total = _int_count(out.get("total"))
    job_total = _int_count(getattr(job, "n_tasks", None))
    if job_total and submitted_total >= job_total:
        return out

    succeeded = _int_count(out.get("successful", out.get("succeeded")))
    failed = _int_count(out.get("failed"))
    running = _int_count(out.get("running"))
    pending = _int_count(out.get("pending"))
    current_count = len(current_tasks)
    total = job_total or submitted_total + current_count
    missing = max(0, total - (submitted_total + current_count))

    out["successful"] = succeeded + current_count
    out["succeeded"] = out["successful"]
    out["failed"] = failed
    out["running"] = running
    out["pending"] = pending + missing
    out["total"] = total
    out["current"] = current_count
    out["submitted_total"] = submitted_total
    out["includes_current_tasks"] = True
    return out


def _task_plan_current_tasks(task_plan: Mapping[str, Any]) -> set[int]:
    current = set()
    for value in task_plan.get("current_tasks", []) or []:
        try:
            current.add(int(value))
        except (TypeError, ValueError):
            continue
    for record in task_plan.get("reused_tasks", []) or []:
        if not isinstance(record, Mapping):
            continue
        task = record.get("task")
        if task is None and "task_id" in record:
            try:
                task = int(record["task_id"]) + 1
            except (TypeError, ValueError):
                task = None
        if task is None:
            continue
        try:
            current.add(int(task))
        except (TypeError, ValueError):
            continue
    return current


def _int_count(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _task_numbers(values: Iterable[Any], total: int) -> tuple[int, ...]:
    tasks = []
    for value in values:
        try:
            task = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= task <= total:
            tasks.append(task)
    return tuple(sorted(set(tasks)))


def _wait_for_path(
    path: Union[str, Path], timeout: float = 5.0, poll_interval: float = 0.2
) -> bool:
    """Wait for the given path to exist."""
    waited = 0.0
    path = Path(path)
    while not path.exists() and waited < timeout:
        time.sleep(poll_interval)
        waited += poll_interval
    return path.exists()


def _result_relative_paths(relative_paths: Iterable[Any]) -> List[PurePosixPath]:
    """Validate file paths that must stay inside a job result directory."""

    if isinstance(relative_paths, (str, bytes, os.PathLike)):
        raise TypeError("relative_paths must be an iterable of paths, not one path")
    validated = []
    for value in relative_paths:
        text = os.fspath(value)
        if not isinstance(text, str):
            raise TypeError("result file paths must be text")
        path = PurePosixPath(text)
        if (
            any(character in text for character in ("\0", "\n", "\r", "\\"))
            or path.is_absolute()
            or ".." in path.parts
            or not path.parts
            or (len(text) > 1 and text[1] == ":" and text[0].isalpha())
        ):
            raise ValueError(
                f"Result file path {text!r} must be a relative '/'-separated "
                "path inside the job result directory"
            )
        validated.append(path)
    return validated


def _remove_emptied_directories(root: Path, relative_paths: Iterable[Any]) -> None:
    """Remove the directories below ``root`` that removing ``relative_paths`` emptied.

    The parents of every validated path are tried deepest first with
    ``rmdir``; non-empty directories, symbolic links, ``root`` itself and
    directories resolving outside ``root`` are kept.
    """

    resolved = root.resolve()
    parents = {
        parent
        for path in _result_relative_paths(relative_paths)
        for parent in path.parents
        if parent.parts
    }
    for parent in sorted(parents, key=lambda item: len(item.parts), reverse=True):
        directory = root.joinpath(*parent.parts)
        if directory.is_symlink() or resolved not in directory.resolve().parents:
            continue
        try:
            directory.rmdir()
        except OSError:
            pass  # not empty (or already gone)


def _background_layout(value: Any) -> str:
    """Validate a background checkpoint layout (``"rank"`` or ``"shared"``)."""

    if value not in ("rank", "shared"):
        raise ValueError(f"background_layout must be 'rank' or 'shared', not {value!r}")
    return str(value)


def _check_if_notebook() -> bool:
    """Check if we're running in a Jupyter notebook."""
    get_ipython = getattr(builtins, "get_ipython", None)
    if not callable(get_ipython):
        return False
    return get_ipython().__class__.__name__ == "ZMQInteractiveShell"


def _ansi_colors_enabled(stream: Any = None) -> bool:
    """Return whether status text printed to ``stream`` may use ANSI colours.

    Colours are written only to an interactive terminal: never in Jupyter
    (whose cells would show the raw escape codes), to pipes or files, or when
    the ``NO_COLOR`` environment variable is set.
    """

    if os.environ.get("NO_COLOR") or _check_if_notebook():
        return False
    stream = sys.stdout if stream is None else stream
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(callable(isatty) and isatty())
    except (OSError, ValueError):
        return False


@dataclass
class JobStatus:
    """Status and result information for a command execution.

    This class tracks both immediate execution results (return code, output)
    and ongoing job status information for batch/queued jobs.

    Attributes:
        state: Current lifecycle state, such as ``"pending"``, ``"running"``,
            ``"completed"``, ``"failed"``, or ``"unknown"``.
        return_code: Exit code from the command. ``0`` typically indicates
            success.
        stdout: Standard output captured from the command.
        stderr: Standard error output captured from the command.
        job_id: Identifier for batch or queued jobs.
        start_time: Timestamp when the job started, when the site reports it.
    """

    #: Current lifecycle state for the run.
    state: str = "unknown"
    return_code: int = -1
    stdout: str = ""
    stderr: str = ""
    job_id: Optional[str] = None
    hostname: Optional[str] = None
    message: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    progress: Optional[float] = None
    start_time: Optional[Union[float, datetime]] = None
    end_time: Optional[Union[float, datetime]] = None

    @property
    def is_queued(self) -> bool:
        """Return whether the run is waiting to start."""

        return self.state == "pending"

    @property
    def is_running(self) -> bool:
        """Return whether the run is currently executing."""

        return self.state == "running"

    @property
    def is_complete(self) -> bool:
        """Return whether the run has reached a terminal state."""

        return self.state in TERMINAL_STATES

    @property
    def is_successful(self) -> bool:
        """Return whether the terminal state and return code indicate success."""

        return self.state in SUCCESS_STATES and self.return_code in {0, -1}


@dataclass(frozen=True)
class SubmitPlan:
    """Read-only preview of the frequency tasks a submit call would run.

    Args:
        job: Job being inspected.
        site: Site used to build the preview.
        total_tasks: Total number of frequency tasks in the job.
        pending_tasks: One-based tasks that would be submitted.
        current_tasks: One-based tasks already current locally.
        reused_tasks: One-based tasks whose prior outputs can be reused.
        accepted_tasks: One-based tasks accepted by compatibility policy.
        accepted_failed_tasks: One-based failed tasks accepted by policy.
        failed_existing_tasks: One-based tasks with traces that exist but are
            marked failed and would rerun.
        skip_policy: Policy used to classify existing outputs.
        force: Whether reusable/current outputs are being ignored.
    """

    job: Any
    site: Optional["BaseSite"]
    total_tasks: int
    pending_tasks: tuple[int, ...]
    current_tasks: tuple[int, ...]
    reused_tasks: tuple[int, ...] = ()
    accepted_tasks: tuple[int, ...] = ()
    accepted_failed_tasks: tuple[int, ...] = ()
    failed_existing_tasks: tuple[int, ...] = ()
    skip_policy: Any = None
    force: bool = False

    @property
    def n_tasks_to_run(self) -> int:
        """Return the number of tasks that would run."""

        return len(self.pending_tasks)

    @property
    def n_current_tasks(self) -> int:
        """Return the number of tasks already current."""

        return len(self.current_tasks)

    @property
    def n_tasks_to_skip(self) -> int:
        """Return the number of tasks that would be skipped as current."""

        return len(self.skipped_tasks)

    @property
    def n_reused_tasks(self) -> int:
        """Return the number of tasks reusable from earlier outputs."""

        return len(self.reused_tasks)

    @property
    def n_accepted_tasks(self) -> int:
        """Return the number of tasks skipped by compatibility policy."""

        return len(self.accepted_tasks)

    @property
    def n_accepted_failed_tasks(self) -> int:
        """Return the number of failed tasks accepted by policy."""

        return len(self.accepted_failed_tasks)

    @property
    def n_failed_existing_tasks(self) -> int:
        """Return the number of existing trace outputs marked failed."""

        return len(self.failed_existing_tasks)

    @property
    def skipped_tasks(self) -> tuple[int, ...]:
        """Return one-based tasks that would be skipped."""

        return tuple(
            sorted(
                {
                    *self.current_tasks,
                    *self.reused_tasks,
                    *self.accepted_tasks,
                    *self.accepted_failed_tasks,
                }
            )
        )

    @property
    def pending_indices(self) -> tuple[int, ...]:
        """Return zero-based solver task indices that would be submitted."""

        return tuple(task - 1 for task in self.pending_tasks)

    @property
    def pending_frequencies(self) -> tuple[Any, ...]:
        """Return frequencies for the tasks that would be submitted."""

        f_list = list(getattr(self.job, "f_list", []) or [])
        frequencies = []
        for task in self.pending_tasks:
            try:
                frequencies.append(f_list[task - 1])
            except IndexError:
                continue
        return tuple(frequencies)

    @property
    def all_current(self) -> bool:
        """Return whether no frequency tasks need to run."""

        return self.n_tasks_to_run == 0

    def to_dict(self) -> Dict[str, Any]:
        """Return a dictionary representation of the plan."""

        return {
            "job": getattr(self.job, "name", None),
            "site": self.site.__class__.__name__ if self.site is not None else None,
            "total_tasks": self.total_tasks,
            "n_tasks_to_run": self.n_tasks_to_run,
            "n_tasks_to_skip": self.n_tasks_to_skip,
            "pending_tasks": list(self.pending_tasks),
            "pending_indices": list(self.pending_indices),
            "pending_frequencies": list(self.pending_frequencies),
            "skipped_tasks": list(self.skipped_tasks),
            "current_tasks": list(self.current_tasks),
            "reused_tasks": list(self.reused_tasks),
            "accepted_tasks": list(self.accepted_tasks),
            "accepted_failed_tasks": list(self.accepted_failed_tasks),
            "failed_existing_tasks": list(self.failed_existing_tasks),
            "skip_policy": getattr(self.skip_policy, "mode", self.skip_policy),
            "force": self.force,
        }

    def _task_ranges(self, tasks: Iterable[int]) -> str:
        values = sorted({int(task) for task in tasks})
        if not values:
            return "-"
        ranges = []
        start = previous = values[0]
        for value in values[1:]:
            if value == previous + 1:
                previous = value
                continue
            ranges.append((start, previous))
            start = previous = value
        ranges.append((start, previous))
        return ", ".join(
            str(start) if start == end else f"{start}-{end}" for start, end in ranges
        )

    def summary(self) -> str:
        """Return a concise human-readable plan summary."""

        name = getattr(self.job, "name", "job")
        message = (
            f"{name}: {self.n_tasks_to_run} / {self.total_tasks} "
            "frequency tasks would run"
        )
        if self.force:
            message += " (skip=False; current outputs ignored)"
        else:
            categories = []
            if self.n_current_tasks:
                categories.append(f"{self.n_current_tasks} current")
            if self.n_reused_tasks:
                categories.append(f"{self.n_reused_tasks} reusable")
            if self.n_accepted_tasks:
                categories.append(f"{self.n_accepted_tasks} compatible")
            if self.n_accepted_failed_tasks:
                categories.append(f"{self.n_accepted_failed_tasks} accepted failed")
            category_text = ", ".join(categories) if categories else "0 current"
            message += f"; {self.n_tasks_to_skip} would skip ({category_text})"
        if self.pending_tasks:
            message += f"\nPending tasks: {self._task_ranges(self.pending_tasks)}"
        if self.skipped_tasks:
            message += f"\nSkipped tasks: {self._task_ranges(self.skipped_tasks)}"
        if self.reused_tasks:
            message += f"\nReusable tasks: {self._task_ranges(self.reused_tasks)}"
        if self.accepted_tasks:
            message += (
                "\nCompatible tasks accepted by policy: "
                f"{self._task_ranges(self.accepted_tasks)}"
            )
        if self.accepted_failed_tasks:
            message += (
                "\nFailed tasks accepted by policy: "
                f"{self._task_ranges(self.accepted_failed_tasks)}"
            )
        if self.failed_existing_tasks:
            message += (
                "\nExisting traces marked failed; would rerun: "
                f"{self._task_ranges(self.failed_existing_tasks)}"
            )
        return message

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        name = html.escape(str(getattr(self.job, "name", "job")))
        site = (
            html.escape(self.site.__class__.__name__) if self.site is not None else "-"
        )
        pending = html.escape(self._task_ranges(self.pending_tasks))
        current = html.escape(self._task_ranges(self.current_tasks))
        reused = html.escape(self._task_ranges(self.reused_tasks))
        accepted = html.escape(self._task_ranges(self.accepted_tasks))
        accepted_failed = html.escape(self._task_ranges(self.accepted_failed_tasks))
        failed_existing = html.escape(self._task_ranges(self.failed_existing_tasks))
        skip_policy = html.escape(str(getattr(self.skip_policy, "mode", "-") or "-"))
        force = "yes" if self.force else "no"
        rows = [
            ("Job", name),
            ("Site", site),
            ("Skip policy", skip_policy),
            ("Tasks that would run", f"{self.n_tasks_to_run} / {self.total_tasks}"),
            ("Tasks that would skip", f"{self.n_tasks_to_skip} / {self.total_tasks}"),
            ("Pending tasks", pending),
            ("Current tasks", current),
            ("Reusable tasks", reused),
            ("Compatible tasks", accepted),
            ("Accepted failed tasks", accepted_failed),
            ("Existing failed traces", failed_existing),
            ("Force", force),
        ]
        body = "".join(
            "<tr>"
            f"<th style='text-align:left;padding:2px 10px 2px 0'>{label}</th>"
            f"<td style='text-align:left;padding:2px 0'>{value}</td>"
            "</tr>"
            for label, value in rows
        )
        return f"<table>{body}</table>"


@dataclass
class RunResult:
    """Final result returned by a completed run handle.

    Args:
        job: Job object associated with the run.
        status: Final job status.
        site: Site that submitted or attached to the run.
        artifacts: Optional site-specific artifact bundle.
        trace_manifest: Optional resolved trace manifest.
        logs_path: Optional path to run logs.
        run_metadata: Optional persisted run metadata.
        execution: Optional execution details reported by the site.
        solver_warnings: Warnings the solver reported during the run, one
            :class:`~frequensolve.solver_warnings.SolverWarning` per distinct
            message. Empty for skipped and timed-out runs.
    """

    job: Any
    status: JobStatus
    site: Optional["BaseSite"] = None
    artifacts: Any = None
    trace_manifest: Any = None
    logs_path: Optional[Path] = None
    run_metadata: Any = None
    execution: Optional[ExecutionDetails] = None
    solver_warnings: tuple[SolverWarning, ...] = ()
    _logs_fn: Optional[Callable[..., Any]] = field(default=None, repr=False)

    @property
    def result_path(self) -> Optional[Path]:
        """Return the job's local result directory, as ``job.result_path``."""

        return getattr(self.job, "result_path", None)

    @property
    def successful(self) -> bool:
        """Return whether the run completed successfully."""

        return self.status.is_successful

    @property
    def device(self) -> Optional[str]:
        """Return the device the solver ran on: ``"gpu"``, ``"cpu"`` or ``None``.

        Read from the committed solver results (see ``RunMetadata.device``);
        ``None`` when the site returned no local run metadata.
        """

        return getattr(self.run_metadata, "device", None)

    @property
    def device_reasons(self) -> Dict[str, str]:
        """Return why the solver kept automatic solves on the CPU, by solve.

        See ``RunMetadata.device_reasons``; empty without local run metadata.
        """

        return dict(getattr(self.run_metadata, "device_reasons", None) or {})

    def raise_for_status(self) -> None:
        """Raise ``RunFailedError`` if the run did not succeed."""

        if not self.successful:
            raise RunFailedError(self)

    def traces(self, upscale: int = 1) -> Any:
        """Open receiver trace outputs for this run.

        Args:
            upscale: Optional time/frequency upscaling factor for trace reads.

        Returns:
            ``TraceDataset`` for local results or the site's fetched trace
            dataset for remote results.
        """

        self.raise_for_status()
        if self.site is not None:
            site = cast(_TraceFetchingSite, self.site)
            return site.fetch_traces(self.job, upscale=upscale)
        if getattr(self.job, "workflow", None) == "transient":
            return self.job.traces.open(upscale)
        from frequensolve.seismic.traces import TraceDataset

        return TraceDataset.from_job(self.job, upscale=upscale)

    def wavefields(self, upscale: int = 1) -> Any:
        """Open wavefield outputs for this run.

        Args:
            upscale: Optional upscaling factor used by trace readers.

        Returns:
            Wavefield trace dataset from the site or job artifact handle.
        """

        self.raise_for_status()
        if self.site is not None:
            return self.site.fetch_wavefields(self.job, upscale=upscale)
        return self.job.wavefields.open(upscale=upscale)

    def images(self) -> Any:
        """Open imaging outputs for this run."""

        self.raise_for_status()
        if hasattr(type(self.job), "_run_workflow"):
            return self.job.images.open()
        if self.site is not None:
            site = cast(_ImageFetchingSite, self.site)
            return site.fetch_image(self.job)
        return self.job.load_images()

    def eikonal(self) -> Any:
        """Open authoritative Eikonal first-arrival results for this run."""

        self.raise_for_status()
        if getattr(self.job, "workflow", None) != "eikonal":
            raise TypeError("eikonal() requires an EikonalJob")
        if self.site is not None and hasattr(self.site, "fetch_outputs"):
            self.site.fetch_outputs(self.job)
        return self.job.results

    @property
    def dofs(self) -> Optional[int]:
        """Return the run's problem size in unknowns (DOFs), or ``None``.

        The solver's total degrees of freedom on the finest (adapted) mesh.
        Frequency tasks adapt their own meshes; this is the largest of them,
        and ``job.task_dofs()`` (or the ``dofs`` column of
        ``job.frequency_status()`` and ``job.task_timings()``) gives each
        task's count. ``None`` when no committed task result is available
        locally.

        Example::

            result = site.submit(job).wait()
            print(f"{result.dofs:,} unknowns")
        """

        task_dofs = getattr(self.job, "task_dofs", None)
        if not callable(task_dofs):
            return None
        try:
            sizes = task_dofs()
        except (OSError, ValueError):
            return None
        return max(sizes.values()) if sizes else None

    def output_file(
        self,
        base: Optional[Union[str, Path]] = None,
        *,
        kind: Optional[str] = None,
        suffix: Optional[Union[str, tuple[str, ...]]] = None,
        fetch_missing: bool = True,
    ) -> Path:
        """Return the unique local file for an output request.

        For example, ``result.output_file("wavefield")`` returns the path for
        a single snapshot. Use ``suffix=".pvd"`` to select the index of a
        transient series, or :meth:`output_files` for all its members.

        Args:
            base: Request name or filename stem. Omit for a unique match by
                kind or suffix.
            kind: Optional artifact kind.
            suffix: Optional filename suffix or suffixes.
            fetch_missing: Ask the site to retrieve missing files if supported.

        Raises:
            FileNotFoundError: No matching file is available locally after retrieval.
            ValueError: Multiple outputs match, even if only one is local.
        """
        from frequensolve.simulation.jobs.artifacts import _unique_output_file

        self.raise_for_status()
        files = self.output_files(
            base=base, kind=kind, suffix=suffix, fetch_missing=False
        )
        try:
            return _unique_output_file(files, base)
        except FileNotFoundError:
            if not fetch_missing or not self._fetch_output_files(kind, suffix):
                raise
        files = self.output_files(
            base=base, kind=kind, suffix=suffix, fetch_missing=False
        )
        return _unique_output_file(files, base)

    def output_files(
        self,
        *,
        kind: Optional[str] = None,
        suffix: Optional[Union[str, tuple[str, ...]]] = None,
        base: Optional[Union[str, Path]] = None,
        existing: bool = False,
        fetch_missing: bool = True,
    ) -> list[Path]:
        """Return output files reported by the completed run.

        Args:
            kind: Optional artifact kind filter.
            suffix: Optional filename suffix or suffixes to include.
            base: Optional output request name or filename stem to filter,
                such as ``"pressure"`` for ``pressure_00000.vtu``.
            existing: If ``True``, return only files that currently exist.
            fetch_missing: If ``True`` and this run is remote-backed, ask the
                site to fetch filesystem outputs when no matching files are
                already available locally.

        Returns:
            List of matching output paths.
        """

        metadata = self.run_metadata or getattr(self.job, "run_metadata", None)
        files = (
            metadata.output_files(
                kind=kind,
                suffix=suffix,
                base=base,
                existing=existing,
            )
            if metadata is not None
            else []
        )
        if files or not fetch_missing or not self._fetch_output_files(kind, suffix):
            return files
        return self.run_metadata.output_files(
            kind=kind, suffix=suffix, base=base, existing=existing
        )

    def _fetch_output_files(
        self, kind: Optional[str], suffix: Optional[Union[str, tuple[str, ...]]]
    ) -> bool:
        """Fetch site outputs and refresh the inventory used by both lookups."""
        fetch = getattr(self.site, "fetch_output_files", None)
        if not callable(fetch):
            return False
        fetch(self.job, kind=kind, suffix=suffix)
        metadata = getattr(self.job, "run_metadata", None) or self.run_metadata
        if metadata is None:
            result_path = getattr(self.job, "_result_path", None)
            if result_path is None:
                return False
            from frequensolve.simulation.jobs.artifacts import RunMetadata

            metadata = RunMetadata(result_path=Path(result_path))
        self.run_metadata = metadata
        return True

    def logs(self, **kwargs: Any) -> Any:
        """Return or fetch run logs.

        Args:
            **kwargs: Site-specific log selection options such as ``task`` or
                ``frequency``.

        Returns:
            Path to logs, fetched log mapping, or ``None`` when unavailable.
        """

        if not kwargs and self.logs_path is not None:
            local_logs = Path(self.logs_path)
            if local_logs.is_file() or (
                local_logs.is_dir() and next(local_logs.iterdir(), None) is not None
            ):
                return self.logs_path
        if self._logs_fn is not None:
            fetched = self._logs_fn(**kwargs)
        elif self.site is not None:
            fetched = self.site.fetch_logs(self.job, **kwargs)
        elif hasattr(self.job, "_stdout_path"):
            return self.job._stdout_path
        else:
            return None
        if not kwargs and isinstance(fetched, (str, Path)):
            self.logs_path = Path(fetched)
        return fetched


def _writes_receiver_traces(job: Any) -> bool:
    """Return whether a job requests receiver traces (any receiver group)."""

    try:
        outputs = getattr(job, "trace_outputs", None)
    except Exception:
        # The manifest read reports any configuration error itself.
        return True
    return outputs is None or bool(getattr(outputs, "groups", True))


class RunFailedError(RuntimeError):
    """Raised when a run reaches an unsuccessful terminal status."""

    def __init__(self, result: RunResult):
        """Create an error that keeps the failed run result attached."""

        self.result = result
        super().__init__(self._message(result))

    @staticmethod
    def _message(result: RunResult) -> str:
        job_name = getattr(result.job, "name", "<unknown>")
        status = result.status
        parts = [
            f"FrequenSolve run failed: job={job_name}",
            f"state={status.state}",
        ]
        if status.job_id:
            parts.append(f"job_id={status.job_id}")
        if status.message:
            parts.append(status.message)
        parts.append("The failed RunResult is attached to this exception.")
        return "; ".join(parts)


@dataclass
class RunHandle:
    """Awaitable handle for a submitted or skipped run.

    Args:
        site: Site that owns the run.
        job: Submitted job object.
        id: Site-specific run id.
        mode: Submission mode such as ``"batch"``, ``"local"``, or
            ``"skipped"``.
        poll_interval: Default polling interval in seconds.
        check: Whether ``wait()`` and ``wait_async()`` raise when this run
            reaches an unsuccessful terminal status and the caller does not
            pass an explicit ``check`` value.
        backend: Site-specific run metadata.
    """

    site: "BaseSite"
    job: Any
    id: Optional[str] = None
    mode: str = "unknown"
    poll_interval: float = 5.0
    check: bool = True
    backend: Dict[str, Any] = field(default_factory=dict)
    _logs_fn: Optional[Callable[..., Any]] = field(default=None, repr=False)
    _status_fn: Optional[Callable[["RunHandle"], JobStatus]] = None
    _wait_fn: Optional[
        Callable[["RunHandle", Optional[float], Optional[float]], RunResult]
    ] = None
    _wait_async_fn: Optional[
        Callable[["RunHandle", Optional[float], Optional[float]], Awaitable[RunResult]]
    ] = None
    _finalize_fn: Optional[Callable[["RunHandle", JobStatus], RunResult]] = None
    _timeout_fn: Optional[Callable[["RunHandle", JobStatus], RunResult]] = None
    _generic_wait: bool = True
    _cancel_fn: Optional[Callable[["RunHandle"], None]] = None
    _pending_fetch_fn: Optional[Callable[["RunHandle"], Any]] = None
    _result: Optional[RunResult] = None
    _last_status: JobStatus = field(default_factory=JobStatus)
    # Whether this run's status has been shown to the user. A notebook skip is
    # rendered by the first wait(), like any other run.
    _displayed: bool = field(default=False, repr=False)

    @property
    def execution(self) -> ExecutionDetails:
        """Return normalized execution details reported by the site."""
        return ExecutionDetails.from_mapping(self.backend)

    @classmethod
    def skipped(
        cls, site: "BaseSite", job: Any, message: str = "Run is current"
    ) -> "RunHandle":
        """Create a completed handle for a run skipped as already current.

        Args:
            site: Site that would have submitted the job.
            job: Job object associated with the skipped run.
            message: Human-readable reason the run was skipped.

        Returns:
            ``RunHandle`` whose result is already available.
        """

        status = JobStatus(
            state="skipped",
            return_code=0,
            job_id=getattr(job, "_job_id", None),
            message=message,
            end_time=datetime.now(),
        )
        handle = cls(
            site=site, job=job, id=status.job_id, mode="skipped", poll_interval=0.0
        )
        from frequensolve.orchestrator.utils.transient_progress import update_progress

        update_progress(handle, status)
        handle._last_status = status
        handle._result = handle._make_result(status)
        # Notebooks show every run in the HTML run table at wait(), whether it
        # ran or was skipped; terminals report the skip as it happens.
        if hasattr(site, "_emit_status") and not _check_if_notebook():
            site._emit_status(status)
            handle._displayed = True
        return handle

    def __await__(self) -> Generator[Any, None, RunResult]:
        return self.wait_async().__await__()

    def _make_result(self, status: JobStatus) -> RunResult:
        fetch_logs = getattr(self.site, "fetch_logs", None)
        summary = status.raw.get("task_summary", {})
        failed_tasks = (
            _int_count(summary.get("failed")) if isinstance(summary, Mapping) else 0
        )
        # A failed task may commit diagnostics without any receiver output.
        # Preserve its result even when the site's failure tolerance allows it.
        remote = (
            self.mode in {"batch", "attached"}
            or getattr(self.site, "work_dir", None) is not None
        )
        trace_manifest = (
            getattr(self.job, "trace_manifest", None)
            if status.is_successful
            and not failed_tasks
            and not remote
            and _writes_receiver_traces(self.job)
            else None
        )
        return RunResult(
            job=self.job,
            status=status,
            site=self.site,
            trace_manifest=trace_manifest,
            logs_path=(
                None
                if callable(fetch_logs)
                else getattr(self.job, "_stdout_path", None)
            ),
            run_metadata=getattr(self.job, "run_metadata", None),
            execution=ExecutionDetails.from_mapping(self.backend),
            _logs_fn=(
                partial(self._logs_fn, self) if self._logs_fn is not None else None
            ),
        )

    def status(self) -> JobStatus:
        """Poll and return the latest run status."""

        if self._result is not None:
            return self._result.status
        if self._status_fn is not None:
            self._last_status = self._status_fn(self)
            from frequensolve.orchestrator.utils.transient_progress import (
                update_progress,
            )

            update_progress(self, self._last_status)
        return self._last_status

    def _complete_from_status(self, status: JobStatus) -> RunResult:
        if self._result is not None:
            return self._result
        if self._finalize_fn is not None:
            self._result = self._finalize_fn(self, status)
        elif (finalize := self._run_record_finalizer()) is not None:
            finalize(self, status)
            self._result = self._make_result(status)
        elif self._wait_fn is not None:
            self._result = self._wait_fn(self, 0, 0)
        else:
            self._result = self._make_result(status)
        from frequensolve.orchestrator.utils.transient_progress import update_progress

        update_progress(self, self._result.status)
        self._report_solver_warnings()
        return self._result

    def _report_solver_warnings(self) -> None:
        """Attach the finished run's solver warnings to its result and emit them."""

        result = self._result
        collect = getattr(self.site, "_solver_warnings", None)
        if (
            result is None
            or result.status.state not in _SOLVER_RUN_STATES
            or not callable(collect)
        ):
            return
        try:
            result.solver_warnings = tuple(
                item for item in collect(self.job) if item.severity != "diagnostic"
            )
        except Exception as exc:
            logging.getLogger(__name__).debug(
                "Could not collect solver warnings for run %s: %s", self.id, exc
            )
            return
        warn_solver_warnings(result.solver_warnings)

    def _run_record_finalizer(
        self,
    ) -> Optional[Callable[["RunHandle", JobStatus], Any]]:
        if self.mode != "batch":
            return None
        finalize = getattr(self.site, "_finalize_run_record", None)
        return finalize if callable(finalize) else None

    def wait(
        self,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        *,
        check: Optional[bool] = None,
    ) -> RunResult:
        """Block until the run reaches a terminal state.

        Args:
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            check: Whether to raise ``RunFailedError`` for failed, cancelled,
                or timed-out runs. Defaults to the handle's submit-time
                ``check`` value.

        Returns:
            Final ``RunResult``.
        """

        effective_check = self.check if check is None else check
        if self._result is not None and (self._displayed or not self._generic_wait):
            if effective_check:
                self._result.raise_for_status()
            self._fetch_pending_outputs()
            return self._result
        if not self._generic_wait and self._wait_fn is not None:
            self._result = self._wait_fn(self, timeout, poll_interval)
            self._report_solver_warnings()
            if effective_check:
                self._result.raise_for_status()
            self._fetch_pending_outputs()
            return self._result
        from frequensolve.orchestrator.utils.progress import wait

        self._result = wait(
            self,
            timeout=timeout,
            poll_interval=poll_interval,
            check=effective_check,
        )
        return self._result

    async def wait_async(
        self,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        *,
        check: Optional[bool] = None,
    ) -> RunResult:
        """Asynchronously wait for the run to finish.

        Args:
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            check: Whether to raise ``RunFailedError`` for failed, cancelled,
                or timed-out runs. Defaults to the handle's submit-time
                ``check`` value.

        Returns:
            Final ``RunResult``.
        """

        effective_check = self.check if check is None else check
        if self._result is not None and (self._displayed or not self._generic_wait):
            if effective_check:
                self._result.raise_for_status()
            await asyncio.to_thread(self._fetch_pending_outputs)
            return self._result
        if not self._generic_wait and self._wait_async_fn is not None:
            self._result = await self._wait_async_fn(self, timeout, poll_interval)
            self._report_solver_warnings()
            if effective_check:
                self._result.raise_for_status()
            await asyncio.to_thread(self._fetch_pending_outputs)
            return self._result
        return await asyncio.to_thread(
            self.wait,
            timeout,
            poll_interval,
            check=effective_check,
        )

    def watch(
        self,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
    ) -> Iterable[JobStatus]:
        """Yield status changes until the run finishes or times out.

        Args:
            timeout: Optional maximum watch time in seconds.
            poll_interval: Optional polling interval in seconds.

        Yields:
            ``JobStatus`` objects whenever the public state changes.

        Successful completion consumes any submit-time output fetch before the
        terminal status is yielded. A download failure can be retried by calling
        ``watch()`` or ``wait()`` again on the same handle.
        """

        interval = self.poll_interval if poll_interval is None else poll_interval
        start = time.monotonic()
        last_state = object()
        while True:
            status = self.status()
            if status.is_complete:
                status = self._complete_from_status(status).status
                self._fetch_pending_outputs()
            if status.state != last_state:
                yield status
                last_state = status.state
            if status.is_complete:
                return
            if timeout is not None and time.monotonic() - start > timeout:
                timeout_status = JobStatus(
                    state="timeout",
                    job_id=self.id,
                    message=f"Timed out waiting for run after {timeout} seconds",
                )
                self._last_status = timeout_status
                yield timeout_status
                self._result = self._make_result(timeout_status)
                return
            time.sleep(interval)

    def cancel(self) -> None:
        """Cancel the run using the site-specific cancel operation when possible."""

        if self._cancel_fn is not None:
            self._cancel_fn(self)
            return
        if self.id is None:
            return
        self.site.cancel_job(self.id)

    def fetch(self) -> Any:
        """Fetch completed run outputs using the site implementation.

        Returns:
            Site-specific fetch result, or ``None`` when no fetch operation is
            available.
        """

        pending_fetch = self._pending_fetch_fn
        if pending_fetch is not None:
            result = pending_fetch(self)
            self._pending_fetch_fn = None
        elif hasattr(self.site, "fetch_outputs"):
            result = self.site.fetch_outputs(self.job)
        else:
            result = None
        return result

    def _fetch_pending_outputs(self) -> None:
        """Consume one successful submit-time output fetch when pending."""

        if (
            self._pending_fetch_fn is not None
            and self._result is not None
            and self._result.successful
        ):
            self.fetch()

    def traces(self, upscale: int = 1) -> Any:
        """Fetch outputs if needed and open receiver traces.

        Args:
            upscale: Optional time/frequency upscaling factor for trace reads.

        Returns:
            Trace dataset returned by the site.
        """

        self.fetch()
        site = cast(_TraceFetchingSite, self.site)
        return site.fetch_traces(self.job, upscale=upscale)

    def wavefields(self, upscale: int = 1) -> Any:
        """Fetch outputs if needed and open wavefield traces.

        Args:
            upscale: Optional upscaling factor for wavefield trace reads.

        Returns:
            Wavefield dataset returned by the site.
        """

        self.fetch()
        return self.site.fetch_wavefields(self.job, upscale=upscale)

    def eikonal(self) -> Any:
        """Fetch if needed and open authoritative Eikonal results."""

        if getattr(self.job, "workflow", None) != "eikonal":
            raise TypeError("eikonal() requires an EikonalJob")
        self.fetch()
        return self.job.results

    def logs(self, **kwargs: Any) -> Any:
        """Return or fetch logs for this run.

        Args:
            **kwargs: Site-specific log selection options.

        Returns:
            Path to logs, fetched log mapping, or ``None`` when unavailable.
        """

        if self._logs_fn is not None:
            return self._logs_fn(self, **kwargs)
        if self.site is not None:
            return self.site.fetch_logs(self.job, **kwargs)
        if hasattr(self.job, "_stdout_path"):
            return self.job._stdout_path
        return None


@dataclass(kw_only=True)
class BaseSite:
    """Base class for execution-site implementations.

    Args:
        verbose: Whether site methods should print status messages in addition
            to logging them.
    """

    supports_curvature = False

    stages_job_inputs: ClassVar[bool] = False
    """Whether ``submit`` uploads the job's ``remote_input_files`` itself.

    ``True`` on SLURM sites, which transfer them with the job and simulation
    JSON; callers such as the imaging ``Backend`` then upload nothing.
    """

    supports_background_reuse: ClassVar[bool] = False
    """Whether later jobs can reuse ``fwi_operator/background`` checkpoints.

    A ``linearize`` job with a ``background`` output leaves a manifest per
    task and its HDF5 checkpoint files (one per MPI rank, or one per task with
    the ``"shared"`` :attr:`background_layout`) in its result directory. A
    later ``jvp``/``vjp``/``normal`` job naming that background reads them in
    place, so the site must keep the producer's result directory where the
    consumer runs, and run each consumer task on the same MPI rank count as
    the producing task in either layout (otherwise Sauce recomputes the
    fields). ``True`` on ``LocalSite`` and SLURM sites, whose result
    directories persist and which run every task reading a partitioned input
    (saved state, objective vector, receiver state or background) on the rank
    count its producer recorded. ``False`` here and on ``AWSSite``, whose
    workers start from fresh storage; workflows must not request backgrounds
    on such sites.
    """

    background_layout = "rank"
    """Files of a background capture (``fwi_operator.background_layout``).

    ``"rank"`` writes one HDF5 file per MPI rank and task without collective
    I/O; ``"shared"`` writes one file per task through parallel HDF5, keeping
    the file count independent of the rank count. ``LocalSite`` and SLURM
    sites take it as their ``background_layout`` option; Sauce's
    ``FS_BACKGROUND_LAYOUT`` environment variable overrides it.
    """

    def run_curvature(self, request: Path) -> None:
        """Execute one Sauce ``--curvature`` request on this site's compute resources.

        Return only after the request's declared ``output`` and a
        ``solver.log`` beside the request are available locally. Sites may
        accept keyword resource overrides; the caller verifies the output.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not run Sauce curvature operations; "
            "use LocalSite or a SLURM site"
        )

    def _solver_warnings(self, job: Any) -> tuple[SolverWarning, ...]:
        """Return the warnings the solver recorded for ``job``'s finished run.

        Called once when a run in which the solver executed finishes. Sites
        read the warning files of the result directory where they keep it;
        this base implementation knows no result directory and returns none.
        """

        return ()

    def remove_result_files(self, job: Any, relative_paths: Iterable[str]) -> None:
        """Delete files below ``job``'s result directory where this site keeps it.

        Args:
            job: Job whose result directory holds the files.
            relative_paths: File paths relative to that directory, with ``/``
                separators. Every path is validated before anything is
                removed: absolute paths, ``..`` components, backslashes,
                control characters and paths naming the directory itself
                raise :class:`ValueError`.

        Missing files are not errors and named directories are never
        removed; parent directories below the result directory that the
        removal leaves empty are (``rmdir``, never recursively). ``LocalSite``
        unlinks the files and SLURM sites remove them on the login node; this
        base implementation (and ``AWSSite``) only validates the paths,
        because those sites keep no reusable result files.
        """

        if _result_relative_paths(relative_paths):
            logging.getLogger(self.__class__.__module__).debug(
                "%s keeps no reusable result files; nothing removed for %s",
                type(self).__name__,
                getattr(job, "name", job),
            )

    _is_notebook: bool = field(default_factory=_check_if_notebook)
    verbose: bool = False

    def _emit(
        self,
        message: str,
        level: int = logging.INFO,
        *,
        force: bool = False,
        styled: Optional[str] = None,
    ) -> None:
        """Log a site message and optionally print it for interactive users.

        Args:
            message: Plain message text, as logged.
            level: Logging level.
            force: Print even when the site is not verbose.
            styled: Optional ANSI-coloured variant printed instead of
                ``message`` when standard output is a terminal.
        """

        should_print = force or getattr(self, "verbose", False)
        log_level = logging.DEBUG if should_print and level <= logging.INFO else level
        logging.getLogger(self.__class__.__module__).log(log_level, message)
        if should_print:
            print(styled if styled and _ansi_colors_enabled() else message)

    def _emit_status(self, status: JobStatus, *, force: bool = True) -> None:
        """Emit a normalized run status update.

        Terminals show the site and state in colour; notebooks, pipes and logs
        get the same text without escape codes.
        """

        job = f" {status.job_id}" if status.job_id else ""
        state = str(status.state)
        color = STATUS_COLORS.get(state.lower(), STATUS_COLORS["unknown"])
        detail = f" - {status.message}" if status.message else ""
        message = f"{self.__class__.__name__}{job}: {state}{detail}"
        styled = (
            f"{STATUS_PREFIX_COLOR}{self.__class__.__name__}{job}: "
            f"{color}{state}{STATUS_RESET}{detail}"
        )
        self._emit(message, force=force, styled=styled)

    def prepare_job(
        self,
        job: Any,
        *,
        sync_project: bool = False,
        validate: bool = True,
    ) -> Any:
        """Persist local job inputs before a run is submitted.

        Site implementations call this before checking run fingerprints or
        transferring files.  It keeps the user-facing lifecycle simple:
        creating a job and calling ``site.submit(job)`` is enough.

        Args:
            job: Job object with an optional ``save`` method.
            sync_project: Whether to synchronize the owning project after the
                job is saved.
            validate: Whether to run job validation before submission.
        Returns:
            The same job object, for fluent site implementations.
        """

        if getattr(job, "patches", None) is not None:
            raise ValueError(
                "Patch jobs require site.run(job) to dispatch their child jobs"
            )
        if validate and hasattr(job, "validate"):
            report = job.validate(
                raise_errors=True,
                **self._job_validation_options(job),
            )
            self._emit_validation_warnings(job, report)
        project = getattr(getattr(job, "simulation", None), "_project", None)
        if validate and hasattr(job, "check_units"):
            job.check_units().enforce(
                getattr(project, "missing_units", MISSING_UNITS_DEFAULT)
            )
        if hasattr(job, "save"):
            with writing_tagged_quantities(self._reads_tagged_quantities(job)):
                # Saves the project JSON too, so the job can be reloaded.
                job.save()
                self._require_solver_features(job)
        if sync_project and project is not None and hasattr(self, "sync"):
            self.sync(project)
        return job

    def solver_capabilities(
        self, *, dimension: Any = 2, precision: str = "single"
    ) -> Optional[SolverCapabilities]:
        """Return the operation catalog of the backend that runs such a simulation.

        ``None`` means this site cannot report it, or solver checks are
        ``off``; feature gates then assume the solver matches this SDK.
        """

        return None

    def _reads_tagged_quantities(self, job: Any) -> bool:
        """Whether the backend that runs ``job`` reads contract-unit values with units.

        Only a backend that lists the capability gets tagged values; one that
        cannot be queried gets bare numbers in the contract units, which every
        backend reads.
        """

        simulation = getattr(job, "effective_simulation", None)
        if simulation is None:
            simulation = getattr(job, "simulation", None)
        if simulation is None:
            return False
        report = self.solver_capabilities(**solver_backend_selection(simulation))
        return report is not None and report.supports(UNIT_TAGGED_QUANTITIES)

    def _require_solver_features(self, job: Any) -> None:
        """Reject saved job inputs that the configured solver would ignore or reject."""

        simulation = getattr(job, "effective_simulation", None)
        if simulation is None:
            simulation = getattr(job, "simulation", None)
        if simulation is None:
            return
        files = [getattr(simulation, "_file", None)]
        try:
            files.append(job.job_file)
        except (AttributeError, TypeError, ValueError):
            pass
        saved = [Path(path) for path in files if path is not None]

        def capabilities() -> Optional[SolverCapabilities]:
            return self.solver_capabilities(**solver_backend_selection(simulation))

        require_held_control_support(saved, capabilities)
        require_control_axis_unit_support(saved, capabilities)
        require_angle_unit_support(saved, capabilities)
        model = getattr(simulation, "model", None)
        if any(
            well.extra.get("radial_cracks") for well in getattr(model, "boreholes", [])
        ):
            report = self.solver_capabilities(**solver_backend_selection(simulation))
            if report is not None and not report.supports(BOREHOLE_RADIAL_CRACKS):
                raise SolverFeatureError(
                    "Borehole radial cracks require a newer backend; older backends ignore these interfaces"
                )
        if any(
            part.extra.get("sectors")
            for well in getattr(model, "boreholes", [])
            for part in well.parts
        ):
            report = self.solver_capabilities(**solver_backend_selection(simulation))
            if report is not None and not report.supports(BOREHOLE_MATERIAL_SECTORS):
                raise SolverFeatureError(
                    "The configured solver does not support borehole material sectors; "
                    "update it before running this model. Older backends ignore the sectors."
                )
        if getattr(job, "control_sensitivities", None) is not None:
            from frequensolve.simulation.jobs._transient_fwi import (
                transient_fwi_support,
                transient_misfit_support,
            )
            from frequensolve.simulation.jobs.transient import TransientJob

            if isinstance(job, TransientJob):
                report = self.solver_capabilities(
                    **solver_backend_selection(simulation)
                )
                # An unknown or unqueried catalog leaves the checks to the solver.
                if report is not None and getattr(report, "operations", ()) is not None:
                    errors, _ = transient_fwi_support(simulation, job.time, report)
                    errors += transient_misfit_support(
                        (job.control_sensitivities or {}).get("misfit"), report
                    )
                    if errors:
                        raise SolverFeatureError(
                            "Transient material sensitivities are not supported by "
                            "the configured solver: " + "; ".join(errors)
                        )

    def _job_validation_options(self, job: Any) -> Dict[str, Any]:
        """Return execution-site-specific preflight options for one job."""

        return {}

    def _emit_validation_warnings(self, _job: Any, report: Any) -> None:
        """Log each warning produced by this validation pass."""

        for issue in getattr(report, "warnings", []) or []:
            self._emit(str(issue), level=logging.WARNING)

    @staticmethod
    def _as_jobs(job: Any) -> tuple[list[Any], bool]:
        if isinstance(job, (list, tuple)):
            return list(job), False
        return [job], True

    @staticmethod
    def _frequency_task(job: Any, frequency: Any) -> int:
        try:
            target = complex(frequency)
        except (TypeError, ValueError):
            target = complex(float(frequency))

        for index, value in enumerate(getattr(job, "f_list", []), start=1):
            try:
                candidate = complex(value)
            except (TypeError, ValueError):
                continue
            if abs(candidate - target) <= 1e-9 * max(1.0, abs(target)):
                return index
        raise ValueError(f"Frequency {frequency!r} is not part of job {job.name!r}")

    @staticmethod
    def _task_log_candidates(log_dir: Union[str, Path], task: int) -> list[Path]:
        log_dir = Path(log_dir)
        return [
            log_dir / f"task_{task}.log",
            log_dir / f"task_{task}.txt",
            log_dir / f"task_{task}.out",
        ]

    @classmethod
    def _select_log_path(
        cls,
        job: Any,
        log_dir: Union[str, Path],
        *,
        task: Optional[int] = None,
        frequency: Optional[Any] = None,
    ) -> Path:
        if task is not None and frequency is not None:
            raise ValueError("Pass either `task` or `frequency`, not both")
        if frequency is not None:
            task = cls._frequency_task(job, frequency)
        log_dir = Path(log_dir)
        if task is None:
            return log_dir
        if task < 1:
            raise ValueError("Log task numbers are one-based and must be >= 1")
        for path in cls._task_log_candidates(log_dir, int(task)):
            if path.exists():
                return path
        candidates = ", ".join(
            str(path) for path in cls._task_log_candidates(log_dir, int(task))
        )
        raise FileNotFoundError(
            f"No log file found for task {task}; checked {candidates}"
        )

    @staticmethod
    def _latest_task_log_path(log_dir: Union[str, Path]) -> Optional[Path]:
        log_path = Path(log_dir)
        if not log_path.is_dir():
            return None
        best_index = -1
        best_path = None
        for pattern in ("task_*.log", "task_*.txt", "task_*.out"):
            for file in log_path.glob(pattern):
                try:
                    index = int(file.stem.rsplit("_", 1)[-1])
                except (ValueError, IndexError):
                    continue
                if index > best_index:
                    best_index = index
                    best_path = file
        return best_path

    @staticmethod
    def _print_file_with_header(path: Union[str, Path], header: str) -> None:
        path = Path(path)
        try:
            text = path.read_text(errors="replace")
        except OSError as exc:
            print(f"--- {header} (could not read: {exc}) ---")
            return
        print(f"\n{'=' * 60}\n{header}\n{path}\n{'=' * 60}\n{text}\n")

    def _show_logs(
        self,
        selection: Path,
        *,
        job_name: Optional[str] = None,
        label: str = "log",
    ) -> None:
        if selection.is_file():
            self._print_file_with_header(selection, f"[{job_name or 'job'}] {label}")
            return
        latest = self._latest_task_log_path(selection)
        if latest is not None:
            self._print_file_with_header(
                latest,
                f"[{job_name or 'job'}] latest task log",
            )

    def fetch_wavefields(
        self,
        job: Any,
        *,
        upscale: int = 1,
        path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
        **_: Any,
    ) -> Any:
        """Return local wavefield outputs for one job or many jobs.

        Args:
            job: Single job or a sequence of jobs.
            upscale: Optional upscaling factor for wavefield trace reads.
            path: Optional project path alias used to resolve relative outputs.
            project_path: Optional project path used to resolve relative outputs.
            **_: Ignored compatibility keyword arguments.

        Returns:
            Wavefield dataset for a single job, or a mapping keyed by job name.
        """

        jobs, single = self._as_jobs(job)
        mapped_project = project_path if project_path is not None else path
        mapped_project = Path(mapped_project).resolve() if mapped_project else None
        out = {
            item.name: item.wavefields.open(
                upscale=upscale,
                project_path=mapped_project,
            )
            for item in jobs
        }
        if single:
            return out[jobs[0].name]
        return out

    def fetch_logs(
        self,
        job: Any,
        *,
        local_dir: Optional[Union[str, Path]] = None,
        task: Optional[int] = None,
        frequency: Optional[Any] = None,
        show: bool = False,
        **_: Any,
    ) -> Union[Path, Dict[str, Path]]:
        """Return local logs for one job or a mapping for multiple jobs.

        ``task`` is one-based. ``frequency`` selects the matching frequency in
        ``job.f_list`` and returns that task's log file.

        Args:
            job: Single job or sequence of jobs.
            local_dir: Optional log directory or destination directory.
            task: Optional one-based task number.
            frequency: Optional frequency used to select a task log.
            show: Whether to print the selected log contents.
            **_: Ignored compatibility keyword arguments.

        Returns:
            Log path for a single job, or a mapping keyed by job name.
        """

        jobs, single = self._as_jobs(job)
        requested = Path(local_dir) if local_dir is not None else None
        out: Dict[str, Path] = {}
        for item in jobs:
            if requested is None:
                log_dir = Path(getattr(item, "_stdout_path"))
            elif single:
                log_dir = requested
            else:
                log_dir = requested / item.name
            selected = self._select_log_path(
                item,
                log_dir,
                task=task,
                frequency=frequency,
            )
            if show:
                self._show_logs(selected, job_name=getattr(item, "name", None))
            out[item.name] = selected
        if single:
            return out[jobs[0].name]
        return out

    def dry_run(
        self,
        job: Any,
        *,
        skip: Optional[Any] = None,
        skip_policy: Optional[Any] = None,
        residual: Optional[float] = None,
        ignore_solver_options: Optional[bool] = None,
        force: bool = False,
        rerun: bool = False,
        reuse: bool = True,
        validate: bool = True,
        refresh_metadata: bool = False,
    ) -> SubmitPlan:
        """Preview which frequency tasks would be submitted.

        This is a lightweight counterpart to :meth:`submit`: it persists and
        optionally validates local job inputs so fingerprints match a real
        submit call, but it does not sync, submit, write run state, call
        ``task_run_plan``, copy reusable outputs, or remove stale outputs.

        Args:
            job: Job object to inspect.
            skip: Skip policy name or object. Supported names include
                ``"strict"``, ``"compatible"``, ``"tolerant"``, ``"none"``,
                and ``"false"``. Boolean ``False`` also reruns every task.
            skip_policy: Alias for ``skip``.
            residual: Residual threshold for tolerant failed-task acceptance.
            ignore_solver_options: Ignore solver-only simulation settings when
                comparing task compatibility.
            force: Ignore reusable/current outputs and count all tasks.
            rerun: Alias for ``force``.
            reuse: Include prior matching frequency outputs that submit would
                reuse. Defaults to ``True`` to mirror normal submission.
            validate: Whether to run job validation before checking outputs.
            refresh_metadata: If ``True`` and the site supports it, fetch remote
                ``_fs_run`` metadata before counting current tasks.

        Returns:
            ``SubmitPlan`` with one-based pending/current task numbers and
            zero-based ``pending_indices`` for solver submission.
        """

        policy_value = skip if skip is not None else skip_policy
        normalized_policy = SkipPolicy.from_value(
            policy_value,
            residual=residual,
            ignore_solver_options=ignore_solver_options,
            reuse=reuse,
        )
        fresh_run = bool(force or rerun or normalized_policy.force)
        self.prepare_job(job, validate=validate)
        if refresh_metadata:
            fetch_metadata = getattr(self, "fetch_run_metadata", None)
            if not callable(fetch_metadata):
                raise NotImplementedError(
                    f"{self.__class__.__name__} does not support refresh_metadata"
                )
            fetch_metadata(job)

        total = _int_count(getattr(job, "n_tasks", None))
        if total == 0:
            try:
                total = len(getattr(job, "f_list", []) or [])
            except TypeError:
                total = 0

        if hasattr(job, "plan_tasks"):
            task_plan = job.plan_tasks(
                skip_policy=policy_value,
                reuse=reuse,
                force=fresh_run,
                apply=False,
                residual=residual,
                ignore_solver_options=ignore_solver_options,
            )
            pending = tuple(int(index) + 1 for index in task_plan["pending_indices"])
            planned_current = _task_numbers(
                task_plan.get("strict_current_tasks", ()), total
            )
            planned_reused = _task_numbers(
                (
                    record.get("task")
                    for record in task_plan.get("reused_tasks", [])
                    if isinstance(record, Mapping)
                ),
                total,
            )
            accepted = _task_numbers(task_plan.get("accepted_tasks", ()), total)
            accepted_failed = _task_numbers(
                task_plan.get("accepted_failed_tasks", ()),
                total,
            )
            skipped = {
                *planned_current,
                *planned_reused,
                *accepted,
                *accepted_failed,
            }
            failed_existing = (
                () if fresh_run else self._failed_existing_tasks(job, total, skipped)
            )
            return SubmitPlan(
                job=job,
                site=self,
                total_tasks=total,
                pending_tasks=pending,
                current_tasks=planned_current,
                reused_tasks=planned_reused,
                accepted_tasks=accepted,
                accepted_failed_tasks=accepted_failed,
                failed_existing_tasks=failed_existing,
                skip_policy=task_plan.get("skip_policy"),
                force=fresh_run,
            )

        if fresh_run:
            current: tuple[int, ...] = ()
        elif hasattr(job, "current_tasks"):
            current_values = []
            for task in job.current_tasks():
                try:
                    task_number = int(task)
                except (TypeError, ValueError):
                    continue
                if 1 <= task_number <= total:
                    current_values.append(task_number)
            current = tuple(sorted(set(current_values)))
        elif hasattr(job, "is_run_current") and job.is_run_current():
            current = tuple(range(1, total + 1))
        else:
            current = ()

        reused: tuple[int, ...] = ()
        if not fresh_run and reuse and hasattr(job, "reusable_task_outputs"):
            reused_values = []
            current_set = set(current)
            for record in job.reusable_task_outputs():
                if not isinstance(record, Mapping):
                    continue
                raw_task = record.get("task")
                if raw_task is None:
                    continue
                try:
                    task_number = int(raw_task)
                except (TypeError, ValueError):
                    continue
                if 1 <= task_number <= total and task_number not in current_set:
                    reused_values.append(task_number)
            reused = tuple(sorted(set(reused_values)))

        skipped = {*current, *reused}
        pending = tuple(
            task for task in range(1, total + 1) if fresh_run or task not in skipped
        )
        failed_existing = (
            () if fresh_run else self._failed_existing_tasks(job, total, skipped)
        )
        return SubmitPlan(
            job=job,
            site=self,
            total_tasks=total,
            pending_tasks=pending,
            current_tasks=current,
            reused_tasks=reused,
            failed_existing_tasks=failed_existing,
            skip_policy=policy_value,
            force=fresh_run,
        )

    @staticmethod
    def _failed_existing_tasks(
        job: Any,
        total: int,
        skipped: Iterable[int] = (),
    ) -> tuple[int, ...]:
        if not hasattr(job, "frequency_status"):
            return ()
        skipped_set = {int(task) for task in skipped}
        failed_values = []
        for row in job.frequency_status():
            if not isinstance(row, Mapping):
                continue
            raw_task = row.get("task")
            if raw_task is None:
                continue
            try:
                task_number = int(raw_task)
            except (TypeError, ValueError):
                continue
            if (
                1 <= task_number <= total
                and task_number not in skipped_set
                and row.get("status") == "failed"
                and bool(row.get("trace_exists"))
            ):
                failed_values.append(task_number)
        return tuple(sorted(set(failed_values)))

    def submit(self, job: Any, *, check: bool = False, **kwargs: Any) -> RunHandle:
        """Submit a job and return an awaitable run handle.

        Args:
            job: Job object to submit.
            check: Whether the returned handle raises by default when waited
                and the run reaches an unsuccessful terminal status.
            **kwargs: Site-specific submission options.

        Returns:
            ``RunHandle`` for the submitted run.
        """
        raise NotImplementedError

    def run(
        self,
        job: Any,
        *,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        check: bool = False,
        **submit_kwargs: Any,
    ) -> RunResult:
        """Submit a job and block until completion.

        Args:
            job: Job object to submit.
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            check: Whether to raise ``RunFailedError`` for failed, cancelled,
                or timed-out runs.
            **submit_kwargs: Site-specific submission options.

        Returns:
            Final ``RunResult``.
        """
        if hasattr(type(job), "_run_workflow"):
            return job._run_workflow(
                self,
                timeout=timeout,
                poll_interval=poll_interval,
                check=check,
                **submit_kwargs,
            )
        if getattr(job, "patches", None) is not None:
            return job._run_composite(
                self,
                timeout=timeout,
                poll_interval=poll_interval,
                check=check,
                **submit_kwargs,
            )
        return self.submit(job, **submit_kwargs).wait(
            timeout,
            poll_interval,
            check=check,
        )

    def wait(
        self,
        runs: Iterable[RunHandle],
        *,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        fetch: bool = False,
        check: bool = True,
    ) -> list[RunResult]:
        """Wait for multiple run handles while rendering one combined status.

        Args:
            runs: Run handles to wait on.
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            fetch: Whether to fetch outputs after each successful run.

        Returns:
            Final results in input order.
        """

        return self.wait_all(
            runs,
            timeout=timeout,
            poll_interval=poll_interval,
            fetch=fetch,
            check=check,
        )

    def wait_all(
        self,
        runs: Iterable[RunHandle],
        *,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        fetch: bool = False,
        check: bool = True,
    ) -> list[RunResult]:
        """Wait for many submitted runs and return results in input order.

        Args:
            runs: Run handles to wait on.
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            fetch: Whether to fetch outputs after each successful run.

        Returns:
            Final results in input order.
        """

        from frequensolve.orchestrator.utils.progress import wait_all

        return wait_all(
            runs,
            timeout=timeout,
            poll_interval=poll_interval,
            fetch=fetch,
            check=check,
        )

    def handle(
        self, job: Any, job_id: Optional[str] = None, mode: str = "attached"
    ) -> RunHandle:
        """Create a run handle for an existing submitted job.

        Args:
            job: Job object associated with the existing run.
            job_id: Site-specific run id. Defaults to ``job._job_id``.
            mode: Handle mode label.

        Returns:
            ``RunHandle`` attached to the existing run.

        Raises:
            ValueError: If no job id is available.
            NotImplementedError: If the site cannot poll existing jobs.
        """
        job_id = job_id or getattr(job, "_job_id", None)
        if job_id is None:
            raise ValueError("Cannot create a run handle without a job id")
        poll = getattr(self, "_poll_run", None)
        if poll is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} cannot poll existing submitted jobs"
            )

        def cancel(run: RunHandle) -> None:
            self.cancel_job(str(run.id))

        return RunHandle(
            site=self,
            job=job,
            id=str(job_id),
            mode=mode,
            poll_interval=getattr(getattr(self, "config", None), "poll_interval", 5),
            _status_fn=poll,
            _cancel_fn=cancel,
        )

    def cancel_job(self, job_id: str) -> bool | None:
        """Cancel a running job.

        Args:
            job_id: The ID of the job to cancel
        """
        raise NotImplementedError
