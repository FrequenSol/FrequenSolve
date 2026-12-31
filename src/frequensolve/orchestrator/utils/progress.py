"""Site-neutral progress monitoring for submitted runs."""

from __future__ import annotations

import builtins
import html
import time
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from frequensolve.orchestrator.sites.base import (
    JobStatus,
    RunHandle,
    RunResult,
    _check_if_notebook,
)
from frequensolve.orchestrator.utils.status_errors import TransientStatusReadError

__all__ = [
    "ProgressGroup",
    "RunMonitor",
    "status_table_html",
    "status_text",
    "wait",
    "wait_all",
]

_ACTIVE_GROUP: ContextVar[Optional["ProgressGroup"]] = ContextVar(
    "frequensolve_progress_group", default=None
)


def _notebook_cell() -> Optional[int]:
    """Return the execution count of the running notebook cell, if any."""

    get_ipython = getattr(builtins, "get_ipython", None)
    if not callable(get_ipython):
        return None
    count = getattr(get_ipython(), "execution_count", None)
    return count if isinstance(count, int) else None


class ProgressGroup:
    """Name the combined notebook display for a series of waits.

    Notebook waits automatically share one live display per cell. Use a group
    to give a comparison a descriptive heading. An enclosing group takes
    precedence over progress labels supplied by individual imaging problems.
    Terminal output is unaffected.

    Example::

        with fs.ProgressGroup("Source count"):
            for job in jobs:
                site.submit(job).wait()
    """

    def __init__(self, label: str = "FrequenSolve runs") -> None:
        self.label = str(label)
        self._widget: Any = None
        self._cell: Optional[int] = None
        self._finished: Dict[str, int] = {}
        self._failures: List[str] = []
        self._tokens: List[Token] = []

    def __enter__(self) -> "ProgressGroup":
        self._tokens.append(_ACTIVE_GROUP.set(_ACTIVE_GROUP.get() or self))
        return self

    def __exit__(self, *exc_info: Any) -> None:
        _ACTIVE_GROUP.reset(self._tokens.pop())

    def _sync_cell(self) -> None:
        cell = _notebook_cell()
        if cell != self._cell:
            self._cell = cell
            self._widget = None
            self._finished = {}
            self._failures = []

    def _note(self, runs: List[RunHandle], statuses: Dict[int, JobStatus]) -> str:
        total = sum(self._finished.values())
        if not total:
            return ""
        done = sum(
            statuses.get(i, run._last_status).is_complete for i, run in enumerate(runs)
        )
        text = f"{total + done}/{total + len(runs)} complete"
        failed = sum(
            count
            for state, count in self._finished.items()
            if state in {"failed", "timeout", "cancelled", "canceled"}
        )
        if failed:
            text += f" · {failed} earlier unsuccessful ({', '.join(self._failures)})"
        return text

    def _update(
        self,
        runs: List[RunHandle],
        statuses: Dict[int, JobStatus],
        html_type: Any,
        display: Any,
    ) -> None:
        self._sync_cell()
        payload = html_type(
            status_table_html(
                runs, statuses, title=self.label, note=self._note(runs, statuses)
            )
        )
        if self._widget is None:
            self._widget = display(payload, display_id=True)
        else:
            self._widget.update(payload)

    def _record(self, results: Iterable[RunResult]) -> None:
        self._sync_cell()
        for result in results:
            state = str(result.status.state).lower()
            self._finished[state] = self._finished.get(state, 0) + 1
            if (
                state in {"failed", "timeout", "cancelled", "canceled"}
                and len(self._failures) < 3
            ):
                self._failures.append(str(getattr(result.job, "name", state)))


_CELL_GROUP: ContextVar[Optional[ProgressGroup]] = ContextVar(
    "frequensolve_cell_progress", default=None
)


def _notebook_group() -> Optional[ProgressGroup]:
    """Share a display for sequential waits without retaining completed jobs."""
    cell = _notebook_cell()
    active = _ACTIVE_GROUP.get()
    if cell is None:
        return active
    group = _CELL_GROUP.get()
    if group is None or group._cell != cell:
        group = ProgressGroup()
        _CELL_GROUP.set(group)
    group.label = active.label if active is not None else "FrequenSolve runs"
    return group


def wait(
    run: RunHandle,
    *,
    timeout: Optional[float] = None,
    poll_interval: Optional[float] = None,
    fetch: bool = False,
    check: bool = True,
) -> RunResult:
    """Wait for one run using the generic progress monitor.

    Args:
        run: Run handle to poll.
        timeout: Optional maximum wait time in seconds.
        poll_interval: Optional polling interval in seconds.
        fetch: Whether to fetch outputs after a successful run.

    Returns:
        Final run result.
    """

    return wait_all(
        [run],
        timeout=timeout,
        poll_interval=poll_interval,
        fetch=fetch,
        check=check,
    )[0]


def wait_all(
    runs: Iterable[RunHandle],
    *,
    timeout: Optional[float] = None,
    poll_interval: Optional[float] = None,
    fetch: bool = False,
    check: bool = True,
) -> list[RunResult]:
    """Wait for many runs, possibly from different sites, in input order.

    Args:
        runs: Run handles to poll.
        timeout: Optional maximum wait time in seconds.
        poll_interval: Optional polling interval in seconds.
        fetch: Whether to fetch outputs after successful runs.

    Returns:
        Final run results in input order.
    """

    return RunMonitor(runs).wait(
        timeout=timeout,
        poll_interval=poll_interval,
        fetch=fetch,
        check=check,
    )


def _require_result(run: RunHandle) -> RunResult:
    """Return a completed run result or fail on an invalid monitor state."""

    result = run._result
    if result is None:
        raise RuntimeError(f"Run {run.id or '<unknown>'} completed without a result")
    return result


@dataclass
class RunMonitor:
    """Poll and render progress for one or more submitted runs.

    Args:
        runs: Run handles to monitor.
        is_notebook: Whether to render notebook HTML instead of terminal text.
    """

    runs: Iterable[RunHandle]
    is_notebook: bool = field(default_factory=_check_if_notebook)
    _signature: Optional[tuple] = field(default=None, init=False)
    _widget: Any = field(default=None, init=False)

    def wait(
        self,
        *,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        fetch: bool = False,
        check: bool = True,
    ) -> list[RunResult]:
        """Poll runs until all complete or the timeout expires.

        Args:
            timeout: Optional maximum wait time in seconds.
            poll_interval: Optional polling interval in seconds.
            fetch: Whether to fetch outputs after successful completion.

        Returns:
            Final run results in input order.
        """

        handles = list(self.runs)
        if not handles:
            return []

        interval = self._wait_interval(handles, poll_interval)
        start = time.monotonic()
        completed: set[int] = set()
        statuses: Dict[int, JobStatus] = {}
        read_failures: Dict[int, int] = {}

        while len(completed) < len(handles):
            for index, run in enumerate(handles):
                if index in completed:
                    statuses[index] = _require_result(run).status
                    continue
                if run._result is not None:
                    result = run._result
                    if fetch and (result.successful or not check):
                        run.fetch()
                    else:
                        run._fetch_pending_outputs()
                    statuses[index] = result.status
                    completed.add(index)
                    continue

                # Retry only an explicitly transient status read. Other runs still
                # advance, and the original monitor timeout remains in force.
                if (
                    read_failures.get(index, 0)
                    and timeout is not None
                    and time.monotonic() - start >= timeout
                ):
                    statuses[index] = run._last_status
                    continue
                try:
                    status = self._poll(run)
                except TransientStatusReadError:
                    read_failures[index] = read_failures.get(index, 0) + 1
                    if read_failures[index] >= 3:
                        raise
                    statuses[index] = run._last_status
                    continue
                read_failures.pop(index, None)
                run._last_status = status
                statuses[index] = status

                if status.is_complete:
                    result = self._complete(run, status, fetch=fetch, check=check)
                    completed.add(index)
                    statuses[index] = result.status

            self._emit(handles, statuses)
            if len(completed) == len(handles):
                break

            if timeout is not None and time.monotonic() - start >= timeout:
                for index, run in enumerate(handles):
                    if index in completed:
                        continue
                    status = JobStatus(
                        state="timeout",
                        job_id=run.id,
                        message=f"Timed out waiting for runs after {timeout} seconds",
                    )
                    run._last_status = status
                    statuses[index] = status
                    result = self._timeout(run, status, fetch=False)
                    completed.add(index)
                    statuses[index] = result.status
                self._emit(handles, statuses)
                break

            time.sleep(interval)

        results = [_require_result(run) for run in handles]
        group = _notebook_group() if self.is_notebook else None
        if group is not None:
            group._record(results)
        if check:
            for result in results:
                result.raise_for_status()
        return results

    @staticmethod
    def _wait_interval(
        runs: Iterable[RunHandle],
        poll_interval: Optional[float],
    ) -> float:
        if poll_interval is not None:
            return poll_interval
        intervals = [run.poll_interval for run in runs if run.poll_interval >= 0]
        return min(intervals) if intervals else 1.0

    @staticmethod
    def _poll(run: RunHandle) -> JobStatus:
        if run._result is not None:
            return run._result.status
        return run.status()

    @staticmethod
    def _complete(
        run: RunHandle,
        status: JobStatus,
        *,
        fetch: bool,
        check: bool,
    ) -> RunResult:
        result = run._complete_from_status(status)
        configured_fetch = run._pending_fetch_fn is not None
        if result.successful and (fetch or configured_fetch):
            run.fetch()
        elif fetch and not check:
            run.fetch()
        return result

    @staticmethod
    def _timeout(run: RunHandle, status: JobStatus, *, fetch: bool) -> RunResult:
        if run._timeout_fn is not None:
            result = run._timeout_fn(run, status)
        else:
            result = run._make_result(status)
        run._result = result
        if fetch:
            run.fetch()
        return result

    def _emit(self, runs: list[RunHandle], statuses: Dict[int, JobStatus]) -> None:
        signature = _status_signature(runs, statuses)
        if signature == self._signature:
            return
        self._signature = signature
        for run in runs:
            run._displayed = True

        if self.is_notebook:
            try:
                from IPython.display import HTML, display
            except Exception:
                self._emit_terminal(runs, statuses)
                return
            group = _notebook_group()
            if group is not None:
                group._update(runs, statuses, HTML, display)
                return
            payload = status_table_html(runs, statuses)
            if self._widget is None:
                self._widget = display(HTML(payload), display_id=True)
            else:
                self._widget.update(HTML(payload))
            return

        self._emit_terminal(runs, statuses)

    @staticmethod
    def _emit_terminal(
        runs: list[RunHandle],
        statuses: Dict[int, JobStatus],
    ) -> None:
        if len(runs) == 1:
            run = runs[0]
            status = statuses.get(0, run._last_status)
            emit_status = getattr(run.site, "_emit_status", None)
            if callable(emit_status):
                emit_status(status, force=True)
                return
        print(status_text(runs, statuses))


def status_text(runs: list[RunHandle], statuses: Dict[int, JobStatus]) -> str:
    """Return terminal-friendly progress text for many runs.

    Args:
        runs: Run handles being monitored.
        statuses: Latest statuses keyed by run index.

    Returns:
        Multiline plain-text status summary.
    """

    lines = []
    for index, run in enumerate(runs):
        status = statuses.get(index, run._last_status)
        name = getattr(run.job, "name", f"run-{index + 1}")
        site = _site_label(run)
        summary = _status_summary(status)
        job_id = f" [{status.job_id or run.id}]" if (status.job_id or run.id) else ""
        lines.append(f"{site} {name}{job_id}: {status.state}{summary}")
    return "\n".join(lines)


def status_table_html(
    runs: list[RunHandle],
    statuses: Dict[int, JobStatus],
    *,
    title: str = "FrequenSolve runs",
    note: str = "",
) -> str:
    """Render compact run rows that wrap in narrow notebook outputs."""
    rows = []
    complete = 0
    for index, run in enumerate(runs):
        status = statuses.get(index, run._last_status)
        complete += int(status.is_complete)
        name = str(getattr(run.job, "name", f"run-{index + 1}"))
        job_id = str(status.job_id or run.id or "")
        details = _site_label(run)
        if job_id and job_id not in (name, f"local:{name}"):
            details += f" · Job ID {job_id}"
        color = _status_html_color(status.state)
        progress = _task_progress_html(status)
        rows.append(
            "<div style='display:flex; flex-wrap:wrap; align-items:center; "
            "gap:6px 16px; padding:8px 0; border-top:1px solid #d8dee4'>"
            "<div style='flex:1 1 14em; min-width:0; overflow-wrap:anywhere'>"
            f"<strong>{html.escape(name)}</strong>"
            f"<div style='color:#57606a; font-size:12px'>{html.escape(details)}</div></div>"
            f"<span style='font-weight:650; color:{color}'>{html.escape(str(status.state))}</span>"
            f"{progress}</div>"
        )
    summary = note or f"{complete}/{len(runs)} complete"
    return (
        "<div style='background:#ffffff; color:#24292f; border:1px solid #d0d7de; "
        "border-radius:8px; padding:10px 14px 2px; max-width:100%; box-sizing:border-box; "
        "font:13px/1.45 system-ui,sans-serif; font-variant-numeric:tabular-nums; "
        "white-space:normal; overflow-wrap:anywhere'>"
        "<div style='display:flex; flex-wrap:wrap; align-items:baseline; "
        "justify-content:space-between; gap:4px 14px; padding-bottom:8px'>"
        f"<strong>{html.escape(title)}</strong> "
        f"<span style='color:#57606a'>{html.escape(summary)}</span></div>"
        f"<div style='max-height:20em; overflow:auto'>{''.join(rows)}</div></div>"
    )


def _task_progress_html(status: JobStatus) -> str:
    if status.raw.get("time_progress") is not None:
        from .transient_progress import progress_summary

        return (
            f"<span>{html.escape(progress_summary(status.raw['time_progress']))}</span>"
        )
    counts = _status_counts(status)
    if counts["total"] == "-":
        return ""
    summary = [f"Succeeded {counts['succeeded']}/{counts['total']}"]
    for key in ("failed", "running", "pending"):
        if counts[key] not in (0, "-", None):
            summary.append(f"{key.capitalize()} {counts[key]}")
    return f"<span>{html.escape(' · '.join(summary))}</span>"


def _status_signature(
    runs: list[RunHandle],
    statuses: Dict[int, JobStatus],
) -> tuple:
    values = []
    for index, run in enumerate(runs):
        status = statuses.get(index, run._last_status)
        payload = (
            status.raw.get("task_status") if isinstance(status.raw, dict) else None
        )
        values.append(
            (
                _site_label(run),
                run.id,
                status.state,
                status.message,
                repr(status.raw.get("time_progress")),
                payload.get("successful") if payload else None,
                payload.get("succeeded") if payload else None,
                payload.get("failed") if payload else None,
                payload.get("running") if payload else None,
                payload.get("pending") if payload else None,
                payload.get("total") if payload else None,
                payload.get("updated_at") if payload else None,
            )
        )
    return tuple(values)


def _status_counts(status: JobStatus) -> Dict[str, Any]:
    payload = status.raw.get("task_status") if isinstance(status.raw, dict) else None
    if not isinstance(payload, dict):
        return {
            "succeeded": "-",
            "failed": "-",
            "running": "-",
            "pending": "-",
            "total": "-",
        }
    return {
        "succeeded": payload.get("successful", payload.get("succeeded", 0)),
        "failed": payload.get("failed", 0),
        "running": payload.get("running", 0),
        "pending": payload.get("pending", 0),
        "total": payload.get("total", 0),
    }


def _status_summary(status: JobStatus) -> str:
    if "time_progress" in status.raw:
        return f" - {status.message}"
    payload = status.raw.get("task_status") if isinstance(status.raw, dict) else None
    if isinstance(payload, dict):
        counts = _status_counts(status)
        return (
            f" - {counts['succeeded']} successful, {counts['failed']} failed, "
            f"{counts['running']} running, {counts['pending']} pending, "
            f"{counts['total']} total"
        )
    if status.message:
        return f" - {status.message}"
    return ""


def _status_html_color(state: str) -> str:
    state = str(state).lower()
    if state in {"complete", "completed", "success", "successful", "skipped"}:
        return "#1a7f37"
    if state in {"failed", "cancelled", "canceled", "timeout"}:
        return "#b42318"
    if state == "running":
        return "#8250df"
    if state == "pending":
        return "#9a6700"
    return "#6b7280"


def _site_label(run: RunHandle) -> str:
    site = getattr(run, "site", None)
    if site is None:
        return "site"
    return str(getattr(site, "site_name", None) or site.__class__.__name__)
