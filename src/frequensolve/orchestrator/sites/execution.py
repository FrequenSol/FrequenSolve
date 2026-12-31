"""Workflow-scoped execution routing without changing caller-owned sites."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Union

from frequensolve.orchestrator.sites.curvature import positive_count

RANK_ALIASES = {
    "procs_per_node": "ranks_per_node",
    "procs_per_job": "ranks_per_task",
    "procs_per_task": "ranks_per_task",
}


def normalize_rank_options(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return keyword values with legacy process names normalized to ranks."""

    normalized = dict(values)
    for name in ("ranks_per_task", "procs_per_job", "procs_per_task"):
        if normalized.get(name) is not None:
            normalized[name] = positive_count(normalized[name], name)
    for old, new in RANK_ALIASES.items():
        if old not in normalized:
            continue
        old_value = normalized.pop(old)
        if old_value is None:
            continue
        new_value = normalized.get(new)
        if new_value is not None and new_value != old_value:
            raise ValueError(f"Pass either {new!r} or {old!r}, not both")
        normalized[new] = old_value
    return normalized


_EXECUTORS: ContextVar[dict[int, Any]] = ContextVar(
    "frequensolve_executors", default={}
)


def resolve_execution(site: Any) -> Any:
    """Resolve an executor bound to this site in the current workflow context."""
    return _EXECUTORS.get().get(id(site), site)


@contextmanager
def execution_scope(site: Any, executor: Any) -> Iterator[Any]:
    """Route existing and newly constructed problem views through an executor."""
    token = _EXECUTORS.set({**_EXECUTORS.get(), id(site): executor})
    try:
        yield executor
    finally:
        _EXECUTORS.reset(token)


@dataclass(frozen=True)
class PersistentAllocation:
    """An allocation policy owned by ``FWI.run(execution=...)``.

    Resource defaults come from the problem's SLURM site. ``workers`` may be
    an ``AdaptiveWorkers`` configuration. Construction requires no HPC extras;
    opening it requires a site with persistent-session support.

    ``heartbeat_timeout`` is how long the allocation controller's heartbeat
    may stop advancing (client monotonic clock, while Slurm reports the job
    running) before its runs fail. ``"auto"`` uses the site's
    ``scheduler_heartbeat_timeout`` (default 300 s) as configured; seconds
    override it and ``None`` disables it.
    ``cleanup_timeout`` caps draining on normal exit; ``None`` waits while the
    controller is alive. A drain that reaches the cap is left to the lease and
    walltime with a warning rather than cancelled mid-write.
    ``session_command_timeout`` bounds each session filesystem command on the
    login node; ``"auto"`` uses the site's ``session_command_timeout``
    (default 120 s).

    ``reuse`` (a project or a string) adopts a compatible, unattached session
    started earlier with the same ``reuse`` instead of queueing a new
    allocation; ``share=True`` also joins one in use. ``linger`` (seconds or a
    duration such as ``"30m"``; default 0) keeps the allocation that long
    once nothing is attached or running, so the workflow detaches instead of
    releasing it; ``min_time_left`` is the least walltime a reused session
    must have left.
    """

    nodes: Optional[int] = None
    ranks_per_node: Optional[int] = None
    duration: Optional[str] = None
    queue: Optional[str] = None
    workers: Any = None
    lease_timeout: float = 300.0
    startup_timeout: float = 1800.0
    cleanup_timeout: Optional[float] = None
    heartbeat_timeout: Union[float, str, None] = "auto"
    session_command_timeout: Union[float, str] = "auto"
    reuse: Any = None
    linger: Union[float, str] = 0
    share: bool = False
    min_time_left: Union[float, str] = 900.0

    def open(self, site: Any) -> Any:
        factory = getattr(site, "session", None)
        if not callable(factory):
            raise NotImplementedError(
                f"{type(site).__name__} does not support persistent allocation sessions"
            )
        resources = {
            key: value
            for key, value in {
                "nodes": self.nodes,
                "ranks_per_node": self.ranks_per_node,
                "duration": self.duration,
                "queue": self.queue,
            }.items()
            if value is not None
        }
        return factory(
            workers=self.workers,
            lease_timeout=self.lease_timeout,
            startup_timeout=self.startup_timeout,
            cleanup_timeout=self.cleanup_timeout,
            heartbeat_timeout=self.heartbeat_timeout,
            session_command_timeout=self.session_command_timeout,
            reuse=self.reuse,
            linger=self.linger,
            share=self.share,
            min_time_left=self.min_time_left,
            **resources,
        )


@dataclass(frozen=True)
class ExecutionDetails:
    cluster_id: str | None = None
    logical_attempt_id: str | None = None
    provider_job_id: str | None = None
    state: str | None = None
    failure_reason: str | None = None
    requested_resources: Mapping[str, Any] | None = None
    allocated_resources: Mapping[str, Any] | None = None
    partition: str | None = None
    allow_unverified_compute: bool = False
    compatibility_findings: tuple[str, ...] = ()
    partition_catalog_revision: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ExecutionDetails":
        placement = value.get("computePlacement") or {}
        return cls(
            value.get("executionSiteId"),
            value.get("logicalAttemptId"),
            value.get("providerJobId"),
            value.get("executionState"),
            value.get("failureReason"),
            value.get("requestedResources"),
            value.get("allocatedResources"),
            placement.get("partition"),
            placement.get("allowUnverifiedCompute", False),
            tuple(placement.get("compatibilityFindings", [])),
            placement.get("catalogRevision"),
        )


def normalize_execution_state(value: str | None) -> str:
    """Use the same execution vocabulary for submission and status reads."""
    return {
        "PENDING": "queued",
        "SUBMITTED": "queued",
        "QUEUED": "queued",
        "RUNNABLE": "queued",
        "STARTING": "queued",
        "RUNNING": "running",
        "SUCCEEDED": "succeeded",
        "COMPLETED": "succeeded",
        "FAILED": "failed",
        "CANCELED": "canceled",
        "CANCELLED": "canceled",
        "ABORTED": "canceled",
    }.get((value or "").upper(), "queued")
