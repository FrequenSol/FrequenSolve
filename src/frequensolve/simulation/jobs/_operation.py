"""Single-task jobs whose results are operation artifacts rather than traces."""

from __future__ import annotations

from abc import abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .base import BaseJob
from .run_state import SkipPolicy, TaskRunPlan


class OperationJob(BaseJob):
    """Single result product and run-state handling shared by passive and travel-time jobs."""

    frequency_independent = True
    supports_trace_packing = False

    @property
    @abstractmethod
    def result_hdf5_file(self) -> Path:
        """The primary numerical result of this operation."""

    @property
    @abstractmethod
    def result_manifest_file(self) -> Path:
        """Manifest committed when the operation completed."""

    @abstractmethod
    def results_exist(self) -> bool:
        """Check whether the operation's result is readable."""

    @abstractmethod
    def _remove_result_products(self) -> bool:
        """Clear any incomplete products before a new attempt."""

    def is_task_current(
        self,
        task: int,
        *,
        state: Optional[Mapping[str, Any]] = None,
        manifest: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Return whether the one frequency-independent task is current."""

        if task != 1 or not self.results_exist():
            return False
        state = self.run_state() if state is None else state
        if state.get("fingerprint") != self.fingerprint():
            return False
        if state.get("status") not in {"completed", "skipped"}:
            return False
        expected = self.task_fingerprint(1)
        for record in self._state_task_records(state):
            if self._task_number_from_record(record) != 1:
                continue
            if record.get("fingerprint") not in {None, expected}:
                continue
            return self._normalized_task_status(record.get("status")) == "succeeded"
        return False

    def current_tasks(self) -> list[int]:
        """Return ``[1]`` when the operation product matches this job."""

        return [1] if self.is_task_current(1) else []

    def is_run_current(self) -> bool:
        """Return whether the local operation product and run state are current."""

        return self.is_task_current(1)

    def plan_tasks(
        self,
        *,
        skip_policy: Any = None,
        reuse: bool = False,
        force: bool = False,
        apply: bool = False,
        residual: Optional[float] = None,
        ignore_solver_options: Optional[bool] = None,
    ) -> TaskRunPlan:
        """Plan the single operation task without trace-shard reuse."""

        policy = SkipPolicy.from_value(
            skip_policy,
            residual=residual,
            ignore_solver_options=ignore_solver_options,
            reuse=False,
        )
        force = bool(force or policy.force)
        current = not force and self.is_task_current(1)
        records = []
        if current:
            records.append(
                {
                    "task": 1,
                    "status": "current",
                    "duration_seconds": 0.0,
                    "fingerprint": self.task_fingerprint(1),
                    "compatibility_fingerprint": self.task_policy_fingerprint(
                        1, SkipPolicy.compatible()
                    ),
                    "path": str(self.result_hdf5_file),
                }
            )
        removed = False
        if apply and not current:
            removed = self._remove_result_products()
        return TaskRunPlan(
            {
                "pending_indices": [] if current else [0],
                "strict_current_tasks": [1] if current else [],
                "current_tasks": [1] if current else [],
                "reused_tasks": [],
                "accepted_tasks": [],
                "accepted_failed_tasks": [],
                "skipped_task_records": records,
                "skip_policy": policy,
                "removed_stale_outputs": removed,
            }
        )

    def task_run_plan(self, **kwargs: Any) -> TaskRunPlan:
        """Apply and return the single-task execution plan."""

        return self.plan_tasks(apply=True, **kwargs)

    def write_run_state(self, status: str = "completed", **extra: Any) -> Path:
        """Write run state keyed to the operation HDF5 product."""

        self._result_path.mkdir(parents=True, exist_ok=True)
        extra = dict(extra)
        task_results = self._as_records(extra.pop("tasks", None))
        result = dict(self._task_record_by_task(task_results).get(1, {}))
        task_status = self._normalized_task_status(result.get("status"))
        product_exists = self.results_exist()
        if task_status is None:
            task_status = (
                "succeeded"
                if status in {"completed", "skipped"} and product_exists
                else "not_run"
            )
        elif task_status == "succeeded" and not product_exists:
            task_status = "failed"
        row: Dict[str, Any] = {
            "task": 1,
            "frequency": None,
            "status": task_status,
            "complete": task_status == "succeeded" and product_exists,
            "fingerprint": self.task_fingerprint(1),
            "compatibility_fingerprint": self.task_policy_fingerprint(
                1, SkipPolicy.compatible()
            ),
            "path": str(self.result_hdf5_file),
            "exists": product_exists,
        }
        for key in (
            "duration_seconds",
            "returncode",
            "n_ranks",
            "ranks",
            "threads_per_rank",
            "n_threads",
            "threads",
            "outputs_manifest",
            "artifacts",
        ):
            if key in result:
                row[key] = result[key]
        payload = {
            "schema": "frequensolve-python-run-1",
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fingerprint": self.fingerprint(),
            "fingerprint_payload": self.fingerprint_payload(),
            "tasks": [row],
            "task_summary": {
                "total": 1,
                "complete": int(row["complete"]),
                "succeeded": int(task_status == "succeeded"),
                "failed": int(task_status == "failed"),
                "not_run": int(task_status == "not_run"),
            },
            "outputs": {
                getattr(self, "product_key", self.workflow): [
                    {
                        "path": str(self.result_manifest_file),
                        "exists": self.result_manifest_file.is_file(),
                    },
                    {
                        "path": str(self.result_hdf5_file),
                        "exists": self.result_hdf5_file.is_file(),
                    },
                ]
            },
        }
        if task_results:
            payload["task_results"] = task_results
        payload.update(extra)
        self._write_json_file(self.run_state_file, payload)
        return self.run_state_file

    def frequency_status(self) -> Any:
        """Return the single workflow status row with no synthetic frequency."""

        state = self.run_state()
        current = self.is_task_current(1, state=state)
        records = self._state_task_records(state)
        status = "succeeded" if current else "not_run"
        metadata = dict(records[0]) if records else {}
        if (
            records
            and self._normalized_task_status(records[0].get("status")) == "failed"
        ):
            status = "failed"
        return [
            {
                "task": 1,
                "frequency": None,
                "status": status,
                "trace_file": self.result_hdf5_file,
                "result_file": self.result_hdf5_file,
                "trace_exists": self.result_hdf5_file.is_file(),
                "current": current,
                "duration_seconds": metadata.get("duration_seconds"),
                "metadata": metadata,
            }
        ]
