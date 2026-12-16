"""A scoped observation of the saved result index, independent of transfers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from frequensolve.execution_plan import digest

from .notebook_binding import current_result_digest


@dataclass(frozen=True)
class Publication:
    checked_at: str | None = None
    archived: int | None = None
    total: int | None = None

    @classmethod
    def unconfirmed(cls) -> Publication:
        return cls(datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _archives(response: dict, plan: dict) -> tuple[int, int]:
    """Cloud authenticates the manifest. Bind its projection to this exact read."""
    head, result = response["head"], response["results"]
    expected = plan["head"]
    rows, frequencies = plan["plan"]["rows"], result["frequencies"]
    if (
        response.get("error")
        or head["status"] != "executed"
        or any(
            head[k] != expected[k]
            for k in ("owner", "plan_id", "revision", "execution_id")
        )
        or type(head["revision"]) is not int
        or type(result["plan_revision"]) is not int
        or current_result_digest(response, plan) is None
        or result["input_digest"] != plan["input_digest"]
        or result["digest"]
        != digest({k: v for k, v in result.items() if k != "digest"})
        or result["combined_packed_product"] is not None
        or result["version"] != "frequency-execution-results.v1"
        or result["representation"] != "per-frequency-native-archives.v1"
        or not isinstance(rows, list)
        or not isinstance(frequencies, list)
        or not 1 <= len(rows) <= 96
        or len(frequencies) != len(rows)
    ):
        raise ValueError("Unconfirmed result binding")
    archived = 0
    for i, (row, item) in enumerate(zip(rows, frequencies)):
        if (
            type(item["frequency_index"]) is not int
            or item["frequency_index"] != i
            or type(row["frequency_index"]) is not int
            or row["frequency_index"] != i
            or row["frequency"] != item["frequency"]
            or item["state"] not in ("completed", "failed", "canceled", "not_started")
        ):
            raise ValueError("Unconfirmed result frequency")
        archive = item["archive"]
        if archive is None:
            if item["state"] == "completed":
                raise ValueError("Missing completed archive")
            continue
        # A failed scientific result can still have a published diagnostic archive.
        if (
            item["state"] == "not_started"
            or archive["version"] != "frequency-output-archive.v1"
            or type(archive["file_count"]) is not int
            or not 3 <= archive["file_count"] <= 2003
            or archive["identity"]["execution_id"] != expected["execution_id"]
            or archive["identity"]["plan_digest"] != result["plan_digest"]
            or type(archive["identity"]["frequency_index"]) is not int
            or archive["identity"]["frequency_index"] != i
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", archive["snapshot_digest"])
        ):
            raise ValueError("Unconfirmed result archive")
        archived += 1
    return archived, len(rows)


def observe_publication(view: dict, fetch: Callable[[dict], dict]) -> Publication:
    """Read only the owned index. The service's 'available' flag concerns writes."""
    try:
        plan, ids = view["plan"], view["project_identity"]
        head = plan["head"]
        owner = {key: ids[key] for key in ("project_key", "project_id")}
        args = {
            **owner,
            "plan_id": ids["plan_id"],
            "execution_id": head["execution_id"],
        }
        if (
            not all(isinstance(v, str) and v for v in args.values())
            or head["owner"] != owner
            or head["plan_id"] != args["plan_id"]
            or type(head["revision"]) is not int
            or head["revision"] < 1
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", plan["plan"]["digest"])
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", plan["input_digest"])
        ):
            return Publication()
    except (KeyError, TypeError):
        return Publication()
    try:
        response = fetch(args)
    except Exception:
        # Keep progress available when the grant or transport fails. Never echo it.
        return Publication.unconfirmed()
    try:
        archived, total = _archives(response, plan)
    except (KeyError, TypeError, ValueError, AttributeError):
        return Publication.unconfirmed()
    return Publication(
        datetime.now(timezone.utc).isoformat(timespec="seconds"), archived, total
    )
