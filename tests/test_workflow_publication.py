"""Progress uses the existing read grant, even when publication is uncertain."""

import json
from copy import deepcopy
from datetime import datetime, timedelta

import anyio
import pytest
from mcp import Client

from frequensolve.execution_plan import digest
from frequensolve.workflow import CONTRACT
from frequensolve.workflow.client import WorkflowClient, create_project
from frequensolve.workflow.publication import observe_publication
from frequensolve.workflow.server import build_server
from tests.test_workflow import auth, tokens
from tests.test_workflow_presentation import view


def saved(owner):
    data = view()
    plan = data["plan"]
    plan["head"]["owner"] = owner
    data["project_identity"] = {**owner, "plan_id": "fake-plan"}
    rows = [{"frequency_index": i, "frequency": f} for i, f in enumerate(("2", "20"))]
    plan["plan"]["rows"] = rows
    results = {
        "version": "frequency-execution-results.v1",
        "representation": "per-frequency-native-archives.v1",
        "combined_packed_product": None,
        "plan_id": "fake-plan",
        "plan_revision": 3,
        "execution_id": "fake-run",
        "plan_digest": plan["plan"]["digest"],
        "input_digest": plan["input_digest"],
        "frequencies": [
            {
                **row,
                "state": "failed",
                "archive": {
                    "version": "frequency-output-archive.v1",
                    "identity": {
                        "frequency_index": row["frequency_index"],
                        "execution_id": "fake-run",
                        "plan_digest": plan["plan"]["digest"],
                    },
                    "file_count": 3,
                    "snapshot_digest": "sha256:" + "a" * 64,
                },
            }
            for row in rows
        ],
    }
    # available describes the writer. History can remain readable without it.
    return data, {
        "available": False,
        "head": deepcopy(plan["head"]),
        "results": results,
    }


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("successful", 2),
        ("retained", 2),
        ("partial", 1),
        ("empty", 0),
        ("revoked", None),
        ("transport", None),
        ("incomplete", None),
    ],
)
def test_progress_only_checks_publication(tmp_path, mode, expected):
    project = create_project(tmp_path, "study", "Saved study")
    owner = {k: project[k] for k in ("project_key", "project_id")}
    state, response = saved(owner)
    result = response["results"]
    if mode == "successful":
        state["plan"]["execution"].update(outcome="SUCCEEDED", phase="settled")
        for row in result["frequencies"]:
            row["state"] = "completed"
    if mode == "incomplete":
        result["frequencies"].pop()
    if mode in ("partial", "empty"):
        for row in result["frequencies"][1 if mode == "partial" else 0 :]:
            row["archive"] = None
    result["digest"] = digest(result)
    response["result_location"] = {
        "bucket": "private-bucket",
        "result_s3_prefix": "secret",
    }
    connection = auth(
        tmp_path, lambda *_a, **_k: pytest.fail("Unexpected OAuth request")
    )
    connection.save(tokens(connection.connection))
    calls = []

    def request(_url, payload, **kwargs):
        op = payload["operation"]
        calls.append((op, payload["arguments"]))
        if op == "plan_get":
            value = state["plan"]
        elif op == "study_get":
            value = {"study": state["study"]}
        elif op == "credit_history":
            value = {
                "credit_history": {
                    "cursor": None,
                    "observations": [
                        {
                            "operation_id": "private-operation",
                            "phase": "settling",
                            "purpose": "execution",
                            "reconciliation": "pending",
                            "captured_credits": None,
                        }
                    ],
                }
            }
        elif op == "plan_results":
            if mode == "revoked":
                return {"ok": False, "version": CONTRACT, "error": "private-denial"}
            if mode == "transport":
                raise TimeoutError("private-diagnostic")
            value = response
        else:
            pytest.fail("Unexpected operation")
        return {"ok": True, "version": CONTRACT, "value": value}

    async def run():
        server = build_server(
            WorkflowClient(connection, request=request),
            {"root": tmp_path},
            "https://example.test",
        )
        async with Client(server, cache=None) as client:
            reply = await client.call_tool(
                "workflow_present",
                {
                    "request": {
                        "root_id": "root",
                        "local_project": "study",
                        "plan_id": "fake-plan",
                        "chapter": "progress",
                    }
                },
            )
            assert not reply.is_error
            assert reply.structured_content["ok"]
            return reply.structured_content

    reply = anyio.run(run)
    ids = state["project_identity"]
    assert calls == [
        (name, ids) for name in ("plan_get", "study_get", "credit_history")
    ] + [("plan_results", {**ids, "execution_id": "fake-run"})]
    for sensitive in (
        *owner.values(),
        "fake-plan",
        "fake-run",
        "private-",
        "opaque-access",
        "secret",
    ):
        assert sensitive not in json.dumps(reply)
    output, payload = reply["narrative"], json.loads(reply["payload"])
    observation = payload["result_publication"]
    assert observation["index"] == ("published" if expected is not None else "unknown")
    assert observation["archived_frequencies"] == expected
    assert observation["total_frequencies"] == (2 if expected is not None else None)
    assert datetime.fromisoformat(observation["checked_at"]).utcoffset() == timedelta()
    assert observation["checked_at"] in output
    assert observation["download_eligibility"] == "unknown"
    assert not observation["retrieval_attempted"] and not payload["paid_request_sent"]
    if mode == "successful":
        assert "SUCCEEDED" in output and "settled" in output
    else:
        assert "FAILED" in output and "settling" in output
    assert (
        "Current worker activity | Unknown" in output
        and "Chargebee remains authoritative" in output
    )
    if expected is None:
        assert "retry the results list" in output
    else:
        assert f"{expected} of 2 frequencies" in output


@pytest.mark.parametrize(
    "change",
    [
        "head",
        "digest",
        "plan",
        "execution",
        "revision",
        "input",
        "frequency",
        "archive",
        "order",
        "partial",
        "not_started",
        "completed",
    ],
)
def test_inconsistent_or_partial_index_never_confirms_publication(change):
    data, response = saved({"project_key": "example", "project_id": "project"})
    result = response["results"]
    rows = result["frequencies"]
    if change == "head":
        response["head"]["owner"]["project_id"] = "wrong"
    elif change == "plan":
        result["plan_id"] = "different"
    elif change == "execution":
        result["execution_id"] = "different"
    elif change == "revision":
        result["plan_revision"] = 4
    elif change == "input":
        result["input_digest"] = "sha256:" + "2" * 64
    elif change == "frequency":
        rows[1]["frequency"] = "7"
    elif change == "archive":
        rows[1]["archive"]["identity"]["execution_id"] = "stale"
    elif change == "order":
        rows.reverse()
    elif change == "not_started":
        rows[1]["state"] = "not_started"
    elif change == "completed":
        rows[1].update(state="completed", archive=None)
    elif change == "partial":
        del rows[1]["archive"]
    result["digest"] = digest(result) if change != "digest" else "sha256:" + "0" * 64
    observation = observe_publication(data, lambda _: response)
    assert observation.checked_at and observation.total is None


@pytest.mark.parametrize(
    "change", ["project_id", "project_key", "execution_id", "plan_id", "input_digest"]
)
def test_unknown_binding_never_attempts_the_read(change):
    data, _ = saved({"project_key": "example", "project_id": "project"})
    if change == "input_digest":
        del data["plan"][change]
    elif change == "execution_id":
        del data["plan"]["head"][change]
    else:
        data["project_identity"][change] = "foreign"
    observation = observe_publication(data, lambda _: pytest.fail("No exact run"))
    assert observation.checked_at is None and observation.archived is None


def test_adapter_exception_keeps_private_diagnostics_out_of_progress():
    data, _ = saved({"project_key": "example", "project_id": "project"})

    def denied(_arguments):
        raise RuntimeError("private grant failure")

    observation = observe_publication(data, denied)
    assert observation.checked_at and observation.total is None
    assert "private" not in repr(observation)
