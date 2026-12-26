"""Bind a solver-backed release to the runner, images and reports in its archive.

The dispatch validator checks the requested commits and run. This additional
check covers the files from that run, including the image that actually ran
pytest. The outer release archive digest remains the trust boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

MEMBERS = (
    "docker-dispatch-evidence.json",
    "frequensolve-test-evidence.json",
    "frequensolver-identity.json",
    "runner-capacity.json",
    "runtime-imports.json",
    "test-imports.json",
    "junit.xml",
    "coverage.xml",
    "coverage.json",
    "fig_comparison.html",
)
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
MACHINES = {"amd64": {"amd64", "x86_64"}, "arm64": {"arm64", "aarch64"}}
PYTHON = "/home/FS_user/app/FrequenSolve/.venv/bin/python3"


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(f"installed validation failed for {what}")


def _exact(left: Any, right: Any) -> bool:
    # JSON false and 0 compare equal in Python. Exit codes must stay integers.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def _read(path: Path) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), path.name)
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return result


def _checksum(path: Path) -> str:
    _require(
        path.is_file() and not path.is_symlink() and path.stat().st_size > 0, path.name
    )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive(n: object) -> bool:
    return type(n) is int and n > 0


def _instant(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    _require(result.tzinfo is not None, "timezone")
    return result


def _imports(
    report: dict[str, Any],
    job: dict[str, Any],
    image: str,
    parent: str | None,
) -> dict[str, Any]:
    arch = job["architecture"]
    _require(
        report["schemaVersion"] == "frequensolve-sdk-imports/v1"
        and _exact(report["job"], job)
        and report["imageId"] == image
        and report["parentImageId"] == parent
        and report["architecture"] == report["engineArchitecture"] == arch
        and _exact(report["containerExitCode"], 0),
        "import image, job or platform",
    )
    result = report["result"]
    _require(
        result["interpreter"] == PYTHON
        and result["architecture"] in MACHINES[arch]
        and re.fullmatch(r"3\.\d+\.\d+", result["python"]) is not None
        and _exact(
            result["checks"],
            {
                name: {"exitCode": 0, "signal": None}
                for name in ("cipher", "paramiko", "sdkSsh")
            },
        ),
        "installed Python and SSH imports",
    )
    required = ["frequensolve", "cryptography", "paramiko"]
    if parent is not None:
        required.extend(["numpy", "matplotlib", "pytest-mpl", "xarray", "dask"])
    _require(
        all(
            isinstance(result["packages"][name], str)
            and result["packages"][name].strip()
            for name in required
        )
        and isinstance(result["cryptographyWheelTags"], list)
        and bool(result["cryptographyWheelTags"])
        and all(
            isinstance(tag, str) and tag.strip()
            for tag in result["cryptographyWheelTags"]
        ),
        "installed package versions and wheel tags",
    )
    return result


def _check_reports(root: Path, heavy: dict[str, Any]) -> None:
    suite = heavy["pytest"]
    coverage = suite["coverage"]
    _require(
        heavy["selection"]["testProfile"] == "source"
        and heavy["selection"]["deselectedTests"] == []
        and suite["junit"]["path"] == "junit.xml"
        and suite["visual"]["path"] == "fig_comparison.html"
        and coverage["path"] == "coverage.xml"
        and coverage["jsonPath"] == "coverage.json"
        and coverage["jsonPresent"] is True
        and coverage["scopeValid"] is True
        and _exact(coverage["ratchet"], {"status": "passed", "exitCode": 0}),
        "source profile, report paths or coverage ratchet",
    )
    totals = _read(root / "coverage.json")["totals"]
    rates = coverage["rates"]
    for name, key in (
        ("linesValid", "num_statements"),
        ("linesCovered", "covered_lines"),
        ("branchesValid", "num_branches"),
        ("branchesCovered", "covered_branches"),
    ):
        _require(_exact(totals[key], rates[name]), f"coverage.json {key}")


def validate_installed_run(
    path: Path,
    heavy: dict[str, Any],
    release_evidence: Path | None = None,
) -> None:
    """Check the explicit no-push suite after ordinary heavy-report validation."""
    root = path.parent
    _require(
        not root.is_symlink() and path.name == "frequensolve-test-evidence.json",
        "report path",
    )
    alternate = root / "solver-identity.json"
    _require(
        not alternate.exists() and not alternate.is_symlink(),
        "ambiguous solver identity",
    )
    envelope = _read(root / "validation-environment.json")
    _require(
        envelope.get("schemaVersion") == "frequensolve-validation-environment/v1",
        "schema",
    )
    _require(
        envelope.get("sha256") == {name: _checksum(root / name) for name in MEMBERS},
        "report checksums",
    )
    dispatch = _read(root / "docker-dispatch-evidence.json")
    identity = _read(root / "frequensolver-identity.json")
    capacity = _read(root / "runner-capacity.json")
    runtime = _read(root / "runtime-imports.json")
    test = _read(root / "test-imports.json")
    try:
        job = envelope["job"]
        _require(
            _positive(job["runId"])
            and _positive(job["attempt"])
            and job["os"] == "Linux"
            and job["architecture"] in MACHINES
            and re.fullmatch("[0-9a-f]{64}", job["runnerNameSha256"]) is not None
            and capacity["schemaVersion"]
            == "frequensolve-validation-runner-capacity/v1"
            and _exact(capacity["job"], job)
            and all(
                _positive(capacity[key])
                for key in (
                    "affinityLogicalCpus",
                    "affinityPhysicalCores",
                    "availablePhysicalCores",
                    "availableMemoryBytes",
                    "requiredPhysicalCores",
                )
            )
            and capacity["affinityLogicalCpus"]
            >= capacity["affinityPhysicalCores"]
            >= capacity["availablePhysicalCores"]
            >= capacity["requiredPhysicalCores"]
            >= 16,
            "native runner capacity",
        )
        base, derived = envelope["runtimeImageId"], envelope["testImageId"]
        _require(
            base != derived
            and all(IMAGE_ID.fullmatch(value) for value in (base, derived))
            and _exact(
                heavy["validation"],
                {
                    "runId": job["runId"],
                    "attempt": job["attempt"],
                    "testImageId": derived,
                },
            )
            and dispatch["runId"] == job["runId"]
            and dispatch["requestId"] == envelope["requestId"]
            and dispatch["sourceCommit"]
            == envelope["imageTag"]
            == dispatch["workflowCommit"]
            and dispatch["disablePush"] is True
            and dispatch["frequensolveCommit"] == heavy["source"]["commit"]
            and dispatch["sauceCommit"] == identity["git_commit"],
            "dispatch, image or run identity",
        )
        first = _imports(runtime, job, base, None)
        second = _imports(test, job, derived, base)
        _require(
            first["python"] == second["python"]
            and first["packages"]["frequensolve"] == second["packages"]["frequensolve"]
            and _instant(runtime["observedAt"])
            <= _instant(test["observedAt"])
            <= _instant(heavy["generatedAt"]),
            "image sequence or installed SDK version",
        )
        _check_reports(root, heavy)
        if release_evidence is not None:
            release = _read(release_evidence)
            _require(
                _exact(release["dockerTestEvidence"], heavy)
                and _exact(release["dockerDispatchEvidence"], dispatch)
                and identity["build_id"]
                == release.get("solverBuildId", release.get("frequensolverBuildId")),
                "sealed release summaries",
            )
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("missing or malformed installed-run evidence") from exc
