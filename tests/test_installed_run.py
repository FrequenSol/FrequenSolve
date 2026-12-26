"""Mutation tests for the solver-backed no-push archive."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.validate_installed_run import validate_installed_run
from tests.test_testing_posture_tools import (
    COMMIT,
    _release_evidence,
    _write_heavy_test_artifacts,
)

RUNTIME = "sha256:" + "a" * 64
TEST = "sha256:" + "b" * 64
JOB = {
    "runId": 789,
    "attempt": 1,
    "os": "Linux",
    "architecture": "amd64",
    "runnerNameSha256": "e" * 64,
}
HEAVY = "frequensolve-test-evidence.json"
ENVIRONMENT = "validation-environment.json"


def _imports(image, parent=None):
    return {
        "schemaVersion": "frequensolve-sdk-imports/v1",
        "imageId": image,
        "parentImageId": parent,
        "architecture": "amd64",
        "engineArchitecture": "amd64",
        "containerExitCode": 0,
        "observedAt": "2026-09-10T12:00:00+00:00",
        "job": JOB.copy(),
        "result": {
            "architecture": "x86_64",
            "interpreter": "/home/FS_user/app/FrequenSolve/.venv/bin/python3",
            "python": "3.12.13",
            "packages": {
                name: "1.2.3"
                for name in (
                    "cryptography",
                    "paramiko",
                    "frequensolve",
                    "matplotlib",
                    "numpy",
                    "pytest-mpl",
                    "dask",
                    "xarray",
                )
            },
            "cryptographyWheelTags": ["cp311-abi3-manylinux_2_34_x86_64"],
            "checks": {
                name: {"exitCode": 0, "signal": None}
                for name in ("cipher", "paramiko", "sdkSsh")
            },
        },
    }


def _seal(root: Path):
    target = root / ENVIRONMENT
    record = json.loads(target.read_text())
    record["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.iterdir()
        if p != target
    }
    target.write_text(json.dumps(record))


def _archive(root: Path) -> dict:
    release = _release_evidence()
    heavy = release["dockerTestEvidence"]
    heavy["validation"] = {"runId": 789, "attempt": 1, "testImageId": TEST}
    heavy["generatedAt"] = "2026-09-10T12:02:00+00:00"
    heavy["selection"].update(testProfile="source", deselectedTests=[])
    heavy["pytest"]["coverage"].update(
        jsonPath="coverage.json",
        jsonPresent=True,
        scopeValid=True,
        ratchet={"status": "passed", "exitCode": 0},
    )
    _write_heavy_test_artifacts(root, heavy)
    data = {
        HEAVY: heavy,
        "docker-dispatch-evidence.json": release["dockerDispatchEvidence"],
        "frequensolver-identity.json": {
            "schema": "fs-solver-identity-1",
            "product": "FS_solver",
            "version": release["solverVersion"],
            "build_id": release["solverBuildId"],
            "git_commit": release["solverGitCommit"],
        },
        "runner-capacity.json": {
            "schemaVersion": "frequensolve-validation-runner-capacity/v1",
            "job": JOB.copy(),
            "availablePhysicalCores": 16,
            "requiredPhysicalCores": 16,
            "affinityLogicalCpus": 32,
            "affinityPhysicalCores": 16,
            "availableMemoryBytes": 2**36,
        },
        "coverage.json": {
            "totals": {
                "num_statements": 10000,
                "covered_lines": 7203,
                "num_branches": 10000,
                "covered_branches": 5520,
            }
        },
        "runtime-imports.json": _imports(RUNTIME),
        "test-imports.json": _imports(TEST, RUNTIME),
        ENVIRONMENT: {
            "schemaVersion": "frequensolve-validation-environment/v1",
            "job": JOB.copy(),
            "runtimeImageId": RUNTIME,
            "testImageId": TEST,
            "imageTag": release["dockerImageTag"],
            "requestId": release["dockerRequestId"],
        },
    }
    for name, value in data.items():
        (root / name).write_text(json.dumps(value))
    _seal(root)
    return release


def _validate(root: Path, release: Path | None = None):
    path = root / HEAVY
    validate_installed_run(path, json.loads(path.read_text()), release)


def test_installed_release_command_checks_the_retained_reports(tmp_path):
    root = tmp_path / "evidence"
    root.mkdir()
    release = _archive(root)
    sealed = tmp_path / "release.json"
    sealed.write_text(json.dumps(release))
    cli = [
        sys.executable,
        str(
            Path(__file__).resolve().parents[1]
            / "scripts/validate_heavy_test_evidence.py"
        ),
        str(root / HEAVY),
        "--commit",
        COMMIT,
        "--installed-run",
    ]
    subprocess.run(cli, check=True)
    subprocess.run([*cli, "--release-evidence", str(sealed)], check=True)
    (root / ENVIRONMENT).unlink()
    result = subprocess.run(cli, text=True, capture_output=True)
    assert result.returncode != 0 and ENVIRONMENT in result.stderr


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        ("docker-dispatch-evidence.json", "runId", 790),
        ("docker-dispatch-evidence.json", "requestId", "other"),
        ("docker-dispatch-evidence.json", "disablePush", False),
        ("docker-dispatch-evidence.json", "sauceCommit", "f" * 40),
        ("docker-dispatch-evidence.json", "frequensolveCommit", "b" * 40),
        (ENVIRONMENT, "imageTag", "e" * 40),
        (ENVIRONMENT, "testImageId", RUNTIME),
        ("runner-capacity.json", "job.attempt", 2),
        ("runner-capacity.json", "job.runnerNameSha256", "0" * 64),
        ("runner-capacity.json", "requiredPhysicalCores", 8),
        ("runner-capacity.json", "availablePhysicalCores", 15),
        ("runner-capacity.json", "availableMemoryBytes", False),
        ("test-imports.json", "parentImageId", None),
        ("test-imports.json", "result.checks.cipher.exitCode", 132),
        ("test-imports.json", "result.checks.paramiko.exitCode", False),
        ("test-imports.json", "result.checks.sdkSsh.signal", 4),
        ("test-imports.json", "result.packages.pytest-mpl", None),
        ("test-imports.json", "result.packages.frequensolve", "1.0.0"),
        ("test-imports.json", "observedAt", "2026-09-10T13:00:00+00:00"),
        ("runtime-imports.json", "containerExitCode", 125),
        ("runtime-imports.json", "engineArchitecture", "arm64"),
        ("runtime-imports.json", "result.architecture", "aarch64"),
        ("runtime-imports.json", "result.cryptographyWheelTags", []),
        ("runtime-imports.json", "result.packages.paramiko", None),
        (HEAVY, "selection.testProfile", "published-runtime"),
        (HEAVY, "validation.attempt", True),
        (HEAVY, "validation.testImageId", RUNTIME),
        (HEAVY, "pytest.junit.path", "elsewhere.xml"),
        (HEAVY, "pytest.coverage.scopeValid", False),
        (HEAVY, "pytest.coverage.ratchet.status", "failed"),
        ("coverage.json", "totals.covered_lines", 7204),
        ("coverage.json", "totals.covered_branches", 5521),
    ],
)
def test_inconsistent_evidence_with_recomputed_hashes_fails(
    tmp_path, file, field, value
):
    _archive(tmp_path)
    path = tmp_path / file
    item = json.loads(path.read_text())
    keys = field.split(".")
    target = item
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    path.write_text(json.dumps(item))
    _seal(tmp_path)
    with pytest.raises(ValueError):
        _validate(tmp_path)


@pytest.mark.parametrize(
    "filename",
    [
        "junit.xml",
        "coverage.xml",
        "fig_comparison.html",
        "coverage.json",
        "docker-dispatch-evidence.json",
    ],
)
def test_replaced_report_fails(tmp_path, filename):
    _archive(tmp_path)
    path = tmp_path / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksums"):
        _validate(tmp_path)


@pytest.mark.parametrize(
    "alternative", ["symlink", "missing", "empty", "duplicate-identity"]
)
def test_invalid_member_fails(tmp_path, alternative):
    _archive(tmp_path)
    path = tmp_path / "runner-capacity.json"
    if alternative == "duplicate-identity":
        (tmp_path / "solver-identity.json").write_text("{}")
    elif alternative == "empty":
        path.write_text("")
    else:
        path.unlink()
        if alternative == "symlink":
            path.symlink_to(tmp_path / "test-imports.json")
    with pytest.raises(ValueError):
        _validate(tmp_path)


@pytest.mark.parametrize(
    "name", ["dockerTestEvidence", "dockerDispatchEvidence", "solverBuildId"]
)
def test_mixed_release_and_artifact_fails(tmp_path, name):
    root = tmp_path / "evidence"
    root.mkdir()
    release = _archive(root)
    sealed = tmp_path / "sealed.json"
    release[name] = "another run"
    sealed.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="sealed release summaries"):
        _validate(root, sealed)
