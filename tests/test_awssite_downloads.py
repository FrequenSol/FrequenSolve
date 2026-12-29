import base64
import hashlib
import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("boto3")
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError

from frequensolve.imaging import ImageKernelJob
from frequensolve.orchestrator.sites.aws.aws import AWSSite
from frequensolve.orchestrator.sites.base import POSTPROCESS_ARTIFACT_ROLES, JobStatus
from frequensolve.seismic.receivers import ReceiverComponent, ReceiverNode
from frequensolve.simulation.artifact_contract import ArtifactRecord, ArtifactRequest
from frequensolve.simulation.jobs import BaseJob
from frequensolve.simulation.outputs import JobOutputs


class FakePaginator:
    def __init__(self, client):
        self.client = client

    def paginate(self, Bucket, Prefix):
        self.client.paginate_calls.append({"Bucket": Bucket, "Prefix": Prefix})
        contents = [
            {"Key": key}
            for key in sorted(self.client.objects)
            if key.startswith(Prefix)
        ]
        return [{"Contents": contents}]


class FakeS3Client:
    def __init__(self, objects, *, failures=None):
        self.objects = objects
        self.downloads = []
        self.head_calls = []
        self.paginate_calls = []
        self.failures = list(failures or [])

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator(self)

    def head_object(self, Bucket, Key):
        self.head_calls.append({"Bucket": Bucket, "Key": Key})
        if self.failures:
            raise self.failures.pop(0)
        if Key not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "Not found"}},
                "HeadObject",
            )
        return {}

    def download_file(self, bucket, key, filename):
        self.downloads.append({"Bucket": bucket, "Key": key, "Filename": filename})
        if key not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "Not found"}},
                "GetObject",
            )
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_text(self.objects[key])


def make_site(s3_client):
    site = AWSSite.__new__(AWSSite)
    site.s3_client = s3_client
    site.config = SimpleNamespace(s3_bucket="bucket")
    return site


def test_get_downloads_single_s3_object_without_forcing_prefix(tmp_path):
    s3_client = FakeS3Client({"path/to/file.json": "{}"})
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )

    site.get("s3://bucket/path/to/file.json", tmp_path / "downloads")

    assert (tmp_path / "downloads" / "file.json").read_text() == "{}"
    assert s3_client.downloads == [
        {
            "Bucket": "bucket",
            "Key": "path/to/file.json",
            "Filename": str(tmp_path / "downloads" / "file.json"),
        }
    ]
    assert s3_client.paginate_calls == []


def test_get_falls_back_to_prefix_download_when_exact_object_is_missing(tmp_path):
    s3_client = FakeS3Client(
        {
            "path/to/results/a.txt": "a",
            "path/to/results/nested/b.txt": "b",
        }
    )
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )

    site.get("s3://bucket/path/to/results", tmp_path / "downloads")

    assert (tmp_path / "downloads" / "a.txt").read_text() == "a"
    assert (tmp_path / "downloads" / "nested" / "b.txt").read_text() == "b"
    assert s3_client.paginate_calls == [
        {"Bucket": "bucket", "Prefix": "path/to/results/"}
    ]


def test_get_reports_missing_object_or_prefix_without_private_key(tmp_path):
    s3_client = FakeS3Client({})
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    private_path = "s3://bucket/accounts/private-user/missing-result"

    with pytest.raises(FileNotFoundError) as exc_info:
        site.get(private_path, tmp_path / "downloads")

    assert "No S3 objects matched" in str(exc_info.value)
    assert "private-user" not in str(exc_info.value)


def test_get_refreshes_expired_credentials_once_then_downloads(tmp_path):
    expired = ClientError(
        {"Error": {"Code": "ExpiredToken", "Message": "private token"}},
        "HeadObject",
    )
    s3_client = FakeS3Client({"path/result.json": "{}"}, failures=[expired])
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    refreshes = []
    site.cognito_auth = object()
    site._refresh_s3_credentials = lambda: refreshes.append(True)

    site.get("s3://bucket/path/result.json", tmp_path / "downloads")

    assert refreshes == [True]
    assert (tmp_path / "downloads" / "result.json").read_text() == "{}"


def test_get_refreshes_when_head_object_masks_expired_credentials(tmp_path):
    masked_expiry = ClientError(
        {"Error": {"Code": "400", "Message": "private provider detail"}},
        "HeadObject",
    )
    s3_client = FakeS3Client({"path/result.json": "{}"}, failures=[masked_expiry])
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    refreshes = []
    site.cognito_auth = object()
    site._refresh_s3_credentials = lambda: refreshes.append(True)

    site.get("s3://bucket/path/result.json", tmp_path / "downloads")

    assert refreshes == [True]
    assert (tmp_path / "downloads" / "result.json").read_text() == "{}"


def test_get_stops_after_one_refresh_and_sanitizes_provider_failure(tmp_path):
    failures = [
        ClientError(
            {"Error": {"Code": "ExpiredToken", "Message": "first secret"}},
            "HeadObject",
        ),
        ClientError(
            {"Error": {"Code": "ExpiredToken", "Message": "second secret"}},
            "HeadObject",
        ),
    ]
    site = make_site(FakeS3Client({}, failures=failures))
    site.cognito_auth = object()
    refreshes = []
    site._refresh_s3_credentials = lambda: refreshes.append(True)

    with pytest.raises(RuntimeError, match="AWS error code ExpiredToken") as exc_info:
        site.get(
            "s3://bucket/accounts/private-user/result.json",
            tmp_path / "downloads",
        )

    assert refreshes == [True]
    diagnostic = str(exc_info.value)
    for secret in ("first secret", "second secret", "private-user"):
        assert secret not in diagnostic


def test_get_rejects_object_key_that_escapes_destination(tmp_path):
    outside = tmp_path / "outside.txt"
    s3_client = FakeS3Client({"path/results/../../outside.txt": "private content"})
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )

    with pytest.raises(RuntimeError, match="S3 transfer failed"):
        site.get("s3://bucket/path/results/", tmp_path / "downloads")

    assert not outside.exists()
    assert s3_client.downloads == []


def test_fetch_vtk_reraises_download_failures(tmp_path):
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    site.config = SimpleNamespace(s3_bucket="bucket")

    def fail_fetch(*args, **kwargs):
        raise RuntimeError("download failed")

    site.fetch_artifacts = fail_fetch
    job = SimpleNamespace(
        project_path=tmp_path,
        name="job-a",
        simulation=SimpleNamespace(
            name="simulation-a",
            project_path=tmp_path / "project-a",
        ),
    )

    with pytest.raises(RuntimeError, match="download failed"):
        site.fetch_vtk(job)


def test_fetch_image_downloads_only_the_aggregate_image(tmp_path):
    project = tmp_path / "project"
    image = project / "results/opaque-generation/image.h5"
    key = "project/results/opaque-generation/image.h5"
    client = FakeS3Client({key: "image payload", "project/results/unused.h5": "old"})
    site = make_site(client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    job = object.__new__(ImageKernelJob)
    job.extra = {}
    job.simulation = SimpleNamespace(project_path=project)
    job.save_path = image.parent
    job.load_images = lambda: "image reader"

    def fetch(job, **kwargs):
        assert kwargs["operations"] == ("smooth",)
        assert kwargs["requests"] == (ArtifactRequest(role="image"),)
        assert not kwargs["include_defaults"]
        return site._download_s3_files(
            "project/results", project / "results", ("opaque-generation/image.h5",)
        )

    site.fetch_artifacts = fetch
    assert site.fetch_image(job) == "image reader"
    assert image.read_text() == "image payload"
    assert [row["Key"] for row in client.downloads] == [key]
    assert not client.paginate_calls


def test_fetch_image_rejects_paths_outside_the_project(tmp_path):
    project_path = tmp_path / "imaging-project"
    site = make_site(FakeS3Client({}))
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    site.config = SimpleNamespace(s3_bucket="bucket")

    job = SimpleNamespace(
        name="rtm",
        project_path=project_path,
        simulation=SimpleNamespace(project_path=project_path, name="model"),
        save_path=tmp_path / "other" / "imaging",
        load_images=lambda: None,
    )

    with pytest.raises(ValueError, match="outside project root"):
        site.fetch_image(job)


def test_fetch_image_rejects_jobs_without_images():
    site = make_site(FakeS3Client({}))

    with pytest.raises(TypeError, match="ImageKernelJob"):
        site.fetch_image(SimpleNamespace(name="forward"))


@pytest.mark.parametrize(
    ("credential_error_code", "operation_name"),
    [("ExpiredToken", "GetObject"), ("400", "HeadObject")],
)
def test_fetch_image_normalizes_missing_output_after_credential_refresh(
    tmp_path, credential_error_code, operation_name
):
    project_path = tmp_path / "imaging-project"

    class ExpiredThenMissingS3Client:
        def __init__(self):
            self.attempts = 0

        def download_file(self, bucket, key, filename):
            self.attempts += 1
            code = credential_error_code if self.attempts == 1 else "NoSuchKey"
            raise ClientError(
                {"Error": {"Code": code, "Message": code}},
                operation_name if self.attempts == 1 else "GetObject",
            )

    s3_client = ExpiredThenMissingS3Client()
    site = make_site(s3_client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    site.config = SimpleNamespace(s3_bucket="bucket")
    site.cognito_auth = object()
    site._refresh_s3_credentials = lambda: None

    job = SimpleNamespace(
        name="rtm",
        project_path=project_path,
        simulation=SimpleNamespace(project_path=project_path, name="model"),
        save_path=project_path / "jobs" / "model" / "rtm" / "results" / "imaging",
        load_images=lambda: None,
    )

    site.fetch_artifacts = lambda *_args, **_kwargs: site._download_s3_files(
        "project/results", tmp_path / "downloads", ("opaque/image.h5",)
    )
    with pytest.raises(FileNotFoundError, match="S3 artifact is missing"):
        site.fetch_image(job)

    assert s3_client.attempts == 2


@pytest.mark.parametrize("suffix", [None, ".vtp", ".vtu"])
def test_fetch_implicit_visualizations_without_vtk_requests(tmp_path, suffix):
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    calls = []
    site.fetch_paraview = calls.append
    job = SimpleNamespace(
        _result_path=tmp_path,
        outputs=SimpleNamespace(paraview=[]),
        run_metadata=SimpleNamespace(artifacts=[SimpleNamespace(role="visualization")]),
    )
    site.fetch_output_files(job, suffix=suffix)
    assert calls == [job]


def test_fetch_output_files_downloads_paraview_outputs(tmp_path):
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []

    def fetch_paraview(job):
        calls.append(job)

    site.fetch_paraview = fetch_paraview
    job = SimpleNamespace(
        _result_path=tmp_path / "results",
        outputs=SimpleNamespace(paraview=[object()]),
    )

    assert site.fetch_output_files(job) == job._result_path
    assert calls == [job]


@pytest.mark.parametrize(
    ("kind", "suffix"),
    [
        ("xmf", None),
        ("xdmf", None),
        (None, ".xmf"),
        (" XDMF ", ".XMF"),
        (None, ".pvd"),
        ("vtk", ".pvtu"),
        ("pvtu", None),
        (None, (".h5", ".xmf")),
    ],
)
def test_fetch_output_files_downloads_visualization_outputs(tmp_path, kind, suffix):
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []
    site.fetch_paraview = calls.append
    job = SimpleNamespace(
        _result_path=tmp_path / "results",
        outputs=SimpleNamespace(paraview=[object()]),
    )

    assert site.fetch_output_files(job, kind=kind, suffix=suffix) == job._result_path
    assert calls == [job]


@pytest.mark.parametrize(
    ("kind", "suffix"),
    [
        ("hdf5", None),
        (None, ".h5"),
        ("vtk", ".h5"),
        ("xdmf", ".h5"),
    ],
)
def test_fetch_output_files_skips_unsupported_filters(tmp_path, kind, suffix):
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []
    site.fetch_paraview = calls.append
    job = SimpleNamespace(
        _result_path=tmp_path / "results",
        outputs=SimpleNamespace(paraview=[object()]),
    )

    assert site.fetch_output_files(job, kind=kind, suffix=suffix) == job._result_path
    assert calls == []


def test_fetch_run_metadata_downloads_job_run_directory(tmp_path):
    site = make_site(FakeS3Client({}))
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    job = SimpleNamespace(_result_path=tmp_path / "results")
    calls = []
    site.fetch_artifact_catalog = lambda item: calls.append(item)
    assert site.fetch_run_metadata(job) == job._result_path / "_fs_run"
    assert calls == [job]


def cloud_log_site(tmp_path, pages):
    class CloudLogs:
        def __init__(self):
            self.calls = []

        def get_simulation_logs(self, simulation_id, **options):
            self.calls.append((simulation_id, options))
            value = pages[len(self.calls) - 1]
            if isinstance(value, Exception):
                raise value
            return value

    site = AWSSite.__new__(AWSSite)
    site.config = SimpleNamespace(s3_bucket="bucket")
    site.graphql_client = CloudLogs()
    site.get = lambda remote, local: (_ for _ in ()).throw(FileNotFoundError())
    job = SimpleNamespace(
        project_path=tmp_path / "project-a",
        _stdout_path=tmp_path / "project-a/logs",
        _job_id="simulation-1",
        f_list=[10.0, 20.0],
        name="job-a",
        simulation=SimpleNamespace(name="simulation-a"),
    )
    return site, job


def log_page(text="Planner failed before any task started\n", **updates):
    return {
        "available": True,
        "logs": [{"timestamp": "2026-10-01T00:00:00.000Z", "message": text}],
        "truncated": False,
        "nextToken": None,
        **updates,
    }


@pytest.mark.parametrize("explicit_run_id", [None, "older-simulation"])
def test_fetch_logs_recovers_failed_planner_diagnostic(
    tmp_path, explicit_run_id, capsys
):
    site, job = cloud_log_site(tmp_path, [log_page()])
    run_id = explicit_run_id or "simulation-1"
    cache = job._stdout_path / run_id
    cache.mkdir(parents=True)
    (cache / "task_99.log").write_text("stale")
    assert site.fetch_logs(job, simulation_id=explicit_run_id, show=True) == cache
    assert site.graphql_client.calls == [
        (run_id, {"frequency_index": None, "before_byte": None})
    ]
    assert (
        cache / "planner.log"
    ).read_text() == "Planner failed before any task started\n"
    assert not (cache / "task_99.log").exists()
    assert "Planner failed" in capsys.readouterr().out


@pytest.mark.parametrize("selector", [{"task": 2}, {"frequency": 20.0}])
def test_fetch_logs_api_fallback_honors_task_selector(tmp_path, selector):
    site, job = cloud_log_site(tmp_path, [log_page("selected\n")])
    selected = site.fetch_logs(job, **selector)
    assert selected == job._stdout_path / "simulation-1" / "task_2.log"
    assert selected.read_text() == "selected\n"
    assert site.graphql_client.calls == [
        ("simulation-1", {"frequency_index": 1, "before_byte": None})
    ]
    assert not (selected.parent / "planner.log").exists()


def test_fetch_logs_concatenates_backward_pages_without_changing_utf8(tmp_path):
    site, job = cloud_log_site(
        tmp_path,
        [log_page("tail\n", truncated=True, nextToken="8"), log_page("start €\n")],
    )
    cache = site.fetch_logs(job)
    assert (cache / "planner.log").read_text() == "start €\ntail\n"
    assert site.graphql_client.calls[1][1]["before_byte"] == "8"


@pytest.mark.parametrize(
    "pages,error,match",
    [
        ([log_page("", logs=[], available=False)], FileNotFoundError, "No retained"),
        ([log_page("", logs=[])], FileNotFoundError, "currently empty"),
        (
            [RuntimeError("NOT_FOUND_OR_ACCESS_DENIED")],
            RuntimeError,
            "NOT_FOUND_OR_ACCESS_DENIED",
        ),
        (
            [log_page(truncated=True, nextToken="8"), RuntimeError("API unavailable")],
            RuntimeError,
            "API unavailable",
        ),
        (
            [
                log_page(truncated=True, nextToken="8"),
                log_page(truncated=True, nextToken="8"),
            ],
            RuntimeError,
            "cursor",
        ),
        (
            [
                log_page(truncated=True, nextToken="8"),
                log_page("", logs=[], available=False),
            ],
            RuntimeError,
            "changed",
        ),
        ([log_page(truncated=True, nextToken="bad")], RuntimeError, "cursor"),
        ([log_page(nextToken="8")], RuntimeError, "cursor"),
        ([log_page(available="true")], RuntimeError, "invalid"),
        ([log_page(logs=[{"message": 3, "timestamp": "now"}])], RuntimeError, "events"),
        ([log_page("x" * (1024 * 1024 + 1))], RuntimeError, "retrieval limit"),
        (
            [
                log_page(truncated=True, nextToken=str(100 - index))
                for index in range(16)
            ],
            RuntimeError,
            "page limit",
        ),
    ],
)
def test_fetch_logs_api_failure_preserves_cache(tmp_path, pages, error, match):
    site, job = cloud_log_site(tmp_path, pages)
    cache = job._stdout_path / "simulation-1"
    cache.mkdir(parents=True)
    (cache / "planner.log").write_text("original planner")
    (cache / "task_1.log").write_text("original task")
    with pytest.raises(error, match=match):
        site.fetch_logs(job)
    assert (cache / "planner.log").read_text() == "original planner"
    assert (cache / "task_1.log").read_text() == "original task"


def test_fetch_outputs_downloads_complete_configured_artifact_set():
    site = object.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []
    site.fetch_artifacts = lambda job, **kwargs: calls.append(kwargs)
    job = SimpleNamespace(
        outputs=SimpleNamespace(wavefields=[object()]),
        traces=SimpleNamespace(open=lambda: "trace-data"),
        wavefields=SimpleNamespace(open=lambda: "wave-data"),
    )
    assert site.fetch_outputs(job) == {
        "traces": "trace-data",
        "wavefields": "wave-data",
    }
    assert calls == [
        {"requests": (), "include_defaults": True, "operations": ("pack",)}
    ]


def test_fetch_outputs_fetches_postprocess_roles_for_postprocessed_jobs():
    site = object.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []
    fetched = [Path("/project/results/imaging/image.h5")]
    site.fetch_artifacts = lambda job, **kwargs: calls.append(kwargs) or fetched
    job = SimpleNamespace(
        outputs=SimpleNamespace(wavefields=[]),
        requires_postprocess=lambda: True,
        traces=SimpleNamespace(open=lambda: "trace-data"),
    )
    assert site.fetch_outputs(job) == fetched
    assert calls == [
        {
            "requests": tuple(
                ArtifactRequest(role=role) for role in POSTPROCESS_ARTIFACT_ROLES
            ),
            "include_defaults": False,
            "operations": ("smooth",),
        }
    ]
    assert {"image", "gradient", "objective", "state"} <= set(
        POSTPROCESS_ARTIFACT_ROLES
    )


def test_aws_run_handle_honors_submit_time_fetch_after_success():
    site = AWSSite.__new__(AWSSite)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    fetch_calls = []
    site._poll_run = lambda run: JobStatus(
        state="completed",
        return_code=0,
        job_id=str(run.id),
    )
    site.fetch_outputs = lambda job: fetch_calls.append(job)
    site._emit_status = lambda *args, **kwargs: None
    job = SimpleNamespace(
        name="job-a",
        trace_manifest=None,
        _stdout_path=None,
        run_metadata=None,
    )
    run = site._make_run_handle(
        job,
        "simulation-1",
        poll_interval=0.0,
        fetch=True,
        check=True,
    )

    result = run.wait()

    assert result.successful
    assert fetch_calls == [job]


def test_fetch_vtk_downloads_only_configured_output_paths(tmp_path):
    site = make_site(FakeS3Client({"project/results/pv/opaque.vtu": "mesh"}))
    calls = []

    def fetch(job, **kwargs):
        calls.append(kwargs)
        return site._download_s3_files("project/results", tmp_path, ("pv/opaque.vtu",))

    site._result_job = lambda job: job
    site.fetch_artifacts = fetch
    site.fetch_vtk(SimpleNamespace())
    assert (tmp_path / "pv/opaque.vtu").read_text() == "mesh"
    assert {request.role for request in calls[0]["requests"]} == {
        "visualization",
        "visualization_data",
        "vtk",
        "vtu",
        "vtr",
        "vtp",
        "vts",
        "xmf",
        "xdmf",
        "acquisition_sources",
        "acquisition_receivers",
    }
    assert not site.s3_client.paginate_calls


def test_exact_s3_transfer_downloads_direct_keys_without_listing(tmp_path):
    client = FakeS3Client(
        {
            "project/jobs/simulation/job/results/traces/data.h5": "trace",
            "project/jobs/simulation/job/results/fields/forward.h5": "wave",
        }
    )
    site = make_site(client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )

    fetched = site._download_s3_files(
        "project/jobs/simulation/job/results",
        tmp_path,
        ("traces/data.h5",),
    )

    assert fetched == [tmp_path / "traces/data.h5"]
    assert [item["Key"] for item in client.downloads] == [
        "project/jobs/simulation/job/results/traces/data.h5"
    ]
    assert client.paginate_calls == []


def test_exact_s3_artifact_fetch_excludes_unrelated_wavefields(tmp_path):
    result_path = tmp_path / "project/jobs/simulation/job/results"
    records = (
        ArtifactRecord.from_fs(
            {
                "id": "traces",
                "role": "simulated_traces",
                "representation": "hdf5_shard",
                "schema": "trace-1",
                "path": "traces/data.h5",
                "retention": "durable",
                "bytes": 5,
            },
            result_path=result_path,
        ),
        ArtifactRecord.from_fs(
            {
                "id": "forward-wavefield",
                "role": "wavefield",
                "representation": "hdf5",
                "schema": "field-1",
                "path": "fields/forward.h5",
                "retention": "durable",
                "bytes": 4,
            },
            result_path=result_path,
        ),
    )

    class Catalog:
        def query(self, **filters):
            return [
                record
                for record in records
                if all(
                    value is None or getattr(record, name) == value
                    for name, value in filters.items()
                )
            ]

        def select(self, request, *, task=None):
            del task
            return self.query(
                id=request.id,
                role=request.role,
                retention=request.retention,
            )

    client = FakeS3Client(
        {
            "project/jobs/simulation/job/results/traces/data.h5": "trace",
            "project/jobs/simulation/job/results/fields/forward.h5": "wave",
        }
    )
    site = make_site(client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    site.fetch_artifact_catalog = lambda job, project_path=None: Catalog()
    job = SimpleNamespace(
        project_path=tmp_path / "project",
        _result_path=result_path,
        name="job",
        simulation=SimpleNamespace(name="simulation"),
    )

    fetched = site.fetch_artifacts(job)

    assert fetched == [result_path / "traces/data.h5"]
    assert [item["Key"] for item in client.downloads] == [
        "project/jobs/simulation/job/results/traces/data.h5"
    ]
    assert client.paginate_calls == []


def test_s3_json_catalog_fallback_removes_stale_local_index(tmp_path):
    fingerprint = "sha256:" + "a" * 64
    result_path = tmp_path / "project/jobs/simulation/job/results"
    stale_index = result_path / "_fs_run/tasks.h5"
    stale_index.parent.mkdir(parents=True)
    stale_index.write_bytes(b"stale-index")
    task_result = json.dumps(
        {
            "schema": "fs-task-result-2",
            "partition": {
                "task": 1,
                "task_count": 1,
                "frequency": {"real": 2.0, "imag": 0.1},
            },
            "fingerprints": {
                "job": fingerprint,
                "simulation": fingerprint,
                "outputs": fingerprint,
            },
            "status": {"state": "success", "code": 0},
            "artifacts": [],
        }
    )
    result_key = (
        "project/jobs/simulation/job/results/" "_fs_run/tasks/task_000001/result.json"
    )
    client = FakeS3Client({result_key: task_result})
    site = make_site(client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    job = SimpleNamespace(
        n_tasks=1,
        f_list=(complex(2.0, 0.1),),
        project_path=tmp_path / "project",
        _result_path=result_path,
        name="job",
        simulation=SimpleNamespace(name="simulation"),
        staged_artifact_fingerprints=lambda site_name: {
            "job": fingerprint,
            "simulation": fingerprint,
            "outputs": fingerprint,
        },
    )

    catalog = site.fetch_artifact_catalog(job)

    assert tuple(catalog.results) == (1,)
    assert not stale_index.exists()
    assert client.paginate_calls == []


def test_s3_fetches_explicit_operation_catalog_and_payload_without_listing(tmp_path):
    fingerprint = "sha256:" + "a" * 64
    result_path = tmp_path / "project/jobs/simulation/job/results"
    fingerprints = {
        "job": fingerprint,
        "simulation": fingerprint,
        "outputs": fingerprint,
    }
    task_result = {
        "schema": "fs-task-result-2",
        "partition": {
            "task": 1,
            "frequency": {"real": 2.0, "imag": 0.1},
        },
        "fingerprints": fingerprints,
        "status": {"state": "success", "code": 0},
        "artifacts": [],
    }
    operation_result = {
        "schema": "fs-operation-result-1",
        "operation": {"name": "smooth", "generation": "smooth-1"},
        "fingerprints": fingerprints,
        "status": {"state": "success", "code": 0},
        "artifacts": [
            {
                "id": "smooth-image",
                "role": "image",
                "representation": "hdf5",
                "schema": "image-1",
                "path": "images/smooth.h5",
                "retention": "durable",
                "bytes": 5,
            }
        ],
    }
    prefix = "project/jobs/simulation/job/results"
    client = FakeS3Client(
        {
            f"{prefix}/_fs_run/tasks/task_000001/result.json": json.dumps(task_result),
            f"{prefix}/_fs_run/operations/smooth/result.json": json.dumps(
                operation_result
            ),
            f"{prefix}/images/smooth.h5": "image",
        }
    )
    site = make_site(client)
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    job = SimpleNamespace(
        n_tasks=1,
        f_list=(complex(2.0, 0.1),),
        project_path=tmp_path / "project",
        _result_path=result_path,
        name="job",
        simulation=SimpleNamespace(name="simulation"),
        staged_artifact_fingerprints=lambda site_name: fingerprints,
    )

    fetched = site.fetch_artifacts(
        job,
        requests=(ArtifactRequest(role="image"),),
        include_defaults=False,
        operations=("smooth",),
    )

    assert fetched == [result_path / "images/smooth.h5"]
    assert result_path.joinpath("images/smooth.h5").read_text() == "image"
    assert client.paginate_calls == []
    assert [item["Key"] for item in client.downloads] == [
        f"{prefix}/_fs_run/tasks.h5",
        f"{prefix}/_fs_run/tasks/task_000001/result.json",
        f"{prefix}/_fs_run/operations/smooth/result.json",
        f"{prefix}/images/smooth.h5",
    ]


def test_fetch_outputs_preserves_control_postprocess_with_exact_catalog(tmp_path):
    site = make_site(FakeS3Client({}))
    site._result_job = lambda job: job
    site._snapshot_run_job = lambda job, run_id: job
    site._s3_result_prefix = lambda job: (
        f"{job.project_path.name}/jobs/{job.simulation.name}/{job.name}/results"
    )
    calls = []
    gradient = tmp_path / "gradient.h5"

    def fetch(job, **kwargs):
        calls.append(kwargs)
        return [gradient]

    site.fetch_artifacts = fetch
    job = SimpleNamespace(requires_postprocess=lambda: True)
    assert site.fetch_outputs(job) == [gradient]
    assert calls[0]["operations"] == ("smooth",)
    assert {request.role for request in calls[0]["requests"]} == set(
        POSTPROCESS_ARTIFACT_ROLES
    )
    site.fetch_artifacts = lambda *args, **kwargs: []
    with pytest.raises(FileNotFoundError, match="No postprocess artifact"):
        site.fetch_outputs(job)


def result_job(project_path, run_id="simulation-1"):
    job = object.__new__(BaseJob)
    job.name = "job-a"
    job.simulation_overrides = {}
    job.simulation = SimpleNamespace(
        name="simulation-a",
        project_path=project_path,
        acquisition=SimpleNamespace(receiver_groups=[], source_field_ids=lambda: []),
    )
    job.outputs = JobOutputs()
    job.f_list = [10.0]
    job._job_id = run_id
    return job


def result_api(site, job, project_prefix=None):
    prefix = f"{project_prefix or job.project_path.name}/{job._result_path.relative_to(job.project_path).as_posix()}"
    fingerprint = "sha256:" + "a" * 64
    job._frozen_staged_provenance = {
        "AWSSite": {
            "job": {"digest": fingerprint},
            "simulation": {"digest": fingerprint},
        }
    }
    job._output_request_fingerprint_cache = {"digest": fingerprint}
    for run_id in ("simulation-1", "simulation-2"):
        run_prefix = f"{prefix}/runs/{run_id}/"
        records = []
        for key, value in list(site.s3_client.objects.items()):
            if not key.startswith(run_prefix) or "/_fs_run/" in key:
                continue
            relative = key.removeprefix(run_prefix)
            role = (
                "visualization"
                if relative.endswith(".vtu")
                else (
                    "wavefield"
                    if "waves" in relative
                    else "image" if "image.h5" in relative else "simulated_traces"
                )
            )
            records.append(
                {
                    "id": "traces" if role == "simulated_traces" else relative,
                    "role": role,
                    "representation": (
                        "vtk"
                        if role == "visualization"
                        else "hdf5_container" if role == "wavefield" else "hdf5_shard"
                    ),
                    "schema": "synthetic-artifact-1",
                    "path": relative,
                    "retention": "durable",
                    "bytes": len(value.encode()),
                }
            )
        document = {
            "schema": "fs-task-result-2",
            "partition": {
                "task": 1,
                "task_count": 1,
                "frequency": {"real": 10.0, "imag": 0.0},
            },
            "fingerprints": {
                key: fingerprint for key in ("job", "simulation", "outputs")
            },
            "status": {"state": "success", "code": 0},
            "artifacts": records,
        }
        site.s3_client.objects[run_prefix + "_fs_run/tasks/task_000001/result.json"] = (
            json.dumps(document)
        )
        images = [record for record in records if record["role"] == "image"]
        if images:
            site.s3_client.objects[
                run_prefix + "_fs_run/operations/smooth/result.json"
            ] = json.dumps(
                {
                    "schema": "fs-operation-result-1",
                    "operation": {"name": "smooth", "generation": run_id},
                    "fingerprints": document["fingerprints"],
                    "status": document["status"],
                    "artifacts": images,
                }
            )
    site.graphql_client = SimpleNamespace(
        get_simulation_status_details=lambda run_id: {
            "id": run_id,
            "status": "SUCCEEDED",
            "outputIdentity": f"s3://bucket/{prefix}/runs/{run_id}/",
        }
    )


def log_job(tmp_path):
    return SimpleNamespace(
        project_path=tmp_path / "project-a",
        _stdout_path=tmp_path / "logs",
        _result_path=tmp_path / "project-a/jobs/simulation-a/job-a/results",
        outputs=JobOutputs(),
        _job_id="simulation-1",
        f_list=[10.0, 20.0],
        name="job-a",
        simulation=SimpleNamespace(name="simulation-a"),
    )


def test_slurm_logs_read_only_the_requested_simulation_and_replace_stale_tasks(
    tmp_path,
):
    prefix = "project-a/jobs/simulation-a/job-a/logs/"
    client = FakeS3Client(
        {
            prefix + "simulation-1/task_1.log": "current run",
            prefix + "simulation-1/task_2.log": "current second task",
            prefix + "simulation-2/task_1.log": "another run",
            prefix + "task_1.log": "old unscoped log",
        }
    )
    site = make_site(client)
    site.config = SimpleNamespace(s3_bucket="bucket")
    job = log_job(tmp_path)
    cache = job._stdout_path / job._job_id
    cache.mkdir(parents=True)
    (cache / "task_99.log").write_text("obsolete task")
    assert site.fetch_logs(job) == cache
    assert sorted(p.name for p in cache.iterdir()) == ["task_1.log", "task_2.log"]
    assert (cache / "task_1.log").read_text() == "current run"
    assert len(client.downloads) == 2


def test_slurm_logs_download_only_the_selected_frequency(tmp_path):
    key = "project-a/jobs/simulation-a/job-a/logs/simulation-1/task_2.log"
    client = FakeS3Client({key: "selected frequency"})
    site = make_site(client)
    site.config = SimpleNamespace(s3_bucket="bucket")
    job = log_job(tmp_path)
    selected = site.fetch_logs(job, frequency=20.0)
    assert selected == job._stdout_path / "simulation-1/task_2.log"
    assert selected.read_text() == "selected frequency"
    assert [row["Key"] for row in client.downloads] == [key]


def test_slurm_log_download_failure_preserves_cache(tmp_path):
    site = AWSSite.__new__(AWSSite)
    site.config = SimpleNamespace(s3_bucket="bucket")
    job = log_job(tmp_path)
    cache = job._stdout_path / job._job_id
    cache.mkdir(parents=True)
    (cache / "task_1.log").write_text("cached")

    def fail(remote, local):
        (local / "task_1.log").write_text("incomplete refresh")
        raise RuntimeError("S3 unavailable")

    site.get = fail
    with pytest.raises(RuntimeError, match="S3 unavailable"):
        site.fetch_logs(job)
    assert (cache / "task_1.log").read_text() == "cached"


@pytest.mark.parametrize("run_id", [None, "", "../other", "run/other", True])
def test_slurm_log_identity_is_required_before_storage_access(tmp_path, run_id):
    site = AWSSite.__new__(AWSSite)
    job = log_job(tmp_path)
    job._job_id = run_id
    with pytest.raises(ValueError, match="simulation id"):
        site.fetch_logs(job)


def test_run_and_result_logs_remain_bound_when_the_job_is_resubmitted(tmp_path):
    prefix = "project-a/jobs/simulation-a/job-a/logs/"
    site = make_site(FakeS3Client({prefix + "simulation-1/task_1.log": "original"}))
    site.config = SimpleNamespace(s3_bucket="bucket")
    job = log_job(tmp_path)
    run = site._make_run_handle(job, "simulation-1")
    result = run._make_result(JobStatus(state="completed", return_code=0))
    job._job_id = "simulation-2"
    for value in (run, result):
        selected = value.logs(task=1)
        assert selected == job._stdout_path / "simulation-1/task_1.log"
        assert selected.read_text() == "original"


@pytest.mark.parametrize("attach", [False, True])
@pytest.mark.parametrize("immutable", [False, True])
def test_rerun_handles_and_results_keep_their_own_downloads(
    tmp_path, monkeypatch, attach, immutable
):
    from frequensolve.project_identity import ProjectIdentity

    project = tmp_path / "project-a"
    project_prefix = project.name
    if immutable:
        project.mkdir()
        identity = ProjectIdentity.new()
        identity.save_new(project)
        project_prefix = identity.storage_prefix
    prefix = f"{project_prefix}/jobs/simulation-a/job-a/results/runs/"
    client = FakeS3Client(
        {
            prefix + "simulation-1/paraview/mesh.vtu": "first mesh",
            prefix + "simulation-2/paraview/mesh.vtu": "second mesh",
            prefix + "simulation-1/nested/traces/traces_1.h5": "first traces",
            prefix + "simulation-2/nested/traces/traces_1.h5": "second traces",
        }
    )
    site = make_site(client)
    site.config = SimpleNamespace(s3_bucket="bucket")
    site._emit = lambda *_: None
    job = result_job(tmp_path / "project-a")
    job.outputs.paraview = [SimpleNamespace(path="paraview")]
    job.outputs.traces.path = "nested/traces"
    result_api(site, job, project_prefix)
    handle = site.handle if attach else site._make_run_handle
    first = handle(job, "simulation-1")
    job._job_id = "simulation-2"
    second = handle(job, "simulation-2")
    results = [
        run._make_result(JobStatus(state="completed", return_code=0))
        for run in (first, second)
    ]
    monkeypatch.setattr(
        "frequensolve.orchestrator.sites.aws.aws.TraceDataset.from_job",
        lambda bound_job, *args, **kwargs: bound_job.trace_outputs.path,
    )

    for result, content in zip(results, ("first", "second")):
        traces = result.traces()
        assert (traces / "traces_1.h5").read_text() == f"{content} traces"
        files = result.output_files(kind="vtu", existing=True)
        assert [path.read_text() for path in files] == [f"{content} mesh"]
        assert all(path.is_relative_to(result.job._result_path) for path in files)
    # Repeated explicit fetch of the old run still uses its own job snapshot.
    site.fetch_run_metadata = lambda *_: None
    monkeypatch.setattr(
        "frequensolve.simulation.jobs.artifacts.TraceOutputHandle.open",
        lambda handle: handle.job.trace_outputs.path,
    )
    first.fetch()
    first.fetch()
    assert (first.job._result_path / "paraview/mesh.vtu").read_text() == "first mesh"
    assert (second.job._result_path / "paraview/mesh.vtu").read_text() == "second mesh"
    assert first.job._job_id == "simulation-1"
    assert first.job._result_path != second.job._result_path
    assert not (job._result_path / "paraview/mesh.vtu").exists()
    assert client.paginate_calls == []


@pytest.mark.parametrize(
    "details",
    [
        {
            "id": "simulation-2",
            "outputIdentity": "s3://bucket/project-a/jobs/simulation-a/job-a/results/runs/simulation-1/",
        },
        {
            "id": "simulation-1",
            "outputIdentity": "s3://other-bucket/project-a/jobs/simulation-a/job-a/results/runs/simulation-1/",
        },
        {
            "id": "simulation-1",
            "outputIdentity": "s3://bucket/project-a/jobs/simulation-a/job-a/results/runs/simulation-2/",
        },
        {
            "id": "simulation-1",
            "outputIdentity": "s3://bucket/project-a/jobs/simulation-a/job-a/results/",
        },
        {"id": "simulation-1", "outputIdentity": None},
    ],
)
def test_result_identity_must_match_owned_run_before_storage_access(tmp_path, details):
    client = FakeS3Client({})
    site = make_site(client)
    site.config = SimpleNamespace(s3_bucket="bucket")
    site.graphql_client = SimpleNamespace(
        get_simulation_status_details=lambda *_: details
    )
    with pytest.raises(RuntimeError, match="does not match"):
        site.fetch_vtk(result_job(tmp_path / "project-a"))
    assert client.head_calls == client.paginate_calls == client.downloads == []


@pytest.mark.parametrize("run_id", [None, "", "../other", "run/other", True])
def test_result_fetch_requires_submission_identity(tmp_path, run_id):
    site = make_site(FakeS3Client({}))
    with pytest.raises(ValueError, match="simulation id"):
        site.fetch_vtk(result_job(tmp_path / "project-a", run_id))


@pytest.mark.parametrize(
    "output_path",
    ["/absolute", "../outside", "nested/../../outside", "nested\\outside"],
)
def test_configured_outputs_cannot_escape_run_results(tmp_path, output_path):
    site = make_site(FakeS3Client({}))
    site.config = SimpleNamespace(s3_bucket="bucket")
    job = result_job(tmp_path / "project-a")
    job.outputs.paraview = [SimpleNamespace(path=output_path)]
    result_api(site, job)
    with pytest.raises(ValueError, match="inside the run"):
        site.fetch_vtk(job)
    assert site.s3_client.downloads == []


def test_wavefields_preserve_nested_output_path_in_the_selected_run(
    tmp_path, monkeypatch
):
    from frequensolve.simulation.outputs import WavefieldOutput

    prefix = "project-a/jobs/simulation-a/job-a/results/runs/simulation-1/"
    site = make_site(FakeS3Client({prefix + "nested/waves/traces_1.h5": "wavefield"}))
    site.config = SimpleNamespace(s3_bucket="bucket")
    site._emit = lambda *_: None
    job = result_job(tmp_path / "project-a")
    job.outputs.wavefields = [
        WavefieldOutput(
            name="pressure",
            field="pressure",
            path="nested/waves",
            dims=("z", "r"),
            coords={"z": [0.0, 1.0], "r": [0.0, 1.0]},
        )
    ]
    result_api(site, job)
    monkeypatch.setattr(
        "frequensolve.seismic.traces.TraceDataset.from_manifest",
        lambda manifest, **kwargs: manifest.output_path,
    )
    alternate = tmp_path / "downloaded-project"
    path = site.fetch_wavefields(job, path=alternate)
    assert (
        path
        == alternate / "jobs/simulation-a/job-a/results/runs/simulation-1/nested/waves"
    )
    assert (path / "traces_1.h5").read_text() == "wavefield"
    assert site.s3_client.paginate_calls == []


def test_imaging_results_keep_each_run_separate(tmp_path, monkeypatch):
    prefix = "project-a/jobs/simulation-a/job-a/results/runs/"
    site = make_site(
        FakeS3Client(
            {
                prefix + "simulation-1/imaging/image.h5": "first image",
                prefix + "simulation-2/imaging/image.h5": "second image",
            }
        )
    )
    site.config = SimpleNamespace(s3_bucket="bucket")
    site._emit = lambda *_: None
    job = object.__new__(ImageKernelJob)
    job.extra = {}
    job.__dict__.update(result_job(tmp_path / "project-a").__dict__)
    job.save_path = job._result_path / "imaging"
    result_api(site, job)
    monkeypatch.setattr(
        ImageKernelJob,
        "load_images",
        lambda selected: selected.image_file().read_text(),
    )
    first = site._make_run_handle(job, "simulation-1")._make_result(
        JobStatus(state="completed", return_code=0)
    )
    job._job_id = "simulation-2"
    second = site._make_run_handle(job, "simulation-2")._make_result(
        JobStatus(state="completed", return_code=0)
    )
    assert second.images() == "second image"
    assert first.images() == "first image"
    assert second.job.image_file().read_text() == "second image"
    assert first.job.image_file().read_text() == "first image"
    assert not (job.save_path / "image.h5").exists()


def test_old_run_keeps_nested_receiver_and_simulation_metadata(tmp_path):
    site = make_site(FakeS3Client({}))
    job = result_job(tmp_path / "project-a")
    group = SimpleNamespace(
        name="line-a",
        device=ReceiverNode(
            components=[ReceiverComponent(name="pressure", field="pressure")]
        ),
    )
    job.simulation.acquisition.receiver_groups = [group]
    job.simulation.units = {"pressure": "Pa"}
    job.simulation.extra = {"coordinates": [1.0, 2.0]}
    job.k_list = [1.0]
    job.k_weights = [0.5]
    first = site._make_run_handle(job, "simulation-1")
    first_result = first._make_result(JobStatus(state="completed", return_code=0))

    group.name = "changed-line"
    group.device.components[0].name = "velocity"
    job.simulation.acquisition.receiver_groups.append(
        SimpleNamespace(name="line-b", device=ReceiverNode(components=[]))
    )
    job.simulation.units["pressure"] = "kPa"
    job.simulation.extra["coordinates"][0] = 99.0
    job.k_list[0] = 2.0
    job.k_weights[0] = 0.25
    second = site._make_run_handle(job, "simulation-2")

    for run in (first, first_result):
        assert run.job.trace_outputs.groups == ["line-a"]
        assert run.job.trace_outputs.components == ["line-a:pressure"]
        assert run.job.simulation.units == {"pressure": "Pa"}
        assert run.job.simulation.extra == {"coordinates": [1.0, 2.0]}
        assert run.job.k_list == [1.0]
        assert run.job.k_weights == [0.5]
    assert second.job.trace_outputs.groups == ["changed-line", "line-b"]
    assert second.job.trace_outputs.components == ["changed-line:velocity"]


def test_snapshot_copies_real_simulation_without_copying_its_project(tmp_path):
    from frequensolve.simulation.simulation import SeismicSimulation

    class ProjectReference:
        def __deepcopy__(self, memo):
            raise AssertionError("A run must not recursively copy its owning project")

    job = result_job(tmp_path / "project-a")
    job.simulation = SeismicSimulation(
        name="simulation-a",
        physics="acoustic",
        dimension=3,
        project_path=job.project_path,
    )
    project = ProjectReference()
    job.simulation._project = project
    job.simulation.extra = {"geometry": {"origin": [1.0, 2.0, 3.0]}}
    snapshot = AWSSite._snapshot_run_job(job, "simulation-1")
    job.simulation.extra["geometry"]["origin"][0] = 99.0

    assert snapshot.simulation is not job.simulation
    assert snapshot.simulation.acquisition is not job.simulation.acquisition
    assert snapshot.simulation.model is not job.simulation.model
    assert snapshot.simulation.mesh is not job.simulation.mesh
    assert snapshot.simulation._project is project
    assert snapshot.simulation.extra["geometry"]["origin"] == [1.0, 2.0, 3.0]


def staged_cloud_job(tmp_path, *, image=False):
    job = result_job(tmp_path / "project-a")
    payload = {
        "name": "job-a",
        "f_list": [10.0],
        "result_path": "project-a/jobs/simulation-a/job-a/results",
        "simulation": "project-a/simulations/simulation-a/simulation-a.json",
    }
    if image:
        payload["Image"] = {
            "save_path": "project-a/jobs/simulation-a/job-a/results/image.h5"
        }
    staged = job._result_path / "_fs_run/remote/AWSSite/job-a.json"
    staged.parent.mkdir(parents=True)
    raw = json.dumps(payload, indent=3).encode()
    staged.write_bytes(raw)
    job._frozen_staged_provenance = {
        "AWSSite": {
            "job": {"digest": "sha256:" + hashlib.sha256(raw).hexdigest()},
            "simulation": {"digest": "sha256:" + "b" * 64},
        }
    }
    job._output_request_fingerprint_cache = {"digest": "sha256:" + "c" * 64}
    return job, payload, staged


@pytest.mark.parametrize("image", [None, "Image", "Imaging"])
def test_cloud_catalog_checks_exact_run_scoped_descriptor(tmp_path, image):
    from frequensolve.simulation.artifact_contract import (
        ArtifactCatalog,
        TaskPartition,
        TaskResult,
    )

    job, payload, staged = staged_cloud_job(tmp_path, image=bool(image))
    if image == "Imaging":
        payload["Imaging"] = payload.pop("Image")
        raw = json.dumps(payload, indent=3).encode()
        staged.write_bytes(raw)
        job._frozen_staged_provenance["AWSSite"]["job"] = {
            "digest": "sha256:" + hashlib.sha256(raw).hexdigest()
        }
    prepared = AWSSite._prepare_run_snapshot(job)
    other_prepared = AWSSite._prepare_run_snapshot(job)
    # Later authoring/staging changes must not replace the accepted snapshot.
    staged.write_text('{"f_list": [99]}')
    run = AWSSite._bind_run_snapshot(prepared, "simulation-1")
    payload["result_path"] = "jobs/simulation-a/job-a/results/runs/simulation-1"
    if image:
        payload[image]["save_path"] = payload["result_path"] + "/image.h5"
    # Exact installed runtime serialization, independent of the SDK hash helper.
    remote_digest = (
        "sha256:"
        + hashlib.sha256(
            (json.dumps(payload, sort_keys=True) + "\n").encode()
        ).hexdigest()
    )
    fingerprints = {
        "job": remote_digest,
        "simulation": "sha256:" + "b" * 64,
        "outputs": "sha256:" + "c" * 64,
    }
    assert run.staged_artifact_fingerprints("AWSSite") == fingerprints
    assert job.staged_artifact_fingerprints("AWSSite")["job"] != remote_digest
    result = TaskResult(
        path=Path("result.json"),
        result_path=tmp_path,
        partition=TaskPartition(task=1, task_count=1, frequency=complex(10)),
        fingerprints=fingerprints,
        state="success",
        code=0,
        artifacts=(),
    )
    catalog = ArtifactCatalog(result_path=tmp_path, results={1: result})
    site = make_site(FakeS3Client({}))
    site._validate_remote_catalog(run, catalog, (1,))
    for key in fingerprints:
        saved = fingerprints[key]
        fingerprints[key] = "sha256:" + "d" * 64
        with pytest.raises(RuntimeError, match="does not match"):
            site._validate_remote_catalog(run, catalog, (1,))
        fingerprints[key] = saved
    other_run = AWSSite._bind_run_snapshot(other_prepared, "simulation-2")
    with pytest.raises(RuntimeError, match="does not match"):
        site._validate_remote_catalog(other_run, catalog, (1,))


def test_cloud_snapshot_rejects_changed_staged_descriptor(tmp_path):
    job, _, staged = staged_cloud_job(tmp_path)
    staged.write_text('{"f_list": [99]}')
    with pytest.raises(RuntimeError, match="does not match its provenance"):
        AWSSite._prepare_run_snapshot(job)


@pytest.mark.parametrize("image", [False, True])
def test_saved_plan_scopes_result_storage_without_rewriting_scientific_fingerprints(
    tmp_path, image
):
    from frequensolve.orchestrator.sites.aws.plans import PlanHandle

    job, payload, staged = staged_cloud_job(tmp_path, image=image)
    frozen = AWSSite._prepare_run_snapshot(job)
    frozen._cloud_saved_plan_inputs = True
    expected = frozen.staged_artifact_fingerprints("AWSSite")
    authored_result = job._result_path
    staged.write_text('{"f_list": [99]}')
    site = make_site(FakeS3Client({}))
    plan = PlanHandle(
        site,
        {
            "head": {
                "plan_id": "fake-plan",
                "revision": 1,
                "status": "executing",
                "execution_id": "planned-run",
                "owner": {"project_key": "fake-project"},
            }
        },
        frozen,
    )
    run = site._run_handle_from_plan(plan, "planned-run")
    assert run.job.staged_artifact_fingerprints("AWSSite") == expected
    assert run.job._cloud_staged_job_payload == payload
    assert run.job._result_path == authored_result / "runs/planned-run"
    assert job._result_path == authored_result
    assert plan.job._result_path == authored_result


def test_native_cloud_result_reads_traces_and_fetches_declared_metadata_and_vtk(
    tmp_path,
):
    job, _, _ = staged_cloud_job(tmp_path)
    job.outputs.paraview = [SimpleNamespace(path="ParaView")]
    run = AWSSite._snapshot_run_job(job, "simulation-1")
    fingerprints = run.staged_artifact_fingerprints("AWSSite")
    assert run._artifact_contract_fingerprints() == fingerprints
    assert run._task_reuse_fingerprints() == fingerprints
    prefix = "project-a/jobs/simulation-a/job-a/results/runs/simulation-1/"
    files = {
        "traces/shards/f_10.00000_hz.h5": (
            "traces",
            "simulated_traces",
            "hdf5_shard",
            "trace",
        ),
        "traces/trace_metadata.h5": ("metadata", "traces_metadata", "file", "metadata"),
        "ParaView/pressure_00000.vtu": ("vtu:pressure", "vtu", "file", "vtk"),
        "ParaView/Acquisition/receivers.vtp": (
            "receivers",
            "acquisition_receivers",
            "file",
            "receivers",
        ),
    }
    catalog = {
        "schema": "fs-task-result-2",
        "partition": {"task": 1, "task_count": 1, "frequency": {"real": 10, "imag": 0}},
        "fingerprints": fingerprints,
        "status": {"state": "success", "code": 0},
        "artifacts": [
            {
                "id": identity,
                "role": role,
                "representation": representation,
                "schema": "synthetic-native-1",
                "retention": "durable",
                "path": path,
                "bytes": len(content),
            }
            for path, (identity, role, representation, content) in files.items()
        ],
    }
    client = FakeS3Client(
        {
            **{prefix + path: spec[3] for path, spec in files.items()},
            prefix + "_fs_run/tasks/task_000001/result.json": json.dumps(catalog),
            prefix + "unrelated.vtu": "never download by scanning",
        }
    )
    site = make_site(client)
    site.graphql_client = SimpleNamespace(
        get_simulation_status_details=lambda run_id: {
            "id": run_id,
            "outputIdentity": "s3://bucket/" + prefix,
        }
    )
    dataset = site.fetch_traces(run)
    assert dataset.manifest.files == [
        run._result_path / "traces/shards/f_10.00000_hz.h5"
    ]
    assert (run._result_path / "traces/trace_metadata.h5").read_text() == "metadata"
    site.fetch_vtk(run)
    assert (run._result_path / "ParaView/pressure_00000.vtu").read_text() == "vtk"
    assert (
        run._result_path / "ParaView/Acquisition/receivers.vtp"
    ).read_text() == "receivers"
    assert not (run._result_path / "unrelated.vtu").exists()
    assert client.paginate_calls == []


def test_real_imaging_run_preserves_grid_and_fwi_metadata(tmp_path):
    from frequensolve.geometry.grids import CartesianGrid
    from frequensolve.simulation.simulation import SeismicSimulation

    simulation = SeismicSimulation(
        name="model", physics="elastic", dimension=2, project_path=tmp_path
    )
    grid = CartesianGrid(n=[3, 2], x0=[0.0, 0.0], x1=[2.0, 1.0])
    job = ImageKernelJob(
        "rtm",
        simulation,
        [5.0],
        grid=grid,
        images={"vp": "FWI:Vp"},
        weights=[1.0],
    )
    site = make_site(FakeS3Client({}))
    first = site._make_run_handle(job, "simulation-1")
    first_result = first._make_result(JobStatus(state="completed", return_code=0))
    job.grid.n[0] = 4
    job.grid.x1[0] = 3.0
    job.weights[0] = 2.0
    job.images.clear()
    second = site._make_run_handle(job, "simulation-2")

    for run in (first, first_result):
        assert run.job.grid.shape == (2, 3)
        assert run.job.grid.x1 == [2.0, 1.0]
        assert run.job.weights == [1.0]
        assert run.job.images
    assert second.job.grid.shape == (2, 4)
    assert second.job.images == {}
    assert first.job.grid is not second.job.grid
    assert job.save_path == job._result_path / "imaging"


@pytest.mark.parametrize("method", ["sync_s3", "put"])
@pytest.mark.parametrize("error_kind", ["client", "managed", "unexpected"])
def test_upload_failure_sanitizes_provider_payload_and_traceback(
    tmp_path, caplog, method, error_kind
):
    private = "private-bucket/private-account/private-key?token=synthetic-secret"
    if error_kind == "client":
        error = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": private}}, "PutObject"
        )
    elif error_kind == "managed":
        error = S3UploadFailedError(private)
    else:
        error = OSError(private)
    calls = []

    def upload_file(*args):
        calls.append(args)
        raise error

    site = make_site(SimpleNamespace(upload_file=upload_file))
    site.config = SimpleNamespace(
        s3_bucket="private-bucket", s3_prefix="private-account"
    )
    source = tmp_path / "input.json"
    source.write_text("synthetic input")
    with caplog.at_level("DEBUG"):
        with pytest.raises(RuntimeError, match="Cloud file upload failed") as exc_info:
            getattr(site, method)(source, "private-key")
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert exc_info.value.__context__ is None
    assert exc_info.value.__cause__ is None
    assert "Check your storage access and retry" in str(exc_info.value)
    assert "synthetic-secret" not in rendered
    assert "AccessDenied" not in rendered
    assert private not in rendered + caplog.text
    assert "s3://private-bucket" not in caplog.text
    assert len(calls) == 1


@pytest.mark.parametrize("method", ["sync_s3", "put"])
def test_upload_stops_on_partial_failure_without_deleting_existing_objects(
    tmp_path, method
):
    uploaded = []

    def upload_file(path, bucket, key):
        uploaded.append(key)
        if len(uploaded) == 2:
            raise S3UploadFailedError("synthetic private provider failure")

    site = make_site(SimpleNamespace(upload_file=upload_file))
    site.config = SimpleNamespace(s3_bucket="bucket", s3_prefix="tenant-prefix")
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ["a.json", "b.json", "c.json"]:
        (source / name).write_text("synthetic input")
    with pytest.raises(RuntimeError, match="Cloud file upload failed"):
        getattr(site, method)(source, "project/inputs")
    assert len(uploaded) == 2


@pytest.mark.parametrize("method", ["sync_s3", "put"])
def test_upload_preserves_file_and_nested_directory_destinations(tmp_path, method):
    calls = []
    site = make_site(SimpleNamespace(upload_file=lambda *args: calls.append(args)))
    site.config = SimpleNamespace(s3_bucket="bucket", s3_prefix="tenant-prefix")
    source = tmp_path / "inputs"
    (source / "nested").mkdir(parents=True)
    (source / "a.json").write_text("a")
    (source / "nested/b.json").write_text("b")
    prefix = "tenant-prefix/" if method == "put" else ""
    result = getattr(site, method)(source / "a.json", "single.json")
    assert calls == [(str(source / "a.json"), "bucket", prefix + "single.json")]
    assert result == ("single.json" if method == "sync_s3" else None)
    calls.clear()
    getattr(site, method)(source, "project/inputs")
    assert {call[2] for call in calls} == {
        prefix + "project/inputs/a.json",
        prefix + "project/inputs/nested/b.json",
    }


@pytest.mark.parametrize("method", ["sync_s3", "put"])
def test_upload_rejects_missing_local_path_before_any_provider_call(tmp_path, method):
    site = make_site(SimpleNamespace())
    site.config = SimpleNamespace(s3_bucket="bucket", s3_prefix="tenant-prefix")
    with pytest.raises(FileNotFoundError):
        getattr(site, method)(tmp_path / "missing", "remote-key")


def test_observed_cloud_job_uses_its_accepted_run_without_changing_authoring(tmp_path):
    from frequensolve.imaging.data import _job_trace_stem

    job = result_job(tmp_path / "project-a")
    authored = job._result_path
    job.outputs.traces.path = "nested/traces"
    first = AWSSite._snapshot_run_job(job, "simulation-1")
    job._cloud_result_binding = first._cloud_result_binding
    assert _job_trace_stem(job) == authored / "runs/simulation-1/nested/traces"
    assert job._result_path == authored
    second = AWSSite._snapshot_run_job(job, "simulation-2")
    job._job_id = "simulation-2"
    job._cloud_result_binding = second._cloud_result_binding
    assert _job_trace_stem(job) == authored / "runs/simulation-2/nested/traces"
    assert _job_trace_stem(first) == authored / "runs/simulation-1/nested/traces"
    assert job._result_path == authored


def test_unbound_jobs_and_stale_cloud_bindings_do_not_select_a_run_directory(tmp_path):
    job = result_job(tmp_path / "project-a")
    expected = job.trace_outputs.path
    assert job.trace_path == expected
    job._cloud_result_binding = ("other-run", tmp_path / "unrelated")
    assert job.trace_path == expected


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_attached_cloud_run_uses_owned_producer_mode(tmp_path, image, strict):
    from frequensolve.simulation.artifact_contract import (
        ArtifactCatalog,
        OperationResult,
        TaskPartition,
        TaskResult,
    )

    job, payload, staged = staged_cloud_job(tmp_path, image=image)
    authored_digest = "sha256:" + hashlib.sha256(staged.read_bytes()).hexdigest()
    site = make_site(FakeS3Client({}))
    calls = []

    def details(run_id):
        calls.append(run_id)
        return {
            "id": run_id,
            "outputIdentity": (
                "s3://bucket/project-a/jobs/simulation-a/job-a/results/runs/owned-run/"
            ),
            "strictRetryFingerprint": "a" * 64 if strict else None,
        }

    site.graphql_client = SimpleNamespace(get_simulation_status_details=details)
    run = site.handle(job, job_id="owned-run")
    frozen = site._result_job(run.job)
    expected = frozen.staged_artifact_fingerprints("AWSSite")
    if strict:
        assert expected["job"] == authored_digest
    else:
        payload["result_path"] = "jobs/simulation-a/job-a/results/runs/owned-run"
        if image:
            payload["Image"]["save_path"] = payload["result_path"] + "/image.h5"
        assert (
            expected["job"]
            == "sha256:"
            + hashlib.sha256(
                (json.dumps(payload, sort_keys=True) + "\n").encode()
            ).hexdigest()
        )
    assert frozen._artifact_contract_fingerprints() == expected
    assert frozen._task_reuse_fingerprints() == expected
    assert job.staged_artifact_fingerprints("AWSSite")["job"] == authored_digest
    assert frozen._result_path == job._result_path / "runs/owned-run"
    assert site._result_job(frozen) is frozen
    assert calls == ["owned-run"]
    result = TaskResult(
        path=Path("result.json"),
        result_path=tmp_path,
        partition=TaskPartition(task=1, task_count=1, frequency=complex(10)),
        fingerprints=dict(expected),
        state="success",
        code=0,
        artifacts=(),
    )
    catalog = ArtifactCatalog(result_path=tmp_path, results={1: result})
    site._validate_remote_catalog(frozen, catalog, (1,))
    operation = OperationResult(
        path=Path("pack.json"),
        result_path=tmp_path,
        name="pack",
        generation="owned-generation",
        fingerprints=dict(expected),
        state="success",
        code=0,
        artifacts=(),
    )
    site._validate_remote_operation(frozen, operation)
    for key in expected:
        result.fingerprints[key] = "sha256:" + "d" * 64
        with pytest.raises(RuntimeError, match="does not match"):
            site._validate_remote_catalog(frozen, catalog, (1,))
        result.fingerprints[key] = expected[key]
        operation.fingerprints[key] = "sha256:" + "d" * 64
        with pytest.raises(RuntimeError, match="does not match"):
            site._validate_remote_operation(frozen, operation)
        operation.fingerprints[key] = expected[key]


@pytest.mark.parametrize("identity", ["bad", "", True, "g" * 64])
def test_cloud_rejects_invalid_owned_strict_retry_identity(tmp_path, identity):
    job, _, _ = staged_cloud_job(tmp_path)
    site = make_site(FakeS3Client({}))
    site.graphql_client = SimpleNamespace(
        get_simulation_status_details=lambda run_id: {
            "id": run_id,
            "outputIdentity": "s3://bucket/project-a/jobs/simulation-a/job-a/results/runs/run/",
            "strictRetryFingerprint": identity,
        }
    )
    with pytest.raises(RuntimeError, match="invalid strict-retry identity"):
        site._result_job(site.handle(job, job_id="run").job)


def test_attached_run_logs_keep_the_requested_simulation(tmp_path):
    site, job = cloud_log_site(tmp_path, [log_page("saved failure\n")])
    site._snapshot_run_job = lambda item, run_id: item
    run = site.handle(job, job_id="retained-failed-simulation")
    selected = run.logs(local_dir=tmp_path / "requested-logs", show=False)
    assert selected == tmp_path / "requested-logs"
    assert (selected / "planner.log").read_text() == "saved failure\n"
    assert site.graphql_client.calls[0][0] == "retained-failed-simulation"
    assert job._job_id == "simulation-1"


def test_transient_fetch_uses_operation_without_frequency_tasks(tmp_path):
    fingerprints = {k: "sha256:" + "a" * 64 for k in ("job", "simulation", "outputs")}
    prefix = "project/jobs/simulation/job/results"
    operation = {
        "schema": "fs-operation-result-1",
        "operation": {"name": "transient", "generation": "time-1"},
        "fingerprints": fingerprints,
        "status": {"state": "success", "code": 0},
        "artifacts": [
            {
                "id": "field/step_000000000001",
                "role": "sampled_wavefield",
                "representation": "hdf5_shard",
                "schema": "fs-time-step-1",
                "path": "field/step_000000000001.h5",
                "retention": "durable",
                "bytes": 5,
            }
        ],
    }
    client = FakeS3Client(
        {
            f"{prefix}/_fs_run/operations/transient/result.json": json.dumps(operation),
            f"{prefix}/field/step_000000000001.h5": "field",
        }
    )
    job = SimpleNamespace(
        workflow="transient",
        n_tasks=1,
        project_path=tmp_path / "project",
        _result_path=tmp_path / prefix,
        name="job",
        simulation=SimpleNamespace(name="simulation"),
        staged_artifact_fingerprints=lambda site: fingerprints,
    )
    site = make_site(client)
    site._result_job = lambda selected: selected
    site._s3_result_prefix = lambda selected: prefix
    fetched = site.fetch_artifacts(
        job,
        requests=(ArtifactRequest(role="sampled_wavefield"),),
        include_defaults=False,
    )
    assert fetched == [job._result_path / "field/step_000000000001.h5"]
    assert [d["Key"] for d in client.downloads] == [
        f"{prefix}/_fs_run/operations/transient/result.json",
        f"{prefix}/field/step_000000000001.h5",
    ]
    assert not client.paginate_calls


def relocated_run(tmp_path):
    from frequensolve.orchestrator.sites.aws.graphql_client import GraphQLClient

    job, payload, staged = staged_cloud_job(tmp_path)
    job.simulation._project = SimpleNamespace(name="saved-project")
    original = "project/jobs/simulation-a/job-a"
    payload["result_path"] = f"{original}/results"
    payload["simulation"] = "project/simulations/simulation-a/simulation-a.json"
    raw = json.dumps(payload, indent=3).encode()
    staged.write_bytes(raw)
    prefix = f"{original}/results/runs/simulation-1/"
    trace = "traces/shards/sample.h5"
    site = make_site(FakeS3Client({prefix + trace: "saved trace"}))
    site._emit = lambda *_: None
    result_api(site, job, "project")
    # Keep the original local job fingerprint, independently of remote metadata.
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    job._frozen_staged_provenance["AWSSite"]["job"]["digest"] = digest
    key = prefix + "_fs_run/tasks/task_000001/result.json"
    task = json.loads(site.s3_client.objects[key])
    task["fingerprints"]["job"] = digest
    site.s3_client.objects[key] = json.dumps(task)
    claims = {"sub": "test-owner", "custom:accountId": "test-account"}

    def token():
        encoded = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
        return f"synthetic.{encoded}.synthetic"

    details = {
        "id": "simulation-1",
        "accountId": "test-account",
        "userId": "test-owner",
        "projectId": None,
        "projectKey": "project",
        "projectName": "saved-project",
        "simulationName": "simulation-a",
        "jobName": "job-a",
        "jobFileDataS3Key": f"{original}/job-a.json",
        "outputIdentity": "s3://bucket/" + prefix,
        "resultPrefix": prefix,
        "strictRetryFingerprint": "b" * 64,
    }
    api = GraphQLClient("https://example.invalid", SimpleNamespace(get_id_token=token))

    def query(_, variables):
        assert variables == {"id": "simulation-1"}
        return {"getSimulation": details.copy()}

    api.execute = query
    site.graphql_client = api
    return site, job, details, claims


def test_reopen_relocated_legacy_traces_uses_frozen_staging(tmp_path, monkeypatch):
    site, job, details, _ = relocated_run(tmp_path)
    run = site.handle(job, job_id="simulation-1")
    job.simulation._project.name = "edited-after-attachment"
    monkeypatch.setattr(
        "frequensolve.orchestrator.sites.aws.aws.TraceDataset.from_job",
        lambda bound, *args, **kwargs: bound._result_path,
    )
    monkeypatch.setattr(
        "frequensolve.simulation.jobs.artifacts.TraceOutputHandle.open",
        lambda handle: handle.job.trace_outputs.path,
    )
    root = run.traces()
    assert root == job._result_path / "runs/simulation-1"
    assert (root / "traces/shards/sample.h5").read_text() == "saved trace"
    assert site.s3_client.downloads
    assert all(
        d["Bucket"] == "bucket" and d["Key"].startswith(details["resultPrefix"])
        for d in site.s3_client.downloads
    )
    assert not hasattr(job, "_cloud_project_prefix")


@pytest.mark.parametrize(
    "field, wrong",
    [
        ("id", "other-run"),
        ("accountId", "another-account"),
        ("userId", "another-user"),
        ("projectId", "immutable"),
        ("projectKey", "another-key"),
        ("projectName", "another-name"),
        ("simulationName", "other-simulation"),
        ("jobName", "other-job"),
        ("jobFileDataS3Key", "other/job-a.json"),
        (
            "outputIdentity",
            "s3://other/project/jobs/simulation-a/job-a/results/runs/simulation-1/",
        ),
        (
            "outputIdentity",
            "s3://bucket/project/jobs/simulation-a/job-a/results/runs/other/",
        ),
        ("resultPrefix", "project/jobs/simulation-a/job-a/results/"),
    ],
)
def test_relocated_run_rejects_remote_mismatch_before_s3(tmp_path, field, wrong):
    site, job, details, _ = relocated_run(tmp_path)
    details[field] = wrong
    with pytest.raises(RuntimeError, match="Cloud result location"):
        site.handle(job, job_id="simulation-1").traces()
    client = site.s3_client
    assert client.head_calls == client.downloads == client.paginate_calls == []


def test_relocated_run_requires_tenant_even_if_metadata_is_missing(tmp_path):
    site, job, details, claims = relocated_run(tmp_path)
    del claims["custom:accountId"]
    del details["accountId"]
    with pytest.raises(RuntimeError, match="Cloud result location"):
        site.handle(job, job_id="simulation-1").traces()
    assert not site.s3_client.head_calls


def test_relocated_run_cache_cannot_cross_tenants(tmp_path):
    site, job, _, claims = relocated_run(tmp_path)
    bound = site.handle(job, job_id="simulation-1").job
    site._result_job(bound)
    claims["custom:accountId"] = "different-account"
    with pytest.raises(RuntimeError, match="Cloud result location"):
        site.fetch_traces(bound)
    assert not site.s3_client.head_calls


def test_relocated_run_cannot_guess_a_key_from_remote_metadata(tmp_path):
    site, job, _, _ = relocated_run(tmp_path)
    (job._result_path / "_fs_run/remote/AWSSite/job-a.json").unlink()
    site.graphql_client.get_simulation_status_details = lambda _: {
        "id": "simulation-1",
        "outputIdentity": "s3://bucket/project/jobs/simulation-a/job-a/results/runs/simulation-1/",
    }
    with pytest.raises(RuntimeError, match="original saved project"):
        site.handle(job, job_id="simulation-1").traces()
    assert not site.s3_client.head_calls


def test_relocated_run_never_overrides_immutable_identity(tmp_path):
    from frequensolve.project_identity import ProjectIdentity

    site, job, _, _ = relocated_run(tmp_path)
    ProjectIdentity.new().save_new(job.project_path)
    with pytest.raises(ValueError, match="staged result path"):
        site.handle(job, job_id="simulation-1")
    assert not site.s3_client.head_calls


def test_immutable_cloud_run_rejects_output_under_legacy_folder(tmp_path):
    from frequensolve.project_identity import ProjectIdentity

    project = tmp_path / "project-a"
    project.mkdir()
    ProjectIdentity.new().save_new(project)
    job = result_job(project)
    site = make_site(FakeS3Client({}))
    site.config = SimpleNamespace(s3_bucket="bucket")
    result_api(site, job)
    with pytest.raises(RuntimeError, match="Cloud result location"):
        site.fetch_vtk(job)
    assert site.s3_client.downloads == []


@pytest.mark.parametrize("reject", [False, True])
def test_local_rerun_selects_local_traces_and_preserves_cloud_handle(
    tmp_path, monkeypatch, reject
):
    from frequensolve.imaging.data import _job_trace_stem
    from frequensolve.orchestrator.sites.local.site import LocalSite

    job = result_job(tmp_path / "project-a")
    local_stem = _job_trace_stem(job)
    cloud = AWSSite._snapshot_run_job(job, job._job_id)
    cloud_stem = _job_trace_stem(cloud)
    job._cloud_result_binding = cloud._cloud_result_binding
    assert _job_trace_stem(job) == cloud_stem != local_stem

    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    site = LocalSite(solver_policy="off")
    monkeypatch.setattr(site, "prepare_job", lambda *args, **kwargs: None)

    def submit_tasks(job, **kwargs):
        assert _job_trace_stem(job) == local_stem
        if reject:
            raise ValueError("rejected local submission")
        return []

    monkeypatch.setattr(site, "_submit_local_tasks", submit_tasks)
    if reject:
        with pytest.raises(ValueError, match="rejected local submission"):
            site.submit(job, force=True, pack=False, shutdown_on_completion=False)
        assert _job_trace_stem(job) == cloud_stem
    else:
        handle = site.submit(job, force=True, pack=False)
        assert _job_trace_stem(handle.job) == local_stem
        assert job._job_id is None
    assert _job_trace_stem(cloud) == cloud_stem
    assert cloud._job_id == "simulation-1"
    with pytest.raises(ValueError, match="authored job"):
        site.submit(cloud)
