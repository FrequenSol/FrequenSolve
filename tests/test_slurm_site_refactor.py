import asyncio
import inspect
import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from frequensolve.imaging.jobs import ControlGradientJob
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.orchestrator.sites.base import (
    BaseSite,
    JobStatus,
    RunHandle,
    SubmitPlan,
)
from frequensolve.orchestrator.sites.config_file import _host_tmp_path_for_config
from frequensolve.orchestrator.sites.hpc import (
    SlurmLoginCredentials,
    SlurmPartitionConfig,
    SlurmRunConfig,
    SlurmSite,
    SlurmSiteConfig,
    _normalize_slurm_state,
    _parse_sbatch_job_id,
)
from frequensolve.orchestrator.sites.hpc import site as hpc
from frequensolve.orchestrator.sites.hpc.slurm_helpers import temporary_text_file
from frequensolve.orchestrator.sites.hpc.stampede3 import (
    Stampede3Config,
    Stampede3Site,
    TACCLoginCredentials,
)
from frequensolve.orchestrator.utils.pool import PoolStatus
from frequensolve.orchestrator.utils.progress import status_table_html, wait_all
from frequensolve.project.project import Project
from frequensolve.simulation.jobs import EikonalJob, FrequencyDomainJob
from frequensolve.simulation.outputs import VtkOutput

pytestmark = [pytest.mark.unit, pytest.mark.hpc_hermetic]


class DummyStream:
    def __init__(self, text=""):
        self._text = text

    def read(self):
        return self._text.encode()


class DummyRawClient:
    def exec_command(self, command, environment=None):
        if command == "echo $WORK":
            return None, DummyStream("/scratch/user\n"), DummyStream("")
        if command == "echo $HOSTNAME":
            return None, DummyStream("login\n"), DummyStream("")
        return None, DummyStream(""), DummyStream("")

    def close(self):
        pass


class DummySSHClientClass:
    def __init__(self, client):
        self.client = client
        self.hostname = "login"

    def close(self):
        self.client.close()

    def is_proxy(self):
        return False

    def get_transport(self):
        return None


class DummyCredentials(SlurmLoginCredentials):
    user_env = "DUMMY_HPC_USERNAME"
    pw_env = "DUMMY_HPC_PASSWORD"
    ssh_key_env = "DUMMY_SSH_PASSPHRASE"


class DummyConfig(SlurmSiteConfig):
    def __init__(self, queue="debug"):
        super().__init__(
            hostname="login.example.edu",
            queue=queue,
            mpi_wrapper="srun",
            max_nodes=4,
            cores_per_node=8,
            memory_per_node=1024,
        )


class DummySlurmSite(SlurmSite):
    site_name = "Dummy"
    credentials_cls = DummyCredentials
    config_cls = DummyConfig
    default_queue = "debug"
    default_solver_executable = "/remote/bin/FS_seismic"

    def __init__(self, *args, **kwargs):
        # This transport fake has no solver. Compatibility policies are tested
        # separately against explicit version/identity fixtures.
        kwargs.setdefault("solver_policy", "off")
        super().__init__(*args, **kwargs)

    def authenticate(self, host=None):
        return DummyRawClient()


class DummyJob:
    name = "dummy"
    n_tasks = 4
    _job_id = None

    def is_run_current(self):
        return False

    def write_run_state(self, status="completed", **extra):
        self.last_run_state = status

    def _remote_path(self, work_dir):
        return Path(work_dir) / "jobs" / self.name


class DummyBaseSite(BaseSite):
    def submit(self, job, **kwargs):
        self.submit_kwargs = kwargs
        return RunHandle(
            site=self,
            job=job,
            id="base",
            poll_interval=0,
            _status_fn=lambda run: JobStatus(state="completed", return_code=0),
        )

    def cancel_job(self, job_id: str) -> None:
        self.cancelled = job_id


def test_site_dry_run_reports_run_and_skip_counts_without_task_plan():
    class DryRunJob(DummyJob):
        name = "dry"
        n_tasks = 4
        f_list = [10.0, 20.0, 30.0, 40.0]

        def __init__(self):
            self.saved = False
            self.validated = False
            self.task_plan_called = False

        def save(self):
            self.saved = True

        def validate(self, raise_errors=True):
            self.validated = raise_errors

        def current_tasks(self):
            return [2, 4]

        def task_run_plan(self, reuse=True, force=False):
            self.task_plan_called = True
            raise AssertionError("dry_run must not call task_run_plan")

    site = DummyBaseSite()
    job = DryRunJob()

    plan = site.dry_run(job)

    assert isinstance(plan, SubmitPlan)
    assert plan.n_tasks_to_run == 2
    assert plan.n_tasks_to_skip == 2
    assert plan.pending_tasks == (1, 3)
    assert plan.skipped_tasks == (2, 4)
    assert plan.pending_indices == (0, 2)
    assert plan.pending_frequencies == (10.0, 30.0)
    assert "2 / 4 frequency tasks would run; 2 would skip" in str(plan)
    assert "Pending tasks: 1, 3" in str(plan)
    assert "Skipped tasks: 2, 4" in str(plan)
    assert job.saved is True
    assert job.validated is True
    assert job.task_plan_called is False

    force_plan = site.dry_run(job, skip="false")

    assert force_plan.n_tasks_to_run == 4
    assert force_plan.n_tasks_to_skip == 0
    assert force_plan.pending_tasks == (1, 2, 3, 4)
    assert force_plan.skipped_tasks == ()


def test_generic_slurm_site_can_be_instantiated_without_site_specific_class(
    monkeypatch,
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    site = DummySlurmSite("project/run", default_queue="normal")

    assert site.config.queue == "normal"
    assert site.work_dir == Path("/scratch/user/project/run")
    assert site.executable == "/remote/bin/FS_seismic"
    assert site.mpi_cmd == "srun"
    assert site.config_for_queue("debug").queue == "debug"


def test_slurm_site_defaults_to_frequensolve_under_remote_work(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    site = DummySlurmSite()

    assert site.work_dir == Path("/scratch/user/frequensolve")


def test_slurm_site_uses_configured_base_dir_and_stores_scratch_dir(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    site = DummySlurmSite(
        work_dir="/work/user/frequensolve",
        scratch_dir="/scratch/user/frequensolve",
    )

    assert site.work_dir == Path("/work/user/frequensolve")
    assert site.scratch_dir == Path("/scratch/user/frequensolve")


def test_slurm_site_uses_configured_paths_and_runtime(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    site = DummySlurmSite(
        "project/run",
        solver="/configured/bin/FS",
        work_dir="/configured/work",
        modules=["compiler/1.0", "mpi"],
        environment={"MKL_NUM_THREADS": 4, "OMP_NUM_THREADS": 2},
        username="configured-user",
        credential_store=object(),
    )

    assert site.work_dir == Path("/configured/work/project/run")
    assert site.executable == "/configured/bin/FS"
    runtime_setup = site._runtime_setup_lines()
    assert runtime_setup[:3] == [
        "module load compiler/1.0",
        "module load mpi",
        "LMOD_PAGER=cat module list",
    ]
    assert {
        "export MKL_DYNAMIC=FALSE",
        "export MKL_NUM_THREADS=4",
        "export OMP_WAIT_POLICY=PASSIVE",
        "export KMP_STACKSIZE=20M",
        "export OMP_NUM_THREADS=2",
    } <= set(runtime_setup)
    assert site._render_template(
        "sweep/adaptive_sweep.sh", runtime_setup=[]
    ).startswith("#!/bin/bash")
    assert site.credentials.username == "configured-user"


def test_slurm_site_exposes_configured_tmp_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    config = SlurmSiteConfig(
        hostname="login.example.edu",
        queue="debug",
        tmp_dir="/scratch/user/frequensolve-tmp",
    )
    site = DummySlurmSite("project/run", config=config)
    config_path = tmp_path / "site.toml"
    config_path.write_text(
        f'[host]\ntmp_dir = "{(tmp_path / "local-staging").as_posix()}"\n'
    )
    site._site_config_path = config_path

    assert site.remote_tmp_dir == Path("/scratch/user/frequensolve-tmp")
    assert _host_tmp_path_for_config(site._site_config_path) == (
        tmp_path / "local-staging"
    )
    assert not hasattr(site, "local_host_tmp_dir")
    assert not hasattr(site, "local_host_config")


def test_temporary_slurm_script_does_not_use_current_directory(monkeypatch, tmp_path):
    working_directory = tmp_path / "read-only-cwd"
    working_directory.mkdir()
    working_directory.chmod(0o555)
    monkeypatch.chdir(working_directory)

    try:
        with temporary_text_file(
            "#!/bin/sh\n",
            suffix=".sh",
            prefix="slurm_",
        ) as script_path:
            assert script_path.parent != working_directory
            assert script_path.read_text() == "#!/bin/sh\n"
            assert script_path.stat().st_mode & 0o777 == 0o700
    finally:
        working_directory.chmod(0o755)


def test_slurm_site_rejects_relative_remote_tmp_dir(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    config = SlurmSiteConfig(hostname="login.example.edu", tmp_dir="scratch/tmp")
    site = DummySlurmSite("project/run", config=config)

    with pytest.raises(ValueError, match="tmp_dir.*absolute"):
        _ = site.remote_tmp_dir


@pytest.mark.parametrize("name", ["work_dir", "scratch_dir"])
def test_slurm_site_rejects_relative_remote_work_and_scratch_dirs(monkeypatch, name):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    with pytest.raises(ValueError, match=rf"{name}.*absolute"):
        DummySlurmSite(**{name: "relative/path"})


def test_slurm_fetch_message_uses_multiline_from_to():
    message = SlurmSite._fetch_message(
        "Fetching logs",
        Path("/remote/job/logs"),
        Path("/local/job/logs"),
    )

    assert message == ("Fetching logs\n\tFrom: /remote/job/logs\n\tTo: /local/job/logs")


def test_slurm_site_rejects_string_modules_and_secret_environment(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    with pytest.raises(ValueError, match="modules must be an array"):
        DummySlurmSite(
            "project/run",
            work_dir="/scratch/user",
            modules="compiler mpi",
        )
    with pytest.raises(ValueError, match="Credential variable"):
        DummySlurmSite(
            "project/run",
            work_dir="/scratch/user",
            environment={"SERVICE_PASSWORD": "secret"},
        )


def test_slurm_site_handles_missing_job_id_without_remote_cancel(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    site = DummySlurmSite("project/run")

    assert site.update_status() == "unknown"
    assert site.pool.status == "unknown"
    assert site.deprovision() is False


def test_slurm_state_and_sbatch_parsing_helpers():
    assert _normalize_slurm_state("R") == "running"
    assert _normalize_slurm_state("COMPLETED") == "complete"
    assert _normalize_slurm_state("CANCELLED by 1234") == "cancelled"
    assert _normalize_slurm_state("") == "unknown"
    assert _parse_sbatch_job_id("Submitted batch job 12345") == "12345"
    with pytest.raises(ValueError, match="failed to get job ID"):
        _parse_sbatch_job_id("no job id")


def test_sbatch_stderr_with_job_id_is_not_logged_as_error(monkeypatch, caplog):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    monkeypatch.setattr(
        site,
        "run_login_cmd",
        lambda cmd: (
            None,
            DummyStream("Submitted batch job 12345\n"),
            DummyStream("module reload notice\n"),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger=hpc.__name__):
        job_id = site._submit_sbatch("sbatch job.sh")

    assert job_id == "12345"
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    assert any("sbatch stderr" in record.message for record in caplog.records)


def test_legacy_slurm_public_methods_are_removed():
    assert not hasattr(SlurmSite, "submit_SLURM")
    assert not hasattr(SlurmSite, "submit_slurm")
    assert not hasattr(SlurmSite, "wait_completion")
    assert not hasattr(SlurmSite, "attach_to_existing_job")
    assert not hasattr(SlurmSite, "wait_provisioned")


def test_run_handle_wait_and_await():
    site = DummyBaseSite()
    job = DummyJob()
    states = iter(["pending", "running", "completed"])

    def poll(run):
        return JobStatus(state=next(states), return_code=0, job_id="1")

    run = RunHandle(site=site, job=job, id="1", poll_interval=0.0, _status_fn=poll)

    result = run.wait(timeout=1.0)

    assert result.successful
    assert result.status.state == "completed"

    async_states = iter(["pending", "completed"])
    async_run = RunHandle(
        site=site,
        job=job,
        id="2",
        poll_interval=0.0,
        _status_fn=lambda run: JobStatus(
            state=next(async_states), return_code=0, job_id="2"
        ),
    )

    async def wait_for_run():
        return await async_run

    async_result = asyncio.run(wait_for_run())

    assert async_result.successful
    assert async_result.status.state == "completed"


def test_run_handle_watch_finalizes_terminal_status():
    site = DummyBaseSite()
    job = DummyJob()
    states = iter(["running", "completed"])
    finalized = []

    def poll(run):
        return JobStatus(state=next(states), return_code=0, job_id="watch")

    def finalize(run, status):
        finalized.append(status.state)
        return run._make_result(
            JobStatus(
                state="completed",
                return_code=0,
                job_id=status.job_id,
                message="packed",
            )
        )

    run = RunHandle(
        site=site,
        job=job,
        id="watch",
        poll_interval=0.0,
        _status_fn=poll,
        _finalize_fn=finalize,
    )

    statuses = list(run.watch(timeout=1.0, poll_interval=0.0))

    assert [status.state for status in statuses] == ["running", "completed"]
    assert finalized == ["completed"]
    assert statuses[-1].message == "packed"
    assert run.wait().status.message == "packed"


def test_run_handle_wait_prints_status_output_by_default(capsys):
    site = DummyBaseSite(verbose=False)
    run = site.submit(DummyJob())

    run.wait(timeout=1.0, poll_interval=0.0)

    captured = capsys.readouterr()
    assert "DummyBaseSite: completed" in captured.out
    assert "\033[" not in captured.out


def test_skipped_run_handle_prints_status_by_default(capsys):
    site = DummyBaseSite(verbose=False)

    RunHandle.skipped(site, DummyJob())

    captured = capsys.readouterr()
    assert "DummyBaseSite: skipped - Run is current" in captured.out
    assert "\033[" not in captured.out


class _TerminalStdout(io.StringIO):
    def isatty(self):
        return True


def test_status_is_coloured_only_on_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    terminal = _TerminalStdout()
    monkeypatch.setattr(sys, "stdout", terminal)

    RunHandle.skipped(DummyBaseSite(verbose=False), DummyJob())

    assert terminal.getvalue() == (
        "\033[38;5;244mDummyBaseSite: \033[38;5;244mskipped\033[0m - Run is current\n"
    )


def test_status_is_plain_in_notebooks_and_with_no_color(monkeypatch):
    import frequensolve.orchestrator.sites.base as base

    terminal = _TerminalStdout()
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setattr(base, "_check_if_notebook", lambda: True)
    # A notebook shows a skipped run in the run table at wait(), not at submit.
    RunHandle.skipped(DummyBaseSite(verbose=False), DummyJob())
    assert terminal.getvalue() == ""
    skipped = JobStatus(state="skipped", return_code=0, message="Run is current")
    DummyBaseSite(verbose=False)._emit_status(skipped)
    monkeypatch.setattr(base, "_check_if_notebook", lambda: False)
    monkeypatch.setenv("NO_COLOR", "1")
    RunHandle.skipped(DummyBaseSite(verbose=False), DummyJob())

    assert terminal.getvalue() == "DummyBaseSite: skipped - Run is current\n" * 2


def test_run_handle_cancel_delegates_to_site():
    site = DummyBaseSite()
    run = RunHandle(site=site, job=DummyJob(), id="123")

    run.cancel()

    assert site.cancelled == "123"


def test_site_run_separates_submit_and_wait_options():
    site = DummyBaseSite()

    result = site.run(DummyJob(), timeout=1.0, poll_interval=0.0, force=True)

    assert result.successful
    assert site.submit_kwargs == {"force": True}


def test_base_handle_requires_polling_support():
    class SiteWithoutPolling(BaseSite):
        def submit(self, job, **kwargs):
            raise NotImplementedError

        def cancel_job(self, job_id: str) -> None:
            pass

    with pytest.raises(NotImplementedError, match="cannot poll"):
        SiteWithoutPolling().handle(DummyJob(), job_id="1")


def test_slurm_site_accepts_run_config(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    run_config = SlurmRunConfig(queue="normal", nodes=2, duration="00-00:30:00")
    site = DummySlurmSite("project/run", run_config=run_config)

    assert site.run_config is run_config
    assert site.run_config.nodes == 2


def test_existing_slurm_directive_formats_remain_supported(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        queue="cpu,gpu",
        account="project.team+shared",
        notify_on="all",
        notify_email="first.last%tag@example.com",
    )

    assert "#SBATCH -p cpu,gpu" in script
    assert "#SBATCH -A project.team+shared" in script
    assert "#SBATCH --mail-type=ALL" in script
    assert "#SBATCH --mail-user=first.last%tag@example.com" in script


@pytest.mark.parametrize("field", ["queue", "account", "notify_email"])
def test_slurm_directive_newline_is_rejected_at_script_boundary(monkeypatch, field):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    values = {field: "safe\n#SBATCH --array=1-999"}

    with pytest.raises(ValueError, match="control characters"):
        site._sweep_SLURM_script(
            n_tasks=1,
            n_nodes=1,
            stdout="/scratch/user/jobs/simple/freq/logs",
            **values,
        )


def test_slurm_site_verbose_initialization(monkeypatch, capsys):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)

    DummySlurmSite("project/run", verbose=True)

    captured = capsys.readouterr()
    assert "Dummy initialized with work_dir: /scratch/user/project/run" in captured.out


def test_slurm_submit_auto_uses_batch_when_not_attached(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite(
        "project/run",
        run_config=SlurmRunConfig(queue="debug", nodes=2, duration="00-00:30:00"),
    )
    seen = {}

    def fake_submit(job, config, **kwargs):
        seen["config"] = config
        return "77"

    monkeypatch.setattr(site, "_submit_slurm_batch", fake_submit)

    run = site.submit(DummyJob(), fetch=True)

    assert isinstance(run, RunHandle)
    assert run.id == "77"
    assert run.mode == "batch"
    assert run._pending_fetch_fn is not None
    assert seen["config"].nodes == 2
    assert seen["config"].queue == "debug"


@pytest.mark.parametrize("skip", [False, "false"])
def test_slurm_submit_skip_false_passes_fresh_to_batch(monkeypatch, skip):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    seen = {}

    class CurrentJob(DummyJob):
        def is_run_current(self):
            return True

    def fake_submit(job, config, **kwargs):
        seen["fresh"] = kwargs.get("fresh")
        return "79"

    monkeypatch.setattr(site, "_submit_slurm_batch", fake_submit)

    run = site.submit(CurrentJob(), skip=skip)

    assert run.id == "79"
    assert seen["fresh"] is True


def test_slurm_submit_overrides_site_run_config(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite(
        "project/run",
        run_config=SlurmRunConfig(queue="debug", nodes=1, duration="00-00:30:00"),
    )
    seen = {}

    def fake_submit(job, config, **kwargs):
        seen["config"] = config
        return "78"

    monkeypatch.setattr(site, "_submit_slurm_batch", fake_submit)

    run = site.submit(
        DummyJob(),
        nodes=3,
        queue="normal",
        ranks_per_node=7,
        duration="00-00:45:00",
        mpi_async_progress=False,
        scheduler_heartbeat_timeout=17,
        mpi_health_check_timeout="00:03:00",
    )

    assert seen["config"].nodes == 3
    assert seen["config"].queue == "normal"
    assert seen["config"].ranks_per_node == 7
    assert seen["config"].duration == "00-00:45:00"
    assert seen["config"].mpi_async_progress is False
    assert seen["config"].scheduler_heartbeat_timeout == 17.0
    assert seen["config"].mpi_health_check_timeout == "0-00:03:00"
    assert run.backend["mpi_async_progress"] is False
    assert run.backend["scheduler_heartbeat_timeout"] == 17.0


@pytest.mark.parametrize("options", [{"retry": "true"}, {"retry": True, "force": True}])
def test_slurm_retry_option_rejects_invalid_or_conflicting_requests(
    monkeypatch, options
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    with pytest.raises(ValueError, match="retry"):
        site.submit(DummyJob(), **options)


def test_slurm_submit_exposes_direct_resource_parameters():
    parameters = inspect.signature(SlurmSite.submit).parameters

    assert {"queue", "nodes", "ranks_per_node", "duration"} <= set(parameters)


def test_slurm_run_config_normalizes_rank_aliases():
    config = SlurmRunConfig(
        procs_per_node=4,
        procs_per_task=2,
    )

    assert config.ranks_per_node == 4
    assert config.ranks_per_task == 2
    assert config.procs_per_node == 4
    assert config.procs_per_task == 2
    assert config.mpi_async_progress is False
    assert SlurmRunConfig(tolerate_failures=None).tolerate_failures is None

    merged = config.merged(ranks_per_node=8, procs_per_task=3)

    assert merged.ranks_per_node == 8
    assert merged.ranks_per_task == 3
    assert merged.mpi_async_progress is False
    with pytest.raises(ValueError, match="Pass either"):
        config.merged(ranks_per_node=8, procs_per_node=4)

    with pytest.raises(ValueError, match="mpi_async_progress"):
        SlurmRunConfig(mpi_async_progress="yes")

    with pytest.raises(NotImplementedError, match="race during MPI initialization"):
        SlurmRunConfig(mpi_async_progress=True)


def test_slurm_run_config_validates_scheduler_heartbeat_timeout():
    assert SlurmRunConfig().scheduler_heartbeat_timeout == 300.0
    assert (
        SlurmRunConfig(scheduler_heartbeat_timeout=None).scheduler_heartbeat_timeout
        is None
    )

    with pytest.raises(ValueError, match="scheduler_heartbeat_timeout"):
        SlurmRunConfig(scheduler_heartbeat_timeout=0)


def test_existing_slurm_run_config_public_call_shape_is_unchanged():
    assert tuple(inspect.signature(SlurmRunConfig).parameters) == (
        "queue",
        "nodes",
        "duration",
        "ranks_per_node",
        "ranks_per_task",
        "mpi_async_progress",
        "tolerate_failures",
        "account",
        "notify_on",
        "notify_email",
        "poll_interval",
        "scheduler_heartbeat_timeout",
        "run_path",
        "slurm_args",
        "mpi_health_check_timeout",
        "session_command_timeout",
        "aliases",
    )
    config = SlurmRunConfig(
        "existing-partition",
        2,
        "00-00:30:00",
        4,
        2,
        False,
        3,
        "existing-account",
        "fail",
        "notify@example.com",
        7,
        90,
        "/scratch/project",
        ["--exclusive"],
        mpi_health_check_timeout="00:02:00",
    )
    assert config.queue == "existing-partition"
    assert config.account == "existing-account"
    assert config.poll_interval == 7
    assert config.scheduler_heartbeat_timeout == 90
    assert config.run_path == "/scratch/project"
    assert config.slurm_args == ["--exclusive"]
    assert config.mpi_health_check_timeout == "0-00:02:00"


def test_slurm_site_config_preserves_existing_positional_arguments():
    config = SlurmSiteConfig(
        "login.example.edu",
        2222,
        None,
        None,
        "debug",
        "SLURM",
        "srun",
        7,
        "existing-account",
        "/tmp/project",
        "00-00:30:00",
        1,
        2,
        8,
        2,
        32768,
        1,
        {},
        launcher_args=["--wait=30"],
    )
    assert config.poll_interval == 7
    assert config.account == "existing-account"
    assert config.tmp_dir == "/tmp/project"
    assert config.max_duration == "00-00:30:00"
    assert (config.min_nodes, config.max_nodes) == (1, 2)
    assert (config.cores_per_node, config.sockets_per_node) == (8, 2)
    assert (config.memory_per_node, config.gpus_per_node) == (32768, 1)
    assert config.partitions == {}
    assert config.launcher_args == ("--wait=30",)


def test_slurm_run_config_validates_mpi_health_check_timeout():
    assert SlurmRunConfig().mpi_health_check_timeout is None
    assert (
        SlurmRunConfig(mpi_health_check_timeout="00:02:00").mpi_health_check_timeout
        == "0-00:02:00"
    )

    with pytest.raises(ValueError, match="mpi_health_check_timeout"):
        SlurmRunConfig(mpi_health_check_timeout="invalid")
    with pytest.raises(ValueError, match="greater than zero"):
        SlurmRunConfig(mpi_health_check_timeout="00:00:00")


def test_job_save_for_remote_writes_remote_absolute_result_path(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    remote_project = Path("/scratch/user/project/run")

    local_job, remote_job = job.save_for_remote("Dummy", remote_project)
    payload = json.loads(Path(local_job).read_text())
    local_payload = json.loads(job.job_file.read_text())

    assert remote_job == remote_project / "jobs" / "simple" / "freq" / "freq.json"
    assert local_job != job.job_file
    assert local_payload["project_path"] == str(project.path)
    assert payload["project_path"] == str(remote_project)
    assert payload["simulation"] == str(
        remote_project / "simulations" / "simple" / "simple.json"
    )
    assert payload["result_path"] == str(
        remote_project / "jobs" / "simple" / "freq" / "results"
    )
    assert str(tmp_path) not in json.dumps(payload)


def test_remote_staging_can_omit_run_identity_without_changing_authored_history(
    tmp_path,
):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    staged, _ = job.save_for_remote("Cloud", "project", include_job_id=False)
    before = staged.read_bytes()
    staged_sim, _ = job.save_simulation_for_remote("Cloud", "project")
    simulation_before = staged_sim.read_bytes()
    job._job_id = "completed-cloud-run"
    staged, _ = job.save_for_remote("Cloud", "project", include_job_id=False)
    assert staged.read_bytes() == before
    assert json.loads(job.job_file.read_text())["job_id"] == "completed-cloud-run"
    staged_sim, _ = job.save_simulation_for_remote("Cloud", "project")
    assert staged_sim.read_bytes() == simulation_before
    assert job.staged_artifact_fingerprints("Cloud") is not None


def test_project_transfer_keeps_mesh_paths_remote_safe(tmp_path):
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="axisym", physics="acoustic", dimension=2)
    mesh_file = project.path / "simulations" / "axisym" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    remote = Path("/scratch/user/copied_project")
    staging_parent = tmp_path / "transfer-staging"
    config_path = tmp_path / "site.toml"
    config_path.write_text(f'[host]\ntmp_dir = "{staging_parent.as_posix()}"\n')
    captured = {}
    targets = []

    class CaptureSite:
        work_dir = remote
        _site_config_path = config_path

        def put(self, local, target):
            local = Path(local)
            target = Path(target)
            targets.append(target)
            if local.is_dir():
                captured["staging_parent"] = local.parent.parent
                sim_json = local / "axisym" / "axisym.json"
                captured["simulation"] = json.loads(sim_json.read_text())
                captured["mesh_exists"] = (local / "axisym" / "mesh.gmp").exists()

    sim_payload = json.loads(sim.save().read_text())

    assert sim_payload["Mesh"]["file"] == "simulations/axisym/mesh.gmp"

    project._transfer(CaptureSite())

    assert captured["mesh_exists"] is True
    assert captured["staging_parent"] == staging_parent
    assert remote not in targets
    assert remote / "simulations" in targets
    assert project.path not in captured["staging_parent"].parents
    assert captured["simulation"]["project_path"] == str(remote)
    assert captured["simulation"]["Mesh"]["file"] == "simulations/axisym/mesh.gmp"
    assert str(tmp_path) not in json.dumps(captured["simulation"])


def test_slurm_job_transfer_overwrites_remote_simulation_and_mesh(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="axisym", physics="acoustic", dimension=2)
    mesh_file = project.path / "simulations" / "axisym" / "mesh.gmp"
    mesh_file.parent.mkdir(parents=True, exist_ok=True)
    mesh_file.write_text("mesh")
    sim.mesh = MeshManager(file=mesh_file, format="Gmsh")
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    puts = []
    captured = {}
    claimed = []

    def fake_put(local, remote):
        assert claimed == [project.path]
        local = Path(local)
        remote = Path(remote)
        puts.append((local, remote))
        if remote == site.work_dir / "simulations" / "axisym" / "axisym.json":
            captured["simulation"] = json.loads(local.read_text())

    monkeypatch.setattr(site, "put", fake_put)
    monkeypatch.setattr(
        site, "put_files", lambda pairs, **kwargs: [fake_put(*pair) for pair in pairs]
    )
    monkeypatch.setattr(site, "run_login", lambda cmd: "")
    monkeypatch.setattr(site, "_claim_remote_project", claimed.append)

    site._transfer_SLURM_job("script", job)

    remote_paths = {remote for _local, remote in puts}
    assert site.work_dir / "simulations" / "axisym" / "axisym.json" in remote_paths
    assert site.work_dir / "simulations" / "axisym" / "mesh.gmp" in remote_paths
    assert site.work_dir / "jobs" / "axisym" / "freq" / "freq.json" in remote_paths
    assert site.work_dir / "adaptive_scheduler.py" in remote_paths
    runner = next(
        local for local, remote in puts if remote.name == "adaptive_scheduler.py"
    )
    assert runner.name == "adaptive_scheduler.py"
    assert captured["simulation"]["project_path"] == str(site.work_dir)
    assert captured["simulation"]["Mesh"]["file"] == "simulations/axisym/mesh.gmp"
    assert str(tmp_path) not in json.dumps(captured["simulation"])


def test_slurm_batch_maps_local_project_run_path_to_remote(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    seen = {}

    def fake_script(**kwargs):
        seen["script_kwargs"] = kwargs
        return "script"

    monkeypatch.setattr(site, "_sweep_SLURM_script", fake_script)
    monkeypatch.setattr(
        site,
        "_transfer_SLURM_job",
        lambda script, job: (
            Path("/scratch/user/project/run/sweep.slurm"),
            Path("job"),
        ),
    )

    def fake_submit_sbatch(cmd):
        seen["cmd"] = cmd
        return "88"

    monkeypatch.setattr(site, "_submit_sbatch", fake_submit_sbatch)
    monkeypatch.setattr(
        site, "_store_remote_run_records", lambda job, record=None: None
    )

    site._submit_slurm_batch(
        job,
        SlurmRunConfig(queue="debug", run_path=project.path),
    )

    assert seen["script_kwargs"]["run_path"] == site.work_dir
    assert "executable" not in seen["script_kwargs"]
    assert seen["cmd"].startswith(
        f"mkdir -p {site.work_dir}/jobs/simple/freq/logs/batch"
    )
    assert f"{site.work_dir}/jobs/batch" not in seen["cmd"]
    assert (
        f"rm -f {site.work_dir}/jobs/simple/freq/logs/scheduler_status.json"
        in seen["cmd"]
    )
    record = job.latest_run(site="Dummy")
    assert record is not None
    assert record.scheduler_id == "88"
    assert record.job_file == site.work_dir / "jobs" / "simple" / "freq" / "freq.json"


def test_batch_hpc_script_uses_fs_seismic_router_in_scheduler_config(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        executable="/remote/bin/fs3d",
    )

    assert "executable=/remote/bin/FS_seismic\n" in script
    assert '"executable": "/remote/bin/FS_seismic"' in script
    assert "/remote/bin/fs3d" not in script


def test_batch_hpc_script_keeps_scheduler_logs_with_job_logs(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    log_dir = "/scratch/user/jobs/simple/freq/logs"

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout=log_dir,
    )

    assert f"#SBATCH -o {log_dir}/batch/job_%j.o" in script
    assert f"#SBATCH -e {log_dir}/batch/job_%j.e" in script
    assert "jobs/batch" not in script
    assert 'mkdir -p "$dir_out/batch"' in script
    assert "! -name batch -exec rm -rf -- {} +" in script
    sizing_file = "/scratch/user/jobs/simple/freq/FS_sizing.json"
    assert f"sizing_json={sizing_file}" in script
    assert f'"sizing_json": "{sizing_file}"' in script


def test_batch_hpc_script_preserves_explicit_sizing_path(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    sizing_file = "/scratch/user/checkpoints/custom-sizing.json"

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        sizing_json=sizing_file,
    )

    assert f"sizing_json={sizing_file}" in script
    assert f'"sizing_json": "{sizing_file}"' in script


def test_adaptive_slurm_script_renders_pending_task_indices(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    script = site._sweep_SLURM_script(
        n_tasks=2,
        n_job_tasks=5,
        task_indices=[2, 5],
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        duration="00-00:10:00",
    )

    assert "n_tasks=2" in script
    assert "n_job_tasks=5" in script
    assert '"task_indices": [' in script
    assert "    2," in script
    assert "    5" in script
    assert '"skip_sizing": false' in script
    assert "--job $job_file" in script
    assert "adaptive_scheduler.py" in script
    assert '--validate-sizing "$sizing_json" "$n_job_tasks"' in script
    assert "memory_bytes" not in script


def test_slurm_scripts_use_profile_runtime_setup(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite(
        "project/run",
        work_dir="/scratch/user",
        modules=["compiler suite", "mpi/5"],
        environment={"OMP_NUM_THREADS": "3", "VALUE": "two words"},
    )

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        duration="00-00:10:00",
    )

    assert "module load 'compiler suite'" in script
    assert "module load mpi/5" in script
    assert "export MKL_DYNAMIC=FALSE" in script
    assert "export MKL_NUM_THREADS=1" in script
    assert "export OMP_WAIT_POLICY=PASSIVE" in script
    assert "export KMP_STACKSIZE=20M" in script
    assert "export OMP_NUM_THREADS=3" in script
    assert "export OMP_NUM_THREADS=$n_threads" in script
    assert '"omp_threads": 1' in script
    assert "export VALUE='two words'" in script
    assert "intel/25.1" not in script


def test_slurm_runtime_setup_expands_profile_environment_after_modules(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite(
        "project/run",
        modules=["dependency/1", "parallel-hdf5/2"],
        environment={
            "LD_LIBRARY_PATH": "${PARALLEL_HDF5_LIB}:${LD_LIBRARY_PATH}",
        },
    )

    lines = site._runtime_setup_lines()

    assert lines.index("module load dependency/1") < lines.index(
        "module load parallel-hdf5/2"
    )
    assert lines.index("module load parallel-hdf5/2") < lines.index(
        "LMOD_PAGER=cat module list"
    )
    assert lines.index("LMOD_PAGER=cat module list") < lines.index(
        'export LD_LIBRARY_PATH="${PARALLEL_HDF5_LIB}:${LD_LIBRARY_PATH}"'
    )


def test_slurm_runtime_environment_expands_only_simple_braced_references():
    value = "${SAFE}:$(unsafe):`unsafe`:$HOME"

    quoted = hpc._quote_runtime_environment_value(value)

    assert quoted == '"${SAFE}:\\$(unsafe):\\`unsafe\\`:\\$HOME"'


def test_slurm_batch_mpi_async_progress_reserves_one_core_per_rank(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    spr = Stampede3Config("spr")
    monkeypatch.setattr(site, "config_for_partition", lambda queue: spr)

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/freq/logs",
        duration="00-00:10:00",
        queue="spr",
        ranks_per_node=8,
        mpi_async_progress=True,
    )

    assert "n_threads=13" in script
    assert "export OMP_NUM_THREADS=$n_threads" in script
    assert "export OMP_PLACES=cores" in script
    assert "export OMP_PROC_BIND=close" in script
    assert "export I_MPI_ASYNC_PROGRESS=1" in script
    assert "export I_MPI_ASYNC_PROGRESS_THREADS=1" in script
    assert "export I_MPI_ASYNC_PROGRESS_PIN=13,27,41,55,69,83,97,111" in script
    assert '"omp_threads": 13' in script
    assert '-nthreads "$n_threads"' in script


def test_slurm_mpi_async_progress_validates_rank_core_layout():
    with pytest.raises(ValueError, match="evenly divisible"):
        SlurmSite._mpi_async_progress_layout(
            cores_per_node=10,
            ranks_per_node=3,
        )

    with pytest.raises(ValueError, match="at least two cores"):
        SlurmSite._mpi_async_progress_layout(
            cores_per_node=8,
            ranks_per_node=8,
        )


def test_adaptive_slurm_script_skips_sizing_for_single_task(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_job_tasks=5,
        task_indices=[4],
        n_nodes=2,
        ranks_per_node=4,
        stdout="/scratch/user/jobs/simple/freq/logs",
        duration="00-00:10:00",
    )

    assert '"skip_sizing": true' in script
    assert "--init-no-size" in script
    assert '--init-no-size > "$dir_out/init.log" 2>&1' in script
    assert '"total_ranks": 8' in script
    assert '"task_indices": [' in script
    assert "    4" in script


def test_adaptive_slurm_mpi_health_failure_is_typed_and_stops_before_sizing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    launcher = tmp_path / "fake-srun"
    launcher_args = tmp_path / "launcher-args.txt"
    launcher.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" > "$FAKE_SRUN_ARGS"\nexit 86\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    monkeypatch.setenv("FAKE_SRUN_ARGS", str(launcher_args))
    monkeypatch.setenv("SLURM_JOB_ID", "4815")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "hpcsr[0103,0120]")
    config = SlurmSiteConfig(
        hostname="login.example.edu",
        queue="debug",
        mpi_wrapper=str(launcher),
        launcher_args=("--kill-on-bad-exit=1", "--wait=30"),
        max_nodes=4,
        cores_per_node=8,
        memory_per_node=1024,
    )
    # No solver installation exists on this host to select a runtime from.
    site = DummySlurmSite("project/run", config=config, solver_runtime=False)
    output = tmp_path / "logs"
    script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=2,
        ranks_per_node=4,
        stdout=str(output),
        duration="00-00:10:00",
        run_path=str(tmp_path),
        mpi_health_check_timeout="0-00:02:00",
    )
    sweep = tmp_path / "sweep.sh"
    sweep.write_text(script, encoding="utf-8")

    completed = subprocess.run(
        ["bash", str(sweep), str(tmp_path / "job.json")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 86
    launched = launcher_args.read_text(encoding="utf-8")
    assert "--kill-on-bad-exit=1 --wait=30" in launched
    assert "--time=0-00:02:00" in launched
    assert "-n 8" in launched
    assert "--mpi-health-check" in launched
    health = json.loads((output / "mpi_health_status.json").read_text())
    assert health["state"] == "failed"
    assert health["return_code"] == 86
    assert health["job_id"] == "4815"
    assert health["nodelist"] == "hpcsr[0103,0120]"
    status = json.loads((output / "scheduler_status.json").read_text())
    assert status["state"] == "failed"
    assert status["phase"] == "mpi_startup"
    assert status["mpi_health_check"] == health
    assert not (output / "init.log").exists()


_SWEEP_SOLVER = """\
#!{python}
import hashlib
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
job = json.loads(Path(args[args.index("--job") + 1]).read_text())
run_root = Path(job["project_path"], job["result_path"], "_fs_run")
with (Path(job["project_path"]) / "launches.jsonl").open("a") as stream:
    stream.write(json.dumps(args) + "\\n")
if "--task" in args:
    step, run_dir = "task", run_root / "tasks" / "task_{{:06d}}".format(
        int(args[args.index("--task") + 1])
    )
elif "--smooth" in args:
    step, run_dir = "smooth", run_root / "operations" / "smooth"
    Path(job["project_path"], "smooth-ran").touch()
elif "--pack" in args:
    step, run_dir = "pack", run_root / "operations" / "pack"
else:
    step, run_dir = "init", run_root / "operations" / "init"
if "--sizing" in args and job.get("count"):
    Path(args[args.index("--sizing") + 1]).write_text(
        json.dumps({{"task": [{{"memory": "1 GB"}}] * job["count"]}})
    )
if step == "task" and os.environ["FAKE_FAIL_STEP"] not in ("task", "missing"):
    run_dir.mkdir(parents=True, exist_ok=True)
    failed = os.environ["FAKE_FAIL_STEP"] == "numerical"
    digest = hashlib.sha256(Path(args[args.index("--job") + 1]).read_bytes()).hexdigest()
    if os.environ["FAKE_FAIL_STEP"] == "stale":
        digest = "0" * 64
    artifact = run_root.parent / ("image-" + run_dir.name)
    if os.environ["FAKE_FAIL_STEP"] == "escaped":
        source = run_root.parent.parent / "external"
        source.write_bytes(b"data")
        artifact.symlink_to(source)
    else:
        artifact.write_bytes(b"" if os.environ["FAKE_FAIL_STEP"] == "empty" else b"data")
    artifacts = [{{"role": "image", "retention": "durable", "path": artifact.name,
                  "bytes": 5 if os.environ["FAKE_FAIL_STEP"] == "truncated" else artifact.stat().st_size}}]
    (run_dir / "result.json").write_text(json.dumps({{
        "schema": "fs-task-result-2",
        "partition": {{"task": int(args[args.index("--task") + 1]), "task_count": job.get("count", 1)}},
        "artifacts": [] if os.environ["FAKE_FAIL_STEP"] == "uncatalogued" else artifacts,
        "fingerprints": {{"job": "sha256:" + digest, "compatibility": "sha256:" + "2"*64}},
        "status": {{"state": "failed" if failed else "success", "code": 2 if failed else 0}},
        "solver": {{"convergence": {{"converged": not failed, "failure_count": int(failed),
                                   "status": "failed" if failed else "converged"}}}},
    }}))
if step != os.environ["FAKE_FAIL_STEP"]:
    sys.exit(0)
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "error.json").write_text(json.dumps({{
    "schema": "fs-error-1",
    "message": step + " cannot continue: " + os.environ["FAKE_REASON"],
}}))
print("Error: " + step + " log line")
print("ERROR STOP Job failed")
sys.exit(1)
"""


def _fake_slurm_allocation(monkeypatch, tmp_path, ranks):
    controller = tmp_path / "scontrol"
    controller.write_text('#!/bin/sh\nprintf "node0\\n"\n')
    controller.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node0")
    monkeypatch.setenv("SLURM_TASKS_PER_NODE", str(ranks))
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE", raising=False)


def _prepare_adaptive_sweep(monkeypatch, tmp_path, fail_step):
    _fake_slurm_allocation(monkeypatch, tmp_path, 1)
    solver = tmp_path / "fake-solver"
    solver.write_text(_SWEEP_SOLVER.format(python=sys.executable), encoding="utf-8")
    solver.chmod(0o755)
    launcher = tmp_path / "srun"
    launcher.write_text(
        "#!/bin/sh\nexport SLURM_PROCID=0 SLURM_STEP_ID=1\n"
        'while [ "$#" -gt 0 ] && [ "$1" != "$FAKE_SOLVER" ] && [ "$1" != /bin/sh ]; do shift; done\n'
        'exec "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps({"project_path": str(tmp_path), "result_path": "results"})
    )
    monkeypatch.setenv("FAKE_SOLVER", str(solver))
    monkeypatch.setenv("FAKE_FAIL_STEP", fail_step)
    monkeypatch.setenv("FAKE_REASON", "observed data missing")
    return solver, launcher, job_file


@pytest.mark.parametrize(
    "imaging,pack,fail_step,exit_code,final_steps",
    [
        (True, True, "", 0, ["--smooth", "--pack"]),
        (True, False, "", 0, ["--smooth"]),
        (True, True, "task", 1, []),
        (True, True, "numerical", 1, []),
        (True, True, "missing", 1, []),
        (True, True, "stale", 1, []),
        (True, True, "truncated", 1, []),
        (True, True, "empty", 1, []),
        (True, True, "escaped", 1, []),
        (True, True, "uncatalogued", 1, []),
        (True, True, "pack", 1, ["--smooth", "--pack"]),
        (True, True, "smooth", 1, ["--smooth"]),
        (False, True, "", 0, ["--pack"]),
        (False, True, "task", 0, ["--pack"]),
    ],
)
def test_render_allocation_postprocessing(
    monkeypatch, tmp_path, imaging, pack, fail_step, exit_code, final_steps
):
    from frequensolve.adaptive import AdaptivePool, render_allocation

    solver, launcher, job_file = _prepare_adaptive_sweep(
        monkeypatch, tmp_path, fail_step
    )
    if imaging:
        job_file.write_text(
            json.dumps(
                {
                    **json.loads(job_file.read_text()),
                    "_type": "ImageKernelJob",
                    "Imaging": {},
                }
            )
        )
    output = tmp_path / "logs"
    script = render_allocation(
        pool=AdaptivePool(1, 1, 1, 2048, 60, "cpu-single"),
        job_file=str(job_file),
        run_path=str(tmp_path),
        output=str(output),
        executable=str(solver),
        mpi=str(launcher),
        mpi_args=[],
        task_count=1,
        imaging=imaging,
        pack=pack,
    )
    completed = subprocess.run(
        ["bash"], input=script, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == exit_code, completed.stderr
    launches = [
        json.loads(line)
        for line in (tmp_path / "launches.jsonl").read_text().splitlines()
    ]
    expected = ["--init-no-size", "--task", *final_steps]
    for step, args in zip(expected, launches, strict=True):
        assert step in args
    status = json.loads((output / "scheduler_status.json").read_text())
    assert status["state"] == ("failed" if fail_step else "complete")


@pytest.mark.parametrize(
    "restored",
    ["ok", "wrong_partition", "missing_image", "unconverged", "incompatible"],
)
def test_partial_imaging_retry_checks_preserved_task(monkeypatch, tmp_path, restored):
    from frequensolve.adaptive import AdaptivePool, render_allocation

    solver, launcher, job_file = _prepare_adaptive_sweep(monkeypatch, tmp_path, "")
    job_file.write_text(
        json.dumps(
            {
                **json.loads(job_file.read_text()),
                "count": 2,
                "preserve_task_outputs": True,
                "_type": "ImageKernelJob",
                "Imaging": {},
            }
        )
    )
    root = tmp_path / "results"
    folder = root / "_fs_run/tasks/task_000001"
    folder.mkdir(parents=True)
    if restored != "missing_image":
        (root / "restored").write_bytes(b"data")
    (folder / "result.json").write_text(
        json.dumps(
            {
                "schema": "fs-task-result-2",
                "partition": {
                    "task": 2 if restored == "wrong_partition" else 1,
                    "task_count": 2,
                },
                "fingerprints": {
                    "job": "sha256:" + "1" * 64,
                    "compatibility": "sha256:"
                    + ("3" if restored == "incompatible" else "2") * 64,
                },
                "status": {"state": "success", "code": 0},
                "solver": {
                    "convergence": {
                        "converged": True,
                        "status": "converged",
                        "failure_count": int(restored == "unconverged"),
                    }
                },
                "artifacts": [
                    {
                        "role": "image",
                        "retention": "durable",
                        "path": "restored",
                        "bytes": 4,
                    }
                ],
            }
        )
    )
    script = render_allocation(
        pool=AdaptivePool(1, 1, 1, 2048, 60, "cpu-single"),
        job_file=str(job_file),
        run_path=str(tmp_path),
        output=str(tmp_path / "logs"),
        executable=str(solver),
        mpi=str(launcher),
        mpi_args=[],
        task_count=2,
        task_indices=[2],
        imaging=True,
        pack=True,
        fresh=False,
    )
    result = subprocess.run(
        ["bash"], input=script, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    launches = [
        json.loads(line)
        for line in (tmp_path / "launches.jsonl").read_text().splitlines()
    ]
    if restored == "ok":
        assert result.returncode == 0, result.stderr
        assert len(launches) == 4
        assert launches[1][launches[1].index("--task") + 1] == "2"
        assert "--fresh" not in launches[1]
        assert "--smooth" in launches[2] and "--fresh" in launches[2]
        assert "--pack" in launches[3]
    elif restored == "incompatible":
        assert result.returncode != 0
        assert len(launches) == 2
        assert "incompatible task inputs" in result.stdout + result.stderr
    else:
        assert result.returncode != 0
        assert len(launches) == 1
        assert "Restored task 1" in result.stdout + result.stderr


def _run_adaptive_sweep(
    monkeypatch, tmp_path, *, fail_step, postprocess_job, n_tasks=1, sizing_json=None
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    solver, launcher, job_file = _prepare_adaptive_sweep(
        monkeypatch, tmp_path, fail_step
    )
    config = SlurmSiteConfig(
        hostname="login.example.edu",
        queue="debug",
        mpi_wrapper=str(launcher),
        # Configured launcher arguments reach every launch.
        launcher_args=("--wait=30",),
        max_nodes=1,
        cores_per_node=2,
        memory_per_node=1024,
    )
    # The fake solver is the installation: it ships no runtime script.
    site = DummySlurmSite("project/run", config=config, solver=str(solver))
    scheduler_path = (
        Path(hpc.__file__).parent / "templates" / "sweep" / "adaptive_scheduler.py"
    )
    monkeypatch.setattr(site, "_adaptive_scheduler_remote_path", lambda: scheduler_path)
    output = tmp_path / "logs"
    script = site._sweep_SLURM_script(
        n_tasks=n_tasks,
        n_nodes=1,
        ranks_per_node=1,
        stdout=str(output),
        duration="00-00:10:00",
        run_path=str(tmp_path),
        postprocess_job=postprocess_job,
        pack=False,
        sizing_json=sizing_json,
        launch_delay_seconds=0,
    )
    sweep = tmp_path / "sweep.sh"
    sweep.write_text(script, encoding="utf-8")

    completed = subprocess.run(
        ["bash", str(sweep), str(job_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    status = json.loads((output / "scheduler_status.json").read_text())
    return completed, status


def test_adaptive_sweep_records_init_failure_reason(monkeypatch, tmp_path):
    completed, status = _run_adaptive_sweep(
        monkeypatch, tmp_path, fail_step="init", postprocess_job=False
    )

    assert completed.returncode == 1
    assert status["state"] == "failed"
    assert status["phase"] == "init"
    assert status["abort_reason"] == (
        "Mesh preparation failed: solver exited with status 1: "
        "init cannot continue: observed data missing; see init.log"
    )


def test_adaptive_sweep_stops_postprocess_after_failed_task_and_names_it(
    monkeypatch, tmp_path
):
    completed, status = _run_adaptive_sweep(
        monkeypatch, tmp_path, fail_step="task", postprocess_job=True
    )

    assert completed.returncode == 1
    assert not (tmp_path / "smooth-ran").exists()
    assert status["state"] == "failed"
    assert status["phase"] == "tasks"
    assert status["failed_tasks"] == [1]
    assert status["failed_reasons"] == {
        "1": "solver exited with status 1: task cannot continue: observed data missing"
    }
    assert status["abort_reason"] == (
        "1 of 1 tasks failed (tasks 1); solver postprocess not started"
    )


def test_adaptive_sweep_records_postprocess_failure_reason(monkeypatch, tmp_path):
    completed, status = _run_adaptive_sweep(
        monkeypatch, tmp_path, fail_step="smooth", postprocess_job=True
    )

    assert completed.returncode == 1
    assert (tmp_path / "smooth-ran").exists()
    assert status["state"] == "failed"
    assert status["phase"] == "smooth"
    assert status["abort_reason"] == (
        "Solver postprocess failed: solver exited with status 1: "
        "smooth cannot continue: observed data missing; see smooth.log"
    )


def test_slurm_batch_poll_names_failed_task_reasons(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    monkeypatch.setattr(site, "update_status", lambda job_id: "failed")
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "state": "failed",
            "phase": "tasks",
            "abort_reason": "2 of 3 tasks failed (tasks 1, 3); "
            "solver postprocess not started",
            "failed_reasons": {
                "1": "solver exited with status 1: needs observed data",
                "3": "solver terminated by SIGKILL",
            },
            "total": 3,
            "successful": 1,
            "failed": 2,
            "running": 0,
            "pending": 0,
        },
    )

    status = site._poll_run(RunHandle(site=site, job=DummyJob(), id="77", mode="batch"))

    assert status.state == "failed"
    assert status.message == (
        "Adaptive scheduler reported failed: 2 of 3 tasks failed (tasks 1, 3); "
        "solver postprocess not started; failed tasks: "
        "task 1 (solver exited with status 1: needs observed data), "
        "task 3 (solver terminated by SIGKILL); "
        "tasks: 1 successful, 2 failed, 0 running, 0 pending, 3 total"
    )
    assert status.raw["scheduler_liveness"]["phase"] == "tasks"


def test_adaptive_slurm_script_can_run_imaging_smooth_only(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    script = site._sweep_SLURM_script(
        n_tasks=0,
        n_job_tasks=1,
        task_indices=[],
        n_nodes=1,
        stdout="/scratch/user/jobs/simple/rtm/logs",
        duration="00-00:10:00",
        postprocess_job=True,
        smooth_only=True,
    )

    assert "Skipping frequency sweep; running solver postprocess only." in script
    assert (
        '"$mpi_exec" ${mpi_args[@]+"${mpi_args[@]}"} -n "$n_procs" '
        '${place[@]+"${place[@]}"} "$executable" -nthreads "$n_threads" '
        '--job "$job_file" $fresh_flag --smooth >> "$dir_out/smooth.log" 2>&1'
    ) in script
    assert "--init" not in script
    assert '"--task", str(task_id)' not in script


def test_control_postprocess_artifacts_map_into_remote_project(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("/scratch/user/project")
    project = Project(name="project", path=tmp_path / "project")
    simulation = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    gradient = project.path / "controls" / "gradient.h5"
    job = ControlGradientJob(
        "rtm",
        simulation,
        [3.0, 5.0],
        kind="rtm",
        observed=project.path / "observed.h5",
        gradient=gradient,
    )

    assert site._remote_postprocess_file(job) == Path(
        "/scratch/user/project/controls/gradient.h5"
    )
    assert site._remote_postprocess_file(job, 2) == Path(
        "/scratch/user/project/controls/gradient_2.h5"
    )
    assert job.postprocess_fetch_files() == [
        project.path / "controls" / "gradient_raw.h5",
        gradient,
    ]


def test_slurm_submit_ignores_local_current_without_remote_record(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    monkeypatch.setattr(job, "is_run_current", lambda: True)
    monkeypatch.setattr(site, "_sync_project", lambda project: None)
    monkeypatch.setattr(site, "_submit_slurm_batch", lambda job, config, **kwargs: "99")

    run = site.submit(job)

    assert run.id == "99"


def test_slurm_submit_reattaches_matching_inflight_run(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    job.record_site_run(
        site="Dummy",
        work_dir=site.work_dir,
        scheduler_id="77",
        status="running",
    )

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(site, "_read_scheduler_status", lambda run: None)
    monkeypatch.setattr(
        site,
        "_sync_project",
        lambda project: (_ for _ in ()).throw(AssertionError("synced project")),
    )
    monkeypatch.setattr(
        site,
        "_submit_slurm_batch",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reran job")),
    )

    run = site.submit(job, fetch=True)

    assert run.id == "77"
    assert run.mode == "batch"
    assert run.check is False
    assert run._pending_fetch_fn is not None
    assert run.backend["reattached"] is True
    assert run.status().state == "running"
    assert job.latest_run(site="Dummy").status == "running"


def test_slurm_run_record_recreates_factory_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    site._site_config_path = tmp_path / "site.toml"
    site._site_profile = "cluster"
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    monkeypatch.setattr(site, "_store_remote_run_records", lambda job, record: None)

    record = site._record_site_run(job, scheduler_id="77")

    assert record.metadata == {
        "site_config_path": str(tmp_path / "site.toml"),
        "site_profile": "cluster",
    }
    recreated = object()
    from frequensolve.orchestrator.sites import config_file

    monkeypatch.setattr(
        config_file,
        "Site",
        lambda **kwargs: (recreated, kwargs),
    )
    resolved, kwargs = job._site_from_run_record(record)
    assert resolved is recreated
    assert kwargs == {
        "config_path": str(tmp_path / "site.toml"),
        "profile": "cluster",
    }


def test_slurm_run_record_recreates_direct_site_with_configured_work_dir(
    monkeypatch, tmp_path
):
    import frequensolve.simulation.jobs.records as job_records

    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    record = job.record_site_run(
        site="Recorded",
        work_dir="/work/user/frequensolve",
        scheduler_id="77",
        site_module="test.recorded_site",
        site_class="RecordedSite",
    )
    seen = {}

    class RecordedSite:
        def __init__(self, *, work_dir):
            seen["work_dir"] = work_dir

    module = type("RecordedSiteModule", (), {"RecordedSite": RecordedSite})
    monkeypatch.setattr(job_records.importlib, "import_module", lambda name: module)

    resolved = job._site_from_run_record(record)

    assert isinstance(resolved, RecordedSite)
    assert seen["work_dir"] == Path("/work/user/frequensolve")


def test_slurm_submit_reattach_compares_numpy_payload_values(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0, 20.0])
    job.save()
    record = job.record_site_run(
        site="Dummy",
        work_dir=site.work_dir,
        scheduler_id="77",
        status="running",
    )
    payload = dict(record.fingerprint_payload)
    payload["job"] = dict(payload["job"])
    payload["job"]["f_list"] = np.asarray(payload["job"]["f_list"])
    job.write_run_record(record.with_updates(fingerprint_payload=payload))

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(site, "_read_scheduler_status", lambda run: None)
    monkeypatch.setattr(
        site,
        "_sync_project",
        lambda project: (_ for _ in ()).throw(AssertionError("synced project")),
    )
    monkeypatch.setattr(
        site,
        "_submit_slurm_batch",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reran job")),
    )

    run = site.submit(job)

    assert run.id == "77"
    assert run.backend["reattached"] is True


def test_slurm_submit_does_not_reattach_mismatched_inflight_run(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    job.record_site_run(
        site="Dummy",
        work_dir=site.work_dir,
        scheduler_id="77",
        status="running",
    )
    job.f_list = [20.0]
    seen = {"update_status": 0}

    def fake_update_status(job_id):
        seen["update_status"] += 1
        return "running"

    monkeypatch.setattr(site, "update_status", fake_update_status)
    monkeypatch.setattr(site, "_sync_project", lambda project: None)
    monkeypatch.setattr(site, "_submit_slurm_batch", lambda *args, **kwargs: "88")

    run = site.submit(job)

    assert run.id == "88"
    assert run.backend.get("reattached") is None
    assert seen["update_status"] == 0


def test_slurm_submit_does_not_reattach_mismatched_simulation_hash(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job.save()
    record = job.record_site_run(
        site="Dummy",
        work_dir=site.work_dir,
        scheduler_id="77",
        status="running",
    )
    payload = dict(record.fingerprint_payload)
    payload["simulation"] = {"hash": "sha256:not-the-current-simulation"}
    job.write_run_record(record.with_updates(fingerprint_payload=payload))
    seen = {"update_status": 0}

    def fake_update_status(job_id):
        seen["update_status"] += 1
        return "running"

    monkeypatch.setattr(site, "update_status", fake_update_status)
    monkeypatch.setattr(site, "_sync_project", lambda project: None)
    monkeypatch.setattr(site, "_submit_slurm_batch", lambda *args, **kwargs: "88")

    run = site.submit(job)

    assert run.id == "88"
    assert run.backend.get("reattached") is None
    assert seen["update_status"] == 0


def test_slurm_wait_all_polls_batch_runs_with_combined_status(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job_a = FrequencyDomainJob(name="freq_a", simulation=sim, f_list=[10.0])
    job_b = FrequencyDomainJob(name="freq_b", simulation=sim, f_list=[20.0])
    run_a = site.handle(job_a, job_id="101", mode="batch")
    run_b = site.handle(job_b, job_id="102", mode="batch")
    calls = {}

    def fake_update_status(job_id):
        calls[job_id] = calls.get(job_id, 0) + 1
        return "running" if calls[job_id] == 1 else "complete"

    monkeypatch.setattr(site, "update_status", fake_update_status)
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "successful": 1 if calls.get(str(run.id), 0) > 1 else 0,
            "failed": 0,
            "running": 0 if calls.get(str(run.id), 0) > 1 else 1,
            "pending": 0,
            "total": 1,
        },
    )
    results = site.wait([run_a, run_b], poll_interval=0.0, timeout=1.0)

    assert [result.job.name for result in results] == ["freq_a", "freq_b"]
    assert [result.status.state for result in results] == ["complete", "complete"]
    captured = capsys.readouterr()
    assert "Dummy freq_a [101]: running" in captured.out
    assert "Dummy freq_b [102]: running" in captured.out
    assert "Dummy freq_a [101]: complete" in captured.out
    assert "Dummy freq_b [102]: complete" in captured.out


def test_wait_all_status_html_keeps_all_task_counts():
    site = DummyBaseSite()
    job = DummyJob()
    job.name = "freq_a"
    run = RunHandle(site=site, job=job, id="101")
    status = JobStatus(
        state="running",
        job_id="101",
        raw={
            "task_status": {
                "successful": 2,
                "failed": 1,
                "running": 3,
                "pending": 4,
                "total": 10,
            }
        },
    )

    panel = status_table_html([run], {0: status})

    assert "background:#ffffff" in panel
    assert "Progress" not in panel
    assert "Job ID" in panel
    assert "Succeeded 2/10" in panel
    assert "Failed 1" in panel and "Running 3" in panel and "Pending 4" in panel
    assert "flex-wrap:wrap" in panel
    assert "background:#052e16" not in panel


def test_global_wait_all_accepts_runs_from_multiple_sites(capsys):
    site_a = DummyBaseSite()
    site_b = DummyBaseSite()
    site_a.site_name = "local"
    site_b.site_name = "stampede"
    job_a = DummyJob()
    job_b = DummyJob()
    job_a.name = "debug"
    job_b.name = "production"
    run_a = RunHandle(
        site=site_a,
        job=job_a,
        id="local:debug",
        poll_interval=0.0,
        _status_fn=lambda run: JobStatus(
            state="completed", return_code=0, job_id=run.id
        ),
    )
    run_b = RunHandle(
        site=site_b,
        job=job_b,
        id="123",
        poll_interval=0.0,
        _status_fn=lambda run: JobStatus(
            state="completed", return_code=0, job_id=run.id
        ),
    )

    results = wait_all([run_a, run_b], poll_interval=0.0)

    assert [result.job.name for result in results] == ["debug", "production"]
    captured = capsys.readouterr()
    assert "local debug [local:debug]: completed" in captured.out
    assert "stampede production [123]: completed" in captured.out


def test_slurm_fetch_logs_uses_per_job_batch_dir_with_legacy_fallback(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    job = FrequencyDomainJob(name="freq", simulation=sim, f_list=[10.0])
    job._job_id = "88"
    calls = []
    remote_logs = site.work_dir / "jobs" / "simple" / "freq" / "logs"

    def fake_get(remote, local, overwrite=False):
        remote = Path(remote)
        local = Path(local)
        calls.append((remote, local))
        if remote.parent == remote_logs / "batch":
            raise FileNotFoundError(remote)

    monkeypatch.setattr(site, "get", fake_get)
    monkeypatch.setattr(site, "fetch_run_metadata", lambda job: None)

    site.fetch_logs(job, include_batch=True)

    local_batch = job._local_path / "logs" / "batch"
    for suffix in (".o", ".e"):
        filename = f"job_88{suffix}"
        assert (remote_logs / "batch" / filename, local_batch / filename) in calls
        assert (
            site.work_dir / "jobs" / "batch" / filename,
            local_batch / filename,
        ) in calls


def test_slurm_batch_poll_reads_scheduler_status(monkeypatch, capsys):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(
        site,
        "run_login",
        lambda cmd: (
            '{"state":"running","total":8,"successful":2,'
            '"failed":1,"running":3,"pending":2,"complete":3}'
        ),
    )

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    status = site._poll_run(run)

    captured = capsys.readouterr()
    assert status.state == "running"
    assert status.raw["task_status"]["successful"] == 2
    assert status.message == (
        "tasks: 2 successful, 1 failed, 3 running, 2 pending, 8 total"
    )
    assert captured.out == ""


def test_slurm_batch_poll_fails_when_scheduler_heartbeat_stops(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    payload = {
        "state": "running",
        "updated_at": "2026-07-18T07:00:00Z",
        "total": 4,
        "successful": 1,
        "failed": 0,
        "running": 2,
        "pending": 1,
    }

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(site, "_read_scheduler_status", lambda run: payload)
    clock = iter([100.0, 111.0])
    monkeypatch.setattr(hpc.time, "monotonic", lambda: next(clock))

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    run.backend["scheduler_heartbeat_timeout"] = 10.0

    assert site._poll_run(run).state == "running"
    status = site._poll_run(run)

    assert status.state == "failed"
    assert status.return_code == 1
    assert "heartbeat stopped advancing" in status.message
    assert status.raw["scheduler_liveness"] == {
        "state": "running",
        "heartbeat": "2026-07-18T07:00:00Z",
        "age_seconds": 11.0,
        "timeout_seconds": 10.0,
        "stale": True,
    }


def test_slurm_batch_poll_accepts_advancing_scheduler_heartbeat(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    heartbeats = iter(
        [
            "2026-07-18T07:00:00Z",
            "2026-07-18T07:00:01Z",
        ]
    )

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "state": "running",
            "updated_at": next(heartbeats),
            "total": 1,
            "successful": 0,
            "failed": 0,
            "running": 1,
            "pending": 0,
        },
    )
    clock = iter([100.0, 200.0])
    monkeypatch.setattr(hpc.time, "monotonic", lambda: next(clock))

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    run.backend["scheduler_heartbeat_timeout"] = 10.0

    assert site._poll_run(run).state == "running"
    assert site._poll_run(run).state == "running"


def test_slurm_batch_poll_stops_when_adaptive_scheduler_reports_failure(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    monkeypatch.setattr(site, "update_status", lambda job_id: "complete")
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "state": "failed",
            "abort_reason": "scheduler process exited",
            "total": 4,
            "successful": 1,
            "failed": 1,
            "running": 0,
            "pending": 2,
        },
    )

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    status = site._poll_run(run)

    assert status.state == "failed"
    assert status.return_code == 1
    assert "scheduler process exited" in status.message
    assert status.raw["scheduler_liveness"] == {
        "state": "failed",
        "stale": False,
    }


def test_slurm_batch_poll_does_not_heartbeat_timeout_postprocessing(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "state": "complete",
            "updated_at": "2026-07-18T07:00:00Z",
            "total": 1,
            "successful": 1,
            "failed": 0,
            "running": 0,
            "pending": 0,
        },
    )

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    run.backend.update(
        {
            "scheduler_heartbeat_timeout": 10.0,
            "_adaptive_scheduler_heartbeat": "2026-07-18T07:00:00Z",
            "_adaptive_scheduler_heartbeat_seen_at": 0.0,
        }
    )

    status = site._poll_run(run)

    assert status.state == "running"
    assert "scheduler_liveness" not in status.raw


def test_slurm_batch_poll_includes_already_current_tasks(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    job = DummyJob()
    job.n_tasks = 90

    monkeypatch.setattr(site, "update_status", lambda job_id: "running")
    monkeypatch.setattr(
        site,
        "_read_scheduler_status",
        lambda run: {
            "successful": 1,
            "failed": 0,
            "running": 50,
            "pending": 20,
            "total": 71,
        },
    )

    run = RunHandle(site=site, job=job, id="77", mode="batch")
    run.backend["task_plan"] = {
        "current_tasks": list(range(1, 20)),
        "pending_indices": list(range(19, 90)),
        "reused_tasks": [],
    }

    status = site._poll_run(run)
    panel = status_table_html([run], {0: status})

    assert status.message == (
        "tasks: 20 successful, 0 failed, 50 running, 20 pending, 90 total"
    )
    assert status.raw["task_status"] == {
        "successful": 20,
        "succeeded": 20,
        "failed": 0,
        "running": 50,
        "pending": 20,
        "total": 90,
        "current": 19,
        "submitted_total": 71,
        "includes_current_tasks": True,
    }
    assert "Succeeded 20/90" in panel


def test_slurm_batch_poll_ignores_scheduler_status_while_pending(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    monkeypatch.setattr(site, "update_status", lambda job_id: "pending")
    monkeypatch.setattr(
        site,
        "run_login",
        lambda cmd: pytest.fail("pending batch polls should not read task counts"),
    )

    run = RunHandle(site=site, job=DummyJob(), id="77", mode="batch")
    status = site._poll_run(run)

    assert status.state == "pending"
    assert status.message == ""
    assert "task_status" not in status.raw


def test_slurm_sweep_scripts_run_solver_pack_after_tasks(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    batch_script = site._sweep_SLURM_script(
        n_tasks=4,
        n_nodes=1,
        stdout="/scratch/user/project/run/jobs/dummy/logs",
        duration="00-00:30:00",
        ranks_per_node=4,
        tolerate_failures=2,
        postprocess_job=True,
    )
    fresh_batch_script = site._sweep_SLURM_script(
        n_tasks=4,
        n_nodes=1,
        stdout="/scratch/user/project/run/jobs/dummy/logs",
        duration="00-00:30:00",
        ranks_per_node=4,
        fresh=True,
    )

    disabled_script = site._sweep_SLURM_script(
        n_tasks=4,
        n_nodes=1,
        stdout="/scratch/user/project/run/jobs/dummy/logs",
        duration="00-00:30:00",
        ranks_per_node=4,
        pack=False,
    )

    assert '--pack >> "$dir_out/pack.log" 2>&1' in batch_script
    assert "scheduler_status.json" in batch_script
    assert "scheduler_config.json" in batch_script
    assert '"failure_tolerance": 2' in batch_script
    assert "FS_SCHEDULER_STATUS" not in batch_script
    assert '"successful"' in batch_script
    assert '"pending"' in batch_script
    assert 'fresh_flag="--fresh"' in fresh_batch_script
    assert "export OMP_NUM_THREADS=$n_threads" in batch_script
    assert "I_MPI_ASYNC_PROGRESS" not in batch_script
    assert "-nthreads $n_threads" in batch_script
    assert (
        '"$mpi_exec" ${mpi_args[@]+"${mpi_args[@]}"} -n "$n_procs" '
        '${place[@]+"${place[@]}"} "$executable" -nthreads "$n_threads" '
        '--job "$job_file" $fresh_flag --smooth'
    ) in batch_script
    assert '--init --sizing "$sizing_json" > "$dir_out/init.log" 2>&1' in batch_script
    assert "--pack" not in disabled_script


def test_slurm_submit_attached_requires_active_allocation(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: False))
    site = DummySlurmSite("project/run")

    with pytest.raises(RuntimeError, match="No persistent allocation is active"):
        site.submit(DummyJob(), mode="attached")


def test_slurm_attach_allocation_requires_explicit_id_when_multiple_jobs(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    monkeypatch.setattr(
        site,
        "_list_jobs",
        lambda: "101 node01 1 R 00:10\n102 node02 1 PD 00:20\n",
    )

    with pytest.warns(DeprecationWarning):
        with pytest.raises(RuntimeError, match="pass job_id explicitly"):
            site.attach_allocation()


def test_slurm_context_manager_closes_clients(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")

    session = _FakeSession()
    site._adopt_session(session)

    site.close()

    assert site._login_client is None
    # A provisioned allocation drains and ends with the site that owns it.
    assert session.closed_with is True


def test_slurm_site_config_validates_node_and_duration_requests():
    config = SlurmSiteConfig(
        hostname="login.example.edu",
        max_duration="00-01:00:00",
        min_nodes=1,
        max_nodes=2,
    )

    assert config.validate_request(1, 1, "00-00:30:00") == "00-00:30:00"
    assert config.validate_request(1, 1, "00-02:00:00") == "00-01:00:00"
    with pytest.raises(ValueError, match="Maximum number of nodes"):
        config.validate_request(3, 3, "00-00:30:00")


def test_slurm_site_config_resolves_partition_shapes_and_rejects_unknown():
    config = SlurmSiteConfig(
        hostname="login.example.edu",
        queue="debug",
        partitions={
            "debug": SlurmPartitionConfig(
                max_duration="00-00:30:00",
                max_nodes=2,
                cores_per_node=8,
                memory_per_node=32768,
            ),
            "normal": {
                "max_duration": "00-08:00:00",
                "max_nodes": 16,
                "cores_per_node": 64,
                "memory_per_node": 262144,
            },
        },
    )

    assert config.default_partition == "debug"
    assert config.cores_per_node == 8
    normal = config.for_partition("normal")
    assert normal.queue == "normal"
    assert normal.max_nodes == 16
    assert normal.cores_per_node == 64
    assert normal.memory_per_node == 262144
    with pytest.raises(ValueError, match="Unknown SLURM partition.*missing"):
        config.for_partition("missing")


def test_pool_status_recognizes_slurm_terminal_states():
    for status in ("complete", "failed", "timeout", "cancelled"):
        assert PoolStatus(status=status).is_complete


def test_stampede3_site_is_specific_slurm_subclass():
    assert issubclass(Stampede3Site, SlurmSite)
    assert Stampede3Site.config_cls is Stampede3Config
    assert Stampede3Site.credentials_cls is TACCLoginCredentials
    assert Stampede3Site.default_solver_executable is None
    config = Stampede3Config("icx")
    assert config.hostname == "stampede3.tacc.utexas.edu"
    assert config.queue == "icx"
    assert config.cores_per_node == 80
    assert config.cores_per_socket == 40
    assert config.memory_per_node == 262144
    assert config.memory_per_core == 3276.8
    assert config.for_partition("spr").cores_per_node == 112


@pytest.mark.parametrize(
    "partition, override, expected",
    [("pvc", None, "0"), ("spr", None, "20ms"), ("pvc", "5ms", "5ms")],
)
def test_stampede3_worker_wait_policy(monkeypatch, partition, override, expected):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "config_cls", Stampede3Config)
    site = DummySlurmSite(
        config=Stampede3Config(partition),
        default_queue=partition,
        environment={} if override is None else {"KMP_BLOCKTIME": override},
    )
    batch_script = site._sweep_SLURM_script(
        n_tasks=1,
        n_nodes=1,
        stdout="/scratch/user/logs",
        duration="00:10:00",
    )
    _, session_plan = site.session(
        nodes=1, ranks_per_node=8, duration="00:10:00"
    )._plan()
    for setup in [batch_script.splitlines(), session_plan.runtime_setup]:
        assert [line for line in setup if line.startswith("export KMP_BLOCKTIME=")] == [
            f"export KMP_BLOCKTIME={expected}"
        ]
        assert "export OMP_WAIT_POLICY=PASSIVE" in setup


@pytest.mark.parametrize("value", ["--wait=30", 30, None, {"wait": 30}, [None], [30]])
def test_slurm_site_config_rejects_invalid_launcher_arguments(value):
    with pytest.raises(ValueError, match="launcher_args must be an array of strings"):
        SlurmSiteConfig(hostname="login.example.edu", launcher_args=value)


@pytest.mark.parametrize("value", [["--wait=30"], ("--wait=30",), []])
def test_slurm_site_config_accepts_launcher_argument_arrays(value):
    assert SlurmSiteConfig(
        hostname="login.example.edu", launcher_args=value
    ).launcher_args == tuple(value)


@pytest.mark.parametrize(
    "launcher,mode,active",
    [
        ("ibrun", "batch", False),
        ("mpirun", "batch", False),
        ("ibrun", "auto", False),
    ],
)
def test_mpi_health_check_rejects_unsupported_launch_before_sync(
    monkeypatch, launcher, mode, active
):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "provisioned", property(lambda self: active))
    site = DummySlurmSite("project/run")
    site.config.mpi_wrapper = launcher
    site.pool.id = "42" if active else None
    site.run_config = SlurmRunConfig(mpi_health_check_timeout="00:02:00")
    sync_calls = []
    monkeypatch.setattr(
        site,
        "prepare_job",
        lambda *args, **kwargs: sync_calls.append(kwargs.get("sync_project", False)),
    )
    with pytest.raises(ValueError, match="requires batch mode with the srun launcher"):
        site.submit(DummyJob(), mode=mode, fresh=True)
    assert not any(sync_calls)


def test_eikonal_batch_caps_initialization_and_task_launches(monkeypatch, tmp_path):
    _fake_slurm_allocation(monkeypatch, tmp_path, 8)
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    launcher = tmp_path / "srun"
    calls = tmp_path / "launches.txt"
    launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$LAUNCH_LOG"\n')
    launcher.chmod(0o755)
    monkeypatch.setenv("LAUNCH_LOG", str(calls))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    # No solver installation exists on this host to select a runtime from.
    site = DummySlurmSite("project/run", solver_policy="off", solver_runtime=False)
    site.config.mpi_wrapper = str(launcher)
    site.config.launcher_args = ("--fake-launch",)
    monkeypatch.setattr(site, "_sync_project", lambda project: None)
    runner = Path(hpc.__file__).parent / "templates/sweep/adaptive_scheduler.py"
    monkeypatch.setattr(site, "_adaptive_scheduler_remote_path", lambda: runner)
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="simple", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 1], n=[1, 1]))
    job = EikonalJob("first_arrivals", sim)
    sweep = tmp_path / "sweep.sh"
    render = site._sweep_SLURM_script

    def local_script(**kwargs):
        kwargs.update(
            stdout=str(tmp_path / "logs"),
            run_path=str(tmp_path),
            mpi_health_check_timeout=None,
        )
        return render(**kwargs)

    def stage(script, job):
        sweep.write_text(script)
        return sweep, job.job_file

    monkeypatch.setattr(site, "_sweep_SLURM_script", local_script)
    monkeypatch.setattr(site, "_transfer_SLURM_job", stage)
    monkeypatch.setattr(site, "_submit_sbatch", lambda command: "123")
    monkeypatch.setattr(
        site, "_store_remote_run_records", lambda job, record=None: None
    )
    site.submit(
        job,
        mode="batch",
        nodes=1,
        ranks_per_node=8,
        validate=False,
        launch_delay_seconds=0,
    )
    completed = subprocess.run(
        ["bash", str(sweep), str(job.job_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    launches = [line.split() for line in calls.read_text().splitlines()]
    assert len(launches) == 2
    assert "--init-no-size" in launches[0]
    assert "--task" in launches[1]
    assert launches[0][launches[0].index("-n") + 1] == "1"
    assert launches[1][launches[1].index("--ntasks") + 1] == "1"
    config = json.loads((tmp_path / "logs/scheduler_config.json").read_text())
    assert config["total_ranks"] == 8
    assert config["max_ranks_per_task"] == 1


@pytest.mark.parametrize("minimum", [0, -1])
def test_sweep_rejects_nonpositive_minimum_before_staging(monkeypatch, minimum):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    with pytest.raises(ValueError, match="min_ranks must be positive"):
        site._sweep_SLURM_script(n_tasks=1, n_nodes=1, stdout="logs", min_ranks=minimum)


def test_selected_dispatcher_exports_its_installation_after_modules(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite(
        "project/run",
        solver="/work/new install/FS_seismic",
        modules=["old/solver"],
    )

    lines = site._runtime_setup_lines()

    export = "export FS_SOLVER_PATH='/work/new install'"
    assert export in lines
    assert lines.index(export) > lines.index("module load old/solver")


def _runtime_site(monkeypatch, tmp_path, script=None, *, executable=True, **kwargs):
    """Return a site whose solver installation optionally ships runtime/env.sh."""

    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(hpc, "_SOLVER_RUNTIME_RETRY_SECONDS", 0)
    install = tmp_path / "install"
    install.mkdir()
    if executable:
        solver = install / "FS_seismic"
        solver.write_text("#!/bin/sh\n")
        solver.chmod(0o755)
    if script is not None:
        (install / "runtime").mkdir()
        (install / "runtime" / "env.sh").write_text(script)
    return DummySlurmSite(
        "project/run",
        solver=str(install / "FS_seismic"),
        modules=["intel/25.1", "impi/21.15"],
        environment={"SITE_VALUE": "site"},
        **kwargs,
    )


def _run_runtime_setup(lines, tmp_path, *, chained=False):
    """Run setup lines as a ``set -euo pipefail`` job or a login ``&&`` chain."""

    modules_log = tmp_path / "modules.log"
    report = (
        'printf "%s|%s|%s|%s\\n" "${RUNTIME_MARK:-}" "${I_MPI_ROOT:-}" '
        '"${KMP_BLOCKTIME:-}" "${SITE_VALUE:-}"'
    )
    nounset = '( : "$FS_NEVER_SET" ) 2>/dev/null && echo nounset=off || echo nounset=on'
    stub = f'module() {{ printf "%s\\n" "$*" >> {modules_log}; }}'
    if chained:
        script = "\n".join([stub, " && ".join([*lines, report])])
    else:
        script = "\n".join(["set -euo pipefail", stub, *lines, report, nounset])
    completed = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )
    loaded = modules_log.read_text().splitlines() if modules_log.exists() else []
    return completed, loaded


def test_solver_runtime_script_replaces_the_module_runtime(monkeypatch, tmp_path):
    site = _runtime_site(
        monkeypatch,
        tmp_path,
        # Toolchain scripts read unset variables (Lmod does too).
        script='export RUNTIME_MARK="gnu${FS_RUNTIME_UNSET_PROBE}"\n',
        solver_runtime=True,
    )
    lines = site._runtime_setup_lines({"KMP_BLOCKTIME": "0"}, {"I_MPI_ROOT": "/impi"})

    completed, loaded = _run_runtime_setup(lines, tmp_path)

    assert completed.returncode == 0, completed.stderr
    # The partition and site environments still apply; the module runtime does not.
    assert completed.stdout.splitlines() == ["gnu||0|site", "nounset=on"]
    assert loaded == []
    assert "FrequenSolve solver runtime:" in completed.stderr


def test_installations_without_a_runtime_script_load_the_modules(monkeypatch, tmp_path):
    site = _runtime_site(monkeypatch, tmp_path, solver_runtime=True)
    lines = site._runtime_setup_lines({"KMP_BLOCKTIME": "0"}, {"I_MPI_ROOT": "/impi"})

    completed, loaded = _run_runtime_setup(lines, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == ["|/impi|0|site", "nounset=on"]
    assert loaded == ["load intel/25.1", "load impi/21.15", "list"]


@pytest.mark.parametrize("chained", [False, True])
def test_a_failing_runtime_script_stops_jobs_and_probes(monkeypatch, tmp_path, chained):
    site = _runtime_site(
        monkeypatch,
        tmp_path,
        script='echo "icpx not found" >&2\nreturn 1\n',
        solver_runtime=True,
    )

    completed, loaded = _run_runtime_setup(
        site._runtime_setup_lines(), tmp_path, chained=chained
    )

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "icpx not found" in completed.stderr
    assert loaded == []


@pytest.mark.parametrize("chained", [False, True])
def test_an_unreadable_runtime_script_fails_instead_of_loading_modules(
    monkeypatch, tmp_path, chained
):
    site = _runtime_site(
        monkeypatch, tmp_path, script="export RUNTIME_MARK=gnu\n", solver_runtime=True
    )
    script = tmp_path / "install" / "runtime" / "env.sh"
    script.chmod(0)
    if os.access(script, os.R_OK):
        pytest.skip("file permissions do not restrict this user")

    completed, loaded = _run_runtime_setup(
        site._runtime_setup_lines(), tmp_path, chained=chained
    )

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "cannot read the solver runtime" in completed.stderr
    assert loaded == []


@pytest.mark.parametrize("chained", [False, True])
def test_an_unreachable_installation_fails_instead_of_loading_modules(
    monkeypatch, tmp_path, chained
):
    # A file system that has dropped off the node hides the executable and the
    # runtime script alike.
    site = _runtime_site(monkeypatch, tmp_path, executable=False, solver_runtime=True)

    completed, loaded = _run_runtime_setup(
        site._runtime_setup_lines(), tmp_path, chained=chained
    )

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "cannot reach the solver" in completed.stderr
    assert loaded == []


def test_a_runtime_script_that_returns_during_the_wait_is_used(monkeypatch, tmp_path):
    site = _runtime_site(
        monkeypatch, tmp_path, script="export RUNTIME_MARK=gnu\n", solver_runtime=True
    )
    script = tmp_path / "install" / "runtime" / "env.sh"
    script.chmod(0)
    if os.access(script, os.R_OK):
        pytest.skip("file permissions do not restrict this user")
    lines = site._runtime_setup_lines()
    # The first wait restores the file system.
    restore = f"sleep() {{ chmod 644 {script}; }}"

    completed, loaded = _run_runtime_setup([restore, *lines], tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0].startswith("gnu|")
    assert loaded == []


def test_explicit_modules_ignore_a_runtime_script_by_default(monkeypatch, tmp_path):
    site = _runtime_site(monkeypatch, tmp_path, script="export RUNTIME_MARK=gnu\n")

    assert site.solver_runtime is False
    completed, loaded = _run_runtime_setup(
        site._runtime_setup_lines(None, {"I_MPI_ROOT": "/impi"}), tmp_path
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0] == "|/impi|20ms|site"
    assert loaded == ["load intel/25.1", "load impi/21.15", "list"]


@pytest.mark.parametrize(
    "partition, solver_runtime, override, expected",
    [
        ("pvc", True, None, "0"),
        ("pvc", False, None, "0"),
        ("pvc", True, "1", "1"),
        ("spr", True, None, None),
    ],
)
def test_stampede3_mpi_pipeline_in_job_environments(
    monkeypatch, partition, solver_runtime, override, expected
):
    from frequensolve.orchestrator.sites.hpc.curvature import SlurmCurvatureRunner

    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "config_cls", Stampede3Config)
    name = "I_MPI_OFFLOAD_PIPELINE"
    site = DummySlurmSite(
        config=Stampede3Config(partition),
        default_queue=partition,
        solver_runtime=solver_runtime,
        environment={} if override is None else {name: override},
    )
    sweep = site._sweep_SLURM_script(
        n_tasks=1, n_nodes=2, stdout="/scratch/user/logs", duration="00:10:00"
    )
    _, session = site.session(nodes=2, ranks_per_node=8, duration="00:10:00")._plan()
    curvature = SlurmCurvatureRunner(site)._script(
        Path("/scratch/user/request"),
        ranks=16,
        threads=12,
        queue=partition,
        name="test",
        launch_log="launch.log",
        n_nodes=2,
        ranks_per_node=8,
        cpus_per_task=None,
        duration="00:10:00",
        account=None,
        notify_on=None,
        notify_email=None,
    )
    for setup in (sweep.splitlines(), session.runtime_setup, curvature.splitlines()):
        exports = [line for line in setup if line.startswith(f"export {name}=")]
        assert exports == ([] if expected is None else [f"export {name}={expected}"])


def test_stampede3_pvc_mpi_runtime_belongs_to_the_preset_modules(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    monkeypatch.setattr(DummySlurmSite, "config_cls", Stampede3Config)
    site = DummySlurmSite(config=Stampede3Config("pvc"), default_queue="pvc")

    script = site._sweep_SLURM_script(
        n_tasks=1, n_nodes=1, stdout="/scratch/user/logs", duration="00:10:00"
    )
    runtime = next(line for line in script.splitlines() if "runtime/env.sh" in line)

    # The Intel MPI runtime override is part of the module fallback only.
    assert "export I_MPI_ROOT=" in runtime
    assert "export I_MPI_OFFLOAD=1" in runtime
    assert not any(
        line.startswith("export I_MPI_ROOT=") for line in script.splitlines()
    )


def test_dispatcher_backend_override_remains_explicit(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite(
        "project/run",
        solver="/work/new/FS_seismic",
        environment={"FS_SOLVER_PATH": "/work/custom"},
    )
    assert "export FS_SOLVER_PATH=/work/custom" in site._runtime_setup_lines()


def test_launch_scripts_survive_interleaved_submissions(monkeypatch, tmp_path):
    """Uploading the next launch must not alter a script awaiting submission."""
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    project = Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="acoustic", physics="acoustic", dimension=2)
    jobs = [
        FrequencyDomainJob(name=name, simulation=sim, f_list=[10.0])
        for name in ("first", "second")
    ]
    remote_files = {}
    monkeypatch.setattr(
        site,
        "put",
        lambda local, remote: remote_files.__setitem__(
            Path(remote), Path(local).read_bytes()
        ),
    )
    monkeypatch.setattr(site, "run_login", lambda command: "")
    monkeypatch.setattr(site, "_transfer_remote_simulation_inputs", lambda job: None)
    paths = []
    for job in jobs + jobs[:1]:
        script, remote_job = site._transfer_SLURM_job(job.name, job)
        assert script.parent == Path(remote_job).parent / "logs" / "batch"
        paths.append(script)
    assert len(set(paths)) == 3
    assert [remote_files[path].decode() for path in paths] == [
        "first",
        "second",
        "first",
    ]


@pytest.mark.parametrize("suffix", [".pvd", ".pvtu", ".vtp", ".vtu"])
def test_fetch_visualization_index(tmp_path, suffix):
    simulation = Project(name="indexed", path=tmp_path).new_simulation(
        name="simulation", physics="acoustic", dimension=2
    )
    job = FrequencyDomainJob("forward", simulation, [4.0])
    if suffix in (".pvd", ".pvtu"):
        job += VtkOutput.domain(name="snapshot", fields=["pressure"])
    site = object.__new__(SlurmSite)
    calls = []
    site.fetch_vtk = calls.append
    site.fetch_output_files(job, suffix=suffix)
    assert calls == [job]


def test_fetch_traces_requests_native_packed_products(monkeypatch, tmp_path):
    simulation = Project(name="packed", path=tmp_path).new_simulation(
        name="simulation", physics="acoustic", dimension=2
    )
    job = FrequencyDomainJob("forward", simulation, [4.0])
    calls = []
    site = object.__new__(SlurmSite)
    site.fetch_artifacts = lambda *args, **kwargs: calls.append(kwargs)
    expected = object()
    monkeypatch.setattr(hpc.TraceDataset, "from_job", lambda *args: expected)
    assert site.fetch_traces(job) is expected
    request = calls[0]["requests"][0]
    assert {"packed_trace", "packed_manifest"} <= set(request.representations)
    assert calls[0]["operations"] == ("pack",)


def test_adaptive_sweep_sizes_fresh_at_explicit_path(monkeypatch, tmp_path):
    sizing = tmp_path / "custom-sizing.json"
    completed, _ = _run_adaptive_sweep(
        monkeypatch,
        tmp_path,
        fail_step="init",
        postprocess_job=False,
        n_tasks=2,
        sizing_json=str(sizing),
    )
    assert completed.returncode == 1
    launches = [
        json.loads(line)
        for line in (tmp_path / "launches.jsonl").read_text().splitlines()
    ]
    init = next(args for args in launches if "--init" in args)
    assert "--fresh" in init
    assert init[init.index("--sizing") + 1] == str(sizing)


class _FakeSession:
    """Stands in for the AllocationSession behind the deprecated provision()."""

    def __init__(self, allocation_id="44", *, state="ready", owned=True, **resources):
        self.allocation_id = allocation_id
        self.session_id = "a" * 32
        self.state = state
        self.owned = owned
        self.resources = resources
        self._closed = False
        self._config = {
            "nodes": resources.get("nodes", 1),
            "total_ranks": resources.get("nodes", 1)
            * resources.get("ranks_per_node", 1),
        }
        self.started = False
        self.closed_with = None
        self.submitted = []

    def start(self):
        self.started = True
        return self

    def wait_ready(self, timeout=None):
        return self

    def status(self):
        return {"state": self.state}

    def submit(self, job, **options):
        self.submitted.append((job, options))
        return "session-run"

    def close(self, *, drain=True):
        self._closed = True
        self.closed_with = drain


def test_slurm_provision_starts_a_persistent_session(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    sessions = []

    def session(**resources):
        sessions.append(_FakeSession(state="starting", **resources))
        return sessions[-1]

    monkeypatch.setattr(site, "session", session)

    with pytest.warns(DeprecationWarning, match="site.session"):
        allocation = site.provision(
            nodes=2, tasks=8, duration="00:10:00", queue="debug", name="ignored"
        )

    (started,) = sessions
    assert started.started
    assert started.resources == {
        "nodes": 2,
        "ranks_per_node": 4,
        "duration": "00:10:00",
        "queue": "debug",
    }
    assert site.provisioned
    assert (site.pool.id, site.pool.nhost, site.pool.nproc) == ("44", 2, 8)
    assert (allocation.mode, allocation.id) == ("allocation", "44")
    assert allocation.status().state == "running"
    started.state = "ready"
    assert allocation.wait(poll_interval=0.0).successful
    with pytest.warns(DeprecationWarning):
        with pytest.raises(RuntimeError, match="already provisioned"):
            site.provision(nodes=1, tasks=1)

    assert site.deprovision() is True
    assert started.closed_with is False
    assert not site.provisioned
    assert site.deprovision() is False


def test_slurm_provision_needs_the_same_ranks_on_every_node(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    monkeypatch.setattr(
        site, "session", lambda **resources: pytest.fail("session was started")
    )

    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="multiple of nodes"):
            site.provision(nodes=2, tasks=3)


def test_slurm_submit_routes_auto_and_attached_work_into_the_session(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    session = _FakeSession()
    site._adopt_session(session)
    job = DummyJob()

    assert site.submit(job) == "session-run"
    assert site.submit(job, mode="attached", force=True, nodes=1) == "session-run"
    assert session.submitted[1] == (
        job,
        {"force": True, "fetch": False, "check": False, "nodes": 1},
    )
    with pytest.raises(NotImplementedError, match="MPI async progress"):
        site.submit(job, mpi_async_progress=True)

    def batch_path(**kwargs):
        raise RuntimeError("batch path")

    monkeypatch.setattr(site, "check_solver_compatibility", batch_path)
    with pytest.raises(RuntimeError, match="batch path"):
        site.submit(job, mode="batch")
    assert len(session.submitted) == 2


def test_attach_allocation_reconnects_only_to_persistent_sessions(monkeypatch):
    monkeypatch.setattr(hpc, "SSHClientClass", DummySSHClientClass)
    site = DummySlurmSite("project/run")
    session = _FakeSession(allocation_id="99", owned=False)
    session_id = "b" * 32
    attached, cancelled = [], []

    def run_login(command, **kwargs):
        if '"allocation_id": "99"' in command:
            return f"{site.work_dir}/.fs_sessions/{session_id}/allocation.json\n"
        return ""

    monkeypatch.setattr(site, "run_login", run_login)
    monkeypatch.setattr(
        site, "attach_session", lambda sid: attached.append(sid) or session
    )
    monkeypatch.setattr(
        site, "cancel_job", lambda job_id: cancelled.append(job_id) or True
    )

    with pytest.warns(DeprecationWarning, match="attach_session"):
        allocation = site.attach_allocation("99")

    assert attached == [session_id]
    assert session.started and site.provisioned
    assert allocation.wait(poll_interval=0.0).successful
    # Closing a borrowed session only detaches, so deprovision also cancels it.
    assert site.deprovision() is True
    assert cancelled == ["99"]
    with pytest.warns(DeprecationWarning):
        with pytest.raises(RuntimeError, match="not a FrequenSolve persistent session"):
            site.attach_allocation("100")
