"""Transient (time-domain) FWI through the everyday imaging API, with a fake solver."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging._artifacts import ControlVectorFile
from frequensolve.imaging.jobs import RegularizationJob, SmoothJob
from frequensolve.inversion.continuation import ContinuationStage
from frequensolve.orchestrator.sites.base import (
    BaseSite,
    JobStatus,
    RunHandle,
    RunResult,
)
from frequensolve.simulation.jobs import BaseJob
from frequensolve.simulation.jobs._transient_fwi import (
    fwi_capability,
    transient_fwi_support,
    transient_misfit_support,
)
from frequensolve.solver import SolverCapabilities
from tests.imaging_fakes import layered_simulation

u = fs.ureg
DT = 0.004
TIME = fs.TimeIntegration(0.0, 0.4, dt=DT, scheme="newmark", f_max=20.0)
WAVELET = fs.TimeFunction.ricker(10.0, delay=0.15)


class TransientFWISite(BaseSite):
    """Runs transient FWI jobs as ``0.5 |m - target|^2`` at the installed point.

    A ``Regularization`` request adds ``0.5 * alpha * |m|^2`` (its gradient
    too) and prepares a context file when it names none. A ``--smooth``
    regularization job on a transient source evaluates ``alpha * |u|_1`` (a
    stand-in for TV) and its metric-weighted, box-constrained proximal map.
    """

    def __init__(self, operations=None):
        super().__init__()
        self.operations = operations
        self.jobs: List[Any] = []
        self.options: List[Dict[str, Any]] = []
        self.problem: Any = None
        self.results: Dict[str, Any] = {}
        self.target: Any = None
        self.current: Any = None

    def solver_capabilities(self, **_: Any) -> Any:
        if self.operations is None:
            return None
        return SolverCapabilities("fs2d_s", frozenset(self.operations))

    def submit(self, job: Any, *, check: bool = False, **options: Any) -> RunHandle:
        self.jobs.append(job)
        self.options.append(options)
        if isinstance(job, RegularizationJob):
            self._regularize(job)
            return self._handle(job)
        request = job.control_sensitivities
        space = self.problem._shared.space
        residual = self.current - self.target
        value = 0.5 * float(residual @ residual)
        covector = residual
        terms = None
        regularization = request.get("Regularization")
        if regularization is not None:
            alpha = float(regularization["alpha"])
            part = 0.5 * alpha * float(self.current @ self.current)
            terms = {
                "value": value + part,
                "misfit": value,
                "regularization": part,
                "regularization_in_gradient": True,
            }
            value += part
            covector = residual + alpha * self.current
            if "context" not in regularization:
                context = Path(job._result_path) / regularization["context_output"]
                context.parent.mkdir(parents=True, exist_ok=True)
                context.write_text('{"vp": {"identity": "fake"}}')
                terms["context"] = context
        gradient = None
        if not request.get("value_only", False):
            path = Path(job._result_path) / "fake_gradient.h5"
            path.parent.mkdir(parents=True, exist_ok=True)
            blocks = {}
            for name, sl in space.full_slices.items():
                blocks[name] = covector[sl]
            ControlVectorFile(blocks, native=True).write(path)
            gradient = path
        self.results[job.name] = (value, gradient, terms)
        return self._handle(job)

    def _regularize(self, job: Any) -> None:
        payload = job.to_fs()
        assert payload["workflow"] == "transient" and "f_list" not in payload
        request = payload["control_sensitivities"]["Regularization"]
        alpha = float(request["alpha"])
        u = ControlVectorFile.read(job.input_vector, native=True)
        blocks = {name: np.asarray(u[name], dtype=float) for name in u.blocks}
        if job.operation == "proximal":
            metric, lower, upper = (
                ControlVectorFile.read(job.regularization_inputs[k], native=True)
                for k in ("metric", "lower", "upper")
            )
            for name, target in blocks.items():
                shrink = job.tau * alpha / metric[name]
                soft = np.sign(target) * np.maximum(np.abs(target) - shrink, 0.0)
                blocks[name] = np.clip(soft, lower[name], upper[name])
        value = alpha * sum(float(np.abs(b).sum()) for b in blocks.values())
        job.gradient_file().parent.mkdir(parents=True, exist_ok=True)
        ControlVectorFile(blocks, native=True).write(job.gradient_file())
        job.result.write_text(
            json.dumps(
                {
                    "schema": "fs-control-regularization-result-1",
                    "converged": True,
                    "value": value,
                }
            )
        )
        if job.operation == "prepare":
            job.context.write_text('{"vp": {"identity": "fake"}}')

    def _handle(self, job: Any) -> RunHandle:
        job._job_id = f"fake:{job.name}"
        now = datetime.now()
        status = JobStatus(
            state="completed",
            return_code=0,
            job_id=job._job_id,
            message="fake transient",
            start_time=now,
            end_time=now,
        )
        handle = RunHandle(
            site=self, job=job, id=job._job_id, mode="fake", poll_interval=0.0
        )
        handle._last_status = status
        handle._result = RunResult(job=job, status=status, site=self)
        return handle

    def cancel_job(self, job_id: str) -> bool:
        return False


@pytest.fixture
def fake_results(monkeypatch):
    """Read objective and gradient from the fake site instead of result manifests."""

    sites: List[TransientFWISite] = []
    install = im.TransientImagingProblem._sync_simulation

    def sync(problem, state):
        # The point whose coefficients the job's simulation carries.
        for site in sites:
            site.current = np.array(state.values, copy=True)
        install(problem, state)

    def lookup(job):
        for site in sites:
            if job.name in site.results:
                return site.results[job.name]
        raise FileNotFoundError(job.name)

    def gradient_file(job):
        path = lookup(job)[1]
        if path is None:
            raise FileNotFoundError("value-only job")
        return path

    monkeypatch.setattr(
        fs.TransientJob,
        "control_objective_value",
        property(lambda job: lookup(job)[0]),
    )
    monkeypatch.setattr(
        fs.TransientJob, "control_gradient_file", property(gradient_file)
    )
    monkeypatch.setattr(
        fs.TransientJob,
        "control_objective_terms",
        property(lambda job: lookup(job)[2]),
    )
    monkeypatch.setattr(
        fs.TransientJob,
        "control_regularization_context",
        property(lambda job: lookup(job)[2]["context"]),
    )
    monkeypatch.setattr(im.TransientImagingProblem, "_sync_simulation", sync)
    return sites


def _store(path: Path, *, dt: float = DT, samples: int = 101) -> Path:
    data = np.zeros((3, samples), dtype=np.float32)
    data[:, samples // 2] = 1.0
    return fs.convert_traces(
        data,
        path,
        dims=("receiver", "time"),
        dt=dt,
        t0=0.0,
        component="p",
        overwrite=True,
    )


def _problem(tmp_path, fake_results, *, operations=None, solver=None, **options):
    site = TransientFWISite(operations)
    fake_results.append(site)
    simulation = layered_simulation(tmp_path / "project")
    if solver is not None:
        simulation.solver = solver
    options.setdefault("misfit", im.Misfit.l2())
    problem = im.ImagingProblem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=_store(tmp_path / "observed.h5"),
        time=TIME,
        source=WAVELET,
        site=site,
        name="tfwi",
        **options,
    )
    site.problem = problem
    site.target = problem.state.values + np.array([60.0, -40.0, 25.0, 10.0])
    return problem, site


def test_time_traces_build_a_transient_problem(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    assert isinstance(problem, im.TransientImagingProblem)
    assert problem.propagation_domain == "time"
    assert problem.frequencies == []
    assert problem.band is None
    report = problem.capabilities()
    assert report["procs_per_job"] is None
    assert report["ok"], report["errors"]
    assert report["route"] is None


@pytest.mark.parametrize("ranks", [0, -1, True, 2.5])
def test_invalid_transient_rank_count(tmp_path, fake_results, ranks):
    with pytest.raises(ValueError, match="procs_per_job"):
        _problem(tmp_path, fake_results, submit_options={"procs_per_job": ranks})


@pytest.mark.parametrize("key", ["ranks_per_task", "procs_per_job"])
def test_distributed_value_and_gradient(tmp_path, fake_results, key):
    problem, site = _problem(
        tmp_path,
        fake_results,
        operations={"imaging.transient.waveform"},
        submit_options={key: 2},
    )
    assert problem.dry_run()["capabilities"]["procs_per_job"] == 2
    view = problem.restrict(band=(2, 8))
    view.value()
    view.gradient()
    assert [opts[key] for opts in site.options] == [2, 2]


def test_gradient_and_value_follow_the_solver_route(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results)
    view = problem.restrict(band=(2, 8) * u.Hz)
    assert view.band == (2.0, 8.0)
    gradient = view.gradient()
    np.testing.assert_allclose(gradient.values, problem.state.values - site.target)
    request = site.jobs[-1].control_sensitivities
    assert request["misfit"] == {"comparison": "waveform", "band_hz": [2.0, 8.0]}
    assert request["active"] == ["vp"]
    assert "value_only" not in request
    assert {"procs_per_job", "ranks_per_task"}.isdisjoint(site.options[-1])
    # The cached full evaluation answers the value at the same point.
    count = len(site.jobs)
    assert view.value() == pytest.approx(0.5 * float(gradient.values @ gradient.values))
    assert len(site.jobs) == count
    # Older solvers have no value-only request: a trial also returns its gradient.
    trial = view.linearize(view.state.values + 1.0, gradient=False)
    assert trial.gradient is not None and trial.route == "full"
    assert "value_only" not in site.jobs[-1].control_sensitivities


def test_native_route_sends_value_only_trials(tmp_path, fake_results):
    problem, site = _problem(
        tmp_path, fake_results, operations={"imaging.transient.waveform"}
    )
    assert problem.capabilities()["route"] == "native"
    trial = problem.linearize(problem.state.values + 1.0, gradient=False)
    assert trial.gradient is None and trial.route == "native"
    assert site.jobs[-1].control_sensitivities["value_only"] is True
    with pytest.raises(ValueError, match="imaging.transient.wasserstein"):
        problem.restrict(misfit=im.Misfit.wasserstein(), band=(2, 8))


def test_wasserstein_windows_and_robust_losses_reach_the_request(
    tmp_path, fake_results
):
    window = im.TimeWindow(0.05 * u.s, 0.35 * u.s, taper=20 * u.ms)
    problem, site = _problem(
        tmp_path, fake_results, misfit=im.Misfit.wasserstein(windows=[window])
    )
    problem.gradient()
    misfit = site.jobs[-1].control_sensitivities["misfit"]
    assert misfit == {
        "comparison": "wasserstein",
        "windows": [{"start": 0.05, "end": 0.35, "taper": 0.02}],
    }
    huber = problem.restrict(misfit=im.Misfit.huber(delta=0.1), band=None)
    huber.gradient()
    misfit = site.jobs[-1].control_sensitivities["misfit"]
    assert misfit["comparison"] == "waveform"
    assert misfit["objective"]["kind"] == "huber"


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(band=(2, 200)), "Nyquist"),
        (
            dict(misfit=im.Misfit.l2(windows=[im.TimeWindow(0.1, 0.9)])),
            "outside the record",
        ),
        (
            dict(misfit=im.Misfit.l2(comparison="phase_derivative")),
            "waveforms or Wasserstein",
        ),
        (dict(misfit=im.Misfit.l2(normalization="observed_rms")), "physical units"),
    ],
)
def test_unsupported_stage_settings_fail_before_any_job(
    tmp_path, fake_results, change, match
):
    problem, site = _problem(tmp_path, fake_results)
    with pytest.raises(ValueError, match=match):
        problem.restrict(**{"band": None, **change})
    assert site.jobs == []


@pytest.mark.parametrize(
    "options, match",
    [
        (dict(frequencies=[4.0]), "omit frequencies="),
        (dict(point_source="gaussian"), "point_source='dirac'"),
    ],
)
def test_unsupported_problem_settings_name_the_fix(
    tmp_path, fake_results, options, match
):
    with pytest.raises(ValueError, match=match):
        _problem(tmp_path, fake_results, **options)


def test_observed_clock_must_match_the_simulation(tmp_path, fake_results):
    site = TransientFWISite()
    simulation = layered_simulation(tmp_path / "project")
    with pytest.raises(ValueError, match="simulation clock"):
        im.ImagingProblem(
            simulation,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=_store(tmp_path / "observed.h5", dt=0.002, samples=201),
            time=TIME,
            source=WAVELET,
            site=site,
        )
    with pytest.raises(ValueError, match="pass source="):
        im.ImagingProblem(
            simulation,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=_store(tmp_path / "observed.h5", samples=101),
            time=TIME,
            site=site,
        )


def test_explicit_generalized_alpha_has_no_adjoint(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    problem.template.time = fs.TimeIntegration(
        0.0, 0.4, dt=DT, scheme="explicit_generalized_alpha", f_max=20.0
    )
    assert any("no adjoint" in error for error in problem.capabilities()["errors"])


def test_gsls_attenuation_is_rejected(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    problem._shared.simulation.model.attenuation_model = "gsls"
    errors = problem.capabilities()["errors"]
    assert any("lossless" in error and "gsls" in error for error in errors)


def test_fwi_runs_passband_stages_and_switches_misfit(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results)
    stages = im.Stage.passbands([(2, 5), (2, 8)] * u.Hz, iterations=3) + [
        im.Stage(band=(2, 12) * u.Hz, iterations=2, misfit=im.Misfit.wasserstein())
    ]
    start = problem.value()
    result = im.FWI(problem, stages, optimizer=im.LBFGS(memory=5)).run()
    assert result.problem.value() < 0.05 * start
    bands = [job.control_sensitivities["misfit"].get("band_hz") for job in site.jobs]
    assert [2.0, 5.0] in bands and [2.0, 12.0] in bands
    assert "2–5" in result.summary() and "2–12" in result.summary()
    last = result.stages[-1]
    assert type(last).from_fs(last.to_fs()).band_hz == (2, 12)
    plt = pytest.importorskip("matplotlib.pyplot")
    ax = result.plot_history()
    assert [line.get_label() for line in ax.lines] == ["2–5 Hz", "2–8 Hz", "2–12 Hz"]
    plt.close(ax.figure)
    comparisons = {
        job.control_sensitivities["misfit"]["comparison"] for job in site.jobs
    }
    assert comparisons == {"waveform", "wasserstein"}


@pytest.mark.parametrize(
    "fwi, match",
    [
        (dict(optimizer=im.GaussNewton()), "im.LBFGS"),
        (
            dict(regularization=im.TV(1.0)),
            "imaging.transient.proximal_regularization",
        ),
        (
            dict(regularization=im.Tikhonov(1.0)),
            "imaging.transient.regularization",
        ),
        (dict(scaling="curvature"), "curvature"),
    ],
)
def test_fwi_rejects_curvature_and_regularization(tmp_path, fake_results, fwi, match):
    problem, site = _problem(
        tmp_path, fake_results, operations={"imaging.transient.waveform"}
    )
    fwi.setdefault("optimizer", im.LBFGS())
    with pytest.raises(ValueError, match=match):
        im.FWI(problem, [im.Stage(band=(2, 8), iterations=1)], **fwi)
    assert site.jobs == []


def test_frequency_stages_cannot_drive_a_transient_problem(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    with pytest.raises(ValueError, match="band="):
        im.FWI(problem, [im.Stage([4.0], iterations=1)], optimizer=im.LBFGS())


def test_jacobian_products_point_to_lbfgs(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    with pytest.raises(ValueError, match="im.LBFGS"):
        problem.normal()
    with pytest.raises(ValueError, match="im.LBFGS"):
        problem.linearize().jacobian


def test_dry_run_describes_the_request_without_running(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results)
    payload = problem.restrict(band=(2, 8)).dry_run()
    assert payload["route"] == "full"
    assert payload["capabilities"]["ok"]
    assert site.jobs == []


def test_stage_band_accepts_quantities_and_rejects_frequencies():
    stage = im.Stage(band=(2000, 8000) * u.mHz, iterations=4)
    assert stage.band == (2.0, 8.0)
    selected = stage.to_continuation_stage()
    assert selected.domain == "time"
    assert selected.frequencies == ()
    assert selected.maximum_real_frequency == 8.0
    assert ContinuationStage.from_fs(selected.to_fs()) == selected
    with pytest.raises(ValueError, match="not both"):
        im.Stage([4.0], iterations=4, band=(2.0, 8.0))
    with pytest.raises(ValueError):
        im.Stage(band=(8.0, 2.0), iterations=4)
    stages = im.Stage.passbands([(2, 5), (2, 8)], iterations=3, name="low")
    assert [s.band for s in stages] == [(2.0, 5.0), (2.0, 8.0)]


def test_time_window_units_and_validation():
    window = im.TimeWindow(200 * u.ms, 1.8, taper=50 * u.ms)
    assert window.to_fs() == {"start": 0.2, "end": 1.8, "taper": 0.05}
    with pytest.raises(ValueError):
        im.TimeWindow(1.0, 0.5)
    with pytest.raises(ValueError):
        im.TimeWindow(0.0, 1.0, taper=0.6)
    assert im.Misfit.huber(windows=[(0.1, 0.3)]).windows == (im.TimeWindow(0.1, 0.3),)


def test_frequency_problems_reject_time_domain_misfits(tmp_path):
    from tests.imaging_fakes import FakeImagingSite

    simulation = layered_simulation(tmp_path / "project")
    problem = im.ImagingProblem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed={"surface": tmp_path / "observed.h5"},
        frequencies=[4.0],
        site=FakeImagingSite(),
    )
    assert not isinstance(problem, im.TransientImagingProblem)
    with pytest.raises(ValueError, match="time-domain"):
        problem.restrict(misfit=im.Misfit.wasserstein())


@pytest.mark.parametrize("density", ["softplus", "signed_energy"])
def test_wasserstein_trace_covector_matches_finite_difference(density):
    rng = np.random.default_rng(492)
    times = np.cumsum(rng.uniform(0.003, 0.004, 81))
    data = rng.normal(size=(3, times.size))
    predicted = rng.normal(size=data.shape)
    direction = rng.normal(size=data.shape)
    data[-1] = 0
    objective = im.TraceWasserstein(density=density)
    value, dual = objective.value_and_gradient(predicted, data, times=times)
    eps = 1e-6
    plus = objective.value_and_gradient(predicted + eps * direction, data, times=times)
    minus = objective.value_and_gradient(predicted - eps * direction, data, times=times)
    assert value > 0
    assert (plus[0] - minus[0]) / (2 * eps) == pytest.approx(
        np.sum(dual * direction), rel=1e-6
    )
    np.testing.assert_array_equal(dual[-1], 0.0)
    matched, matched_dual = objective.value_and_gradient(data, data, times=times)
    assert matched == 0.0
    np.testing.assert_allclose(matched_dual, 0.0, atol=1e-15)


def test_transient_job_accepts_optional_native_keys(tmp_path):
    simulation = layered_simulation(tmp_path / "project")
    store = _store(tmp_path / "observed.h5")
    job = fs.TransientJob(
        "grad",
        simulation,
        time=TIME,
        source=WAVELET,
        point_source="dirac",
        control_sensitivities={
            "observed": store,
            "active": ["vp"],
            "value_only": True,
            "state_output": "baseline.h5",
            "manifest": "registry.json",
            "min_support": 0.1,
        },
    )
    request = job.control_sensitivities
    assert request["value_only"] is True and request["min_support"] == 0.1
    with pytest.raises(ValueError, match="value_only"):
        fs.TransientJob(
            "bad",
            simulation,
            time=TIME,
            source=WAVELET,
            point_source="dirac",
            control_sensitivities={"observed": store, "value_only": "yes"},
        )


def test_observed_transient_job_reports_time_domain(tmp_path):
    simulation = layered_simulation(tmp_path / "project")
    job = fs.TransientJob("observed", simulation, time=TIME, source=WAVELET)
    observed = im.ObservedData(job)
    assert observed.domain == "time"
    assert observed.transient_job is job


def test_from_forward_takes_the_clock_from_the_template(tmp_path, fake_results):
    simulation = layered_simulation(tmp_path / "project")
    forward = fs.TransientJob(
        "forward", simulation, time=TIME, source=WAVELET, point_source="dirac"
    )
    problem = im.ImagingProblem.from_forward(
        forward,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=_store(tmp_path / "observed.h5"),
        site=TransientFWISite(),
    )
    assert isinstance(problem, im.TransientImagingProblem)
    assert problem.template.source == WAVELET
    with pytest.raises(ValueError, match="from the template"):
        im.ImagingProblem.from_forward(
            forward,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=_store(tmp_path / "observed.h5"),
            time=TIME,
        )


def test_observed_job_traces_are_converted_on_the_clock(tmp_path, monkeypatch):
    import xarray as xr

    simulation = layered_simulation(tmp_path / "project")
    job = fs.TransientJob(
        "observed", simulation, time=TIME, source=WAVELET, point_source="dirac"
    )
    times = np.arange(101) * DT
    traces = xr.DataArray(
        np.random.default_rng(3).normal(size=(2, 1, 3, 101)),
        dims=("source", "component", "receiver", "time"),
        coords={"time": times, "component": ["p"]},
    )
    reader = SimpleNamespace(read=lambda name: traces)
    monkeypatch.setattr(
        type(job), "traces", property(lambda _: SimpleNamespace(open=lambda: reader))
    )

    # Re-exporting the recorded simulation can change the exact solver digest.
    def unexpected_save(*args, **kwargs):
        raise AssertionError("An inversion must not rewrite its observation job")

    monkeypatch.setattr(simulation, "save", unexpected_save)
    site = TransientFWISite()
    problem = im.ImagingProblem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=job,
        site=site,
        name="from_job",
    )
    assert isinstance(problem, im.TransientImagingProblem)
    assert problem.time.dt == pytest.approx(DT)
    with h5py.File(problem.observed_store, "r") as h5:
        assert h5["data/time/value"].shape == (6, 101)
        assert float(h5["data/time/dt"][()]) == pytest.approx(DT)


def test_checkpoint_resume_checks_the_stage_band(tmp_path, fake_results):
    problem, _ = _problem(tmp_path, fake_results)
    checkpoint = tmp_path / "checkpoint"
    im.FWI(
        problem,
        [im.Stage(band=(2, 5), iterations=1)],
        optimizer=im.LBFGS(),
        checkpoint=checkpoint,
    ).run()
    with pytest.raises(ValueError, match="passband"):
        im.FWI(
            problem,
            [im.Stage(band=(2, 8), iterations=1)],
            optimizer=im.LBFGS(),
            checkpoint=checkpoint,
        ).run(resume=True)


def test_replay_keeps_the_history_in_memory_when_it_fits(
    tmp_path, fake_results, caplog
):
    problem, site = _problem(tmp_path, fake_results, replay_memory=1e6)
    problem.gradient()
    # Unknown state size: Sauce's own default for the first evaluation.
    assert "slots" not in site.jobs[-1].control_sensitivities
    problem._transient.dofs = 100  # 2 sources x 4 planes x 8 B = 6.4 kB a state
    with caplog.at_level(logging.INFO):
        problem.value(problem.state.values + 1.0)
    request = site.jobs[-1].control_sensitivities
    assert request["slots"] == request["ram_slots"] == 101  # every state of 0.4 s
    problem._transient.dofs = 10_000  # 640 kB a state: one fits in 1 MB
    with caplog.at_level(logging.INFO):
        problem.value(problem.state.values + 2.0)
    assert site.jobs[-1].control_sensitivities["slots"] == 1
    assert "recomputed" in caplog.text


def test_explicit_replay_budget_wins(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results, slots=8, ram_slots=2)
    problem._transient.dofs = 100
    problem.gradient()
    request = site.jobs[-1].control_sensitivities
    assert (request["slots"], request["ram_slots"]) == (8, 2)
    with pytest.raises(ValueError, match="needs slots"):
        _problem(tmp_path, fake_results, ram_slots=2)


def test_explicit_evaluations_check_the_recorded_step_at_the_default_cfl(
    tmp_path, fake_results
):
    time = fs.TimeIntegration.explicit(0.0, 0.4, cfl=0.5, f_max=20.0).with_dt(DT)
    problem, site = _problem(tmp_path, fake_results)
    problem = im.ImagingProblem(
        problem._shared.source_simulation,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=_store(tmp_path / "observed.h5"),
        time=time,
        source=WAVELET,
        site=site,
        name="explicit",
    )
    assert problem.time.dt == DT and problem.time.cfl == 0.9


REGULARIZED = {"imaging.transient.waveform", "imaging.transient.regularization"}


def test_regularized_jobs_carry_the_native_request(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results, operations=REGULARIZED)
    view = problem.restrict(band=(2, 8) * u.Hz).regularized(im.Tikhonov(0.5))
    assert view.capabilities()["ok"]
    first = view.linearize(gradient=True)
    request = site.jobs[-1].control_sensitivities["Regularization"]
    assert request["type"] == "tikhonov" and request["alpha"] == 0.5
    assert request["active"] == ["vp"]
    assert request["context_output"] == "regularization_context.json"
    assert "context" not in request
    stage_model = ControlVectorFile.read(Path(request["model"]), native=True)
    np.testing.assert_allclose(stage_model["vp"], problem.state.values)
    # Value and gradient hold the regularization; the parts stay separate.
    m = problem.state.values
    regularization = 0.25 * float(m @ m)
    assert first.regularization_value == pytest.approx(regularization)
    assert first.value == pytest.approx(first.data_value + regularization)
    np.testing.assert_allclose(first.gradient.values, m - site.target + 0.5 * m)
    # Later jobs (value-only trials included) reuse the prepared context.
    trial = view.linearize(problem.state.values + 1.0, gradient=False)
    request = site.jobs[-1].control_sensitivities
    assert request["value_only"] is True
    context = Path(request["Regularization"]["context"])
    assert context.read_text() == '{"vp": {"identity": "fake"}}'
    assert "context_output" not in request["Regularization"]
    assert trial.regularization_value > 0.0
    # The unregularized view keeps its own cache entries.
    plain = problem.restrict(band=(2, 8) * u.Hz).linearize(gradient=True)
    assert plain.regularization_value == 0.0
    assert "Regularization" not in site.jobs[-1].control_sensitivities


def test_regularization_needs_the_solver_capability(tmp_path, fake_results):
    problem, site = _problem(
        tmp_path, fake_results, operations={"imaging.transient.waveform"}
    )
    with pytest.raises(ValueError, match="imaging.transient.regularization"):
        problem.regularized(im.Tikhonov(0.5))
    with pytest.raises(ValueError, match="Sauce 0.9.0"):
        _problem(
            tmp_path / "smoothed",
            fake_results,
            operations={"imaging.transient.waveform"},
            smoothing={"kind": "tikhonov", "alpha": 0.5},
        )
    with pytest.raises(ValueError, match="imaging.transient.regularization"):
        im.FWI(
            problem,
            [im.Stage(band=(2, 8), iterations=1, regularization=im.Tikhonov(0.5))],
            optimizer=im.LBFGS(),
        )
    assert site.jobs == []


@pytest.mark.parametrize(
    "fwi, stage",
    [
        (dict(regularization=im.Tikhonov(0.5)), {}),
        ({}, dict(regularization=im.Tikhonov(0.5))),
        ({}, dict(smoothing={"kind": "tikhonov", "alpha": 0.5})),
    ],
)
def test_fwi_minimizes_misfit_plus_regularization(tmp_path, fake_results, fwi, stage):
    problem, site = _problem(tmp_path, fake_results, operations=REGULARIZED)
    stages = [
        im.Stage(band=(2, 5), iterations=12, **stage),
        im.Stage(band=(2, 8), iterations=12, **stage),
    ]
    result = im.FWI(problem, stages, optimizer=im.LBFGS(memory=5), **fwi).run()
    # Minimizer of 0.5 |m - t|^2 + 0.25 |m|^2: m = t / 1.5.
    np.testing.assert_allclose(
        result.problem.state.values, site.target / 1.5, rtol=1e-3
    )
    records = result.history.iterations
    assert records and records[-1].loss.regularization > 0
    final = records[-1].loss
    m = result.problem.state.values
    assert final.regularization == pytest.approx(0.25 * float(m @ m), rel=1e-6)
    assert final.data == pytest.approx(
        0.5 * float((m - site.target) @ (m - site.target)), rel=1e-6
    )
    requests = [job.control_sensitivities["Regularization"] for job in site.jobs]
    # One context per stage, prepared by the stage's first job.
    assert sum("context_output" in request for request in requests) == 2
    models = {request["model"] for request in requests}
    assert len(models) == 2


def test_scaled_terms_and_old_solvers_are_rejected(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results, operations=REGULARIZED)
    with pytest.raises(ValueError, match="imaging.transient.proximal_regularization"):
        problem.regularized(im.TV(0.5))
    with pytest.raises(TypeError, match="one native term"):
        problem.regularized(2.0 * im.Tikhonov(0.5))
    assert problem.regularized(im.Tikhonov(0.0)).regularization is None
    assert problem.regularized(im.TV(0.0)).proximal_regularization is None
    assert site.jobs == []


PROXIMAL = REGULARIZED | {"imaging.transient.proximal_regularization"}


@pytest.mark.parametrize(
    "fwi, stage",
    [
        (dict(regularization=im.TV(5.0)), {}),
        ({}, dict(smoothing={"kind": "tv", "alpha": 5.0})),
    ],
)
def test_fwi_takes_native_proximal_steps_for_tv(tmp_path, fake_results, fwi, stage):
    problem, site = _problem(tmp_path, fake_results, operations=PROXIMAL)
    view = problem.regularized(im.TV(5.0))
    assert view.regularization is None
    assert view.proximal_regularization.smoothing.kind == "tv"
    stages = [
        im.Stage(band=(2, 5), iterations=15, **stage),
        im.Stage(band=(2, 8), iterations=15, **stage),
    ]
    result = im.FWI(problem, stages, optimizer=im.LBFGS(memory=5), **fwi).run()
    # Minimizer of 0.5 |m - t|^2 + 5 |m|_1: soft thresholding of the target.
    t = site.target
    expected = np.sign(t) * np.maximum(np.abs(t) - 5.0, 0.0)
    np.testing.assert_allclose(result.problem.state.values, expected, rtol=1e-6)
    final = result.history.iterations[-1].loss
    m = result.problem.state.values
    assert final.regularization == pytest.approx(5.0 * float(np.abs(m).sum()))
    assert result.stages[-1].metrics["optimizer"] == "proximal_gradient"
    # Transient jobs carry no in-job term; one prepared context per stage.
    transient = [job for job in site.jobs if isinstance(job, fs.TransientJob)]
    assert all("Regularization" not in job.control_sensitivities for job in transient)
    callbacks = [job for job in site.jobs if isinstance(job, RegularizationJob)]
    operations = [job.operation for job in callbacks]
    assert operations.count("prepare") == 2 and "proximal" in operations
    assert all(
        options.get("postprocess_only")
        for job, options in zip(site.jobs, site.options)
        if isinstance(job, RegularizationJob)
    )


def test_regularization_jobs_take_a_transient_source(tmp_path, fake_results):
    problem, site = _problem(tmp_path, fake_results, operations=PROXIMAL)
    source = problem.restrict(band=(2, 8) * u.Hz).linearize(gradient=True).job
    vector = ControlVectorFile({"vp": np.zeros(4)}, native=True)
    with pytest.raises(TypeError, match="RegularizationJob"):
        SmoothJob(source, smoothing={"type": "tv"}, input_vector=vector)
    with pytest.raises(ValueError, match="input_vector"):
        RegularizationJob(source, smoothing={"type": "tv"}, input_vector=None)
    job = RegularizationJob(
        source,
        smoothing={"type": "tv", "alpha": 0.1},
        input_vector=vector,
        operation="prepare",
    )
    assert job.frequency_independent and job.f_list == []
    payload = job.to_fs()
    assert payload["workflow"] == "transient" and "Time" in payload
    assert "f_list" not in payload
    controls = payload["control_sensitivities"]
    assert controls["misfit"]["band_hz"] == [2.0, 8.0]
    assert controls["Regularization"]["operation"] == "prepare"
    assert "Smoothing" not in controls
    loaded = BaseJob.load(job.save())
    assert type(loaded) is RegularizationJob and loaded.frequency_independent
    before, after = job.to_fs(), loaded.to_fs()
    for data in (before, after):
        data.pop("artifact_contract", None)
    assert json.loads(json.dumps(after, default=str)) == json.loads(
        json.dumps(before, default=str)
    )
    # A postprocess-only run has no frequency tasks to record.
    state = json.loads(
        job.write_run_state(
            status="completed", tasks=[], smooth={"status": "success"}
        ).read_text()
    )
    assert job.n_tasks == 0
    assert state["status"] == "completed" and state["tasks"] == []


def _bounded_problem(
    tmp_path,
    fake_results,
    boundary,
    time,
    operations=None,
    physics="acoustic",
    *,
    controls=None,
):
    site = TransientFWISite(operations)
    fake_results.append(site)
    simulation = layered_simulation(tmp_path / "project", save=False)
    simulation.physics = physics
    simulation.BCs = fs.BoundaryConditions(
        [
            fs.BoundaryCondition(boundaries=["z_min"], conditions=["free"]),
            boundary,
        ]
    )
    simulation.save()
    problem = im.ImagingProblem(
        simulation,
        controls=(
            controls
            if controls is not None
            else im.DepthProfile("vp", "sediment", count=4)
        ),
        observed=_store(tmp_path / "observed.h5"),
        time=time,
        source=WAVELET,
        site=site,
        name="bounded",
    )
    site.problem = problem
    return problem, site


EXPLICIT = fs.TimeIntegration.explicit(
    0.0, 0.4, dt=DT, scheme="central_difference", f_max=20.0
)
WALLS = ["x_min", "x_max", "z_max"]
PML = fs.BoundaryCondition(boundaries=WALLS, conditions=["pml:fixed"])
FIXED = fs.BoundaryCondition(boundaries=WALLS, conditions=["fixed"])
#: A catalog without the transient FWI support entries (earlier Sauce builds).
OLD = frozenset({"imaging.transient.waveform"})
#: Every transient FWI support entry (Sauce builds with PML and coupled adjoints).
NEW = OLD | {
    fwi_capability(route, physics, pml)
    for route in ("implicit", "explicit")
    for physics in ("acoustic", "elastic", "coupled")
    for pml in (False, True)
}


def test_distributed_fwi_respects_coupled_transpose_limit(tmp_path, fake_results):
    sim = layered_simulation(tmp_path / "project")
    sim.physics = "coupled"
    with pytest.raises(
        ValueError, match="Coupled transient FWI requires one MPI rank per task"
    ):
        im.ImagingProblem(
            sim,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=_store(tmp_path / "observed.h5"),
            time=TIME,
            source=WAVELET,
            site=TransientFWISite(NEW),
            submit_options={"procs_per_job": 2},
        )


@pytest.mark.parametrize(
    "physics, limit", [("acoustic", None), ("elastic", None), ("coupled", 1)]
)
def test_transient_task_limit_only_applies_to_coupled_fwi(tmp_path, physics, limit):
    sim = layered_simulation(tmp_path / "project")
    sim.physics = physics
    options = dict(time=TIME, source=WAVELET, point_source="dirac")
    assert fs.TransientJob("forward", sim, **options).max_ranks_per_task is None
    job = fs.TransientJob(
        "gradient",
        sim,
        control_sensitivities={
            "observed": _store(tmp_path / "obs.h5"),
            "active": ["vp"],
        },
        **options,
    )
    assert job.max_ranks_per_task == limit


def test_gpu_fwi_requires_the_selected_backend(tmp_path, fake_results):
    op = "imaging.transient.fwi.implicit.gpu"
    problem, site = _problem(
        tmp_path,
        fake_results,
        solver=fs.SolverConfig(execution="gpu"),
        operations=NEW | {op},
        submit_options={"procs_per_job": 2},
    )
    site.operations = NEW
    with pytest.raises(ValueError, match=op):
        problem.gradient()
    assert not site.jobs
    site.operations = NEW | {op}
    problem.gradient()
    assert site.jobs[-1].effective_simulation.solver.execution == "gpu"
    assert site.options[-1]["procs_per_job"] == 2


def test_gpu_fwi_complex_stages_have_a_separate_capability():
    sim = SimpleNamespace(
        physics="acoustic", BCs=[], solver=fs.SolverConfig(execution="gpu")
    )
    time = fs.TimeIntegration(0, 0.4, dt=DT, scheme="gauss", order=4)
    op = "imaging.transient.fwi.implicit.gpu"
    real = SolverCapabilities("fs2d_s", NEW | {op})
    assert transient_fwi_support(sim, TIME, real) == ([], [])
    errors, _ = transient_fwi_support(sim, time, real)
    assert op + ".collocation" in " ".join(errors)
    full = SolverCapabilities("fs2d_s", NEW | {op, op + ".collocation"})
    assert transient_fwi_support(sim, time, full) == ([], [])


def test_gpu_fwi_unqueried_catalog_and_explicit_schemes():
    sim = SimpleNamespace(
        physics="acoustic", BCs=[], solver=fs.SolverConfig(execution="gpu")
    )
    op = "imaging.transient.fwi.explicit.gpu"
    errors, warnings = transient_fwi_support(sim, EXPLICIT, None)
    assert not errors and op in " ".join(warnings)
    report = SolverCapabilities("fs2d_s", NEW | {op})
    assert transient_fwi_support(sim, EXPLICIT, report) == ([], [])
    errors, _ = transient_fwi_support(sim, SimpleNamespace(scheme="rk4"), report)
    assert "central_difference" in " ".join(errors)


@pytest.mark.parametrize(
    "boundary, time, operations, match",
    [
        (PML, EXPLICIT, OLD, "imaging.transient.fwi.explicit.acoustic.pml"),
        (
            PML,
            fs.TimeIntegration(
                0.0,
                0.4,
                dt=DT,
                scheme="generalized_alpha",
                rho_infinity=1.0,
                f_max=20.0,
            ),
            OLD,
            "scheme='generalized_alpha' needs",
        ),
        (fs.PML(boundaries=WALLS), TIME, NEW, "conditions=\\['pml:fixed'\\]"),
        (
            fs.BoundaryCondition(boundaries=WALLS, conditions=["pml:impedance"]),
            EXPLICIT,
            NEW,
            "fixed outer termination",
        ),
        (
            fs.BoundaryCondition(boundaries=WALLS, conditions=["sponge"]),
            TIME,
            NEW,
            "sponge layers",
        ),
        (
            fs.BoundaryCondition(boundaries=WALLS, conditions=["absorbing"]),
            TIME,
            OLD,
            "'absorbing'",
        ),
    ],
)
def test_unsupported_boundaries_are_reported_before_any_job(
    tmp_path, fake_results, boundary, time, operations, match
):
    with pytest.raises(ValueError, match=match):
        _bounded_problem(tmp_path, fake_results, boundary, time, operations)
    assert all(not site.jobs for site in fake_results)


@pytest.mark.parametrize(
    "boundary, time, operations, physics",
    [
        (FIXED, EXPLICIT, OLD, "acoustic"),
        (PML, TIME, OLD, "acoustic"),
        (PML, EXPLICIT, NEW, "elastic"),
        (PML, TIME, NEW, "coupled"),
    ],
)
def test_supported_boundaries_pass(
    tmp_path, fake_results, boundary, time, operations, physics
):
    problem, _ = _bounded_problem(
        tmp_path, fake_results, boundary, time, operations, physics
    )
    report = problem.capabilities()
    assert report["ok"], report["errors"]


@pytest.mark.parametrize(
    "physics, scheme, rho, fix",
    [
        ("acoustic", "rk4", None, None),
        ("elastic", "central_difference", None, None),
        ("acoustic", "central_difference4", None, "scheme='central_difference'"),
        ("coupled", "central_difference", None, None),
        ("coupled", "rk4", None, "scheme='central_difference'"),
        ("acoustic", "imex4", None, "scheme='rk4'"),
        ("coupled", "newmark", None, None),
        ("elastic", "generalized_alpha", 1.0, None),
        ("acoustic", "generalized_alpha", 0.8, "rho_infinity=1.0"),
        ("acoustic", "radau", None, None),
        ("elastic", "gauss", None, "scheme='newmark'"),
    ],
)
def test_pml_clocks_follow_the_solver_catalog(physics, scheme, rho, fix):
    simulation = SimpleNamespace(physics=physics, BCs=[PML])
    time = SimpleNamespace(scheme=scheme, rho_infinity=rho)
    report = SolverCapabilities("fs2d_s", NEW)
    errors, warnings = transient_fwi_support(simulation, time, report)
    assert warnings == []
    if fix is None:
        assert errors == []
    else:
        (error,) = errors
        assert fix in error


@pytest.mark.parametrize(
    ("misfit", "capability"),
    [
        ({"comparison": "focusing"}, "imaging.transient.focusing"),
        ({"comparison": "wasserstein"}, "imaging.transient.wasserstein"),
        (
            {"comparison": "wasserstein", "transport_density": "signed_energy"},
            "imaging.transient.wasserstein.signed_energy",
        ),
    ],
)
def test_misfit_settings_follow_the_solver_catalog(misfit, capability):
    without = SolverCapabilities("fs2d_s", NEW)
    assert capability in transient_misfit_support(misfit, without)[-1]
    listed = SolverCapabilities(
        "fs2d_s",
        NEW
        | {
            "imaging.transient.wasserstein",
            "imaging.transient.wasserstein.signed_energy",
            "imaging.transient.focusing",
        },
    )
    assert transient_misfit_support(misfit, listed) == []
    assert transient_misfit_support({"comparison": "waveform"}, without) == []


def test_old_solvers_keep_the_earlier_physics_and_pml_limits():
    report = SolverCapabilities("fs2d_s", OLD)
    newmark = SimpleNamespace(scheme="newmark", rho_infinity=None)
    coupled = SimpleNamespace(physics="coupled", BCs=[])
    (error,) = transient_fwi_support(coupled, newmark, report)[0]
    assert "imaging.transient.fwi.implicit.coupled;" in error
    elastic = SimpleNamespace(physics="elastic", BCs=[PML])
    (error,) = transient_fwi_support(elastic, newmark, report)[0]
    assert "imaging.transient.fwi.implicit.elastic.pml" in error
    assert "'fixed' walls" in error
    acoustic = SimpleNamespace(physics="acoustic", BCs=[PML])
    assert transient_fwi_support(acoustic, newmark, report) == ([], [])


def test_missing_entries_name_what_works_instead():
    implicit_only = {fwi_capability("implicit", "coupled", pml) for pml in (0, 1)}
    report = SolverCapabilities("fs2d_s", frozenset(implicit_only))
    explicit = SimpleNamespace(scheme="central_difference", rho_infinity=None)
    simulation = SimpleNamespace(physics="coupled", BCs=[PML])
    (error,) = transient_fwi_support(simulation, explicit, report)[0]
    assert "imaging.transient.fwi.explicit.coupled.pml" in error
    assert "use an implicit clock (e.g. scheme='newmark') or update Sauce" in error
    # An unknown catalog is assumed to list the entries, with a warning.
    assert transient_fwi_support(simulation, explicit, None) == (
        [],
        [
            "explicit coupled transient FWI with a PML needs a Sauce build that "
            "advertises imaging.transient.fwi.explicit.coupled.pml"
        ],
    )


def test_coupled_jobs_are_gated_by_the_site_catalog(tmp_path):
    from frequensolve.orchestrator.sites.base import BaseSite
    from frequensolve.solver import SolverFeatureError

    simulation = layered_simulation(tmp_path / "project", save=False)
    simulation.physics = "coupled"
    simulation.save()
    job = fs.TransientJob(
        "coupled",
        simulation,
        time=TIME,
        source=WAVELET,
        point_source="dirac",
        control_sensitivities={"observed": "observed.h5"},
    )
    job.validate_outputs()
    site = SimpleNamespace(
        solver_capabilities=lambda **_: SolverCapabilities("fs2d_s", OLD)
    )
    with pytest.raises(SolverFeatureError, match="implicit.coupled; update Sauce"):
        BaseSite._require_solver_features(site, job)
    site.solver_capabilities = lambda **_: SolverCapabilities("fs2d_s", NEW)
    BaseSite._require_solver_features(site, job)


@pytest.mark.parametrize("cfl_dt", [0.385747e-3, 0.7e-3, 1.23e-3, 0.4e-3])
def test_cfl_clocks_use_the_solver_step_count(cfl_dt):
    """Sauce advances whole steps only: 1.2 s at 0.385747 ms is 3110 steps."""

    from frequensolve.imaging._transient_problem import _check_clock, _steps

    time = fs.TimeIntegration.explicit(0.0, 1.2, cfl=0.6).with_dt(cfl_dt)
    expected = int(np.floor(1.2 / cfl_dt + 1e-9))
    assert _steps(time) == time.steps == expected
    _check_clock("observed", 0.0, cfl_dt, expected + 1, time)
    with pytest.raises(ValueError, match=f"{expected + 1} samples"):
        _check_clock("observed", 0.0, cfl_dt, expected + 2, time)


def test_progress_skips_clockless_transient_postprocess_jobs():
    from frequensolve.orchestrator.utils.transient_progress import update_progress

    run = SimpleNamespace(job=SimpleNamespace(workflow="transient"), backend={})
    assert update_progress(run, SimpleNamespace(is_queued=False)) is None


@pytest.mark.parametrize(
    "selection", [("deep",), ("surface", "deep", "surface"), ("deep", "surface")]
)
def test_transient_terms_must_cover_each_group_once(tmp_path, selection):
    simulation = layered_simulation(
        tmp_path / "project", sources=1, groups=("surface", "deep")
    )
    store = fs.convert_traces(
        np.ones((6, 101)), tmp_path / "obs.h5", dt=DT, component="p"
    )
    terms = [
        im.ObjectiveTerm(group, id=f"term{i}") for i, group in enumerate(selection)
    ]

    def create():
        return im.ImagingProblem(
            simulation,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=store,
            time=TIME,
            source=WAVELET,
            site=TransientFWISite(),
            misfit=im.Misfit.terms(*terms),
        )

    if len(selection) != 2:
        with pytest.raises(ValueError, match="receiver group exactly once"):
            create()
        return
    problem = create()
    assert not problem.capabilities()["errors"]
    assert problem.dry_run()["job"]["control_sensitivities"]["misfit"] == {
        "comparison": "waveform"
    }


@pytest.mark.parametrize("case", ["reordered", "kilometres", "moved", "component"])
def test_transient_observations_follow_target_receiver_order(
    tmp_path, monkeypatch, case
):
    import xarray as xr

    target = layered_simulation(
        tmp_path / "model", sources=1, groups=("surface", "deep"), save=False
    )
    survey = layered_simulation(
        tmp_path / "survey", sources=1, groups=("deep", "surface"), save=False
    )
    for sim in (target, survey):
        for group in sim.acquisition.receiver_groups:
            group.coordinates.units = "m"
            if group.name == "deep":
                group.coordinates.coordinates.values[:, 1] = 110.0
            if sim is survey and case == "kilometres":
                group.coordinates.coordinates.values[:] *= 0.001
                group.coordinates.units = "km"
    if case == "moved":
        survey.acquisition.receiver_groups[0].coordinates.coordinates.values[
            0, 1
        ] += 1.0
    survey.save()
    target.save()
    job = fs.TransientJob(
        "obs", survey, time=TIME, source=WAVELET, point_source="dirac"
    )

    def read(name):
        return xr.DataArray(
            np.full((1, 1, 3, 101), {"surface": 1.0, "deep": 2.0}[name]),
            dims=("source", "component", "receiver", "time"),
            coords={
                "time": np.arange(101) * DT,
                "component": ["vz" if case == "component" else "p"],
            },
        )

    reader = SimpleNamespace(read=read)
    monkeypatch.setattr(
        type(job), "traces", property(lambda _: SimpleNamespace(open=lambda: reader))
    )

    def create():
        return im.ImagingProblem(
            target,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=job,
            site=TransientFWISite(),
        )

    if case in ("moved", "component"):
        reason = "deep.*coordinates" if case == "moved" else "Incompatible components"
        with pytest.raises(ValueError, match=reason):
            create()
        return
    problem = create()
    with h5py.File(problem.observed_store) as h5:
        ids = h5["survey/traces/receiver_id"][:]
        first = h5["data/time/value"][:, 0][np.argsort(ids)]
    np.testing.assert_array_equal(first, [1, 1, 1, 2, 2, 2])


@pytest.mark.parametrize("section", ["Acquisition", "Mesh"])
def test_resume_after_survey_change_can_import_just_the_model(
    tmp_path, fake_results, section
):
    import copy

    sim = layered_simulation(tmp_path / "model", sources=1, groups=("line",))
    store = _store(tmp_path / "recording.h5")

    def inversion(change, *, explicit=True):
        acq = copy.deepcopy(sim.acquisition)
        acq.receiver_groups[0].coordinates.coordinates.values[:, 1] += 60 * change
        overrides = {
            "Mesh": {"adapt": {"f_adapt": 15 + 10 * change}},
            "Acquisition": acq.to_fs(),
        }
        template = fs.TransientJob(
            "template",
            sim,
            time=TIME,
            source=WAVELET,
            point_source="dirac",
            simulation_overrides={section: overrides[section]},
        )
        site = TransientFWISite()
        fake_results[:] = [site]
        problem = im.ImagingProblem.from_forward(
            template,
            simulation=sim if explicit else None,
            observed=store,
            controls=im.DepthProfile("vp", "sediment", count=4),
            site=site,
        )
        site.problem = problem
        site.target = problem.state.values + np.array([60, -40, 25, 10]) * (1 + change)
        return (
            im.FWI(
                problem,
                [im.Stage(band=(2, 5), iterations=1)],
                checkpoint=tmp_path / "checkpoint",
            ),
            site,
        )

    original, _ = inversion(0)
    accepted = original.run().state.values.copy()
    for explicit in (True, False):
        same, site = inversion(0, explicit=explicit)
        np.testing.assert_array_equal(same.run().state.values, accepted)
        assert not site.jobs
    changed, site = inversion(1)
    with pytest.raises(ValueError, match="checkpoint identity"):
        changed.run()
    assert not site.jobs
    expected = 0.5 * np.sum((accepted - site.target) ** 2)
    changed.run(resume="model")
    assert site.jobs
    assert next(iter(site.results.values()))[0] == pytest.approx(expected)


def test_same_named_observations_are_immutable_and_rtm_maps_positions(
    tmp_path, monkeypatch
):
    import xarray as xr

    target = layered_simulation(tmp_path / "model", sources=1, groups=("line",))

    def survey(name, shift=0):
        sim = layered_simulation(
            tmp_path / name, sources=1, groups=("line",), save=False
        )
        xyz = sim.acquisition.receiver_groups[0].coordinates.coordinates.values
        xyz[:] = xyz[::-1].copy()
        sim.save()
        job = fs.TransientJob(
            "survey", sim, time=TIME, source=WAVELET, point_source="dirac"
        )
        job.recording = xr.DataArray(
            np.broadcast_to(np.array([3.0, 2.0, 1.0])[:, None] + shift, (3, 101)),
            dims=("receiver", "time"),
            coords={"time": np.arange(101) * DT},
        )
        return job

    monkeypatch.setattr(
        fs.TransientJob,
        "traces",
        property(
            lambda job: SimpleNamespace(
                open=lambda: SimpleNamespace(read=lambda name: job.recording)
            )
        ),
    )

    def problem(job):
        return im.ImagingProblem(
            target,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=job,
            site=TransientFWISite(),
        )

    obs = survey("a")
    a = problem(obs)
    before = a.dry_run()["fingerprint"]
    b = problem(survey("b", 3))
    assert a.observed_store != b.observed_store
    assert problem(obs).observed_store == a.observed_store
    assert a.dry_run()["fingerprint"] == before
    template = fs.TransientJob("forward", target, time=TIME, source=WAVELET)
    rtm = im.ExtendedImageJob.from_forward(
        template,
        grid=fs.CartesianGrid(x=[500, 2000, 3500], z=[40, 100], units="m"),
        shifts=im.HalfShifts(time=[0]),
        observed=obs,
    )
    rtm._stage_observations(obs)
    path = rtm.native_job._local_path / "inputs/eiv_traces.h5"
    for file, shift in [(path, 0), (a.observed_store, 0), (b.observed_store, 3)]:
        with h5py.File(file) as store:
            order = np.argsort(store["survey/traces/receiver_id"][:])
            np.testing.assert_array_equal(
                store["data/time/value"][:, 0][order], np.arange(1, 4) + shift
            )


@pytest.mark.parametrize("basis", ["source_geometry", "source_encoding"])
def test_time_requests_carry_only_the_needed_basis(tmp_path, basis):
    sim = layered_simulation(
        tmp_path / "model", sources=2, groups=("line",), save=False
    )
    sim.acquisition.source_encoding = fs.SourceEncoding.dense([[0.0, 1.0], [1.0, 0.0]])
    sim.save()
    store = fs.convert_traces(
        np.ones((2, 3, 101)),
        tmp_path / "shots.h5",
        dt=DT,
        dims=("source", "receiver", "time"),
        component="p",
    )
    ref = im.TraceStoreRef(store, source_basis=basis)
    problem = im.ImagingProblem(
        sim,
        observed=ref,
        controls=im.DepthProfile("vp", "sediment", count=4),
        site=TransientFWISite(),
        time=TIME,
        source=WAVELET,
    )
    rtm = im.ExtendedImageJob.from_forward(
        fs.TransientJob("forward", sim, time=TIME, source=WAVELET),
        grid=fs.CartesianGrid(x=[500, 2000, 3500], z=[40, 100], units="m"),
        shifts=im.HalfShifts(time=[0]),
        observed=ref,
    )
    for config in [
        problem.dry_run()["job"]["control_sensitivities"],
        rtm.native_job.to_fs()["simulation"]["overrides"]["Solver"]["transient_rtm"],
    ]:
        assert config.get("observed_source_basis", "source_encoding") == basis
        assert ("observed_source_basis" in config) == (basis == "source_geometry")
        assert "source_encoding" not in config


def test_clock_accepts_float32_but_bounds_drift():
    from frequensolve.imaging._transient_problem import _check_clock

    _check_clock("record", 0.0, float(np.float32(DT)), 101, TIME)
    long = fs.TimeIntegration(0.0, 4000.0, dt=DT, scheme="newmark")
    with pytest.raises(ValueError, match="simulation clock"):
        _check_clock("record", 0.0, DT * (1 + 1e-7), long.steps + 1, long)


def test_rounded_smooth_window_keeps_closed_endpoints(tmp_path, fake_results):
    start, end, taper = map(np.float32, (0.1, 0.4, 0.15))
    window = im.TimeWindow(start, end, taper)
    problem, _ = _problem(tmp_path, fake_results, misfit=im.Misfit.l2(windows=[window]))
    assert not problem.capabilities()["errors"]
    request = problem.dry_run()["job"]["control_sensitivities"]
    assert request["misfit"]["windows"][0]["taper"] == pytest.approx(0.15)


@pytest.mark.parametrize(
    "prop, layout",
    [
        ("rho", {"count": 4}),
        ("vp", {"count": 4, "transform": "log"}),
        ("vp", {"nodes": [0, 100, 200, 300]}),
    ],
)
def test_model_restart_requires_same_coefficient_meaning(
    tmp_path, fake_results, prop, layout
):
    sim = layered_simulation(tmp_path / "project", sources=1, groups=("line",))
    store = _store(tmp_path / "obs.h5")

    def inversion(property_name, **options):
        site = TransientFWISite()
        fake_results[:] = [site]
        problem = im.ImagingProblem(
            sim,
            observed=store,
            time=TIME,
            source=WAVELET,
            controls=im.DepthProfile(
                property_name, "sediment", id="material", **options
            ),
            site=site,
        )
        site.problem = problem
        site.target = problem.state.values + np.array([4.0, -2.4, 1.2, -0.8])
        return (
            im.FWI(
                problem,
                [im.Stage(band=(2, 5), iterations=1)],
                checkpoint=tmp_path / "run",
            ),
            site,
        )

    original, _ = inversion("vp", count=4)
    original.run()
    changed, site = inversion(prop, **layout)
    before = site.problem.state.values.copy()
    with pytest.raises(ValueError, match=r"model\.material.*different control basis"):
        changed.run(resume="model")
    np.testing.assert_array_equal(site.problem.state.values, before)
    assert not site.jobs


def test_transient_pml_ignores_frequency_snapshots(tmp_path, fake_results):
    problem, _ = _bounded_problem(
        tmp_path,
        fake_results,
        PML,
        TIME,
        NEW | {"imaging.pml.stage_boundary"},
        controls=im.MeshParameters("vp", "sediment", frequency=8.0, epw=2.0),
    )
    stage = im.Stage(band=(2, 5), iterations=1)
    workflow = im.FWI(problem, [stage])
    view = stage.view(problem)
    assert view.frequencies == []
    assert workflow._match_stage_pml(0, view, resuming=False) is view
    assert not workflow._pml_stages
    # Do not even try to open a frequency manifest during a time-domain restart.
    workflow._pml_stages["0"] = {"manifest": "missing", "identity": "unused"}
    assert workflow._match_stage_pml(0, view, resuming=True) is view


def _recorded_job(simulation, monkeypatch, **kwargs):
    job = fs.TransientJob("survey", simulation, time=TIME, source=WAVELET, **kwargs)
    job.save()
    monkeypatch.setattr(job, "results_exist", lambda: True)
    job.write_run_state(status="completed")
    return job


def _extended_job(target, observed):
    return im.ExtendedImageJob.from_forward(
        fs.TransientJob("template", target, time=TIME, source=WAVELET),
        observed=observed,
        grid=fs.CartesianGrid(x=[500, 2000, 3500], z=[40, 100], units="m"),
        shifts=im.HalfShifts(time=[0]),
    )


def test_observed_shot_permutation_warns_without_rewriting_indices(
    tmp_path, monkeypatch
):
    from frequensolve.imaging._transient_problem import _physical_job

    sim = layered_simulation(tmp_path / "model", sources=2, groups=("line",))
    job = _recorded_job(sim, monkeypatch)
    geometry = sim.acquisition.source_geometry.to_fs()
    geometry["sources"].reverse()
    sim.acquisition.source_geometry = fs.SourceGeometry.from_fs(geometry)
    with pytest.warns(fs.SolverWarning, match="physical shot order") as warnings:
        assert _physical_job(job, sim) is False
    assert warnings[0].message.severity == "severe"
    with pytest.warns(fs.SolverWarning, match="paired by index"):
        assert _extended_job(sim, job).has_observations


def test_external_weight_replacement_warns_even_after_skip(tmp_path, monkeypatch):
    import warnings

    sim = layered_simulation(
        tmp_path / "model", sources=2, groups=("line",), save=False
    )
    path = tmp_path / "encoding.h5"

    def replace(file, values):
        with h5py.File(file, "w") as h5:
            h5["weights"] = np.stack([values, np.zeros_like(values)], axis=-1).astype(
                "f4"
            )
        sim.acquisition.source_encoding = fs.SourceEncoding.hdf5(
            file, dataset="/weights", count=2
        )
        sim.save()

    replace(path, np.eye(2))
    job = fs.TransientJob("survey", sim, time=TIME, source=WAVELET)
    job.save()
    monkeypatch.setattr(job, "results_exist", lambda: True)
    # The submitted input may be replaced before a remote run is collected.
    replace(path, np.eye(2)[::-1])
    job.write_run_state(status="completed")
    basis = job.run_state()["source_basis"]
    assert len(basis["encoding"]) == 64 and len(basis["shots"]) == 64
    replace(tmp_path / "copy.h5", np.eye(2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", fs.SolverWarning)
        _extended_job(sim, job)
    replace(path, np.eye(2)[::-1])
    job.save()
    job.write_run_state(status="skipped")
    assert job.run_state()["source_basis"] == basis
    with pytest.warns(fs.SolverWarning, match="different source encoding") as records:
        assert _extended_job(sim, job).has_observations
    assert records[0].message.severity == "severe"


def test_large_dense_encoding_ignores_labels_but_detects_changed_rows(
    tmp_path, monkeypatch
):
    import warnings

    sim = layered_simulation(
        tmp_path / "model", sources=17, groups=("line",), save=False
    )
    sim.acquisition.source_geometry = fs.SourceGeometry.points(
        kind="scalar", coords=[[x, 10.0] for x in np.linspace(150, 3800, 17)], units="m"
    )
    sim.acquisition.source_encoding = fs.SourceEncoding.dense(np.eye(16, 17))
    sim.save()
    job = _recorded_job(sim, monkeypatch)
    sim.acquisition.source_encoding = fs.SourceEncoding.dense(
        np.eye(16, 17), name="new", names=[f"row_{i}" for i in range(16)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", fs.SolverWarning)
        _extended_job(sim, job)
    sim.acquisition.source_encoding = fs.SourceEncoding.dense(np.eye(16, 17)[::-1])
    with pytest.warns(fs.SolverWarning, match="different source encoding"):
        _extended_job(sim, job)


def test_observed_source_filters_compare_taps_and_clock(tmp_path):
    from frequensolve.seismic._source_basis import source_basis

    sim = layered_simulation(
        tmp_path / "project", sources=2, groups=("line",), save=False
    )

    def signature(taps, dt=0.004):
        sim.acquisition.source_encoding = fs.SourceEncoding.filtered(taps, dt=dt)
        return source_basis(sim.acquisition)["encoding"]

    taps = [[[1.0, 0.5], [1.0, 0.25]]]
    original = signature(taps)
    assert original is not None
    assert original != signature(taps, dt=0.002)
    assert original != signature([[[1.0, 0.25], [1.0, 0.5]]])


def test_external_operator_invalidates_reuse_and_warns_at_staging(
    tmp_path, monkeypatch
):
    from frequensolve.imaging import _transient_problem

    sim = layered_simulation(
        tmp_path / "project", sources=2, groups=("line",), save=False
    )
    path = tmp_path / "weights.h5"

    def write(weights):
        with h5py.File(path, "w") as h5:
            h5["weights"] = np.stack([weights, np.zeros_like(weights)], axis=-1).astype(
                "f4"
            )

    write(np.eye(2))
    sim.acquisition.source_encoding = fs.SourceEncoding.hdf5(
        path, dataset="/weights", count=2
    )
    sim.save()
    job = _recorded_job(sim, monkeypatch)
    assert job.is_run_current()
    migration = _extended_job(sim, job)
    before = job.task_fingerprint(1)
    write(np.eye(2)[::-1])
    assert job.task_fingerprint(1) != before
    assert not job.is_run_current()

    def stop(*args):
        raise RuntimeError("staging started")

    monkeypatch.setattr(_transient_problem, "_job_traces", stop)
    with pytest.warns(fs.SolverWarning, match="different source encoding"):
        with pytest.raises(RuntimeError, match="staging started"):
            migration._stage_observations(job)


@pytest.mark.parametrize("policy", ["zero", "warn"])
def test_missing_trace_policy_survives_both_transient_requests(
    tmp_path, fake_results, policy
):
    site = TransientFWISite()
    fake_results.append(site)
    sim = layered_simulation(tmp_path / "project", sources=1, groups=("line",))
    ref = im.TraceStoreRef(_store(tmp_path / "obs.h5"), missing=policy)
    problem = im.ImagingProblem(
        sim,
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=ref,
        time=TIME,
        source=WAVELET,
        site=site,
    )
    site.problem = problem
    site.target = problem.state.values.copy()
    problem.value()
    assert site.jobs[-1].control_sensitivities["observed_missing"] == policy
    native = _extended_job(sim, ref).native_job
    assert (
        native.simulation_overrides["Solver"]["transient_rtm"]["observed_missing"]
        == policy
    )


def test_observation_digest_shared_across_trials(tmp_path, fake_results, monkeypatch):
    from frequensolve.simulation.jobs.serialization import JobSerializationMixin

    path = tmp_path / "observed.h5"
    original = JobSerializationMixin._sha256_file
    reads = []

    def counted(file):
        if Path(file) == path:
            reads.append(file)
        return original(file)

    monkeypatch.setattr(JobSerializationMixin, "_sha256_file", staticmethod(counted))
    problem, site = _problem(tmp_path, fake_results)
    for delta in [1.0, 2.0]:
        problem.linearize(problem.state.values + delta, gradient=False)
        job = site.jobs[-1]
        job.save()
        job.plan_tasks()
        job.frequency_status()
    assert len(reads) == 1
    with h5py.File(path, "r+") as h5:
        h5["data/time/value"][0, 0] = 2.0
    job.fingerprint()
    problem.linearize(problem.state.values + 2.0, gradient=False)
    assert len(site.jobs) == 3
    assert len(reads) == 2


def test_external_encoding_invalidates_evaluation_and_restart(
    tmp_path, fake_results, monkeypatch
):
    from frequensolve.imaging import _transient_problem
    from frequensolve.seismic import _source_basis

    sim = layered_simulation(
        tmp_path / "project", sources=2, groups=("line",), save=False
    )
    path = tmp_path / "weights.h5"
    with h5py.File(path, "w") as h5:
        h5["weights"] = np.stack([np.eye(2), np.zeros((2, 2))], axis=-1).astype("f4")
    sim.acquisition.source_encoding = fs.SourceEncoding.hdf5(
        path, dataset="/weights", count=2
    )
    sim.save()
    reads = []
    original = _source_basis._encoding

    def counted(encoding):
        if encoding is not None and encoding.file and Path(encoding.file) == path:
            reads.append(path)
        return original(encoding)

    monkeypatch.setattr(_source_basis, "_encoding", counted)
    job = _recorded_job(sim, monkeypatch, point_source="dirac")
    store = fs.convert_traces(
        np.ones((2, 3, 101), dtype="f4"),
        tmp_path / "observed.h5",
        dims=("source", "receiver", "time"),
        dt=TIME.dt,
        component="p",
    )
    monkeypatch.setattr(_transient_problem, "_store_from_job", lambda *args: store)
    site = TransientFWISite()
    fake_results.append(site)
    problem = im.ImagingProblem(
        sim,
        observed=job,
        time=TIME,
        source=WAVELET,
        controls=im.DepthProfile("vp", "sediment", count=4),
        site=site,
    )
    site.problem = problem
    site.target = problem.state.values + np.array([4, -2.4, 1.2, -0.8])

    def inversion():
        return im.FWI(
            problem,
            [im.Stage(band=(2, 5), iterations=1)],
            checkpoint=tmp_path / "checkpoint",
        )

    inversion().run()
    original_value = problem.value()
    assert problem.value() == original_value
    assert len(reads) == 1
    with h5py.File(path, "r+") as h5:
        h5["weights"][:, :, 0] = np.eye(2)[::-1]
    site.target = problem.state.values + 2 * (site.target - problem.state.values)
    with pytest.warns(fs.SolverWarning, match="different source encoding") as caught:
        assert problem.value() == pytest.approx(4 * original_value)
        problem.clear_cache()
        submissions = len(site.jobs)
        assert problem.value() == pytest.approx(4 * original_value)
        assert len(site.jobs) == submissions + 1
        with pytest.raises(ValueError, match="checkpoint identity"):
            inversion().run()
        inversion().run(resume="model")
    assert [
        notice.message.severity
        for notice in caught
        if isinstance(notice.message, fs.SolverWarning)
    ] == ["severe"]
    assert len(reads) == 2


@pytest.mark.parametrize(
    "kind, fields",
    [
        ("inline", 16),
        ("external", 16),
        ("unhinted", 16),
        ("compressed", 1),
        ("expanded", 16),
    ],
)
def test_replay_counts_propagated_fields(tmp_path, fake_results, kind, fields):
    sim = layered_simulation(
        tmp_path / "project", sources=2, groups=("line",), save=False
    )
    points = np.column_stack([np.linspace(200, 3800, 16), np.full(16, 10.0)])
    if kind in {"external", "unhinted"}:
        path = tmp_path / "geometry.h5"
        with h5py.File(path, "w") as h5:
            h5["points"] = points
        sim.acquisition.source_geometry = fs.SourceGeometry.hdf5(
            path,
            dataset="/points",
            kind="scalar",
            units="m",
            count=16 if kind == "external" else None,
        )
    elif kind == "expanded":
        sim.acquisition.source_encoding = fs.SourceEncoding.dense(
            np.tile(np.eye(2), (8, 1))
        )
    else:
        sim.acquisition.source_geometry = fs.SourceGeometry.points(
            kind="scalar", coords=points, units="m"
        )
        if kind == "compressed":
            sim.acquisition.source_encoding = fs.SourceEncoding.dense(np.ones((1, 16)))
    sim.save()
    store = fs.convert_traces(
        np.ones((fields, 3, 101), dtype="f4"),
        tmp_path / "observed.h5",
        component="p",
        dims=("source", "receiver", "time"),
        dt=TIME.dt,
    )
    site = TransientFWISite()
    fake_results.append(site)
    problem = im.ImagingProblem(
        sim,
        observed=store,
        time=TIME,
        source=WAVELET,
        site=site,
        controls=im.DepthProfile("vp", "sediment", count=4),
        replay_memory=512e6,
    )
    site.problem = problem
    site.target = problem.state.values.copy()
    problem._transient.dofs = 160_000
    problem.gradient()
    request = site.jobs[-1].control_sensitivities
    assert request["slots"] == request["ram_slots"] == (100 if fields == 1 else 6)


@pytest.mark.parametrize("density", ["softplus", "signed_energy"])
def test_reference_transport_uses_time_units(density):
    import xarray as xr

    ms = np.arange(51) * 4.0
    u = np.exp(-(((ms - 60) / 12) ** 2))
    d = np.exp(-(((ms - 80) / 12) ** 2))
    fn = im.TraceWasserstein(density).value_and_gradient
    value, dual = fn(u, d, times=ms * 0.001)
    for t in (fs.Q_(ms, "ms"), xr.DataArray(ms, attrs={"units": "ms"})):
        v, g = fn(u, d, times=t)
        assert v == pytest.approx(value, rel=1e-12)
        np.testing.assert_allclose(g, dual, atol=1.0e-14)
    with pytest.raises(ValueError, match="units"):
        fn(u, d, times=fs.Q_(ms, "m"))


def test_short_window_at_late_float32_times():
    for origin in [1.0, 20.0]:
        window = im.TimeWindow(*map(np.float32, (origin, origin + 0.032, 0.016)))
        assert window.taper <= (window.end - window.start) / 2
        assert window.taper == pytest.approx(0.016, abs=1.0e-6)
    with pytest.raises(ValueError, match="taper"):
        im.TimeWindow(1.0, 1.032, 0.0161)
