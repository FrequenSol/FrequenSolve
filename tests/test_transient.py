"""Native time configuration, committed output IO and lifecycle contracts."""

import inspect
import json
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.imaging.misfit import Loss
from frequensolve.orchestrator.sites.local.site import _read_task_result


def job_at(tmp_path, scheme=None, setup=None, **kwargs):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.discretization = fs.Discretization(method="Galerkin")
    sim.model.attenuation_model = "none"
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    if setup is not None:
        setup(sim)
    legacy = {
        "output_schedule",
        "trace_schedule",
        "output_stride",
        "write_initial",
    } & kwargs.keys()
    warning = (
        pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments")
        if legacy
        else nullcontext()
    )
    with warning:
        job = fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 1, 0.1, scheme=scheme),
            source=fs.TimeFunction.ricker(10, delay=0.3),
            **kwargs,
        )
    job.save()
    return job


def legacy_time_output(**options):
    with pytest.warns(DeprecationWarning, match="TimeOutput scheduling arguments"):
        return fs.TimeOutput(**options)


@pytest.mark.parametrize("key", ["Regularization", "Smoothing"])
def test_transient_control_wavelength_is_in_kilometres(tmp_path, key):
    from frequensolve.units import writing_tagged_quantities

    authored = {"value": 400, "units": "m"}
    job = job_at(
        tmp_path,
        point_source="dirac",
        control_sensitivities={
            "observed": "observed.h5",
            key: {"type": "tv", "reference_wavelength": authored},
        },
    )
    with writing_tagged_quantities():
        payload = job.to_fs()
    assert payload["control_sensitivities"][key][
        "reference_wavelength"
    ] == pytest.approx(0.4)
    assert job.control_sensitivities[key]["reference_wavelength"] == authored
    job.control_sensitivities[key]["reference_wavelength"] = {"value": 2, "units": "s"}
    with pytest.raises(ValueError, match="reference_wavelength"):
        job.to_fs()


def test_generalized_alpha_job_roundtrip(tmp_path):
    job = job_at(tmp_path, scheme="generalized_alpha")
    assert job.time.order == 2
    assert job.time.rho_infinity == 0.8
    job.time = job.time.replace(rho_infinity=0.4).with_dt(0.05)
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.to_fs()["Time"]["generalized_alpha"] == {"rho_infinity": 0.4}
    assert "newmark" not in restored.to_fs()["Time"]


@pytest.mark.parametrize(
    ("comparison", "objective"),
    [
        ("waveform", {"objective": Loss.huber(2.5)}),
        ("wasserstein", {}),
        ("wasserstein", {"transport_density": "signed_energy"}),
    ],
)
def test_native_transient_misfit_roundtrip(tmp_path, comparison, objective):
    misfit = {
        "comparison": comparison,
        **objective,
        "band_hz": (1, 4),
        "windows": [{"start": 0.2, "end": 0.8, "taper": 0.1}],
    }
    job = job_at(
        tmp_path,
        point_source="dirac",
        control_sensitivities={"observed": "observed.h5", "misfit": misfit},
    )
    payload = job.to_fs()["control_sensitivities"]["misfit"]
    assert payload == {
        "comparison": comparison,
        **(
            {"objective": objective["objective"].to_fs()}
            if "objective" in objective
            else {}
        ),
        **({k: v for k, v in objective.items() if k == "transport_density"}),
        "band_hz": [1.0, 4.0],
        "windows": [{"start": 0.2, "end": 0.8, "taper": 0.1}],
    }
    restored = fs.TransientJob.load(job.job_file)
    assert restored.to_fs()["control_sensitivities"]["misfit"] == payload


def test_native_transient_focusing_roundtrip(tmp_path):
    misfit = {
        "comparison": "focusing",
        "focus_half_width": 0.04,
        "band_hz": [1.0, 4.0],
    }
    job = job_at(
        tmp_path,
        point_source="dirac",
        control_sensitivities={"observed": "observed.h5", "misfit": misfit},
    )
    restored = fs.TransientJob.load(job.job_file)
    assert restored.to_fs()["control_sensitivities"]["misfit"] == misfit


def acquisition(sources, receivers):
    """Return a setup hook giving the simulation point sources and pressure receivers."""

    def setup(sim):
        sim.acquisition.source_geometry = fs.SourceGeometry(
            kind="pressure_monopole",
            sources=[fs.PointSource([0.1 * (i + 1), 0.5]) for i in range(sources)],
        )
        sim.acquisition.add_receiver_group(
            "pressure",
            fs.ReceiverNode(
                components=[fs.ReceiverComponent(name="p", field="pressure")]
            ),
            coords=[[0.1 * (i + 1), 0.2] for i in range(receivers)],
        )

    return setup


@pytest.mark.parametrize("per_source", [False, True])
def test_native_transient_receiver_window_roundtrip(tmp_path, per_source):
    window = {
        "receiver_ids": [2, 1],
        "start": np.array([[0.2, 0.3], [0.4, 0.5]] if per_source else [0.2, 0.3]),
        "end": np.array([[0.8, 0.9], [0.9, 1.0]] if per_source else [0.8, 0.9]),
        "taper": 0.05,
    }
    job = job_at(
        tmp_path,
        setup=acquisition(sources=2, receivers=2),
        point_source="dirac",
        control_sensitivities={
            "observed": "observed.h5",
            "misfit": {"windows": [window]},
        },
    )
    payload = job.to_fs()
    expected = {
        **window,
        "start": window["start"].tolist(),
        "end": window["end"].tolist(),
    }
    assert payload["control_sensitivities"]["misfit"]["windows"] == [expected]
    restored = fs.TransientJob.load(job.job_file)
    assert restored.to_fs()["control_sensitivities"]["misfit"]["windows"] == [expected]


@pytest.mark.parametrize(
    "override",
    [
        {"receiver_ids": [1, 1]},
        {"receiver_ids": [1, 3]},
        {"start": [0.1]},
        {"start": [[0.1, 0.2]]},
        {"end": [0.13, 0.8]},
        {"end": [0.8, float("nan")]},
    ],
)
def test_native_transient_receiver_windows_reject_invalid_bounds(override):
    window = {
        "receiver_ids": [1, 2],
        "start": [0.1, 0.2],
        "end": [0.5, 0.8],
        "taper": 0.03,
    }
    with pytest.raises(ValueError, match="[Tt]ime window"):
        fs.TransientJob._control_misfit({"windows": [{**window, **override}]})


@pytest.mark.parametrize(
    ("sources", "receivers", "message"),
    [
        (2, 5, "list 2 receivers; the acquisition has 5"),
        (3, 2, "have 2 rows; the acquisition has 3 sources"),
    ],
)
def test_native_transient_receiver_windows_match_the_acquisition(
    tmp_path, sources, receivers, message
):
    window = {
        "receiver_ids": [1, 2],
        "start": [[0.1, 0.2]] * 2,
        "end": [[0.5, 0.8]] * 2,
    }
    with pytest.raises(ValueError, match=message):
        job_at(
            tmp_path,
            setup=acquisition(sources=sources, receivers=receivers),
            point_source="dirac",
            control_sensitivities={
                "observed": "observed.h5",
                "misfit": {"windows": [window]},
            },
        )


@pytest.mark.parametrize(
    ("misfit", "message"),
    [
        ({"transport_density": "signed_energy"}, "requires wasserstein"),
        ({"comparison": "wasserstein", "transport_density": "energy"}, "softplus or"),
    ],
)
def test_native_transient_misfit_rejects_invalid_transport_density(misfit, message):
    with pytest.raises(ValueError, match=message):
        fs.TransientJob._control_misfit(misfit)


def test_native_transient_misfit_rejects_an_overlapping_edge_taper(tmp_path):
    with pytest.raises(ValueError, match="contain both tapers"):
        job_at(
            tmp_path,
            control_sensitivities={
                "observed": "observed.h5",
                "misfit": {"windows": [{"start": 0.1, "end": 0.4, "taper": 0.2}]},
            },
        )


@pytest.mark.parametrize(
    "schedule,steps",
    [
        (fs.TimeOutput(), list(range(11))),
        (fs.TimeOutput(stride=3), [0, 3, 6, 9]),
        (fs.TimeOutput(times=[0.2, 0.7]), [2, 7]),
    ],
)
def test_output_schedule(schedule, steps):
    np.testing.assert_array_equal(schedule.steps(fs.TimeIntegration(0, 1, 0.1)), steps)
    assert fs.TimeOutput.from_fs(schedule.to_fs()) == schedule


@pytest.mark.parametrize(
    "parameters,steps",
    [
        ({"interval": 0.3}, [3, 6, 9, 10]),
        ({"times": [0, 0.2, 0.7]}, [0, 2, 7, 10]),
    ],
)
def test_legacy_output_schedule(parameters, steps):
    with pytest.warns(DeprecationWarning, match="write_initial"):
        schedule = fs.TimeOutput(**parameters, write_initial=False)
    np.testing.assert_array_equal(schedule.steps(fs.TimeIntegration(0, 1, 0.1)), steps)
    assert fs.TimeOutput.from_fs(schedule.to_fs()) == schedule


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_scheduling_legacy_arguments_warn_but_saved_jobs_reload_silently(tmp_path):
    assert not {
        "output_schedule",
        "trace_schedule",
        "output_stride",
        "write_initial",
    } & set(inspect.signature(fs.TransientJob).parameters)
    assert not {"write_initial", "shard_samples", "rate_operator"} & set(
        inspect.signature(fs.TimeOutput).parameters
    )
    with pytest.warns(DeprecationWarning, match="TimeOutput.*shard_samples") as warning:
        schedule = fs.TimeOutput(3, None, None, False, 16, False)
    assert warning[0].filename == __file__
    job = job_at(tmp_path, trace_schedule=schedule, output_stride=2)
    time = job.to_fs()["Time"]
    assert time["trace_output"] == {
        "stride": 3,
        "write_initial": False,
        "shard_samples": 16,
        "rate_operator": False,
    }
    restored = fs.TransientJob.load(job.job_file)
    assert restored.to_fs()["Time"] == time
    with pytest.warns(DeprecationWarning, match="TransientJob.*trace_schedule"):
        np.testing.assert_array_equal(
            restored.trace_schedule.steps(job.time), [3, 6, 9, 10]
        )


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_trace_output_owns_schedule_and_trace_tuning_without_warnings(tmp_path):
    traces = fs.TraceOutput(
        schedule=fs.TimeOutput(stride=3), shard_samples=16, rate_operator=False
    )
    job = job_at(tmp_path, outputs=traces)
    data = fs.TransientJob.load(job.job_file).to_fs()["Outputs"]["traces"]
    assert data["schedule"] == {"stride": 3}
    assert data["shard_samples"] == 16
    assert data["rate_operator"] is False


def test_resolves_preferred_output_grid_and_ignores_schedule_in_frequency_payload(
    tmp_path,
):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration.implicit(0, 1.03, f_max=10, period_error=0.01)
    cap = job.time._step_cap
    assert cap is not None
    cadence = 0.95 * cap
    output = fs.VtkOutput(
        name="pressure",
        fields=["pressure"],
        schedule=fs.TimeOutput(interval=cadence, align="exact"),
    )
    job += output
    assert fs.VtkOutput.from_fs(output.to_fs()).schedule == output.schedule
    harmonic = fs.FrequencyDomainJob("harmonic", job.simulation, [10], outputs=[output])
    assert "schedule" not in harmonic.to_fs()["Outputs"]["ParaView"][0]
    assert job.resolved_time.dt == pytest.approx(cadence)
    payload = job.to_fs()
    assert payload["Time"]["time_step"] == pytest.approx(cadence)
    assert payload["Time"]["output_requests"]["vtk"][0]["name"] == "pressure"
    assert payload["Outputs"]["ParaView"][0]["schedule"]["align"] == "exact"
    job.save()
    assert fs.TransientJob.load(job.job_file).to_fs()["Time"] == job.to_fs()["Time"]


@pytest.mark.parametrize("start", [10.0, 10.03])
def test_exact_output_times_align_at_nonzero_start(tmp_path, start):
    job = job_at(tmp_path)
    capped = fs.TimeIntegration(start, start + 1, 0.051, f_max=5)
    job.time = fs.TimeIntegration.implicit(
        start, start + 1, f_max=5, period_error=capped.estimated_period_error
    )
    schedule = fs.TimeOutput(times=[start + i * 0.1 for i in (1, 2, 3)], align="exact")
    job += fs.VtkOutput(name="pressure", fields=["pressure"], schedule=schedule)

    assert job.resolved_time.dt == pytest.approx(0.05)
    np.testing.assert_array_equal(schedule.steps(job.resolved_time), [2, 4, 6])
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.resolved_time.dt == job.resolved_time.dt
    job.time = job.resolved_time
    assert "time.dt" not in {item.path for item in job.check_units()}


def test_device_schedule_fallback_and_disabled_outputs(tmp_path):
    job = job_at(tmp_path)
    group = job.simulation.acquisition.add_receiver_group(
        "slow",
        fs.ReceiverNode(
            components=[fs.ReceiverComponent(name="p", field="pressure")],
            sampling_interval=200 * fs.ureg.ms,
        ),
        coords=[[0.4, 0.2]],
    )
    assert job.to_fs()["Time"]["output_requests"]["receivers"] == [
        dict(name="slow", interval=0.2)
    ]
    job += fs.TraceOutput(schedule=fs.TimeOutput(stride=3))
    assert job.to_fs()["Time"]["output_requests"]["receivers"] == [
        dict(name="slow", stride=3)
    ]
    job += fs.WavefieldOutput(
        name="receiver_grid",
        device=group.device,
        grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[2, 2]),
    )
    assert job.to_fs()["Time"]["output_requests"]["wavefields"] == [
        dict(name="receiver_grid", interval=0.2)
    ]
    for outputs in (None, []):
        disabled = fs.TransientJob(
            "disabled",
            job.simulation,
            time=job.time,
            source=job.source,
            outputs=outputs,
        )
        data = disabled.to_fs()
        assert "traces" not in data["Outputs"]
        assert data["Time"]["output_requests"]["traces_enabled"] is False
        assert data["Time"]["output_requests"]["default_traces"] is False


def test_output_authoring_roundtrip_preserves_time_options_and_disabled_traces(
    tmp_path,
):
    schedule = fs.TimeOutput(stride=2)
    trace = fs.TraceOutput(schedule=schedule, shard_samples=8, rate_operator=False)
    assert fs.TraceOutput.from_fs(trace.to_fs()) == trace
    assert (
        fs.JobOutputs.from_fs({"traces": None, "receivers": trace.to_fs()}).traces
        == trace
    )
    wavefield = fs.WavefieldOutput(
        name="pressure",
        field="pressure",
        grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[2, 2]),
        schedule=schedule,
    )
    assert fs.WavefieldOutput.from_fs(wavefield.to_fs()).schedule == schedule
    outputs = fs.JobOutputs(traces=False, wavefields=[wavefield])
    assert outputs.to_fs()["traces"] is False
    restored = fs.JobOutputs.from_fs(outputs.to_fs())
    assert not restored.trace_enabled
    assert restored.wavefields[0].schedule == schedule

    job = job_at(tmp_path, outputs=restored)
    restored_job = fs.TransientJob.load(job.job_file)
    payload = restored_job.to_fs()
    assert "traces" not in payload["Outputs"]
    assert payload["Time"]["output_requests"]["traces_enabled"] is False
    assert payload["Outputs"]["wavefields"][0]["schedule"] == {"stride": 2}
    assert restored_job.traces("samples", schedule=schedule) is restored_job
    enabled = restored_job.to_fs()
    assert enabled["Outputs"]["traces"]["path"] == "samples"
    assert enabled["Time"]["output_requests"]["traces_enabled"] is True

    harmonic = fs.FrequencyDomainJob("forward", job.simulation, [10], outputs=trace)
    assert harmonic.to_fs()["Outputs"]["traces"] == {
        "_type": "TraceOutput",
        "path": "traces",
    }


def test_disabled_traces_accept_completed_result_with_moving_receivers(tmp_path):
    job = job_at(tmp_path, outputs=None)
    job.simulation.acquisition.source_geometry = fs.SourceGeometry(
        kind="pressure_monopole", sources=[fs.PointSource([0.4, 0.5])]
    )
    group = job.simulation.acquisition.add_receiver_group(
        "pressure",
        fs.ReceiverNode(components=[fs.ReceiverComponent(name="p", field="pressure")]),
        coords=[[0.4, 0.2]],
    )
    group.motion = fs.Motion([0, 0.9], [[400, 200], [500, 200]])
    job.save()
    job = fs.TransientJob.load(job.job_file)
    commit(job, layout=[])

    assert job.results_exist()
    job.write_run_state()
    assert job.run_state()["status"] == "completed"
    assert job.plan_tasks()["pending_indices"] == []


@pytest.mark.parametrize(
    "scheme,order", [("central_difference", 2), ("rk4", 4), ("imex4", 4)]
)
def test_explicit_and_fixed_end_grid_roundtrip(scheme, order):
    cfl_time = fs.TimeIntegration.explicit(0, 0.2035, scheme=scheme, cfl=0.5)
    assert cfl_time.order == order
    assert cfl_time.to_fs()["method"] == scheme
    assert cfl_time.dt is None
    assert fs.TimeIntegration.from_fs(cfl_time.to_fs()) == cfl_time
    fixed = cfl_time.with_dt(1 * fs.ureg.ms)
    assert fixed.steps == 203
    assert fixed.actual_end == pytest.approx(0.203)
    np.testing.assert_array_equal(
        fs.TimeOutput(times=[0.0316, 0.2035]).steps(fixed), [32, 203]
    )
    with pytest.raises(ValueError, match="align"):
        fs.TimeOutput(times=[0.2035], align="exact").steps(fixed)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(stride=True),
        dict(stride=0),
        dict(stride=1.5),
        dict(interval=float("nan")),
        dict(interval=0),
        dict(times=[]),
        dict(times=[1, 0]),
        dict(times=[0.1, 0.1]),
        dict(times=[float("inf")]),
        dict(write_initial=1),
        dict(times=[0.1], stride=2),
        dict(interval=0.1, stride=2),
    ],
)
def test_invalid_schedule(kwargs):
    with pytest.raises((ValueError, TypeError)):
        (legacy_time_output if "write_initial" in kwargs else fs.TimeOutput)(**kwargs)


@pytest.mark.parametrize(
    "schedule",
    [
        fs.TimeOutput(times=[0.15], align="exact"),
        fs.TimeOutput(interval=0.15, align="exact"),
        fs.TimeOutput(times=[-1]),
        fs.TimeOutput(times=[2]),
    ],
)
def test_schedule_must_align_and_fit(schedule):
    with pytest.raises(ValueError):
        schedule.steps(fs.TimeIntegration(0, 1, 0.1))


@pytest.mark.parametrize(
    "start,end,dt",
    [
        (0, 0, 1),
        (0, 1, 0),
        (True, 1, 0.1),
        (0, float("inf"), 0.1),
        (0, 1, float("nan")),
    ],
)
def test_invalid_integration(start, end, dt):
    with pytest.raises(ValueError):
        fs.TimeIntegration(start, end, dt)


@pytest.mark.parametrize(
    "function",
    [
        fs.TimeFunction.ricker(4, delay=0.5),
        fs.TimeFunction.gaussian(0.1, delay=0.5),
        fs.TimeFunction.sine(4),
        fs.TimeFunction.constant(2),
    ],
)
def test_analytic_source_derivatives(function):
    t = 0.23
    h = 1e-6
    for derivative in (1, 2):
        numerical = (
            function.evaluate(t + h, derivative=derivative - 1)
            - function.evaluate(t - h, derivative=derivative - 1)
        ) / (2 * h)
        np.testing.assert_allclose(
            function.evaluate(t, derivative=derivative), numerical, rtol=1e-7, atol=1e-7
        )
    assert fs.TimeFunction.from_fs(function.to_fs()) == function


def test_roundtrip_and_time_fingerprints(tmp_path):
    job = job_at(tmp_path, output_schedule=fs.TimeOutput(times=[0.2, 0.7]))
    original = job.to_fs()
    assert original["workflow"] == "transient"
    assert not {"f_list", "time_reconstruction", "k_list"} & original.keys()
    assert job.n_tasks == 1 and not job.supports_trace_packing
    restored = fs.BaseJob.load(job.job_file)
    assert isinstance(restored, fs.TransientJob)
    assert restored.to_fs() == original
    before = job.task_fingerprint(1)
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.output_schedule = fs.TimeOutput(stride=2)
    assert job.task_fingerprint(1) != before
    before = job.task_fingerprint(1)
    job.time = fs.TimeIntegration(0, 1, 0.05)
    assert job.task_fingerprint(1) != before
    with pytest.raises(ValueError):
        job.plan_tasks(skip_policy={"accept_failed": True})


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda s: setattr(s, "dimension", 2.5), "Cartesian"),
        (lambda s: setattr(s.model, "attenuation_model", "kolsky"), "attenuation"),
        (lambda s: setattr(s.mesh.adapt, "f_adapt", None), "f_adapt"),
        (
            lambda s: setattr(s, "discretization", fs.Discretization(method="DPG")),
            "default discretization",
        ),
    ],
)
def test_supported_physics_validation(tmp_path, change, match):
    job = job_at(tmp_path)
    change(job.simulation)
    with pytest.raises(ValueError, match=match):
        job.validate_outputs()


@pytest.mark.parametrize(
    "scheme,physics,dimension",
    [
        ("rk4", "acoustic", 2),
        ("rk4", "acoustic", 3),
        ("rk4", "elastic", 2),
        ("rk4", "elastic", 3),
        ("rk4", "poroelastic", 3),
        ("rk4", "coupled_aep", 3),
        ("central_difference", "elastic", 2),
        ("central_difference", "elastic", 3),
        ("central_difference4", "acoustic", 2),
        ("central_difference4", "poroelastic_axisym", 2),
        ("rk4", "coupled_aep_axisym", 2),
        ("imex4", "acoustic", 2),
        ("imex4", "poroelastic", 3),
    ],
)
def test_explicit_wave_job_roundtrip(tmp_path, scheme, physics, dimension):
    project = fs.Project(name="rk", path=tmp_path / "rk")
    sim = project.new_simulation(name="wave", physics=physics, dimension=dimension)
    sim.discretization = fs.Discretization(method="Galerkin")
    sim.model.attenuation_model = "none"
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration.explicit(0, 1, scheme=scheme, cfl=0.5),
        source=fs.TimeFunction.ricker(10, delay=0.3),
    )
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.simulation.physics == physics


def test_transient_job_exposes_its_result_and_simulation_paths(tmp_path):
    job = job_at(tmp_path)
    job_dir = tmp_path / "p" / "jobs" / "wave" / "pulse"
    assert job.result_path == (job_dir / "results").resolve()
    assert job.simulation_file == (tmp_path / "p/simulations/wave/wave.json").resolve()


def _explicit_state(directory, *, step, start=0.0, end=1.0, dt=0.1, dimension=2):
    """Write the /layout and /scheme Sauce's explicit_state.h5 carries."""
    directory.mkdir(parents=True, exist_ok=True)
    with h5py.File(directory / "explicit_state.h5", "w") as h5:
        h5["layout"] = np.array([1, step, 1, dimension], dtype=np.int64)
        h5["scheme"] = np.array([start, end, dt, 0.0, 0.5])


def test_explicit_checkpoint_resume_job(tmp_path):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration.explicit(0, 1, dt=0.1, scheme="rk4")
    job.checkpoint = fs.CheckpointSchedule(stride=2)
    checkpoint = tmp_path / "explicit-checkpoint"
    _explicit_state(checkpoint, step=4)
    resumed = job.with_restart(checkpoint, name="explicit-resumed")
    assert resumed.restart_step() == 4
    assert resumed.to_fs()["Time"]["checkpoint"]["stride"] == 2

    # A fixed-mesh run may extend the interval it was checkpointed in.
    _explicit_state(checkpoint, step=4, end=0.6)
    assert resumed.restart_step() == 4
    _explicit_state(checkpoint, step=11)
    with pytest.raises(ValueError, match="step 11 is outside"):
        resumed.restart_step()
    _explicit_state(checkpoint, step=4, dt=0.05)
    with pytest.raises(ValueError, match="time step"):
        resumed.restart_step()
    _explicit_state(checkpoint, step=4, dimension=3)
    with pytest.raises(ValueError, match="3D"):
        resumed.restart_step()
    (checkpoint / "explicit_state.h5").unlink()
    with pytest.raises(FileNotFoundError, match="explicit_state.h5"):
        resumed.restart_step()

    # With a CFL-chosen step the solver resolves dt; the SDK checks the rest.
    job.time = fs.TimeIntegration.explicit(0, 1, scheme="rk4", cfl=0.5)
    _explicit_state(checkpoint, step=7, dt=0.013)
    assert job.with_restart(checkpoint, name="cfl-resumed").restart_step() == 7
    _explicit_state(checkpoint, step=7, end=1.5, dt=0.013)
    with pytest.raises(ValueError, match="after this job's end"):
        job.with_restart(checkpoint, name="cfl-late")


@pytest.mark.parametrize("scheme", ["central_difference", "rk4"])
def test_explicit_coupled_job_with_impedance_roundtrip(tmp_path, scheme):
    project = fs.Project(name="marine", path=tmp_path / "marine")
    sim = project.new_simulation(name="wave", physics="coupled", dimension=3)
    sim.discretization = fs.Discretization(method="Galerkin")
    sim.model.attenuation_model = "none"
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=2)
    sim += fs.BoundaryCondition(boundaries=["z_min"], conditions="free")
    sim += fs.BoundaryCondition(
        boundaries=["x_min", "x_max", "z_max"], conditions="impedance"
    )
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration.explicit(0, 5, scheme=scheme, cfl=0.9),
        source=fs.TimeFunction.ricker(0.8, delay=2),
    )
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.simulation.physics == "coupled"
    assert any(
        bc.to_fs()["conditions"] == ["impedance"] for bc in restored.simulation.BCs
    )


def test_regional_mesh_output_job_roundtrip(tmp_path):
    project = fs.Project(name="regional", path=tmp_path / "regional")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.model.attenuation_model = "none"
    integration = fs.TimeIntegration.explicit(
        0,
        1,
        f_max=20,
        max_dt=0.25 * fs.ureg.ms,
        regional=fs.RegionalTimeStepping("local_explicit", write_mesh=True),
    )
    job = fs.TransientJob(
        "pulse", sim, time=integration, source=fs.TimeFunction.ricker(10, delay=0.3)
    )
    job.save()
    assert fs.TransientJob.load(job.job_file).time == integration


@pytest.mark.parametrize("boundary", ["fixed", "pml:impedance"])
def test_axisymmetric_coupled_biot_regional_job_roundtrip(tmp_path, boundary):
    project = fs.Project(name="regional_biot", path=tmp_path / "regional_biot")
    sim = project.new_simulation(name="wave", physics="coupled_aep_axisym", dimension=2)
    sim.model.attenuation_model = "none"
    sim += fs.BoundaryCondition(boundaries=["x_max"], conditions=boundary)
    time = fs.TimeIntegration.explicit(
        0, 1, f_max=20, regional=fs.RegionalTimeStepping("local_explicit")
    )
    job = fs.TransientJob(
        "pulse", sim, time=time, source=fs.TimeFunction.ricker(10, delay=0.3)
    )
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time == time
    assert restored.simulation.physics == "coupled_aep_axisym"


@pytest.mark.parametrize("regional", [False, True])
def test_centered_coupled_attenuation_pml_job(tmp_path, regional):
    project = fs.Project(name="layer", path=tmp_path / "layer")
    sim = project.new_simulation(name="wave", physics="coupled", dimension=3)
    sim.model.attenuation = fs.AttenuationConfig(
        "gsls", frequency_min=2, frequency_max=32, reference_frequency=8
    )
    sim.BCs.append(
        fs.BoundaryCondition(
            name="outer", boundaries=["zmax"], conditions=["pml:fixed"]
        )
    )
    time = fs.TimeIntegration.explicit(
        0,
        0.5,
        f_max=32,
        regional=fs.RegionalTimeStepping("local_explicit") if regional else None,
    )
    job = fs.TransientJob(
        "pulse", sim, time=time, source=fs.TimeFunction.ricker(8, delay=0.2)
    )
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time.regional == time.regional
    assert (
        restored.simulation.model.attenuation.to_fs() == sim.model.attenuation.to_fs()
    )
    assert restored.simulation.BCs[0].to_fs()["conditions"] == ["pml:fixed"]


@pytest.mark.parametrize("scheme", ["central_difference", "imex4"])
def test_standalone_biot_pml_workflow(tmp_path, scheme):
    project = fs.Project(name="biot", path=tmp_path / "biot")
    sim = project.new_simulation(name="wave", physics="poroelastic", dimension=2)
    sim.BCs.append(
        fs.BoundaryCondition(
            name="outer", boundaries=["zmax"], conditions=["pml:fixed"]
        )
    )
    time = fs.TimeIntegration.explicit(0, 0.5, f_max=32, scheme=scheme)
    job = fs.TransientJob(
        "pulse", sim, time=time, source=fs.TimeFunction.ricker(8, delay=0.2)
    )
    job.save()
    assert fs.TransientJob.load(job.job_file).time == time


@pytest.mark.parametrize("physics", ["poroelastic_axisym", "coupled_aep_axisym"])
def test_implicit_axisymmetric_biot_with_absorbing_boundary(tmp_path, physics):
    project = fs.Project(name="biot", path=tmp_path / "biot")
    sim = project.new_simulation(name="wave", physics=physics, dimension=2)
    sim += fs.BoundaryCondition(boundaries=["x_min"], conditions="axis")
    sim += fs.BoundaryCondition(
        boundaries=["x_max", "z_max"], conditions="pml:impedance"
    )
    sim.acquisition.add_sources(
        kind="vector",
        coords=fs.Q_([[12, 18]], "m"),
        direction=[0, 1],
        amplitude=fs.Q_(1, "N"),
    )
    sim.acquisition.add_receiver_group(
        "solid",
        fs.ReceiverNode(
            components=[fs.ReceiverComponent(field="velocity", direction=[0, 1])]
        ),
        coords=fs.Q_([[10, 20]], "m"),
    )
    time = fs.TimeIntegration(0, 0.5, 0.001, scheme="radau", f_max=32)
    job = fs.TransientJob(
        "pulse", sim, time=time, source=fs.TimeFunction.ricker(8, delay=0.2)
    )
    job.validate(raise_errors=True)
    job.save()
    assert fs.TransientJob.load(job.job_file).time == time


def _text(h5, name, value):
    h5.create_dataset(name, data=value, dtype=h5py.string_dtype())


def commit(
    job, *, sparse=False, first_step=0, task=None, block=None, layout=None, legacy=False
):
    # legacy=True writes the complex-pair payloads (zero imaginary plane, no /value_kind) of shards
    # from solvers before real time samples.
    root = job._result_path
    shape = ((2,) if sparse else (1, 1, 2)) + ((2,) if legacy else ())
    root.mkdir(parents=True, exist_ok=True)
    prefix = Path() if task is None else Path("modes") / f"mode_{task - 1:06d}"
    (root / prefix).mkdir(parents=True, exist_ok=True)
    meta_name = (prefix / "metadata.h5").as_posix()
    meta = root / meta_name
    with h5py.File(meta, "w") as h5:
        _text(h5, "survey/receiver_groups/_catalog/group_name", ["pressure"])
        _text(h5, "survey/receiver_groups/_catalog/dataset_path", ["/pressure"])
        d = h5.create_dataset("pressure", shape=shape, dtype="f4")
        d.attrs["dims"] = np.array(
            ["trace"] if sparse else ["receiver", "component", "source"],
            dtype=h5py.string_dtype(),
        )
        d.attrs["component"] = np.array(["p"], dtype=h5py.string_dtype())
        d.attrs["units"] = np.array(["Pa"], dtype=h5py.string_dtype())
        if sparse:
            h5["survey/receiver_groups/pressure/traces/trace_id"] = [1, 2]
            h5["survey/receiver_groups/pressure/traces/source_id"] = [1, 1]
            h5["survey/receiver_groups/pressure/traces/receiver_id"] = [1, 2]
            h5["survey/receiver_groups/pressure/traces/component"] = [1, 1]
        else:
            d.attrs["receiver"] = [1, 2]
            d.attrs["source"] = np.array(["shot"], dtype=h5py.string_dtype())
    records = [
        dict(
            id="metadata",
            role="trace_metadata",
            representation="hdf5_metadata",
            schema="fs_trace_metadata_v1",
            path=meta_name,
            retention="durable",
            bytes=meta.stat().st_size,
        )
    ]
    time_payload = job.to_fs()["Time"]
    schedule = fs.TimeOutput.from_fs(
        time_payload.get("trace_output", time_payload["output"])
    )
    steps = [int(s) for s in schedule.steps(job.time) if s >= first_step]
    # block=None writes fs-time-step-1 shards; block=n groups n samples per fs-time-steps-1 shard.
    # layout lists explicit (steps, held) shards instead, e.g. a mixed family.
    groups = (
        [(list(group), bool(held)) for group, held in layout]
        if layout is not None
        else (
            [([s], False) for s in steps]
            if block is None
            else [(steps[i : i + block], True) for i in range(0, len(steps), block)]
        )
    )
    for group, held in groups:
        name = (
            prefix / f"steps_{group[0]:012d}_{group[-1]:012d}.h5"
            if held
            else prefix / f"step_{group[0]:012d}.h5"
        ).as_posix()
        p = root / name
        with h5py.File(p, "w") as h5:
            _text(h5, "sample_axis", "time")
            if not legacy:
                _text(h5, "value_kind", "real")
            _text(h5, "trace_metadata_file", meta_name)
            h5["task_id"] = task or 1
            times = [job.time.start + s * job.time.dt for s in group]
            h5["time_step"] = np.asarray(group, dtype=np.int64) if held else group[0]
            h5["time"] = np.asarray(times) if held else times[0]
            data = np.zeros((len(group),) + shape)
            values = data[..., 0] if legacy else data
            values[...] = np.reshape(group, (-1,) + (1,) * (values.ndim - 1)) * (
                task or 1
            )
            h5["pressure"] = data if held else data[0]
        records.append(
            dict(
                id=f"traces/{group[0]}" + (f"_{group[-1]}" if held else ""),
                role="simulated_traces",
                representation="hdf5_shard",
                schema="fs-time-steps-1" if held else "fs-time-step-1",
                path=name,
                retention="durable",
                bytes=p.stat().st_size,
                dependencies=["metadata"],
            )
        )
    payload = dict(
        schema="fs-operation-result-1",
        operation=dict(name="transient", generation="test"),
        fingerprints=job._artifact_contract_fingerprints(),
        status=dict(state="success", code=0),
        artifacts=records,
    )
    path = job.result_manifest_file
    if task is not None:
        payload.pop("operation")
        payload["schema"] = "fs-task-result-2"
        payload["partition"] = dict(
            task=task, task_count=job.n_tasks, azimuthal_mode=task - 1
        )
        path = job.task_manifest_file(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload


@pytest.mark.parametrize(
    "macro_step,error",
    [(0.05, None), (0.03, "must subdivide"), (0.1, "does not match")],
)
def test_resolved_adaptive_regional_clock_checks_macro_cfl(tmp_path, macro_step, error):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration.explicit(
        0,
        1,
        0.1,
        cfl=0.85,
        regional=fs.RegionalTimeStepping("local_explicit"),
        adapt=fs.WavefieldAdaptivity(),
    )
    job.save()
    payload = commit(job)
    grid = job._result_path / "time-grid.json"
    grid.write_text(
        json.dumps(
            {
                "schema": "fs-transient-time-grid-1",
                "method": "central_difference",
                "start": 0,
                "requested_end": 1,
                "end": 1,
                "steps": 10,
                "cfl": 0.85,
                "stability_bound": 0.07,
                "time_step": 0.1,
                "initial_macro_step": macro_step,
            }
        )
    )
    payload["artifacts"].append(
        dict(
            id="time_grid",
            role="time_grid",
            representation="json",
            schema="fs-transient-time-grid-1",
            path=grid.name,
            retention="durable",
            bytes=grid.stat().st_size,
        )
    )
    job.result_manifest_file.write_text(json.dumps(payload))

    if error is not None:
        with pytest.raises(ValueError, match=error):
            job.result_time()
    else:
        job.time = job.result_time()
        assert job.time.dt == pytest.approx(0.1)
        assert "time.dt" not in {item.path for item in job.check_units()}


@pytest.mark.parametrize("block", [None, 1, 3])
@pytest.mark.parametrize("sparse", [False, True])
def test_native_reader_and_lifecycle(tmp_path, sparse, block):
    job = job_at(
        tmp_path,
        outputs=fs.TraceOutput(),
        output_schedule=fs.TimeOutput(times=[0.2, 0.7]),
    )
    commit(job, sparse=sparse, block=block)
    data = job.traces.open()
    assert data.groups == ("pressure",)
    array = data.read("pressure", steps=[2, 7])
    assert array.dims == (
        ("time", "trace") if sparse else ("time", "source", "component", "receiver")
    )
    np.testing.assert_allclose(array.time, [0.2, 0.7])
    np.testing.assert_array_equal(array.step, [2, 7])
    assert np.all(array.values[0] == 2)
    assert "frequency" not in array.dims
    assert job.results_exist()
    result = _read_task_result(job.job_file, 0)
    assert result.name == "transient" and result.successful
    job.write_run_state()
    assert job.is_run_current()
    assert job.plan_tasks()["pending_indices"] == []
    assert job.plan_tasks(force=True)["pending_indices"] == [0]
    assert job.plan_tasks(force=True, apply=True)["removed_stale_outputs"]
    assert not job.results_exist()


def test_rebuilt_job_reopens_its_completed_result(tmp_path):
    def build(sim, stride=1):
        return fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 1, 0.1),
            source=fs.TimeFunction.ricker(10, delay=0.3),
            outputs=fs.TraceOutput(schedule=fs.TimeOutput(stride=stride)),
        )

    job = job_at(tmp_path)
    job = build(job.simulation)
    job.save()
    commit(job, block=4)

    # A new session rebuilds the same job without saving it.
    project = fs.Project.load(tmp_path / "p")
    rebuilt = build(project.simulations["wave"])
    assert rebuilt._file is None
    assert rebuilt.results_exist()
    assert rebuilt.operation_result().successful
    np.testing.assert_array_equal(
        rebuilt.traces.open().steps, np.arange(0, rebuilt.time.steps + 1)
    )
    # A changed job saves its own inputs and no longer matches the result.
    assert not build(project.simulations["wave"], stride=2).results_exist()


def test_reader_combines_block_shards_in_step_order(tmp_path):
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=1)
    )
    commit(job, block=4)
    data = job.traces.open()
    np.testing.assert_array_equal(data.steps, np.arange(0, job.time.steps + 1))
    array = data.read("pressure", steps=[9, 2, 5, 3])
    np.testing.assert_array_equal(array.step, [9, 2, 5, 3])
    np.testing.assert_array_equal(array.values[:, 0, 0, 0], [9, 2, 5, 3])
    assert job.results_exist()


@pytest.mark.parametrize("sparse", [False, True])
def test_reader_reads_complex_pair_shards_of_older_solvers(tmp_path, sparse):
    # Shards without /value_kind keep a zero imaginary plane; they read as real samples.
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=1)
    )
    commit(
        job,
        sparse=sparse,
        legacy=True,
        layout=[(list(range(6)), True), ([6], False), (list(range(7, 11)), True)],
    )
    array = job.traces.open().read("pressure", steps=[3, 1])
    assert array.dims == (
        ("time", "trace") if sparse else ("time", "source", "component", "receiver")
    )
    assert array.shape == ((2, 2) if sparse else (2, 1, 1, 2))
    np.testing.assert_array_equal(array.values.reshape(2, -1)[:, 0], [3, 1])


def test_reader_combines_mixed_block_and_single_sample_shards(tmp_path):
    # fs-time-steps-1 lets one family mix blocks, single-sample shards and
    # one-sample blocks (the short block written before a checkpoint).
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=1)
    )
    commit(
        job,
        layout=[
            ([0, 1, 2], True),
            ([3], False),
            ([4], True),
            ([5, 6, 7, 8], True),
            ([9], False),
            ([10], False),
        ],
    )
    data = job.traces.open()
    np.testing.assert_array_equal(data.steps, np.arange(job.time.steps + 1))
    np.testing.assert_array_equal(
        data.read("pressure").values[:, 0, 0, 0], np.arange(job.time.steps + 1)
    )
    array = data.read("pressure", steps=[9, 4, 2, 3])
    np.testing.assert_array_equal(array.values[:, 0, 0, 0], [9, 4, 2, 3])
    assert job.results_exist()


def test_reader_rejects_a_step_held_by_a_block_and_a_single_shard(tmp_path):
    # The contract stores each step in exactly one shard of its family.
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=1)
    )
    commit(
        job,
        layout=[([0, 1, 2, 3, 4], True), ([4], False), ([5, 6, 7, 8, 9, 10], True)],
    )
    assert not job.results_exist()
    with pytest.raises(ValueError, match="Duplicate output"):
        job.traces.open()


def test_restarted_block_shards_cover_the_schedule_from_the_checkpoint(tmp_path):
    import shutil

    job = job_at(tmp_path, scheme="newmark", outputs=fs.TraceOutput())
    path = tmp_path / "checkpoint"
    path.mkdir()
    with h5py.File(path / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 2, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0.25, 0.5]
    resumed = job.with_restart(path, name="resume")
    resumed.save()
    commit(resumed, first_step=5, block=4)
    resumed.write_run_state()
    assert resumed.is_run_current()
    data = resumed.traces.open()
    np.testing.assert_array_equal(data.steps, range(5, 11))
    np.testing.assert_array_equal(
        data.read("pressure").values[:, 0, 0, 0], range(5, 11)
    )
    # A block reaching back before the checkpoint step is not this run's output.
    commit(resumed, layout=[([4, 5, 6, 7], True), ([8, 9, 10], True)])
    assert not resumed.results_exist()
    with pytest.raises(ValueError, match="does not cover"):
        resumed.traces.open()
    # Without the checkpoint copy the committed blocks still define the series.
    commit(resumed, first_step=5, block=4)
    shutil.rmtree(path)
    np.testing.assert_array_equal(resumed.traces.open().steps, range(5, 11))


@pytest.mark.parametrize("corruption", ["missing", "truncated", "unlisted", "short"])
def test_reader_rejects_missing_or_truncated_blocks(tmp_path, corruption):
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=1)
    )
    payload = commit(job, block=4)
    path = job._result_path / "steps_000000000004_000000000007.h5"
    (record,) = [a for a in payload["artifacts"] if a["path"] == path.name]
    if corruption == "missing":
        path.unlink()
    elif corruption == "truncated":
        with open(path, "r+b") as stream:
            stream.truncate(path.stat().st_size // 2)
    elif corruption == "unlisted":
        payload["artifacts"].remove(record)
    else:
        # The block lost its last sample but kept its name and committed size.
        with h5py.File(path, "a") as h5:
            for key in ("time_step", "time", "pressure"):
                kept = h5[key][:-1]
                del h5[key]
                h5[key] = kept
        record["bytes"] = path.stat().st_size
    job.result_manifest_file.write_text(json.dumps(payload))
    assert not job.results_exist()
    with pytest.raises(
        ValueError, match="Missing or truncated|does not cover|filename"
    ):
        job.traces.open()


def test_trace_only_output_knobs_belong_on_the_trace_schedule(tmp_path):
    # The solver configures traces from trace_output alone once it is given.
    for name, knobs in (
        ("shard", {"shard_samples": 16}),
        ("rate", {"rate_operator": False}),
    ):
        with pytest.raises(ValueError, match="set them on trace_schedule"):
            job_at(
                tmp_path / name,
                output_schedule=legacy_time_output(stride=2, **knobs),
                trace_schedule=fs.TimeOutput(stride=1),
            )
    job = job_at(
        tmp_path / "trace",
        outputs=fs.TraceOutput(),
        output_schedule=fs.TimeOutput(stride=2),
        trace_schedule=legacy_time_output(
            stride=1, shard_samples=16, rate_operator=False
        ),
    )
    payload = job.to_fs()["Time"]
    assert payload["trace_output"]["shard_samples"] == 16
    assert payload["trace_output"]["rate_operator"] is False
    assert "shard_samples" not in payload["output"]
    # Without a trace schedule the output schedule also drives the traces.
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.trace_schedule = None
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.output_schedule = legacy_time_output(stride=2, shard_samples=16)
    job.validate_outputs()
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.trace_schedule = fs.TimeOutput(stride=1)
    with pytest.raises(ValueError, match="shard_samples would be ignored"):
        job.validate_outputs()


def test_time_output_shard_samples_roundtrip():
    held = legacy_time_output(stride=2, shard_samples=32)
    assert held.to_fs()["shard_samples"] == 32
    assert fs.TimeOutput.from_fs(held.to_fs()) == held
    assert "shard_samples" not in fs.TimeOutput(stride=2).to_fs()
    with pytest.raises(ValueError):
        legacy_time_output(shard_samples=0)
    host = legacy_time_output(stride=1, rate_operator=False)
    assert host.to_fs()["rate_operator"] is False
    assert fs.TimeOutput.from_fs(host.to_fs()) == host


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "schedule",
        "axis",
        "time",
        "metadata",
        "complex",
        "rank",
        "fingerprint",
        "failed",
    ],
)
def test_reader_rejects_invalid_committed_outputs(tmp_path, corruption):
    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=5)
    )
    payload = commit(job, legacy=corruption == "complex")
    path = job._result_path / "step_000000000005.h5"
    if corruption == "missing":
        path.unlink()
    elif corruption == "schedule":
        payload["artifacts"].pop(2)
    elif corruption == "fingerprint":
        payload["fingerprints"]["job"] = "0" * 64
    elif corruption == "failed":
        payload["status"] = {"state": "failed", "code": 1}
    else:
        with h5py.File(path, "a") as h5:
            if corruption == "axis":
                del h5["sample_axis"]
                _text(h5, "sample_axis", "freq")
            elif corruption == "time":
                h5["time"][...] = 0.51
            elif corruption == "metadata":
                del h5["trace_metadata_file"]
                _text(h5, "trace_metadata_file", "../other.h5")
            elif corruption == "complex":
                h5["pressure"][..., 1] = 1
            elif corruption == "rank":
                kept = h5["pressure"][()]
                del h5["pressure"]
                h5["pressure"] = np.stack([kept, kept], axis=-1)
        payload["artifacts"][2]["bytes"] = path.stat().st_size
    job.result_manifest_file.write_text(json.dumps(payload))
    if corruption in ("complex", "rank"):
        with pytest.raises(ValueError):
            job.traces.open().read("pressure")
    else:
        assert not job.results_exist()
        with pytest.raises((ValueError, OSError)):
            job.traces.open()


def test_restart_checks_interval_and_fingerprints_content(tmp_path):
    job = job_at(tmp_path, scheme="newmark")
    path = tmp_path / "checkpoint"
    path.mkdir()
    with h5py.File(path / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 2, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0.25, 0.5]
    resumed = job.with_restart(path, name="resume")
    resumed.save()
    assert resumed.restart_step() == 5
    first = resumed.fingerprint()
    (path / "state.bin").write_bytes(b"changed")
    assert resumed.fingerprint() != first
    resumed.time = fs.TimeIntegration(0, 2, 0.1, scheme="newmark")
    with pytest.raises(ValueError, match="Restart interval"):
        resumed.restart_step()


def test_export_matches_adopted_time_contract(tmp_path):
    from pathlib import Path

    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    root = Path(__file__).parent / "contracts/sauce-time-domain-1/contracts"
    registry = Registry()
    for file in root.rglob("*.json"):
        payload = json.loads(file.read_text())
        registry = registry.with_resource(
            payload["$id"], Resource.from_contents(payload)
        )
    schema = json.loads((root / "inputs/fs-time-domain-1/schema.json").read_text())
    validator = Draft202012Validator(schema, registry=registry)
    job = job_at(tmp_path, output_schedule=fs.TimeOutput(times=[0.2, 0.7]))
    validator.validate(job.to_fs()["Time"])
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.output_schedule = fs.TimeOutput(interval=0.2)
    validator.validate(job.to_fs()["Time"])
    # Receiver-trace knobs on the output schedule, then on a separate trace one.
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.output_schedule = legacy_time_output(
            interval=0.2, shard_samples=8, rate_operator=False
        )
    validator.validate(job.to_fs()["Time"])
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.output_schedule = fs.TimeOutput(interval=0.2)
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.trace_schedule = legacy_time_output(
            stride=1, shard_samples=1, rate_operator=True
        )
    validator.validate(job.to_fs()["Time"])


def test_preflight_allows_coupled_displacement_and_native_velocity(tmp_path):
    job = job_at(tmp_path)
    job.simulation.physics = "coupled"
    job += fs.WavefieldOutput(
        name="u",
        field="displacement",
        grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[3, 3]),
    )
    report = job.validate()
    assert not any(
        e.code in {"discretization.incompatible", "field.unsupported"}
        for e in report.errors
    )
    job += fs.WavefieldOutput(
        name="v",
        field="velocity",
        grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[3, 3]),
    )
    job.validate_outputs()
    # Site preflight must agree with the job: Sauce samples native velocity.
    assert not any(e.code == "field.unsupported" for e in job.validate().errors)


def test_remote_restart_stages_complete_directory(tmp_path):
    job = job_at(tmp_path, scheme="newmark")
    cp = tmp_path / "checkpoint"
    cp.mkdir()
    with h5py.File(cp / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 2, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0.25, 0.5]
    (cp / "pml-sidecar.h5").write_bytes(b"sidecar")
    job = job.with_restart(cp, name="restart")
    job.save()
    pairs = job.remote_input_files("/remote/project")
    assert {p.name for p, q in pairs if p.parent == cp} == {
        "newmark_manifest_R00000.h5",
        "pml-sidecar.h5",
    }
    source = job._saved_layout()
    target = source.with_project("/remote/project")
    payload = job._payload_for_layout(job.to_fs(), source=source, target=target)
    assert payload["Time"]["restart"]["path"] == str(
        target.job_dir / "inputs/transient_restart"
    )


def test_run_result_traces_open_transient_samples(tmp_path):
    from frequensolve.orchestrator.sites.base import JobStatus, RunResult
    from frequensolve.orchestrator.sites.local.site import LocalSite

    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=5)
    )
    commit(job)
    result = RunResult(job=job, status=JobStatus(state="completed", return_code=0))
    assert result.traces().read("pressure").sizes["time"] == 3
    site = LocalSite.__new__(LocalSite)
    assert site.fetch_traces(job).read("pressure").sizes["time"] == 3


def test_relocated_result_reader(tmp_path):
    import shutil

    job = job_at(
        tmp_path, outputs=fs.TraceOutput(), output_schedule=fs.TimeOutput(stride=5)
    )
    commit(job)
    target = tmp_path / "relocated"
    shutil.copytree(
        job._result_path, job._saved_layout().with_project(target).result_dir
    )
    data = job.traces.open(project_path=target)
    assert data.groups == ("pressure",)
    assert data.read("pressure").sizes["time"] == 3


def test_run_metadata_lists_transient_operation_artifacts(tmp_path):
    job = job_at(tmp_path, outputs=fs.TraceOutput())
    assert job.run_metadata.output_files() == []
    payload = commit(job)
    root = job._result_path
    paraview = []
    for name in ("ParaView/ps.pvd", "ParaView/ps_00000.vtu", "ParaView/ps_00001.vtu"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("vtk")
        paraview.append(
            dict(
                id=name,
                role="visualization",
                representation=name.rsplit(".", 1)[-1],
                schema="vtk-1",
                path=name,
                retention="durable",
                bytes=3,
            )
        )
    payload["artifacts"] += paraview
    job.result_manifest_file.write_text(json.dumps(payload))

    for metadata in (job.run_metadata, fs.BaseJob.load(job.job_file).run_metadata):
        assert metadata.operation_status == {"transient": "success"}
        assert metadata.output_files(base="ps", suffix=".pvd", existing=True) == [
            root / "ParaView/ps.pvd"
        ]
        assert len(metadata.output_files(base="ps", suffix=".vtu")) == 2
        assert (
            len(metadata.output_files(kind="simulated_traces"))
            == len(payload["artifacts"]) - len(paraview) - 1
        )


def test_equal_schedules_give_identical_time_labels(tmp_path):
    readings = []
    for name, dt in (("coarse", 0.1), ("fine", 0.02)):
        job = job_at(
            tmp_path / name,
            outputs=fs.TraceOutput(),
            output_schedule=fs.TimeOutput(interval=0.3),
        )
        job.time = job.time.with_dt(dt)
        job.save()
        commit(job)
        readings.append(job.traces.open().read("pressure"))
    coarse, fine = readings
    # 3 * 0.1 and 15 * 0.02 differ by an ulp; the labels come from the schedule.
    np.testing.assert_array_equal(coarse["time"].values, fine["time"].values)
    # The legacy schedule also writes the first and last steps.
    np.testing.assert_allclose(coarse["time"].values, [0.0, 0.3, 0.6, 0.9, 1.0])
    assert coarse["time"].attrs["units"] == "s"
    assert coarse.attrs["units"] == "Pa"
    assert (fine - coarse).sizes["time"] == coarse.sizes["time"]


def test_pending_run_state_does_not_report_failure(tmp_path):
    job = job_at(tmp_path)
    job.write_run_state("submitted")
    state = job.run_state()
    assert state["status"] == "submitted"
    assert state["task_summary"]["failed"] == 0
    assert state["tasks"][0]["status"] == "not_run"


def test_slurm_transient_catalog_requires_only_operation_metadata(tmp_path):
    from types import SimpleNamespace

    from frequensolve.orchestrator.sites.hpc.site import SlurmSite

    job = job_at(tmp_path, output_schedule=fs.TimeOutput(stride=5))
    payload = commit(job)
    job.staged_artifact_fingerprints = lambda name: payload["fingerprints"]
    site = SlurmSite.__new__(SlurmSite)
    site._remote_result_dir = lambda job: "/remote/results"
    calls = []

    def get_files(remote, stage, paths, **kwargs):
        calls.extend(paths)
        for path in paths:
            if path == "_fs_run/operations/transient/result.json":
                target = stage / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(payload))

    site._transfer = SimpleNamespace(get_files=get_files)
    catalog = site.fetch_artifact_catalog(job)
    assert catalog.operations["transient"].successful
    assert calls == ["_fs_run/operations/transient/result.json"]


def test_displacement_receiver_requires_direction(tmp_path):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic"
    job.simulation.acquisition.add_receiver_group(
        "u",
        fs.ReceiverNode(
            name="sensor",
            components=[fs.ReceiverComponent(name="u", field="displacement")],
        ),
        coords=[[0.5, 0.5]],
    )
    with pytest.raises(ValueError, match="measurement direction"):
        job.validate_outputs()


def test_failed_trajectory_reports_failure_reason(tmp_path):
    job = job_at(tmp_path)
    job.write_run_state(
        "failed",
        tasks=[
            {
                "task_id": 0,
                "status": "error",
                "error": "Newmark solve failed",
                "duration_seconds": 1.2,
            }
        ],
    )
    failed = job.failed_tasks()
    assert len(failed) == 1 and failed[0]["frequency"] is None
    assert failed[0]["reason"] == "Newmark solve failed"
    assert failed[0]["duration_seconds"] == 1.2


@pytest.mark.parametrize("format", ["vtu", "xdmf"])
def test_transient_paraview_roundtrip(tmp_path, format):
    job = job_at(tmp_path)
    job += fs.VtkOutput(name="pressure", fields=["pressure"], format=format)
    job.save()
    restored = fs.TransientJob.from_fs(job.to_fs())
    assert restored.outputs.vtk[0].to_fs() == job.outputs.vtk[0].to_fs()
    report = job.validate()
    assert not any(i.code == "outputs.vtk.frequency_count" for i in report.errors)


@pytest.mark.parametrize(
    "output,message",
    [
        (fs.VtkOutput(), "explicit fields"),
        (fs.VtkOutput(fields=["pressure"], parts=["im"]), "real"),
        (fs.VtkOutput(fields=["pressure"], post_process=True), "post_process"),
        (fs.VtkOutput(fields=["pressure"], execute_on="special"), "TimeOutput"),
        (fs.VtkOutput(fields=["pressure"], format="vtr"), "VTU and XDMF"),
    ],
)
def test_transient_paraview_preflight(tmp_path, output, message):
    job = job_at(tmp_path)
    with pytest.raises(ValueError, match=message):
        job += output
        job.validate_outputs()


@pytest.mark.parametrize("field", ["velocity", "displacement"])
def test_transient_helmholtz_outputs(tmp_path, field):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic"
    job.simulation.extra["helmholtz_projection"] = {
        "enabled": True,
        "field": field,
        "parts": ["p", "s"],
    }
    job += fs.VtkOutput(fields=[field, f"p_{field}", f"s_{field}"])
    job.validate_outputs()
    assert not any(i.code == "field.unsupported" for i in job.validate().errors)
    job.outputs.vtk = [
        fs.VtkOutput(fields=["pressure", "displacement", "strain_zz", f"p_{field}"])
    ]
    job.validate_outputs()
    other = "displacement" if field == "velocity" else "velocity"
    job.outputs.vtk = [fs.VtkOutput(fields=[f"p_{other}"])]
    with pytest.raises(ValueError, match="must match"):
        job.validate_outputs()


@pytest.mark.parametrize(
    "physics",
    [
        "acoustic",
        "elastic",
        "coupled",
        "acoustic_axisym",
        "elastic_axisym",
        "coupled_axisym",
    ],
)
@pytest.mark.parametrize("output_kind", ["vtk", "wavefield", "receiver"])
def test_transient_velocity_projection_is_automatic(tmp_path, physics, output_kind):
    job = job_at(tmp_path)
    job.simulation.physics = physics
    job.simulation.axisymmetric = physics.endswith("_axisym")
    if output_kind == "vtk":
        job += fs.VtkOutput(fields=["velocity", "p_velocity", "s_velocity"])
    elif output_kind == "wavefield":
        job += fs.WavefieldOutput(
            name="p",
            field="p_velocity_x",
            grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[3, 3]),
        )
    else:
        job.simulation.acquisition.add_sources(
            kind="vector" if physics.startswith("elastic") else "scalar",
            coords=[[0.5, 0.5]],
        )
        job.simulation.acquisition.add_receiver_group(
            "s",
            fs.ReceiverNode(
                components=[
                    fs.ReceiverComponent(name="s", field="s_velocity", direction=[1, 0])
                ]
            ),
            coords=[[0.5, 0.5]],
        )
    job.validate_outputs()
    assert not any(
        i.code in {"field.unsupported", "job.config.invalid"}
        for i in job.validate().errors
    )
    job.save()
    # The default selects the physical quantity; Sauce enables only requested
    # parts and schedules solves. Native-only jobs keep projection disabled.
    assert job.effective_simulation.to_fs()["helmholtz_projection"] == {
        "field": "velocity"
    }
    restored = fs.TransientJob.from_fs(job.to_fs())
    restored.validate_outputs()
    assert restored.effective_simulation.extra["helmholtz_projection"] == {
        "field": "velocity"
    }


def test_transient_native_velocity_does_not_enable_projection(tmp_path):
    job = job_at(tmp_path, outputs=fs.VtkOutput(fields=["velocity"]))
    assert job.effective_simulation.to_fs()["helmholtz_projection"] == {
        "field": "velocity"
    }


@pytest.mark.parametrize(
    "config,message",
    [
        ({"enabled": True, "field": "velocity"}, "parts must select"),
        ({"enabled": True, "part": "p"}, "preserve the native"),
        ({"enabled": True, "field": "acceleration", "parts": ["p"]}, "field must"),
        ({"parts": ["p", "p"]}, "parts must select"),
    ],
)
def test_transient_helmholtz_configuration(tmp_path, config, message):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic"
    job.simulation.extra["helmholtz_projection"] = config
    with pytest.raises(ValueError, match=message):
        job.validate_outputs()


@pytest.mark.parametrize("physics", ["acoustic", "elastic", "coupled"])
def test_axisymmetric_transient_velocity_configuration(tmp_path, physics):
    job = job_at(tmp_path)
    job.simulation.physics = physics + "_axisym"
    job.simulation.axisymmetric = True
    job.simulation.extra["helmholtz_projection"] = {
        "field": "velocity",
        "parts": ["p", "s"],
        "s_projection": "complement",
    }
    job.outputs.vtk = [fs.VtkOutput(fields=["velocity", "p_velocity", "s_velocity"])]
    job.validate_outputs()
    assert not any(i.code == "field.unsupported" for i in job.validate().errors)
    job.simulation.extra["helmholtz_projection"]["s_projection"] = "solenoidal"
    with pytest.raises(ValueError, match="complement"):
        job.validate_outputs()


def test_cased_borehole_transient_example(tmp_path):
    import runpy

    example = Path(__file__).parent / "fixtures/axisymmetric_transient_borehole.py"
    job = runpy.run_path(str(example))["create_job"](tmp_path / "borehole")
    assert not job.validate().errors
    model = job.simulation.model.to_fs()
    assert job.simulation.physics == "coupled_axisym"
    assert "f0" not in job.simulation.to_fs()
    assert len(model["boreholes"][0]["layers"]) == 2
    assert {domain.get("physics") for domain in model["subdomains"]} >= {
        "acoustic",
        "elastic",
    }
    job.save()
    restored = fs.TransientJob.from_fs(json.loads(job.job_file.read_text()))
    np.testing.assert_array_equal(
        fs.TimeOutput.from_fs(restored.to_fs()["Time"]["output"]).steps(restored.time),
        fs.TimeOutput.from_fs(job.to_fs()["Time"]["output"]).steps(job.time),
    )


def test_acoustic_native_velocity_passes_preflight(tmp_path):
    job = job_at(tmp_path)
    job += fs.WavefieldOutput(
        name="v",
        field="velocity",
        grid=fs.CartesianGrid(x0=[0, 0], x1=[1, 1], n=[3, 3]),
    )
    job.validate_outputs()
    assert not any(e.code == "field.unsupported" for e in job.validate().errors)


def test_unsupported_transient_field_names_the_request(tmp_path):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic"
    job.simulation.extra["helmholtz_projection"] = {
        "enabled": True,
        "field": "displacement",
        "parts": ["p", "s"],
    }
    job.outputs.vtk = [fs.VtkOutput(fields=["pressure"])]
    messages = [
        e.message for e in job.validate().errors if e.code == "field.unsupported"
    ]
    assert messages and all("'pressure'" in message for message in messages)


def test_volume_injection_reports_the_initial_derivative(tmp_path):
    job = job_at(tmp_path)
    job.simulation.acquisition.add_sources(kind="volume_injection", coords=[[0.5, 0.5]])
    # The Ricker value passes the quiet-start check at this delay, but its slope fails.
    job.source = fs.TimeFunction.ricker(10, delay=115 * fs.ureg.ms)
    with pytest.raises(ValueError, match=r"volume_injection.*first derivative"):
        job.validate_outputs()

    job.source = fs.TimeFunction.ricker(10, delay=200 * fs.ureg.ms)
    job.validate_outputs()


def test_elastic_moment_sources_accept_step_functions(tmp_path):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic_axisym"
    job.simulation.axisymmetric = True
    job.simulation.acquisition.add_sources(kind="monopole", coords=[[0.5, 0.5]])
    job.source = fs.TimeFunction.step(delay=0.5)
    job.validate_outputs()
    job.simulation.physics = "acoustic_axisym"
    with pytest.raises(ValueError, match="smooth time functions"):
        job.validate_outputs()


def test_receiver_names_do_not_trip_harmonic_field_checks(tmp_path):
    job = job_at(tmp_path)
    job.simulation.acquisition.add_receiver_group(
        "array",
        fs.ReceiverNode(
            name="low_frequency_array",
            components=[
                fs.ReceiverComponent(name="acceleration_proxy", field="pressure")
            ],
        ),
        coords=[[0.5, 0.5]],
    )
    job.validate_outputs()
    job.simulation.acquisition.add_receiver_group(
        "accelerometer",
        fs.ReceiverNode(
            name="sensor",
            components=[fs.ReceiverComponent(name="a", field="acceleration")],
        ),
        coords=[[0.5, 0.5]],
    )
    with pytest.raises(ValueError, match="primary or constitutive"):
        job.validate_outputs()


def test_restarted_results_stay_readable_after_checkpoint_removal(tmp_path):
    import shutil

    job = job_at(tmp_path, scheme="newmark", outputs=fs.TraceOutput())
    path = tmp_path / "checkpoint"
    path.mkdir()
    with h5py.File(path / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 2, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0.25, 0.5]
    resumed = job.with_restart(path, name="resume")
    resumed.save()
    commit(resumed, first_step=5)
    resumed.write_run_state()
    assert resumed.is_run_current()

    shutil.rmtree(path)
    for current in (resumed, fs.BaseJob.load(resumed.job_file)):
        assert current.is_run_current()
        np.testing.assert_array_equal(current.traces.open().steps, range(5, 11))
    # Saving again keeps the recorded restart identity.
    resumed.save()
    assert resumed.is_run_current()


@pytest.mark.parametrize("value", [0, False, "off", "0"])
def test_slurm_transient_accepts_every_spelling_of_zero_tolerance(
    monkeypatch, tmp_path, value
):
    from types import SimpleNamespace

    from tests.test_site_gpu_partitions import _site

    class Submitted(Exception):
        pass

    def stop(**kwargs):
        raise Submitted

    site = _site(monkeypatch, tmp_path)
    monkeypatch.setattr(site, "check_solver_compatibility", stop)
    job = SimpleNamespace(workflow="transient")
    with pytest.raises(Submitted):
        site.run(job, tolerate_failures=value)
    with pytest.raises(ValueError, match="tolerate_failures=0"):
        site.run(job, tolerate_failures=1)


@pytest.mark.parametrize(
    "output",
    [
        fs.VtkOutput(fields=["pressure"], properties=["Vp"]),
        fs.VtkOutput(properties=["Vp", "Rho"], execute_on="initial"),
        fs.VtkOutput(items=[{"kind": "info", "info": "order"}]),
    ],
)
def test_transient_material_output_roundtrip(tmp_path, output):
    job = job_at(tmp_path)
    job += output
    job.validate_outputs()
    job.save()
    restored = fs.TransientJob.from_fs(job.to_fs())
    assert restored.outputs.vtk[0].to_fs() == output.to_fs()


def test_displacement_projection_rejects_native_velocity(tmp_path):
    job = job_at(tmp_path)
    job.simulation.physics = "elastic"
    job.simulation.extra["helmholtz_projection"] = {
        "enabled": True,
        "field": "displacement",
        "parts": ["p", "s"],
    }
    job.outputs.vtk = [fs.VtkOutput(fields=["velocity"])]
    with pytest.raises(ValueError, match="require velocity"):
        job.validate_outputs()


def test_independent_trace_schedule(tmp_path):
    job = job_at(
        tmp_path,
        outputs=fs.TraceOutput(),
        output_schedule=fs.TimeOutput(interval=0.5),
        trace_schedule=legacy_time_output(interval=0.2, write_initial=False),
    )
    restored = fs.BaseJob.load(job.job_file)
    assert restored.to_fs() == job.to_fs()
    with pytest.warns(DeprecationWarning, match="TransientJob.*output_schedule"):
        np.testing.assert_array_equal(
            restored.output_schedule.steps(job.time), [0, 5, 10]
        )
    commit(job)
    traces = restored.traces.open()
    np.testing.assert_array_equal(traces.steps, [2, 4, 6, 8, 10])
    np.testing.assert_allclose(traces.times, [0.2, 0.4, 0.6, 0.8, 1])
    before = job.task_fingerprint(1)
    with pytest.warns(DeprecationWarning, match="TransientJob scheduling arguments"):
        job.trace_schedule = fs.TimeOutput(stride=1)
    assert job.task_fingerprint(1) != before
    with pytest.raises(ValueError, match="saved job inputs"):
        job.traces.open()


def test_trace_schedule_requires_aligned_time(tmp_path):
    with pytest.raises(ValueError, match="align"):
        job_at(tmp_path, trace_schedule=fs.TimeOutput(interval=0.15))


@pytest.mark.parametrize(
    "scheme,order,selection",
    [
        ("gauss", 4, {"dt": 0.1}),
        ("gauss", 4, {"dt": 0.1, "f_0": 0.8}),
        ("gauss", 4, {"f_max": 4, "period_error": 0.001}),
        ("gauss", 4, {"f_max": 4, "window_error": fs.Q_(3, "degree")}),
        ("radau", 5, {"f_max": 4, "period_error": 0.001}),
        ("gauss", 6, {"dt": 0.1, "fit_band": (0.5, 4)}),
        ("radau", 7, {"dt": 0.1, "f_0": 2}),
        ("radau", 7, {"dt": 0.1}),
        ("gauss", 8, {"f_max": 4, "window_error": 0.01}),
    ],
)
def test_collocation_job_save_load_and_solver_contract(
    tmp_path, scheme, order, selection
):
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, scheme=scheme, order=order, **selection)
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.to_fs() == job.to_fs()
    payload = restored.to_fs()["Time"]
    assert payload["method"] == f"{scheme}{order}"
    assert "newmark" not in payload and "window_error" not in payload
    path = (
        Path(__file__).parent
        / "contracts/sauce-time-domain-1/contracts/inputs/fs-time-domain-1/schema.json"
    )
    registry = Registry()
    for file in path.parents[2].rglob("*.json"):
        schema = json.loads(file.read_text())
        registry = registry.with_resource(schema["$id"], Resource.from_contents(schema))
    Draft202012Validator(json.loads(path.read_text()), registry=registry).validate(
        payload
    )
    fingerprint = restored.task_fingerprint(1)
    restored.time = fs.TimeIntegration(0, 1, restored.time.dt, order=2)
    assert restored.task_fingerprint(1) != fingerprint


@pytest.mark.parametrize(
    "order,method_id,other_order", [(5, 7, 7), (6, 8, 8), (7, 6, 5), (8, 5, 6)]
)
def test_higher_order_pml_checkpoint_requires_exact_method(
    tmp_path, order, method_id, other_order
):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, 0.1, order=order)
    job.simulation += fs.BoundaryCondition(
        boundaries=["x_min"], conditions="pml:impedance"
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    with h5py.File(checkpoint / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, method_id, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0, 0]
    resumed = job.with_restart(checkpoint, name="resume")
    resumed.save()
    assert fs.BaseJob.load(resumed.job_file).restart_step() == 5
    resumed.time = job.time.replace(order=other_order)
    with pytest.raises(ValueError, match="restart manifest"):
        resumed.restart_step()
    job.simulation.model.attenuation_model = "gsls"
    job.simulation.model._attenuation_extra = {"frequency_min": 1, "frequency_max": 10}
    job.validate_outputs()
    assert job.to_fs()["Time"]["method"] == ("radau" if order % 2 else "gauss") + str(
        order
    )


@pytest.mark.parametrize("order,method_id", [(6, 8), (7, 6)])
def test_fitted_checkpoint_validates_both_band_edges(tmp_path, order, method_id):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, 0.1, order=order, fit_band=(1, 3))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    with h5py.File(checkpoint / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, method_id, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0, 0]
        h5["theta_0"] = 2 * np.pi * 0.1 * 3
        h5["theta_min"] = 2 * np.pi * 0.1
    resumed = job.with_restart(checkpoint, name="resume")
    assert resumed.restart_step() == 5
    resumed.time = job.time.replace(fit_band=(2, 3))
    with pytest.raises(ValueError, match="lower fitting angle"):
        resumed.restart_step()


@pytest.mark.parametrize("owner", ["job", "acquisition"])
def test_higher_order_requires_stationary_sources(tmp_path, owner):
    job = job_at(tmp_path)
    job.time = job.time.replace(order=5)
    motion = fs.SourceMotion([0, 1], [[0, 0], [1, 0]])
    if owner == "job":
        job.source_motion = motion
    else:
        job.simulation.acquisition.source_geometry = fs.SourceGeometry(
            kind="pressure_monopole", sources=[fs.PointSource([0, 0], motion=motion)]
        )
    with pytest.raises(ValueError, match="stationary sources"):
        job.save()


def test_higher_order_poroelastic_pml(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="biot", physics="poroelastic", dimension=2)
    sim += fs.BoundaryCondition(boundaries=["x_min"], conditions="pml:impedance")
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(-0.5, 1, 0.1, order=6, f_max=4),
        source=fs.TimeFunction.ricker(2, delay=0.5),
    )
    job.save()
    assert job.to_fs()["Time"]["method"] == "gauss6"


def test_gauss_restart_checks_method_and_interval(tmp_path):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, 0.1, scheme="gauss")
    checkpoint = tmp_path / "gauss_checkpoint"
    checkpoint.mkdir()
    with h5py.File(checkpoint / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 3, 5]
        h5["scheme"] = [0.5, 0, 1, 0.1, 0, 0]
    resumed = job.with_restart(checkpoint, name="gauss-resume")
    resumed.save()
    assert fs.BaseJob.load(resumed.job_file).restart_step() == 5
    resumed.time = fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=0.8)
    with pytest.raises(ValueError, match="theta_0"):
        resumed.restart_step()
    with h5py.File(checkpoint / "newmark_manifest_R00000.h5", "a") as h5:
        h5["theta_0"] = 2 * np.pi * 0.8 * 0.1
    assert resumed.restart_step() == 5
    resumed.time = fs.TimeIntegration(0, 2, 0.1, scheme="gauss", f_0=0.8)
    with pytest.raises(ValueError, match="Restart interval"):
        resumed.restart_step()
    resumed.time = fs.TimeIntegration(0, 1, 0.1, order=2)
    with pytest.raises(ValueError, match="restart manifest"):
        resumed.restart_step()


@pytest.mark.parametrize("f_0", [0, 2])
def test_gauss_accepts_pml_and_gsls_but_custom_newmark_remains_restricted(
    tmp_path, f_0
):
    job = job_at(tmp_path)
    job.simulation += fs.BoundaryCondition(
        boundaries=["x_min"], conditions="pml:impedance"
    )
    job.time = fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=f_0)
    job.validate_outputs()
    job.simulation.model.attenuation_model = "gsls"
    job.simulation.model._attenuation_extra = {"frequency_min": 1, "frequency_max": 10}
    job.validate_outputs()
    job.time = fs.TimeIntegration(0, 1, 0.1, scheme="newmark", beta=0.3)
    with pytest.raises(ValueError, match="gsls"):
        job.validate_outputs()
    job.simulation.model.attenuation_model = "none"
    job.simulation.model._attenuation_extra = {}
    with pytest.raises(ValueError, match="PML"):
        job.validate_outputs()


def test_axisymmetric_coupled_radau7_preserves_gsls_on_reload(tmp_path):
    project = fs.Project(name="borehole", path=tmp_path / "borehole")
    sim = project.new_simulation("well", physics="coupled_axisym", dimension=2)
    sim.model.attenuation = fs.AttenuationConfig(
        "gsls", frequency_min=15, frequency_max=60, reference_frequency=30
    )
    sim += fs.BoundaryCondition(
        boundaries=["x_max", "z_max"], conditions="pml:impedance"
    )
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(-0.1, 0.1, dt=0.002, f_max=60, scheme="radau", order=7),
        source=fs.TimeFunction.ricker(30, delay=0.0),
    )
    job.save()
    restored = fs.TransientJob.load(job.job_file)
    assert restored.time.method_name == "radau7"
    assert restored.simulation.physics == "coupled_axisym"
    assert (
        restored.simulation.model.attenuation.to_fs() == sim.model.attenuation.to_fs()
    )


def test_transient_configures_unset_defaults_and_preserves_explicit_choices(tmp_path):
    project = fs.Project(name="defaults", path=tmp_path / "defaults")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.discretization = fs.Discretization(geometry_tolerance=1e-5)
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(0, 1, 0.01, f_max=20),
        source=fs.TimeFunction.ricker(10, delay=0.3),
    )
    assert job.simulation is sim
    assert sim.discretization.to_fs() == {"geometry_tolerance": 1e-5}
    effective = job.effective_simulation
    assert effective.discretization.to_fs() == {
        "geometry_tolerance": 1e-5,
        "method": "Galerkin",
    }
    assert sim.model.attenuation_model is None
    assert sim.mesh.adapt is None
    baseline = sim.mesh.to_fs()["adapt"]
    assert sim.mesh.adapt is None
    for current in (effective, job.effective_simulation):
        assert current.mesh.adapt.order == baseline["order"]
        assert current.mesh.adapt.elems_per_wave == baseline["elems_per_wave"]
        assert current.mesh.adapt.f_adapt == 20
    assert sim.mesh.adapt is None
    assert effective.model.attenuation_model == "none"
    job.save()
    assert fs.BaseJob.load(job.job_file).to_fs() == job.to_fs()
    sim.mesh.set_adapt(elems_per_wave=3, order=4, f_adapt=fs.Q_(0.03, "kHz"))
    sim.solver.tolerance = 2e-4
    fs.TransientJob("second", sim, time=job.time, source=job.source)
    assert (sim.mesh.adapt.f_adapt, sim.mesh.adapt.order, sim.solver.tolerance) == (
        fs.Q_(0.03, "kHz"),
        4,
        2e-4,
    )
    sim.discretization = fs.Discretization(method="DPG")
    with pytest.raises(ValueError, match="default discretization"):
        fs.TransientJob("invalid", sim, time=job.time, source=job.source)


def test_transient_defaults_do_not_guess_source_bandwidth(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    with pytest.raises(ValueError, match="bandwidth"):
        fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 1, 0.01),
            source=fs.TimeFunction.ricker(10, delay=0.3),
        )


def test_radau_job_persistence_memories_and_restart_identity(tmp_path):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, 0.01, scheme="radau")
    job.simulation += fs.BoundaryCondition(
        boundaries=["x_min"], conditions="pml:impedance"
    )
    job.simulation.model.attenuation_model = "gsls"
    job.simulation.model._attenuation_extra = {"frequency_min": 1, "frequency_max": 10}
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.to_fs()["Time"]["method"] == "radau3"
    checkpoint = tmp_path / "radau-checkpoint"
    checkpoint.mkdir()
    with h5py.File(checkpoint / "newmark_manifest_R00000.h5", "w") as h5:
        h5["layout"] = [2, 0, 4, 50]
        h5["scheme"] = [0.5, 0, 1, 0.01, 0, 0]
    resumed = job.with_restart(checkpoint, name="radau-resume")
    resumed.save()
    assert fs.BaseJob.load(resumed.job_file).restart_step() == 50
    resumed.time = fs.TimeIntegration(0, 1, 0.01, scheme="gauss")
    with pytest.raises(ValueError, match="restart manifest"):
        resumed.restart_step()


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize(
    "selection", [{"dt": 0.01}, {"f_max": 20, "window_error": 0.01}]
)
def test_order_based_jobs_default_to_radau_and_persist_resolved_order(
    tmp_path, order, selection
):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration(0, 1, order=order, **selection)
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.time == job.time
    assert restored.time.order == 3 and restored.time.method_name == "radau3"
    assert restored.to_fs()["Time"]["method"] == "radau3"
    assert restored.time.replace(order=4).method_name == "radau3"


def test_explicit_pml_frequency_units_roundtrip_and_replacement(tmp_path):
    job = job_at(tmp_path)
    job.time = job.time.replace(pml_frequency=80 * fs.ureg.Hz)
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.time.pml_frequency == 80
    assert restored.to_fs()["Time"]["pml_advanced"]["sizing_frequency"] == 80
    assert restored.time.with_dt(0.05).pml_frequency == 80
    expert = restored.time.replace(pml_advanced={"sizing_frequency": 90 * fs.ureg.Hz})
    assert expert.to_fs()["pml_advanced"] == {"sizing_frequency": 90}
    with pytest.raises(ValueError, match="Duplicate PML sizing frequency"):
        expert.replace(pml_frequency=80, pml_advanced={"sizing_frequency": 90})
    assert (
        restored.time.replace(pml_frequency=0).to_fs()["pml_advanced"][
            "sizing_frequency"
        ]
        == 0
    )
    assert "pml_advanced" not in restored.time.replace(pml_frequency=None).to_fs()
    for frequency in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="pml_frequency|PML sizing frequency"):
            restored.time.replace(pml_frequency=frequency)


def test_wavefield_adaptive_job_roundtrip_and_boundary_guard(tmp_path):
    job = job_at(tmp_path)
    job.time = job.time.replace(adapt=fs.WavefieldAdaptivity(mesh_output=True))
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.time.adapt == job.time.adapt
    assert restored.to_fs()["Time"]["adapt"] == job.time.adapt.to_fs()
    job.simulation += fs.BoundaryCondition(
        name="outer", boundaries=["outer"], conditions="pml"
    )
    with pytest.raises(ValueError, match="PML or sponge"):
        job.validate_outputs()


def test_wavefield_adaptation_rejects_checkpoint_and_projected_outputs(tmp_path):
    job = job_at(tmp_path)
    job.time = job.time.replace(adapt=fs.WavefieldAdaptivity(indicator="rate"))
    job.checkpoint = fs.CheckpointSchedule(stride=5)
    with pytest.raises(ValueError, match="checkpointing"):
        job.validate_outputs()
    job.checkpoint = fs.CheckpointSchedule()
    job.simulation.extra["helmholtz_projection"] = dict(
        enabled=True, field="velocity", parts=["p"]
    )
    with pytest.raises(ValueError, match="projected outputs"):
        job.validate_outputs()


@pytest.mark.parametrize("physics", ["elastic", "coupled"])
def test_wavefield_adaptation_accepts_supported_vector_physics(tmp_path, physics):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics=physics, dimension=2)
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(
            0, 1, 0.1, adapt=fs.WavefieldAdaptivity(indicator="rate")
        ),
        source=fs.TimeFunction.ricker(10, delay=0.3),
    )
    job.validate_outputs()


@pytest.mark.parametrize(
    "scheme,physics,pml,gsls",
    [
        ("central_difference", "poroelastic", True, False),
        ("central_difference", "elastic", True, True),
        ("central_difference4", "acoustic", False, True),
    ],
)
def test_wavefield_adaptive_explicit_losses(tmp_path, scheme, physics, pml, gsls):
    project = fs.Project(name="adaptive", path=tmp_path / "adaptive")
    sim = project.new_simulation(name="wave", physics=physics, dimension=3)
    if pml:
        sim += fs.BoundaryCondition(
            name="outer", boundaries=["zmax"], conditions="pml:fixed"
        )
    if gsls:
        sim.model.attenuation = fs.AttenuationConfig(
            "gsls", frequency_min=2, frequency_max=32, reference_frequency=8
        )
    time = fs.TimeIntegration.explicit(
        0, 0.5, f_max=32, scheme=scheme, adapt=fs.WavefieldAdaptivity(mesh_output=True)
    )
    job = fs.TransientJob(
        "pulse", sim, time=time, source=fs.TimeFunction.ricker(8, delay=0.2)
    )
    job.save()
    assert fs.TransientJob.load(job.job_file).time == time


def test_output_interval_below_the_step_is_rejected_and_the_grid_reaches_end(
    tmp_path,
):
    job = job_at(tmp_path)
    job.time = fs.TimeIntegration.implicit(
        0, 2, scheme="gauss", f_max=12, period_error=1e-3
    )
    automatic = job.time.dt
    job += fs.VtkOutput(
        name="pressure", fields=["pressure"], schedule=fs.TimeOutput(interval=0.03)
    )
    assert job.resolved_time.dt == automatic
    assert job.resolved_time.actual_end == 2

    job.outputs.vtk[0].schedule = fs.TimeOutput(interval=0.004)
    with pytest.raises(ValueError, match="shorter than the integration step"):
        job.to_fs()
