"""Acquisition-owned motion, coherent forcing, and moving observations."""

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.simulation._acquisition_motion import (
    compile_receivers,
    frequency_sources,
    synthesize_samples,
    transient_sources,
)


def acquisition():
    motion = fs.Motion([0, 1], [[400, 500], [500, 500]], quadrature_dt=0.02)
    return fs.Acquisition(
        source_geometry=fs.SourceGeometry(
            kind="pressure_monopole",
            sources=[
                fs.PointSource(
                    [400, 500],
                    motion=motion,
                    time_function=fs.TimeFunction.ricker(4, delay=0.45),
                ),
                fs.PointSource(
                    [600, 500], time_function=fs.TimeFunction.ricker(6, delay=0.5)
                ),
            ],
        ),
        receivers=[
            fs.ReceiverGroup(
                "rover",
                fs.ReceiverNode(
                    components=[
                        fs.ReceiverComponent(name="p", field="pressure"),
                        fs.ReceiverComponent(
                            name="v", field="velocity", direction=[1, 0]
                        ),
                    ]
                ),
                np.array([[700, 500], [800, 500]]),
                motion=fs.Motion(
                    [0, 1], [[700, 500], [800, 500]], rotation_angles=[0, 90]
                ),
            )
        ],
    )


def test_acquisition_roundtrip_and_rigid_receiver_array():
    a = acquisition()
    restored = fs.Acquisition.from_fs(a.to_fs())
    assert restored.to_fs() == a.to_fs()
    b = compile_receivers(a, [0, 0.5, 1], transient=True, dimension=2, steps=[0, 5, 10])
    g = b.receiver_groups[0]
    x = np.asarray(g.coordinates.coordinates).reshape(3, 2, 2)
    np.testing.assert_allclose(x[:, 0], [[700, 500], [750, 500], [800, 500]])
    np.testing.assert_allclose(
        x[:, 1] - x[:, 0],
        [[100, 0], [100 / 2**0.5, 100 / 2**0.5], [0, 100]],
        atol=1e-12,
    )
    d = np.asarray(g.extra["motion_sampling"]["directions"][1]).reshape(3, 2, 2)
    np.testing.assert_allclose(
        d[:, 0], [[1, 0], [1 / 2**0.5, 1 / 2**0.5], [0, 1]], atol=1e-15
    )
    assert g.extra["motion_sampling"]["steps"] == [0, 5, 10]
    assert g.motion is None
    assert a.receiver_groups[0].motion is not None


def test_motion_converts_pint_arrays_and_intervals():
    u = fs.ureg
    motion = fs.Motion(
        np.array([0, 100]) * u.ms,
        np.array([[0, 0], [20, 0]]) * u.cm,
        rotation_angles=np.array([0, 180]) * u.degree,
        quadrature_dt=10 * u.ms,
    )
    assert motion.to_fs() == {
        "times": [0, 0.1],
        "positions": [[0, 0], [0.2, 0]],
        "rotation_angles": [0, np.pi],
        "quadrature_dt": 0.01,
    }
    assert fs.SourceMotion is fs.Motion


@pytest.mark.parametrize("transient", [True, False])
def test_moving_receivers_use_simulation_units_and_allow_endpoint_roundoff(
    tmp_path, transient
):
    project = fs.Project(name="motion", path=tmp_path)
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition = acquisition()
    group = sim.acquisition.receiver_groups[0]
    group.coordinates = fs.CoordsArray(coordinates=np.array([[10, 10], [11, 10]]))
    group.motion = fs.Motion([0, 0.3], [[10, 10], [20, 10]])
    sim.units.defaults["length"] = "m"
    if transient:
        job = fs.TransientJob(
            "moving", sim, time=fs.TimeIntegration(0, 0.3, 0.1, f_max=20)
        )
    else:
        job = fs.FrequencyDomainJob(
            "moving", sim, [0, 1], receiver_times=np.array([0, 300]) * fs.ureg.ms
        )

    def compiled_tail(units):
        compiled = job.effective_simulation.acquisition.receiver_groups[0]
        values = compiled.coordinates.coordinates.values[-2:]
        stored = compiled.coordinates.units or "m"
        return fs.ureg.Quantity(values, stored).to(units).magnitude

    np.testing.assert_allclose(compiled_tail("m"), [[20, 10], [21, 10]])
    sim.units.defaults["length"] = "cm"
    # The anchor path and the array offset are both read in centimetres.
    np.testing.assert_allclose(compiled_tail("cm"), [[20, 10], [21, 10]])


def test_transient_motion_reads_bare_lengths_in_project_units(tmp_path):
    project = fs.Project(name="motion", path=tmp_path, units={"length": "km"})
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition = acquisition()
    job = fs.TransientJob("moving", sim, time=fs.TimeIntegration(0, 1, 0.01, f_max=20))

    group = job._simulation_overrides_payload()["Acquisition"]["receiver_groups"][0]
    coordinates = fs.ureg.Quantity(
        np.asarray(group["coordinates"]["value"], dtype=float),
        group["coordinates"]["units"],
    )
    # Anchor and array offsets are both kilometres: 700 km and 800 km east.
    np.testing.assert_allclose(
        coordinates[:2].to("km").magnitude, [[700, 500], [800, 500]]
    )


def test_stationary_frequency_sources_own_their_emission_windows(tmp_path):
    project = fs.Project(name="stationary", path=tmp_path)
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    u = fs.ureg
    sim.acquisition = fs.Acquisition(
        source_geometry=fs.SourceGeometry(
            kind="pressure_monopole",
            sources=[
                fs.PointSource(
                    [0.4, 0.5],
                    time_function=fs.TimeFunction.constant(amplitude=2),
                    emission_window=(0 * u.ms, 250 * u.ms),
                    quadrature_dt=50 * u.ms,
                ),
                fs.PointSource(
                    [0.5, 0.6],
                    time_function=fs.TimeFunction.constant(amplitude=3),
                    emission_window=(0.5, 1),
                    quadrature_dt=0.05,
                ),
            ],
        )
    )
    job = fs.FrequencyDomainJob("pulse", sim, [0, 1])
    job.save()
    restored = fs.FrequencyDomainJob.load(job.job_file)
    assert restored.fingerprint() == job.fingerprint()
    assert restored.simulation.acquisition.source_geometry.sources[
        0
    ].emission_window == (0, 0.25)
    effective = restored.effective_simulation.acquisition
    encoding = effective.source_encoding.to_fs()
    np.testing.assert_allclose(
        np.bincount(encoding["source_ids"], weights=encoding["amplitudes"])[1:],
        [0.5, 1.5],
    )
    assert [
        row["coordinates"] for row in effective.source_geometry.to_fs()["sources"]
    ] == [
        {"value": [0.4, 0.5], "units": "m"},
        {"value": [0.5, 0.6], "units": "m"},
    ]


def test_coherent_source_transform_preserves_distinct_waveforms():
    a = acquisition()
    b = frequency_sources(a, "acoustic")
    q = b.source_encoding.to_fs()
    f = 3 - 0.2j
    values = np.asarray(q["amplitudes"]) * np.exp(
        -2j * np.pi * f * np.asarray(q["times"])
    )
    expected = 0j
    for p in a.source_geometry.sources:
        m = p.motion or fs.Motion([0, 1], [[600, 500], [600, 500]], quadrature_dt=0.02)
        single = fs.Acquisition(
            source_geometry=fs.SourceGeometry(
                kind="pressure_monopole", sources=[fs.PointSource(p.coordinates)]
            )
        )
        expected += m.frequency_acquisition(
            single, source=p.time_function, frequencies=[f]
        ).source_encoding.weights.sum()
    np.testing.assert_allclose(values.sum(), expected, rtol=1e-6)
    assert b.source_encoding.field_count == 1
    assert a.source_encoding is None
    rows = transient_sources(
        a, fs.TimeIntegration(0, 1, 0.01), fs.TimeFunction.constant(), "acoustic"
    )
    assert rows[1]["source_motion"]["positions"] == [[600, 500], [600, 500]]
    assert rows[0]["source"] != rows[1]["source"]


@pytest.mark.parametrize("frequency", [False, True])
def test_job_roundtrip_cache_invalidation_and_stationary_fast_path(tmp_path, frequency):
    p = fs.Project(name="moving", path=tmp_path / "project")
    s = p.new_simulation(name="wave", physics="acoustic", dimension=2)
    s.acquisition = acquisition()
    s.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    if frequency:
        j = fs.FrequencyDomainJob(
            "moving", s, [0 - 1j, 1 - 1j], receiver_times=[0, 0.5, 1]
        )
    else:
        j = fs.TransientJob(
            "moving",
            s,
            time=fs.TimeIntegration(0, 1, 0.01),
            outputs=fs.TraceOutput(schedule=fs.TimeOutput(stride=25)),
            point_source="dirac",
        )
    j.save()
    assert type(j).load(j.job_file).fingerprint() == j.fingerprint()
    cached = j._acquisition_motion_compilation
    j.to_fs()
    assert cached is j._acquisition_motion_compilation
    g = s.acquisition.receiver_groups[0]
    g.motion = fs.Motion([0, 1], [[700, 500], [900, 500]])
    j.to_fs()
    assert cached is not j._acquisition_motion_compilation
    g.motion = None
    for point in s.acquisition.source_geometry.sources:
        point.motion = point.time_function = None
    result = j.to_fs()
    assert "acquisition_motion" not in result
    assert "Acquisition" not in j._simulation_overrides_payload()


def test_transient_reports_the_source_with_an_active_waveform(tmp_path):
    project = fs.Project(name="moving", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition = acquisition()
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=20)
    point = sim.acquisition.source_geometry.sources[1]
    point.name = "early"
    point.time_function = fs.TimeFunction.ricker(6, delay=100 * fs.ureg.ms)

    with pytest.raises(
        ValueError, match=r"Source 2 'early' \(pressure_monopole\)"
    ) as exc:
        fs.TransientJob(
            "moving", sim, time=fs.TimeIntegration(0, 1, 0.01), point_source="dirac"
        )
    message = str(exc.value)
    assert "time.start=0 s" in message
    assert "ricker waveform's value" in message
    assert "above the limit 0.0001" in message
    assert "source delay is 0.1 s" in message
    assert "Decrease time.start or increase the source delay" in message


def test_transient_maps_only_trace_schedule(tmp_path):
    p = fs.Project(name="moving", path=tmp_path / "project")
    s = p.new_simulation(name="wave", physics="acoustic", dimension=2)
    s.acquisition = acquisition()
    j = fs.TransientJob(
        "moving",
        s,
        time=fs.TimeIntegration(0, 1, 0.01, f_max=20),
        point_source="dirac",
        outputs=fs.TraceOutput(schedule=fs.TimeOutput(times=[0.25, 0.5, 0.75, 1.0])),
    )
    sampling = j._simulation_overrides_payload()["Acquisition"]["receiver_groups"][0][
        "motion_sampling"
    ]
    assert sampling["steps"] == [25, 50, 75, 100]
    assert sampling["times"] == [0.25, 0.5, 0.75, 1]


def test_wavefield_adaptation_rejects_acquisition_source_motion(tmp_path):
    project = fs.Project(name="moving", path=tmp_path / "project")
    simulation = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    simulation.acquisition = acquisition()
    time = fs.TimeIntegration(0, 1, 0.01, f_max=20, adapt=fs.WavefieldAdaptivity())

    with pytest.raises(ValueError, match="Wavefield adaptation.*source motion"):
        fs.TransientJob("moving", simulation, time=time)


def test_moving_receiver_doppler_synthesis():
    # A traveling plane wave sampled at x(t)=v*t changes observed frequency by 1-v/c.
    t = np.linspace(0, 1, 101)
    frequency = 8
    v, c = 75, 300
    spatial = np.exp(-2j * np.pi * frequency * v * t / c)[:, None]
    result = synthesize_samples([frequency], t, [spatial], weights=[1])
    np.testing.assert_allclose(
        result[:, 0], np.cos(2 * np.pi * frequency * (1 - v / c) * t), atol=1e-14
    )
    # Laplace damping cancels the synthesis growth on the same contour.
    damped = spatial * np.exp(-2 * np.pi * 0.3 * t[:, None])
    np.testing.assert_allclose(
        synthesize_samples([frequency - 0.3j], t, [damped], weights=[1]),
        result,
        atol=1e-14,
    )


def test_moving_receiver_trace_reads_each_frequency_once(tmp_path, monkeypatch):
    pytest.importorskip("dask.array")
    from frequensolve.seismic.traces import TraceDataset
    from frequensolve.simulation.jobs.artifacts import (
        TraceManifest,
        TraceOutputHandle,
        _moving_receiver_catalog,
    )

    project = fs.Project(name="moving", path=tmp_path / "project")
    simulation = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    simulation.acquisition = acquisition()
    frequencies = np.arange(16, dtype=float)
    authored = frequencies[::-1]
    job = fs.FrequencyDomainJob(
        "moving", simulation, authored, receiver_times=[0, 0.5, 1]
    )

    path = tmp_path / "consolidated.h5"
    with h5py.File(path, "w") as file:
        file["frequency"] = frequencies
        samples = file.create_dataset(
            "rover", shape=(len(frequencies), 1, 1, 6, 2), dtype="f4"
        )
        samples.attrs["dims"] = ["source", "component", "receiver", "frequency"]
        samples.attrs["component"] = ["p"]
        samples[0, ..., 0] = 1.0
    traces = TraceDataset(
        TraceManifest(
            files=[path],
            frequencies=dict(enumerate(authored, 1)),
            groups=["rover"],
            simulation=tmp_path / "simulation.json",
            result_path=tmp_path,
            output_path=tmp_path,
            project_path=project.path,
            moving_receivers=_moving_receiver_catalog(job, job.f_list),
        )
    )
    traces.store._consolidated = path
    monkeypatch.setattr(TraceOutputHandle, "open", lambda self: traces)
    original_getitem = h5py.Dataset.__getitem__
    frequency_reads = []

    def record_read(dataset, index):
        if dataset.name == "/rover" and isinstance(index, tuple):
            selection = index[0]
            if isinstance(selection, slice):
                frequency_reads.extend(range(*selection.indices(len(frequencies))))
        return original_getitem(dataset, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)
    monkeypatch.setattr(
        TraceDataset,
        "laplace",
        lambda *_: pytest.fail("Use the gather's Laplace coordinate"),
    )
    weights = np.zeros(len(frequencies))
    weights[-1] = 1
    np.testing.assert_allclose(
        job.moving_receiver_trace("rover", "p", weights=weights).values, 1
    )
    assert sorted(frequency_reads) == list(range(len(frequencies)))


@pytest.mark.parametrize("times", [[1, 0], [0, 0], [np.nan], []])
def test_invalid_receiver_times(times):
    with pytest.raises(ValueError, match="recording times"):
        compile_receivers(acquisition(), times, transient=True, dimension=2)


def test_receiver_rotation_3d():
    a = acquisition()
    a.receivers = [
        fs.ReceiverGroup(
            "r",
            fs.ReceiverNode(
                components=[
                    fs.ReceiverComponent(
                        name="v", field="velocity", direction=[1, 0, 0]
                    )
                ]
            ),
            np.array([[0, 0, 0], [100, 0, 0]]),
            motion=fs.Motion(
                [0, 1], [[0, 0, 0], [0, 0, 0]], rotations=[[1, 0, 0, 0], [0, 0, 0, 1]]
            ),
        )
    ]
    b = compile_receivers(a, [0, 0.5, 1], transient=False, dimension=3)
    g = b.receiver_groups[0]
    np.testing.assert_allclose(
        np.asarray(g.coordinates.coordinates)[3], [0, 100, 0], atol=1e-12
    )
    np.testing.assert_allclose(
        g.extra["motion_sampling"]["directions"][0][3], [0, 1, 0], atol=1e-15
    )


def test_trace_coordinates_follow_selected_recording_times(tmp_path):
    from frequensolve.simulation._acquisition_motion import receiver_trace_coordinates

    p = fs.Project(name="moving", path=tmp_path / "project")
    s = p.new_simulation(name="wave", physics="acoustic", dimension=2)
    s.acquisition = acquisition()
    j = fs.TransientJob(
        "moving",
        s,
        time=fs.TimeIntegration(0, 1, 0.01, f_max=20),
        outputs=fs.TraceOutput(schedule=fs.TimeOutput(stride=25)),
    )
    coords = receiver_trace_coordinates(j, "rover", [0.25, 1])
    assert coords["x"][0] == ("time", "receiver")
    np.testing.assert_allclose(coords["x"][1][-1], [800, 800])
    np.testing.assert_allclose(coords["z"][1][-1], [500, 600])
    assert coords["x"][2] == {"units": "m"}
    with pytest.raises(ValueError, match="compiled trajectory"):
        receiver_trace_coordinates(j, "rover", [0.12])


def test_absolute_receiver_directions_leave_pressure_omnidirectional():
    a = acquisition()
    a.receiver_groups[0].motion = fs.Motion(
        [0, 1], [[700, 500], [800, 500]], directions=[[1, 0], [0, 1]]
    )
    group = compile_receivers(a, [0, 1], transient=False, dimension=2).receiver_groups[
        0
    ]
    directions = group.extra["motion_sampling"]["directions"]
    assert directions[0] is None
    np.testing.assert_allclose(directions[1], [[1, 0], [1, 0], [0, 1], [0, 1]])


def test_native_source_program_is_not_silently_dropped_on_reload():
    payload = {
        "workflow": "transient",
        "Time": {
            **fs.TimeIntegration(0, 1, 0.01).to_fs(),
            "source_motions": [{}],
        },
    }
    with pytest.raises(ValueError, match="authoring metadata"):
        fs.TransientJob.from_fs(payload)


def test_receiver_positional_extra_remains_compatible():
    device = fs.ReceiverNode(
        components=[fs.ReceiverComponent(name="p", field="pressure")]
    )
    group = fs.ReceiverGroup(
        "fixed", device, np.array([[0.5, 0.5]]), None, None, None, None, {"custom": 1}
    )
    assert group.motion is None
    assert group.to_fs()["custom"] == 1


def _water_simulation(tmp_path):
    u = fs.ureg
    project = fs.Project(name="moving", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0.0, 1.2] * u.km)
    model.add_surface(name="top", depth=0.0 * u.km)
    model.add_layer(
        name="water", properties={"vp": 1500 * u.m / u.s, "rho": 1.0 * u.g / u.cm**3}
    )
    model.add_surface(name="bottom", depth=0.6 * u.km)
    sim += model
    sim += model.hex_mesh_generator([2, 1])
    sim.mesh.set_adapt(order=3, elems_per_wave=1.5, f_low=1 * u.Hz, f_high=3 * u.Hz)
    sim.acquisition = acquisition()
    return sim


def test_validation_accepts_the_compiled_moving_frequency_job(tmp_path):
    sim = _water_simulation(tmp_path)
    job = fs.FrequencyDomainJob(
        "moving",
        sim,
        list(np.arange(1, 5) * 0.5 - 0.25j),
        receiver_times=np.arange(0, 1, 0.1) * fs.ureg.s,
    )
    encoding = job.effective_simulation.acquisition.source_encoding
    assert encoding.encoding_type == "TimeQuadrature"
    report = fs.validate_job(job)
    assert not report.errors, [issue.code for issue in report.errors]

    # The damped zero frequency f = -i*sigma is a regular solve; 0 Hz is not.
    damped_zero = fs.FrequencyDomainJob(
        "damped_zero", sim, [0 - 0.25j, 0.5 - 0.25j], receiver_times=[0, 0.5]
    )
    assert not fs.validate_job(damped_zero).errors
    zero = fs.FrequencyDomainJob("zero", sim, [0, 0.5], receiver_times=[0, 0.5])
    codes = [issue.code for issue in fs.validate_job(zero).errors]
    assert codes == ["job.frequency.nonpositive"]
    negative = fs.FrequencyDomainJob(
        "negative", sim, [-0.5 - 0.25j, 0.5 - 0.25j], receiver_times=[0, 0.5]
    )
    codes = [issue.code for issue in fs.validate_job(negative).errors]
    assert codes == ["job.frequency.nonpositive"]


def test_validation_rejects_time_quadrature_outside_its_contract(tmp_path):
    sim = _water_simulation(tmp_path)
    sim.acquisition = fs.Acquisition(
        source_geometry=fs.SourceGeometry(
            kind="pressure_monopole", sources=[fs.PointSource([0.6, 0.3])]
        ),
        source_encoding=fs.SourceEncoding(
            encoding_type="TimeQuadrature",
            times=[0.0, 0.1],
            amplitudes=[1.0, 1.0],
            source_ids=[1, 2],
        ),
    )
    codes = [issue.code for issue in fs.validate_simulation(sim).errors]
    assert codes == ["acquisition.source_encoding.source_ids.out_of_range"]
    sim.acquisition.source_encoding = fs.SourceEncoding(
        encoding_type="TimeQuadrature",
        times=[0.0, 0.1],
        amplitudes=[1.0, 1.0],
        source_ids=[1, 1],
    )
    assert not fs.validate_simulation(sim).errors
    transient = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(0, 1, 0.01, f_max=3),
        source=fs.TimeFunction.ricker(2, delay=1.0),
    )
    codes = [issue.code for issue in fs.validate_job(transient).errors]
    assert "acquisition.source_encoding.time_quadrature.workflow" in codes


def test_df_start_synthesis_matches_zero_start_without_dc_response():
    # A zero-mean pulse has no DC response; dropping the 0 Hz solve changes nothing.
    df, laplace = 0.5, -0.25
    t = np.linspace(0, 1.9, 96)
    k = np.arange(0, 41)
    f = k * df + 1j * laplace
    delays = np.array([0.3, 0.55])
    spectra = np.exp(-2j * np.pi * f[:, None] * delays) * (2j * np.pi * f[:, None])
    spectra *= np.exp(-((f[:, None].real / 6.0) ** 2))
    spectra[0] = 0.0
    samples = [np.repeat(row[None, :], len(t), axis=0) for row in spectra]
    full = synthesize_samples(f, t, samples)
    dropped = synthesize_samples(f[1:], t, samples[1:])
    np.testing.assert_allclose(dropped, full, rtol=0, atol=1e-12 * np.abs(full).max())

    # With a static part only the mean df*U0 is lost, as in TimeDomainJob.
    samples[0] = np.full_like(samples[0], 3.0)
    with_dc = synthesize_samples(f, t, samples)
    lost = df * 3.0 * np.exp(-2 * np.pi * laplace * t)
    np.testing.assert_allclose(with_dc - dropped, np.c_[lost, lost], atol=1e-12)

    with pytest.raises(ValueError, match="starting at df"):
        synthesize_samples(f[2:], t, samples[2:])


def test_damped_zero_frequency_sample_restores_the_damped_trace_mean():
    # A damped zero-mean pulse e^{-2 pi sigma t} u(t) has a nonzero mean, which
    # only the f = -i*sigma sample carries. Synthesize the exact spectrum of a
    # Gaussian derivative and compare with the pulse itself.
    df, sigma = 0.25, 0.3
    t0, width = 1.0, 0.08
    t = np.linspace(0.0, 3.0, 301)
    f = np.arange(0, 201) * df - 1j * sigma

    def spectrum(freq):
        # u(t) = -(t - t0) exp(-((t - t0)/width)^2): zero mean, odd about t0.
        gauss = width * np.sqrt(np.pi) * np.exp(-((np.pi * width * freq) ** 2))
        return 1j * np.pi * width**2 * freq * gauss * np.exp(-2j * np.pi * freq * t0)

    exact = -(t - t0) * np.exp(-(((t - t0) / width) ** 2))
    samples = [np.full((len(t), 1), spectrum(fk)) for fk in f]
    with_zero = synthesize_samples(f, t, samples)[:, 0]
    without_zero = synthesize_samples(f[1:], t, samples[1:])[:, 0]
    scale = np.abs(exact).max()
    np.testing.assert_allclose(with_zero, exact, atol=1e-6 * scale)
    # Without the zero sample the trace is offset by -df*U(-i*sigma)e^{2 pi sigma t}.
    damped_mean = (samples[0][0, 0] * df).real
    assert np.abs(without_zero - exact).max() > 1e-3 * scale
    np.testing.assert_allclose(
        with_zero - without_zero,
        damped_mean * np.exp(2 * np.pi * sigma * t),
        atol=1e-12 * scale,
    )


def test_damped_time_domain_sweep_keeps_the_zero_frequency_sample(tmp_path):
    sim = _water_simulation(tmp_path)
    damped = fs.TimeDomainJob("damped", sim, f_max=2.0, df=0.5, laplace=-0.3)
    np.testing.assert_allclose(
        np.asarray(damped.f_list, dtype=complex), np.arange(5) * 0.5 - 0.3j
    )
    reloaded = fs.BaseJob.load(damped.save())
    np.testing.assert_allclose(
        np.asarray(reloaded.f_list, dtype=complex), np.arange(5) * 0.5 - 0.3j
    )
    undamped = fs.TimeDomainJob("undamped", sim, f_max=2.0, df=0.5)
    np.testing.assert_allclose(np.asarray(undamped.f_list), np.arange(1, 5) * 0.5)
    explicit = fs.TimeDomainJob(
        "explicit", sim, f_max=2.0, f_min=0.5, df=0.5, laplace=-0.3
    )
    np.testing.assert_allclose(
        np.asarray(explicit.f_list, dtype=complex), np.arange(1, 5) * 0.5 - 0.3j
    )
