"""Physical-time array contracts, convolution reference and early validation."""

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from tests.test_transient import job_at


def test_fir_reference_and_frequency_response():
    rng = np.random.default_rng(9)
    taps = rng.normal(size=(3, 4, 23))
    samples = rng.normal(size=(2, 4, 91))
    bank = fs.ConvolutionFilters(taps, dt=0.01)
    expected = np.array(
        [
            [sum(np.convolve(x, h) for x, h in zip(batch, filt)) for filt in taps]
            for batch in samples
        ]
    )
    np.testing.assert_allclose(bank.apply(samples), expected, atol=1e-12)
    freq = np.fft.rfftfreq(expected.shape[-1], 0.01)
    response = bank.frequency_response(freq)
    predicted = np.einsum(
        "foi,bif->bof", response, np.fft.rfft(samples, n=expected.shape[-1])
    )
    np.testing.assert_allclose(np.fft.rfft(expected), predicted, atol=1e-10)


def test_sparse_delay_tail():
    bank = fs.ConvolutionFilters([[[0, 0, 2], [1, 0, 0]]], dt=0.01)
    np.testing.assert_array_equal(bank.apply([[1, 2], [3, 4]]), [[3, 4, 2, 4]])


def test_focused_time_arrays_use_one_reversal_clock():
    response = xr.DataArray(
        [[[0, 3, 0, 0], [0, 0, 4, 0]]],
        dims=("source", "receiver", "time"),
        coords={"time": np.arange(4) * 0.125},
    )
    focus = fs.FocusedArray(response, window=(0.125, 0.375), names=["target"])
    taps = np.array([[[0, 0, 0.6], [0, 0.8, 0]]])
    assert focus.reversal_time == 0.375
    assert focus.names == ("target",)
    np.testing.assert_allclose(focus.source_encoding().filters.taps, taps)
    np.testing.assert_allclose(focus.receiver_device().filters.taps, taps[:, None])
    traces = response.rename(source="receiver", receiver="source")
    expected = sum(np.convolve(s, h)[:4] for s, h in zip(response.values[0], taps[0]))
    np.testing.assert_allclose(
        focus.encode_sources(traces).values[:, 0], expected[None]
    )
    np.testing.assert_allclose(
        focus.encode_receivers(response).values[0], expected[None]
    )


def test_focused_harmonic_beam_uses_conjugate_weights():
    response = np.array([[[3, 4j], [4j, 3]]])
    recorded = xr.DataArray(
        np.stack((response.real, response.imag), axis=-1),
        dims=("source", "receiver", "frequency", "complex"),
        coords={"frequency": [8, 16], "complex": ["real", "imag"]},
    )
    focus = fs.FocusedArray(recorded)
    np.testing.assert_allclose(focus.encode_receivers(recorded), [[[5, 5]]])
    np.testing.assert_allclose(
        focus.encode_sources(recorded.rename(source="receiver", receiver="source")),
        [[[5, 5]]],
    )
    with pytest.raises(ValueError, match="measured"):
        focus.source_encoding(frequencies=[9])


def test_focused_transient_job_configures_native_arrays(tmp_path):
    original = job_at(tmp_path)
    sim = original.simulation
    dt = original.time.dt
    coords = [[0.2, 0.2], [0.4, 0.2]]
    sim.acquisition = fs.Acquisition()
    sim.acquisition.add_sources(kind="pressure_monopole", coords=coords)
    sim.acquisition.add_receiver_group(
        "pressure",
        fs.ReceiverNode(components=[fs.ReceiverComponent(name="p", field="pressure")]),
        coords,
    )
    probe = fs.focus_probe(
        "probe", sim, [[0.3, 0.4]], coords, time=original.time, source=original.source
    )
    assert probe.simulation.acquisition.receiver_groups[0].name == "focus_aperture"
    assert probe.simulation.acquisition.known_source_point_count() == 1

    data = xr.DataArray(
        np.arange(24.0).reshape(2, 2, 6),
        dims=("source", "receiver", "time"),
        coords={"time": np.arange(6) * dt},
    )
    focus = fs.FocusedArray(data.isel(source=slice(0, 1)))
    job = fs.focused_rtm_job(
        "focus",
        sim,
        fs.CartesianGrid(n=[3, 4], x0=[0, 0], x1=[1, 1]),
        data,
        observed_path=tmp_path / "focus.h5",
        source_array=focus,
        receiver_array=focus,
        time=original.time,
        source=original.source,
        reconstruction_surface="surface_2",
    )
    job.validate_outputs()
    assert sim.acquisition.source_encoding is None
    assert job.simulation.acquisition.source_encoding.filters.shape == (1, 2, 6)
    assert job.simulation.acquisition.receiver_groups[0].device.filters.shape == (
        1,
        1,
        2,
        6,
    )
    assert job.simulation.solver.to_fs()["transient_rtm"]["boundary"] == {
        "surface": "surface_2"
    }


def test_focused_harmonic_job_keeps_canonical_store_descriptor_on_reload(tmp_path):
    sim = job_at(tmp_path).simulation
    sim.acquisition = fs.Acquisition()
    aperture = [[0.2, 0.2], [0.4, 0.2]]
    sim.acquisition.add_sources(kind="pressure_monopole", coords=aperture)
    sim.acquisition.add_receiver_group(
        "pressure",
        fs.ReceiverNode(components=[fs.ReceiverComponent(name="p", field="pressure")]),
        aperture,
    )
    frequencies = [7.0, 11.0]
    data = xr.DataArray(
        np.arange(8).reshape(2, 2, 2) + 1j,
        dims=("source", "receiver", "frequency"),
        coords={"frequency": frequencies},
    )
    focus = fs.FocusedArray(data.isel(source=slice(0, 1)))
    store = tmp_path / "focus_frequency.h5"
    job = fs.focused_rtm_job(
        "harmonic_focus",
        sim,
        fs.CartesianGrid(n=[3, 4], x0=[0, 0], x1=[1, 1]),
        data,
        observed_path=store,
        source_array=focus,
        receiver_array=focus,
        frequencies=frequencies,
    )
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    assert restored.observed == {"pressure": store}
    group = restored.to_fs()["Imaging"]["misfit"]["receiver_groups"][0]
    assert group["observed"] == {"_type": "HDF5TraceStore", "file": store}


@pytest.mark.parametrize(
    "taps,dt",
    [
        ([[[1j]]], 0.1),
        ([[[np.nan]]], 0.1),
        ([[[]]], 0.1),
        ([[[1]]], 0),
        ([[[1]]], True),
    ],
)
def test_invalid_filters(taps, dt):
    with pytest.raises(ValueError):
        fs.ConvolutionFilters(taps, dt=dt)


def test_source_filter_inline_roundtrip():
    original = fs.SourceEncoding.filtered([[[1, 0], [0, 1]]], dt=0.1, names=["beam"])
    restored = fs.SourceEncoding.from_fs(original.to_fs())
    np.testing.assert_array_equal(restored.filters.taps, original.filters.taps)
    assert restored.field_names() == ["beam"]


def test_filtered_job_roundtrip(tmp_path):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2], [0.4, 0.2]])
    acq.source_encoding = fs.SourceEncoding.filtered([[[1, 0], [0, 1]]], dt=0.1)
    receiver = fs.EncodedReceiver(
        components=[fs.ReceiverComponent(name="p", field="pressure")],
        filters=fs.ConvolutionFilters([[[[1, 0], [0, -1]]]], dt=0.1),
    )
    acq.add_receiver_group("beam", receiver, [[0.2, 0.3], [0.4, 0.3]])
    job.simulation.acquisition = acq
    job.save()
    restored = fs.BaseJob.load(job.job_file)
    restored.validate_outputs()
    np.testing.assert_array_equal(
        restored.simulation.acquisition.source_encoding.filters.taps,
        acq.source_encoding.filters.taps,
    )
    np.testing.assert_array_equal(
        restored.simulation.acquisition.receiver_groups[0].device.filters.taps,
        receiver.filters.taps,
    )


@pytest.mark.parametrize("weights", [[[1j, 1]], [[1, 1j]]])
def test_transient_rejects_complex_source_weights(tmp_path, weights):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2], [0.4, 0.2]])
    acq.encode_sources(weights)
    job.simulation.acquisition = acq
    with pytest.raises(ValueError, match="source weights.*real"):
        job.validate_outputs()


def test_transient_rejects_complex_receiver_weights(tmp_path):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2]])
    acq.add_receiver_group(
        "beam",
        fs.EncodedReceiver(
            components=[fs.ReceiverComponent(name="p", field="pressure")],
            weights=[[1, 1j]],
        ),
        [[0.2, 0.3], [0.4, 0.3]],
    )
    job.simulation.acquisition = acq
    with pytest.raises(ValueError, match="receiver weights.*real"):
        job.validate_outputs()


@pytest.mark.parametrize("dt", [0.2, 0.1001])
def test_receiver_filter_clock_must_match_solver(tmp_path, dt):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2]])
    device = fs.EncodedReceiver(
        components=[fs.ReceiverComponent(name="p", field="pressure")],
        filters=fs.ConvolutionFilters([[[[1]]]], dt=dt),
    )
    acq.add_receiver_group("beam", device, [[0.2, 0.3]])
    job.simulation.acquisition = acq
    with pytest.raises(ValueError, match="timestep"):
        job.validate_outputs()


def test_source_filter_clock_can_differ(tmp_path):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2]])
    acq.source_encoding = fs.SourceEncoding.filtered([[[0, 1]]], dt=0.032)
    job.simulation.acquisition = acq
    job.validate_outputs()
    frequency_job = fs.FrequencyDomainJob("frequency", job.simulation, [10])
    with pytest.raises(ValueError, match="TransientJob"):
        frequency_job.validate_outputs()


def test_frequency_encoding_rejected(tmp_path):
    job = job_at(tmp_path)
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0.2, 0.2]])
    acq.source_encoding = fs.SourceEncoding.frequency_dense([[[1]], [[1]]], [1, 2])
    job.simulation.acquisition = acq
    with pytest.raises(ValueError, match="frequency-dependent"):
        job.validate_outputs()


def test_external_filter_shape_not_silently_reshaped(tmp_path):
    import h5py

    path = tmp_path / "filters.h5"
    with h5py.File(path, "w") as h5:
        h5["filters"] = np.ones((2, 1, 3))
    filters = fs.ConvolutionFilters.from_fs(
        dict(dt=0.1, shape=[1, 2, 3], file=str(path), dataset="filters")
    )
    with pytest.raises(ValueError, match="shape"):
        _ = filters.taps


def test_filter_owns_immutable_coefficients():
    taps = np.ones((1, 2, 3))
    bank = fs.ConvolutionFilters(taps, dt=0.1)
    taps[:] = 0
    assert np.all(bank.taps == 1)
    with pytest.raises(ValueError):
        bank.taps[0, 0, 0] = 2


@pytest.mark.parametrize(
    "shape,dt",
    [([1, 2, 1.5], 0.1), ([1, True, 2], 0.1), ([1, 2, 3], True), ([1, 2, 3], "0.1")],
)
def test_external_metadata_is_validated(shape, dt):
    with pytest.raises(ValueError):
        fs.ConvolutionFilters.from_fs(
            dict(shape=shape, dt=dt, file="missing.h5", dataset="filters")
        )


def test_causal_time_reversal_requires_explicit_time_origin():
    source = fs.SourceEncoding.filtered([[[1, 2]]], dt=0.1)
    with pytest.raises(ValueError, match="time origin"):
        source.time_reversed()
    receiver = fs.EncodedReceiver(
        components=[fs.ReceiverComponent(name="p", field="pressure")],
        filters=fs.ConvolutionFilters([[[[1, 2]]]], dt=0.1),
    )
    with pytest.raises(ValueError, match="time origin"):
        receiver.time_reversed()
    with pytest.raises(ValueError, match="new filter bank"):
        receiver.add_encoding("extra", [1])


def test_external_bank_refreshes_coefficients_without_rehashing_inline_weights(
    tmp_path, monkeypatch
):
    import h5py

    from frequensolve.seismic import _source_basis

    path = tmp_path / "taps.h5"
    with h5py.File(path, "w") as h5:
        h5["filters"] = np.ones((1, 2, 3))
    bank = fs.ConvolutionFilters.from_fs(
        dict(dt=0.004, shape=[1, 2, 3], file=str(path), dataset="filters")
    )
    acq = fs.Acquisition()
    acq.source_encoding = fs.SourceEncoding.dense([[1.0, 1.0]], filters=bank)
    assert "taps" not in acq.source_encoding.to_fs()["convolution"]
    first = bank.taps
    assert bank.taps is first
    calls = []
    original = _source_basis._encoding

    def counted(encoding):
        calls.append(encoding.filters is not None)
        return original(encoding)

    monkeypatch.setattr(_source_basis, "_encoding", counted)
    fixed = {}

    def identity():
        return _source_basis.source_basis(acq, external_only=True, fixed_inputs=fixed)

    before = identity()
    assert before["encoding"] and identity() == before
    with h5py.File(path, "r+") as h5:
        h5["filters"][0, 0, 1] = 0.25
    assert identity() != before
    assert bank.taps[0, 0, 1] == 0.25
    assert first[0, 0, 1] == 1.0
    # One scope digest for the inline weights and one operator digest per file version.
    assert calls == [False, True, True]
