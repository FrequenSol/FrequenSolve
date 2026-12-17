"""TimeFunction pulses used as trace wavelets, and unit-carrying timesteps."""

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.seismic import TraceDataset
from frequensolve.units import ureg as u

PULSES = [
    fs.TimeFunction.ricker(8 * u.Hz, delay=0.2 * u.s, amplitude=1.5),
    fs.TimeFunction.gaussian(10 * u.ms, delay=50 * u.ms),
]


@pytest.mark.parametrize("pulse", PULSES, ids=["ricker", "gaussian"])
@pytest.mark.parametrize("laplace", [0.0, -1.3])
def test_pulse_spectrum_matches_its_samples_at_damped_frequencies(pulse, laplace):
    wavelet = pulse.as_wavelet()
    recording = fs.SampledWavelet(
        wavelet.samples, dt=wavelet.dt, t0=wavelet.t0, normalization="integral"
    )
    f = np.linspace(0.0, 0.5 / wavelet.dt, 41)

    exact = wavelet.frequency_jet(f, laplace=laplace, order=3)
    summed = recording.frequency_jet(f, laplace=laplace, order=3)

    for k in range(4):
        scale = np.abs(summed[k]).max()
        np.testing.assert_allclose(exact[k], summed[k], atol=1e-12 * scale)
    np.testing.assert_allclose(
        wavelet.at_frequencies(f, laplace=laplace, derivative=True), exact[1]
    )
    np.testing.assert_allclose(wavelet.samples, pulse.evaluate(wavelet.times))


def test_dft_normalization_divides_by_dt():
    pulse = PULSES[0]
    integral = pulse.as_wavelet(dt=2 * u.ms)
    dft = pulse.as_wavelet(dt=0.002, normalization="dft")
    f = np.linspace(0.0, 60.0, 13)

    assert dft.dt == integral.dt == pytest.approx(0.002)
    np.testing.assert_allclose(
        dft.at_frequencies(f), integral.at_frequencies(f) / 0.002
    )
    assert dft.describe()["time_function"]["kind"] == "ricker"


def test_sampled_function_returns_its_shifted_scaled_recording():
    recording = fs.SampledWavelet([0.0, 0.5, 1.0, 0.5, 0.0], dt=0.01, t0=-0.02)
    pulse = fs.TimeFunction.sampled(recording, delay=0.1, amplitude=2.0)

    wavelet = pulse.as_wavelet()

    np.testing.assert_allclose(wavelet.samples, 2 * recording.samples)
    assert wavelet.t0 == pytest.approx(0.08)
    assert wavelet.dt == recording.dt
    with pytest.raises(ValueError, match="recording's dt"):
        pulse.as_wavelet(dt=0.001)


@pytest.mark.parametrize(
    "pulse",
    [
        fs.TimeFunction.sine(5 * u.Hz),
        fs.TimeFunction.constant(),
        fs.TimeFunction.step(delay=0.1),
    ],
)
def test_functions_without_finite_spectra_are_not_wavelets(pulse):
    with pytest.raises(ValueError, match="no finite spectrum"):
        pulse.as_wavelet()


def test_time_synthesis_with_a_pulse_reproduces_the_pulse(tmp_path):
    # A unit response on 0..50 Hz: the trace is the wavelet itself on the
    # 10 ms synthesis clock.
    path = tmp_path / "traces.h5"
    frequency = np.arange(51.0)
    with h5py.File(path, "w") as h5:
        h5["frequency"] = frequency
        h5["laplace"] = np.zeros(frequency.size)
        h5["survey/packed_layout_kind"] = np.asarray(
            ["packed_frequency_trace_v1"], dtype=h5py.string_dtype()
        )
        data = np.zeros((frequency.size, 1, 1, 1, 2), dtype="f4")
        data[..., 0] = 1.0
        ds = h5.create_dataset("r", data=data)
        ds.attrs["dims"] = ["receiver", "component", "shot", "frequency"]
        ds.attrs["component"] = ["p"]
        ds.attrs["shot"] = [1]
        ds.attrs["receiver"] = [1]
    traces = TraceDataset.open(path)
    pulse = fs.TimeFunction.ricker(10 * u.Hz, delay=0.3 * u.s)

    td = traces.td("r", "p", 1, pulse.as_wavelet(), upscale=2)

    np.testing.assert_allclose(
        td.values[:, 0], pulse.evaluate(td.time.values), atol=1e-6
    )
    # The tutorials' hand-sampled recording gives the same traces.
    times = np.arange(0, 1000) * 1e-3
    recording = fs.SampledWavelet(pulse.evaluate(times), dt=1e-3)
    np.testing.assert_allclose(
        traces.td("r", "p", 1, recording, upscale=2).values, td.values, atol=1e-6
    )


def test_selected_timestep_is_not_a_bare_input_and_has_a_quantity():
    gauss = fs.TimeIntegration.implicit(
        0 * u.s, 1.5 * u.s, scheme="gauss", f_max=20 * u.Hz, period_error=1e-3
    )
    assert list(gauss._unitless_inputs({})) == []
    assert gauss.dt_quantity.to("ms").magnitude == pytest.approx(gauss.dt * 1e3)

    for dt in (gauss.dt, gauss.dt_quantity):
        newmark = fs.TimeIntegration.implicit(
            0 * u.s, 1.5 * u.s, scheme="newmark", f_max=20 * u.Hz, dt=dt
        )
        assert newmark.dt == pytest.approx(gauss.dt)
        assert list(newmark._unitless_inputs({})) == []

    bare = fs.TimeIntegration.implicit(0 * u.s, 1.5 * u.s, scheme="newmark", dt=0.01)
    assert [name for name, *_ in bare._unitless_inputs({})] == ["dt"]
    explicit = fs.TimeIntegration.explicit(0 * u.s, 1.5 * u.s)
    assert explicit.dt_quantity is None
