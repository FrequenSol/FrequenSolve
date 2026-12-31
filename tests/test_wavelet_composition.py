"""Exact analytical-wavelet spectra, their composition, and time-synthesis clocks."""

import h5py
import numpy as np
import pytest

from frequensolve.seismic import (
    AirgunSignature,
    GainDelay,
    KlauderWavelet,
    OrmsbyWavelet,
    RickerWavelet,
    SampledWavelet,
    TabulatedSpectrum,
)
from frequensolve.units import ureg as u


def unit_response_traces(tmp_path, frequency):
    """A trace file whose response is 1 at every frequency (trace = wavelet)."""

    from frequensolve.seismic import TraceDataset

    path = tmp_path / "traces.h5"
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
    return TraceDataset.open(path)


@pytest.mark.parametrize(
    "wavelet",
    [
        RickerWavelet(12.0, center=0.3),
        KlauderWavelet([5.0, 40.0], center=1.0, sweep_length=2.0),
        OrmsbyWavelet([5.0, 10.0, 30.0, 40.0], center=0.5),
    ],
    ids=["ricker", "klauder", "ormsby"],
)
def test_exact_spectrum_matches_a_finely_sampled_wavelet(wavelet):
    f = np.array([0.0, 3.0, 7.5, 12.0, 21.0, 33.25, 47.0])
    fine = wavelet.sample(np.arange(-3.0, 9.0, 2.5e-4), normalization="integral")
    exact = wavelet.at_frequencies(f)
    np.testing.assert_allclose(
        exact, fine.at_frequencies(f), atol=1e-6 * np.abs(exact).max()
    )
    if isinstance(wavelet, OrmsbyWavelet):
        with pytest.raises(ValueError, match="damped"):
            wavelet.at_frequencies(f, laplace=-0.5)
        return
    damped = wavelet.at_frequencies(f, laplace=-0.5)
    np.testing.assert_allclose(
        damped,
        fine.at_frequencies(f, laplace=-0.5),
        atol=1e-5 * np.abs(damped).max(),
    )
    # Exact frequency derivatives.
    jet = wavelet.frequency_jet(f[1:], laplace=-0.5, order=2)
    h = 1e-4
    plus = wavelet.at_frequencies(f[1:] + h, laplace=-0.5)
    minus = wavelet.at_frequencies(f[1:] - h, laplace=-0.5)
    np.testing.assert_allclose(
        jet[1], (plus - minus) / (2 * h), atol=1e-6 * np.abs(jet[1]).max()
    )
    np.testing.assert_allclose(
        jet[2],
        (plus - 2 * jet[0] + minus) / h**2,
        atol=1e-4 * np.abs(jet[2]).max(),
    )
    np.testing.assert_allclose(
        wavelet.at_frequencies(f[1:], laplace=-0.5, derivative=True), jet[1]
    )


def test_ricker_spectrum_is_the_closed_form():
    f = np.linspace(0.0, 50.0, 11)
    wavelet = RickerWavelet(10.0, center=0.2, scale=3.0)
    expected = (
        3.0
        * 2.0
        * f**2
        / (np.sqrt(np.pi) * 10.0**3)
        * np.exp(-(f**2) / 100.0)
        * np.exp(-2j * np.pi * f * 0.2)
    )
    np.testing.assert_allclose(wavelet.at_frequencies(f), expected, atol=1e-15)


def test_analytic_wavelets_compose_with_transfer_functions():
    f = np.array([1.0, 4.0, 9.0, 16.0])
    ricker = RickerWavelet(8.0)
    exact = ricker.at_frequencies(f, laplace=-0.2)
    delayed = ricker * GainDelay(gain=2.0, delay=0.1)
    np.testing.assert_allclose(
        delayed.at_frequencies(f, laplace=-0.2),
        2.0 * exact * np.exp(-2j * np.pi * (f - 0.2j) * 0.1),
    )
    np.testing.assert_allclose(
        (GainDelay(delay=0.1) * ricker).at_frequencies(f),
        ricker.at_frequencies(f) * np.exp(-2j * np.pi * f * 0.1),
    )
    table = TabulatedSpectrum(f, [1.0, 0.5j, -1.0, 2.0])
    np.testing.assert_allclose(
        (KlauderWavelet([4, 20], sweep_length=1.5) * table).at_frequencies(f),
        KlauderWavelet([4, 20], sweep_length=1.5).at_frequencies(f) * table.values,
    )
    both = ricker * RickerWavelet(4.0)
    np.testing.assert_allclose(
        both.at_frequencies(f),
        ricker.at_frequencies(f) * RickerWavelet(4.0).at_frequencies(f),
    )
    # The product keeps the wavelet's display shift and is a continuous signal.
    assert delayed.center == pytest.approx(ricker.center)
    assert delayed.continuous_scale == 1.0
    with pytest.raises(ValueError, match="windowed"):
        RickerWavelet(8.0, window=("blackman", 0.5)) * GainDelay()
    with pytest.raises(ValueError, match="sweep_length"):
        KlauderWavelet([4, 20]) * GainDelay()


def test_composed_wavelet_reads_like_the_bare_wavelet(tmp_path):
    traces = unit_response_traces(tmp_path, np.arange(1.0, 51.0))
    ricker = RickerWavelet(10.0, center=0.3)
    bare = traces.td("r", "p", 1, ricker)
    composed = traces.td("r", "p", 1, ricker * GainDelay())
    np.testing.assert_allclose(composed.time, bare.time)
    np.testing.assert_allclose(composed.values, bare.values, atol=1e-6)
    delayed = traces.td("r", "p", 1, ricker * GainDelay(delay=0.1))
    peak = float(delayed.time[int(np.argmax(delayed.values[:, 0]))])
    assert peak == pytest.approx(0.1, abs=1e-9)


def test_airgun_volume_rate_reads_independently_of_its_sampling(tmp_path):
    traces = unit_response_traces(tmp_path, np.arange(1.0, 51.0))
    gathers = []
    for dt in (1e-3, 5e-4):
        t = np.arange(0.0, 0.5, dt)
        shape = SampledWavelet(np.exp(-(((t - 0.02) / 0.004) ** 2)), dt=dt)
        gun = AirgunSignature.from_wavelet(
            shape, strength=20 * u.bar * u.m, measure="peak", ghost="excluded"
        )
        gathers.append(traces.td("r", "p", 1, gun.volume_rate()).values[:, 0])
    np.testing.assert_allclose(
        gathers[1], gathers[0], atol=1e-6 * np.abs(gathers[0]).max()
    )
    assert np.abs(gathers[0]).max() > 0


def test_product_of_two_sampled_signals_counts_one_synthesis_clock(tmp_path):
    traces = unit_response_traces(tmp_path, np.arange(51.0))
    ricker = RickerWavelet(10.0, center=0.3)
    # A unit-area impulse composed with a signal leaves the signal unchanged.
    impulse = SampledWavelet([1e3], dt=1e-3, normalization="integral")
    for dt in (0.01, 0.002):
        signal = ricker.sample(dt * np.arange(round(1.0 / dt)))
        np.testing.assert_allclose(
            traces.td("r", "p", 1, signal * impulse).values,
            traces.td("r", "p", 1, signal).values,
            atol=1e-6,
        )


def test_klauder_sweep_is_fixed_and_independent_of_the_grid():
    wavelet = KlauderWavelet([5.0, 40.0], center=0.5, sweep_length=2.0)
    assert wavelet.taper == pytest.approx(0.2)
    coarse = wavelet.sample(np.arange(0.0, 6.0, 2e-3))
    fine = wavelet.sample(np.arange(0.0, 6.0, 5e-4))
    np.testing.assert_allclose(coarse.samples, fine.samples[::4], atol=2e-3)
    # The peak is one at the center whatever the grid length.
    for end in (3.0, 6.0):
        sampled = wavelet.sample(np.arange(0.0, end, 1e-3))
        assert sampled.samples.max() == pytest.approx(1.0, abs=1e-6)
        assert sampled.times[np.argmax(sampled.samples)] == pytest.approx(0.5)
    # Sweep ends are tapered; untapered sweeps ripple more within the band.
    band = np.linspace(12.0, 33.0, 300)
    tapered = np.abs(wavelet.at_frequencies(band))
    abrupt = np.abs(
        KlauderWavelet([5.0, 40.0], sweep_length=2.0, taper=0).at_frequencies(band)
    )
    assert tapered.std() / tapered.mean() < 0.6 * abrupt.std() / abrupt.mean()
    assert wavelet.sweep([0.0, 2.0])[0] == 0.0
    assert KlauderWavelet(
        [5.0, 40.0], sweep_length=2000 * u.ms, taper=0.1 * u.s
    ).taper == pytest.approx(0.1)
    with pytest.raises(ValueError, match="taper"):
        KlauderWavelet([5.0, 40.0], sweep_length=1.0, taper=0.6)
    with pytest.raises(ValueError, match="requires sweep_length"):
        KlauderWavelet([5.0, 40.0], taper=0.1)
