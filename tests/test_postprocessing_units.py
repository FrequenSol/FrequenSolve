"""Post-processing APIs accept Pint quantities; bare numbers keep their meaning."""

import h5py
import numpy as np
import pytest

from frequensolve.seismic.spectra import GainDelay, SampledWavelet, TabulatedSpectrum
from frequensolve.seismic.traces import TraceDataset
from frequensolve.seismic.wavelet import (
    BlackmanWindow,
    KlauderWavelet,
    OrmsbyWavelet,
    RickerWavelet,
)
from frequensolve.units import ureg as u

TIMES = np.linspace(0.0, 1.0, 201)


def _signal(wavelet, times=TIMES):
    return np.array(wavelet.evaluate(times))


def test_ricker_wavelet_accepts_frequency_and_time_quantities():
    bare = RickerWavelet(f=10.0, center=0.2, window=("blackman", 0.3))
    quantity = RickerWavelet(
        f=10 * u.Hz, center=200 * u.ms, window=("blackman", 300 * u.ms)
    )

    assert quantity.f == pytest.approx(10.0)
    assert quantity.center == pytest.approx(0.2)
    assert quantity.window == ("blackman", pytest.approx(0.3))
    np.testing.assert_allclose(_signal(quantity), _signal(bare))
    assert RickerWavelet(f=0.01 * u.kHz).center == RickerWavelet(f=10.0).center
    np.testing.assert_allclose(
        _signal(RickerWavelet(f=10.0), TIMES * 1000 * u.ms),
        _signal(RickerWavelet(f=10.0)),
    )


def test_ricker_wavelet_rejects_incompatible_units():
    with pytest.raises(ValueError, match="compatible with Hz"):
        RickerWavelet(f=10 * u.s)
    with pytest.raises(ValueError, match="compatible with s"):
        RickerWavelet(f=10.0, center=1 * u.Hz)


@pytest.mark.parametrize(
    ("cls", "bare", "quantity"),
    [
        (OrmsbyWavelet, [5.0, 10.0, 40.0, 50.0], [5, 10, 40, 50] * u.Hz),
        (KlauderWavelet, [5.0, 15.0], [5 * u.Hz, 0.015 * u.kHz]),
    ],
)
def test_band_wavelets_accept_frequency_quantities(cls, bare, quantity):
    expected = cls(f=bare, center=0.1)
    actual = cls(f=quantity, center=100 * u.ms)

    np.testing.assert_allclose(np.asarray(actual.f, dtype=float), bare)
    assert actual.f_max == pytest.approx(expected.f_max)
    np.testing.assert_allclose(_signal(actual), _signal(expected))


def test_transfer_functions_accept_quantities():
    assert BlackmanWindow(T=250 * u.ms).T == pytest.approx(0.25)
    assert GainDelay(delay=5 * u.ms).delay == pytest.approx(0.005)

    sampled = SampledWavelet([0.0, 1.0, 0.0], dt=2 * u.ms, t0=-2 * u.ms)
    assert (sampled.dt, sampled.t0) == (pytest.approx(0.002), pytest.approx(-0.002))

    spectrum = TabulatedSpectrum([1, 2] * u.Hz, [1.0, 2.0])
    np.testing.assert_allclose(spectrum.frequencies, [1.0, 2.0])
    np.testing.assert_allclose(
        spectrum.at_frequencies([2000] * u.mHz), spectrum.at_frequencies([2.0])
    )


def _write_trace_file(path):
    string_dtype = h5py.string_dtype(encoding="utf-8")
    frequencies = np.arange(0.0, 8.0)
    data = np.zeros((frequencies.size, 1, 1, 3, 2), dtype=np.float32)
    data[..., 0] = 1.0
    with h5py.File(path, "w") as h5:
        h5.create_dataset("frequency", data=frequencies)
        h5.create_dataset(
            "survey/packed_layout_kind",
            data=np.array(["packed_frequency_trace_v1"], dtype=string_dtype),
        )
        dset = h5.create_dataset("surface", data=data)
        dset.attrs["dims"] = ["receiver", "component", "shot", "frequency"]
        dset.attrs["layout_kind"] = ["dense_trace_v1"]
        dset.attrs["receiver"] = np.array([1, 2, 3], dtype=np.int32)
        dset.attrs["component"] = np.array(["p"], dtype=string_dtype)
        dset.attrs["shot"] = np.array([1], dtype=np.int32)


def test_trace_reads_accept_time_quantities(tmp_path):
    path = tmp_path / "traces.h5"
    _write_trace_file(path)
    traces = TraceDataset.open(path)
    wavelet = RickerWavelet(f=2.0)

    expected = traces.td("surface", "p", source=1, wavelet=wavelet, T_max=0.5)
    for read in (traces.td, traces.time_domain, traces.ld):
        actual = read("surface", "p", source=1, wavelet=wavelet, T_max=500 * u.ms)
        assert actual.sizes["time"] == expected.sizes["time"]
        assert float(actual.time[-1]) == pytest.approx(float(expected.time[-1]))

    window = traces.store.CosineWindow(100 * u.ms, 0.4 * u.s, 50 * u.ms)
    np.testing.assert_array_equal(
        window.values, traces.store.CosineWindow(0.1, 0.4, 0.05).values
    )
    with pytest.raises(ValueError, match="compatible with s"):
        traces.td("surface", "p", source=1, wavelet=wavelet, T_max=1 * u.Hz)
