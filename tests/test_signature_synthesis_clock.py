"""Time synthesis puts in-solve source signatures on the synthesis clock."""

import json
import warnings

import h5py
import numpy as np
import pytest

from frequensolve.seismic import (
    Acquisition,
    AirgunSignature,
    GainDelay,
    SampledWavelet,
    SourceGeometry,
    SourceSignature,
)
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.jobs.artifacts import TraceManifest
from frequensolve.units import ureg as u
from frequensolve.util.mixins import ExportContext

# Solved frequencies 1..50 Hz: the synthesis clock is 10 ms.
FREQUENCY = np.arange(1.0, 51.0)


def _pulse(dt):
    t = np.arange(0.0, 0.5, dt)
    return np.exp(-(((t - 0.05) / 0.008) ** 2))


def _signals():
    airgun = AirgunSignature.from_wavelet(
        SampledWavelet(_pulse(1e-3), dt=1e-3),
        strength=20 * u.bar * u.m,
        measure="peak",
        ghost="excluded",
    ).volume_rate()
    recorded = SampledWavelet(_pulse(2e-3), dt=2e-3) * GainDelay(delay=0.1)
    return {1: airgun, 2: recorded, 3: GainDelay(gain=2.0, delay=0.05)}


def _write_traces(path, spectra, signature_hash=None):
    """Write a unit-response trace store holding ``spectra`` per shot."""

    with h5py.File(path, "w") as h5:
        strings = h5py.string_dtype()
        h5["frequency"] = FREQUENCY
        h5["laplace"] = np.zeros(FREQUENCY.size)
        h5["survey/packed_layout_kind"] = np.asarray(
            ["packed_frequency_trace_v1"], dtype=strings
        )
        if signature_hash is not None:
            h5["survey/source_signature_hash"] = np.asarray(
                [signature_hash], dtype=strings
            )
        # (frequency, receiver, component, shot, complex)
        data = np.zeros((FREQUENCY.size, 1, 1, len(spectra), 2), dtype="f8")
        for shot, values in enumerate(spectra):
            data[:, 0, 0, shot, 0] = values.real
            data[:, 0, 0, shot, 1] = values.imag
        ds = h5.create_dataset("r", data=data)
        ds.attrs["dims"] = ["receiver", "component", "shot", "frequency"]
        ds.attrs["component"] = ["p"]
        ds.attrs["shot"] = np.arange(1, len(spectra) + 1)
        ds.attrs["receiver"] = [1]
    return path


def _job_dataset(tmp_path, path, simulation):
    opened = TraceDataset.open(path).manifest
    return TraceDataset.from_manifest(
        TraceManifest(
            files=[path],
            frequencies=opened.frequencies,
            laplace=opened.laplace,
            groups=["r"],
            simulation=simulation,
            result_path=tmp_path,
            output_path=tmp_path,
            project_path=tmp_path,
            pack=opened.pack,
        )
    )


@pytest.fixture
def solved(tmp_path):
    """Traces as Sauce writes them for a job with an in-solve signature map."""

    signals = _signals()
    acquisition = Acquisition(
        source_geometry=SourceGeometry.points(
            kind="scalar", coords=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
        ),
        source_signature=SourceSignature(signals, frequencies=FREQUENCY),
    )
    payload = acquisition.to_fs(ExportContext(tmp_path))
    simulation = tmp_path / "simulation.json"
    simulation.write_text(json.dumps({"Acquisition": payload}))
    signature_hash = payload["source_signature"]["hash"]
    spectra = [signals[shot].at_frequencies(FREQUENCY) for shot in (1, 2, 3)]
    path = _write_traces(tmp_path / "solved.h5", spectra, signature_hash)
    return signals, path, simulation


def test_in_solve_signatures_synthesize_like_read_time_responses(tmp_path, solved):
    signals, path, simulation = solved
    traces = _job_dataset(tmp_path, path, simulation)
    unit = _write_traces(tmp_path / "unit.h5", [np.ones(FREQUENCY.size)])
    reference = _job_dataset(tmp_path, unit, tmp_path / "missing.json")
    for shot, signal in signals.items():
        expected = reference.td("r", "p", 1, signal).values
        actual = traces.td("r", "p", shot).values
        assert np.abs(expected).max() > 0
        np.testing.assert_allclose(actual, expected, atol=1e-6 * np.abs(expected).max())


def test_signature_clock_scale_survives_older_artifacts(tmp_path, solved):
    signals, path, simulation = solved
    reference = json.loads(simulation.read_text())["Acquisition"]["source_signature"]
    with h5py.File(tmp_path / reference["file"], "a") as h5:
        del h5["signal_continuous_scale"]
    traces = _job_dataset(tmp_path, path, simulation)
    unit = _job_dataset(
        tmp_path,
        _write_traces(tmp_path / "unit.h5", [np.ones(FREQUENCY.size)]),
        tmp_path / "missing.json",
    )
    np.testing.assert_allclose(
        traces.td("r", "p", 1).values,
        unit.td("r", "p", 1, signals[1]).values,
        rtol=1e-6,
        atol=1e-9,
    )


def test_standalone_store_warns_that_the_signature_clock_is_unknown(solved):
    _, path, _ = solved
    with pytest.warns(UserWarning, match="in-solve source signature"):
        TraceDataset.open(path).td("r", "p", 1)


def _record_scales(path, signals, unresolved=None):
    """Add the per-source clock scales Sauce copies into the trace store."""

    scales = [
        np.nan if signals[k].continuous_scale is None else signals[k].continuous_scale
        for k in sorted(signals)
    ]
    with h5py.File(path, "a") as h5:
        h5["survey/sources/source_id"] = np.arange(1, len(scales) + 1, dtype="i4")
        dataset = h5.create_dataset(
            "survey/source_signature_continuous_scale", data=np.asarray(scales)
        )
        dataset.attrs["units"] = "s"
        if unresolved is not None:
            dataset.attrs["unresolved_sources"] = np.asarray(unresolved, dtype="i4")
            dataset.attrs["unresolved_reason"] = "members on different clocks"


def test_standalone_store_uses_the_recorded_signature_clock(tmp_path, solved):
    signals, path, simulation = solved
    _record_scales(path, signals)
    unit = _job_dataset(
        tmp_path,
        _write_traces(tmp_path / "unit.h5", [np.ones(FREQUENCY.size)]),
        tmp_path / "missing.json",
    )
    standalone = TraceDataset.open(path)
    job = _job_dataset(tmp_path, path, simulation)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for shot, signal in signals.items():
            expected = unit.td("r", "p", 1, signal).values
            peak = np.abs(expected).max()
            assert peak > 0
            for traces in (standalone, job):
                np.testing.assert_allclose(
                    traces.td("r", "p", shot).values, expected, atol=1e-6 * peak
                )


def test_recorded_signature_clock_needs_no_artifact(tmp_path, solved):
    signals, path, simulation = solved
    _record_scales(path, signals)
    reference = json.loads(simulation.read_text())["Acquisition"]["source_signature"]
    (tmp_path / reference["file"]).unlink()
    unit = _job_dataset(
        tmp_path,
        _write_traces(tmp_path / "unit.h5", [np.ones(FREQUENCY.size)]),
        tmp_path / "missing.json",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = _job_dataset(tmp_path, path, simulation).td("r", "p", 1).values
    expected = unit.td("r", "p", 1, signals[1]).values
    np.testing.assert_allclose(actual, expected, atol=1e-6 * np.abs(expected).max())


def test_unresolved_encoded_source_warns_without_job_advice(solved):
    signals, path, _ = solved
    _record_scales(path, signals, unresolved=[2])
    traces = TraceDataset.open(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traces.td("r", "p", 1)
    with pytest.warns(UserWarning, match="members on different clocks") as record:
        traces.td("r", "p", 2)
    assert "from their job" not in str(record[0].message)
