"""Selecting trace gathers by the source names given to the acquisition."""

import h5py
import numpy as np
import pytest

from frequensolve.seismic.traces import TraceDataset
from frequensolve.seismic.wavelet import RickerWavelet


def _write_two_source_traces(path, *, names=None, generated=None):
    """Write a packed dense trace file with two source records (ids 7 and 8)."""

    string_dtype = h5py.string_dtype(encoding="utf-8")
    frequencies = np.array([0.0, 1.0, 2.0, 3.0])
    data = np.zeros((frequencies.size, 2, 1, 3, 2), dtype=np.float32)
    data[:, 0, 0, :, 0] = 1.0  # source 7
    data[:, 1, 0, :, 0] = 2.0  # source 8
    with h5py.File(path, "w") as h5:
        h5.create_dataset("frequency", data=frequencies)
        h5.create_dataset(
            "survey/packed_layout_kind",
            data=np.array(["packed_frequency_trace_v1"], dtype=string_dtype),
        )
        ids = h5.create_dataset(
            "survey/sources/source_id", data=np.array([7, 8], dtype=np.int32)
        )
        if names is not None:
            h5.create_dataset(
                "survey/sources/source_name", data=np.array(names, dtype=string_dtype)
            )
        if generated is not None:
            prefix, separator, width = generated
            ids.attrs["name_encoding"] = "integer_suffix_v1"
            ids.attrs["name_prefix"] = prefix
            ids.attrs["name_separator"] = separator
            ids.attrs["name_integer_width"] = np.int32(width)
        dset = h5.create_dataset("surface", data=data)
        dset.attrs["dims"] = ["receiver", "component", "shot", "frequency"]
        dset.attrs["layout_kind"] = ["dense_trace_v1"]
        dset.attrs["receiver"] = np.array([1, 2, 3], dtype=np.int32)
        dset.attrs["component"] = np.array(["p"], dtype=string_dtype)
        dset.attrs["shot"] = np.array([7, 8], dtype=np.int32)


def test_trace_readers_select_sources_by_name(tmp_path):
    path = tmp_path / "traces.h5"
    _write_two_source_traces(path, names=["near", "far"])
    traces = TraceDataset.open(path)
    wavelet = RickerWavelet(f=1.0)

    assert traces.sources("surface").tolist() == [7, 8]
    assert traces.source_names("surface") == ["near", "far"]

    by_name = traces.td("surface", "p", source="far", wavelet=wavelet)
    by_id = traces.td("surface", "p", source=8, wavelet=wavelet)
    np.testing.assert_array_equal(by_name.values, by_id.values)
    assert by_name.attrs["source_id"] == 8
    assert by_name.attrs["source_name"] == "far"
    assert by_id.attrs["source_name"] == "far"

    np.testing.assert_array_equal(
        traces.ld("surface", "p", source="near", wavelet=wavelet).values,
        traces.ld("surface", "p", source=7, wavelet=wavelet).values,
    )
    for read in (traces.fd, traces.frequency_domain):
        gather = read("surface", "p", source="far")
        np.testing.assert_array_equal(gather.values.real, 2.0)
        assert gather.attrs["source_id"] == 8

    with pytest.raises(KeyError, match="middle"):
        traces.td("surface", "p", source="middle", wavelet=wavelet)


def test_trace_summary_shows_stored_source_names(tmp_path):
    path = tmp_path / "traces.h5"
    _write_two_source_traces(path, names=["near", "far"])

    summary = str(TraceDataset.open(path).summary)

    assert "7 - 8 (near, far)" in summary


def test_generated_source_names_select_without_changing_summary(tmp_path):
    path = tmp_path / "traces.h5"
    _write_two_source_traces(path, generated=("source", "_", 6))
    traces = TraceDataset.open(path)

    assert traces.source_names("surface") == ["source_000007", "source_000008"]
    gather = traces.fd("surface", "p", source="source_000008")
    np.testing.assert_array_equal(gather.values.real, 2.0)
    assert "(" not in str(traces.summary).splitlines()[2]


def test_unnamed_trace_files_keep_id_selection(tmp_path):
    path = tmp_path / "traces.h5"
    _write_two_source_traces(path)
    traces = TraceDataset.open(path)

    assert traces.source_names("surface") == [None, None]
    np.testing.assert_array_equal(traces.fd("surface", "p", source=7).values.real, 1.0)
    with pytest.raises(KeyError, match="no source names"):
        traces.fd("surface", "p", source="near")


def test_summary_aligns_channels_and_reports_only_uniform_windows(tmp_path):
    path = tmp_path / "traces.h5"
    _write_two_source_traces(path)
    summary = str(TraceDataset.open(path).summary)
    assert "\t" not in summary
    assert "Components   p\n" in summary
    assert "Δf=1 Hz" in summary
    assert "Window       0 - 1 s" in summary

    with h5py.File(path, "r+") as h5:
        h5["frequency"][-1] = 5.0
    irregular = str(TraceDataset.open(path).summary)
    assert "0 - 5 Hz (4 samples)" in irregular
    assert "Δf" not in irregular
    assert "Window" not in irregular
