"""SEG-Y export headers: per-shot records, receiver subsets and precision."""

import json

import numpy as np
import pytest
import xarray as xr

import frequensolve.seismic.trace_record  # noqa: F401


def _simulation(tmp_path):
    simulation = {
        "Acquisition": {
            "schema": "fs-acquisition-2",
            "source_geometry": {
                "_type": "Inline",
                "kind": "scalar",
                "sources": [
                    {
                        "name": "a",
                        "coordinates": {"value": [0.5, 0.012], "units": "km"},
                    },
                    {
                        "name": "b",
                        "coordinates": {"value": [0.7, 0.012], "units": "km"},
                    },
                ],
            },
            "receiver_groups": [
                {
                    "name": "line",
                    "device": {
                        "_type": "ReceiverNode",
                        "components": [{"name": "p", "field": "pressure"}],
                    },
                    "coordinates": {
                        "_type": "CoordsArray",
                        "value": [[100.0, 0.0], [200.0, 10.0], [300.0, 20.0]],
                        "units": "m",
                    },
                }
            ],
        }
    }
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(simulation), encoding="utf-8")
    return path


def _gather(tmp_path, source, *, time=None, receivers=(1, 2, 3)):
    time = np.arange(5) * 0.004 if time is None else time
    receivers = np.asarray(receivers)
    return xr.DataArray(
        np.ones((len(time), len(receivers))) * source,
        dims=("time", "receiver"),
        coords={"time": time, "receiver": receivers},
        attrs={
            "simulation": str(_simulation(tmp_path)),
            "project_path": str(tmp_path),
            "source_id": source,
            "receiver_group": "line",
        },
    )


def test_each_shot_is_its_own_field_record(tmp_path):
    segyio = pytest.importorskip("segyio")
    records = []
    for source in (1, 2):
        out = _gather(tmp_path, source).fs.to_segy(tmp_path / f"shot{source}.sgy")
        with segyio.open(str(out), ignore_geometry=True) as sgy:
            records.append({int(h[segyio.TraceField.FieldRecord]) for h in sgy.header})
            if source == 2:
                assert sgy.header[0][segyio.TraceField.SourceX] == 700
    assert records == [{1}, {2}]


def test_receiver_subsets_and_gather_positions_export_as_read(tmp_path):
    segyio = pytest.importorskip("segyio")
    gather = _gather(tmp_path, 1).sel(receiver=[2, 3])
    with segyio.open(
        str(gather.fs.to_segy(tmp_path / "subset.sgy")), ignore_geometry=True
    ) as sgy:
        assert sgy.tracecount == 2
        assert [h[segyio.TraceField.TraceNumber] for h in sgy.header] == [2, 3]
        assert [h[segyio.TraceField.GroupX] for h in sgy.header] == [200, 300]

    # Gather positions (here DAS-like centres in metres) take precedence.
    centred = gather.assign_coords(
        x=("receiver", [200.25, 300.25], {"units": "m"}),
        z=("receiver", [12.5, 22.5], {"units": "m"}),
    )
    with segyio.open(
        str(centred.fs.to_segy(tmp_path / "centred.sgy")), ignore_geometry=True
    ) as sgy:
        header = sgy.header[0]
        assert header[segyio.TraceField.SourceGroupScalar] == -100
        assert header[segyio.TraceField.ElevationScalar] == -100
        assert header[segyio.TraceField.GroupX] == 20025
        assert header[segyio.TraceField.ReceiverGroupElevation] == 1250
        assert header[segyio.TraceField.SourceX] == 50000
        assert header[segyio.TraceField.SourceDepth] == 1200


def test_sample_interval_and_fractional_delay_are_preserved(tmp_path):
    segyio = pytest.importorskip("segyio")
    # 0.1 + 0.2-style float noise must not lose a microsecond.
    time = -0.1 + np.arange(6) * (0.1 + 0.2 - 0.3 + 0.005)
    late = _gather(tmp_path, 1, time=time - 0.0004).fs.to_segy(tmp_path / "late.sgy")
    with segyio.open(str(late), ignore_geometry=True) as sgy:
        assert sgy.header[0][segyio.TraceField.DelayRecordingTime] == -1004
        assert sgy.header[0][segyio.TraceField.ScalarTraceHeader] == -10
    out = _gather(tmp_path, 1, time=time).fs.to_segy(tmp_path / "shot.sgy")
    with segyio.open(str(out), ignore_geometry=True) as sgy:
        assert sgy.bin[segyio.BinField.Interval] == 5000
        assert sgy.header[0][segyio.TraceField.DelayRecordingTime] == -100


def test_inexact_delay_warns_and_rounds_within_the_header_range(tmp_path):
    segyio = pytest.importorskip("segyio")
    time = 12.34565 + np.arange(6) * 0.005
    with pytest.warns(RuntimeWarning, match="cannot hold t0"):
        out = _gather(tmp_path, 1, time=time).fs.to_segy(tmp_path / "rounded.sgy")
    with segyio.open(str(out), ignore_geometry=True) as sgy:
        assert sgy.header[0][segyio.TraceField.DelayRecordingTime] == 12346
        assert sgy.header[0][segyio.TraceField.ScalarTraceHeader] == 0
