"""Multi-shot SEG-Y export and the first-sample time of SEG-Y conversion."""

import json

import h5py
import numpy as np
import pytest
import xarray as xr

from frequensolve.seismic.trace_conversion import convert_traces, write_segy
from frequensolve.units import ureg

segyio = pytest.importorskip("segyio")


def _gathers(tmp_path, t0=0.0):
    simulation = {
        "Acquisition": {
            "schema": "fs-acquisition-2",
            "source_geometry": {
                "_type": "Inline",
                "kind": "scalar",
                "sources": [
                    {"name": f"s{i}", "coordinates": {"value": [x, 5.0], "units": "m"}}
                    for i, x in enumerate([0.0, 50.0])
                ],
            },
            "receiver_groups": [
                {
                    "name": "surface",
                    "device": {
                        "_type": "ReceiverNode",
                        "components": [{"name": "p", "field": "pressure"}],
                    },
                    "coordinates": {
                        "_type": "CoordsArray",
                        "value": [[100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
                        "units": "m",
                    },
                }
            ],
        }
    }
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(simulation), encoding="utf-8")
    time = t0 + 0.002 * np.arange(4)
    return [
        xr.DataArray(
            np.arange(12, dtype=float).reshape(4, 3) + 100 * source,
            dims=("time", "receiver"),
            coords={"time": time, "receiver": [1, 2, 3]},
            attrs={
                "simulation": str(path),
                "project_path": str(tmp_path),
                "source_id": source,
                "receiver_group": "surface",
            },
        )
        for source in (1, 2)
    ]


def test_shots_are_field_records_and_receivers_are_channels(tmp_path):
    out = write_segy(_gathers(tmp_path), tmp_path / "line.sgy", units_in="m")

    with segyio.open(str(out), ignore_geometry=True) as sgy:
        fields = segyio.TraceField
        assert sgy.attributes(fields.FieldRecord)[:].tolist() == [1, 1, 1, 2, 2, 2]
        assert sgy.attributes(fields.TraceNumber)[:].tolist() == [1, 2, 3] * 2
        assert sgy.attributes(fields.TRACE_SEQUENCE_FILE)[:].tolist() == list(
            range(1, 7)
        )
        assert sgy.attributes(fields.SourceX)[:].tolist() == [0] * 3 + [50] * 3
        assert sgy.trace[4][1] == pytest.approx(204.0)  # shot 2, channel 2

    store = convert_traces(out, tmp_path / "observed.h5", component="p")
    with h5py.File(store) as h5:
        assert h5["survey/traces/source_id"][:].tolist() == [1, 1, 1, 2, 2, 2]
        assert h5["survey/traces/receiver_id"][:].tolist() == [1, 2, 3] * 2


def test_sub_millisecond_t0_round_trips_through_the_time_scalar(tmp_path):
    out = write_segy(_gathers(tmp_path, t0=-0.0125), tmp_path / "line.sgy")

    with segyio.open(str(out), ignore_geometry=True) as sgy:
        assert sgy.header[0][segyio.TraceField.DelayRecordingTime] == -125
        assert sgy.header[0][segyio.TraceField.ScalarTraceHeader] == -10
    store = convert_traces(out, tmp_path / "observed.h5", component="p")
    with h5py.File(store) as h5:
        assert h5["data/time/t0"][()] == pytest.approx(-0.0125)


def test_explicit_t0_overrides_segy_headers(tmp_path):
    out = write_segy(_gathers(tmp_path, t0=0.004), tmp_path / "line.sgy")

    for t0 in (-0.1, -100.0 * ureg.ms):
        store = convert_traces(
            out, tmp_path / "observed.h5", component="p", t0=t0, overwrite=True
        )
        with h5py.File(store) as h5:
            assert h5["data/time/t0"][()] == pytest.approx(-0.1)


def test_a_trace_dataset_writes_every_shot_of_its_group(tmp_path):
    from frequensolve.seismic.traces import TraceDataset

    gathers = {gather.attrs["source_id"]: gather for gather in _gathers(tmp_path)}
    requests = []

    class Recorded(TraceDataset):
        groups = ["surface"]

        def components(self, group):
            return ["p"]

        def sources(self, group):
            return [2, 1]

        def td(self, group, component, source, wavelet=None, **kwargs):
            requests.append((group, component, source, kwargs.get("T_max")))
            return gathers[source]

    dataset = object.__new__(Recorded)
    out = write_segy(dataset, tmp_path / "line.sgy", units_in="m", T_max=0.004)

    assert requests == [("surface", "p", 2, 0.004), ("surface", "p", 1, 0.004)]
    with segyio.open(str(out), ignore_geometry=True) as sgy:
        assert (
            sgy.attributes(segyio.TraceField.FieldRecord)[:].tolist()
            == [2] * 3 + [1] * 3
        )
        assert len(sgy.samples) == 3


def test_bare_coordinates_default_to_the_sdk_length_like_one_shot(tmp_path):
    gathers = _gathers(tmp_path)
    path = tmp_path / "simulation.json"
    simulation = json.loads(path.read_text(encoding="utf-8"))
    acquisition = simulation["Acquisition"]
    for source in acquisition["source_geometry"]["sources"]:
        source["coordinates"] = source["coordinates"]["value"]
    del acquisition["receiver_groups"][0]["coordinates"]["units"]
    path.write_text(json.dumps(simulation), encoding="utf-8")

    def receiver_x(file):
        with segyio.open(str(file), ignore_geometry=True) as sgy:
            header = sgy.header[0]
            scalar = header[segyio.TraceField.SourceGroupScalar] or 1
            value = header[segyio.TraceField.GroupX]
            return value / -scalar if scalar < 0 else value * scalar

    line = write_segy(gathers, tmp_path / "line.sgy")
    shot = gathers[0].fs.to_segy(tmp_path / "shot.sgy")
    assert receiver_x(line) == receiver_x(shot) == pytest.approx(100.0)


@pytest.mark.parametrize(
    "t0,encoded,scalar",
    [(32.767, 32767, 0), (-32.768, -32768, 0), (35.0, 3500, 10), (-36.5, -3650, 10)],
)
def test_large_signed_delay(tmp_path, t0, encoded, scalar):
    path = write_segy(_gathers(tmp_path, t0=t0), tmp_path / "line.sgy")
    with segyio.open(str(path), ignore_geometry=True) as f:
        assert np.all(f.attributes(segyio.TraceField.DelayRecordingTime)[:] == encoded)
        assert np.all(f.attributes(segyio.TraceField.ScalarTraceHeader)[:] == scalar)
    store = convert_traces(path, tmp_path / "data.h5", component="p")
    with h5py.File(store) as h5:
        assert h5["data/time/t0"][()] == pytest.approx(t0)


@pytest.mark.parametrize("t0", [32.768, -32.769])
def test_delay_that_cannot_be_scaled_is_rejected_before_writing(tmp_path, t0):
    path = tmp_path / "line.sgy"
    with pytest.raises(ValueError, match="t0"):
        write_segy(_gathers(tmp_path, t0=t0), path)
    assert not path.exists()
