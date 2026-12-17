"""Receiver positions, DAS gauge centres and one trace idiom for gathers."""

import json

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.seismic.trace_geometry import (
    fiber_channel_centres,
    receiver_position_coords,
)
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.jobs.artifacts import TraceManifest
from frequensolve.units import ureg as u
from tests.test_transient import commit, job_at

N_RECEIVER = 4
X = np.array([100.0, 150.0, 200.0, 250.0])
Z = np.array([5.0, 5.0, 6.0, 7.0])


def _store(path, *, group="line", coordinates=None):
    """Write a small packed frequency trace store with receiver positions."""

    frequency = np.arange(1.0, 9.0)
    coordinates = np.vstack([X, Z]) if coordinates is None else coordinates
    with h5py.File(path, "w") as h5:
        h5["frequency"] = frequency
        h5["laplace"] = np.zeros(frequency.size)
        strings = h5py.string_dtype()
        h5["survey/packed_layout_kind"] = np.asarray(
            ["packed_frequency_trace_v1"], dtype=strings
        )
        data = np.zeros((frequency.size, 1, 1, coordinates.shape[1], 2), dtype="f4")
        data[..., 0] = np.arange(coordinates.shape[1])
        ds = h5.create_dataset(group, data=data)
        ds.attrs["dims"] = ["shot", "component", "receiver", "frequency"]
        ds.attrs["component"] = ["p"]
        ds.attrs["shot"] = [1]
        base = f"survey/receiver_groups/{group}/receivers"
        h5[f"{base}/receiver_id"] = np.arange(1, coordinates.shape[1] + 1)
        h5[f"{base}/coordinates"] = coordinates
        h5[f"{base}/coordinates"].attrs["coord"] = np.asarray(["x", "z"], dtype=strings)
        h5[f"{base}/coordinates"].attrs["units"] = np.asarray(["m"], dtype=strings)
    return path


def _assert_positions(gather, x=X, z=Z):
    np.testing.assert_allclose(gather["x"].values, x)
    np.testing.assert_allclose(gather["z"].values, z)
    assert gather["x"].dims == ("receiver",)
    assert gather["x"].attrs["units"] == "m"
    assert gather["z"].attrs["long_name"] == "Z"


def test_frequency_domain_layout_and_positions_are_stable(tmp_path):
    traces = TraceDataset.open(_store(tmp_path / "traces.h5"))
    raw = traces.open_frequency_domain("line")
    assert raw.dims == ("frequency", "source", "component", "receiver", "complex")
    np.testing.assert_array_equal(raw["receiver"], np.arange(1, N_RECEIVER + 1))
    _assert_positions(raw)
    # Positions follow label selections.
    np.testing.assert_allclose(raw.sel(receiver=[2, 4])["x"], X[[1, 3]])


def test_frequency_and_time_gathers_carry_receiver_positions(tmp_path):
    traces = TraceDataset.open(_store(tmp_path / "traces.h5"))
    _assert_positions(traces.fd("line", "p", source=1))
    gather = traces.td("line", "p", source=1, wavelet=fs.RickerWavelet(f=2.0))
    _assert_positions(gather)
    assert gather["time"].attrs["units"] == "s"
    assert gather["time"].attrs["long_name"] == "Time"


def test_gathers_without_stored_positions_keep_receiver_numbers(tmp_path):
    path = _store(tmp_path / "traces.h5")
    with h5py.File(path, "a") as h5:
        del h5["survey/receiver_groups/line/receivers/coordinates"]
    gather = TraceDataset.open(path).td(
        "line", "p", source=1, wavelet=fs.RickerWavelet(f=2.0)
    )
    assert "x" not in gather.coords
    np.testing.assert_array_equal(gather["receiver"], np.arange(1, N_RECEIVER + 1))


def _well_fiber(acquisition, coords, **device):
    das = fs.ReceiverFiber(name="das", **device)
    das.add_component("strain_rate", "elastic:strain_rate")
    acquisition.add_receiver_group("well_das", das, coords=coords)
    return acquisition.receiver_groups[-1]


def test_das_channels_report_gauge_centres_and_distance_along_the_fiber():
    group = _well_fiber(
        fs.Acquisition(),
        [[1.0, 0.02], [1.0, 0.62]] * u.km,
        gauge_length=10 * u.m,
        channel_spacing=5 * u.m,
    )
    # Solver stores give the gauge starts: z = 20, 25, ..., 610 m.
    starts = np.column_stack([np.full(119, 1000.0), 20.0 + 5.0 * np.arange(119)])
    centres, distance = fiber_channel_centres(starts, "m", group)
    np.testing.assert_allclose(centres[:, 1], 25.0 + 5.0 * np.arange(119))
    np.testing.assert_allclose(centres[:, 0], 1000.0)
    np.testing.assert_allclose(distance, 5.0 + 5.0 * np.arange(119))

    coords = receiver_position_coords(
        starts, axes=["x", "z"], units="m", receiver_group=group
    )
    assert set(coords) == {"x", "z", "distance"}
    assert coords["z"][2]["description"] == "DAS gauge centre"
    assert coords["distance"][2]["units"] == "m"


def test_das_centres_follow_a_curved_fiber():
    radius, spacing = 300.0, 5.0
    build = np.deg2rad(np.linspace(0.0, 80.0, 41))
    path = np.vstack(
        [
            [1.4, 0.0],
            np.column_stack(
                [1.4 + 0.3 * (1 - np.cos(build)), 0.15 + 0.3 * np.sin(build)]
            ),
        ]
    )
    group = _well_fiber(
        fs.Acquisition(), path * u.km, gauge_length=10 * u.m, channel_spacing=5 * u.m
    )

    def point(s):
        if s <= 150.0:
            return [1400.0, s]
        angle = (s - 150.0) / radius
        return [1400.0 + radius * (1 - np.cos(angle)), 150.0 + radius * np.sin(angle)]

    arc = spacing * np.arange(112)
    starts = np.array([point(s) for s in arc])
    centres, distance = fiber_channel_centres(starts, "m", group)
    exact = np.array([point(s + 5.0) for s in arc])
    # Interior centres are stored starts; the last one continues its segment.
    np.testing.assert_allclose(centres[:-1], exact[:-1], atol=1e-9)
    assert np.abs(centres[-1] - exact[-1]).max() < 0.1
    np.testing.assert_allclose(distance, arc + 5.0)


def test_das_positions_stay_gauge_starts_when_the_convention_is_unconfirmed():
    group = _well_fiber(
        fs.Acquisition(),
        [[1.0, 0.02], [1.0, 0.62]] * u.km,
        gauge_length=10 * u.m,
        channel_spacing=5 * u.m,
    )
    shifted = np.column_stack([np.full(10, 1000.0), 25.0 + 5.0 * np.arange(10)])
    assert fiber_channel_centres(shifted, "m", group) is None
    coords = receiver_position_coords(
        shifted, axes=["x", "z"], units="m", receiver_group=group
    )
    assert "distance" not in coords
    assert coords["z"][2]["description"] == "DAS gauge start"
    np.testing.assert_allclose(coords["z"][1], shifted[:, 1])

    helix = _well_fiber(
        fs.Acquisition(),
        [[1.0, 0.02], [1.0, 0.62]] * u.km,
        gauge_length=10 * u.m,
        radius=0.05 * u.m,
        pitch=1 * u.m,
    )
    starts = np.column_stack([np.full(10, 1000.0), 20.0 + 10.0 * np.arange(10)])
    assert fiber_channel_centres(starts, "m", helix) is None


def test_trace_store_reports_das_centres_from_the_simulation(tmp_path):
    acquisition = fs.Acquisition()
    group = _well_fiber(
        acquisition,
        [[0.1, 0.02], [0.1, 0.06]] * u.km,
        gauge_length=10 * u.m,
        channel_spacing=10 * u.m,
    )
    simulation = tmp_path / "simulation.json"
    simulation.write_text(
        json.dumps({"Acquisition": {"receiver_groups": [group.to_fs()]}})
    )
    starts = np.vstack([np.full(N_RECEIVER, 100.0), 20.0 + 10.0 * np.arange(4)])
    path = _store(tmp_path / "traces.h5", group="well_das", coordinates=starts)
    opened = TraceDataset.open(path).manifest
    manifest = TraceManifest(
        files=[path],
        frequencies=opened.frequencies,
        laplace=opened.laplace,
        groups=["well_das"],
        simulation=simulation,
        result_path=tmp_path,
        output_path=tmp_path,
        project_path=tmp_path,
        pack=opened.pack,
    )
    gather = TraceDataset.from_manifest(manifest).td(
        "well_das", "p", source=1, wavelet=fs.RickerWavelet(f=2.0)
    )
    np.testing.assert_allclose(gather["z"], 25.0 + 10.0 * np.arange(4))
    np.testing.assert_allclose(gather["distance"], 5.0 + 10.0 * np.arange(4))


def _add_transient_positions(job, payload):
    meta = job._result_path / "metadata.h5"
    with h5py.File(meta, "a") as h5:
        name = "survey/receiver_groups/pressure/receivers/coordinates"
        h5[name] = np.array([[10.0, 20.0], [3.0, 3.0]])
        h5[name].attrs["coord"] = np.asarray(["x", "z"], dtype=h5py.string_dtype())
        h5[name].attrs["units"] = np.asarray(["m"], dtype=h5py.string_dtype())
    record = next(a for a in payload["artifacts"] if a["id"] == "metadata")
    record["bytes"] = meta.stat().st_size
    job.result_manifest_file.write_text(json.dumps(payload))


def test_transient_gathers_carry_positions_and_open_like_frequency_runs(tmp_path):
    job = job_at(
        tmp_path,
        outputs=fs.TraceOutput(),
        output_schedule=fs.TimeOutput(times=[0.2, 0.7]),
    )
    _add_transient_positions(job, commit(job))

    traces = TraceDataset.from_job(job)
    assert type(traces).__name__ == "TransientDataset"
    gather = traces.time_domain("pressure", component="p", source="shot")
    np.testing.assert_allclose(gather["x"], [10.0, 20.0])
    assert gather["x"].attrs["units"] == "m"
    assert gather["z"].attrs["description"] == "receiver position"
    with pytest.raises(ValueError, match="upscale must be 1"):
        TraceDataset.from_job(job, upscale=2)
