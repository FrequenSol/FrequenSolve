"""Physical trace units and ordering across imaging readers."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging import _observed_store
from frequensolve.imaging.data import DataSpace, ObservedData
from frequensolve.seismic.traces import TraceDataset
from frequensolve.solver_warnings import SolverWarning
from tests.imaging_fakes import FakeImagingSite, layered_simulation
from tests.test_imaging_data import _elastic_simulation
from tests.test_trace_pack_manifest import _write_segment


@pytest.mark.parametrize("laplace", [0.0, -0.2])
@pytest.mark.parametrize("wrap", [False, True])
def test_observed_pressure_from_one_packed_bin(tmp_path, laplace, wrap):
    path = tmp_path / "generations/run/segment.h5"
    _write_segment(path, value=1.5, frequency=4.0, dataset_number=1, laplace=laplace)
    with h5py.File(path, "r+") as h:
        attrs = h["trace_data/surface/d00000001"].attrs
        attrs["component"] = ["p"]
        attrs["units"] = ["kPa"]
    sim = layered_simulation(tmp_path / "project", sources=1, receivers=2)
    site = FakeImagingSite(seed=7)
    site.observed = None
    with TraceDataset.open(path) as dataset:
        observed = ObservedData(dataset)
        assert observed.frequencies == [4 + 1j * laplace]
        problem = im.ImagingProblem(
            sim,
            controls=im.DepthProfile("vp", "sediment", count=4),
            observed=observed if wrap else path,
            frequencies=[4 + 1j * laplace],
            site=site,
        )
        np.testing.assert_allclose(problem.observed_vector().values, [1500, 1500])
        np.testing.assert_allclose(dataset.fd("surface", "p", source=1), 1.5)


@pytest.mark.parametrize("factor", [1, 1000])
def test_transient_recording_uses_each_simulations_length_and_pressure(
    tmp_path, monkeypatch, factor
):
    from tests.test_transient_fwi import TIME, WAVELET

    target = layered_simulation(tmp_path / "target", sources=1)
    survey = layered_simulation(tmp_path / "survey", sources=1, save=False)
    survey.units.defaults["length"] = "km"
    group = survey.acquisition.receiver_groups[0]
    group.coordinates.coordinates.values[:] /= factor
    group.device.components[0].units = "kPa"
    survey.save()
    obs = fs.TransientJob("observed", survey, time=TIME, source=WAVELET)
    traces = xr.DataArray(
        np.full((3, 101), 1.5),
        dims=("receiver", "time"),
        coords={"time": np.arange(101) * TIME.dt},
        attrs={"units": "kPa"},
    )
    monkeypatch.setattr(
        fs.TransientJob,
        "traces",
        property(
            lambda job: SimpleNamespace(
                open=lambda: SimpleNamespace(read=lambda name: traces)
            )
        ),
    )
    rtm = im.ExtendedImageJob.from_forward(
        fs.TransientJob("forward", target, time=TIME, source=WAVELET),
        grid=fs.CartesianGrid(x=[500, 1000], z=[300, 400], units="m"),
        shifts=im.HalfShifts(x=0),
        observed=obs,
    )
    if factor == 1:
        with pytest.raises(ValueError, match="different coordinates"):
            rtm._stage_observations(obs)
        return
    rtm._stage_observations(obs)
    with h5py.File(rtm.native_job._local_path / "inputs/eiv_traces.h5") as h:
        np.testing.assert_allclose(h["data/time/value"][:], 1500.0)
    np.testing.assert_allclose(traces, 1.5)


def test_dense_frequency_migration_aligns_stations_and_warns_on_shots(tmp_path):
    target = layered_simulation(tmp_path / "target")
    recorded = layered_simulation(tmp_path / "recorded", save=False)
    recorded.acquisition.source_geometry = fs.SourceGeometry.points(
        kind="scalar", coords=[[2000, 10], [1000, 10]], units="m"
    )
    coords = recorded.acquisition.receiver_groups[0].coordinates.coordinates.values
    coords[:] = coords[::-1].copy()
    recorded.save()
    template = fs.FrequencyDomainJob("template", target, [4.0])
    survey = fs.FrequencyDomainJob("survey", recorded, [4.0])
    with pytest.warns(SolverWarning, match="different physical shot") as caught:
        image = im.ExtendedImageJob.from_forward(
            template,
            observed=survey,
            grid=fs.CartesianGrid(x=[500, 1000], z=[300, 400], units="m"),
            shifts=im.HalfShifts(x=0),
        )
    assert caught[0].message.severity == "severe"
    receivers = image.native_job.effective_simulation.acquisition.receiver_groups
    np.testing.assert_array_equal(receivers[0].coordinates.get(None), coords)
    np.testing.assert_array_equal(
        target.acquisition.receiver_groups[0].coordinates.get(None), coords[::-1]
    )


def test_labelled_vector_round_trip_with_unequal_groups(tmp_path):
    sim = _elastic_simulation(tmp_path, groups=("line",))
    sim.acquisition.add_receiver_group(
        name="other",
        device=fs.ReceiverNode(
            components=[
                fs.ReceiverComponent(name=c, field="velocity") for c in ("vz", "vx")
            ]
        ),
        coords=np.array([[0.0, 0.0], [0.5, 0.0]]),
    )
    space = DataSpace.from_simulation(sim, [4.0, 6.0])
    values = np.arange(space.size, dtype=complex)
    ds = space.unpack(values)
    np.testing.assert_array_equal(space.pack(ds), values)
    reverse = ds.isel({dim: slice(None, None, -1) for dim in ds.dims})
    np.testing.assert_array_equal(space.pack(reverse), values)


@pytest.mark.parametrize("time", [True, False])
@pytest.mark.parametrize("regular", [True, False])
def test_inactive_rows_have_bounded_ordered_reads(tmp_path, regular, time):
    n = 32768
    rows = (
        np.arange(0, n, 2)
        if regular
        else np.flatnonzero(np.random.default_rng(33).random(n) < 0.5)
    )
    selection = _observed_store._row_selection(rows)
    if regular:
        assert selection == slice(0, n - 1, 2)
    data = np.arange(n * 4, dtype="f4").reshape((n, 4) if time else (n, 2, 2))
    with h5py.File(tmp_path / "store.h5", "w") as h:
        h["value"] = data
        values = _observed_store._read_rows(h["value"], selection, None if time else 1)
        np.testing.assert_array_equal(values, data[rows] if time else data[rows, 1, :])


def test_conversions_follow_named_components_and_preserve_original(tmp_path):
    sim = _elastic_simulation(tmp_path)
    group = sim.acquisition.receiver_groups[0]
    for component in group.device.components:
        component.units = "m/s"
    space = DataSpace.from_simulation(sim, [5.0])
    original = space.unpack(np.ones(space.size)).surface
    data = original.assign_coords(units=("component", ["mm/s", "km/s"])).sel(
        component=["vz", "vx"]
    )
    packed = space.pack({"surface": data})
    aligned = space.unpack(packed).surface
    np.testing.assert_allclose(aligned.sel(component="vx"), 0.001)
    np.testing.assert_allclose(aligned.sel(component="vz"), 1000.0)
    np.testing.assert_array_equal(data, 1.0)
    with pytest.raises(ValueError, match="Incompatible receiver units"):
        space.pack({"surface": data.assign_coords(units=("component", ["Pa", "m/s"]))})
