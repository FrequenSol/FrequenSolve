"""Physical trace, spectral and spatial units across imaging input formats."""

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging._observed_store import observed_vector_values
from frequensolve.imaging.data import DataSpace, ObservedGroup, _DataSegment
from frequensolve.imaging.statistics import mesh_grid_sampling
from frequensolve.seismic.traces import TraceDataset
from frequensolve.solver_warnings import SolverWarning
from tests.imaging_fakes import layered_simulation
from tests.test_trace_pack_manifest import _write_segment

pytestmark = pytest.mark.unit


def model(tmp_path, unit="Pa"):
    sim = layered_simulation(
        tmp_path, sources=1, groups=("surface",), receivers=2, save=False
    )
    sim.acquisition.receiver_groups[0].device.components[0].units = unit
    sim.save()
    return sim


def space(tmp_path, unit="Pa", f=(4.0,)):
    return DataSpace.from_simulation(model(tmp_path, unit), list(f))


@pytest.mark.parametrize("via", ["label", "dataset", "converted", "component"])
def test_amplitude_units(tmp_path, via):
    pa = space(tmp_path / "pa")
    kpa = space(tmp_path / "kpa", "kPa")
    x = kpa.unpack([1.0, 2.0])
    if via == "dataset":
        y = pa.pack(x)
    else:
        d = x["surface"]
        if via == "component":
            d.attrs.clear()
            d = d.assign_coords(units=("component", ["kPa"]))
        elif via == "label":
            d.attrs["units"] = "kPa"
        if via == "converted":
            file = fs.convert_traces(d, tmp_path / "traces.h5")
            y = observed_vector_values(pa, [ObservedGroup("surface", file)])
        else:
            y = pa.pack({"surface": d})
    np.testing.assert_array_equal(y, [1000.0, 2000.0])


@pytest.mark.parametrize("kind", ["label", "packed", "sparse"])
@pytest.mark.parametrize("laplace", [0.0, -0.2])
@pytest.mark.parametrize("precision", ["f4", "f8"])
def test_physical_frequency_rounding(tmp_path, kind, laplace, precision):
    x = space(tmp_path / "pa", f=[4.1 + 1j * laplace])
    f = float(np.asarray(4.1, dtype=precision))
    damping = float(np.asarray(laplace, dtype=precision))
    path = tmp_path / "segment.h5"
    if kind == "packed":
        _write_segment(path, value=17.0, frequency=f, dataset_number=1, laplace=damping)
        with TraceDataset.open(path) as tr:
            y = x.pack(tr)
    else:
        d = x.unpack([17.0, 17.0]).surface.assign_coords(frequency=[f + 1j * damping])
        if kind == "sparse":
            ref = fs.convert_traces(d, path)
            y = observed_vector_values(x, [ObservedGroup("surface", ref)])
        else:
            y = x.pack({"surface": d})
    np.testing.assert_allclose(y, [17.0, 17.0])


@pytest.mark.parametrize("axis", ["hz", "khz", "laplace", "different_damping"])
def test_spectral_labels(tmp_path, axis):
    x = space(tmp_path / "pa", f=[4.0 - 0.2j] if axis == "laplace" else [4.0])
    data = x.unpack([1.0, 2.0]).surface
    if axis in ["laplace", "different_damping"]:
        data = data.assign_coords(
            frequency=[4.0], laplace=("frequency", [-0.2], dict(units="Hz"))
        )
    else:
        hz = 4.0 if axis == "hz" else 0.004
        data = data.assign_coords(
            frequency=("frequency", [hz], dict(units="Hz" if axis == "hz" else "kHz"))
        )
    if axis == "different_damping":
        with pytest.raises(ValueError):
            x.pack({"surface": data})
    else:
        np.testing.assert_array_equal(x.pack({"surface": data}), [1.0, 2.0])


@pytest.mark.parametrize("unit", ["Pa", "kPa"])
def test_data_axis_identity(tmp_path, unit):
    x = space(tmp_path / "pa", unit)
    a = x.unpack([1.0, 2.0]).surface
    assert a.attrs["units"] == unit
    assert a.frequency.attrs["units"] == "Hz"
    np.testing.assert_array_equal(x.pack({"surface": a}), [1.0, 2.0])


def test_close_bins(tmp_path):
    x = space(tmp_path / "pa", f=[4.0, 4.00002])
    assert x.frequency_index(4.00002) == 1


def test_last_active_duplicate_wins_with_severe_warning(tmp_path):
    x = space(tmp_path / "pa")
    for vals in [[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]]:
        d = xr.DataArray(
            np.array(vals)[:, None],
            dims=("trace", "frequency"),
            coords={"frequency": [4.0], "receiver_id": ("trace", [1, 1, 2])},
        )
        ref = fs.convert_traces(
            d, tmp_path / "record.h5", component="p", overwrite=True
        )
        with pytest.warns(SolverWarning, match="Duplicate active") as caught:
            result = observed_vector_values(x, [ObservedGroup("surface", ref)])
        assert caught[0].message.severity == "severe"
        np.testing.assert_array_equal(result, [vals[1], vals[2]])


def coordinate_case(variant):
    grid = fs.CartesianGrid(
        n=[3, 3],
        x0=[0, 0],
        x1=[2, 2] if variant == "common" else [2, 2000],
        dims=["x", "z"],
        units="km" if variant == "common" else ["km", "m"],
    )
    controls = fs.CartesianGrid(
        n=[2, 2], x0=[0, 0], x1=[2, 2], dims=["x", "z"], units="km"
    )
    cs = im.ControlSpace(vp=im.GridParameters("vp", grid=controls))
    return grid, cs


@pytest.mark.parametrize("variant", ["common", "mixed"])
@pytest.mark.parametrize("use", ["control", "uncertainty", "metric"])
def test_grid_paths(variant, use):

    grid, space = coordinate_case(variant)
    if use == "control":
        field = space.ones().to_grid(grid, "vp")
        np.testing.assert_allclose(field, 1)
        assert field.z.attrs["units"] == ("km" if variant == "common" else "m")
    elif use == "uncertainty":

        class Native:
            def mesh_sampling(self, descr, points):
                np.testing.assert_allclose(points[-1], [2000, 2000])
                return None, np.ones(len(points), bool)

        mesh_grid_sampling(Native(), {}, grid, None)
    else:
        obj = im.SourceEnergy(
            {"vp": np.ones((3, 3))}, grid, quadrature_weights=np.ones((3, 3))
        )
        np.testing.assert_allclose(obj.bind(space).raw_diagonal, 2.25)


@pytest.mark.parametrize("mode", ["same", "converted", "wrong", "float32"])
@pytest.mark.parametrize("which", ["energy", "quadrature", "derivative"])
def test_metric_coordinates(mode, which):
    grid, space = coordinate_case("common")
    if mode == "float32":
        grid = fs.CartesianGrid(
            n=[21, 21], x0=[0, 0], x1=[2, 2], dims=["x", "z"], units="km"
        )
    x = np.linspace(0.0, 2.0, grid.n[0])
    values = np.ones(grid.shape)
    u = "m" if mode in ["converted", "wrong"] else "km"
    actual = x * 1000 if mode == "converted" else x
    if mode == "float32":
        actual = x.astype(np.float32)
    array = xr.DataArray(
        values,
        dims=("z", "x"),
        coords={"x": ("x", actual, {"units": u}), "z": ("z", x, {"units": "km"})},
    )

    def bind():
        opts = {}
        if which == "quadrature":
            opts["quadrature_weights"] = array
        if which == "derivative":
            opts["transform_derivative"] = {"vp": array}
        return im.SourceEnergy(
            {"vp": array if which == "energy" else values}, grid, **opts
        ).bind(space)

    if mode == "wrong":
        with pytest.raises(ValueError):
            bind()
    else:
        np.testing.assert_allclose(
            bind().raw_diagonal, values.size / 4 if which == "quadrature" else 1.0
        )


def test_component_units_follow_names_in_arrays_and_converted_traces(tmp_path):
    def velocity(units):
        segment = _DataSegment("surface", ("vz", "vx"), (1,), (1, 2), units)
        return DataSpace([4.0], [segment])

    traces = velocity(("mm/s", "m/s")).unpack([1, 2, 3, 4]).surface
    traces = traces.sel(component=["vx", "vz"])
    target = velocity(("m/s", "mm/s"))
    expected = [0.001, 0.002, 3000, 4000]
    np.testing.assert_allclose(target.pack({"surface": traces}), expected)
    path = fs.convert_traces(
        traces, tmp_path / "v.h5", component_map={"vz": 1, "vx": 2}
    )
    with h5py.File(path) as h5:
        assert h5["survey/components/units"].size == 2
    np.testing.assert_allclose(
        observed_vector_values(target, [ObservedGroup("surface", path)]), expected
    )


def test_inactive_duplicate_preserves_active_sample(tmp_path):
    traces = xr.DataArray(
        [[4.0], [9.0], [2.0]],
        dims=("trace", "frequency"),
        coords={"frequency": [4.0], "receiver_id": ("trace", [1, 1, 2])},
    )
    path = fs.convert_traces(traces, tmp_path / "active.h5", component="p")
    with h5py.File(path, "r+") as h5:
        h5["survey/traces/active"][1] = 0
    result = observed_vector_values(
        space(tmp_path / "target"), [ObservedGroup("surface", path)]
    )
    np.testing.assert_array_equal(result, [4, 2])


def _read_sizes(monkeypatch, path):
    read = h5py.Dataset.__getitem__
    sizes = []

    def record(dataset, index):
        value = read(dataset, index)
        if dataset.name.startswith(path) and np.size(value):
            sizes.append(np.size(value))
        return value

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    return sizes


def test_one_packed_read_across_sources(monkeypatch, tmp_path):
    path = tmp_path / "many_sources.h5"
    _write_segment(path, value=17.0, frequency=4.0, dataset_number=1)
    values = np.arange(8, dtype="f4").reshape(4, 1, 2)
    with h5py.File(path, "r+") as h5:
        del h5["survey/sources/source_id"]
        h5["survey/sources/source_id"] = np.arange(1, 5)
        name = "trace_data/surface/d00000001"
        del h5[name]
        h5[name] = np.stack([values, np.zeros_like(values)], axis=-1)
        h5[name].attrs.update(
            dims=["receiver", "component", "source"],
            layout_kind=["dense_trace_v1"],
            component=["p"],
            units=["kPa"],
        )
    target = DataSpace(
        [4.0], [_DataSegment("surface", ("p",), (1, 2, 3, 4), (1, 2), ("Pa",))]
    )
    sizes = _read_sizes(monkeypatch, "/trace_data/")
    with TraceDataset.open(path) as tr:
        result = target.pack(tr)
    np.testing.assert_array_equal(result, 1000 * values.ravel())
    assert sizes == [2 * values.size]


@pytest.mark.parametrize("bins", [[5, 4, 3, 2, 1], [5, 4, 1]])
def test_converted_reads_only_adjacent_requested_bins(monkeypatch, tmp_path, bins):
    values = np.arange(40, dtype="f4").reshape(8, 5)
    data = xr.DataArray(
        values,
        dims=("receiver", "frequency"),
        coords={"frequency": np.arange(1.0, 6.0)},
    )
    path = fs.convert_traces(data, tmp_path / "band.h5", component="p")
    target = DataSpace(
        bins, [_DataSegment("surface", ("p",), (1,), tuple(range(1, 9)))]
    )
    sizes = _read_sizes(monkeypatch, "/data/frequency/value")
    result = observed_vector_values(target, [ObservedGroup("surface", path)])
    np.testing.assert_array_equal(result, values.T[np.asarray(bins) - 1].ravel())
    assert sizes == ([80] if len(bins) == 5 else [16, 32])


def test_cached_and_transformed_traces_scale_once(tmp_path):
    data = xr.DataArray(
        np.arange(16.0).reshape(2, 8),
        dims=("receiver", "time"),
        coords={"time": np.arange(8) * 0.01},
        attrs={"units": "kPa"},
    )
    path = fs.convert_traces(
        data, tmp_path / "mixed.h5", component="p", frequencies=[4.0]
    )
    target = space(tmp_path / "pa", f=[4.0, 6.0])
    result = observed_vector_values(target, [ObservedGroup("surface", path)])
    kernel = np.exp(-2j * np.pi * data.time.values[:, None] * [4.0, 6.0])
    np.testing.assert_allclose(
        result, 1000 * (data.values @ kernel).T.ravel(), rtol=1.0e-6
    )


def test_high_frequency_does_not_mask_damping(tmp_path):
    target = space(tmp_path / "pa", f=[1000.0])
    data = target.unpack([1, 2]).surface.assign_coords(frequency=[1000.0 - 0.00001j])
    with pytest.raises(ValueError):
        target.pack({"surface": data})
