"""Acquisition inputs write the units of their angles and lengths.

Receivers, sources, boundary loadings, source mechanisms and fiber winding
angles in cylindrical, spherical and geographic systems: bare angles follow the
default angle (degrees unless the project or simulation sets another), every
written coordinate carries the units its solver reader takes, and a unit that
does not fit its axis is rejected naming the axis.
"""

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.geometry.frame import (
    CoordinateSystem,
    CoordinateValue,
    _frames_in_scope,
)
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.seismic.boundary_loadings import SurfacePressureLoading
from frequensolve.seismic.receivers import (
    CoordsArray,
    CoordsFromFile,
    CoordsGrid,
    ReceiverFiber,
    ReceiverGroup,
    ReceiverNode,
)
from frequensolve.seismic.sources import PointSource, SourceGeometry
from frequensolve.units import check_units, using_unit_defaults
from frequensolve.util.mixins import ExportContext
from frequensolve.util.store import SimulationStore

u = fs.ureg

WELL = CoordinateSystem(type="cylindrical", name="well")
EARTH = CoordinateSystem(type="geographic", name="earth")
RAD = {"angle": "rad"}


def _node():
    node = ReceiverNode()
    node.add_component(name="p", field="pressure")
    return node


def _group(coords, name="rcv"):
    return ReceiverGroup(name=name, device=_node(), coordinates=coords)


def _report(obj):
    return {entry.path: entry.assumed for entry in check_units(obj)}


# ---------------------------------------------------------------- receivers
@pytest.mark.parametrize(
    "defaults, expected",
    [(None, ["m", "deg", "m"]), (RAD, ["m", "rad", "m"])],
    ids=["degrees", "radians"],
)
def test_receiver_coordinates_write_one_unit_per_component(defaults, expected):
    coords = CoordinateValue([[100.0, 30.0, 5.0]], system="well")
    with using_unit_defaults(defaults), _frames_in_scope([WELL]):
        payload = _group(coords).to_fs()["coordinates"]
    assert payload["units"] == expected
    assert payload["value"] == [[100.0, 30.0, 5.0]]


def test_receiver_pint_components_keep_their_units():
    rows = [[100.0 * u.m, 30.0 * u.deg, 2.0 * u.km]]
    with _frames_in_scope([EARTH, WELL]):
        payload = _group(CoordinateValue(rows, system="well")).to_fs()
        unscoped = _group(rows).to_fs()
    assert payload["coordinates"]["units"] == ["m", "deg", "km"]
    assert payload["coordinates"]["value"] == [[100.0, 30.0, 2.0]]
    # Without a system the components still keep their own units.
    assert unscoped["coordinates"]["units"] == ["m", "deg", "km"]


def test_receiver_shared_unit_applies_to_length_axes_only():
    coords = CoordsArray(coordinates=np.array([[1.0, 45.0, 2.0]]), units="km")
    coords.system = "well"
    with _frames_in_scope([WELL]):
        assert coords.to_fs()["units"] == ["km", "deg", "km"]
        # The bare angle is reported in the default angle; the lengths have units.
        assert _report(coords) == {"coordinates[theta]": "deg"}


def test_receiver_units_that_do_not_fit_their_axis_are_rejected():
    coords = CoordsArray(
        coordinates=np.array([[1.0, 45.0, 2.0]]),
        units=["m", "m", "m"],
        system="well",
    )
    with _frames_in_scope([WELL]):
        with pytest.raises(ValueError, match="'m' do not fit angle axis 'theta'"):
            coords.to_fs()


def test_bare_receiver_angles_are_reported_apart():
    coords = CoordsArray(coordinates=np.array([[10.0, 20.0, 0.0]]), system="earth")
    with _frames_in_scope([EARTH]):
        assert _report(coords) == {
            "coordinates[lon]": "deg",
            "coordinates[lat]": "deg",
        }


def test_large_receiver_arrays_write_matching_file_and_json_units(tmp_path):
    values = np.column_stack(
        [np.full(250, 100.0), np.linspace(0.0, 90.0, 250), np.linspace(0, 5, 250)]
    )
    store = SimulationStore(tmp_path / "store.h5")
    ctx = ExportContext(store=store)
    with _frames_in_scope([WELL]):
        payload = _group(CoordinateValue(values, system="well")).to_fs(ctx)
    coords = payload["coordinates"]
    assert coords["_type"] == "CoordsFromFile"
    assert coords["units"] == ["m", "deg", "m"]
    with h5py.File(tmp_path / "store.h5", "r") as h5:
        attr = h5[coords["dataset"]].attrs["units"]
        assert [a.decode() if isinstance(a, bytes) else a for a in attr] == [
            "m",
            "deg",
            "m",
        ]


def test_coordinate_files_write_their_units_attribute(tmp_path):
    values = np.array([[1.0, 0.5, 2.0]])
    listed = CoordsArray(coordinates=values, units=["km", "rad", "km"], system="well")
    listed_file = listed.to_file(tmp_path / "listed.h5")
    shared_file = CoordsArray(coordinates=values, units="km", system="well").to_file(
        tmp_path / "shared.h5"
    )
    with _frames_in_scope([WELL]):
        assert listed_file.to_fs()["units"] == ["km", "rad", "km"]
        # One attribute unit: the solver reads angles in the angle_units.
        assert shared_file.to_fs()["units"] == "km"
        bare = CoordsFromFile(file=listed_file.file, dset="coords", system="well")
        assert bare.to_fs()["units"] == ["km", "rad", "km"]
        clash = CoordsFromFile(
            file=listed_file.file, dset="coords", units="m", system="well"
        )
        with pytest.raises(ValueError, match="disagree with the units attribute"):
            clash.to_fs()
    with h5py.File(tmp_path / "angle.h5", "w") as h5:
        h5.create_dataset("coords", data=values).attrs["units"] = "deg"
    with _frames_in_scope([WELL]):
        with pytest.raises(ValueError, match="gives the length axes"):
            CoordsFromFile(file=tmp_path / "angle.h5", system="well").to_fs()


def test_receiver_grids_carry_units_and_system_in_the_grid():
    grid = CartesianGrid(
        dims=["r", "theta", "z"], x0=[1, 0, 0], x1=[2, 90, 5], n=[2, 3, 2]
    )
    listed = CoordsGrid(grid=grid, units=["km", "deg", "km"], system="well")
    with _frames_in_scope([WELL]):
        payload = listed.to_fs()
    assert payload["grid"]["units"] == ["km", "deg", "km"]
    assert payload["grid"]["system"] == "well"
    assert payload["units"] == ["km", "deg", "km"]
    restored = CoordsGrid.from_fs(payload)
    with _frames_in_scope([WELL]):
        assert restored.to_fs() == payload
    with pytest.raises(ValueError, match="differ from its grid's units"):
        CoordsGrid(grid=CartesianGrid(n=[2], x0=[0], x1=[1], units="m"), units="km")


# ------------------------------------------------------------------ sources
def test_point_and_bulk_sources_write_one_unit_per_component():
    point = PointSource(coordinates=CoordinateValue([100.0, 30.0, 5.0], system="well"))
    bulk = SourceGeometry.points(
        kind="scalar", coords=[[100.0, 30.0, 5.0], [100.0, 60.0, 5.0]], system="well"
    )
    with using_unit_defaults(RAD), _frames_in_scope([WELL]):
        assert point.to_fs()["coordinates"]["units"] == ["m", "rad", "m"]
        rows = bulk.to_fs()["sources"]
    assert [row["coordinates"]["units"] for row in rows] == [["m", "rad", "m"]] * 2
    with _frames_in_scope([WELL]):
        assert _report(point) == {
            "coordinates.value[theta]": "deg",
            "coordinates.value": "m",
        }
        assert _report(bulk) == {"coordinates[theta]": "deg", "coordinates": "m"}


def test_pint_source_points_keep_their_component_units():
    coords = CoordinateValue([[10.0 * u.m, 0.5 * u.rad, 1.0 * u.km]], system="well")
    bulk = SourceGeometry.points(kind="scalar", coords=coords)
    with _frames_in_scope([WELL]):
        row = bulk.to_fs()["sources"][0]["coordinates"]
    assert row == {
        "value": [10.0, 0.5, 1.0],
        "units": ["m", "rad", "km"],
        "system": "well",
    }


def test_large_source_catalogs_write_angles_in_the_system_angle_units(tmp_path):
    theta = np.linspace(0.0, np.pi / 2, 250)
    coords = np.column_stack([np.full(250, 1.0), theta, np.zeros(250)])
    geometry = SourceGeometry.points(
        kind="scalar", coords=coords, units=["km", "rad", "km"], system="well"
    )
    store = SimulationStore(tmp_path / "store.h5")
    with _frames_in_scope([WELL]):
        payload = geometry.to_fs(ExportContext(store=store))
    assert payload["_type"] == "HDF5" and payload["units"] == "km"
    with h5py.File(tmp_path / "store.h5", "r") as h5:
        stored = h5[payload["dataset"]][()]
        assert h5[payload["dataset"]].attrs["units"] == "km"
    np.testing.assert_allclose(stored[:, 1], np.rad2deg(theta))


def test_file_source_geometry_takes_one_length_unit():
    def geometry(units):
        return SourceGeometry(
            kind="scalar",
            geometry_type="HDF5",
            file="sources.h5",
            dataset="coords",
            units=units,
            system="well",
        )

    with _frames_in_scope([WELL]):
        assert geometry(["m", "deg", "m"]).to_fs()["units"] == "m"
        with pytest.raises(ValueError, match="must be in its angle_units"):
            geometry(["m", "rad", "m"]).to_fs()
        with pytest.raises(ValueError, match="must be a length unit"):
            geometry("deg").to_fs()


# --------------------------------------------------------------- mechanisms
def test_bare_mechanism_angles_write_the_default_angle():
    double_couple = {"type": "double_couple", "strike": 0.5, "dip": 0.7, "rake": 0}
    point = PointSource(coordinates=[0.0, 0.0, 0.0], mechanism=double_couple)
    with using_unit_defaults(RAD):
        mechanism = point.to_fs()["mechanism"]
    assert mechanism == {**double_couple, "angle_units": "rad"}
    assert point.mechanism == double_couple  # the authored mapping is kept
    assert _report(point) == {"mechanism.strike": "deg", "mechanism.dip": "deg"}


def test_mechanism_angles_in_axes_parts_and_quantities():
    mechanism = {
        "type": "microseismic",
        "dc": {"strike": 30 * u.deg, "dip": 45, "rake": {"value": 1.0}},
        "clvd": {"axis": {"azimuth": 10 * u.arcmin, "plunge": 20}},
    }
    point = PointSource(coordinates=[0.0, 0.0, 0.0], mechanism=mechanism)
    payload = point.to_fs()["mechanism"]
    assert payload["dc"] == {
        "strike": {"value": 30.0, "units": "deg"},
        "dip": 45,
        "rake": 1.0,
        "angle_units": "deg",
    }
    assert payload["clvd"]["axis"]["azimuth"] == {
        "value": pytest.approx(10 / 60),
        "units": "deg",
    }
    assert payload["clvd"]["axis"]["angle_units"] == "deg"
    assert "angle_units" not in payload  # the mixture itself holds no angles
    stated = {
        "type": "clvd",
        "axis": {"azimuth": 1.0, "plunge": 0.1, "units": "radian"},
    }
    assert PointSource([0.0, 0.0, 0.0], mechanism=stated).to_fs()["mechanism"][
        "axis"
    ] == {"azimuth": 1.0, "plunge": 0.1, "units": "rad"}
    assert _report(PointSource([0.0, 0.0, 0.0], mechanism=stated)) == {}


# ---------------------------------------------------------- fiber windings
def test_fiber_angles_follow_the_default_angle_in_solver_units():
    mapped = ReceiverFiber(gauge_length=10, radius=0.5, angle={"value": 0.5})
    with using_unit_defaults(RAD):
        assert mapped.to_fs()["angle"] == {"value": 0.5, "units": "rad"}
    minutes = ReceiverFiber(gauge_length=10, radius=0.5, angle=600 * u.arcmin)
    assert minutes.to_fs()["angle"] == {"value": pytest.approx(10.0), "units": "deg"}


# ------------------------------------------------------- boundary loadings
def _surface_pressure(theta_units=None, system="well"):
    theta = xr.DataArray(
        np.array([0.0, 30.0, 60.0]),
        dims="theta",
        attrs={} if theta_units is None else {"units": theta_units},
    )
    data = xr.DataArray(
        np.ones((3, 2, 2)),
        dims=("theta", "z", "frequency"),
        coords={
            "theta": theta,
            "z": xr.DataArray([0.0, 1.0], dims="z", attrs={"units": "km"}),
            "frequency": [1.0, 2.0],
        },
        attrs={"units": "Pa", "system": system},
    )
    return SurfacePressureLoading(pressure=data, boundary_condition="sea")


def test_surface_pressure_axes_write_units_that_fit_them(tmp_path):
    store = SimulationStore(tmp_path / "store.h5")
    with using_unit_defaults(RAD), _frames_in_scope([WELL]):
        payload = _surface_pressure().to_fs(ExportContext(store=store), loading_index=0)
        assert _report(_surface_pressure()) == {
            "pressure['source_000001'].coords['theta']": "rad"
        }
    field = payload["fields"][0]
    with h5py.File(tmp_path / "store.h5", "r") as h5:
        units = h5[field["data"]["dataset"]].attrs["axis_units"]
        assert [a.decode() if isinstance(a, bytes) else a for a in units] == [
            "rad",
            "km",
        ]
    reference = field["reference_coordinate"]
    assert reference["units"] == "km" and reference["system"] == "well"
    # theta (storage slot 1) holds the angle centre in the system's angle units.
    assert reference["value"] == pytest.approx([0.0, 30.0, 0.5])


def test_surface_pressure_converts_and_checks_axis_units(tmp_path):
    store = SimulationStore(tmp_path / "store.h5")
    with _frames_in_scope([WELL]):
        degrees = _surface_pressure("rad").to_fs(
            ExportContext(store=store), loading_index=0
        )
        assert degrees["fields"][0]["reference_coordinate"]["value"][
            1
        ] == pytest.approx(np.rad2deg(30.0))
        with pytest.raises(ValueError, match="'m' do not fit angle axis 'theta'"):
            _surface_pressure("m").to_fs(ExportContext(store=store), loading_index=1)


def test_trace_coordinates_take_one_length_unit():
    from frequensolve.seismic.trace_record import _coordinate_scale

    assert _coordinate_scale(["km", "km"], "m", "m", u) == pytest.approx(1000.0)
    with pytest.raises(ValueError, match="Cartesian lengths in one unit"):
        _coordinate_scale(["m", "deg", "m"], "m", "m", u)
