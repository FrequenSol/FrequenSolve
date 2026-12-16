"""Seismic, mesh and output inputs read bare numbers in the default units.

Each input below is written with its units and reported by ``check_units``
when given as a bare number; Pint quantities keep their own units, and
``Project(units=...)`` (or ``fs.using_unit_defaults``) changes what a bare
number means.
"""

import json
import warnings

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator, HorizontalSpacing
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.seismic.receivers import CoordsFromFile, CoordsSurfaceCarpet
from frequensolve.seismic.trace_geometry import fiber_channel_centres
from frequensolve.units import check_units, using_unit_defaults
from frequensolve.util.encoders import CustomJSONEncoder

u = fs.ureg

KM = {"length": "km"}
RAD = {"angle": "rad"}


def _plain(payload):
    return json.loads(json.dumps(payload, cls=CustomJSONEncoder))


def _report(obj):
    return {m.path: m.assumed for m in check_units(obj)}


def _simulation(tmp_path, units=None):
    project = fs.Project(name="p", path=tmp_path / "p", units=units)
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(
        HexMeshGenerator(l_bound=[0, 0] * u.km, u_bound=[2, 1] * u.km, n=[2, 1])
    )
    return sim


# ------------------------------------------------------------------ mesh
@pytest.mark.parametrize("units, length", [(None, "m"), (KM, "km")])
def test_adapt_size_bounds_and_geometry_tolerance_carry_units(tmp_path, units, length):
    sim = _simulation(tmp_path, units)
    sim.mesh.set_adapt(
        elems_per_wave=2.0,
        hmax=0.5,
        hmin=5 * u.m,
        geometry_error={"absolute_tolerance": 0.001},
    )

    adapt = _plain(sim.to_fs()["Mesh"]["adapt"])

    assert adapt["hmax"] == {"value": 0.5, "units": length}
    assert adapt["hmin"] == {"value": 5, "units": "m"}
    assert adapt["geometry_error"]["absolute_tolerance"] == {
        "value": 0.001,
        "units": length,
    }
    assert _report(sim) == {
        "mesh.adapt.extra['hmax']": length,
        "mesh.adapt.extra['geometry_error']['absolute_tolerance']": length,
    }


def test_horizontal_spacing_mapping_reports_its_bare_control_lengths():
    generator = HexMeshGenerator(
        l_bound=[0, 0] * u.m,
        u_bound=[2, 1] * u.m,
        n=[2, 1],
        horizontal_spacing={
            "controls": [{"around_borehole": "w", "padding": 10.0, "max_size": 5 * u.m}]
        },
    )

    assert isinstance(generator.horizontal_spacing, HorizontalSpacing)
    assert _report(generator) == {"horizontal_spacing.controls[0].padding": "m"}
    with using_unit_defaults(KM):
        control = _plain(generator.to_fs())["horizontal_spacing"]["controls"][0]
    assert control["padding"] == {"value": 10.0, "units": "km"}
    assert control["max_size"] == {"value": 5, "units": "m"}


# --------------------------------------------------------------- sources
def test_added_source_mechanism_angles_and_coordinates_are_read_at_export():
    double_couple = {"type": "double_couple", "strike": 0.5, "dip": 0.7, "rake": 0}
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[0.0, 0.0]], mechanism=double_couple)

    with using_unit_defaults({**RAD, **KM}):
        defaults = acquisition.to_fs()["source_geometry"]["defaults"]
    assert defaults["mechanism"] == {**double_couple, "angle_units": "rad"}

    # A second, different mechanism folds both into the points, as authored.
    acquisition.add_sources(kind="scalar", coords=[[1.0, 0.0]], mechanism="isotropic")
    with using_unit_defaults({**RAD, **KM}):
        rows = _plain(acquisition.to_fs()["source_geometry"]["sources"])
    assert rows[0]["mechanism"] == {**double_couple, "angle_units": "rad"}
    assert rows[1]["mechanism"] == {"type": "isotropic"}
    assert rows[1]["coordinates"] == {"value": [1.0, 0.0], "units": "km"}
    assert _report(acquisition) == {
        "source_geometry.sources[0].mechanism.strike": "deg",
        "source_geometry.sources[0].mechanism.dip": "deg",
        "source_geometry.sources[1].coordinates": "m",
    }


def test_encoded_source_reference_coordinates_are_reported():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        bare = fs.SourceEncoding.dense(
            [[1.0, 0.5]], reference_coordinates=[[100.0, 50.0]]
        )
        tagged = fs.SourceEncoding.dense(
            [[1.0, 0.5]], reference_coordinates=[[100.0, 50.0]] * u.m
        )

    assert _report(fs.Acquisition(source_encoding=bare)) == {
        "source_encoding.fields[0].reference_coordinates": "m"
    }
    assert not check_units(tagged)


def _coordinate_file(tmp_path):
    path = tmp_path / "points.h5"
    with h5py.File(path, "w") as h5:
        h5["bare"] = np.array([[100.0, 5.0], [200.0, 5.0]])
        h5["tagged"] = np.array([[100.0, 5.0], [200.0, 5.0]])
        h5["tagged"].attrs["units"] = "m"
    return path


def test_file_source_coordinates_without_units_take_the_default_length(tmp_path):
    path = _coordinate_file(tmp_path)
    bare = fs.SourceGeometry.hdf5(path, dataset="bare", kind="scalar")

    assert _report(bare) == {"file": "m"}
    with using_unit_defaults(KM):
        assert _report(bare) == {"file": "km"}
        assert bare.to_fs()["units"] == "km"
    assert not check_units(
        fs.SourceGeometry.hdf5(path, dataset="tagged", kind="scalar")
    )
    assert not check_units(
        fs.SourceGeometry.hdf5(path, dataset="bare", kind="scalar", units="m")
    )
    sps = tmp_path / "sources.sps"
    assert _report(fs.SourceGeometry.sps(sps, kind="scalar")) == {"source_file": "m"}
    assert not check_units(fs.SourceGeometry.sps(sps, kind="scalar", units="m"))


# ------------------------------------------------------------- receivers
def test_file_receiver_coordinates_without_units_take_the_default_length(tmp_path):
    path = _coordinate_file(tmp_path)
    bare = CoordsFromFile(file=path, dset="bare")

    assert _report(bare) == {"file": "m"}
    assert bare.to_fs()["units"] == "m"
    with using_unit_defaults(KM):
        assert _report(bare) == {"file": "km"}
        assert bare.to_fs()["units"] == "km"
    assert not check_units(CoordsFromFile(file=path, dset="tagged"))
    assert not check_units(CoordsFromFile(file=path, dset="bare", units="m"))


def test_surface_carpet_reports_bare_axes_and_offset():
    bare = CoordsSurfaceCarpet(x=np.linspace(0.0, 1000.0, 300), offset=5.0)
    tagged = CoordsSurfaceCarpet(x=np.linspace(0.0, 1.0, 300) * u.km, offset=5 * u.m)

    assert _report(bare) == {"x": "m", "offset": "m"}
    with using_unit_defaults(KM):
        assert _report(bare) == {"x": "km", "offset": "km"}
    assert not check_units(tagged)


def _das_group(coords, **device):
    das = fs.ReceiverFiber(name="das", **device)
    das.add_component("strain_rate", "elastic:strain_rate")
    acquisition = fs.Acquisition()
    acquisition.add_receiver_group("well_das", das, coords=coords)
    return acquisition.receiver_groups[-1]


@pytest.mark.parametrize(
    "units, path, gauge, spacing",
    [
        (None, [[1000.0, 20.0], [1000.0, 620.0]], 10.0, 5.0),
        (KM, [[1.0, 0.02], [1.0, 0.62]], 0.01, 0.005),
        (KM, [[1.0, 0.02], [1.0, 0.62]] * u.km, 10 * u.m, 5 * u.m),
    ],
    ids=["si", "km", "quantities"],
)
def test_das_gauge_centres_read_bare_fiber_lengths_in_the_default(
    units, path, gauge, spacing
):
    group = _das_group(path, gauge_length=gauge, channel_spacing=spacing)
    starts = np.column_stack([np.full(119, 1000.0), 20.0 + 5.0 * np.arange(119)])

    with using_unit_defaults(units):
        centres, distance = fiber_channel_centres(starts, "m", group)

    np.testing.assert_allclose(centres[:, 1], 25.0 + 5.0 * np.arange(119))
    np.testing.assert_allclose(distance, 5.0 + 5.0 * np.arange(119))


def test_transducer_start_angle_is_reported_on_its_acquisition():
    def array(start_angle):
        return fs.CircularTransducerArray(
            radius=fs.Q_(10, "cm"),
            width=fs.Q_(2, "cm"),
            count=4,
            sound_speed=fs.Q_(1.5, "km/s"),
            start_angle=start_angle,
        )

    with using_unit_defaults(RAD):
        acquisition = array(-np.pi / 2).acquisition()
        assert _report(acquisition) == {"equivalent_sources.start_angle": "rad"}
    assert not check_units(array(-90 * u.deg).acquisition())


# ---------------------------------------------------------- source motion
def _motion_template():
    return fs.Acquisition(
        source_geometry=fs.SourceGeometry(
            kind="pressure_monopole",
            domain=2,
            sources=[
                fs.PointSource(
                    name="emitter",
                    coordinates=[0.4, 0.5] * u.m,
                    direction=[1],
                    amplitude={"value": 3, "units": "m^3/s^2"},
                )
            ],
        )
    )


def test_frequency_motion_reports_bare_inputs_and_refuses_other_defaults():
    bare = fs.SourceMotion([0.2, 0.9], [[400, 500], [400, 500]])
    result = bare.frequency_acquisition(
        _motion_template(),
        source=fs.TimeFunction.constant(),
        frequencies=np.array([0, 0.7 - 0.4j]),
        dt=0.002,
    )

    assert _report(result) == {
        "source_motion.times": "s",
        "source_motion.positions": "m",
        "source_motion.dt": "s",
        "source_motion.frequencies": "Hz",
    }
    with using_unit_defaults(KM):
        with pytest.raises(ValueError, match="bare lengths read in m"):
            result.to_fs()

    tagged = fs.SourceMotion([0.2, 0.9] * u.s, [[400, 500], [400, 500]] * u.m)
    result = tagged.frequency_acquisition(
        _motion_template(), source=fs.TimeFunction.constant(), dt=2 * u.ms
    )
    assert not check_units(result)
    with using_unit_defaults(KM):
        point = _plain(result.to_fs()["source_geometry"]["sources"][0])
    assert point["coordinates"] == {"value": [400.0, 500.0], "units": "m"}


# --------------------------------------------------------- azimuthal sums
MODES = {0: np.array([1.0, 2.0]), 1: np.array([3.0, -4.0]), 2: np.array([5.0, 6.0])}
SUMS = [[17.0, 6.0], [-9.0, -10.0], [5.0, 22.0]]


@pytest.mark.parametrize(
    "units, angles",
    [
        (None, [0.0, 90.0, 180.0]),
        (RAD, [0.0, np.pi / 2, np.pi]),
        (RAD, [0.0, 90.0, 180.0] * u.deg),
        (None, [0.0, np.pi / 2, np.pi] * u.rad),
        (None, [0.0, 90 * u.deg, np.pi * u.rad]),
    ],
    ids=["degrees", "project-radians", "quantity-deg", "quantity-rad", "mixed"],
)
def test_azimuthal_angles_follow_the_default_angle(units, angles):
    with using_unit_defaults(units):
        result = fs.reconstruct_azimuthal_pressure(MODES, angles)

    np.testing.assert_allclose(result, SUMS)


# ---------------------------------------------------------------- outputs
def test_vtk_grid_and_plane_mappings_report_bare_coordinates():
    planes = fs.VtkOutput(fields=["pressure"], planes=[{"axis": "z", "value": 300.0}])
    grid = fs.VtkOutput.grid(
        {"_type": "CartesianGrid", "n": [5, 3], "x0": [0.0, 0.0], "x1": [2.0, 1.0]},
        fields=["pressure"],
    )
    tagged = fs.VtkOutput(
        fields=["pressure"], planes=[{"axis": "z", "value": 300.0, "units": "m"}]
    )

    assert _report(planes) == {"planes[0]['value']": "m"}
    with using_unit_defaults(KM):
        assert _report(grid) == {"grid_spec['x1']": "km"}
    assert not check_units(tagged)
