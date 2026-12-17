"""Angle units of model coordinates: properties, borehole profiles, mesh bounds, previews."""

from __future__ import annotations

import math

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.geometry.frame import _frames_in_scope
from frequensolve.model.layered.borehole import _borehole_radius_to_fs
from frequensolve.model.property import Property
from frequensolve.util.mixins import ExportContext
from frequensolve.util.store import SimulationStore

u = fs.ureg

WELL = fs.CoordinateSystem.cylindrical("well")
WELL_RAD = fs.CoordinateSystem.cylindrical("well_rad", angle_units="rad")
GEO = fs.CoordinateSystem.geographic("geo")


def _cylinder_property(system="well", theta_units=None):
    theta = xr.DataArray(
        [0.0, 90.0],
        dims=["theta"],
        attrs={"units": theta_units} if theta_units else {},
    )
    data = xr.DataArray(
        np.ones((2, 3)),
        dims=["theta", "r"],
        coords={"theta": theta, "r": [0.0, 1.0, 2.0]},
    )
    return Property(data, system=system, units="m/s")


def _coord_units(payload):
    return {dim: coord.get("units") for dim, coord in payload["coords"].items()}


def test_property_coordinates_take_the_units_of_their_axes():
    with _frames_in_scope([WELL, WELL_RAD, GEO]):
        cylinder = _cylinder_property().to_fs(preserve_inline_coordinates=True)
        radians = _cylinder_property("well_rad").to_fs(preserve_inline_coordinates=True)
        geographic = Property(
            xr.DataArray(
                np.ones((2, 2, 2)),
                dims=["depth", "lat", "lon"],
                coords={"depth": [0.0, 1.0], "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
            ),
            system="geo",
        ).to_fs(preserve_inline_coordinates=True)
        given = _cylinder_property(theta_units="rad").to_fs(
            preserve_inline_coordinates=True
        )

    assert _coord_units(cylinder) == {"theta": "deg", "r": "m"}
    assert _coord_units(radians) == {"theta": "rad", "r": "m"}
    assert _coord_units(geographic) == {"depth": "m", "lat": "deg", "lon": "deg"}
    assert _coord_units(given) == {"theta": "rad", "r": "m"}


def test_bare_property_angles_follow_the_default_angle_in_scope():
    with fs.using_unit_defaults({"angle": "rad"}), _frames_in_scope([WELL]):
        payload = _cylinder_property().to_fs(preserve_inline_coordinates=True)
    assert _coord_units(payload)["theta"] == "rad"


def test_property_coordinate_units_must_fit_their_axis():
    with (
        _frames_in_scope([WELL]),
        pytest.raises(
            ValueError, match="coordinate 'theta' units 'm' do not fit angle axis"
        ),
    ):
        _cylinder_property(theta_units="m").to_fs(preserve_inline_coordinates=True)


def test_file_backed_property_writes_axis_units_and_system(tmp_path):
    store = SimulationStore(tmp_path / "sim.h5", project_path=tmp_path)
    with _frames_in_scope([WELL]):
        binary = _cylinder_property().to_fs(
            ctx=ExportContext(tmp_path), file=tmp_path / "vp.bin"
        )
        stored = _cylinder_property().to_fs(
            ctx=ExportContext(tmp_path, store=store), dataset="inputs/vp"
        )

    # The binary grid lists axes fastest first, as the solver reads them.
    assert binary["grid"]["dims"] == ["r", "theta"]
    assert binary["grid"]["units"] == ["m", "deg"]
    assert binary["grid"]["system"] == "well"
    assert stored["system"] == "well"
    with h5py.File(tmp_path / "sim.h5", "r") as h5:
        dataset = h5["inputs/vp"]
        assert list(dataset.attrs["dims"]) == ["theta", "r"]
        assert list(dataset.attrs["axis_units"]) == ["deg", "m"]


@pytest.mark.parametrize(
    ("dims", "angle_units"),
    [
        (("theta", "z"), None),
        (("azimuth", "depth"), None),
        (("angle", "z"), "rad"),
    ],
)
def test_borehole_radius_profiles_use_theta_and_z_with_units(dims, angle_units):
    angle = [0.0, math.pi] if angle_units else [0.0, 180.0]
    theta = xr.DataArray(
        angle, dims=[dims[0]], attrs={"units": angle_units} if angle_units else {}
    )
    radius = Property(
        xr.DataArray(
            [[0.03, 0.04], [0.035, 0.045]],
            dims=list(dims),
            coords={dims[0]: theta, dims[1]: [0.0, 500.0]},
        ),
        units="mm",
    )

    payload = _borehole_radius_to_fs(radius)

    assert payload["dims"] == ["theta", "z"]
    assert payload["coords"]["theta"] == {
        "data": angle,
        "units": angle_units or "deg",
    }
    assert payload["coords"]["z"] == {"data": [0.0, 500.0], "units": "m"}


def test_borehole_radius_profile_angle_needs_angle_units():
    radius = Property(
        xr.DataArray(
            [[0.03, 0.04], [0.035, 0.045]],
            dims=["azimuth", "z"],
            coords={
                "azimuth": xr.DataArray(
                    [0.0, 1.0], dims=["azimuth"], attrs={"units": "m"}
                ),
                "z": [0.0, 0.5],
            },
        )
    )
    with pytest.raises(
        ValueError, match="coordinate 'azimuth' units 'm' do not fit angle axis 'theta'"
    ):
        _borehole_radius_to_fs(radius)


def test_stored_borehole_radius_profiles_carry_theta_and_z_units(tmp_path):
    radius = Property(
        xr.DataArray(
            [[0.03, 0.04], [0.035, 0.045]],
            dims=["depth", "azimuth"],
            coords={"depth": [0.0, 0.5], "azimuth": [0.0, 180.0]},
        )
    )
    store = SimulationStore(tmp_path / "sim.h5", project_path=tmp_path)
    names = {"borehole_name": "bh", "radius_name": "wall"}

    _borehole_radius_to_fs(radius, ExportContext(tmp_path, store=store), **names)
    binary = _borehole_radius_to_fs(radius, ExportContext(tmp_path), **names)

    with h5py.File(tmp_path / "sim.h5", "r") as h5:
        dataset = h5["inputs/model/boreholes/bh/surfaces/wall/r"]
        assert list(dataset.attrs["dims"]) == ["z", "theta"]
        assert list(dataset.attrs["axis_units"]) == ["m", "deg"]
    assert binary["grid"]["dims"] == ["theta", "z"]
    assert binary["grid"]["units"] == ["deg", "m"]
    assert binary["units"] == "m"


def test_mesh_bounds_are_lengths_of_a_box():
    rotated = fs.CoordinateSystem.cartesian("rotated", origin=[1.0, 0.0] * u.km)
    for system in (WELL, rotated):
        generator = fs.LayeredMeshGenerator(
            l_bound=[0.0, 0.0], u_bound=[1.0, 2.0], n=[2, 2], system=system.name
        )
        with (
            _frames_in_scope([system]),
            pytest.raises(ValueError, match="as a box in the global frame"),
        ):
            generator.to_fs()
    polar = fs.CoordinateSystem.cylindrical("global")
    generator = fs.LayeredMeshGenerator(
        l_bound=[0.0, 0.0], u_bound=[1.0, 90.0], n=[2, 2], system="global"
    )
    with (
        _frames_in_scope([polar]),
        pytest.raises(
            ValueError, match="'global': its cylindrical axes .* include angles"
        ),
    ):
        generator.to_fs()
    with pytest.raises(ValueError, match="bounds units 'deg' are not a length"):
        fs.LayeredMeshGenerator(
            l_bound=[0.0, 0.0] * u.deg, u_bound=[1.0, 2.0] * u.deg, n=[2, 2]
        ).to_fs()


def _model(dimension, *systems):
    limits = {"x_limits": [0.0, 2.0] * u.km}
    if dimension == 3:
        limits["y_limits"] = [0.0, 2.0] * u.km
    model = fs.LayeredModel(name="model", dimension=dimension, **limits)
    model._coordinate_systems = list(systems)
    return model


def test_2d_preview_reads_frame_angles_in_their_units():
    polar = fs.CoordinateSystem.cylindrical(
        "polar", origin=[1.0, 0.5] * u.km, axis_alignment={"x": "east", "y": "down"}
    )
    polar_rad = fs.CoordinateSystem.cylindrical(
        "polar_rad",
        origin=[1.0, 0.5] * u.km,
        axis_alignment={"x": "east", "y": "down"},
        angle_units="rad",
    )
    model = _model(2, polar, polar_rad)
    expected = polar.plane_points_to_global([[100.0, math.pi / 2]], [1000.0, 500.0])

    def place(points, system, units):
        return model._physical_points(
            points, units=units, system=system, axes_units={"x": "m", "z": "m"}
        )

    np.testing.assert_allclose(place([[100, 90]], "polar", ["m", "deg"]), expected)
    # A shared length unit leaves the bare angle in the default angle.
    np.testing.assert_allclose(place([[0.1, 90]], "polar", "km"), expected)
    np.testing.assert_allclose(place([[100, math.pi / 2]], "polar_rad", "m"), expected)
    with pytest.raises(ValueError, match="units 'm' do not fit angle axis 'theta'"):
        place([[100, 90]], "polar", ["m", "m"])


def test_3d_preview_maps_cylindrical_points_like_the_solver():
    well = fs.CoordinateSystem.cylindrical("well", origin=[1.0, 0.5, 0.2] * u.km)
    model = _model(3, well)

    points = model._physical_points(
        [[100.0, 90.0, 50.0]],
        units="m",
        system="well",
        axes_units={"x": "m", "y": "m", "z": "m"},
    )

    radius_along = well.basis() @ np.array([0.0, 100.0, 50.0])
    np.testing.assert_allclose(points, [[1000.0, 500.0, 200.0] + radius_along])
