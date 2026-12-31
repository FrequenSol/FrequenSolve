"""2D coordinate frames: solver-plane reduction, axis alignment, validation, preview."""

from __future__ import annotations

import math

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.geometry.frame import complete_axis_alignment

u = fs.ureg


def _simulation(tmp_path, system, *axes, axisymmetric=False):
    project = fs.Project(name="frames", path=tmp_path / "frames")
    sim = project.new_simulation(
        name="frames", physics="acoustic", dimension=2, axisymmetric=axisymmetric
    )
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0.0, 2.0] * u.km)
    model.add_surface(name="top", depth=0.0 * u.km)
    model.add_layer(
        name="water", properties={"vp": 1500 * u.m / u.s, "rho": 1.0 * u.g / u.cm**3}
    )
    model.add_surface(
        name="sea",
        depth=xr.DataArray([200.0, 400.0], dims=["x"], coords={"x": [0.0, 2.0]}),
        units="m",
    )
    model.add_layer(
        name="rock", properties={"vp": 2500 * u.m / u.s, "rho": 2.0 * u.g / u.cm**3}
    )
    model.add_surface(name="bottom", depth=1.0 * u.km)
    sim += model
    sim += model.hex_mesh_generator([2, 2])
    sim.mesh.set_adapt(order=3, elems_per_wave=1.5, f_low=1 * u.Hz, f_high=3 * u.Hz)
    sim.add_coordinate_system(system)
    node = fs.ReceiverNode(name="node")
    node.add_component("p", "pressure")
    for axis in axes:
        node.add_component(
            f"v_{axis}",
            "velocity",
            direction=fs.Direction.axis_direction(axis, system=system.name),
        )
    source = fs.PointSource("s", coordinates=[1.0, 0.1] * u.km)
    acquisition = fs.Acquisition(
        source_geometry=fs.SourceGeometry(kind="pressure_monopole", sources=[source])
    )
    acquisition.add_receiver_group("line", node, coords=[[0.4, 0.1], [1.6, 0.1]] * u.km)
    sim += acquisition
    return sim, model


def _codes(sim):
    return sorted(issue.code for issue in fs.validate_simulation(sim).errors)


def test_partial_axis_alignment_is_completed_right_handed():
    assert complete_axis_alignment({"x": "east", "z": "up"}) == {
        "x": "east",
        "y": "south",
        "z": "up",
    }
    assert complete_axis_alignment({"z": "up"})["y"] == "south"
    assert complete_axis_alignment(None) == {"x": "east", "y": "north", "z": "down"}
    with pytest.raises(ValueError, match="right-handed"):
        complete_axis_alignment({"x": "east", "y": "north", "z": "up"})
    with pytest.raises(ValueError, match="perpendicular"):
        complete_axis_alignment({"x": "east", "z": "west"})
    frame = fs.CoordinateSystem.cartesian("f", axis_alignment={"z": "up"})
    assert frame.to_fs()["axis_alignment"] == {"x": "east", "y": "south", "z": "up"}


@pytest.mark.parametrize(
    ("system", "plane", "axes"),
    [
        (fs.CoordinateSystem.cartesian("c"), (1, 0.0), ["x", "z"]),
        (fs.CoordinateSystem.cylindrical("rz"), (1, 0.0), ["r", "z"]),
        (
            fs.CoordinateSystem.cylindrical(
                "polar", axis_alignment={"x": "east", "y": "down"}
            ),
            (2, 0.0),
            ["r", "theta"],
        ),
        (fs.CoordinateSystem.spherical("s"), (1, 0.0), ["r", "phi"]),
        (fs.CoordinateSystem.cartesian("three", ndim=3), None, ["x", "z"]),
    ],
)
def test_solver_plane_matches_the_planar_build(system, plane, axes):
    assert system.solver_plane() == plane
    assert system.solver_plane_axes() == axes


def test_frames_serialize_the_authored_2d_origin(tmp_path):
    frame = fs.CoordinateSystem.cylindrical("well", origin=[1.0, 0.02] * u.km)
    sim, _ = _simulation(tmp_path, frame)

    assert sim.to_fs()["coordinate_systems"] == [
        {
            "type": "cylindrical",
            "name": "well",
            "origin": {"value": [1.0, 0.02], "units": "km"},
            "angle_units": "deg",
        }
    ]
    assert _codes(sim) == []


def test_validation_follows_the_solver_plane_of_each_frame(tmp_path):
    rz = fs.CoordinateSystem.cylindrical("rz", origin=[1.0, 0.5] * u.km)
    assert _codes(_simulation(tmp_path / "a", rz, "r", "z")[0]) == []
    assert _codes(_simulation(tmp_path / "b", rz, "theta")[0]) == [
        "direction.axis.out_of_plane"
    ]
    hoop = _simulation(tmp_path / "g", rz, "theta", axisymmetric=True)[0]
    assert "direction.axis.out_of_plane" not in _codes(hoop)
    polar = fs.CoordinateSystem.cylindrical(
        "polar", origin=[1.0, 0.5] * u.km, axis_alignment={"x": "east", "y": "down"}
    )
    assert _codes(_simulation(tmp_path / "c", polar, "r", "theta")[0]) == []
    assert _codes(_simulation(tmp_path / "d", polar, "z")[0]) == [
        "direction.axis.out_of_plane"
    ]
    tilted = fs.CoordinateSystem.cylindrical(
        "tilted", ndim=2, fixed_axis="z", fixed_value=0.0 * u.m
    )
    assert _codes(_simulation(tmp_path / "e", tilted)[0]) == [
        "coordinate_system.plane.tilted"
    ]
    bad = fs.CoordinateSystem.cartesian(
        "bad", origin=[1.0, 0.0, 0.5, 2.0] * u.km, axis_alignment={"z": "sideways"}
    )
    assert _codes(_simulation(tmp_path / "f", bad)[0]) == [
        "coordinate_system.axis_alignment.invalid",
        "coordinate_system.origin.shape",
    ]


def test_polar_receiver_directions_round_trip():
    polar = fs.CoordinateSystem.cylindrical(
        "ring", origin=[600, 600] * u.m, axis_alignment={"x": "east", "y": "up"}
    )
    node = fs.ReceiverNode()
    node.add_component("radial", "p_velocity", direction=polar.r)
    node.add_component("tangential", "s_velocity", direction=polar.theta)

    saved = node.to_fs()
    assert [c["direction"] for c in saved["components"]] == [
        {"type": "coordinate_axis", "system": "ring", "axis": axis}
        for axis in ("r", "theta")
    ]
    assert fs.ReceiverNode.from_fs(saved).to_fs() == saved
    assert fs.CoordinateSystem.from_fs(polar.to_fs()).theta == polar.theta


def test_coordinate_directions_require_a_named_frame_and_matching_axis():
    local = fs.CoordinateSystem.cartesian("survey")
    assert [local.x, local.y, local.z] == [
        fs.Direction.axis_direction(axis, system="survey") for axis in "xyz"
    ]
    assert fs.CoordinateSystem.spherical("earth").phi == fs.Direction.axis_direction(
        "phi", system="earth"
    )
    with pytest.raises(AttributeError, match="has no 'r' axis"):
        _ = local.r
    with pytest.raises(ValueError, match="named coordinate system"):
        _ = fs.CoordinateSystem().x


@pytest.mark.parametrize("positive", ["up", "down"])
def test_model_surface_receiver_directions(tmp_path, positive):
    sim = fs.Project(name="line", path=tmp_path / "line").new_simulation(
        name="hill", physics="elastic", dimension=2
    )
    ground = sim.model_surface("hilltop", name="ground", normal=positive)
    frame = ground.coordinate_system
    assert frame.normal == positive
    assert ground.normal == frame.z
    assert ground.tangent == frame.x

    device = fs.ReceiverNode()
    device.add_component("vn", "velocity", direction=ground.normal)
    device.add_component("vt", "velocity", direction=ground.tangent)
    saved = device.to_fs()
    assert [c["direction"] for c in saved["components"]] == [
        {"type": "coordinate_axis", "system": "ground", "axis": name}
        for name in ("z", "x")
    ]
    assert fs.ReceiverNode.from_fs(saved).to_fs() == saved


def test_surface_directions_follow_renamed_axes_in_3d(tmp_path):
    from frequensolve.geometry.frame import Axis

    sim = fs.Project(name="field", path=tmp_path / "field").new_simulation(
        name="slope", physics="elastic", dimension=3
    )
    ground = sim.model_surface(
        "top",
        axes=[
            Axis("inline", direction="x"),
            Axis("crossline", direction="y"),
            Axis("height", direction="z", positive="up"),
        ],
    )
    assert ground.tangent_x == ground.tangent
    assert [d.axis for d in (ground.tangent_x, ground.tangent_y, ground.normal)] == [
        "inline",
        "crossline",
        "height",
    ]


def test_geographic_receiver_directions_use_physical_axes(tmp_path):
    sim = fs.Project(name="earth", path=tmp_path / "earth").new_simulation(
        name="region", physics="acoustic", dimension=3
    )
    geo = fs.CoordinateSystem.geographic("region")
    sim += geo
    assert geo.storage_axis_names() == ["lon", "lat", "depth"]
    node = fs.ReceiverNode()
    directions = (geo.east, geo.north, geo.down, geo.up)
    for name, direction in zip(("ve", "vn", "vd", "vu"), directions):
        node.add_component(name, "velocity", direction=direction)
    assert [c["direction"] for c in node.to_fs()["components"]] == [
        {"type": "coordinate_axis", "system": "region", "axis": name}
        for name in ("east", "north", "down", "up")
    ]
    restored = fs.ReceiverNode.from_fs(node.to_fs())
    assert restored.components[-1].direction == geo.up
    assert fs.CoordinateSystem.from_fs(geo.to_fs()).north == geo.north
    acq = fs.Acquisition()
    acq.add_sources(kind="pressure_monopole", coords=[[0, 0, 0]] * u.km)
    acq.add_receiver_group("stations", node, coords=[[1, 0, 0]] * u.km)
    sim += acq
    assert _codes(sim) == []
    node.add_component(
        "bad",
        "velocity",
        direction=fs.Direction.axis_direction("depth", system="region"),
    )
    assert _codes(sim) == ["direction.axis.unsupported"]
    with pytest.raises(AttributeError, match="has no 'east' axis"):
        _ = fs.CoordinateSystem.cartesian("local").east


def test_surface_frame_receiver_axes_follow_the_surface(tmp_path):
    surface = fs.CoordinateSystem.surface("seafloor", "sea")
    assert _codes(_simulation(tmp_path / "a", surface, "x", "z", "down")[0]) == []
    assert _codes(_simulation(tmp_path / "b", surface, "y")[0]) == [
        "direction.axis.out_of_plane"
    ]


def test_preview_places_frame_points_like_the_solver(tmp_path):
    systems = [
        fs.CoordinateSystem.cartesian("well", origin=[1.0, 0.0, 0.02] * u.km),
        fs.CoordinateSystem.cylindrical("rz", origin=[1.0, 0.5] * u.km),
        fs.CoordinateSystem.cartesian(
            "turned",
            origin=[0.5, 0.1] * u.km,
            axis_alignment={"x": "down", "z": "east"},
        ),
        fs.CoordinateSystem.surface("seafloor", "sea"),
    ]
    sim, model = _simulation(tmp_path, systems[0])
    for system in systems[1:]:
        sim.add_coordinate_system(system)

    def place(points, system):
        return model._physical_points(
            points, units="m", system=system, axes_units={"x": "m", "z": "m"}
        )

    np.testing.assert_allclose(place([[0, 30]], "well"), [[1000.0, 50.0]])
    np.testing.assert_allclose(place([[100, 50]], "rz"), [[1100.0, 550.0]])
    np.testing.assert_allclose(place([[100, 40]], "turned"), [[540.0, 200.0]])
    # The surface is at 300 m below x = 1 km with slope 0.1; "up" offsets
    # leave it along the upward normal rather than vertically.
    normal = np.array([0.1, -1.0]) / math.sqrt(1.01)
    np.testing.assert_allclose(
        place([[1000, 10]], "seafloor"), [[1000.0, 300.0] + 10 * normal], rtol=1e-6
    )
