"""2D coordinate frames: solver-plane reduction, axis alignment, validation, preview."""

from __future__ import annotations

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


def test_surface_frame_receiver_axes_follow_the_surface(tmp_path):
    surface = fs.CoordinateSystem.surface("seafloor", "sea")
    assert _codes(_simulation(tmp_path / "a", surface, "x", "z", "down")[0]) == []
    assert _codes(_simulation(tmp_path / "b", surface, "y")[0]) == [
        "direction.axis.out_of_plane"
    ]
