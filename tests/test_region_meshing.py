"""Geometry-first model and mesh-generator authoring at the solver boundary."""

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.util.mixins import ExportContext


def test_graph_boolean_regions_and_named_boundary_round_trip():
    heights = xr.DataArray(
        [[1, 2, 4], [3, 6, 8]],
        dims=("x", "y"),
        coords={"x": [0, 2], "y": [0, 1, 3]},
        attrs={"units": "mm"},
    )
    heights.coords["x"].attrs["units"] = "cm"
    model = fs.ModelBase(name="tube", dimension=3)
    surface = model.add_surface(fs.ImplicitSurface.graph("free_surface", heights))
    model += fs.ImplicitSurface(
        "tube", "cylinder", radius=8, center=[0, 0, 0], axis=[1, 0, 0], units="mm"
    )
    sphere = model.add_surface(
        fs.ImplicitSurface("cavity", "sphere", c=[0, 0, 0], r=1, units="mm")
    )
    wet = fs.inside("tube") & fs.inside(surface)
    model += fs.ModelRegion("fluid", wet - fs.inside(sphere), mesh_block_id=1)
    model += fs.ModelSubdomain(1, name="liquid", physics="acoustic")
    raw = model.to_fs()
    graph = raw["surfaces"][0]["function"]
    assert graph["data"] == [1, 3, 2, 6, 4, 8]
    assert graph["coords"] == {
        "x": {"data": [0, 2], "units": "cm"},
        "y": {"data": [0, 1, 3], "units": "mm"},
    }
    region = raw["regions"][0]
    assert region["geometry"] == {
        "_type": "difference",
        "a": {
            "_type": "intersection",
            "a": {"surface": "tube"},
            "b": {"surface": "free_surface"},
        },
        "b": {"surface": "cavity"},
    }
    restored = fs.ModelBase.from_fs(raw)
    assert restored.regions["fluid"].to_fs() == region
    assert restored.to_fs() == raw
    bc = fs.BoundaryCondition(boundaries=[surface.name, sphere.name], conditions="free")
    assert bc.to_fs()["boundaries"] == ["free_surface", "cavity"]
    with pytest.raises(TypeError, match="combine"):
        bool(wet)


def test_region_sign_union_and_shared_material():
    bottom = fs.ModelRegion("lower", fs.inside("plane"), mesh_block_id=1, priority=1)
    top = fs.ModelRegion(
        "upper", fs.outside("plane") | fs.inside("other"), mesh_block_id=1, priority=2
    )
    model = fs.ModelBase(dimension=3, regions=[bottom, top.to_fs()])
    assert model.regions["upper"].geometry.to_fs() == {
        "_type": "union",
        "a": {"surface": "plane", "sign": -1},
        "b": {"surface": "other"},
    }
    with pytest.raises(ValueError, match="already used"):
        model += fs.ModelRegion("Lower", fs.inside("other"), mesh_block_id=2)


def test_generator_units_export_context_and_existing_input():
    u = fs.ureg
    generator = fs.BlockMeshGenerator(
        x_limits=[-1, 2] * u.cm,
        y_limits=[0, 6],
        z_limits=[0 * u.m, 3 * u.mm],
        units="mm",
        spacing=0.1 * u.cm,
        far_spacing=4,
        regions=["fluid"],
    )
    manager = fs.MeshManager(mesh=generator)
    ctx = ExportContext(rel_path="simulations/pipe", dimension=3)
    raw = manager.to_fs(ctx)
    gen = raw["generator"]
    assert gen == {
        "_type": "BlockMeshGenerator",
        "path": "simulations/pipe",
        "units": "mm",
        "x_limits": [-10, 20],
        "y_limits": [0, 6],
        "z_limits": [0, 3],
        "spacing": 1,
        "far_spacing": 4,
        "regions": ["fluid"],
    }
    native = dict(
        gen,
        x_limits={"value": [-1, 2], "units": "cm", "scale": 2},
        mesher={"kind": "blocks", "expand_booleans": False},
    )
    restored = fs.MeshManager.from_fs({"generator": native})
    loaded = restored.mesh.to_fs()
    assert loaded == {**native, "x_limits": [-20, 40]}
    with pytest.raises(ValueError, match="3D"):
        generator.to_fs(ExportContext(dimension=2))


@pytest.mark.parametrize(
    "bad",
    [
        {"x_limits": [2, 1]},
        {"spacing": 0},
        {"units": "s"},
        {"spacing": 2, "far_spacing": 1},
    ],
)
def test_invalid_block_generator(bad):
    fields = dict(x_limits=[0, 1], y_limits=[0, 1], z_limits=[0, 1])
    with pytest.raises(ValueError):
        fs.BlockMeshGenerator(**{**fields, **bad}).to_fs()


def test_graph_rejects_an_ambiguous_grid():
    data = xr.DataArray(
        np.ones((2, 2)), dims=("x", "y"), coords={"x": [0, 0], "y": [0, 1]}
    )
    with pytest.raises(ValueError, match="increasing"):
        fs.ImplicitSurface.graph("level", data, units="mm")


def test_add_surface_preserves_layer_order_and_implicit_alias():
    model = fs.LayeredModel(name="layers", dimension=2, x_limits=[0, 10])
    model.add_surface(depth=0, name="top")
    model.add_layer(name="earth", physics="acoustic", properties={"vp": 1.5, "rho": 1})
    model.add_surface(2, name="bottom")
    ball = fs.ImplicitSurface("ball", "sphere", c=[1, 1], r=0.5)
    assert model.add_surface(ball) is ball
    cut = fs.ImplicitSurface("cut", "plane", p0=[0, 0], n=[0, 1])
    assert model.add_surface(surface=cut) is cut
    with pytest.raises(ValueError, match="already used"):
        model.add_implicit_surface(ball)
    with pytest.raises(TypeError):
        model.add_surface(2, surface=ball)
    assert model.surface_names == ["top", "bottom"]
    assert [s["name"] for s in model.to_fs()["surfaces"]] == [
        "top",
        "bottom",
        "ball",
        "cut",
    ]


def test_volume_builder_coaxial_regions_named_boundaries_and_reload():
    g = fs.geometry
    axis = g.Line((1, 2, 3), "x", units="mm")
    tube = g.Cylinder(axis=axis, radius=2, name="bore")
    shell = g.Cylinder(axis=axis, radius=2.2)
    inlet = g.Plane((-2, 0, 0), "x", units="mm", name="inlet")
    outlet = g.Plane((5, 0, 0), "x", units="mm", name="outlet")
    span = inlet.positive & outlet.negative
    sphere = g.Sphere(axis.origin, fs.ureg.mm * 0.2, name="bubble")
    level = g.GraphSurface(
        xr.DataArray([1, 2], dims="x", coords={"x": [0, 4]}), units="mm"
    )
    model = fs.ModelBuilder(dimension=3)
    steel = model.add_region(
        fs.Region(
            "steel", shell.inside & tube.outside & span, "elastic", mesh_block_id=9
        )
    )
    water = model.append(
        fs.Region(
            "water",
            (tube.inside & span & level.negative) - sphere,
            "acoustic",
            priority=2,
        )
    )
    raw = model.to_fs()
    assert steel.mesh_block_id == 9 and water.mesh_block_id == 1
    assert model.regions["water"] is water
    assert [s["mesh_block_id"] for s in raw["subdomains"]] == [9, 1]
    assert [r["mesh_block_id"] for r in raw["regions"]] == [9, 1]
    assert [s["_type"] for s in raw["surfaces"]].count("plane") == 2
    assert len(raw["surfaces"]) == 6
    assert tube.boundary == "bore"
    assert raw["regions"][0]["geometry"]["a"]["b"] == {"surface": "bore", "sign": -1}
    ends = [s["p0"][0] for s in raw["surfaces"] if s["_type"] == "plane"]
    assert ends == pytest.approx([-0.002, 0.005])
    assert (
        model.interface(steel, water)
        == model.interface("water", "steel")
        == "interface_water_steel"
    )
    assert sphere.boundary == "bubble"
    assert raw["regions"][1]["geometry"]["b"] == {"surface": sphere.boundary}
    loaded = fs.ModelBase.from_fs(raw)
    assert isinstance(loaded, fs.ModelBuilder)
    assert loaded.to_fs() == raw
    loaded.append(fs.Region("ball", sphere, "acoustic"))
    assert loaded.subdomains["ball"].mesh_block_id == 2


def test_failed_region_registration_leaves_builder_consistent():
    g = fs.geometry
    a = g.Sphere([0, 0, 0], 1, name="bubble")
    b = g.Sphere([1, 0, 0], 1, name="bubble")
    model = fs.ModelBuilder(dimension=3)
    model.append(fs.Region("one", a, "acoustic"))
    before = model.to_fs()
    with pytest.raises(ValueError, match="Conflicting"):
        model.append(fs.Region("two", g.Sphere([3, 0, 0], 1) | b, "acoustic"))
    with pytest.raises(ValueError, match="already used"):
        model.append(fs.Region("ONE", b, "acoustic"))
    with pytest.raises(ValueError, match="block ID"):
        model.append(fs.Region("two", b, "acoustic", mesh_block_id=1))
    assert model.to_fs() == before


def test_oblique_finite_cylinder_graph_and_section_through_a_void():
    g = fs.geometry
    axis = g.Line(direction=[1, 1, 0])
    tube = g.Cylinder(axis=axis, radius=0.5)
    inlet = g.Plane(axis.direction, axis.direction)
    outlet = g.Plane(2 * axis.direction, axis.direction)
    segment = tube.inside & inlet.positive & outlet.negative
    samples = np.array(
        [1.5 * axis.direction, 3 * axis.direction, 1.5 * axis.direction + [0, 0, 1]]
    )
    assert list(segment._field(samples) < 0) == [True, False, False]
    assert list(tube.inside._field(samples) < 0) == [True, True, False]
    assert list(tube.outside._field(samples) < 0) == [False, False, True]
    level = g.GraphSurface(
        xr.DataArray(
            [[0, 1], [2, 3]], dims=("y", "x"), coords={"x": [0, 1], "y": [0, 1]}
        ),
        units="mm",
    )
    np.testing.assert_allclose(
        level.negative._field(np.array([[0.0005, 0.0005, 0.001]])), [-0.0005]
    )
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    water = g.Sphere([0, 0, 0], 2) - g.Sphere([0, 0, 0], 1)
    cross = water.section(g.Plane(normal="x"))
    ax = cross.plot(resolution=101)
    try:
        assert ax.get_aspect() == 1
        assert len(ax.collections) > 0
        # Sample the rendered section at its centre and in the surrounding material.
        ax.figure.canvas.draw()
        pixels = np.asarray(ax.figure.canvas.buffer_rgba())

        def rgb(y):
            px, py = ax.transData.transform((y, 0)).astype(int)
            return pixels[-1 - py, px, :3]

        assert np.all(rgb(0) == 255)
        assert np.any(rgb(1.5) != 255)
    finally:
        plt.close(ax.figure)


def test_touching_volumes_share_one_oriented_plane():
    g = fs.geometry
    a = g.Plane((1, 2, 3), "x")
    b = g.Plane((1, 0, 0), (-1, 0, 0))
    model = fs.ModelBuilder(dimension=3)
    model.append(fs.Region("west", a.negative, "acoustic"))
    model.append(fs.Region("east", b.negative, "elastic"))
    data = model.to_fs()
    assert a.boundary == b.boundary
    assert len(data["surfaces"]) == 1
    assert data["regions"][0]["geometry"] == {"surface": a.boundary}
    assert data["regions"][1]["geometry"] == {"surface": a.boundary, "sign": -1}


def test_named_end_surfaces_trim_both_materials():
    g = fs.geometry
    axis = g.Line(direction="x", units="mm")
    bore = g.Cylinder(axis=axis, radius=4, name="bore")
    wall = g.Cylinder(axis=axis, radius=5, name="wall")
    inlet = g.Plane(point=(-5, 0, 0), normal="x", name="inlet", units="mm")
    # The outlet is asymmetric in y and z. Its x positions are in cm.
    profile = xr.DataArray(
        [[0.3, 0.5], [0.6, 0.8]],
        dims=("y", "z"),
        coords={"y": [-5, 5], "z": [-5, 5]},
        attrs={"units": "cm"},
    )
    outlet = g.GraphSurface(profile, axis="x", units="mm", name="outlet")
    span = inlet.positive & outlet.negative
    water, steel = bore.inside & span, wall.inside & bore.outside & span

    probes = (
        np.array([[-6, 0, 0], [5, 0, 0], [6, 0, 0], [6, 3, 1], [0, 4.5, 0]]) * 0.001
    )
    assert list(water._field(probes) < 0) == [False, True, False, True, False]
    assert list(steel._field(probes) < 0) == [False, False, False, False, True]
    np.testing.assert_allclose(
        np.array(water._bounds()) * 1000, [[-5, -4, -4], [8, 4, 4]]
    )
    assert list(outlet.positive._field(probes) < 0) == [
        False,
        False,
        True,
        False,
        False,
    ]
    np.testing.assert_allclose(
        steel._bounds(), ([-0.005, -0.005, -0.005], [0.008, 0.005, 0.005])
    )

    model = fs.ModelBuilder(dimension=3)
    model.append(fs.Region("water", water, "acoustic"))
    model.append(fs.Region("steel", steel, "elastic"))
    raw = model.to_fs()
    assert [s["name"] for s in raw["surfaces"]] == ["bore", "inlet", "outlet", "wall"]
    for region in raw["regions"]:
        assert region["geometry"]["b"] == {
            "_type": "intersection",
            "a": {"surface": "inlet", "sign": -1},
            "b": {"surface": "outlet"},
        }
    assert fs.ModelBase.from_fs(raw).to_fs() == raw
    bc = fs.BoundaryCondition(
        boundaries=[inlet.boundary, outlet.boundary], conditions="impedance"
    )
    assert bc.to_fs()["boundaries"] == ["inlet", "outlet"]


def test_open_oblique_cylinder_and_curved_inlet():
    g = fs.geometry
    axis = g.Line(origin=(2, -1, 0), direction=(1, 1, 0))
    cylinder = g.Cylinder(axis=axis, radius=0.5)
    along = axis.origin + np.array([[-100], [100]]) * axis.direction
    np.testing.assert_allclose(cylinder._field(along), -0.5)
    np.testing.assert_allclose(cylinder._field(along + [0, 0, 1]), 0.5)
    inlet = g.GraphSurface(
        xr.DataArray([3, 4], dims="y", coords={"y": [-1, 1]}),
        axis="x",
        name="inlet",
        units="m",
    )
    stop = g.Plane((8, 0, 0), (-1, 0, 0), name="outlet")
    span = inlet.positive & stop.positive
    lo, hi = span._bounds()
    assert (lo[0], hi[0]) == (3, 8)
    model = fs.ModelBuilder(dimension=3)
    model.append(fs.Region("pipe", cylinder & span, "acoustic"))
    expr = model.to_fs()["regions"][0]["geometry"]["b"]
    assert expr["a"] == {"surface": "inlet", "sign": -1}
    assert expr["b"] == {"surface": "outlet"}


def test_open_cylinder_transverse_section_infers_limits():
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    g = fs.geometry
    tube = g.Cylinder(axis=g.Line((1, 2, 3), "x", units="mm"), radius=4)
    ax = tube.section(g.Plane(normal="x", units="mm")).plot(resolution=51)
    try:
        np.testing.assert_allclose(ax.get_xlim(), [-2.32, 6.32])
        np.testing.assert_allclose(ax.get_ylim(), [-1.32, 7.32])
        assert len(ax.collections) > 0
    finally:
        plt.close(ax.figure)
