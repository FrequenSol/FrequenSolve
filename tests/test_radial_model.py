"""Radial model authoring, units, topology, and material ownership."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from frequensolve.model import ModelBase, RadialModel
from frequensolve.units import Q_

WATER = {"Vp": Q_(1500, "m/s"), "Rho": Q_(1000, "kg/m^3")}
STEEL = {"Vp": Q_(5800, "m/s"), "Vs": Q_(3100, "m/s"), "Rho": Q_(7800, "kg/m^3")}


def pipe(dimension=2):
    model = RadialModel(
        dimension=dimension, units="mm", z_limits=[-4, 4] if dimension == 3 else None
    )
    model.add_layer(
        name="fluid", radius=Q_(1, "cm"), properties=WATER, physics="acoustic"
    )
    model.add_layer(
        name="casing", thickness=Q_(500, "um"), properties=STEEL, physics="elastic"
    )
    model.add_layer(name="bath", radius=[16, 18], properties=WATER, physics="acoustic")
    return model


@pytest.mark.parametrize("dimension", [2, 3])
def test_units_and_round_trip(dimension):
    model = pipe(dimension)
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[0] * dimension,
        radius=Q_(1000, "um"),
        properties=STEEL,
        physics="elastic",
    )
    payload = model.to_fs()
    assert model.layers[1]["radii"] == [10.5, 10.5]
    assert payload["subdomains"][3]["physics"] == "elastic"
    assert ModelBase.from_fs(payload).to_fs() == payload


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf, [1, 2, 3]])
def test_invalid_layer_is_atomic(radius):
    model = RadialModel()
    with pytest.raises(ValueError):
        model.add_layer(name="bad", radius=radius, properties=WATER)
    assert not model.layers and not model.subdomains


def test_nested_ellipses_and_unique_names():
    model = pipe()
    for kwargs in [
        dict(radius=[17, 17]),
        dict(radius=18, thickness=1),
        dict(radius=19, name="fluid"),
    ]:
        with pytest.raises(ValueError):
            model.add_layer(properties=WATER, **{"name": "bad", **kwargs})
    assert len(model.layers) == 3


@pytest.mark.parametrize(
    "center,radius,host",
    [
        ([9.5, 0], 1, "fluid"),
        ([0, 0], 1, "casing"),
        ([0, 0], -1, "fluid"),
        ([0, 0], 1, "unknown"),
    ],
)
def test_inclusions_respect_host(center, radius, host):
    model = pipe()
    with pytest.raises(ValueError):
        model.add_inclusion(
            name="bad", center=center, radius=radius, host=host, properties=STEEL
        )
    assert not model.inclusions


def test_inclusions_reject_overlap_and_end_contact():
    model = pipe(3)
    model.add_inclusion(
        name="one", center=[0, 0, 0], radius=1, host="fluid", properties=STEEL
    )
    for c in ([2, 0, 0], [0, 0, 3]):
        with pytest.raises(ValueError):
            model.add_inclusion(
                name="two", center=c, radius=1, host="fluid", properties=STEEL
            )
    assert len(model.inclusions) == 1


def _section(path, name):
    """Parse the numeric GMP table, excluding section metadata."""
    text = path.read_text().split(f"${name}\n")[1].split(f"$End{name}")[0]
    return [row.split() for row in text.splitlines() if row and not row.startswith("@")]


@pytest.mark.parametrize("dimension", [2, 3])
def test_conforming_mesh_materials_and_orientation(tmp_path, dimension):
    pytest.importorskip("gmsh")
    model = pipe(dimension)
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[0] * dimension,
        radius=1,
        properties=STEEL,
        physics="elastic",
    )
    path = tmp_path / "pipe.gmp"
    manager = model.mesh(path, element_size=3, curvature_points=24)
    assert manager.file == path
    vertices = np.array(
        [[float(v) for v in row[2:]] for row in _section(path, "Points")]
    )
    rows = _section(path, "Triangles" if dimension == 2 else "Tetras")
    domains = np.array([int(row[1]) for row in rows])
    cells = np.array([[int(v) for v in row[2:]] for row in rows]) - 1
    assert set(domains) == {1, 2, 3, 4}
    points = vertices[cells]
    assert np.all(np.linalg.det(points[:, 1:] - points[:, :1]) > 0)
    centroids = points.mean(axis=1)
    # No element in the inclusion may straddle the host or another material.
    assert np.all(np.linalg.norm(centroids[domains == 4], axis=1) < 1)
    # Every outer boundary node belongs to a volume cell.
    assert set(cells.ravel()) == set(range(len(vertices)))
    if dimension == 2:
        arcs = [row for row in _section(path, "Curves") if row[0] == "Arc"]
        assert arcs
        for row in arcs:
            a, b = (vertices[int(i) - 1] for i in row[1:3])
            center = np.array(row[3:], dtype=float)
            assert np.isclose(np.linalg.norm(a - center), np.linalg.norm(b - center))


def test_meshing_preserves_an_existing_gmsh_session(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    try:
        gmsh.model.add("user_geometry")
        gmsh.model.occ.addDisk(0, 0, 0, 3, 3)
        gmsh.model.occ.synchronize()
        original = gmsh.option.getNumber("Mesh.MeshSizeMax")
        pipe().mesh(tmp_path / "mesh.gmp", element_size=3, curvature_points=16)
        assert gmsh.model.getCurrent() == "user_geometry"
        assert len(gmsh.model.getEntities(2)) == 1
        assert gmsh.option.getNumber("Mesh.MeshSizeMax") == original
    finally:
        gmsh.finalize()


def test_meshing_owns_gmsh_session_in_worker_thread(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    model = pipe()
    path = tmp_path / "mesh.gmp"

    with ThreadPoolExecutor(max_workers=1) as executor:
        failed = executor.submit(model.mesh, tmp_path, element_size=3)
        with pytest.raises(IsADirectoryError):
            failed.result()
        assert not gmsh.isInitialized()

        executor.submit(model.mesh, path, element_size=3).result()
        assert path.is_file()
        assert not gmsh.isInitialized()


def test_radial_material_uses_unoccupied_block_ids():
    from frequensolve.model import ModelSubdomain

    model = RadialModel()
    model.add_subdomain(
        ModelSubdomain(mesh_block_id=2, name="existing", properties=WATER)
    )
    core = model.add_layer(name="core", radius=1, properties=WATER)
    shell = model.add_layer(name="shell", radius=2, properties=STEEL)

    assert [core.mesh_block_id, shell.mesh_block_id] == [1, 3]
    assert [part["mesh_block_id"] for part in model.to_fs()["subdomains"]] == [2, 1, 3]


def test_radial_pml_carries_physical_geometry():
    model = RadialModel(center=Q_([1, 2], "cm"), units="mm")
    model.add_layer(name="bath", radius=20, properties=WATER)
    payload = model.pml(pml_wavelengths=0.75).to_fs()
    assert payload["boundaries"] == ["radial_outer"]
    assert payload["pml_advanced"]["radial"]["center_x"] == {"value": 10, "units": "mm"}
    assert payload["pml_advanced"]["radial"]["radius"] == {"value": 20, "units": "mm"}
    with pytest.raises(ValueError, match="circular exterior"):
        pipe().pml()


@pytest.mark.parametrize("with_particles", [False, True])
def test_coarse_thin_casing_has_positive_curved_jacobians(tmp_path, with_particles):
    """Straight triangle orientation alone misses inversions after exact curving."""
    pytest.importorskip("gmsh")
    model = RadialModel(units="mm")
    model.add_layer(name="fluid", radius=10, properties=WATER)
    model.add_layer(name="casing", thickness=0.5, properties=STEEL, physics="elastic")
    model.add_layer(name="bath", radius=16, properties=WATER)
    if with_particles:
        rng = np.random.default_rng(4)
        for i, center in enumerate(rng.uniform(-5, 5, size=(8, 2))):
            model.add_inclusion(
                name=f"grain{i}",
                host="fluid",
                center=center,
                radius=0.05,
                properties=STEEL,
                physics="elastic",
            )
    path = tmp_path / "coarse.gmp"
    model.mesh(path, element_size=4, curvature_points=12)
    _assert_positive_curved_jacobians(path)


def _assert_positive_curved_jacobians(path):
    points = np.array([row[2:] for row in _section(path, "Points")], dtype=float)
    arcs = {
        tuple(sorted(int(v) - 1 for v in row[1:3])): np.array(row[3:], dtype=float)
        for row in _section(path, "Curves")
        if row[0] == "Arc"
    }
    samples = np.array(
        [
            (a, b)
            for a in np.linspace(0.01, 0.98, 15)
            for b in np.linspace(0.01, 0.98, 15)
            if a + b < 0.99
        ]
    )
    for row in _section(path, "Triangles"):
        if row[0] != "TI":
            continue
        vertices = np.array(row[2:], dtype=int) - 1

        def mapped(q):
            weights = np.column_stack((1 - q.sum(axis=1), q))
            result = weights @ points[vertices]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                center = arcs.get(tuple(sorted(vertices[[a, b]])))
                if center is None:
                    continue
                first, last = points[vertices[[a, b]]]
                va, vb = first - center, last - center
                angle = np.arctan2(np.linalg.det([va, vb]), va @ vb)
                t = (weights[:, b] - weights[:, a] + 1) / 2
                theta = np.arctan2(va[1], va[0]) + angle * t
                curve = center + np.linalg.norm(va) * np.column_stack(
                    (np.cos(theta), np.sin(theta))
                )
                chord = (1 - t[:, None]) * first + t[:, None] * last
                result += (curve - chord) * (
                    weights[:, a] * weights[:, b] / (t * (1 - t))
                )[:, None]
            return result

        delta = 1e-5
        jacobian = np.stack(
            [
                (mapped(samples + delta * axis) - mapped(samples - delta * axis))
                / (2 * delta)
                for axis in np.eye(2)
            ],
            axis=-1,
        )
        assert np.min(np.linalg.det(jacobian)) > 0


@pytest.mark.parametrize("dimension", [2, 3])
def test_inclusion_exposes_unit_bearing_surface_for_grading(dimension):
    from frequensolve.mesh import MeshManager

    model = pipe(dimension)
    center = [1, 2] if dimension == 2 else [1, 2, 0]
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=center,
        radius=Q_(50, "um"),
        properties=STEEL,
        physics="elastic",
    )
    payload = model.to_fs()
    surface = next(s for s in payload["surfaces"] if s["name"] == "grain")
    assert surface == {
        "_type": "sphere",
        "name": "grain",
        "c": center,
        "r": 0.05,
        "units": "mm",
    }
    assert ModelBase.from_fs(payload).to_fs() == payload
    mesh = MeshManager()
    mesh.set_adapt(elems_per_wave=2, order=4)
    grading = mesh.add_surface_grading(
        "grain", d0=Q_(50, "um"), d1=Q_(0.3, "mm"), factor=4, power=2
    )
    assert grading.to_fs()["surface"] == "grain"
    assert grading.to_fs()["d1"] == {"value": 0.3, "units": "mm"}


def test_inclusion_surface_name_collision_is_atomic():
    from frequensolve.model.implicit_geometry import ImplicitSurface

    model = pipe()
    model.add_implicit_surface(ImplicitSurface("grain", "sphere", c=[0, 0], r=1))
    count = len(model.subdomains)
    with pytest.raises(ValueError, match="Surface name"):
        model.add_inclusion(
            name="grain",
            host="fluid",
            center=[0, 0],
            radius=1,
            properties=STEEL,
            physics="elastic",
        )
    assert len(model.subdomains) == count
    assert not model.inclusions


def test_coarse_background_does_not_clamp_small_particle_geometry(tmp_path):
    pytest.importorskip("gmsh")
    model = pipe()
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[0, 0],
        radius=0.03,
        properties=STEEL,
        physics="elastic",
    )
    path = tmp_path / "small.gmp"
    model.mesh(path, element_size=4, curvature_points=16)
    points = np.array([row[2:] for row in _section(path, "Points")], dtype=float)
    boundary = np.isclose(np.linalg.norm(points, axis=1), 0.03, rtol=1e-8)
    assert np.count_nonzero(boundary) >= 16


@pytest.mark.parametrize("dimension", [2, 3])
def test_material_only_inclusions_overlay_properties_without_new_domains(dimension):
    model = pipe(dimension)
    fluid = model.subdomains[0]
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[0] * dimension,
        radius=0.1,
        properties={"Vp": Q_(3000, "m/s"), "Rho": Q_(2650, "kg/m^3")},
        physics="acoustic",
        fitted=False,
    )
    assert len(model.subdomains) == 3
    assert model.inclusions[0]["mesh_block_id"] == fluid.mesh_block_id
    axes = ("x", "z") if dimension == 2 else ("x", "y", "z")
    variables = {f"radial_{axis}": np.array([0.0, 0.5]) for axis in axes}
    fields = {name: value.get() for name, value in fluid.fields.items()}
    result = fluid.properties["Vp"].expression.evaluate({}, variables, fields)
    np.testing.assert_allclose(result, [3000, 1500])
    assert ModelBase.from_fs(model.to_fs()).to_fs() == model.to_fs()


@pytest.mark.parametrize("core,ntri,nquad", [("triangles", 4, 8), ("ogrid", 0, 13)])
def test_circular_sector_seed_ignores_material_inclusions(tmp_path, core, ntri, nquad):
    model = RadialModel(units="mm")
    for name, radius in [("fluid", 10), ("wall", 11), ("bath", 15)]:
        model.add_layer(name=name, radius=radius, physics="acoustic", properties=WATER)
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[1, 2],
        radius=0.05,
        properties={"Vp": 3},
        fitted=False,
    )
    path = tmp_path / "seed.gmp"
    model.mesh(path, sectors=4, core=core)
    assert len(_section(path, "Triangles")) == ntri
    assert len(_section(path, "Quads")) == nquad
    # Each circular interface remains four exact quarter arcs, with no particle arcs.
    assert sum(row[0] == "Arc" for row in _section(path, "Curves")) == 12
    points = np.array([[float(v) for v in row[2:]] for row in _section(path, "Points")])
    area = 0.0
    for name in ("Triangles", "Quads"):
        for row in _section(path, name):
            xy = points[np.asarray(row[2:], int) - 1]
            signed = 0.5 * np.sum(
                xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)
            )
            assert signed > 0
            area += signed
    assert area == pytest.approx(2 * 15**2)


def test_material_inclusion_rejects_physics_change_atomically():
    model = pipe()
    before = model.to_fs()
    with pytest.raises(ValueError, match="host physics"):
        model.add_inclusion(
            name="grain",
            host="fluid",
            center=[0, 0],
            radius=0.1,
            properties=STEEL,
            physics="elastic",
            fitted=False,
        )
    assert model.to_fs() == before


def test_small_triangle_core_is_mesh_only(tmp_path):
    model = RadialModel(units="mm")
    model.add_layer(name="fluid", radius=10, physics="acoustic", properties=WATER)
    model.add_layer(name="bath", radius=15, physics="acoustic", properties=WATER)
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[7, 0],
        radius=0.1,
        properties={"Vp": 3000},
        fitted=False,
    )
    before = model.to_fs()
    path = tmp_path / "small_core.gmp"
    model.mesh(path, sectors=4, core_radius=Q_(0.25, "cm"))
    assert model.to_fs() == before
    tri = _section(path, "Triangles")
    quads = _section(path, "Quads")
    assert len(tri) == 4 and len(quads) == 8
    assert all(int(row[1]) == 1 for row in tri)
    assert sum(int(row[1]) == 1 for row in quads) == 4
    assert sum(row[0] == "Arc" for row in _section(path, "Curves")) == 12
    points = np.array([[float(v) for v in row[2:]] for row in _section(path, "Points")])
    for row in tri:
        radii = np.linalg.norm(points[np.asarray(row[2:], int) - 1], axis=1)
        np.testing.assert_allclose(sorted(radii), [0, 2.5, 2.5])


@pytest.mark.parametrize("radius", [0, -1, 10, 11, [1, 2]])
def test_invalid_mesh_core_radius(tmp_path, radius):
    model = RadialModel(units="mm")
    model.add_layer(name="fluid", radius=10, physics="acoustic", properties=WATER)
    with pytest.raises(ValueError, match="core_radius"):
        model.mesh(tmp_path / "bad.gmp", sectors=4, core_radius=radius)
