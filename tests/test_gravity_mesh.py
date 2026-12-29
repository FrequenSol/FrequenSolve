"""Mixed 3D gravity elements, local integration refinement and nodal pullbacks."""

import os
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging._steady_problem import _density_gradient
from frequensolve.mesh._volume import (
    CORNERS,
    TETS,
    gradient_matrix,
    subdivisions,
    volume_rule,
)
from frequensolve.simulation.jobs import _gravity
from frequensolve.units import ureg as u

FACES = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
]
GROUPS = {
    "Hexas": [list(range(8))],
    "Prisms": [[0, 1, 2, 4, 5, 6], [0, 2, 3, 4, 6, 7]],
    "Pyramids": [[*face, 8] for face in FACES],
    "Tetras": TETS.tolist(),
}
XYZ = np.vstack([CORNERS, [[0.5, 0.5, 0.5]]])


def mixed(tmp_path, *, separate=False):
    """Four adjacent 100 m cubes spanning x=0..400 m, each tiled differently."""
    points = []
    sections = []
    for i, (kind, entries) in enumerate(GROUPS.items()):
        offset = len(points) + 1
        points.extend(XYZ * 0.1 + [i * 0.1, 0.0, 0.0])
        sections.extend(
            [f"${kind}", f"@Count = {len(entries)}", "@TypePos = 1", "@DomainPos = 2"]
        )
        for row in entries:
            sections.append(
                f"Linear {i+1 if separate else 1} "
                + " ".join(str(offset + k) for k in row)
            )
        sections.append(f"$End{kind}")
    path = tmp_path / "mixed.gmp"
    path.write_text(
        "\n".join(
            [
                "@Version = 2",
                "@Dimension = 3",
                '@Units = "km"',
                "$Points",
                f"@Count = {len(points)}",
                "@TypePos = 1",
                "@IndexPos = 2",
                *[
                    f"Point {i+1} {x:.10f} {y:.10f} {z:.10f}"
                    for i, (x, y, z) in enumerate(points)
                ],
                "$EndPoints",
                *sections,
            ]
        )
    )
    model = fs.ModelBase(dimension=3)
    for k in range(4 if separate else 1):
        model.add_subdomain(
            fs.ModelSubdomain(
                k + 1,
                name="rock" if not k else f"block{k+1}",
                properties={"density": 2400.0 + 100 * k},
            )
        )
    sim = fs.SeismicSimulation(
        name="mixed", dimension=3, model=model, physics="gravity", project_path=tmp_path
    )
    sim.mesh = fs.MeshManager(file=path, format="gmp")
    sim.solver = fs.SolverConfig(precision="double")
    sim.acquisition.add_receiver_group(
        "observatory",
        fs.PointProbe(_gravity.CHANNELS),
        coords=[[5, 11, -25], [135, 100, -200], [440, 50, -50]],
    )
    return sim


def volume(p):
    return sum(
        w * abs(np.linalg.det((p - p[:, :1]).transpose(0, 2, 1) @ d))
        for _, d, w in volume_rule(p.shape[1])
    )


@pytest.mark.parametrize("kind", GROUPS)
def test_children_preserve_volume_and_affine_fields(kind):
    p = XYZ[GROUPS[kind]] @ np.array(
        [[1.0, 0.1, 0.5], [0.0, 1.0, 0.2], [0.2, 0.0, 1.0]]
    )
    total = np.zeros(len(p))
    for rule in subdivisions(p.shape[1]):
        np.testing.assert_allclose(rule.sum(axis=-1), 1)
        children = (rule[None] @ p[:, None]).reshape(-1, rule.shape[1], 3)
        total += volume(children).reshape(len(p), -1).sum(axis=1)
    np.testing.assert_allclose(total, volume(p), rtol=1.0e-14)


def test_mixed_materials_and_refinement(tmp_path):
    sim = mixed(tmp_path, separate=True)
    job = fs.SteadyJob("field", sim)
    _, arr = _gravity.inputs(job)
    assert arr["elements"].shape == (15, 25)
    np.testing.assert_array_equal(
        arr["elements"][:, 0], np.repeat([8, 6, 5, 4], [1, 2, 6, 6])
    )
    np.testing.assert_allclose(
        arr["density"][0], np.repeat([2400, 2500, 2600, 2700], [1, 2, 6, 6])
    )
    sim.mesh.set_receiver_grading(d1=55 * u.m, factor=4)
    _, fine = _gravity.inputs(job)
    assert 15 < len(fine["elements"]) < 15 * 64
    assert np.count_nonzero(fine["density"] == 2400) > 1
    assert np.count_nonzero(fine["density"] == 2700) == 6
    job.save()
    restored = job.load_saved()
    assert restored.to_fs()["_gravity_input"] == job.to_fs()["_gravity_input"]


@pytest.mark.parametrize(
    "controls",
    [
        im.MeshParameters("density", "rock", limits=(1900, 2900)),
        im.GridParameters("density", "rock", shape=[4, 2, 2]),
        im.DepthProfile("density", "rock", count=3),
    ],
)
def test_unstructured_covector(tmp_path, controls):
    sim = mixed(tmp_path)
    job = fs.SteadyJob("survey", sim)
    problem = im.ImagingProblem.from_forward(job, controls=controls, observed=job)
    if isinstance(controls, im.MeshParameters):
        c = problem.space.resolved_blocks[0].control
        assert c.size == 21
        L = gradient_matrix(c)
        np.testing.assert_allclose(
            np.linalg.norm(L @ (c.nodes[:, 0] * 0.001)) ** 2, 0.004, rtol=1.0e-12
        )
        assert np.linalg.norm(L @ np.ones(c.size)) < 1.0e-12
        state = problem.simulation_at(problem.space.random(seed=2) * 0.001)
        saved = fs.SteadyJob("nodal", state)
        saved.save()
        assert (
            saved.load_saved().to_fs()["_gravity_input"]
            == saved.to_fs()["_gravity_input"]
        )
    direction = problem.space.random(seed=9).values

    def rho(h):
        s = problem.simulation_at(direction * h)
        return _gravity.material(s, s.model)[1][0]

    r = np.random.default_rng(12).normal(size=len(rho(0)))
    derivative = _density_gradient(problem.simulation_at(), problem.space, r)
    np.testing.assert_allclose(
        direction @ derivative.values,
        r @ (rho(0.0001) - rho(-0.0001)) / 0.0002,
        rtol=1.0e-7,
    )


def test_vtu_and_tag_binding(tmp_path):
    pv = pytest.importorskip("pyvista")
    sim = mixed(tmp_path)
    grid = pv.UnstructuredGrid([4, 0, 1, 2, 4, 5, 0, 1, 2, 3, 8], [10, 14], XYZ)
    grid.cell_data["mesh_block_id"] = np.array([1, 1])
    path = tmp_path / "test.vtu"
    grid.save(path)
    sim.mesh = fs.MeshManager(file=path, format="vtu")
    job = fs.SteadyJob("volume", sim)
    assert set(_gravity.inputs(job)[1]["elements"][:, 0]) == {4, 5}
    grid.cell_data["mesh_block_id"] = np.array([1, 9])
    grid.save(path)
    with pytest.raises(ValueError, match="block 9"):
        _gravity.inputs(job)


@pytest.mark.integration
def test_mixed_native_fields_and_density_gradient(tmp_path):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    sim = mixed(tmp_path)
    sim.mesh.set_receiver_grading(d1=220 * u.m, factor=4)
    target = fs.SteadyJob("observed", sim)
    box = fs.LayeredModel(dimension=3, x_limits=[0, 400], y_limits=[0, 100])
    box.add_surface(name="top", depth=0)
    box.add_layer(name="rock", properties={"density": 2400.0})
    box.add_surface(name="bottom", depth=100.0)
    other = fs.SeismicSimulation(
        name="box", dimension=3, model=box, physics="gravity", project_path=tmp_path
    )
    other.solver = fs.SolverConfig(precision="double")
    other.acquisition = sim.acquisition
    other += box.hex_mesh_generator(n=[1, 1, 1])
    analytic = fs.SteadyJob("field", other)
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        site.run(analytic, check=True)
        site.run(target, check=True)
        np.testing.assert_allclose(
            target.results.to_array(),
            analytic.results.to_array(),
            atol=1.0e-9,
            rtol=2.0e-9,
        )
        start = mixed(tmp_path)
        start.mesh.set_receiver_grading(d1=54 * u.m, factor=4)
        start.name = "start"
        start.model.subdomains[0].properties["rho"] = 2370.0
        problem = im.ImagingProblem.from_forward(
            target,
            simulation=start,
            observed=target,
            controls=im.MeshParameters("density", "rock"),
            site=site,
        )
        h = problem.space.random(seed=17).values * 0.0001
        fd = (problem.value(h) - problem.value(-h)) / 2
        np.testing.assert_allclose(problem.gradient().values @ h, fd, rtol=1.0e-6)
        first = problem.value()
        fit = im.Inversion(
            problem, stages=[im.Stage(iterations=2)], regularization=im.Tikhonov(0.01)
        ).run()
        assert problem.value(fit.state) < first


def test_graded_mesh_continuity_and_control_count(tmp_path):
    sim = mixed(tmp_path)
    sim.mesh.set_receiver_grading(d1=54 * u.m, factor=4)
    job = fs.SteadyJob("stations", sim)
    problem = im.ImagingProblem.from_forward(
        job, observed=job, controls=im.MeshParameters("density", "rock")
    )
    c = problem.space.resolved_blocks[0].control
    assert 21 < c.size < len(c.nodes)
    assert len(c.constraints) > 0
    np.testing.assert_allclose(c.prolongation() @ c.nodes[c.free], c.nodes)
    np.testing.assert_allclose(gradient_matrix(c) @ np.ones(c.size), 0.0, atol=1.0e-14)
    start = problem.simulation_at()
    h = problem.space.random(seed=4).values * 0.001
    first, rho, _ = _gravity.material(start, start.model)
    next_sim = problem.simulation_at(h)
    second, updated, _ = _gravity.material(next_sim, next_sim.model)
    np.testing.assert_array_equal(first, second)
    r = np.random.default_rng(2).normal(size=rho.size)
    gradient = _density_gradient(start, problem.space, r)
    np.testing.assert_allclose(r @ (updated - rho)[0], h @ gradient.values, rtol=1.0e-8)
    output = fs.SteadyJob("graded", next_sim)
    output.save()
    assert (
        output.load_saved().to_fs()["_gravity_input"]
        == output.to_fs()["_gravity_input"]
    )


@pytest.mark.parametrize(
    "kind", ["Tetras", "Prisms", "Pyramids", "Hexas", "triangle", "quad"]
)
def test_mixed_reservoir_elements(kind):
    pv = pytest.importorskip("pyvista")
    from frequensolve.simulation.reservoir import _reservoir_cells

    section = kind in ("triangle", "quad")
    ids = {"triangle": [0, 1, 2], "quad": [0, 1, 2, 3]}.get(kind)
    if ids is None:
        ids = GROUPS[kind][0]
    cell_type = {
        "triangle": 5,
        "quad": 9,
        "Tetras": 10,
        "Prisms": 13,
        "Pyramids": 14,
        "Hexas": 12,
    }[kind]
    grid = pv.UnstructuredGrid([len(ids), *ids], [cell_type], XYZ)
    grid["porosity"] = np.full(9, 0.2)
    for phase, sat, density in (
        ("water", 0.8, 1000.0),
        ("oil", 0.2, 800.0),
        ("gas", 0.0, 100.0),
    ):
        grid[phase + "_saturation"] = np.full(9, sat)
        grid[phase + "_density_kg_m3"] = np.full(9, density)
    cells, mass = next(_reservoir_cells(grid, 10 if section else None))
    np.testing.assert_allclose(mass, [192.0])
    if cells.shape[1] == 25:
        assert cells[0, 0] == (2 if section else 1) * len(ids)


@pytest.mark.integration
def test_warped_brick_against_independent_volume_quadrature(tmp_path):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    pv = pytest.importorskip("pyvista")
    sim = mixed(tmp_path)
    points = CORNERS.astype(float) * 100
    points[2, 2] = 16.0
    points[6, 2] = 138.0
    grid = pv.UnstructuredGrid([8, *range(8)], [12], points)
    path = tmp_path / "warped.vtu"
    grid.save(path)
    sim.mesh = fs.MeshManager(file=path, format="vtu")
    job = fs.SteadyJob("warped", sim)
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        site.run(job, check=True)
    # Integrate over the actual volume with z = 16*x*y + t*(100+22*x*y).
    nodes, w = np.polynomial.legendre.leggauss(48)
    x, y, t = np.meshgrid(*[(nodes + 1) / 2] * 3, indexing="ij")
    height = 100 + 22 * x * y
    xyz = np.stack([100 * x, 100 * y, 16 * x * y + t * height], axis=-1)
    mass = 2400.0 * 1.0e4 * height * np.einsum("i,j,k->ijk", w, w, w) / 8
    out = job.results
    for i, station in enumerate(_gravity.stations(sim)[0]):
        r = xyz - station
        d2 = np.sum(r * r, axis=-1)
        kernel = 6.67430e-11 * mass / d2**1.5
        acc = (kernel[..., None] * r).sum(axis=(0, 1, 2)) * 1.0e5
        tensor = (
            kernel[..., None, None]
            * (3 * r[..., None] * r[..., None, :] / d2[..., None, None] - np.eye(3))
        ).sum(axis=(0, 1, 2)) * 1.0e9
        expected = np.r_[acc, np.diag(tensor), tensor[0, 1], tensor[0, 2], tensor[1, 2]]
        np.testing.assert_allclose(
            out.to_array().values[:, i], expected, atol=1.0e-8, rtol=2.0e-7
        )


def test_gmsh_physical_groups(tmp_path):
    meshio = pytest.importorskip("meshio")
    sim = mixed(tmp_path, separate=True)
    path = tmp_path / "two.msh"
    raw = meshio.Mesh(
        XYZ,
        [("tetra", np.array([[0, 1, 2, 4], [0, 2, 3, 4]]))],
        cell_data={
            key: [np.array([1, 2])] for key in ("gmsh:physical", "gmsh:geometrical")
        },
    )
    meshio.write(path, raw, file_format="gmsh22")
    sim.mesh = fs.MeshManager(file=path, format="Gmsh")
    job = fs.SteadyJob("imported", sim)
    np.testing.assert_allclose(_gravity.inputs(job)[1]["density"], [[2400.0, 2500.0]])


def test_high_order_volume_geometry(tmp_path):
    pv = pytest.importorskip("pyvista")
    sim = mixed(tmp_path)
    p = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0.5, 0, -0.1],
            [0.5, 0.5, 0],
            [0, 0.5, 0],
            [0, 0, 0.5],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ]
    )
    grid = pv.UnstructuredGrid([10, *range(10)], [24], p)
    grid.cell_data["mesh_block_id"] = np.array([1])
    grid.save(tmp_path / "curved.vtu")
    sim.mesh = fs.MeshManager(file="curved.vtu", format="vtu")
    a = _gravity.inputs(fs.SteadyJob("curve", sim))[1]["elements"]
    assert set(a[:, 0]) == {4}
    assert len(a) > 1
    assert a[:, 3::3].min() < -0.05


@pytest.mark.integration
def test_local_grading_converges_for_density_ramp(tmp_path):
    """Measure actual attraction error against a continuous, nonconstant density."""
    import xarray as xr

    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")

    rho = xr.DataArray(
        [1800.0, 3000.0],
        dims="z",
        coords={"z": ("z", [0.0, 100.0], {"units": "m"})},
        attrs={"units": "kg/m^3"},
    )
    model = fs.LayeredModel(dimension=3, x_limits=[0, 100], y_limits=[0, 100])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="rock", properties={"density": rho})
    model.add_surface(name="bottom", depth=100.0)
    q, w = np.polynomial.legendre.leggauss(48)
    x, y, z = np.meshgrid(*[50 * (q + 1)] * 3, indexing="ij")
    r2 = (x - 25) ** 2 + (y - 20) ** 2 + (z + 25) ** 2
    exact = (
        6.67430e-11
        * 1.0e5
        * 50**3
        * np.einsum("i,j,k,ijk", w, w, w, (1800.0 + 12 * z) * (z + 25) / r2**1.5)
    )
    errors = []
    sizes = []
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        for name in ("initial", "graded"):
            sim = fs.SeismicSimulation(
                name=name,
                dimension=3,
                model=model,
                physics="gravity",
                project_path=tmp_path,
            )
            sim += model.hex_mesh_generator(n=[1, 1, 1])
            sim.solver = fs.SolverConfig(precision="double")
            sim.acquisition.add_receiver_group(
                "surface", fs.PointProbe("gz"), coords=[[25, 20, -25]]
            )
            if name == "graded":
                sim.mesh.set_receiver_grading(d0=40, d1=120, factor=16)
            job = fs.SteadyJob("ramp", sim)
            sizes.append(_gravity.inputs(job)[1]["density"].size)
            site.run(job, check=True)
            errors.append(abs(job.results.gz.item() / exact - 1))
    assert sizes[0] < sizes[1] < 16**3
    assert errors[1] < errors[0] / 2
