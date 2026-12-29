"""Read variable-order solver output with VTK and check interior field values."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.model.layered import LayeredModel

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("dim", [2, 3])
def test_lagrange_vtu_uses_local_degrees(tmp_path, dim):
    key = "FS_SAUCE_EXECUTABLE" if dim == 2 else "FS_SAUCE_EXECUTABLE_3D"
    solver = os.environ.get(key)
    if not solver:
        pytest.skip(f"set {key} to a {dim}D solver")
    pv = pytest.importorskip("pyvista")
    project = fs.Project(name="wave", path=tmp_path / "wave")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=dim)
    limits = {"y_limits": [0, 400]} if dim == 3 else {}
    model = LayeredModel(dimension=dim, x_limits=[0, 600], **limits)
    model.add_surface(name="top", depth=0)
    model.add_layer(name="water", properties={"vp": 1500, "rho": 1000})
    model.add_surface(name="interface", depth=200)
    model.add_layer(name="rock", properties={"vp": 2500, "rho": 2200})
    model.add_surface(name="bottom", depth=500)
    sim += model
    sim += model.hex_mesh_generator(n=[1] * (dim - 1) + [2])
    sim.mesh.set_adapt(elems_per_wave=1.5, order=2, f_low=4, f_high=4)
    boundaries = ["x_min", "x_max", "z_min", "z_max"]
    if dim == 3:
        boundaries.extend(["y_min", "y_max"])
    sim += fs.BoundaryCondition(conditions=["free"], boundaries=boundaries)
    survey = fs.Acquisition()
    survey.add_sources(
        kind="scalar", coords=[[250, 90] if dim == 2 else [250, 150, 90]]
    )
    sim += survey
    coarse = {"op": ">", "args": [{"var": "epw"}, {"value": 2.2}]}
    order = {"op": "case", "branches": [{"if": coarse, "then": 3}], "else": 4}
    sim += fs.SolverConfig(
        refinements=["a", "a"],
        hp={"order": order, "order_x": 4 if dim == 2 else 3},
        precision="single" if Path(solver).name.endswith("_s") else "double",
    )
    options = dict(fields=["pressure", "velocity"], properties=["Order"])
    job = fs.FrequencyDomainJob(
        "freq",
        sim,
        [4.0],
        outputs=[
            fs.VtkOutput.domain(name="high", high_order=True, upscale=2, **options),
            fs.VtkOutput.domain(name="reference", order=2, **options),
            fs.VtkOutput.surface(
                name="skin", shell=True, high_order=True, encoding="ascii", **options
            ),
        ],
    )
    command = [
        solver,
        "-nthreads",
        "2",
        "--job",
        str(job.save()),
        "--result-dir",
        str(tmp_path / "result"),
        "--tmp-directory",
        str(tmp_path / "native-tmp"),
    ]
    for operation in (["--mesh"], ["--task", "1"]):
        result = subprocess.run(
            command + operation,
            env=dict(os.environ, OMPI_MCA_btl="self", VECLIB_MAXIMUM_THREADS="1"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    root = tmp_path / "result" / "ParaView"
    high = pv.read(root / "high_00000.vtu")
    reference = pv.read(root / "reference_00000.vtu")
    skin = pv.read(root / "skin_00000.vtu")
    assert high.n_cells == reference.n_cells > 0
    assert "HigherOrderDegrees" not in reference.cell_data
    types = {
        1: pv.CellType.LAGRANGE_CURVE,
        2: pv.CellType.LAGRANGE_QUADRILATERAL,
        3: pv.CellType.LAGRANGE_HEXAHEDRON,
    }
    for mesh, dimension in ((high, dim), (skin, dim - 1)):
        assert np.all(mesh.celltypes == types[dimension])
        assert mesh.GetCellData().GetHigherOrderDegrees() is not None
        degrees = mesh.cell_data["HigherOrderDegrees"]
        assert np.all(degrees[:, dimension:] == 0)
        assert np.all(np.diff(degrees[:, :dimension], axis=1) >= 0)
        assert mesh.n_points == np.prod(degrees + 1, axis=1).sum()

    # A 3 x 4 and a 4 x 3 face used to share stale parametric coordinates
    # during VTK subdivision and distort this flat box.
    if dim == 2:
        assert _subdivided_area(high) == pytest.approx(600 * 500)
    else:
        assert _subdivided_area(skin) == pytest.approx(
            2 * (600 * 400 + 600 * 500 + 400 * 500)
        )
        # Volume points are element-local, so all six faces of every hex appear.
        lengths = np.array([np.ptp(c.points, axis=0) for c in reference.cell])
        total = 2 * (lengths * np.roll(lengths, 1, axis=1)).sum()
        assert _subdivided_area(high) == pytest.approx(total)
    _check_samples(high, reference, dim)


def _subdivided_area(mesh):
    import pyvista as pv
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter

    surface = vtkDataSetSurfaceFilter()
    surface.SetInputData(mesh)
    surface.SetNonlinearSubdivisionLevel(3)
    surface.Update()
    return pv.wrap(surface.GetOutput()).area


def _check_samples(high, reference, dim):
    """Transform independent quadratic samples to the rotated cell's coordinates."""
    fields = ("pressure_1_re", "velocity_1_im")
    actual = {name: np.empty_like(reference[name]) for name in fields}
    corners = [1, 3, 4][:dim]
    orders = set()
    for i in range(high.n_cells):
        cell = high.GetCell(i)
        ids = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        target = reference.get_cell(i)
        original = tuple(reference["Order"][target.point_ids[0], :dim])
        np.testing.assert_array_equal(high["Order"][ids[0], :dim], original)
        orders.add(original)
        np.testing.assert_array_equal(
            high.cell_data["HigherOrderDegrees"][i, :dim], sorted(original)
        )
        xyz = high.points[ids, :dim]
        sample = target.points[:, :dim]
        axes = xyz[corners] - xyz[0]
        assert np.linalg.det(axes) * np.linalg.det(sample[corners] - sample[0]) > 0
        coords = np.linalg.solve(axes.T, (sample - xyz[0]).T).T
        weights = [0.0] * len(ids)
        for j, point in zip(target.point_ids, coords):
            cell.InterpolateFunctions(np.pad(point, (0, 3 - dim)), weights)
            for name in fields:
                actual[name][j] = weights @ high[name][ids]
    assert len(orders) > 1
    assert any(tuple(sorted(order)) != order for order in orders)
    for name in fields:
        expected = reference[name]
        assert np.linalg.norm(expected) > 0
        assert np.linalg.norm(actual[name] - expected) < 1e-4 * np.linalg.norm(expected)
