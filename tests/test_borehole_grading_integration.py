"""Physical borehole wall sizes survive multigrid coarsening."""

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs

pytestmark = pytest.mark.integration


def native_elements(path):
    """Recover FE point groups from disconnected per-element VTU sampling."""
    raw = path.read_bytes()
    cut = raw.index(b"<AppendedData")
    start = raw.index(b"_", cut) + 1
    tree = ET.fromstring(raw[:cut] + b"</VTKFile>")
    dtypes = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "UInt8": "u1"}
    arrays = {}
    for entry in tree.iter("DataArray"):
        if entry.get("format") != "appended":
            continue
        offset = start + int(entry.get("offset"))
        length = int.from_bytes(raw[offset : offset + 4], "little")
        dtype = np.dtype(dtypes[entry.get("type")])
        arrays[entry.get("Name", "points")] = np.frombuffer(
            raw,
            dtype=dtype,
            count=length // dtype.itemsize,
            offset=offset + 4,
        )
    points = arrays["points"].reshape(-1, 3)
    connectivity = arrays["connectivity"]
    used, last = set(), 0
    for end in arrays["offsets"]:
        cell = connectivity[last:end]
        if used and not used.intersection(cell):
            yield points[list(used)]
            used = set()
        used.update(cell)
        last = end
    if used:
        yield points[list(used)]


def wall_widths(tmp_path, solver, *, multigrid):
    u = fs.ureg
    project = fs.Project(name="wall", path=tmp_path / "project")
    sim = project.new_simulation("well", physics="coupled", dimension=3)
    model = fs.LayeredModel(
        dimension=3,
        x_limits=[-2, 2] * u.m,
        y_limits=[-2, 2] * u.m,
    )
    model.attenuation_model = "none"
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(
        name="rock",
        physics="elastic",
        properties=dict(
            Vp=3200 * u.m / u.s, Vs=1500 * u.m / u.s, Rho=2330 * u.kg / u.m**3
        ),
    )
    model.add_surface(name="bottom", depth=5 * u.m)
    well = model.add_borehole(
        name="well",
        x=0 * u.m,
        y=0 * u.m,
        top="top",
        bottom="bottom",
        grading=fs.BoreholeGrading(wall_size=1 * u.inch, growth=2, axial_factor=1),
    )
    for name, width, vp, vs, rho in [
        ("water", 0.0762, 1500, None, 1000),
        ("PVC", 0.01, 2600, 1000, 1400),
        ("cement", 0.1016, 3000, 1500, 2000),
    ]:
        properties = dict(Vp=vp * u.m / u.s, Rho=rho * u.kg / u.m**3)
        if vs is not None:
            properties["Vs"] = vs * u.m / u.s
        well.add_layer(
            name,
            width=width * u.m,
            physics="acoustic" if vs is None else "elastic",
            properties=properties,
        )
    sim += model
    sim += model.hex_mesh_generator([2, 2, 1])
    sim.mesh.set_adapt(
        order=2 if multigrid else 4,
        epw=1,
        f_adapt=160,
        adapt_sources=0,
        guided_anisotropy=True,
    )
    sim += fs.SolverConfig(
        solver="gmres(10)" if multigrid else "mumps",
        mode="fast",
        execution="cpu",
        precision="single",
        refinements=["h", "h", "pp"] if multigrid else [],
        tolerance=1e-4,
    )
    sim += fs.BoundaryCondition(
        boundaries=["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"],
        conditions=["free", "pressure_release"],
    )
    survey = fs.Acquisition()
    survey.add_sources(
        kind="vector",
        coords=[[-1, 0, 0]] * u.m,
        direction=[0, 0, 1],
        amplitude=1 * u.N,
    )
    sim += survey
    with pytest.warns(
        DeprecationWarning, match="(?:TransientJob|TimeOutput) scheduling arguments"
    ):
        job = fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(
                start=-0.00625,
                end=-0.005,
                dt=0.000625,
                scheme="radau",
                f_max=200,
            ),
            # Inspect the adapted mesh before the source becomes active.
            source=fs.TimeFunction.ricker(frequency=80, delay=1.0),
            output_schedule=fs.TimeOutput(times=[-0.00625], write_initial=True),
        )
    job += fs.OutputUnits(geometry="m")
    job += fs.VtkOutput(name="mesh", fields=[], properties=["Vp"], order=1, upscale=1)
    job_file = job.save()
    base = [
        solver,
        "-nthreads",
        "2",
        "--job",
        str(job_file),
        "--result-dir",
        str(job._result_path),
        "--tmp-directory",
        str(tmp_path / "native-tmp"),
    ]
    env = dict(os.environ, OMPI_MCA_btl="self", VECLIB_MAXIMUM_THREADS="1")
    for operation in ["--mesh", "--task"]:
        command = base + [operation] + (["1"] if operation == "--task" else [])
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
    output = next((job._result_path / "ParaView").glob("mesh_*.vtu"))
    widths = []
    for points in native_elements(output):
        radii = np.linalg.norm(points[:, :2], axis=1)
        if abs(radii.min() - 0.0862) < 1e-5 and radii.max() > 0.09:
            widths.append(float(np.ptp(radii)))
    assert widths, "No cement elements adjacent to the casing were sampled"
    return np.array(widths)


def test_wall_size_is_a_finest_mesh_constraint(tmp_path):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("set FS_SAUCE_EXECUTABLE_3D to a coupled 3D solver")
    direct = wall_widths(tmp_path / "direct", solver, multigrid=False)
    multigrid = wall_widths(tmp_path / "multigrid", solver, multigrid=True)
    assert 0.5 < np.median(multigrid) / np.median(direct) < 2
    assert np.median(multigrid) >= 0.5 * 0.0254
