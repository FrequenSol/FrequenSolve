"""Native two-sided cement cracks continue through axial PML without cutting the casing."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import frequensolve as fs

pytestmark = pytest.mark.integration


def test_radial_crack_transient_with_axial_pml(tmp_path):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("Set FS_SAUCE_EXECUTABLE_3D to a radial-crack capable 3D solver")
    u = fs.ureg
    project = fs.Project(name="radial_cracks", path=tmp_path / "project")
    sim = project.new_simulation("well", physics="coupled", dimension=3)
    model = fs.LayeredModel(dimension=3, x_limits=[-3, 3] * u.m, y_limits=[-3, 3] * u.m)
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(
        name="rock",
        physics="elastic",
        properties={
            "Vp": 3200 * u.m / u.s,
            "Vs": 1500 * u.m / u.s,
            "Rho": 2330 * u.kg / u.m**3,
        },
    )
    model.add_surface(name="bottom", depth=20 * u.m)
    well = model.add_borehole(
        name="well", x=0 * u.m, y=0 * u.m, top="top", bottom="bottom"
    )
    well.add_layer(
        "water",
        width=0.0762 * u.m,
        physics="acoustic",
        properties={"Vp": 1500 * u.m / u.s, "Rho": 1000 * u.kg / u.m**3},
    )
    for name, width in [("PVC", 0.01), ("cement", 0.1016)]:
        well.add_layer(
            name,
            width=width * u.m,
            physics="elastic",
            properties={
                "Vp": 3000 * u.m / u.s,
                "Vs": 1500 * u.m / u.s,
                "Rho": 2000 * u.kg / u.m**3,
            },
        )
    water = fs.BoreholeFluidInterface(aperture=3 * u.mm, viscosity=0)
    for name, angle in [("left", 225), ("right", 45)]:
        well.add_radial_crack(name, layer="cement", angle=angle * u.degree, fluid=water)
    sim += model
    sim += model.hex_mesh_generator([2, 2, 2])
    sim.mesh.set_adapt(
        order=2, epw=0.5, f_adapt=200, guided_anisotropy=True, aspect_limit=500
    )
    sim += fs.BoundaryCondition(
        boundaries=["z_min"], conditions=["free", "pressure_release"]
    )
    sim += fs.BoundaryCondition(
        boundaries=["z_max"],
        conditions=["pml:impedance"],
        pml_wavelengths=0.1,
        pml_multiaxial=0,
    )
    sim += fs.SolverConfig(solver="mumps", grids=1, coarse_solver="mumps")
    acquisition = fs.Acquisition()
    acquisition.add_sources(
        kind="vector",
        coords=[[-2.5, 0, 0]] * u.m,
        direction=[0, 0, 1],
        amplitude=1000 * u.N,
    )
    sim += acquisition
    job = fs.TransientJob(
        "pulse",
        sim,
        point_source="dirac",
        source=fs.TimeFunction.ricker(frequency=80, delay=0.0125),
        time=fs.TimeIntegration(
            start=-0.0125, end=0.0155, dt=0.001, scheme="radau", f_max=200
        ),
    )
    job_file = job.save()
    result_dir = tmp_path / "result"
    subprocess.run(
        [
            solver,
            "-nthreads",
            "2",
            "-j",
            str(job_file),
            "--mesh",
            "--result-dir",
            str(result_dir),
            "--tmp-directory",
            str(tmp_path / "native-tmp"),
        ],
        env=dict(os.environ, OMPI_MCA_btl="self"),
        capture_output=True,
        check=True,
        timeout=60,
    )
    result = subprocess.run(
        [
            solver,
            "-nthreads",
            "2",
            "-j",
            str(job_file),
            "-i",
            "1",
            "--result-dir",
            str(result_dir),
            "--tmp-directory",
            str(tmp_path / "native-tmp"),
        ],
        env=dict(os.environ, OMPI_MCA_btl="self"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    counts = re.findall(r"PML facets:\s*(\d+); PML histories:\s*(\d+)", result.stdout)
    assert counts and all(int(f) > 0 and int(h) > 0 for f, h in counts)
    payload = json.loads(
        (result_dir / "_fs_run/operations/transient/result.json").read_text()
    )
    assert payload["misc"]["fine_grid_dofs"] > 0

    forward = fs.FrequencyDomainJob("frequency", sim, f_list=[80])
    forward_file = forward.save()
    rejected = subprocess.run(
        [
            solver,
            "-nthreads",
            "2",
            "-j",
            str(forward_file),
            "-i",
            "1",
            "--result-dir",
            str(tmp_path / "unsupported-frequency"),
            "--tmp-directory",
            str(tmp_path / "frequency-tmp"),
        ],
        env=dict(os.environ, OMPI_MCA_btl="self"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rejected.returncode != 0
    assert (
        "Radial borehole cracks require transient Galerkin"
        in rejected.stdout + rejected.stderr
    )
