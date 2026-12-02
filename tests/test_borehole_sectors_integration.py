"""Native conforming material assignment for an acoustic borehole quadrant."""

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

import frequensolve as fs

pytestmark = pytest.mark.integration


def test_native_water_quadrant_and_invalid_native_angles(tmp_path):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("set FS_SAUCE_EXECUTABLE_3D to a sector-capable 3D solver")
    u = fs.ureg
    project = fs.Project(name="sector", path=tmp_path / "project")
    sim = project.new_simulation("well", physics="coupled", dimension=3)
    model = fs.LayeredModel(dimension=3, x_limits=[-3, 3] * u.m, y_limits=[-3, 3] * u.m)
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(
        name="rock", physics="elastic", properties={"Vp": 3200, "Vs": 1500, "Rho": 2300}
    )
    model.add_surface(name="bottom", depth=20 * u.m)
    well = model.add_borehole(
        name="well", x=0 * u.m, y=0 * u.m, top="top", bottom="bottom"
    )
    well.add_layer(
        "water",
        width=0.0762 * u.m,
        physics="acoustic",
        properties={"Vp": 1500, "Rho": 1000},
    )
    for name, width in [("PVC", 0.01), ("cement", 0.1016)]:
        well.add_layer(
            name,
            width=width * u.m,
            physics="elastic",
            properties={"Vp": 3000, "Vs": 1500, "Rho": 2000},
        )
    channel = well.add_sector(
        "channel",
        layer="cement",
        start_angle=135,
        end_angle=225,
        physics="acoustic",
        properties={"Vp": 1500, "Rho": 1000},
    )
    sim += model
    sim += model.hex_mesh_generator([2, 2, 1])
    sim.mesh.set_adapt(order=2, epw=1, f_adapt=200)
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="volume_injection", coords=fs.Q_([[0, 0, 2]], "m"))
    sim += acquisition
    job = fs.TransientJob(
        "pulse",
        sim,
        source=fs.TimeFunction.ricker(frequency=80, delay=0.0125),
        time=fs.TimeIntegration(
            start=-0.0125, end=0.001, dt=0.00025, scheme="radau", f_max=200
        ),
    )
    job_file = job.save()
    simulation_file = Path(sim.save())
    mesh = simulation_file.parent / "mesh.gmp"
    command = [
        solver,
        "-nthreads",
        "2",
        "-j",
        str(job_file),
        "--mesh",
        "--result-dir",
        str(tmp_path / "results"),
        "--tmp-directory",
        str(tmp_path / "native-tmp"),
    ]
    env = dict(os.environ, OMPI_MCA_btl="self")
    subprocess.run(command, env=env, capture_output=True, check=True, timeout=60)
    text = mesh.read_text()
    records = [
        line.split()
        for line in text.split("$Hexas\n")[1].split("$EndHexas")[0].splitlines()
        if line.startswith(("Implicit ", "TI "))
    ]
    counts = Counter(int(row[1]) for row in records)
    assert counts[channel.mesh_block_id] == 1
    assert counts[well.parts[-1].mesh_block_id] == 3
    points = {
        int(row.split()[1]): [float(x) for x in row.split()[2:5]]
        for row in text.split("$Points\n")[1].split("$EndPoints")[0].splitlines()
        if row.startswith("Point ")
    }
    water_cell = next(row for row in records if int(row[1]) == channel.mesh_block_id)
    assert all(points[int(vertex)][0] < 0 for vertex in water_cell[2:10])

    # Exercise the Fortran reader directly, bypassing the SDK's angle checks.
    original = json.loads(simulation_file.read_text())
    for start, end, message in [(0, 90, "boundaries"), (225, 135, "Invalid")]:
        changed = json.loads(json.dumps(original))
        changed["Model"]["boreholes"][0]["layers"][-1]["sectors"][0].update(
            start_angle=start, end_angle=end
        )
        simulation_file.write_text(json.dumps(changed))
        mesh.unlink()
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=60
        )
        assert result.returncode != 0
        assert message in result.stdout + result.stderr
        if not mesh.exists():
            mesh.touch()
