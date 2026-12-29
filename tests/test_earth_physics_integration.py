"""Check actual tensor reads, frame conventions and Earth dynamics in 3D."""

import os
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.seismic.receivers import ReceiverNode

pytestmark = pytest.mark.integration


def _simulation(path, model, *, source=(0.05, 179.9, 9), receiver=(0.12, 179.85, 10)):
    solver = os.getenv("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("set FS_SAUCE_EXECUTABLE_3D to an Earth-capable 3D solver")
    path.mkdir()
    u = fs.ureg
    project = fs.Project(name="earth", path=path / "project")
    sim = project.new_simulation("test", physics=model.physics, dimension=3)
    sim += model
    bcs = [
        fs.BoundaryCondition(
            name="outside", boundaries=["surface"], conditions=["free"]
        )
    ]
    if model.regional:
        bcs.append(
            fs.BoundaryCondition(
                name="walls",
                boundaries=["bottom", "south", "east", "north", "west"],
                conditions=["fixed"],
            )
        )
    sim.BCs = fs.BoundaryConditions(bcs)
    sim.acquisition.add_sources(
        kind="force",
        direction=[1, 0, 0],
        amplitude=1.0e6 * u.N,
        coords=model.cartesian(
            latitude=[source[0]], longitude=source[1], depth=source[2]
        ),
    )
    device = ReceiverNode(name="geophone")
    device.add_component(name="x", field="velocity", direction=[1, 0, 0])
    sim.acquisition.add_receiver_group(
        name="receivers",
        device=device,
        coords=model.cartesian(
            latitude=[receiver[0]], longitude=receiver[1], depth=receiver[2]
        ),
    )
    return sim


def _run(path, model, *, time=False):
    sim = _simulation(path, model)
    u = fs.ureg
    sim += model.mesh_generator(2 if model.regional else 1)
    f = (0.005 if model.regional else 0.0005) * u.Hz
    sim.mesh.set_adapt(order=3 if model.regional else 1, epw=1, f_adapt=f)
    sim += fs.SolverConfig(max_iter=1200, tolerance=1.0e-3 if time else 1.0e-4)
    if time:
        job = fs.TransientJob(
            "sample",
            sim,
            time=fs.TimeIntegration(0.0, 160.0, dt=4.0, scheme="newmark", f_max=0.03),
            source=fs.TimeFunction.ricker(0.01, delay=120.0),
        )
    else:
        job = fs.FrequencyDomainJob("sample", sim, f_list=[f.magnitude] * u.Hz)
    return _solve(path, job)


def _solve(path, job):
    solver = os.environ["FS_SAUCE_EXECUTABLE_3D"]
    job_path = job.save()
    for args in (["--init"], ["-i", "1"]):
        proc = subprocess.run(
            [
                solver,
                "-nthreads",
                "2",
                "-j",
                str(job_path),
                *args,
                "--result-dir",
                str(path / "results"),
                "--tmp-directory",
                str(path / "tmp"),
            ],
            cwd=path,
            env=dict(os.environ, OMPI_MCA_btl="self"),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        assert proc.returncode == 0 and "Error:" not in proc.stdout, proc.stdout
    traces = []
    for shard in sorted((path / "results/traces/shards").glob("*.h5")):
        with h5py.File(shard) as data:
            traces.append(data["receivers"][()])
    result = np.concatenate(traces)
    assert np.all(np.isfinite(result)) and np.any(result)
    return result


def _ocean_job(path, elevation, *, ocean=True, water_speed=None):
    """Run a radial force near the equator, where a Cartesian z column is singular."""
    window = dict(latitude=(-0.3, 0.3), longitude=(179.6, 180.2))
    bed = None if elevation is None else fs.Topography(**window, elevation=elevation)
    model = fs.presets.models.prem(**window, max_depth=30, ocean=ocean, topography=bed)
    if water_speed is not None:
        model.layers["ocean"].properties["vp"] = water_speed * fs.ureg.m / fs.ureg.s
    sim = _simulation(path, model)
    sim.mesh.set_adapt(order=3, epw=1, f_adapt=0.12 * fs.ureg.Hz)
    sim += fs.SolverConfig(solver="mumps", grids=1, coarse_solver="mumps")
    return fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(0, 60, dt=0.5, scheme="newmark", f_max=0.12),
        source=fs.TimeFunction.ricker(0.04, delay=32),
    )


def _ocean_trace(path, elevation, *, ocean=True):
    job = _ocean_job(path, elevation, ocean=ocean)
    trace = _solve(path, job).ravel()
    assert len(trace) == 121
    return trace


def test_radial_sheet_matches_volume(tmp_path):
    # Both meshes must resolve the water at the same EPW and adaptation frequency.
    volume = _ocean_trace(tmp_path / "volume", None)
    sheet = _ocean_trace(tmp_path / "sheet", -3000)
    assert np.linalg.norm(sheet - volume) < 0.01 * np.linalg.norm(volume)


def test_radial_sheet_sizes_wet_tangents(tmp_path):
    """Change only the water speed on a sloping bed that crosses the date line."""
    pv = pytest.importorskip("pyvista")
    target = 1450 / 0.12

    def mesh(speed):
        path = tmp_path / str(speed)
        bed = [[-2000, 1000], [-2000, 1000]]
        job = _ocean_job(path, bed, water_speed=speed)
        job += fs.VtkOutput.domain(
            name="adapted",
            properties=["Domain"],
            order=1,
            schedule=fs.TimeOutput(times=[0]),
        )
        _solve(path, job)
        grid = pv.read(next((path / "results/ParaView").glob("adapted_*.vtu")))
        cells = grid.cells_dict[pv.CellType.HEXAHEDRON]
        upper = grid["Domain"][cells[:, 0]] == 1
        rock = grid.points[cells[~upper]].astype(float)
        crust = grid.points[cells[upper]].astype(float)
        top = crust[:, 4:]
        # A normal split would halve the 13–16 km thickness of the upper crust.
        # Measure edges directly. Hanging vertices in the linear VTU follow chords.
        assert np.linalg.norm(top - crust[:, :4], axis=2).min() > target
        lon = np.degrees(np.arctan2(top[..., 1], top[..., 0])) % 360
        wet = lon.min(axis=1) < 180
        lengths = np.linalg.norm(top - np.roll(top, 1, axis=1), axis=2)
        return lengths[wet], lengths[~wet], rock

    fast, dry, deep = mesh(3000)
    water, land, interior = mesh(1450)
    assert water.max() <= target < fast.min()
    assert len(water) > len(fast)
    assert land.min() > target
    np.testing.assert_allclose(land, dry, atol=1)
    np.testing.assert_allclose(interior, deep, atol=1)


def test_radial_sheet_scholte_dispersion(tmp_path):
    """Only the deep column over this soft bed needs another tangential split."""
    pv = pytest.importorskip("pyvista")
    u = fs.ureg
    window = dict(latitude=(-0.3, 0.3), longitude=(179.6, 180.2))
    f = 0.048

    def mesh(name, depth, scholte):
        path = tmp_path / name
        bed = fs.Topography(**window, elevation=-depth)
        model = fs.presets.models.prem(
            **window, max_depth=30, ocean=True, topography=bed
        )
        rock = model.layers["upper_crust"].properties
        rock["vp"] = 2200 * u.m / u.s
        rock["vs"] = 900 * u.m / u.s
        rock["rho"] = 1800 * u.kg / u.m**3
        sim = _simulation(path, model)
        sim.mesh.set_adapt(order=2, epw=1, f_adapt=f * u.Hz, scholte=scholte)
        sim += fs.SolverConfig(solver="mumps", grids=1, coarse_solver="mumps")
        job = fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 40, dt=2, scheme="newmark", f_max=f),
            source=fs.TimeFunction.ricker(f / 3, delay=80),
        )
        job += fs.VtkOutput.domain(
            name="adapted",
            properties=["Domain"],
            order=1,
            schedule=fs.TimeOutput(times=[0]),
        )
        _solve(path, job)
        grid = pv.read(next((path / "results/ParaView").glob("adapted_*.vtu")))
        cells = grid.cells_dict[pv.CellType.HEXAHEDRON]
        crust = grid.points[cells[grid["Domain"][cells[:, 0]] == 1]].astype(float)
        top = crust[:, 4:]
        surface = np.linalg.norm(top, axis=2).max(axis=1) > 6371000 - depth - 5
        widths = np.linalg.norm(top - np.roll(top, 1, axis=1), axis=2)
        thickness = np.linalg.norm(top - crust[:, :4], axis=2)
        return widths[surface], thickness[surface]

    # Disable normal grading and the tangential safety factor to isolate c(f,H).
    controls = dict(enabled=True, normal={"h0": 0}, tangential={"factor": 1.0})
    shallow, _ = mesh("shallow", 100, controls)
    deep, baseline = mesh("deep", 5000, False)
    guided, thickness = mesh("guided", 5000, controls)
    # Fundamental phase speeds from the pressure-release dispersion equation.
    assert 774.83 / f < shallow.min() <= shallow.max() < 845.84 / f
    assert guided.max() <= 774.83 / f < deep.min()
    assert len(guided) == 4 * len(deep)
    # Allow for chord interpolation of hanging vertices in the linear VTU.
    np.testing.assert_allclose(thickness, 10000, rtol=0.002)
    floored, _ = mesh("floor", 5000, dict(controls, lower_bound=850 * u.m / u.s))
    np.testing.assert_allclose(floored, deep, atol=1)
    _, graded = mesh("graded", 5000, True)
    np.testing.assert_allclose(graded, baseline.mean() / 2, rtol=0.002)
    dry, land = mesh("dry", -100, True)
    assert len(dry) == len(shallow)
    np.testing.assert_allclose(land, 15100, rtol=0.002)


def test_radial_sheet_wet_and_dry(tmp_path):
    # The same sheet must load a submerged bed and leave dry rock traction-free.
    for case, bed in [("dry", 500), ("coast", [[-2000, 1000], [-2000, 1000]])]:
        bare = _ocean_trace(tmp_path / f"{case}_rock", bed, ocean=False)
        sheet = _ocean_trace(tmp_path / case, bed)
        relative = np.linalg.norm(sheet - bare) / np.linalg.norm(bare)
        if case == "dry":
            assert relative < 1e-4
        else:
            assert relative > 0.01


def test_radial_sheet_on_coupled_globe(tmp_path):
    """Smoke test all cube faces with a separate acoustic outer core."""

    def trace(ocean):
        model = fs.presets.models.prem(
            ocean=ocean,
            topography=fs.presets.topography.earth_relief(),
            conductivity=fs.presets.properties.puthe2015(),
        )
        assert model.physics == "coupled" and model.root_count() == 67
        path = tmp_path / ("ocean" if ocean else "rock")
        sim = _simulation(
            path, model, source=(0.05, 145, 550), receiver=(0.12, 110, 250)
        )
        sim.mesh.set_adapt(order=2, epw=1, f_adapt=0.0005 * fs.ureg.Hz)
        sim += fs.SolverConfig(solver="mumps", grids=1, coarse_solver="mumps")
        job = fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 12000, dt=200, scheme="newmark", f_max=0.0005),
            source=fs.TimeFunction.ricker(0.00016, delay=8000),
        )
        return _solve(path, job)

    bare, wet = trace(False), trace(True)
    assert np.linalg.norm(wet - bare) > 1e-6 * np.linalg.norm(bare)


def _rock(**options):
    return fs.EarthModel(latitude=(-0.3, 0.3), longitude=(179.6, 180.2), **options)


def test_tensor_native_representations(tmp_path):
    C = np.diag([79.0, 74, 76, 21, 22, 23])
    C[0, 1] = C[1, 0] = 32
    C[0, 2] = C[2, 0] = 30
    C[1, 2] = C[2, 1] = 31
    index = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

    # Independently rotate all four Cartesian indices by the announced convention.
    def rz(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    tilt = 0.3
    c, s = np.cos(tilt), np.sin(tilt)
    R = rz(-0.2) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ rz(0.5)
    local = C[index[:, :, None, None], index]
    global_tensor = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, local)
    oriented = fs.Orientation(
        azimuth=0.2 * fs.ureg.rad, tilt=tilt * fs.ureg.rad, roll=0.5 * fs.ureg.rad
    )
    answers = []
    for sub, kind, props, frame in [
        ("rank4", "anisotropic", dict(stiffness=global_tensor * fs.ureg.GPa), None),
        ("matrix", "orthorhombic", dict(stiffness=C * fs.ureg.GPa), oriented),
        ("named", "anisotropic", fs.Stiffness.from_voigt(C, units="GPa"), oriented),
    ]:
        m = _rock()
        m.add_layer(
            name="solid",
            physics=f"elastic:{kind}",
            bottom=30,
            properties=dict(rho=2700, **props),
            orientation=frame,
        )
        answers.append(_run(tmp_path / sub, m))
    for result in answers[1:]:
        np.testing.assert_allclose(result, answers[0], rtol=2.0e-4, atol=0)


def test_earth_dynamics(tmp_path):
    def solid(**opts):
        m = _rock(**opts)
        m.add_layer(
            name="test",
            bottom=30,
            properties=dict(rho=2700, vp=np.sqrt(76e9 / 2700), vs=np.sqrt(21e9 / 2700)),
        )
        return m

    base = _run(tmp_path / "reference", solid())
    wave = _run(tmp_path / "earth", solid(rotation=True, gravity="cowling"))
    # This small fixed-wall window is far below its first resonance. A frozen
    # non-gravitating test norm previously produced an order-one amplitude bias.
    relative = np.linalg.norm(wave - base) / np.linalg.norm(base)
    assert 0 < relative < 0.02
    _run(tmp_path / "transient", solid(rotation=True, gravity="cowling"), time=True)
    _run(
        tmp_path / "globe",
        fs.EarthModel.prem(
            anisotropy=True,
            attenuation=True,
            ellipticity=True,
            rotation=True,
            gravity="cowling",
        ),
    )
