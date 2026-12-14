"""Opt-in 2D native checks for radial frequency/transient PMLs.

FS_TEST_RADIAL_EXECUTABLE selects the task-built fs2d_s executable. No 3D solve
is launched by this module. Run with pytest -m integration --basetemp=<scratch>.
"""

import gzip
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import hankel2

import frequensolve as fs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("FS_TEST_RADIAL_EXECUTABLE"),
        reason="requires current local radial-PML solver",
    ),
]

FIXTURES = Path(__file__).parent / "fixtures" / "radial"


def _fixture_mesh(tmp_path, name):
    """Attach a recorded mesh that fits small elastic grains in the fluid core.

    ``RadialModel.mesh`` seeds circular layers only, so these regressions keep
    the dense grain meshes they were found on as fixtures.
    """
    path = tmp_path / f"{name}.gmp"
    path.write_bytes(gzip.decompress((FIXTURES / f"{name}.gmp.gz").read_bytes()))
    return fs.MeshManager(file=path, format="gmp")


@pytest.mark.parametrize("physics", ["acoustic", "elastic"])
def test_radial_absorption_and_rotational_symmetry(tmp_path, physics):
    u = fs.ureg
    project = fs.Project(name="radial", path=tmp_path / "project", log_to_console=False)
    sim = project.new_simulation(name=physics, dimension=2, physics=physics)
    sim.f0 = 100_000
    center = np.array([3.0, -4.0]) if physics == "elastic" else np.zeros(2)
    model = fs.RadialModel(center=center, units="mm", attenuation_model="none")
    properties = {"Vp": 1500 * u.m / u.s, "Rho": 1000 * u.kg / u.m**3}
    if physics == "elastic":
        properties["Vs"] = 750 * u.m / u.s
    model.add_layer(name="medium", radius=16, properties=properties, physics=physics)
    sim += model
    sim += model.mesh(tmp_path / "radial.gmp")
    sim.mesh.set_adapt(elems_per_wave=2, order=3, f_adapt=200_000, adapt_sources=0)
    sim += model.pml(
        pml_wavelengths=1,
        pml_reflectivity=1e-4,
        pml_cfs_frequency=0,
        pml_multiaxial=0,
        stretch_limit=1,
    )
    acquisition = fs.Acquisition()
    # An isotropic moment source excites a rotationally symmetric P wave in
    # either medium; radial velocity tests the elastic derivative frame.
    acquisition.add_sources(kind="scalar", coords=fs.Q_([center], "mm"))
    sensor = fs.ReceiverNode(name="pressure")
    if physics == "acoustic":
        sensor.add_component(name="p", field="pressure")
    else:
        sensor.add_component(name="vx", field="velocity", direction=[1, 0])
        sensor.add_component(name="vz", field="velocity", direction=[0, 1])
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    acquisition.add_receiver_group(
        name="ring",
        device=sensor,
        coords=fs.Q_(
            center + 6 * np.column_stack((np.cos(angles), np.sin(angles))), "mm"
        ),
    )
    acquisition.add_receiver_group(
        name="radius",
        device=sensor,
        coords=fs.Q_(center + np.array([[r, 0] for r in (3, 5, 7, 9)]), "mm"),
    )
    sim += acquisition
    sim += fs.Discretization(method="Galerkin")
    sim += fs.SolverConfig(mode="fast")
    site = fs.LocalSite(
        solver=os.environ["FS_TEST_RADIAL_EXECUTABLE"],
        n_workers=1,
        threads_per_worker=4,
        solver_policy="off",
        local_directory=str(tmp_path / "workers"),
        shutdown_on_completion=True,
        environment={"TMPDIR": str(tmp_path), "OMPI_MCA_btl": "self"},
    )
    fd = fs.FrequencyDomainJob("frequency", sim, f_list=[100_000])
    site.submit(fd).wait()
    harmonic = (
        fd.traces.open()
        .fd("radius", "p" if physics == "acoustic" else "vx")
        .values.squeeze()
    )
    assert np.isfinite(harmonic).all() and np.max(abs(harmonic)) > 0
    exact = hankel2(
        0 if physics == "acoustic" else 1,
        2 * np.pi * 100_000 * np.array([3, 5, 7, 9]) * 1e-3 / 1500,
    )
    np.testing.assert_allclose(
        harmonic / harmonic[0], exact / exact[0], rtol=0.04, atol=0.02
    )
    reader = fd.traces.open()
    if physics == "acoustic":
        ring = reader.fd("ring", "p").values.squeeze()
    else:
        ring = reader.fd("ring", "vx").values.squeeze() * np.cos(angles) + reader.fd(
            "ring", "vz"
        ).values.squeeze() * np.sin(angles)
    assert np.max(abs(ring - ring.mean())) / np.max(abs(ring)) < 0.04
    td = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(
            start=-25e-6,
            end=150e-6,
            dt=0.5e-6,
            scheme="radau",
            pml_frequency=100_000,
        ),
        source=fs.TimeFunction.ricker(frequency=100_000, delay=25e-6),
        point_source="dirac",
    )
    site.submit(td).wait()
    pulse = td.traces.open().read("ring").squeeze()
    if physics == "elastic":
        pulse = pulse.sel(component="vx") * np.cos(angles) + pulse.sel(
            component="vz"
        ) * np.sin(angles)
    amplitude = abs(pulse).max("receiver")
    assert np.isfinite(pulse.values).all() and float(amplitude.max()) > 0
    assert (
        float(amplitude.where(amplitude.time > 120e-6).max() / amplitude.max()) < 0.03
    )
    # Compare absolute angular differences to the peak, including near-zero crossings.
    assert float(abs(pulse - pulse.mean("receiver")).max() / abs(pulse).max()) < 0.05


@pytest.mark.parametrize("order", [3, 4])
def test_coupled_radial_small_grid_growth_keeps_mumps_on_its_grid(tmp_path, order):
    """A <1% growth shortcut must not reuse a MUMPS factor on another DOF map.

    This deliberately dense geometry reproduces the planner defect; examples
    should instead start coarse and rely on wavelength adaptivity.
    """
    import json

    u = fs.ureg
    project = fs.Project(name="growth", path=tmp_path / "project", log_to_console=False)
    sim = project.new_simulation(name="pipe", dimension=2, physics="coupled")
    sim.f0 = 100_000
    model = fs.RadialModel(units="mm", attenuation_model="none")
    water = {"Vp": 1500 * u.m / u.s, "Rho": 1000 * u.kg / u.m**3}
    model.add_layer(name="fluid", radius=10, physics="acoustic", properties=water)
    model.add_layer(
        name="casing",
        thickness=0.5,
        physics="elastic",
        properties={
            "Vp": 5800 * u.m / u.s,
            "Vs": 3100 * u.m / u.s,
            "Rho": 7800 * u.kg / u.m**3,
        },
    )
    model.add_layer(name="bath", radius=16, physics="acoustic", properties=water)
    for i, center in enumerate([[-3, -2], [0, 0], [3, -1], [-2, 3], [2, 3]]):
        model.add_inclusion(
            name=f"grain_{i}",
            host="fluid",
            center=center,
            radius=0.8,
            physics="elastic",
            properties={
                "Vp": 3000 * u.m / u.s,
                "Vs": 1400 * u.m / u.s,
                "Rho": 2200 * u.kg / u.m**3,
            },
            fitted=True,
        )
    sim += model
    sim += _fixture_mesh(tmp_path, "cased_pipe_five_grains")
    sim.mesh.set_adapt(elems_per_wave=2, order=order, f_adapt=200_000, adapt_sources=0)
    sim += model.pml(
        pml_wavelengths=1, pml_reflectivity=1e-4, pml_cfs_frequency=0, pml_multiaxial=0
    )
    sim += fs.SolverConfig(mode="fast")
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=fs.Q_([[-7, 0]], "mm"))
    receiver = fs.ReceiverNode(name="hydrophone")
    receiver.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(
        name="probe", device=receiver, coords=fs.Q_([[-6, 0]], "mm")
    )
    sim += acquisition
    job = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration(
            start=5 * u.us,
            end=6 * u.us,
            dt=0.5 * u.us,
            scheme="radau",
            pml_frequency=100_000,
        ),
        source=fs.TimeFunction.ricker(frequency=100_000, delay=25 * u.us),
        point_source="dirac",
    )
    site = fs.LocalSite(
        solver=os.environ["FS_TEST_RADIAL_EXECUTABLE"],
        n_workers=1,
        threads_per_worker=4,
        solver_policy="off",
        local_directory=str(tmp_path / "workers"),
        environment={"TMPDIR": str(tmp_path), "OMPI_MCA_btl": "self"},
    )
    try:
        site.submit(job).wait()
        result = json.loads(
            (
                tmp_path
                / "project/jobs/pipe/pulse/results/_fs_run/operations/transient/result.json"
            ).read_text()
        )
        assert result["status"]["state"] == "success"
        solves = result["solver"]["convergence"]["solves"]
        assert len(solves) == 2
        assert max(solve["iterations"] for solve in solves) < 10
        values = job.traces.open().read("probe").values
        assert np.isfinite(values).all() and np.max(abs(values)) > 0
    finally:
        site.close()


def test_coarse_particle_grading_closes_inherited_hanging_vertices(tmp_path):
    """Repeated adaptation must close inherited vertices before refining again."""
    import json
    import subprocess

    u = fs.ureg
    project = fs.Project(name="grading", path=tmp_path, log_to_console=False)
    sim = project.new_simulation(name="pipe", dimension=2, physics="coupled")
    sim.f0 = 1_000_000
    model = fs.RadialModel(units="mm", attenuation_model="none")
    water = {"Vp": 1500 * u.m / u.s, "Rho": 1000 * u.kg / u.m**3}
    solid = {
        "Vp": 5800 * u.m / u.s,
        "Vs": 3100 * u.m / u.s,
        "Rho": 7800 * u.kg / u.m**3,
    }
    model.add_layer(name="fluid", radius=10, physics="acoustic", properties=water)
    model.add_layer(name="wall", thickness=0.5, physics="elastic", properties=solid)
    model.add_layer(name="bath", radius=16, physics="acoustic", properties=water)
    for i, center in enumerate([[-3, -2], [2, 1]]):
        model.add_inclusion(
            name=f"grain{i}",
            host="fluid",
            center=center,
            radius=0.05,
            physics="elastic",
            properties=solid,
            fitted=True,
        )
    sim += model
    sim += _fixture_mesh(tmp_path, "cased_pipe_two_particles")
    sim.mesh.set_adapt(elems_per_wave=2, order=4, f_adapt=2_000_000, adapt_sources=2)
    for i in range(2):
        sim.mesh.add_surface_grading(
            f"grain{i}", d0=0.05 * u.mm, d1=0.3 * u.mm, factor=4, power=2
        )
    sim += model.pml(
        pml_wavelengths=1, pml_reflectivity=1e-4, pml_cfs_frequency=0, pml_multiaxial=0
    )
    sim += fs.SolverConfig(mode="fast")
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=fs.Q_([[-8, 0]], "mm"))
    receiver = fs.ReceiverNode(name="probe")
    receiver.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(
        name="probe", device=receiver, coords=fs.Q_([[0, 3]], "mm")
    )
    sim += acquisition
    job = fs.FrequencyDomainJob("frequency", sim, f_list=[1_000_000])
    project.save()
    job.save()
    job_dir = tmp_path / "jobs/pipe/frequency"
    run = subprocess.run(
        [
            os.environ["FS_TEST_RADIAL_EXECUTABLE"],
            "-nthreads",
            "4",
            "--job",
            str(job_dir / "frequency.json"),
            "--task",
            "1",
            "--tmp-directory",
            str(tmp_path),
        ],
        env={**os.environ, "OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(
        (job_dir / "results/_fs_run/tasks/task_000001/result.json").read_text()
    )
    assert result["status"]["state"] == "success"
    assert result["solver"]["convergence"]["converged"]
