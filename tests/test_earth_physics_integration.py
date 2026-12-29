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


def _run(path, model, *, time=False):
    solver = os.getenv("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("set FS_SAUCE_EXECUTABLE_3D to an Earth-capable 3D solver")
    path.mkdir()
    u = fs.ureg
    project = fs.Project(name="earth", path=path / "project")
    sim = project.new_simulation("test", physics=model.physics, dimension=3)
    sim += model
    sim += model.mesh_generator(2 if model.regional else 1)
    f = (0.005 if model.regional else 0.0005) * u.Hz
    sim.mesh.set_adapt(order=3 if model.regional else 1, epw=1, f_adapt=f)
    sim += fs.SolverConfig(max_iter=1200, tolerance=1.0e-3 if time else 1.0e-4)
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
        coords=model.cartesian(latitude=[0.05], longitude=179.9, depth=9),
    )
    device = ReceiverNode(name="geophone")
    device.add_component(name="x", field="velocity", direction=[1, 0, 0])
    sim.acquisition.add_receiver_group(
        name="receivers",
        device=device,
        coords=model.cartesian(latitude=[0.12], longitude=179.85, depth=10),
    )
    if time:
        job = fs.TransientJob(
            "sample",
            sim,
            time=fs.TimeIntegration(0.0, 160.0, dt=4.0, scheme="newmark", f_max=0.03),
            source=fs.TimeFunction.ricker(0.01, delay=120.0),
        )
    else:
        job = fs.FrequencyDomainJob("sample", sim, f_list=[f.magnitude] * u.Hz)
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
    with h5py.File(next((path / "results/traces/shards").glob("*.h5"))) as data:
        result = data["receivers"][()]
        assert np.all(np.isfinite(result)) and np.any(result)
        return result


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
