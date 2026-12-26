"""Check pressure release independently of the plotting reference images."""

import numpy as np
import pytest
from scipy.special import hankel2

from frequensolve.mesh import BoundaryCondition
from frequensolve.model.layered import LayeredModel
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project import Project
from frequensolve.seismic import Acquisition, ReceiverNode
from frequensolve.simulation import Discretization, FrequencyDomainJob, SolverConfig
from frequensolve.units import ureg as u
from tests.native_solver_fixture import native_candidate_solver
from tests.test_imaging_integration import _executable

pytestmark = pytest.mark.integration


def test_free_surface_pressure_against_incident_field(tmp_path):
    """Use the incident norm since the exact boundary pressure is zero."""
    solver = _executable()
    project = Project(
        name="release",
        path=tmp_path / "project",
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
    )
    frequencies = np.array([4.0, 8.0, 12.0, 16.0])
    x = np.linspace(0.2, 0.8, 41)
    depths = {"surface": 0.0, "submerged": 0.03}
    wave_number = 2 * np.pi * frequencies[:, None] / 1500.0

    def green(dz):
        # Unit pressure monopole, 1000 kg/m³, one metre of line source.
        distance = 1000 * np.hypot(x - 0.5, dz)
        density = 1000.0
        return -0.25j * density * hankel2(0, wave_number * distance)

    leakage = []
    with (
        native_candidate_solver(solver),
        LocalSite(
            solver=solver, n_workers=1, threads_per_worker=2, solver_policy="warn"
        ) as site,
    ):
        for epw in (2, 4):
            sim = project.new_simulation(
                name=f"water_{epw}",
                physics="acoustic",
                dimension=2,
                line_length=1 * u.m,
            )
            model = LayeredModel(dimension=2, x_limits=[0.0, 1.0])
            model.add_surface(name="surface", depth=0.0)
            model.add_layer(name="water", properties={"vp": 1.5, "rho": 1.0})
            model.add_surface(name="bottom", depth=0.6)
            sim += model
            sim += model.hex_mesh_generator(n=[4, 2])
            sim.mesh.set_adapt(elems_per_wave=epw, order=4, f_low=4, f_high=16)
            # Resolve the source 50 m below the boundary and the 20 m separation
            # between the source and its nearest submerged receiver.
            sim.mesh.set_source_grading(d1=0.08, d0=0.02, factor=4.0)
            sim.mesh.set_receiver_grading(d1=0.06, d0=0.01, factor=1.5)
            sim += BoundaryCondition(conditions=["free"], boundaries=["z_min"])
            sim += BoundaryCondition(
                conditions=["pml"],
                boundaries=["x_min", "x_max", "z_max"],
                pml_wavelengths=1.2,
                pml_exponent=3.0,
                pml_constant=20.0,
            )
            acquisition = Acquisition()
            acquisition.add_sources(
                kind="pressure_monopole",
                coords=[[0.5, 0.05]],
                amplitude=1 * u("m^3/s^2"),
            )
            node = ReceiverNode(name="hydrophone")
            node.add_component(name="p", field="pressure")
            for name, z in depths.items():
                acquisition.add_receiver_group(
                    name=name, device=node, coords=[[xi, z] for xi in x]
                )
            sim += acquisition
            sim += Discretization()
            sim += SolverConfig(
                precision="single" if solver.stem.endswith("_s") else "double",
                tolerance=1e-6,
                max_iter=300,
            )
            job = FrequencyDomainJob("pressure", sim, frequencies.tolist())
            result = site.run(job, check=True)
            assert result.successful
            with result.traces() as traces:
                for name, z in depths.items():
                    measured = (
                        traces.fd(name, "p", source=1)
                        .transpose("frequency", "receiver")
                        .values
                    )
                    incident = green(0.05 - z)
                    reference = incident - green(0.05 + z)
                    error = np.linalg.norm(measured - reference) / np.linalg.norm(
                        incident
                    )
                    # Use the SDK planar Green function test's relative limit.
                    assert error < 0.015, (epw, name, error)
                    if name == "surface":
                        leakage.append(error)
    assert leakage[1] < leakage[0], leakage
