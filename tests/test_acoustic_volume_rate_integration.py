"""Absolute acoustic volume-rate calibration against the 2D outgoing Green function."""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import hankel2

from frequensolve.mesh import BoundaryCondition
from frequensolve.model.layered import LayeredModel
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project import Project
from frequensolve.seismic import (
    Acquisition,
    GainDelay,
    PointSource,
    ReceiverNode,
    SourceGeometry,
    SourceSignature,
)
from frequensolve.simulation import Discretization, FrequencyDomainJob, SolverConfig
from frequensolve.units import ureg as u
from tests.native_solver_fixture import native_candidate_solver

pytestmark = pytest.mark.integration


def _run(tmp_path, method, density, source_units, airgun=None, line_length=None):
    executable = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not executable:
        pytest.skip("set FS_SAUCE_EXECUTABLE to a local solver")
    solver = Path(executable)
    project = Project(
        name="volume-rate",
        path=tmp_path / method,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
    )
    options = {} if line_length is None else {"line_length": line_length}
    sim = project.new_simulation(
        name="acoustic", physics="acoustic", dimension=2, **options
    )
    model = LayeredModel(dimension=2, x_limits=[0, 1])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="fluid", properties={"vp": 1.5, "rho": density})
    model.add_surface(name="bottom", depth=1)
    sim += model
    sim += model.hex_mesh_generator(n=[2, 2])
    sim.mesh.set_adapt(elems_per_wave=2, order=7, f_low=4, f_high=4)
    sim += BoundaryCondition(
        conditions=["pml"],
        boundaries=["x_min", "x_max", "z_min", "z_max"],
        pml_wavelengths=1.2,
        pml_exponent=3,
        pml_constant=20,
    )
    # Explicit inline point overrides support a mixed physical-source catalog.
    acq = Acquisition(
        source_geometry=SourceGeometry(
            kind="volume_injection",
            sources=[
                PointSource(
                    coords=[0.25, 0.5], kind="volume_injection", amplitude=source_units
                ),
                PointSource(
                    coords=[0.25, 0.5],
                    kind="isotropic_moment",
                    amplitude=2.0 * u.N * u.m,
                ),
            ],
        )
    )
    frequencies = np.array([2.0, 4.0])
    signature = GainDelay(gain=0.7 + 0.2j, delay=0.037)
    if airgun is None:
        acq.source_signature = SourceSignature(signature, frequencies=frequencies)
    else:
        acq = airgun.acquisition([[0.25, 0.5]], frequencies=frequencies)
        signature = airgun.volume_rate()
    node = ReceiverNode(
        name="hydrophone",
        components=[
            PointSource(coords=[0, 0], kind="volume_injection").reciprocal_receiver(
                physics="acoustic"
            )
        ],
    )
    acq.add_receiver_group(name="line", device=node, coords=[[0.45, 0.5], [0.65, 0.5]])
    sim += acq
    sim += Discretization._from_native({"method": method})
    sim += SolverConfig(
        precision="single" if str(solver).endswith("_s") else "double",
        tolerance=1e-6 if str(solver).endswith("_s") else 1e-8,
        max_iter=300,
    )
    job = FrequencyDomainJob("volume-rate", sim, frequencies.tolist())
    with native_candidate_solver(solver):
        result = LocalSite(solver=solver, n_workers=1, threads_per_worker=2).run(
            job, check=True
        )
    assert result.successful
    with result.traces() as traces:
        gather = traces.fd("line", "p", source=1).load()
    rate = 1.0 if airgun is not None else source_units.to("m^3/s").magnitude
    assert gather.attrs["source_strength_units"] == "m^3/s"
    np.testing.assert_allclose(gather.attrs["source_strength"], rate, rtol=1e-6)
    omega = 2 * np.pi * frequencies
    # Planar 2D spreads Q over the simulation's line length L, giving line rate Q / L.
    # exp(+i omega t): outgoing H_0^(2), pressure = rho*omega*(Q / L)/4 * H_0^(2).
    length = 1.0 if line_length is None else line_length.to("m").magnitude
    expected = (
        density
        * 1000
        * omega[:, None]
        * (rate / length)
        / 4
        * hankel2(0, omega[:, None] / 1500 * np.array([200, 400]))
    )
    expected *= signature.at_frequencies(frequencies)[:, None]
    actual = gather.transpose("frequency", "receiver").values
    np.testing.assert_allclose(
        actual, expected, rtol=0.015, atol=5e-6 * np.abs(expected).max()
    )
    return actual


def test_airgun_signature_against_planar_green_function(tmp_path):
    from frequensolve.seismic import AirgunSignature, SampledWavelet

    airgun = AirgunSignature(
        SampledWavelet([0, 1, -0.5, 0], dt=0.01, units="bar*m"),
        ghost="excluded",
        water_density=1025 * u.kg / u.m**3,
    )
    # The total airgun rate spread over 400 m gives the line rate 0.0025 m^2/s.
    _run(tmp_path, "DPG", 1.025, None, airgun=airgun, line_length=400 * u.m)


@pytest.mark.parametrize("density", [1.0, 2.2])
def test_absolute_amplitude_phase_and_formulation_agreement(tmp_path, density):
    # The default line length and an explicit 1 m must agree.
    first = _run(tmp_path, "Galerkin", density, 0.0025 * u.m**3 / u.s)
    second = _run(tmp_path, "DPG", density, 2500 * u.cm**3 / u.s, line_length=1 * u.m)
    np.testing.assert_allclose(
        first, second, rtol=0.003, atol=5e-6 * np.abs(first).max()
    )


def test_explicit_kilometre_gives_the_same_line_rate_as_one_thousandth_the_load(
    tmp_path,
):
    default = _run(tmp_path / "default", "DPG", 1.0, 0.001 * u.m**3 / u.s)
    extended = _run(
        tmp_path / "extended", "DPG", 1.0, 1 * u.m**3 / u.s, line_length=1 * u.km
    )
    np.testing.assert_allclose(
        default, extended, rtol=0.003, atol=5e-6 * np.abs(default).max()
    )
