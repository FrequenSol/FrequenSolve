"""Check the seismic adjoint, normal operator and two-stage profile recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import gaussian_filter1d

from frequensolve import imaging as im
from frequensolve.mesh import BoundaryCondition
from frequensolve.model.layered import LayeredModel
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project import Project
from frequensolve.seismic import (
    Acquisition,
    ReceiverNode,
    SourceSignature,
    TabulatedSpectrum,
)
from frequensolve.simulation import Discretization, FrequencyDomainJob, SolverConfig
from frequensolve.units import ureg
from tests.native_solver_fixture import native_candidate_solver
from tests.test_imaging_integration import _executable

WIDTH = 2.0
WATER_DEPTH = 0.1
MODEL_DEPTH = 0.7
SOURCE = (0.1, 0.02)
RECEIVER_DEPTH = 0.05
RECEIVER_X = np.linspace(0.2, 1.9, 35)

TRUTH_LAYERS = (
    (0.10, 1.70, 1.80),
    (0.25, 2.00, 1.95),
    (0.35, 1.80, 1.85),
    (0.50, 2.30, 2.10),
    (0.60, 2.60, 2.20),
)
INITIAL_SMOOTHING = 0.15  # Gaussian sigma (km) that turns the truth into the start
PROFILE_SAMPLES = 301

VP_LOG_BOUNDS = (-0.35, 0.25)
HUBER_DELTA = 1.345
OFFSET_TAPER = (0.1, 0.25)  # km, near-offset raised cosine
TIKHONOV_ALPHA = 3.0e-2

BANDS = [[2.0, 3.0], [3.0, 4.5, 6.0]]


@pytest.fixture(autouse=True)
def _identified_solver():
    with native_candidate_solver(_executable()):
        yield


def truth_profile(below: Any) -> Dict[str, np.ndarray]:
    """Return the layered truth ``vp``/``rho`` at depths ``below`` the seabed (km)."""

    below = np.asarray(below, dtype=np.float64)
    bottoms = np.array([layer[0] for layer in TRUTH_LAYERS])
    index = np.minimum(np.searchsorted(bottoms, below, side="left"), len(bottoms) - 1)
    vp = np.array([layer[1] for layer in TRUTH_LAYERS])[index]
    rho = np.array([layer[2] for layer in TRUTH_LAYERS])[index]
    return {"vp": vp, "rho": rho}


def initial_profile(below: Any) -> Dict[str, np.ndarray]:
    """Return the smooth starting ``vp``/``rho`` (Gaussian-filtered truth)."""

    dense = np.linspace(0.0, TRUTH_LAYERS[-1][0], PROFILE_SAMPLES)
    sigma = INITIAL_SMOOTHING / (dense[1] - dense[0])
    truth = truth_profile(dense)
    below = np.asarray(below, dtype=np.float64)
    return {
        key: np.interp(below, dense, gaussian_filter1d(values, sigma, mode="nearest"))
        for key, values in truth.items()
    }


def vp_limits() -> Tuple[float, float]:
    """Return the physical ``vp`` limits (km/s) behind :data:`VP_LOG_BOUNDS`.

    ``(min(vp0) exp(lower), max(vp0) exp(upper))`` over the starting sediment
    profile ``vp0``.
    """

    below = np.linspace(0.0, MODEL_DEPTH - WATER_DEPTH, PROFILE_SAMPLES)
    vp0 = initial_profile(below)["vp"]
    return (
        float(vp0.min() * np.exp(VP_LOG_BOUNDS[0])),
        float(vp0.max() * np.exp(VP_LOG_BOUNDS[1])),
    )


def _column(profile: Dict[str, np.ndarray], below: np.ndarray) -> Dict[str, Any]:
    """Author the sediment properties as vertical profiles in global depth."""

    depth = WATER_DEPTH + below
    return {
        key: xr.DataArray(values, dims=["z"], coords={"z": depth})
        for key, values in profile.items()
    }


def _simulation(
    project: Project,
    name: str,
    profile: Dict[str, np.ndarray],
    frequencies: List[float],
) -> Any:
    below = np.linspace(0.0, MODEL_DEPTH - WATER_DEPTH, PROFILE_SAMPLES)
    simulation = project.new_simulation(name=name, physics="acoustic", dimension=2)
    model = LayeredModel(dimension=2, x_limits=[0.0, WIDTH])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="water", properties={"vp": 1.5, "rho": 1.0})
    model.add_surface(name="seabed", depth=WATER_DEPTH)
    model.add_layer(name="sediment", properties=_column(profile, below))
    model.add_surface(name="bottom", depth=MODEL_DEPTH)
    simulation += model
    simulation += model.hex_mesh_generator(n=[16, 6])
    simulation.mesh.set_adapt(
        elems_per_wave=2.0,
        order=4,
        f_low=min(frequencies),
        adapt_order=True,
    )
    simulation += BoundaryCondition(conditions=["free"], boundaries=["z_min"])
    simulation += BoundaryCondition(
        conditions=["pml"],
        boundaries=["x_min", "x_max", "z_max"],
        pml_wavelengths=1.0,
        pml_exponent=3.0,
        pml_constant=20.0,
    )
    acquisition = Acquisition()
    acquisition.add_sources(
        kind="pressure_monopole",
        coords=[list(SOURCE)],
        amplitude=1.0 * ureg.m**3 / ureg.s**2,
    )
    source_spectrum = 2j * np.pi * np.square(frequencies) / 10_000.0
    acquisition.source_signature = SourceSignature(
        TabulatedSpectrum(frequencies, source_spectrum),
        frequencies=frequencies,
        spectral_derivative="frozen",
    )
    hydrophone = ReceiverNode(name="hydrophone")
    hydrophone.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(
        name="surface",
        device=hydrophone,
        coords=[[float(x), RECEIVER_DEPTH] for x in RECEIVER_X],
    )
    simulation += acquisition
    simulation += Discretization()
    simulation += SolverConfig(max_iter=400, tolerance=1.0e-4)
    simulation.save()
    return simulation


def _velocity_error_ratios(final: im.ControlVector) -> tuple[float, float]:
    """Compare the update at the control nodes and all 301 model depths.

    Sampling only 13 control nodes overweights the values assigned to layer
    boundaries and misses the shape of the update between them.
    """
    nodes = final.to_xarray("vp", frozen=0.0)
    depths = np.asarray(nodes.coords[nodes.dims[0]], dtype=float)
    below = np.linspace(0.0, MODEL_DEPTH - WATER_DEPTH, PROFILE_SAMPLES)
    np.testing.assert_allclose(depths[[0, -1]], below[[0, -1]], atol=1e-12)

    def ratio(z, update):
        initial = initial_profile(z)["vp"]
        truth = truth_profile(z)["vp"]
        recovered = initial * np.exp(update)
        return float(
            np.linalg.norm(recovered - truth) / np.linalg.norm(initial - truth)
        )

    return ratio(depths, nodes.values), ratio(
        below, np.interp(below, depths, nodes.values)
    )


@pytest.mark.integration
@pytest.mark.long
@pytest.mark.timeout(1800)
def test_two_stage_profile_recovery(tmp_path, request):
    bands = BANDS
    project_dir = tmp_path / "project"
    solver = _executable()
    frequencies = sorted({float(f) for band in bands for f in band})
    project = Project(
        name="fwi_1d_profile",
        path=Path(project_dir),
        load_if_exists=False,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
    )
    below = np.linspace(0.0, MODEL_DEPTH - WATER_DEPTH, PROFILE_SAMPLES)
    # Invert only velocity. Give both solves the same known density so the
    # frozen block cannot bias the recovered velocity through impedance.
    start = initial_profile(below)
    target = dict(start, vp=truth_profile(below)["vp"])
    truth = _simulation(project, "truth", target, frequencies)
    initial = _simulation(project, "initial", start, frequencies)

    site = LocalSite(solver=solver, n_workers=min(len(frequencies), 3))
    request.addfinalizer(site.close)
    # Match the singular load used by the frequency-domain FWI operator.
    observed_job = FrequencyDomainJob(
        "observed", truth, frequencies, point_source="dirac"
    )
    outcome = site.run(observed_job, check=True)
    if not outcome.successful:
        raise RuntimeError("the observed-data forward job failed")
    controls = im.ControlSpace(
        vp=im.DepthProfile(
            "vp", "sediment", spacing=0.05, transform="log", limits=vp_limits()
        ),
        rho=im.DepthProfile("rho", "sediment", spacing=0.1, transform="log"),
    )
    misfit = im.Misfit.huber(
        delta=HUBER_DELTA,
        preprocess=[im.Preprocess.offset_taper(d0=OFFSET_TAPER[0], d1=OFFSET_TAPER[1])],
    )

    problem = im.ImagingProblem(
        initial,
        controls=controls,
        observed=im.ObservedData(observed_job),
        misfit=misfit,
        frequencies=frequencies,
        site=site,
        workdir=tmp_path / "fwi",
    )
    assert problem.space.blocks == ("model.vp", "model.rho")
    report = problem.check(tolerance=1.0e-3, taylor=False)
    assert report["adjoint"]["passed"], report["adjoint"]
    assert report["normal"]["passed"], report["normal"]
    stages = [
        im.Stage(frequencies=bands[0], iterations=4, active=["vp"]),
        im.Stage(frequencies=bands[1], iterations=8, active=["vp"]),
    ]
    optimizer = im.LBFGS(memory=10, step_limit=0.05, max_line_search_trials=5)
    fwi = im.FWI(
        problem,
        stages=stages,
        optimizer=optimizer,
        regularization=im.Tikhonov(alpha=TIKHONOV_ALPHA, order=1),
        preconditioner=im.Diagonal(
            probe_count=2,
            relative_damping=1.0e-2,
            maximum_inverse_ratio=1.0e3,
            seed=20260830,
        ),
        checkpoint="checkpoint.h5",
        history="history.json",
    )

    result = fwi.run()
    assert len(result.stages) == 2
    assert all(
        stage.iterations >= 1 and stage.final_loss.data <= stage.initial_loss.data
        for stage in result.stages
    )
    final_band = problem.restrict(frequencies=result.stages[-1].frequencies)
    initial_loss = final_band.value(final_band.space.zeros())
    assert final_band.value(result.vector()) / initial_loss <= 0.25
    nodal, profile = _velocity_error_ratios(result.vector())
    assert nodal <= 0.85
    assert profile <= 0.85
    np.testing.assert_array_equal(
        result.vector().to_xarray("rho", frozen=0.0).values, 0.0
    )
