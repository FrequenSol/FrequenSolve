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

FAST_BANDS = [[2.0, 3.0], [3.0, 4.5]]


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


def _error_ratio(final: im.ControlVector, key: str) -> float:
    """RMS error of the recovered profile versus the truth on the control nodes."""

    nodes = final.to_xarray(key, frozen=0.0)
    below = np.asarray(nodes.coords[nodes.dims[0]], dtype=np.float64)
    truth = truth_profile(below)[key]
    initial = initial_profile(below)[key]
    recovered = initial * np.exp(np.asarray(nodes.values, dtype=np.float64))

    def rms(values: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(values))))

    initial_error = rms(initial - truth)
    final_error = rms(recovered - truth)
    return final_error / initial_error


@pytest.mark.integration
@pytest.mark.timeout(1800)
def test_two_stage_profile_recovery(tmp_path):
    bands = FAST_BANDS
    project_dir = tmp_path / "project"
    solver = _executable()
    frequencies = sorted({float(f) for band in bands for f in band})
    project = Project(
        name="fwi_1d_profile", path=Path(project_dir), load_if_exists=False
    )
    below = np.linspace(0.0, MODEL_DEPTH - WATER_DEPTH, PROFILE_SAMPLES)
    truth = _simulation(project, "truth", truth_profile(below), frequencies)
    initial = _simulation(project, "initial", initial_profile(below), frequencies)

    site = LocalSite(solver=solver, n_workers=min(len(frequencies), 3))
    observed_job = FrequencyDomainJob("observed", truth, frequencies)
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
    stages = [im.Stage(frequencies=band, iterations=4, active=["vp"]) for band in bands]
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
    assert _error_ratio(result.vector(), "vp") <= 0.85
    assert _error_ratio(result.vector(), "rho") == pytest.approx(1.0)
