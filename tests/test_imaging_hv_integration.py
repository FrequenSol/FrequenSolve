"""HV first-order SDK path against a native acoustic material derivative."""

import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.mesh import BoundaryCondition, BoundaryConditions
from frequensolve.model.layered import LayeredModel
from frequensolve.orchestrator.sites.base import RunFailedError
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project import Project
from frequensolve.seismic import SourceSignature, TabulatedSpectrum
from frequensolve.simulation import Discretization, FrequencyDomainJob, SolverConfig
from frequensolve.units import ureg
from tests.native_solver_fixture import native_candidate_solver
from tests.test_imaging_integration import _executable, _simulation

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]


@pytest.mark.parametrize("curved,meshed", [(False, False), (True, False), (True, True)])
def test_hv_native_gradient_and_frequency_weight(
    tmp_path, curved, meshed, record_property
):
    solver = _executable()
    capable_path = os.environ.get("FREQUENSOLVE_HV_TEST_EXECUTABLE")
    with native_candidate_solver(solver) as stock:
        if not capable_path:
            _exercise_hv(tmp_path, curved, meshed, solver)
            return
        capable = Path(capable_path)
        with native_candidate_solver(capable) as hv:
            assert (hv.version, hv.git_commit) == (stock.version, stock.git_commit)
            assert hv.build_id != stock.build_id
            if not curved and not meshed:
                _exercise_hv(
                    tmp_path / "stock", False, False, solver, expect_rejection=True
                )
                record_property("stock_hv_rejected", "true")
            _exercise_hv(tmp_path, curved, meshed, capable)
            record_property("stock_build_id", stock.build_id)
            record_property("hv_build_id", hv.build_id)
            record_property("hv_git_commit", hv.git_commit)


def _exercise_hv(tmp_path, curved, meshed, solver, *, expect_rejection=False):
    project = Project(name="hv", path=tmp_path / "project", load_if_exists=False)
    truth = _simulation(project, "truth", 2.5, source_kind="pressure_monopole")
    initial = _simulation(project, "initial", 2.2, source_kind="pressure_monopole")
    frequency = 5.0
    for sim in (truth, initial):
        # The H/V objective is calibrated in Pa. Retain the original scalar
        # excitation at this frequency with an explicit pressure spectrum.
        sim.acquisition.source_signature = SourceSignature(
            TabulatedSpectrum([frequency], [2j * np.pi * frequency**2 / 10_000.0]),
            frequencies=[frequency],
            spectral_derivative="frozen",
        )
        if curved:
            # HV must retain authored line coordinates through the metadata/root-map
            # shortcut. Reconstructing them from curved-element eta perturbs the line.
            model = LayeredModel(dimension=2, x_limits=[0.0, 1.0])
            model.add_surface(name="top", depth=0.0)
            model.add_layer(name="layer_1", properties={"vp": 1.5, "rho": 1.0})
            x = np.linspace(0, 1, 101)
            depth = xr.DataArray(
                0.25 + 0.05 * np.sin(2 * np.pi * x), dims="x", coords={"x": x}
            )
            depth.attrs["units"] = "km"
            depth.x.attrs["units"] = "km"
            model.add_surface(name="interface", depth=depth)
            model.add_layer(
                name="layer_2",
                properties={"vp": 2.5 if sim is truth else 2.45, "rho": 2.2},
            )
            model.add_surface(name="bottom", depth=0.6)
            sim += model
            sim += model.hex_mesh_generator(n=[8, 6])
        sim.BCs = BoundaryConditions(
            [
                BoundaryCondition(
                    conditions=["free"], boundaries=["x_min", "x_max", "z_min", "z_max"]
                )
            ]
        )
        sim.mesh.set_adapt(elems_per_wave=0.05, order=3, adapt_order=False)
        sim += Discretization(method="Galerkin", form_execution="compiled")
        sim += SolverConfig(
            grids=1,
            tolerance=1e-10,
            relaxed_assembly=False,
            schur_precision="fp64",
            solve_precision="fp64",
            workspace_precision="fp64",
            operator_precision="fp64",
            mumps_precision="double",
        )
        sim.save()
    with LocalSite(
        solver=solver,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="warn",
    ) as site:
        observed = FrequencyDomainJob("observed", truth, [frequency])
        assert site.run(observed, check=True).successful
        base = im.ImagingProblem(
            initial,
            controls=(
                im.MeshParameters(
                    "vp",
                    "layer_2",
                    frequency=frequency,
                    epw=1,
                    artifact=str(project.path / "vp.h5"),
                )
                if meshed
                else (
                    im.DepthProfile(
                        "vp",
                        "layer_2",
                        datum="global",
                        nodes=np.array([0.2, 0.4, 0.6]) * ureg.km,
                    )
                    if curved
                    else im.DepthProfile("vp", "layer_2", count=3)
                )
            ),
            observed=im.ObservedData(observed, source_basis="source_geometry"),
            site=site,
            workdir=tmp_path / "jobs",
            name="hv",
        )
        hv = base.hv(
            im.HV(
                0.1 * ureg.Pa,
                kappa=1.0,
                relative_mesh_tolerance=0.1,
                max_refinements=8,
                max_iterations=600,
                relative_energy_tolerance=1e-8,
                relative_stationarity_tolerance=1e-6,
            )
        )
        x = hv.vector().values.copy()
        if expect_rejection:
            with pytest.raises(
                RunFailedError,
                match="HV objective requires a build with FS_ENABLE_HV=1",
            ):
                hv.linearize(x)
            return
        lin = hv.linearize(x)
        assert lin.value > 0
        assert np.isfinite(lin.gradient.values).all()
        direction = (
            0.7 * np.cos(np.linspace(0, 2, len(x)))
            if meshed
            else np.array([0.7, -0.4, 0.2])
        )
        step = 1e-3
        fd = (hv.value(x + step * direction) - hv.value(x - step * direction)) / (
            2 * step
        )
        print(
            "HV value, pairing, finite difference:",
            lin.value,
            lin.gradient.values @ direction,
            fd,
        )
        np.testing.assert_allclose(
            lin.gradient.values @ direction, fd, rtol=3e-3, atol=1e-7
        )
        weighted = hv.restrict(weights=[0.3]).linearize(x)
        np.testing.assert_allclose(weighted.value, 0.3 * lin.value, rtol=1e-8)
        np.testing.assert_allclose(
            weighted.gradient.values, 0.3 * lin.gradient.values, rtol=1e-7, atol=1e-10
        )
        assert lin.normal.shape == (lin.space.size, lin.space.size)
        with pytest.raises(NotImplementedError, match="residual-space"):
            _ = lin.jacobian
