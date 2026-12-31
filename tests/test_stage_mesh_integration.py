# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

import json
from pathlib import Path

import numpy as np
import pytest

from frequensolve.imaging import (
    ControlSpace,
    DepthProfile,
    ImagingProblem,
    MeshParameters,
    ObservedData,
    SourceParameters,
)
from frequensolve.imaging._artifacts import ControlStateFile, ControlVectorFile
from frequensolve.imaging._backend import (
    read_report,
    read_task_objective_vectors,
    reduce_covectors,
    total_value,
    write_task_objective_vectors,
)
from frequensolve.imaging.data import DataSpace
from frequensolve.imaging.jobs import FWIOperatorJob
from frequensolve.mesh.patches import PatchSet
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.simulation import FrequencyDomainJob
from frequensolve.simulation.simulation import BaseSimulation
from frequensolve.units import ureg
from tests.native_solver_fixture import native_candidate_solver
from tests.test_root_patch_integration import _child, _parent, _solver

pytestmark = [pytest.mark.integration, pytest.mark.timeout(1200)]


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("physics", ["acoustic", "coupled"])
@pytest.mark.parametrize("control_kind", ["profile", "mesh"])
@pytest.mark.parametrize("curved", [False, True], ids=["flat", "curved"])
def test_frequency_stage_mesh_capture_and_candidate_replay(
    tmp_path, dimension, physics, control_kind, curved
):
    parent = _parent(tmp_path, dimension, physics, curved=curved, root_columns=8)
    # Objective differences require accurate solves in cancelling directions.
    # Set FS_PATCH_SOLVER_*D to double-precision executables for this suite.
    parent.solver.precision = "double"
    parent.solver.extra["mumps_precision"] = "double"
    parent.solver.tolerance = 1e-10
    parent.mesh.set_adapt(elems_per_wave=0.5, order=2, f_low=3, f_high=7.5)
    with (
        native_candidate_solver(_solver(dimension)),
        LocalSite(
            solver=_solver(dimension),
            n_workers=1,
            threads_per_worker=2,
            shutdown_on_completion=False,
            solver_policy="warn",
        ) as site,
    ):
        observed = FrequencyDomainJob("observed", parent, [3, 7.5])
        assert site.run(observed, check=True).successful
        problem = ImagingProblem(
            parent,
            controls=ControlSpace(
                vp=(
                    DepthProfile("vp", "lower", count=2)
                    if control_kind == "profile"
                    else MeshParameters(
                        "vp",
                        "lower",
                        frequency=1,
                        epw=1,
                        artifact=str(tmp_path / "parent_material.h5"),
                    )
                ),
                src=SourceParameters(signature=True),
            ),
            observed=ObservedData(observed),
            frequencies=[3],
            site=site,
            name="baseline",
        )
        baseline = problem.linearize(gradient=False).job
        prepared = PatchSet.around_sources(
            shots_per_patch=1,
            max_offset=120 * ureg.m,
            padding=0 * ureg.m,
        ).prepare(baseline.simulation, [3, 7.5], site=site, edge_samples=curved)
        assert prepared.geometry["patches"][0]["root_fraction"] < 1
        assert prepared.geometry["patches"][0]["cut_boundary"] > 0
        if curved:
            boundaries = {
                item["name"]: item
                for item in prepared.geometry["patches"][0]["boundaries"]
            }
            for side, horizon in (("bottom", "surface_1"), ("top", "surface_3")):
                for kind in ("edges", "quads", "triangles"):
                    assert set(boundaries[side][kind]) == set(boundaries[horizon][kind])
            edges = np.asarray(prepared.geometry["roots"]["edge_points"]).reshape(
                dimension, -1, 9
            )
            assert (
                np.max(
                    np.linalg.norm(
                        edges[:, :, 4] - 0.5 * (edges[:, :, 0] + edges[:, :, -1]),
                        axis=0,
                    )
                )
                > 1
            )
        stage = prepared.freeze_stage(
            baseline.state_output_file(), name="stage", directory=tmp_path / "stage"
        )
        simulation = BaseSimulation.load(
            stage.simulation_file, project_path=stage.manifest.parent
        )
        simulation = _child(simulation, prepared.jobs[-1], 0, "stage_patch")
        simulation.mesh.file = str(stage.manifest.parent / "parent.gmp")
        capture = FWIOperatorJob(
            "capture",
            simulation,
            [3],
            action="linearize",
            active=[],
            misfit=baseline.misfit,
            state="unused.json",
            control_state=stage.control_state,
            pml_stage=stage,
            stage_mesh="capture",
        )
        assert site.run(capture, check=True).successful
        manifests = list(
            Path(capture._result_path).glob("_fs_run/tasks/*/stage_mesh/manifest.json")
        )
        assert len(manifests) == 1
        mesh = stage.publish_mesh(manifests[0], tmp_path / "mesh")
        low_context = json.loads(mesh.manifest.read_text())["context"]
        assert low_context["pml_frequency_hz"] == 0
        candidate = ControlStateFile.read(stage.control_state)
        candidate.blocks["source.1.signature"] *= 2
        candidate_path = tmp_path / "candidate.h5"
        candidate.write(candidate_path)
        reference = FWIOperatorJob(
            "stage_reference",
            simulation,
            [3],
            action="linearize",
            active=[],
            misfit=baseline.misfit,
            state="reference.json",
            control_state=stage.control_state,
            pml_stage=stage,
            stage_mesh=mesh,
        )
        assert site.run(reference, check=True).successful
        expected = reference.traces.open().fd("surface", "p").values
        assert np.linalg.norm(expected) > 0
        replay = FWIOperatorJob(
            "candidate",
            simulation,
            [3],
            action="linearize",
            active=[],
            misfit=baseline.misfit,
            state="candidate.json",
            control_state=candidate_path,
            pml_stage=stage,
            stage_mesh=mesh,
        )
        assert site.run(replay, check=True, procs_per_job=2).successful
        actual = replay.traces.open().fd("surface", "p").values
        np.testing.assert_allclose(actual, 2 * expected, rtol=3e-4, atol=1e-10)
        assert not Path(
            capture.state
        ).exists(), "Capture must stop before retained wave solves"

        material = ControlStateFile.read(stage.control_state)
        material.blocks["model.vp"] += 0.05
        material_path = tmp_path / "material_candidate.h5"
        material.write(material_path)
        changed_material = FWIOperatorJob(
            "material_candidate",
            simulation,
            [3],
            action="linearize",
            active=["model.vp"] if control_kind == "mesh" else [],
            covector="gradient.h5" if control_kind == "mesh" else None,
            objective="objective.json" if control_kind == "mesh" else None,
            gram_derivative="total",
            misfit=baseline.misfit,
            state="material.json",
            control_state=material_path,
            pml_stage=stage,
            stage_mesh=mesh,
        )
        assert site.run(changed_material, check=True).successful
        changed_values = changed_material.traces.open().fd("surface", "p").values
        assert np.all(np.isfinite(changed_values))
        assert (
            np.linalg.norm(changed_values - expected) / np.linalg.norm(expected) > 1e-5
        )
        if control_kind == "mesh":
            if dimension == 2 and physics == "acoustic":
                for label, provided_stage, expected_error in (
                    ("no_stage", None, "frozen stage"),
                    ("no_mesh", stage, "require a frozen frequency mesh"),
                ):
                    missing = FWIOperatorJob(
                        label,
                        simulation,
                        [3],
                        action="linearize",
                        active=[],
                        misfit=baseline.misfit,
                        state=f"{label}.json",
                        control_state=stage.control_state,
                        pml_stage=provided_stage,
                    )
                    with pytest.raises(RuntimeError, match="Mesh task failed"):
                        site.run(missing, check=False)
                    errors = list(
                        Path(missing._result_path).glob("_fs_run/**/error.json")
                    )
                    assert errors and any(
                        expected_error in error.read_text() for error in errors
                    )
            gradient = reduce_covectors(changed_material)
            direction = np.random.default_rng(7).uniform(
                -1, 1, material.blocks["model.vp"].shape
            )
            pairing = np.dot(gradient.blocks["model.vp"], direction)
            assert np.isfinite(pairing) and abs(pairing) > 0
            errors = []
            # Check two centered steps without relaxing the derivative tolerance.
            for sample, step in enumerate((0.032, 0.016)):
                costs = []
                for sign in (-1, 1):
                    perturbed = ControlStateFile.read(material_path)
                    perturbed.blocks["model.vp"] += sign * step * direction
                    label = f"material_fd_{sample}_{sign}"
                    perturbed_path = tmp_path / f"{label}.h5"
                    perturbed.write(perturbed_path)
                    fd = FWIOperatorJob(
                        label,
                        simulation,
                        [3],
                        action="linearize",
                        active=[],
                        misfit=baseline.misfit,
                        state="fd.json",
                        objective="fd_objective.json",
                        control_state=perturbed_path,
                        pml_stage=stage,
                        stage_mesh=mesh,
                    )
                    assert site.run(fd, check=True).successful
                    costs.append(total_value(read_report(fd)))
                difference = (costs[1] - costs[0]) / (2 * step)
                errors.append(
                    abs(difference - pairing) / max(abs(difference), abs(pairing))
                )
            assert min(errors) < 0.01, errors
            direction_path = ControlVectorFile(
                {"model.vp": direction},
                state_fingerprint=gradient.state_fingerprint,
                control_registry_fingerprint=gradient.control_registry_fingerprint,
                control_spaces=gradient.control_spaces,
            ).write(tmp_path / "direction.h5")
            jvp = FWIOperatorJob(
                "material_jvp",
                simulation,
                [3],
                action="jvp",
                gram_derivative="total",
                active=["model.vp"],
                misfit=baseline.misfit,
                state=changed_material.state_file(1),
                direction=direction_path,
                objective_vector="jvp.json",
                control_state=material_path,
                pml_stage=stage,
                stage_mesh=mesh,
            )
            assert site.run(jvp, check=True).successful
            space = DataSpace.from_simulation(simulation, [3])
            j_direction = read_task_objective_vectors(
                jvp, space, state_fingerprint=gradient.state_fingerprint
            )
            dual = space.random(11)
            vjp = FWIOperatorJob(
                "material_vjp",
                simulation,
                [3],
                action="vjp",
                gram_derivative="total",
                active=["model.vp"],
                misfit=baseline.misfit,
                state=changed_material.state_file(1),
                objective_vector=tmp_path / "dual.json",
                covector="vjp.h5",
                control_state=material_path,
                pml_stage=stage,
                stage_mesh=mesh,
            )
            vjp.objective_vector = write_task_objective_vectors(
                vjp, dual, space, gradient.state_fingerprint
            )[0]
            assert site.run(vjp, check=True).successful
            pullback = reduce_covectors(vjp)
            left = j_direction.dot(dual)
            right = np.dot(direction, pullback.blocks["model.vp"])
            assert abs(left - right) / max(abs(left), abs(right)) < 1e-3

        if dimension == 2 and physics == "acoustic":
            high_capture = FWIOperatorJob(
                "high_capture",
                simulation,
                [7.5],
                action="linearize",
                active=[],
                misfit=baseline.misfit,
                state="high_unused.json",
                control_state=stage.control_state,
                pml_stage=stage,
                stage_mesh="capture",
            )
            assert site.run(high_capture, check=True).successful
            high_manifests = list(
                Path(high_capture._result_path).glob(
                    "_fs_run/tasks/*/stage_mesh/manifest.json"
                )
            )
            assert len(high_manifests) == 1
            high_mesh = stage.publish_mesh(high_manifests[0], tmp_path / "high_mesh")
            high_context = json.loads(high_mesh.manifest.read_text())["context"]
            assert high_context["frequency_hz"] == [7.5, 0]
            assert high_context["pml_frequency_hz"] == 0
            # Nondimensional adaptation frequencies may match after unit scaling;
            # the realized PML geometry must still reflect the physical frequency.
            assert (
                high_context["geometry_parameters"]
                != low_context["geometry_parameters"]
            )
            high_replay = FWIOperatorJob(
                "high_replay",
                simulation,
                [7.5],
                action="linearize",
                active=[],
                misfit=baseline.misfit,
                state="high.json",
                control_state=material_path,
                pml_stage=stage,
                stage_mesh=high_mesh,
            )
            assert site.run(high_replay, check=True).successful
            high_values = high_replay.traces.open().fd("surface", "p").values
            assert np.all(np.isfinite(high_values)) and np.linalg.norm(high_values) > 0
            moved = ControlStateFile.read(stage.control_state)
            moved.blocks["source.1.position"][0] += 1
            moved_path = tmp_path / "moved_source.h5"
            moved.write(moved_path)
            bad = FWIOperatorJob(
                "moved_source",
                simulation,
                [3],
                action="linearize",
                active=[],
                misfit=baseline.misfit,
                state="bad.json",
                control_state=moved_path,
                pml_stage=stage,
                stage_mesh=mesh,
            )
            site.run(bad, check=False)
            errors = list(Path(bad._result_path).glob("_fs_run/tasks/*/error.json"))
            assert errors and "execution context differs" in errors[0].read_text()


@pytest.mark.parametrize("basis", ["profile", "internal_grid"])
def test_full_wave_mesh_reopen_and_tangent(tmp_path, monkeypatch, basis):
    from frequensolve.imaging import GridParameters, WaveMeshBand
    from frequensolve.project import Project

    # This fixture is 1 km wide with a 1.5 km/s water layer. SI defaults
    # would scale the source, receiver data and finite-difference floor.
    project = Project(
        name="patches",
        path=tmp_path / "project",
        load_if_exists=False,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
        missing_units="assume",
    )
    sim = _parent(tmp_path, 2, "acoustic", project=project)
    if basis == "internal_grid":
        # Preserve the original tensor regression without changing SDK defaults.
        monkeypatch.setenv("FS_INTERNAL_GRID_CONTROLS", "1")
        vp = GridParameters(
            "vp",
            "lower",
            nodes={"x": [0.15, 0.45, 0.75], "z": [0.29, 0.4, 0.53]},
            transform="log",
        )
    else:
        monkeypatch.delenv("FS_INTERNAL_GRID_CONTROLS", raising=False)
        vp = DepthProfile("vp", "lower", count=9, transform="log")
    # Use the imaging integration suite's resolution for the Taylor test.
    # Freezing hp alone does not remove the DPG test-map error.
    sim.mesh.set_adapt(elems_per_wave=2.0, order=4, f_low=3, f_high=3)
    sim.solver.precision = "double"
    sim.solver.extra["mumps_precision"] = "double"
    with (
        native_candidate_solver(_solver(2)),
        LocalSite(
            solver=_solver(2),
            n_workers=1,
            threads_per_worker=2,
            shutdown_on_completion=False,
            solver_policy="warn",
        ) as site,
    ):
        observed = FrequencyDomainJob("observed", sim, [3.0], point_source="dirac")
        site.run(observed, check=True)
        p = ImagingProblem(
            sim,
            controls=ControlSpace(vp=vp),
            observed=ObservedData(observed),
            frequencies=[3.0],
            site=site,
            name="fixed",
            sensitivity_quadrature="wavefield",
        )
        # The replay keeps the PML continuation at the reference model.
        # Its coefficients are excluded from the native sensitivity.
        ref = np.linspace(-0.04, -0.025, 9)
        band = WaveMeshBand.capture(p, tmp_path / "band", reference=ref)
        again = WaveMeshBand.open(p, band.directory, identity=band.identity)
        assert again.problems[0].identity() != p.identity()
        x = 0.5 * ref
        lin = again.linearize(x, gradient=True)
        d = np.linspace(0.1, -0.2, 9)
        jv = lin.jvp(d)
        assert np.linalg.norm(jv.values) > 0
        np.testing.assert_allclose(
            lin.vjp(jv).values, lin.apply_normal_batch([d])[0].values, rtol=1.0e-5
        )
        # Relative log changes of a few 1e-4 keep the subtraction above
        # the finite-precision floor of the native scalar reports.
        h = 3.0e-3
        fd = (
            band.linearize(x + h * d, gradient=False).value
            - band.linearize(x - h * d, gradient=False).value
        ) / (2 * h)
        np.testing.assert_allclose(fd, d @ lin.gradient.values, rtol=1.0e-3)
        (band.directory / "frequency_0/final.h5").write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed"):
            WaveMeshBand.open(p, band.directory, identity=band.identity)
