"""Solver-backed check that one ``normal`` job equals one job per direction.

Uses the two-frequency acoustic fixture of ``test_imaging_integration`` (same
executable lookup: ``FS_SAUCE_EXECUTABLE`` or ``LOCAL_SOLVER_EXECUTABLE``).
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from frequensolve import imaging as im
from frequensolve.imaging import DepthProfile, ImagingProblem, ObservedData
from frequensolve.imaging._artifacts import ControlVectorSetFile
from frequensolve.imaging._native_regularization import bind_workflow_regularization
from frequensolve.imaging.jobs import FWIOperatorJob
from frequensolve.imaging.workflows import _task_counters
from frequensolve.project import Project
from frequensolve.simulation import FrequencyDomainJob
from tests.native_solver_fixture import native_candidate_solver
from tests.test_imaging_integration import (
    FREQUENCY,
    START_VP,
    TRUTH_VP,
    _executable,
    _simulation,
)

pytestmark = pytest.mark.integration


def _direction_count(job: FWIOperatorJob) -> int:
    if job.direction_set is not None:
        return ControlVectorSetFile.read(job.direction_set).n_vectors
    assert job.directions is not None
    return len(job.directions)


def _spy(problem):
    jobs = []
    run = problem._run_job

    def record(job):
        jobs.append(job)
        run(job)

    problem._run_job = record
    return jobs


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(None, marks=pytest.mark.long),
        "rank",
        pytest.param("shared", marks=pytest.mark.long),
    ],
)
def test_batched_normal_matches_single_direction_jobs(tmp_path, layout):
    from frequensolve.orchestrator.sites.local import LocalSite

    background = layout is not None
    solver = _executable()
    site = LocalSite(solver=solver, n_workers=1, background_layout=layout or "rank")
    project = Project(name="batch", path=tmp_path / "project", load_if_exists=False)
    # Keep wave-solve error below the 1e-4 batch-versus-single comparison.
    truth = _simulation(project, "truth", TRUTH_VP, wave_tolerance=1e-5)
    initial = _simulation(project, "initial", START_VP, wave_tolerance=1e-5)
    frequencies = [FREQUENCY - 1.0, FREQUENCY]
    observed_job = FrequencyDomainJob("observed", truth, frequencies)
    with native_candidate_solver(solver):
        assert site.run(observed_job, check=True).successful
    problem = ImagingProblem(
        initial,
        controls=DepthProfile("vp", "layer_2", count=4),
        observed=ObservedData(observed_job),
        frequencies=frequencies,
        site=site,
        name="batch",
    ).restrict(weights=[0.5, 2.0])
    lin = problem.linearize(background=background)
    assert (lin.job.background is not None) == background
    if background:
        for task in (1, 2):
            manifest = json.loads(lin.job.background_file(task).read_text())
            assert manifest["schema"] == "fs-background-state-2"
            assert manifest["layout"] == layout
    single = copy.copy(lin)  # an independent memo: one job per direction
    single._ops, single._normal = {}, None
    jobs = _spy(problem)
    directions = [lin.space.random(seed) for seed in (1, 2)]

    batch = lin.normal @ np.column_stack([d.values for d in directions])

    (job,) = jobs
    assert job.action == "normal"
    assert _direction_count(job) == 2
    assert job.n_tasks == 2
    assert (job.background is not None) == background
    if background:
        counters = _task_counters(job)
        assert counters["background_reuse_misses"] == 0, counters
        assert counters["background_solves_reused"] > 0, counters
    for j, direction in enumerate(directions):
        reference = single.apply_normal(direction).values
        error = np.linalg.norm(batch[:, j] - reference) / np.linalg.norm(reference)
        assert error < 1.0e-4, (j, error)
    assert len(jobs) == 1 + len(directions)

    # A bound native Tikhonov Hessian rides in the same job's postprocess.
    _, native = bind_workflow_regularization(
        2.0 * im.Tikhonov(0.3), lin.space, problem, lin
    )
    fresh = [lin.space.random(seed) for seed in (4, 5)]
    before = len(jobs)
    regularized = lin.apply_normal_batch(fresh, regularization=native)
    (folded,) = jobs[before:]
    assert folded.regularization is not None
    assert _direction_count(folded) == 2
    operator = native.hessian_operator()
    for product, direction in zip(regularized, fresh):
        expected = lin.apply_normal(direction).values + np.asarray(operator @ direction)
        error = np.linalg.norm(product.values - expected) / np.linalg.norm(expected)
        assert error < 1.0e-6, error

    if background:
        # Releasing removes every checkpoint file and the directories it empties.
        assert problem.backend.release_background(lin.job) > 0
        root = lin.job._result_path
        assert not [path for path in root.iterdir() if "background" in path.name]
