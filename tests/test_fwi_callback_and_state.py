"""The FWI callback sees each stage's start; run() advances problem.state."""

import numpy as np

from frequensolve.imaging import FWI, LBFGS
from tests.imaging_fakes import FakeImagingSite
from tests.test_imaging_workflows import TIGHT, _problem, _stages


def test_callback_starts_at_iteration_zero_and_run_advances_the_state(tmp_path):
    problem = _problem(tmp_path, FakeImagingSite(seed=11))
    start = problem.state.copy()
    events = []

    result = FWI(
        problem, _stages(), optimizer=LBFGS(**TIGHT), callback=events.append
    ).run()

    by_stage = {}
    for event in events:
        by_stage.setdefault(event.stage_index, []).append(event.iteration)
    for iterations in by_stage.values():
        assert iterations[0] == 0 and iterations == sorted(iterations)
        assert len(iterations) > 1  # then every accepted iteration
    np.testing.assert_array_equal(problem.state.values, result.state.values)
    assert not np.array_equal(start.values, problem.state.values)

    problem.state = start
    np.testing.assert_array_equal(problem.state.values, start.values)


def test_control_state_copy_is_independent(tmp_path):
    state = _problem(tmp_path, FakeImagingSite(seed=11)).state
    copy = state.copy()

    copy.values[:] += 1.0

    assert not np.array_equal(copy.values, state.values)
    assert copy.space == state.space and copy.scaling == state.scaling
