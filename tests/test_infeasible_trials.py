"""Trial models an objective cannot evaluate are backtracked, not fatal."""

import numpy as np
import pytest

from frequensolve.imaging.workflows import _trial_value
from frequensolve.inversion.optimization import (
    InexactNewtonOptions,
    InfeasibleTrial,
    LBFGSOptions,
    minimize_inexact_newton,
    minimize_lbfgs,
)
from frequensolve.inversion.trust_region import (
    GaussNewtonOptions,
    minimize_gauss_newton_trust_region,
)


class Quadratic:
    """``5 (x - 3)^2`` whose solver fails beyond ``x = 4`` (a negative speed)."""

    def __init__(self, feasible_below=4.0):
        self.feasible_below = feasible_below
        self.rejected = 0

    def value(self, x):
        if np.any(x > self.feasible_below):
            self.rejected += 1
            raise InfeasibleTrial("trial vp is negative")
        return float(5.0 * np.sum((x - 3.0) ** 2))

    def gradient(self, x):
        return 10.0 * (x - 3.0)


def test_lbfgs_and_newton_backtrack_from_infeasible_trials():
    problem = Quadratic()
    result = minimize_lbfgs(
        problem.value, problem.gradient, [0.0], options=LBFGSOptions(max_iterations=20)
    )
    assert result.success and result.model[0] == pytest.approx(3.0, abs=1e-5)
    assert problem.rejected > 0

    problem = Quadratic()
    # An underestimated curvature makes the first Newton step land at x = 30.
    result = minimize_inexact_newton(
        problem.value,
        problem.gradient,
        lambda x, dx: 1.0 * dx,
        [0.0],
        options=InexactNewtonOptions(max_iterations=30),
    )
    assert result.model[0] == pytest.approx(3.0, abs=1e-4)
    assert problem.rejected > 0


def test_trust_region_shrinks_past_infeasible_trials():
    problem = Quadratic()
    result = minimize_gauss_newton_trust_region(
        problem.value,
        problem.gradient,
        lambda x, free: np.eye(len(free)),  # 10x too flat: long first steps
        [0.0],
        options=GaussNewtonOptions(initial_radius=100.0),
    )
    assert result.model[0] == pytest.approx(3.0, abs=1e-4)
    assert problem.rejected > 0


def test_an_infeasible_start_or_too_many_in_a_row_raise():
    problem = Quadratic(feasible_below=-1.0)
    with pytest.raises(InfeasibleTrial):
        minimize_lbfgs(problem.value, problem.gradient, [0.0])

    problem = Quadratic(feasible_below=0.0 + 1e-12)
    with pytest.raises(InfeasibleTrial, match="negative"):
        minimize_lbfgs(
            problem.value,
            problem.gradient,
            [0.0],
            options=LBFGSOptions(max_infeasible_trials=2),
        )
    assert problem.rejected == 3


def test_failed_trial_solves_become_infeasible_trials():
    def failing(x):
        raise RuntimeError("linearize job 'trial' has failed task(s): mesh")

    with pytest.raises(InfeasibleTrial, match="mesh") as caught:
        _trial_value(failing, np.zeros(1))
    assert isinstance(caught.value.__cause__, RuntimeError)
    with pytest.raises(ValueError):
        _trial_value(lambda x: (_ for _ in ()).throw(ValueError("bad")), np.zeros(1))
