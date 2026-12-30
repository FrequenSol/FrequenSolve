"""Weighted first-arrival objectives and bounded profile inversion."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["pick_objective", "invert_profile"]


def pick_objective(
    observed_s: Any, sigma_s: Any, *, mask: Any = None, freeze_ties: bool = False
) -> dict[str, Any]:
    """Build a source-major Eikonal inversion section. True mask entries are live."""
    times = np.asarray(observed_s, float)
    if times.ndim != 2:
        raise ValueError("Expected physical source by receiver times")
    sigma = np.broadcast_to(np.asarray(sigma_s, float), times.shape)
    valid = np.isfinite(times) & (times >= 0) & np.isfinite(sigma) & (sigma > 0)
    if mask is not None:
        live = np.asarray(mask)
        if live.shape != times.shape or live.dtype != bool:
            raise ValueError("Expected a boolean pick mask")
        valid &= live
    if not valid.any():
        raise ValueError("No live picks")
    weights = np.zeros_like(times)
    weights[valid] = sigma[valid] ** -2
    return {
        "observed_s": np.where(valid, times, 0.0).ravel().tolist(),
        "weight_per_s2": weights.ravel().tolist(),
        "freeze_ties": freeze_ties,
    }


def invert_profile(
    evaluate: Any,
    initial: Any,
    *,
    bounds: Any,
    smoothness: float = 0.0,
    max_iterations: int = 20,
) -> Any:
    """Minimize a native pick loss with a squared second-difference penalty.

    evaluate receives a 1D packed vector and returns EikonalResults.inversion.
    Use equally spaced log-speed controls in the same order as the solver.
    """
    from scipy.optimize import minimize

    initial = np.asarray(initial, float)
    if (
        initial.ndim != 1
        or initial.size < 2
        or not np.isfinite(initial).all()
        or smoothness < 0
        or not np.isfinite(smoothness)
        or max_iterations < 1
    ):
        raise ValueError("Invalid profile inversion settings")

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        output = evaluate(x)
        if not np.allclose(output["controls"], x, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("Model controls do not match the solver order or scaling")
        diff = np.diff(x, n=2)
        gradient = np.array(output["gradient"], float, copy=True)
        gradient[:-2] += smoothness * diff
        gradient[1:-1] -= 2 * smoothness * diff
        gradient[2:] += smoothness * diff
        loss = float(output["objective"]) + 0.5 * smoothness * np.dot(diff, diff)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite inversion objective")
        return loss, gradient

    return minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iterations, "ftol": 1.0e-9},
    )
