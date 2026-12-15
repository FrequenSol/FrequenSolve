# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Shared reflectivity elimination over an already frequency-reduced normal."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np

from frequensolve.inversion._krylov import _preconditioned_cg, _real_vector


class _ReflectivitySystem:
    """Slice one pinned joint normal; add the shared coefficient penalty once."""

    def __init__(
        self,
        normal: Any,
        size: Any,
        outer: Any,
        inner: Any,
        *,
        damping: Any,
        solver: Any,
    ) -> None:
        self.normal = normal
        self.size = size
        self.outer = np.asarray(outer, dtype=int)
        self.inner = np.asarray(inner, dtype=int)
        indices = np.concatenate([self.outer, self.inner])
        if (
            indices.ndim != 1
            or np.any(indices < 0)
            or np.any(indices >= size)
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError(
                "RWI block indices must be disjoint and in the joint space"
            )
        if damping is not None and (not np.isfinite(damping) or damping <= 0):
            raise ValueError("RWI damping must be finite and positive")
        # ``None`` until an auto damping is resolved from the inner normal.
        self.damping = damping
        self.solver = dict(solver)
        self.actions = 0

    def product(self, indices: Any, values: Any) -> Any:
        """Embed a block direction and return all blocks of the shared product."""
        direction = np.zeros(self.size)
        direction[indices] = _real_vector(values, size=len(indices), name="direction")
        result = _real_vector(
            self.normal(direction), size=self.size, name="joint normal"
        )
        if not np.all(np.isfinite(result)):
            raise ValueError("RWI joint normal must be finite")
        self.actions += 1
        return result

    def data_normal(self, values: Any) -> Any:
        """Apply the summed reflectivity data normal without the penalty."""
        return self.product(self.inner, values)[self.inner]

    def inner_normal(self, values: Any) -> Any:
        """Apply the summed reflectivity normal and one penalty action."""
        if self.damping is None:
            raise RuntimeError("RWI damping has not been resolved")
        return self.data_normal(values) + self.damping * values

    def solve(self, rhs: Any, *, reference_norm: Any = None) -> Any:
        """Require the true shared response residual to meet the requested tolerance."""
        initial = self.actions
        threshold = self.solver["absolute_tolerance"]
        if reference_norm is not None:
            threshold = max(
                threshold, self.solver["relative_tolerance"] * reference_norm
            )
        solution, report = _preconditioned_cg(
            self.inner_normal,
            rhs,
            iterations=self.solver["max_iterations"],
            tolerance=(
                self.solver["relative_tolerance"] if reference_norm is None else 0.0
            ),
            absolute_tolerance=threshold,
            verify_residual=True,
        )
        report["normal_actions"] = self.actions - initial
        report["reference_norm"] = (
            report["rhs_norm"] if reference_norm is None else reference_norm
        )
        report["tolerance"] = (
            max(threshold, self.solver["relative_tolerance"] * report["rhs_norm"])
            if reference_norm is None
            else threshold
        )
        if not report["converged"]:
            reference = report["reference_norm"]
            relative = report["residual_norm"] / reference if reference > 0 else np.inf
            message = (
                "RWI reflectivity response did not converge: "
                f"{report['message']} after {report['iterations']} iterations "
                f"(residual {report['residual_norm']:.6g} > {report['tolerance']:.6g}, "
                f"{relative:.3g} relative). A damping far below the reflectivity "
                "normal's scale makes the fit ill conditioned; use damping='auto' or "
                "raise relative_damping, damping or max_iterations. The "
                "single-precision normal is consistent to only about 1e-4 relative, "
                "so tolerances near or below that may not be met"
            )
            if self.solver.get("require_convergence", True):
                raise RuntimeError(message)
            warnings.warn(
                message + "; continuing because require_convergence=False",
                RuntimeWarning,
                stacklevel=3,
            )
        return solution, report

    def fit_step(
        self, gradient: Any, reflectivity: Any, *, krylov: Optional[Any] = None
    ) -> Any:
        """Return the affine inner update from an arbitrary warm start.

        ``krylov`` (a :class:`~frequensolve.imaging._inner_damping.Lanczos` run
        on the data normal, e.g. the auto-damping estimate) supplies a Galerkin
        starting update; CG then solves only for the correction.
        """
        gradient = _real_vector(
            gradient, size=len(self.inner), name="reflectivity gradient"
        )
        reflectivity = _real_vector(
            reflectivity, size=len(self.inner), name="reflectivity"
        )
        initial = self.actions
        residual = gradient + self.damping * reflectivity
        # For affine F(r)=B r-d, B* d = (B*B + damping I) r - grad Phi(r).
        # This reference is independent of the warm start; a tiny correction
        # must not force arbitrarily small absolute PDE/receiver errors.
        reference = -residual
        if np.any(reflectivity):
            reference = self.inner_normal(reflectivity) - residual
        start = np.zeros_like(residual)
        target = -residual
        if krylov is not None:
            start, target = krylov.galerkin(-residual, self.damping)
        solution, report = self.solve(
            target, reference_norm=float(np.linalg.norm(reference))
        )
        report["normal_actions"] = self.actions - initial
        return start + solution, report

    def reduced_normal(self, direction: Any) -> Any:
        """Apply A - C.T (B + damping I)^-1 C using the summed joint blocks."""
        initial = self.actions
        direct = self.product(self.outer, direction)
        response, report = self.solve(direct[self.inner])
        correction = self.product(self.inner, response)
        report["normal_actions"] = self.actions - initial
        return direct[self.outer] - correction[self.outer], report
