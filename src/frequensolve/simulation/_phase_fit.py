# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.
"""Phase fitting for Sauce's Gauss and Radau collocation tableaux."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import hyp1f1

_Complex = complex | np.ndarray
_Basis = tuple[_Complex, _Complex, _Complex, _Complex]


def _pade(x: float | np.ndarray, m: int, n: int) -> tuple[_Complex, _Complex]:
    """Return Q and exp(-ix)P-Q for the [m/n] exponential Padé approximant."""
    z = 1j * x
    q: _Complex = 1.0
    term: _Complex = 1.0
    for j in range(1, n + 1):
        term = term * (-z) * (n + 1 - j) / (j * (m + n + 1 - j))
        q = q + term
    # The integral Padé remainder avoids subtracting nearly identical phases.
    k = m + n + 1
    factor = (
        (-1) ** (n + 1)
        * math.factorial(m)
        * math.factorial(n)
        / (math.factorial(k - 1) * math.factorial(k))
    )
    error = factor * z**k * hyp1f1(m + 1, k + 1, -z)
    return q, error


def _basis(x: float | np.ndarray, stages: int, radau: bool) -> _Basis:
    q, e = _pade(x, stages - int(radau), stages)
    q0, e0 = _pade(x, stages - 1, stages - 1)
    return q, e, q - q0, e - e0


def _phase(basis: _Basis, delta: float) -> np.ndarray:
    q, e, dq, de = basis
    residual = (e + delta * de) / (q + delta * dq)
    return np.arctan2(residual.imag, 1 + residual.real)


def phase_error(x: float, stages: int, radau: bool, delta: float) -> float:
    """Signed numerical phase advance minus the exact advance, in radians."""
    return float(_phase(_basis(x, stages, radau), delta))


def fit_band(lo: float, hi: float, stages: int, radau: bool) -> tuple[float, float]:
    """Minimize peak absolute phase error in the positive last-column family."""
    if hi == 0:
        return 0.0, 0.0
    if lo == hi:
        basis = _basis(hi, stages, radau)
        q, e, dq, de = basis
        # Phase matching is quadratic in delta. Prefer the root continuous at zero.
        a = (de * dq.conjugate()).imag
        b = (de * q.conjugate() + e * dq.conjugate()).imag
        c = (e * q.conjugate()).imag
        norm = max(abs(a), abs(b), abs(c))
        if norm == 0:
            return 0.0, 0.0
        a, b, c = a / norm, b / norm, c / norm
        disc = b * b - 4 * a * c
        if disc >= 0 and b > 0:
            root = -2 * c / (b + math.sqrt(disc))
            if 0 <= root <= 1:
                return root, abs(float(_phase(basis, root)))

    grid = np.linspace(lo, hi, 33)
    basis = _basis(grid, stages, radau)

    def peak(delta: float) -> float:
        errors = np.abs(_phase(basis, delta))
        worst = max(errors[0], errors[-1])
        if lo != hi:
            for j in (
                np.flatnonzero(
                    (errors[1:-1] > errors[:-2]) & (errors[1:-1] >= errors[2:])
                )
                + 1
            ):
                # Optimize on the unit interval for relative accuracy on narrow bands.
                left, width = grid[j - 1], grid[j + 1] - grid[j - 1]
                local = minimize_scalar(
                    lambda u: -abs(phase_error(left + u * width, stages, radau, delta)),
                    bounds=(0, 1),
                    method="bounded",
                    options={"xatol": 1e-13},
                )
                worst = max(worst, -local.fun)
        return worst

    cap = min(1.0, hi**2)
    # Search every sampled minimum, including minima close to an endpoint.
    u = np.linspace(0, 1, 9)
    errors = [peak(t * cap) for t in u]
    best = min((error, t * cap) for error, t in zip(errors, u))
    for j in range(len(u)):
        if (j and errors[j] > errors[j - 1]) or (
            j < len(u) - 1 and errors[j] > errors[j + 1]
        ):
            continue
        result = minimize_scalar(
            lambda t: peak(t * cap),
            method="bounded",
            bounds=(u[max(0, j - 1)], u[min(j + 1, len(u) - 1)]),
            options={"xatol": 1e-14},
        )
        best = min(best, (result.fun, cap * result.x))
    return float(best[1]), float(best[0])
