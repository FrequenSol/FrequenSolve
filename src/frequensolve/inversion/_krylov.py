# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Shared safeguarded Krylov implementation for imaging coordinators."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


def _real_vector(value: Any, *, size: Optional[int] = None, name: str) -> np.ndarray:
    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real-valued")
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if size is not None and array.size != size:
        raise ValueError(f"{name} has size {array.size}; expected {size}")
    return array


def _preconditioned_cg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    iterations: int,
    tolerance: float,
    precondition: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    callback: Optional[Callable[[np.ndarray], None]] = None,
    absolute_tolerance: float = 0.0,
    verify_residual: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve ``A x = b`` from ``x = 0`` by safeguarded preconditioned CG.

    By default each iteration applies ``A`` once and nothing else does: convergence is
    tested on the recurrence residual after every update (a solve converging
    on its last allowed iteration succeeds), and the final residual is
    reported from the recurrence rather than recomputed. ``r^T M r <= 0``
    raises because the preconditioner is not SPD. ``p^T A p <= 0`` (an
    indefinite operator, or an FP32 normal that is only approximately
    symmetric) stops with status ``-1`` and returns the previous iterate.
    Status is ``0`` when converged and ``iterations`` at the limit.
    ``verify_residual`` checks apparent convergence with a fresh action. If
    recurrence drift hides a larger residual, CG restarts from that residual
    within the remaining iteration budget. Acceptance always requires a true
    residual below max(absolute_tolerance, tolerance * ||b||).
    """

    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("CG tolerance must be finite and nonnegative")
    if not math.isfinite(absolute_tolerance) or absolute_tolerance < 0:
        raise ValueError("CG absolute tolerance must be finite and nonnegative")
    b = _real_vector(rhs, name="right-hand side")
    x = np.zeros_like(b)
    b_norm = float(np.linalg.norm(b))
    info: Dict[str, Any] = {
        "iterations": 0,
        "status": 0,
        "converged": True,
        "residual_norm": b_norm,
        "rhs_norm": b_norm,
        "message": "zero right-hand side",
        "relative_residual_history": [0.0 if b_norm == 0 else 1.0],
    }
    threshold = max(absolute_tolerance, tolerance * b_norm)
    if b_norm == 0.0 or (math.isfinite(b_norm) and b_norm <= threshold):
        info["message"] = "initial residual tolerance reached"
        if verify_residual:
            info["true_residual_norm"] = b_norm
        return x, info
    if not math.isfinite(b_norm):
        raise ValueError("CG right-hand side must be finite")

    def preconditioned(r: np.ndarray) -> Tuple[np.ndarray, float]:
        z = (
            r
            if precondition is None
            else _real_vector(precondition(r), size=r.size, name="preconditioner")
        )
        rho = float(r @ z)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(
                f"CG preconditioner is not SPD: r^T M r = {rho:.6g} for a "
                "nonzero residual"
            )
        return z, rho

    r = b.copy()
    z, rho = preconditioned(r)
    p = np.array(z, copy=True)
    residual_norm = b_norm
    status, message, done = iterations, "iteration limit reached", 0
    checked_norm = None
    replacements = 0

    def true_residual() -> Any:
        residual = b - _real_vector(matvec(x), size=b.size, name="operator product")
        norm = float(np.linalg.norm(residual))
        if not math.isfinite(norm):
            raise ValueError("CG true residual is not finite")
        return residual, norm

    for k in range(1, iterations + 1):
        q = _real_vector(matvec(p), size=b.size, name="operator product")
        curvature = float(p @ q)
        if not math.isfinite(curvature):
            raise ValueError("CG operator product is not finite")
        if curvature <= 0.0:
            status = -1
            message = (
                f"nonpositive curvature p^T A p = {curvature:.6g} at iteration {k}; "
                "the operator is indefinite or inaccurate along this direction"
            )
            break
        alpha = rho / curvature
        x += alpha * p
        checked_norm = None
        r -= alpha * q
        del q
        done = k
        residual_norm = float(np.linalg.norm(r))
        info["relative_residual_history"].append(residual_norm / b_norm)
        if callback is not None:
            callback(x)
        if residual_norm <= threshold:
            if verify_residual:
                r, checked_norm = true_residual()
                residual_norm = checked_norm
                info["relative_residual_history"][-1] = residual_norm / b_norm
            if residual_norm <= threshold:
                status, message = 0, "relative residual tolerance reached"
                break
            if k < iterations:
                # A fresh residual is no longer conjugate to the old search
                # direction. Restart rather than continuing the stale recurrence.
                z, rho = preconditioned(r)
                p = np.array(z, copy=True)
                replacements += 1
                continue
        if k == iterations:
            break
        z, rho_next = preconditioned(r)
        p *= rho_next / rho
        p += z
        rho = rho_next
    if verify_residual:
        if checked_norm is None:
            _, checked_norm = true_residual()
        residual_norm = checked_norm
        if status >= 0:
            status = 0 if residual_norm <= threshold else max(iterations, 1)
            message = (
                "true residual tolerance reached"
                if status == 0
                else "true residual exceeds tolerance"
            )
        info["true_residual_norm"] = residual_norm
        info["residual_replacements"] = replacements
    info.update(
        iterations=done,
        status=status,
        converged=status == 0,
        residual_norm=residual_norm,
        message=message,
    )
    return x, info


_LSQR_MESSAGES = {
    0: "the exact solution is x = 0",
    1: "Ax - b is small enough, given atol and btol",
    2: "the least-squares solution is good enough, given atol",
    3: "the estimated condition number exceeds conlim",
    4: "Ax - b is small enough for this machine",
    5: "the least-squares solution is good enough for this machine",
    6: "the condition number is too large for this machine",
    7: "iteration limit reached",
}


def _sym_ortho(a: float, b: float) -> Tuple[float, float, float]:
    """Return ``(c, s, r)`` of the stable Givens rotation zeroing ``b``."""

    if b == 0.0:
        return math.copysign(1.0, a) if a else 0.0, 0.0, abs(a)
    if a == 0.0:
        return 0.0, math.copysign(1.0, b), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = math.copysign(1.0, b) / math.sqrt(1.0 + tau * tau)
        return s * tau, s, b / s
    tau = b / a
    c = math.copysign(1.0, a) / math.sqrt(1.0 + tau * tau)
    return c, c * tau, a / c


def _lsqr(
    matvec: Callable[[np.ndarray], np.ndarray],
    rmatvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    columns: int,
    *,
    damp: float = 0.0,
    atol: float,
    btol: float,
    conlim: float = 1.0e8,
    iterations: int,
    callback: Optional[Callable[[np.ndarray], None]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve ``min ||A x - b||^2 + damp^2 ||x||^2`` from ``x = 0`` by LSQR.

    Paige and Saunders' recurrences and stopping tests, as in
    :func:`scipy.sparse.linalg.lsqr`, with one ``A`` and one ``A^T`` action
    per iteration. ``callback`` receives every iterate. The info records, per
    iteration, ``relative_residual_history``: the normal-equation residual
    ``||A^T (b - A x) - damp^2 x||`` relative to ``||A^T b||`` (what conjugate
    gradients on the normal equations reports), and
    ``relative_misfit_history``: the damped least-squares residual relative
    to ``||b||``, which LSQR decreases monotonically. ``status`` is SciPy's
    ``istop``; 1 and 2 are convergence.
    """

    b = _real_vector(rhs, name="right-hand side")
    x: np.ndarray = np.zeros(int(columns))
    damp = float(damp)
    dampsq = damp * damp
    ctol = 1.0 / conlim if conlim > 0 else 0.0
    anorm = acond = ddnorm = res2 = xxnorm = z = 0.0
    cs2, sn2 = -1.0, 0.0
    bnorm = float(np.linalg.norm(b))
    beta = bnorm
    u = b.copy()
    if beta > 0.0:
        u /= beta
        v = _real_vector(rmatvec(u), size=x.size, name="adjoint product")
        alfa = float(np.linalg.norm(v))
    else:
        v = np.zeros_like(x)
        alfa = 0.0
    if alfa > 0.0:
        v /= alfa
    w = v.copy()
    rhobar, phibar = alfa, beta
    rnorm = r1norm = r2norm = beta
    arnorm = arnorm0 = alfa * beta
    info: Dict[str, Any] = {
        "iterations": 0,
        "status": 0,
        "converged": True,
        "message": _LSQR_MESSAGES[0],
        "residual_norm": r1norm,
        "damped_residual_norm": r2norm,
        "normal_residual_norm": arnorm,
        "rhs_norm": bnorm,
        "relative_residual_history": [1.0 if arnorm0 > 0.0 else 0.0],
        "relative_misfit_history": [1.0 if bnorm > 0.0 else 0.0],
    }
    if arnorm == 0.0:
        return x, info

    itn = istop = 0
    while itn < iterations:
        itn += 1
        # Golub-Kahan bidiagonalization: beta u = A v - alfa u, alfa v = A^T u - beta v.
        u = _real_vector(matvec(v), size=b.size, name="operator product") - alfa * u
        beta = float(np.linalg.norm(u))
        if beta > 0.0:
            u /= beta
            anorm = math.sqrt(anorm**2 + alfa**2 + beta**2 + dampsq)
            v = _real_vector(rmatvec(u), size=x.size, name="adjoint product") - beta * v
            alfa = float(np.linalg.norm(v))
            if alfa > 0.0:
                v /= alfa
        if not (math.isfinite(alfa) and math.isfinite(beta)):
            raise ValueError("LSQR operator products are not finite")
        # Eliminate the damping, then the subdiagonal of the bidiagonal matrix.
        if damp > 0.0:
            rhobar1 = math.sqrt(rhobar**2 + dampsq)
            cs1, sn1 = rhobar / rhobar1, damp / rhobar1
            psi = sn1 * phibar
            phibar = cs1 * phibar
        else:
            rhobar1, psi = rhobar, 0.0
        cs, sn, rho = _sym_ortho(rhobar1, beta)
        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi
        t1, t2 = phi / rho, -theta / rho
        ddnorm += float(np.linalg.norm(w / rho)) ** 2
        x = x + t1 * w
        w = v + t2 * w
        # Estimate ||x|| from a rotation eliminating the superdiagonal.
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs_z = phi - delta * z
        zbar = rhs_z / gambar
        xnorm = math.sqrt(xxnorm + zbar**2)
        gamma = math.sqrt(gambar**2 + theta**2)
        cs2, sn2 = gambar / gamma, theta / gamma
        z = rhs_z / gamma
        xxnorm += z**2
        acond = anorm * math.sqrt(ddnorm)
        res2 += psi**2
        rnorm = math.sqrt(phibar**2 + res2)
        arnorm = alfa * abs(tau)
        if damp > 0.0:
            r1sq = rnorm**2 - dampsq * xxnorm
            r1norm = math.copysign(math.sqrt(abs(r1sq)), r1sq)
        else:
            r1norm = rnorm
        r2norm = rnorm
        info["relative_residual_history"].append(arnorm / arnorm0)
        info["relative_misfit_history"].append(r2norm / bnorm)
        if callback is not None:
            callback(x)
        test1 = rnorm / bnorm
        test2 = arnorm / (anorm * rnorm + np.finfo(float).eps)
        test3 = 1.0 / (acond + np.finfo(float).eps)
        rtol = btol + atol * anorm * xnorm / bnorm
        if itn >= iterations:
            istop = 7
        if 1.0 + test3 <= 1.0:
            istop = 6
        if 1.0 + test2 <= 1.0:
            istop = 5
        if 1.0 + test1 / (1.0 + anorm * xnorm / bnorm) <= 1.0:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1
        if istop:
            break
    info.update(
        iterations=itn,
        status=istop,
        converged=istop in {1, 2},
        message=_LSQR_MESSAGES[istop],
        residual_norm=r1norm,
        damped_residual_norm=r2norm,
        normal_residual_norm=arnorm,
    )
    return x, info
