"""Batched planar multiple shooting for optional acoustic target initialization."""

from __future__ import annotations

from typing import Any

import numpy as np


def planar_seeds(
    phase: Any, sources: Any, receivers: Any, anchors_m: Any, normals: Any
) -> np.ndarray:
    """Match tangential slowness between independently parameterized straight legs.

    Eliminate the leg launch and duration using each pair of junctions.
    The remaining Newton system has (D-1) coordinates per interface. Return
    automatic seeds for stationary points on the wrong side or degenerate legs.
    """
    s, r, p, n = map(
        lambda x: np.asarray(x, dtype=float), (sources, receivers, anchors_m, normals)
    )
    m = len(phase.events)
    speed = np.asarray(phase.leg_speeds_m_s, dtype=float)
    if (
        not 1 <= m <= 32
        or speed.shape != (m + 1,)
        or not np.isfinite(speed).all()
        or np.any(speed <= 0)
    ):
        raise ValueError("Supply an ordered path with one positive speed per leg")
    if (
        s.ndim != 2
        or s.shape[1] not in (2, 3)
        or not len(s)
        or r.ndim != 2
        or not len(r)
        or r.shape[1] != s.shape[1]
    ):
        raise ValueError("Expected 2D or 3D shot and receiver matrices")
    dim = s.shape[1]
    if (
        p.shape != (m, dim)
        or n.shape != p.shape
        or not all(np.isfinite(x).all() for x in (s, r, p, n))
        or np.any(np.linalg.norm(n, axis=1) == 0)
    ):
        raise ValueError(
            "Expected finite geometry and one plane with nonzero normal per event"
        )
    n = n / np.linalg.norm(n, axis=1)[:, None]
    basis = np.linalg.svd(n[:, None, :], full_matrices=True)[2][:, 1:, :]
    reflect = np.array([kind == "reflect" for kind, _ in phase.events])
    # A change in the local tangent coordinates moves both adjoining legs.
    size = m * (dim - 1)
    change = np.zeros((m + 1, dim, size))
    for k, b in enumerate(basis):
        columns = slice(k * (dim - 1), (k + 1) * (dim - 1))
        change[k, :, columns] = b.T
        change[k + 1, :, columns] = -b.T
    result = np.zeros((len(s) * len(r), dim + 1))
    batch = max(1, min(2048, 200_000 // size**2))
    for start in range(0, len(result), batch):
        out = result[start : start + batch]
        idx = start + np.arange(len(out))
        left, right = s[idx // len(r)], r[idx % len(r)]
        fraction = np.arange(1, m + 1) / (m + 1)
        x = left[:, None] + (right - left)[:, None] * fraction[None, :, None]
        x -= np.sum((x - p) * n, axis=-1, keepdims=True) * n
        legs = np.diff(
            np.concatenate((left[:, None], x, right[:, None]), axis=1), axis=1
        )
        _match(legs, change, speed, n, reflect, out)
    return result.reshape(len(s), len(r), dim + 1)


def _match(
    legs: Any, change: Any, speed: Any, n: np.ndarray, reflect: np.ndarray, out: Any
) -> None:
    """Damped Newton solve on planar junctions, using the exact leg Hessian."""
    size = change.shape[-1]
    flat = change.reshape(-1, size)
    slowness = speed.min() / speed
    for _ in range(20):
        length = np.linalg.norm(legs, axis=-1)
        direction = legs / np.maximum(length, 1.0e-10)[..., None]
        gradient = (direction * slowness[None, :, None]).reshape(len(out), -1) @ flat
        done = np.max(abs(gradient), axis=1) < 1.0e-9
        if done.all():
            break
        # Project the endpoint perturbation orthogonally to the current leg.
        radial = np.einsum("bld,ldk->blk", direction, change)
        tangent = change[None] - direction[..., None] * radial[:, :, None, :]
        tangent *= (slowness / np.maximum(length, 1.0e-10))[:, :, None, None]
        hessian = flat.T @ tangent.reshape(len(out), -1, size)
        damping = 1.0e-10 / np.maximum(1.0, length.max(axis=1))
        hessian[:, np.arange(size), np.arange(size)] += damping[:, None]
        step = np.linalg.solve(hessian, -gradient[..., None])[..., 0]
        step[done] = 0.0
        delta = (step @ flat.T).reshape(legs.shape)
        old = length @ slowness
        scale = np.ones(len(out))
        for _ in range(14):
            trial = legs + scale[:, None, None] * delta
            accept = np.linalg.norm(
                trial, axis=-1
            ) @ slowness <= old + 1.0e-13 * np.maximum(1.0, old)
            if accept.all():
                break
            scale[~accept] *= 0.5
        legs[accept] = trial[accept]
    length = np.linalg.norm(legs, axis=-1)
    direction = legs / np.maximum(length, 1.0e-10)[..., None]
    normal_in = np.sum(direction[:, :-1] * n, axis=-1)
    normal_out = np.sum(direction[:, 1:] * n, axis=-1)
    residual = (direction * slowness[None, :, None]).reshape(len(out), -1) @ flat
    valid = (
        (length > 1.0e-9).all(axis=1)
        & (np.where(reflect, -1.0, 1.0) * normal_in * normal_out > 0).all(axis=1)
        & (np.max(abs(residual), axis=1) < 1.0e-6)
    )
    out[valid, :-1] = direction[valid, 0]
    out[valid, -1] = length[valid] @ (1 / speed)
