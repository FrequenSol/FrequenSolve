"""Deterministic square-root ensemble smoothing in member space."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.special import expit

__all__ = [
    "BoundedParameter",
    "Observation",
    "ObservationBlock",
    "Update",
    "assimilate",
]

Array = NDArray[np.float64]


def _real(x: ArrayLike) -> Array:
    value = np.asarray(x)
    if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(
            "Expected finite real values. Separate complex data into real and imaginary components."
        )
    return np.asarray(value, dtype=np.float64)


@dataclass(frozen=True)
class BoundedParameter:
    """An unconstrained normal coordinate mapped to a bounded scalar by a logistic transform."""

    name: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if (
            not self.name.strip()
            or not self.lower < self.upper
            or not math.isfinite(self.upper - self.lower)
        ):
            raise ValueError("Expected a parameter name and finite, increasing bounds")

    def decode(self, latent: ArrayLike) -> Array:
        return np.asarray(self.lower + (self.upper - self.lower) * expit(_real(latent)))


@dataclass(frozen=True)
class Observation:
    """A named scalar in physical units. Times share a calendar and unit with the cutoff."""

    name: str
    value: float
    measured: float
    received: float

    def __post_init__(self) -> None:
        if (
            not self.name.strip()
            or self.received < self.measured
            or not all(
                math.isfinite(x) for x in (self.measured, self.received, self.value)
            )
        ):
            raise ValueError("Invalid observation or receipt before measurement")


@dataclass(frozen=True)
class ObservationBlock:
    """An independent group with vector standard deviations or a full covariance.

    For standard deviations s, optional shared loadings U model a covariance
    diag(s**2) + U U.T without constructing a dense observation matrix.
    """

    observations: tuple[Observation, ...]
    error: ArrayLike
    shared: ArrayLike | None = None
    _factor: Array | None = field(init=False, repr=False, default=None)
    _scale: Array | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        n = len(self.observations)
        error = _real(self.error).copy()
        if not n or len(set(self.names)) != n:
            raise ValueError("Expected a nonempty block of unique observations")
        if error.shape == (n,):
            if np.any(error <= 0):
                raise ValueError("Standard deviations must be positive")
            if self.shared is not None:
                shared = _real(self.shared).copy()
                if shared.ndim != 2 or shared.shape[0] != n or not shared.shape[1]:
                    raise ValueError(
                        "Expected shared loadings by observation and error source"
                    )
                # In normalized coordinates, (I + U U.T)^(-1/2) differs
                # from identity only in the column space of U.
                vectors, singular, _ = np.linalg.svd(
                    shared / error[:, None], full_matrices=False
                )
                correction = 1.0 / np.hypot(1.0, singular) - 1.0
                shared.flags.writeable = False
                object.__setattr__(self, "shared", shared)
                object.__setattr__(self, "_factor", vectors)
                object.__setattr__(self, "_scale", correction)
        elif error.shape == (n, n):
            if self.shared is not None:
                raise ValueError("Use standard deviations with shared loadings")
            if not np.allclose(error, error.T, rtol=1e-12, atol=0):
                raise ValueError("Covariance must be symmetric")
            try:
                object.__setattr__(self, "_factor", np.linalg.cholesky(error))
            except np.linalg.LinAlgError as exc:
                raise ValueError("Covariance must be positive definite") from exc
        else:
            raise ValueError(
                "Expected one standard deviation per observation or a square covariance"
            )
        error.flags.writeable = False
        object.__setattr__(self, "error", error)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(x.name for x in self.observations)

    def as_of(self, cutoff: float) -> ObservationBlock | None:
        """Marginalize unavailable readings before whitening correlated residuals."""
        if not math.isfinite(cutoff):
            raise ValueError("Invalid cutoff")
        idx = [i for i, x in enumerate(self.observations) if x.received <= cutoff]
        if not idx:
            return None
        if len(idx) == len(self.observations):
            return self
        err = np.asarray(self.error)
        subset = err[idx] if err.ndim == 1 else err[np.ix_(idx, idx)]
        shared = None if self.shared is None else np.asarray(self.shared)[idx, :]
        return ObservationBlock(
            tuple(self.observations[i] for i in idx), subset, shared
        )

    def whiten(self, data: Array) -> Array:
        """Whiten columns with no explicit covariance inverse."""
        err = np.asarray(self.error)
        if err.ndim == 2:
            return solve_triangular(self._factor, data, lower=True)
        white = data / err[:, None]
        if self._factor is not None and self._scale is not None:
            q = self._factor
            white += q @ (self._scale[:, None] * (q.T @ white))
        return white


@dataclass(frozen=True)
class Update:
    """One pass in latent coordinates with diagnostics evaluated before the pass."""

    ensemble: Array
    inflation: float
    observations: int
    whitened_rms: float
    effective_rank: float


def _update(
    prior: Array,
    blocks: tuple[ObservationBlock, ...],
    predicted: Iterable[ArrayLike],
    alpha: float,
) -> Update:
    n = len(prior)
    scale = math.sqrt(n - 1)
    gram = np.zeros((n, n))
    rhs = np.zeros(n)
    count = 0
    squared = 0.0
    # Accumulate a sum of independent block contributions, never a global
    # survey covariance or a parameters-by-observations cross covariance.
    for block, raw in zip(blocks, predicted, strict=True):
        values = _real(raw)
        m = len(block.observations)
        if values.shape != (n, m):
            raise ValueError(
                "Expected predictions with one row per member and one column per observation"
            )
        mean = values[0] + (values - values[0]).mean(axis=0)
        delta = np.array([x.value for x in block.observations]) - mean
        white = block.whiten(np.column_stack(((values - mean).T / scale, delta)))
        y = white[:, :-1]
        residual = white[:, -1]
        gram += y.T @ y
        rhs += y.T @ residual
        squared += float(residual @ residual)
        count += m
    if not (
        np.isfinite(gram).all() and np.isfinite(rhs).all() and math.isfinite(squared)
    ):
        raise ValueError("Nonfinite whitened ensemble statistics")
    if not np.any(gram):
        return Update(prior, alpha, count, math.sqrt(squared / count), 0.0)
    lam, q = np.linalg.eigh(gram)
    lam = np.maximum(lam, 0.0)
    # Y is the whitened prediction anomaly matrix divided by sqrt(N-1).
    # The mean uses (Y'Y + alpha I)^-1 Y'd and the anomalies use its
    # symmetric inverse square root scaled by sqrt(alpha).
    weights = q @ ((q.T @ rhs) / (lam + alpha))
    transform = (q * np.sqrt(alpha / (lam + alpha))) @ q.T
    center = prior.mean(axis=0)
    anomalies = prior - center
    center += weights @ anomalies / scale
    updated = transform @ anomalies
    updated -= updated.mean(axis=0)
    posterior = _real(center + updated)
    posterior.flags.writeable = False
    return Update(
        posterior,
        alpha,
        count,
        math.sqrt(squared / count),
        float(np.sum(lam / (lam + alpha))),
    )


def assimilate(
    prior: ArrayLike,
    observations: Iterable[ObservationBlock],
    predict: Callable[[Array, tuple[ObservationBlock, ...]], Iterable[ArrayLike]],
    *,
    cutoff: float,
    inflation: Sequence[float] = (2.0, 2.0),
) -> tuple[Update, ...]:
    """Run deterministic ES-MDA from the original prior for one as-of revision.

    Rows are members, columns are unconstrained parameters. Predict is called
    afresh on every pass and yields member-by-reading matrices in block order.
    Absent data gives an empty history. Each reading belongs to exactly one
    error block. Split large independent surveys into blocks for streaming.
    """
    x = _real(prior).copy()
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not math.isfinite(cutoff):
        raise ValueError("Expected a finite cutoff and at least two ensemble members")
    x.flags.writeable = False
    alphas = tuple(inflation)
    if (
        not alphas
        or any(not math.isfinite(a) or a < 1 for a in alphas)
        or not math.isclose(math.fsum(1 / a for a in alphas), 1, rel_tol=1e-12)
    ):
        raise ValueError("Reciprocal inflation factors must sum to one")
    blocks = tuple(
        active for block in observations if (active := block.as_of(cutoff)) is not None
    )
    names = [name for block in blocks for name in block.names]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate observation across error blocks")
    if not blocks:
        return ()
    history = []
    for alpha in alphas:
        step = _update(x, blocks, predict(x, blocks), alpha)
        history.append(step)
        x = step.ensemble
    return tuple(history)
