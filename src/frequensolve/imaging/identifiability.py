"""Paired subspace measurements and positive data-curvature approximations."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from operator import index
from typing import Any, Sequence

import numpy as np
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import LinearOperator, aslinearoperator


def _integer(x: Any, label: Any, minimum: int = 1) -> int:
    try:
        value = index(x)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer") from exc
    if isinstance(x, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _array(a: Any, shape: Any) -> np.ndarray:
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real array of shape {shape}")
    return np.asarray(a, dtype=float)


def _readonly(a: Any) -> np.ndarray:
    a.flags.writeable = False
    return a


def _layout(
    normal: Any,
    parameters: Any,
    probes: int,
    seed: Any,
    batch_size: int,
    rtol: float,
    symmetry_tolerance: float,
    max_memory_bytes: int,
) -> tuple[Any, ...]:
    if isinstance(parameters, str):
        raise TypeError("Provide a sequence of distinct parameter names")
    names = tuple(parameters)
    m = len(names)
    if (
        not m
        or any(not isinstance(s, str) or not s.strip() for s in names)
        or len(set(names)) != m
    ):
        raise ValueError("Provide distinct nonempty parameter names")
    op = aslinearoperator(normal)
    n = op.shape[0]
    if (
        op.shape != (n, n)
        or n == 0
        or n % m
        or np.issubdtype(op.dtype, np.complexfloating)
    ):
        raise ValueError("Expected a real square normal with equal parameter blocks")
    p = _integer(probes, "probes")
    seed = _integer(seed, "seed", 0)
    rank = m * p
    if rank > n:
        raise ValueError("More probes than coordinates per parameter")
    width = min(_integer(batch_size, "batch_size"), rank)
    for tol in (rtol, symmetry_tolerance):
        if not 0 < tol < 1:
            raise ValueError("Relative tolerances must be between zero and one")
    needed = 8 * (n * (6 * rank + 3 * width + 8) + 12 * rank * rank)
    if needed > _integer(max_memory_bytes, "max_memory_bytes"):
        raise MemoryError(
            f"Sketch needs approximately {needed} bytes. Reduce probes or partition the problem."
        )
    return op, names, p, width, needed


def _basis(nodes: Any, p: int, seed: Any, basis: Any) -> np.ndarray:
    if basis is None:
        q = np.linalg.qr(
            np.random.default_rng(seed).standard_normal((nodes, p)), mode="reduced"
        )[0]
    else:
        q = _array(basis(p) if callable(basis) else basis, (nodes, p))
        if not np.allclose(q.T @ q, np.eye(p), atol=1e-6, rtol=1e-6):
            raise ValueError("Probe columns must be orthonormal")
    return q


def _sample(
    op: Any, q: np.ndarray, y: np.ndarray, begin: int, end: int, width: Any
) -> None:
    """Append only the new spatial columns into a parameter-major workspace."""
    n, m, _ = y.shape
    rank = m * (end - begin)
    for start in range(0, rank, width):
        count = min(width, rank - start)
        x = np.zeros((m, n // m, count))
        blocks, cols = divmod(np.arange(start, start + count), end - begin)
        for j, (b, k) in enumerate(zip(blocks, cols)):
            x[b, :, j] = q[:, begin + k]
        image = _array(op.matmat(x.reshape(n, count)), (n, count))
        y[:, blocks, begin + cols] = image
        del image, x


class MultiparameterSketch:
    """Analyze a frozen, real positive semidefinite data normal.

    Input coordinates are parameter-major, with the same active spatial
    ordering in every block. Supply the normal in the units of the
    perturbations to compare. A single block also works for arbitrary
    coordinate layouts. Independent applications use batches of columns.

    The same orthonormal spatial probes are applied to each parameter.
    Supply basis as a matrix of orthonormal columns or a callable taking
    the probe count and returning that matrix. Otherwise QR of a seeded
    Gaussian matrix generates the probes.
    The measured projection Q.T H Q is exact on that subspace. The
    Nyström factor approximates H on the full domain. Neither object
    includes a prior unless the caller included one in the supplied action.
    The memory guard covers the estimated array working set in this class,
    excluding the supplied operator, solver workspaces and external BLAS.
    """

    def __init__(
        self,
        normal: Any,
        parameters: Sequence[str],
        *,
        probes: int = 4,
        basis: Any = None,
        seed: int = 0,
        batch_size: int = 8,
        rtol: float = 1.0e-6,
        symmetry_tolerance: float = 1.0e-4,
        max_memory_bytes: int = 512 * 1024**2,
    ):
        op, names, p, width, needed = _layout(
            normal,
            parameters,
            probes,
            seed,
            batch_size,
            rtol,
            symmetry_tolerance,
            max_memory_bytes,
        )
        n = op.shape[0]
        m = len(names)
        rank = m * p
        self.parameters = names
        self.size = n
        self.probes = p
        self.seed = seed
        self.estimated_bytes = needed
        self._rtol = rtol
        nodes = n // m
        q = _basis(nodes, p, seed, basis)
        self.basis = _readonly(q.copy())
        # Never form a dense block identity or all native probes at once.
        y = np.empty((n, rank))
        _sample(op, q, y.reshape(n, m, p), 0, p, width)
        self._factor(y, symmetry_tolerance)

    @classmethod
    def _from_samples(
        cls, names: Any, q: np.ndarray, y: np.ndarray, seed: Any, needed: Any
    ) -> MultiparameterSketch:
        sketch = cls.__new__(cls)
        sketch.size = y.shape[0]
        sketch.parameters = names
        sketch.probes = q.shape[1]
        sketch.seed = seed
        sketch.estimated_bytes = needed
        sketch._rtol = 1.0e-6
        sketch.basis = _readonly(q.copy())
        sketch._factor(y, 1.0e-4)
        return sketch

    def _factor(self, y: np.ndarray, symmetry_tolerance: float) -> None:
        q = self.basis
        m, rank = len(self.parameters), y.shape[1]
        nodes = q.shape[0]
        rtol = self._rtol
        projected = (q.T @ y.reshape(m, nodes, rank)).reshape(rank, rank)
        scale = np.linalg.norm(projected)
        skew = np.linalg.norm(projected - projected.T) / max(
            scale, np.finfo(float).tiny
        )
        if not np.isfinite(skew) or skew > symmetry_tolerance:
            raise ValueError(f"Normal projection has relative skew {skew:.3g}")
        self.relative_skew = float(skew)
        self.projection = _readonly(0.5 * (projected + projected.T))
        eig, u = np.linalg.eigh(self.projection)
        if eig[0] < -symmetry_tolerance * max(eig[-1], 0.0):
            raise ValueError("Normal projection has negative curvature")
        keep = eig > rtol * eig[-1]
        self.projected_eigenvalues = _readonly(np.maximum(eig[::-1], 0.0))
        # One pass over H. Thin SVD gives orthonormal modes without forming
        # H or squaring the condition number of the sampled range.
        factor = y @ (u[:, keep] / np.sqrt(eig[keep]))
        modes, s, _ = np.linalg.svd(factor, full_matrices=False)
        self.modes = _readonly(modes)
        self.eigenvalues = _readonly(s * s)
        if not np.isfinite(self.eigenvalues).all():
            raise ValueError("Nonfinite curvature spectrum")

    @property
    def correlations(self) -> np.ndarray:
        """Signed aggregate response cosines for the shared spatial probes.

        A zero-energy block yields NaN, not a spurious zero correlation.
        """
        m = len(self.parameters)
        gram = np.einsum(
            "iaja->ij", self.projection.reshape(m, self.probes, m, self.probes)
        )
        d = np.sqrt(np.maximum(gram.diagonal(), 0.0))
        denom = d[:, None] * d[None, :]
        result = np.divide(gram, denom, out=np.full_like(gram, np.nan), where=denom > 0)
        return np.clip(result, -1.0, 1.0)

    @property
    def independent_energy(self) -> np.ndarray:
        """Per-block response energy fraction left after projecting out other blocks.

        Uses only sampled directions. This measures local linear dependence,
        not recoverability from noisy data or the number of resolved nodes.
        """
        return _conditional_energy(
            self.projection, len(self.parameters), rtol=self._rtol
        )

    def local_blocks(self) -> np.ndarray:
        """Approximate collocated parameter Gram matrices, one per spatial index."""
        f = (self.modes * np.sqrt(self.eigenvalues)).reshape(
            len(self.parameters),
            self.size // len(self.parameters),
            len(self.eigenvalues),
        )
        return np.einsum("ink,jnk->nij", f, f)

    def inverse(self, ridge: float, *, mode: str = "coupled") -> LinearOperator:
        """Inverse of a damped approximation in the input coordinates.

        Use 'coupled' for all sampled cross-node and cross-property terms,
        'block' for collocated terms, or 'diagonal' for the same sketch
        restricted to its diagonal. The ridge must be strictly positive.
        Applications require no new normal actions.
        """
        if isinstance(ridge, (bool, np.bool_)) or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        n = self.size
        # A sub-roundoff ridge can make the complement projection indefinite
        # in floating point. Refuse rather than silently changing the metric.
        peak = float(self.eigenvalues[0]) if self.eigenvalues.size else 0.0
        if (
            ridge <= max(np.finfo(float).tiny, 64 * np.finfo(float).eps * peak)
            or ridge > np.finfo(float).max - peak
        ):
            raise ValueError("ridge cannot safely resolve the sampled spectrum")
        if mode == "coupled":
            u = self.modes
            shrink = self.eigenvalues / (self.eigenvalues + ridge)

            def action(v: Any) -> np.ndarray:
                return (v - u @ (shrink * (u.T @ v))) / ridge

        elif mode == "block":
            m = len(self.parameters)
            a = self.local_blocks()
            vals, vectors = np.linalg.eigh(a)
            inv = (
                vectors / (np.maximum(vals, 0.0) + ridge)[:, None, :]
            ) @ vectors.transpose(0, 2, 1)

            def action(v: Any) -> np.ndarray:
                return np.einsum("nij,jn->in", inv, v.reshape(m, -1)).ravel()

        elif mode == "diagonal":
            diagonal = (
                np.einsum("ij,j,ij->i", self.modes, self.eigenvalues, self.modes)
                + ridge
            )

            def action(v: Any) -> np.ndarray:
                return v / diagonal

        else:
            raise ValueError("Expected coupled, block or diagonal mode")

        def apply(vector: Any) -> np.ndarray:
            v = _array(np.asarray(vector).reshape(-1), (n,))
            return _array(action(v), (n,))

        return LinearOperator((n, n), matvec=apply, rmatvec=apply, dtype=float)


def _conditional_energy(
    gram: Any, parameters: int, *, rtol: float = 1.0e-6
) -> np.ndarray:
    """Compute Schur-complement trace ratios for a small sampled Gram matrix."""
    m = _integer(parameters, "parameters")
    rank = len(gram)
    a = _array(gram, (rank, rank))
    if not rank or rank % m or not 0 < rtol < 1:
        raise ValueError("Invalid block layout or truncation threshold")
    result = np.full(m, np.nan)
    for i in range(m):
        take = np.arange(rank) // (rank // m) == i
        total = np.trace(a[np.ix_(take, take)])
        if total <= 0:
            continue
        if m == 1:
            result[i] = 1.0
            continue
        vals, basis = np.linalg.eigh(a[np.ix_(~take, ~take)])
        keep = vals > rtol * vals[-1]
        cross = a[np.ix_(take, ~take)] @ basis[:, keep]
        shared = np.sum(cross**2 / vals[keep])
        result[i] = np.clip(1.0 - shared / total, 0.0, 1.0)
    return result


class TensorGridMetric:
    """Positive separable metric for collocated real tensor-grid blocks.

    The metric is mass times identity plus a sum of weighted unscaled
    first-difference Grams with free ends. The first grid axis varies
    fastest, as in GridParameters. Include any spacing, mean normalization
    or physical scale factors in the supplied weights. Every block uses the
    same complete rectangular grid. Nonuniform physical grids can use this
    as an index-space approximation. Irregular active masks must be handled
    separately. No model matrix or wave solve is required.
    """

    def __init__(
        self, shape: Sequence[int], *, mass: float, differences: Sequence[float]
    ):
        self.shape = tuple(_integer(n, "axis length") for n in shape)
        if not self.shape or len(self.shape) > 3:
            raise ValueError("Expected one to three spatial axes")
        weights = _array(differences, (len(self.shape),))
        if (
            isinstance(mass, (bool, np.bool_))
            or not np.isfinite(mass)
            or mass <= 0
            or np.any(weights < 0)
        ):
            raise ValueError(
                "Expected positive mass and nonnegative difference weights"
            )
        self.size = prod(self.shape)
        spectrum = np.full(self.shape[::-1], mass, dtype=float)
        for i, (n, weight) in enumerate(zip(self.shape, weights)):
            values = 4 * weight * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2
            spectrum += values.reshape((n,) + (1,) * i)
        if not np.isfinite(spectrum).all():
            raise ValueError("Nonfinite metric spectrum")
        self._spectrum = _readonly(spectrum)

    def smooth_basis(self, count: int) -> np.ndarray:
        """Lowest-penalty orthonormal cosine modes of one spatial block."""
        count = _integer(count, "count")
        if count > self.size:
            raise ValueError("Too many spatial modes")
        indices = np.argsort(self._spectrum.ravel(), kind="stable")[:count]
        rows = np.zeros((count, self.size))
        rows[np.arange(count), indices] = 1.0
        modes = idctn(
            rows.reshape(count, *self.shape[::-1]),
            axes=tuple(range(1, len(self.shape) + 1)),
            norm="ortho",
            overwrite_x=True,
        )
        return modes.reshape(count, -1).T

    def operator(self, blocks: int, *, power: float = 1.0) -> LinearOperator:
        """Return a metric power, e.g. -1 for inverse or -0.5 for whitening."""
        blocks = _integer(blocks, "blocks")
        if isinstance(power, (bool, np.bool_)) or not np.isfinite(power):
            raise ValueError("Expected a finite real power")
        multiplier = self._spectrum**power
        if not np.isfinite(multiplier).all() or np.any(multiplier <= 0):
            raise ValueError("Metric power outside floating-point range")
        n = self.size * blocks
        axes = tuple(range(1, len(self.shape) + 1))

        def apply(values: np.ndarray) -> np.ndarray:
            x = _array(values, values.shape)
            if not x.size:
                return np.empty_like(x)
            columns = x.reshape(blocks, *self.shape[::-1], -1)
            work = dctn(columns, axes=axes, norm="ortho")
            work *= multiplier[..., None]
            return idctn(work, axes=axes, norm="ortho", overwrite_x=True).reshape(
                x.shape
            )

        return LinearOperator(
            (n, n),
            matvec=apply,
            rmatvec=apply,
            matmat=apply,
            rmatmat=apply,
            dtype=float,
        )


@dataclass(frozen=True, eq=False)
class CurvatureUpdate:
    """A fixed positive inverse and its setup diagnostics for one linear solve.

    The inverse applies to the supplied coordinates. In prior-whitened
    coordinates use W @ inverse @ W.T in the original linear system.
    A failed quality check returns the ridge-only inverse. A rejected or
    stale candidate is never installed.
    """

    inverse: LinearOperator
    sketch: MultiparameterSketch | None
    coordinate_id: str
    reused: bool
    setup_directions: int
    errors: tuple[tuple[int, float], ...]
    frozen_id: str | None
    parameters: tuple[str, ...]
    ridge: float


def adaptive_preconditioner(
    normal: Any,
    parameters: Sequence[str],
    *,
    coordinate_id: str,
    ridge: float = 1.0,
    tolerance: float = 0.15,
    max_probes: int = 8,
    validation: int = 8,
    batch_size: int = 8,
    seed: int = 0,
    basis: Any = None,
    frozen_id: str | None = None,
    previous: CurvatureUpdate | None = None,
    max_memory_bytes: int = 512 * 1024**2,
) -> CurvatureUpdate:
    """Adapt a Nyström inverse between solves with independent test directions.

    Supply a symmetric positive semidefinite data normal and the positive
    scalar ridge in the same coordinates. Include grid, active support,
    field units, order and whitening convention in coordinate_id. It can
    remain unchanged between nonlinear states. By default a previous
    sketch is tested on the current normal before reuse. Vary the seed
    at a new linearization. For exact reuse across multiple right hand
    sides only, provide a trusted frozen_id identifying the entire immutable
    operator (including model, weights and acquisition). An exact match
    skips validation. Omit frozen_id if this invariant is unavailable.

    Test the relative error of the regularized operator on a small Gaussian
    panel, including a ridge-only trial. This estimates average action
    error, not a condition number bound. Grow the paired basis geometrically,
    measuring every new column once. Applications of the resulting inverse
    are free of data actions. Prefer the uncorrected ridge if no setup
    budget is available. Do not change the inverse mid-CG.
    """
    if not isinstance(coordinate_id, str) or not coordinate_id.strip():
        raise ValueError("Provide a coordinate identity")
    if (
        isinstance(ridge, (bool, np.bool_))
        or not np.isfinite(ridge)
        or ridge <= np.finfo(float).tiny
        or not 0 < tolerance < 1
    ):
        raise ValueError("Invalid ridge or error tolerance")
    if frozen_id is not None and (
        not isinstance(frozen_id, str) or not frozen_id.strip()
    ):
        raise ValueError("Invalid frozen identity")
    if previous is not None and not isinstance(previous, CurvatureUpdate):
        raise TypeError("Expected a previous CurvatureUpdate")
    v = _integer(validation, "validation")
    op, names, p, width, needed = _layout(
        normal,
        parameters,
        max_probes,
        seed,
        batch_size,
        1.0e-6,
        1.0e-4,
        max_memory_bytes,
    )
    n, m = op.shape[0], len(names)
    compatible = (
        previous is not None
        and previous.coordinate_id == coordinate_id
        and previous.parameters == names
        and previous.inverse.shape == (n, n)
        and (previous.sketch is None or previous.sketch.probes <= p)
    )
    if (
        previous is not None
        and compatible
        and frozen_id is not None
        and previous.frozen_id == frozen_id
        and previous.ridge == ridge
        and previous.errors[0 if previous.sketch is None else -1][1] <= tolerance
    ):
        return CurvatureUpdate(
            previous.inverse,
            previous.sketch,
            coordinate_id,
            True,
            0,
            previous.errors,
            frozen_id,
            names,
            ridge,
        )
    needed += 8 * n * (5 * v + 3 * m * p)
    if needed > max_memory_bytes:
        raise MemoryError("Adaptive sketch and validation exceed memory budget")
    z = np.random.default_rng(np.random.SeedSequence([seed, 1])).standard_normal((n, v))
    hz = np.empty_like(z)
    for j in range(0, v, width):
        a = z[:, j : j + width]
        hz[:, j : j + width] = _array(op.matmat(a), a.shape)
    errors = []
    if np.any(
        np.einsum("ij,ij->j", z, hz)
        < -1.0e-9 * np.linalg.norm(z, axis=0) * np.linalg.norm(hz, axis=0)
    ):
        raise ValueError("Negative curvature on validation panel")
    scale = np.linalg.norm(hz + ridge * z)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid regularized validation scale")

    def passes(candidate: Any) -> bool:
        if candidate is None:
            err = np.linalg.norm(hz) / scale
            count = 0
        else:
            u = candidate.modes
            approx = u @ (candidate.eigenvalues[:, None] * (u.T @ z))
            err = np.linalg.norm(hz - approx) / scale
            count = candidate.probes
        if not np.isfinite(err):
            raise ValueError("Invalid validation error")
        errors.append((count, float(err)))
        return bool(err <= tolerance)

    def result(candidate: Any, reused: Any, directions: Any) -> CurvatureUpdate:
        if candidate is None:

            def apply(x: Any) -> np.ndarray:
                return x / ridge

            inv = LinearOperator((n, n), matvec=apply, rmatvec=apply, dtype=float)
        else:
            inv = candidate.inverse(ridge)
        return CurvatureUpdate(
            inv,
            candidate,
            coordinate_id,
            reused,
            directions,
            tuple(errors),
            frozen_id,
            names,
            ridge,
        )

    if passes(None):
        return result(None, False, v)
    if previous is not None and compatible:
        old = previous.sketch
        if old is not None and passes(old):
            return result(old, True, v)
    q = _basis(n // m, p, seed, basis)
    y = np.empty((n, m, p))
    begin = 0
    while begin < p:
        end = min(max(1, 2 * begin), p)
        _sample(op, q, y, begin, end, width)
        candidate = MultiparameterSketch._from_samples(
            names, q[:, :end], y[:, :, :end].reshape(n, m * end), seed, needed
        )
        if passes(candidate):
            return result(candidate, False, v + m * end)
        del candidate
        begin = end
    return result(None, False, v + m * p)
