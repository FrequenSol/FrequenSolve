"""Relative ("auto") damping of the RWI and extension inner fits.

Both inner fits solve ``(N + lambda I) x = b`` with a data normal ``N``.  An
absolute ``lambda`` must match the scale of ``N``, which depends on the data
amplitude, the frequencies, their weights and the basis; values far below it make
the fit ill conditioned.  ``damping="auto"`` sets ``lambda = relative_damping *
rho`` with ``rho`` the largest eigenvalue of ``N`` (as the fit uses it: summed
frequencies, frequency weights and data weighting included), estimated once per
stage by a short Lanczos run and then frozen, so the reduced objective does not
change under a line search.  :class:`DampingStore` keeps the frozen values per
stage identity, persists them under ``<workdir>/<kind>/damping.json`` and restores
them from FWI checkpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from ._backend import fingerprint

AUTO = "auto"
DEFAULT_RELATIVE_DAMPING = 1.0e-3
LANCZOS_STEPS = 20
LANCZOS_TOLERANCE = 1.0e-2
STORE_SCHEMA = "fs-sdk-inner-damping-1"
#: View-identity entries that do not change an inner normal (outer controls only).
OUTER_IDENTITY = frozenset({"smoothing", "active", "patches", "patch_selection"})


def resolve_damping(
    damping: Any, relative_damping: Any, *, label: str
) -> Tuple[Any, Optional[float]]:
    """Validate ``(damping, relative_damping)``; return ``(damping, epsilon)``.

    ``damping`` is ``"auto"`` (the returned epsilon is ``relative_damping``,
    default :data:`DEFAULT_RELATIVE_DAMPING`) or a positive absolute weight
    (epsilon ``None``). Giving ``relative_damping`` with a number raises.
    """

    if isinstance(damping, str):
        if damping != AUTO:
            raise ValueError(f"{label} damping must be 'auto' or a positive number")
        epsilon = (
            DEFAULT_RELATIVE_DAMPING if relative_damping is None else relative_damping
        )
        if isinstance(epsilon, bool):
            raise ValueError(f"{label} relative_damping must be a positive number")
        epsilon = float(epsilon)
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError(f"{label} relative_damping must be finite and positive")
        return AUTO, epsilon
    if relative_damping is not None:
        raise ValueError(
            f"{label} damping={damping!r} is an absolute weight; relative_damping "
            "applies only with damping='auto'"
        )
    if isinstance(damping, bool) or damping is None:
        raise ValueError(f"{label} damping must be 'auto' or a positive number")
    value = float(damping)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} damping must be finite and positive")
    return value, None


class Lanczos:
    """A short Lanczos run on a symmetric positive semidefinite operator.

    ``largest`` is the largest Ritz value, a lower bound on the largest
    eigenvalue that converges first; the run stops when it changes by at most
    ``tolerance`` between steps, after ``max_steps`` products, or on an
    invariant subspace. The basis is kept so the run's Krylov information can
    warm-start a following CG solve of ``(A + shift I) x = b``
    (:meth:`galerkin`), which makes the estimate nearly free.
    """

    def __init__(
        self,
        apply: Callable[[np.ndarray], np.ndarray],
        start: np.ndarray,
        *,
        max_steps: int = LANCZOS_STEPS,
        tolerance: float = LANCZOS_TOLERANCE,
    ) -> None:
        v: np.ndarray = np.asarray(start, dtype=np.float64).reshape(-1).copy()
        norm = float(np.linalg.norm(v))
        if norm == 0.0 or not math.isfinite(norm):
            v = np.ones_like(v)
            norm = float(np.linalg.norm(v))
        if norm == 0.0:
            raise ValueError("Lanczos needs a nonempty vector")
        v /= norm
        basis = [v]
        alphas: list = []
        betas: list = []
        previous = np.zeros_like(v)
        beta = 0.0
        largest = 0.0
        last = 0.0
        self.products = 0
        for step in range(1, int(max_steps) + 1):
            w: np.ndarray = np.asarray(apply(v), dtype=np.float64).reshape(-1)
            self.products += 1
            if w.shape != v.shape or not np.all(np.isfinite(w)):
                raise ValueError("Lanczos normal product must be finite")
            alpha = float(v @ w)
            w = w - alpha * v - beta * previous
            alphas.append(alpha)
            largest = _tridiagonal_largest(alphas, betas)
            beta = float(np.linalg.norm(w))
            self._next = (beta, w / beta if beta > 0.0 else np.zeros_like(w))
            if step > 2 and abs(largest - last) <= tolerance * abs(largest):
                break
            if beta <= 64.0 * np.finfo(float).eps * abs(largest):
                break
            last = largest
            betas.append(beta)
            previous = v
            v = w / beta
            basis.append(v)
        self.steps = len(alphas)
        self.largest = float(largest)
        self._basis = np.column_stack(basis[: self.steps])
        self._alphas = np.asarray(alphas)
        self._betas = np.asarray(betas[: self.steps - 1])

    def tridiagonal(self) -> np.ndarray:
        n = self.steps
        matrix = np.diag(self._alphas)
        if n > 1:
            matrix += np.diag(self._betas, 1) + np.diag(self._betas, -1)
        return matrix

    def galerkin(self, rhs: np.ndarray, shift: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(x0, r0)``: the Krylov-space Galerkin solution and its residual.

        ``x0 = V (T + shift I)^-1 V^T b``; ``r0 = b - (A + shift I) x0`` from the
        Lanczos relation ``A V = V T + beta v e^T`` (no further product).
        """

        b = np.asarray(rhs, dtype=np.float64).reshape(-1)
        system = self.tridiagonal() + float(shift) * np.eye(self.steps)
        y = np.linalg.solve(system, self._basis.T @ b)
        x0 = self._basis @ y
        beta, following = self._next
        applied = self._basis @ (system @ y) + beta * y[-1] * following
        return x0, b - applied


def _tridiagonal_largest(alphas: Any, betas: Any) -> float:
    n = len(alphas)
    if n == 1:
        return float(alphas[0])
    matrix = np.diag(np.asarray(alphas, dtype=float))
    off = np.asarray(betas[: n - 1], dtype=float)
    matrix += np.diag(off, 1) + np.diag(off, -1)
    return float(np.linalg.eigvalsh(matrix)[-1])


def _json_number(value: Any) -> Any:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(v) for v in value]
    return None if value is None else float(value)


class DampingStore:
    """Frozen auto-damping records of one problem family.

    ``frozen`` maps a stage key (the inner fit's state-independent identity) to
    its record for this session; ``damping.json`` maps a stage key plus the
    starting state to the record, so a rerun from the same starting model reuses
    it without an estimate. Records hold ``lambda`` (one value, or one per
    frequency task for independent extension fits), ``relative_damping``,
    ``normal_scale`` and the estimate's cost.
    """

    def __init__(self, directory: Optional[Path]) -> None:
        self.path = None if directory is None else Path(directory) / "damping.json"
        self.frozen: Dict[str, Dict[str, Any]] = {}
        self.stored: Dict[str, Dict[str, Any]] = {}
        if self.path is not None and self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text())
                if loaded.get("schema") == STORE_SCHEMA:
                    self.stored = {
                        str(k): dict(v) for k, v in dict(loaded["records"]).items()
                    }
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self.stored = {}

    @staticmethod
    def start_key(stage: str, state: Any) -> str:
        values = None if state is None else np.asarray(state.values)
        return fingerprint(stage=stage, state=values)

    def lookup(self, stage: str, state: Any) -> Optional[Dict[str, Any]]:
        """Return the frozen record of ``stage``, or one stored for this start."""

        record = self.frozen.get(stage)
        if record is not None:
            return record
        stored = self.stored.get(self.start_key(stage, state))
        if stored is not None:
            record = {**stored, "source": "stored"}
            self.frozen[stage] = record
        return record

    def freeze(
        self, stage: str, state: Any, record: Mapping[str, Any]
    ) -> Dict[str, Any]:
        record = {
            key: _json_number(value) if key in _NUMERIC else value
            for key, value in record.items()
        }
        self.frozen[stage] = record
        if self.path is not None:
            self.stored[self.start_key(stage, state)] = {
                k: v for k, v in record.items() if k != "source"
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(
                    {"schema": STORE_SCHEMA, "records": self.stored},
                    indent=1,
                    sort_keys=True,
                )
            )
            temporary.replace(self.path)
        return record

    def pin(self, stage: str, record: Mapping[str, Any]) -> None:
        """Adopt a checkpoint's frozen record for ``stage`` (resume)."""

        self.frozen[stage] = {**dict(record), "source": "checkpoint"}


_NUMERIC = ("lambda", "relative_damping", "normal_scale")


def checkpoint_record(
    kind: str, damping: Any, epsilon: Optional[float], record: Optional[Mapping]
) -> Dict[str, Any]:
    """Return the per-stage damping entry written into FWI checkpoints."""

    if epsilon is None:
        return {"kind": kind, "damping": "absolute", "lambda": float(damping)}
    out: Dict[str, Any] = {
        "kind": kind,
        "damping": AUTO,
        "relative_damping": float(epsilon),
    }
    if record is not None:
        out.update(
            {
                key: record[key]
                for key in ("lambda", "normal_scale", "normal_actions")
                if key in record
            }
        )
    return out


def restore_record(
    kind: str, epsilon: Optional[float], recorded: Optional[Mapping]
) -> Optional[Dict[str, Any]]:
    """Validate a checkpoint entry; return the record to pin (auto only)."""

    if recorded is None or recorded.get("kind") != kind:
        return None
    if epsilon is None:
        return None
    if recorded.get("damping") != AUTO or "lambda" not in recorded:
        return None
    if not math.isclose(
        float(recorded["relative_damping"]), float(epsilon), rel_tol=1e-12
    ):
        raise ValueError(
            f"the checkpoint's {kind} relative_damping {recorded['relative_damping']!r} "
            f"differs from this problem's {epsilon!r}"
        )
    return {
        key: recorded[key]
        for key in ("lambda", "relative_damping", "normal_scale", "normal_actions")
        if key in recorded
    }
