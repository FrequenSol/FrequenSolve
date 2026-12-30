"""Receiver-level convergence of repeated directed multipath searches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrivals import DiscoveryFlag, MultipathArrivals


@dataclass(frozen=True)
class MultipathConvergence:
    """Physical matching between two samplings of one shot/phase catalog.

    fine_rank is indexed by (old rank, shot, receiver). It gives the zero-based
    fine index or -1. Matched deltas have the same layout, with fine minus
    coarse time in seconds, angular distance in degrees and maximum displacement
    among all interactions in metres. Missing deltas are NaN.

    Other columns use (shot, receiver). stable requires more samples, at least
    one arrival, no limited or rejected search, a bijection and all three
    tolerances. near_fold is advisory even for a repeatable result. These
    checks cannot certify completeness between grid vertices. Both solutions
    must use the same earth model, which is not stored in the arrival table.
    """

    fine_rank: np.ndarray
    delta_s: np.ndarray
    angle_deg: np.ndarray
    event_m: np.ndarray
    gained: np.ndarray
    lost: np.ndarray
    empty: np.ndarray
    limited: np.ndarray
    rejected: np.ndarray
    near_fold: np.ndarray
    under_sampled: np.ndarray
    drift: np.ndarray

    @property
    def stable(self) -> np.ndarray:
        return ~(
            self.empty
            | self.limited
            | self.rejected
            | self.under_sampled
            | self.drift
            | (self.gained > 0)
            | (self.lost > 0)
        )

    def summary(self) -> Any:
        """JSON-ready totals. Warning counts can overlap."""

        def maximum(values: np.ndarray) -> float | None:
            return (
                float(np.nanmax(np.abs(values)))
                if np.any(np.isfinite(values))
                else None
            )

        return dict(
            requests=self.stable.size,
            stable=int(self.stable.sum()),
            matched=int((self.fine_rank >= 0).sum()),
            gained=int(self.gained.sum()),
            lost=int(self.lost.sum()),
            max_abs_s=maximum(self.delta_s),
            max_angle_deg=maximum(self.angle_deg),
            max_event_m=maximum(self.event_m),
            **{
                k: int(getattr(self, k).sum())
                for k in (
                    "empty",
                    "limited",
                    "rejected",
                    "near_fold",
                    "under_sampled",
                    "drift",
                )
            },
        )


def _signature(paths: Any) -> tuple[Any, ...]:
    phase = paths.first
    return (
        paths.phase,
        phase.mode,
        tuple(
            (
                e.name,
                e.action,
                e.incident,
                e.other,
                e.boundary,
                e.boundary_rule,
                e.incoming,
                e.outgoing,
            )
            for e in phase.events
        ),
    )


def _validate(coarse: Any, fine: Any) -> None:
    if not isinstance(fine, MultipathArrivals) or _signature(coarse) != _signature(
        fine
    ):
        raise ValueError("Expected the same directed phase")
    for key in ("source_ids", "group_ids", "point_ids", "sources", "receivers"):
        if not np.array_equal(getattr(coarse.first, key), getattr(fine.first, key)):
            raise ValueError(
                "The shot and receiver catalogs must match in order and position"
            )
    for key in (
        "section_axis",
        "launch_axis",
        "min_angle_deg",
        "max_angle_deg",
        "min_cross_angle_deg",
        "max_cross_angle_deg",
        "merge_angle_deg",
        "merge_time_s",
    ):
        if getattr(coarse.policy, key, None) != getattr(fine.policy, key, None):
            raise ValueError(f"Incompatible discovery settings for {key}")


def _distances(
    a: Any, b: Any, indices: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Limit work to the live rectangle of this block. Padded rows never enter an assignment.
    def column(p: Any, key: Any, event: Any = None) -> np.ndarray:
        count = int(p.retained.ravel()[indices].max())

        def read(r: Any) -> Any:
            data = getattr(r, key) if event is None else r.events[event].position
            return data.reshape((-1,) + data.shape[2:])[indices]

        return np.stack([read(r) for r in p.ranks[:count]], axis=1)

    def separation(key: Any, event: Any = None) -> np.ndarray:
        return np.linalg.norm(
            column(a, key, event)[:, :, None] - column(b, key, event)[:, None, :],
            axis=-1,
        )

    delta = column(b, "seconds")[:, None, :] - column(a, "seconds")[:, :, None]
    # Chord length is well conditioned for nearly identical unit directions.
    angle = np.degrees(2 * np.arcsin(np.minimum(1.0, 0.5 * separation("launch"))))
    offset = np.zeros_like(delta)
    for j in range(len(a.first.events)):
        np.maximum(offset, separation("position", j), out=offset)
    return delta, angle, offset


def compare(
    coarse: Any, fine: Any, *, time_s: float, angle_deg: float, event_m: float
) -> MultipathConvergence:
    """Minimize mismatch at maximum cardinality within four times the error gates."""
    from scipy.optimize import linear_sum_assignment

    _validate(coarse, fine)
    for value in (time_s, angle_deg, event_m):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Convergence tolerances must be positive and finite")
    k, nshot, nrec = coarse.branch.shape
    shape = (nshot, nrec)
    size = nshot * nrec
    rank = np.full((k, size), -1, np.int16)
    dt, angle, offset = (np.full((k, size), np.nan) for _ in range(3))
    na = coarse.retained.ravel()
    nb = fine.retained.ravel()
    shared = np.flatnonzero((na > 0) & (nb > 0))
    block = max(1, 65536 // (k * len(fine.ranks)))
    for start in range(0, len(shared), block):
        idx = shared[start : start + block]
        t, u, x = _distances(coarse, fine, idx)
        cost = np.maximum(np.maximum(abs(t) / time_s, u / angle_deg), x / event_m)

        def traversal(arrivals: Any, live: Any) -> np.ndarray:
            signs = np.sign(arrivals.branch[:live].reshape(live, -1)[:, idx].T)
            if arrivals.crossing is None:
                return signs
            return signs * arrivals.crossing[:live].reshape(live, -1)[:, idx].T

        a = traversal(coarse, cost.shape[1])
        b = traversal(fine, cost.shape[2])
        eligible = (cost <= 4) & (a[:, :, None] == b[:, None, :])
        # More than the largest possible sum of eligible errors, so an
        # invalid edge is always more expensive than any valid rearrangement.
        penalty = 4 * (min(cost.shape[1:]) + 1)
        cost[~eligible] = penalty
        for r, p in enumerate(idx):
            left, right = linear_sum_assignment(cost[r, : na[p], : nb[p]])
            keep = eligible[r, left, right]
            i, j = left[keep], right[keep]
            rank[i, p] = j
            dt[i, p] = t[r, i, j]
            angle[i, p] = u[r, i, j]
            offset[i, p] = x[r, i, j]
    matched = (rank >= 0).sum(axis=0).reshape(shape)
    flags = coarse.flags | fine.flags
    fold = int(DiscoveryFlag.NEAR_FOLD)
    drift = np.any(
        (abs(dt) > time_s) | (angle > angle_deg) | (offset > event_m), axis=0
    )
    return MultipathConvergence(
        fine_rank=rank.reshape((k,) + shape),
        delta_s=dt.reshape((k,) + shape),
        angle_deg=angle.reshape((k,) + shape),
        event_m=offset.reshape((k,) + shape),
        gained=fine.retained - matched,
        lost=coarse.retained - matched,
        empty=(coarse.retained == 0) | (fine.retained == 0),
        limited=(flags & (63 ^ fold)) != 0,
        rejected=(coarse.rejected > 0) | (fine.rejected > 0),
        near_fold=(flags & fold) != 0,
        under_sampled=np.broadcast_to(
            (fine.fan_rays <= coarse.fan_rays)[:, None], shape
        ),
        drift=drift.reshape(shape),
    )
