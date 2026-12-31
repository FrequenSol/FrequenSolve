"""Physical shot and station tables shared by ray and first-arrival products."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from frequensolve.simulation.jobs.rays import RayDiscovery

import h5py
import numpy as np

__all__ = [
    "TargetStatus",
    "DiscoveryFlag",
    "MultipathArrivals",
    "RayInteraction",
    "RayArrivals",
    "ArrivalTable",
    "illumination",
    "Illumination",
]


class TargetStatus(IntEnum):
    CONVERGED = 0
    DEGENERATE = 1
    TRACE_FAILED = 2
    MISSING_REFLECTOR = 3
    CRITICAL = 4
    LIMIT = 5
    UNSTABLE = 6
    STALLED = 7
    ITERATIONS = 8
    UNAVAILABLE_MODE = 9
    NO_ARRIVAL = 10


class DiscoveryFlag(IntFlag):
    FAN_LIMIT = 1
    CANDIDATE_LIMIT = 2
    RANK_LIMIT = 4
    NEAR_FOLD = 8
    REPEATED_CROSSING = 16
    FAN_FAILURE = 32


@dataclass(frozen=True)
class ArrivalTable:
    """SI data with physical sources on axis zero. Failed times are NaN."""

    source_ids: np.ndarray
    sources: np.ndarray
    group_ids: np.ndarray
    point_ids: np.ndarray
    receivers: np.ndarray
    seconds: np.ndarray
    status: np.ndarray

    def __post_init__(self) -> None:
        ns, nr = len(self.source_ids), len(self.point_ids)
        if (
            self.sources.ndim != 2
            or self.sources.shape[1] not in (2, 3)
            or self.sources.shape[0] != ns
            or self.receivers.shape != (nr, self.sources.shape[1])
            or self.group_ids.shape != (nr,)
            or self.seconds.shape != (ns, nr)
            or self.status.shape != (ns, nr)
            or min(ns, nr) < 1
        ):
            raise ValueError("Inconsistent arrival catalogs")
        if (
            len(set(self.source_ids)) != ns
            or len(set(zip(self.group_ids, self.point_ids))) != nr
            or not np.isfinite(self.sources).all()
            or not np.isfinite(self.receivers).all()
        ):
            raise ValueError("Duplicate identities or invalid coordinates")
        live = self.status == 0
        if not np.all(np.isfinite(self.seconds[live]) & (self.seconds[live] >= 0)):
            raise ValueError("Invalid converged times")
        object.__setattr__(self, "seconds", np.where(live, self.seconds, np.nan))

    @classmethod
    def from_eikonal(cls, results: Any) -> ArrivalTable:
        s, r = results.sources, results.receivers
        return cls(
            s["id"],
            s["position"],
            r["group_id"],
            r["point_id"],
            r["position"],
            results.receiver_times,
            results.receiver_status,
        )

    def align(self, other: ArrivalTable, *, atol_m: float = 1.0e-5) -> np.ndarray:
        """Return other times in this table's order, checking geometry and identities."""

        def permutation(keys: Any, targets: Any) -> list[int]:
            lookup = {key: i for i, key in enumerate(keys)}
            try:
                return [lookup[t] for t in targets]
            except KeyError as exc:
                raise ValueError("Missing physical source or receiver") from exc

        s = permutation(other.source_ids, self.source_ids)
        r = permutation(
            zip(other.group_ids, other.point_ids), zip(self.group_ids, self.point_ids)
        )
        if not np.allclose(
            self.sources, other.sources[s], atol=atol_m, rtol=0
        ) or not np.allclose(self.receivers, other.receivers[r], atol=atol_m, rtol=0):
            raise ValueError("Matching identities have different SI coordinates")
        return other.seconds[np.ix_(s, r)]

    def shooting_seeds(self, neighbors: int = 10) -> np.ndarray:
        """Fit -dT/dsource on a local full-dimensional shot stencil for each receiver.

        Use automatic seeds for rank-deficient surface layouts or invalid stencils.
        Restrict to first-arrival branches. The native solver re-traces every seed.
        """
        from scipy.spatial import cKDTree

        ns, dim = self.sources.shape
        seeds = np.zeros((*self.seconds.shape, dim + 1))
        if neighbors < dim + 1:
            raise ValueError("Too few neighbors for a gradient")
        if ns < dim + 1:
            return seeds
        _, indices = cKDTree(self.sources).query(self.sources, k=min(ns, neighbors))
        for i, stencil in enumerate(indices):
            x = self.sources[i] - self.sources[stencil]
            if np.linalg.matrix_rank(x) < dim:
                continue
            delta = self.seconds[stencil] - self.seconds[i]
            valid = np.isfinite(delta).all(axis=0)
            direction = np.linalg.lstsq(x, delta[:, valid], rcond=None)[0].T
            norm = np.linalg.norm(direction, axis=-1)
            keep = norm > 0
            rows = np.flatnonzero(valid)[keep]
            seeds[i, rows, :dim] = direction[keep] / norm[keep, None]
            seeds[i, rows, dim] = self.seconds[i, rows]
        return seeds


@dataclass(frozen=True)
class RayInteraction:
    """One prescribed interaction, with arrays indexed by shot and station."""

    name: str
    action: str
    incident: int
    other: int
    boundary_rule: int
    boundary: str | None
    position: np.ndarray
    seconds: np.ndarray
    incidence_deg: np.ndarray
    pressure: np.ndarray | None
    incoming: str | None = None
    outgoing: str | None = None
    outgoing_deg: np.ndarray | None = None


@dataclass(frozen=True)
class RayArrivals(ArrivalTable):
    """Targeted arrivals and best-trial diagnostics. Check status before using geometry."""

    reflector_material: int
    miss_m: np.ndarray
    length_m: np.ndarray
    launch: np.ndarray
    arrival: np.ndarray
    endpoint: np.ndarray
    reflection: np.ndarray
    incidence_deg: np.ndarray
    iterations: np.ndarray
    trials: np.ndarray
    interactions: np.ndarray
    reason: np.ndarray
    trace_code: np.ndarray
    seed_retry: np.ndarray
    events: tuple[RayInteraction, ...] = ()
    mode: str | None = None

    def launch_seeds(self, *, sources: Any = None, receivers: Any = None) -> np.ndarray:
        """Warm start this path, optionally at neighboring shots and stations.

        Return zeros for unresolved neighbors so the native solver can reseed.
        Coordinates are in metres and nearest-neighbor lookup runs per catalog.
        """
        result = np.concatenate((self.launch, self.seconds[..., None]), axis=-1)
        result[self.status != 0] = 0.0
        if sources is None and receivers is None:
            return result
        from scipy.spatial import cKDTree

        def nearest(original: Any, requested: Any) -> np.ndarray:
            if requested is None:
                return np.arange(len(original))
            points = np.asarray(requested, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != original.shape[1]
                or len(points) == 0
            ):
                raise ValueError("Invalid warm-start coordinates")
            return cKDTree(original).query(points)[1]

        return result[
            np.ix_(nearest(self.sources, sources), nearest(self.receivers, receivers))
        ]

    @classmethod
    def read(
        cls, path: Path | str, shots: slice = slice(None), *, phase: str | None = None
    ) -> Any:
        """Return a v1 table, a v2–v4 name-to-table dictionary or one selected phase."""
        with h5py.File(path) as h:
            schema = h["schema"].asstr()[()]
            if schema == "fs-arrivals-1" and phase is None:
                return cls._table(h, shots, None, 0, 1)
            if (
                schema == "fs-arrivals-3"
                and h["metadata/physics"].asstr()[()] != "elastic"
            ):
                raise ValueError("Expected elastic arrivals")
            if schema not in ("fs-arrivals-2", "fs-arrivals-3", "fs-arrivals-4"):
                raise ValueError("Expected fs-arrivals-2, -3 or -4 for phase selection")
            count = len(h["phases"])
            if not 1 <= count <= 64:
                raise ValueError("Invalid phase count")
            names = [h[f"phases/{i+1}/name"].asstr()[()] for i in range(count)]
            if len(set(names)) != count:
                raise ValueError("Duplicate phase names")
            reader = (
                MultipathArrivals._read if schema == "fs-arrivals-4" else cls._table
            )
            if phase is not None:
                i = names.index(phase)
                return reader(h, shots, h[f"phases/{i+1}"], i, count)
            return {
                name: reader(h, shots, h[f"phases/{i+1}"], i, count)
                for i, name in enumerate(names)
            }

    @classmethod
    def _table(
        cls,
        h: Any,
        shots: Any,
        phase: Any,
        index: Any,
        count: int,
        rank: int = 0,
        ranks: int = 1,
    ) -> RayArrivals:
        s, r, a = h["sources"], h["receivers"], h["arrivals"]
        ns, nr = len(s["source_id"]), len(r["point_id"])
        offset = index * ns * nr
        start, stop, step = shots.indices(ns)
        if step != 1 or stop <= start:
            raise ValueError("Expected a nonempty contiguous shot block")
        dim = s["position"].shape[1]

        def read(key: Any, vector: Any = False) -> Any:
            suffix = (dim,) if vector else ()
            if a[key].shape != (count * ns * nr, *suffix):
                raise ValueError(f"Bad target column {key}")
            return a[key][offset + start * nr : offset + stop * nr].reshape(
                stop - start, nr, *suffix
            )

        mode = None
        schema = h["schema"].asstr()[()]
        if schema == "fs-arrivals-3" or (
            schema == "fs-arrivals-4" and h["metadata/physics"].asstr()[()] == "elastic"
        ):
            mode = phase["mode"].asstr()[()]
            if mode not in ("P", "S"):
                raise ValueError("Invalid elastic launch mode")
        current = mode
        status = read("status")
        events: list[RayInteraction] = []
        good = status == 0
        valid = (
            [s.value for s in TargetStatus if s != TargetStatus.NO_ARRIVAL]
            if schema != "fs-arrivals-4"
            else [0, 10]
        )
        if not np.isin(status, valid).all():
            raise ValueError("Unknown pair status")
        if phase is None:
            reflector = int(h["metadata/reflector_material"][()])
        else:

            block = slice((rank * ns + start) * nr, (rank * ns + stop) * nr)

            def column(event: Any, key: Any, width: Any) -> np.ndarray:
                dataset = event[key]
                if dataset.shape != (ranks * ns * nr, width):
                    raise ValueError(f"Invalid interaction column {key}")
                raw = dataset[block].reshape(stop - start, nr, width)
                if not np.isfinite(raw[good]).all():
                    raise ValueError("Invalid interaction values")
                return np.where(good[..., None], raw, np.nan)

            reflector = 0
            first = 0
            for j in range(1, len(phase["events"]) + 1):
                event = phase[f"events/{j}"]
                tc = column(event, "time_cosine", 2)
                pressure = outgoing = angle = None
                if mode is None:
                    components = column(event, "pressure", 2)
                    pressure = components[..., 0] + 1j * components[..., 1]
                else:
                    outgoing = event["outgoing"].asstr()[()]
                    dataset = event["outgoing_cosine"]
                    if outgoing not in ("P", "S") or dataset.shape != (
                        ranks * ns * nr,
                    ):
                        raise ValueError("Invalid elastic event")
                    cosine = dataset[block].reshape(good.shape)
                    if not np.all((cosine[good] >= 0) & (cosine[good] <= 1 + 1e-10)):
                        raise ValueError("Invalid outgoing cosine")
                    angle = np.where(
                        good, np.degrees(np.arccos(np.clip(cosine, 0, 1))), np.nan
                    )
                hit = RayInteraction(
                    event["name"].asstr()[()],
                    event["action"].asstr()[()],
                    int(event["incident"][()]),
                    int(event["other"][()]),
                    int(event["boundary_rule"][()]),
                    event["boundary"].asstr()[()] if "boundary" in event else None,
                    column(event, "position", dim),
                    tc[..., 0],
                    np.degrees(np.arccos(np.clip(tc[..., 1], 0, 1))),
                    pressure,
                    current,
                    outgoing,
                    angle,
                )
                current = outgoing
                if hit.action not in ("reflect", "transmit"):
                    raise ValueError("Invalid physical interaction")
                if hit.action == "reflect" and not first:
                    first = j
                    reflector = hit.other or -hit.boundary_rule
                if np.any(hit.seconds < (events[-1].seconds if events else 0.0)):
                    raise ValueError("Nonmonotone event times")
                events.append(hit)
            if np.any(read("bounce")[good] != first) or np.any(
                read("interactions")[good] != len(events)
            ):
                raise ValueError("Incomplete phase record")
            if events and np.any(events[-1].seconds > read("tau")):
                raise ValueError("Event follows arrival")
        cosine = read("cosine")
        miss = read("miss")
        if np.any((read("bounce")[good] > 0) != (reflector != 0)) or np.any(
            (miss[good] < 0) | ~np.isfinite(miss[good])
        ):
            raise ValueError("Invalid converged branch")
        angles = np.where(
            good & (reflector != 0),
            np.degrees(np.arccos(np.clip(cosine, 0, 1))),
            np.nan,
        )
        return cls(
            s["source_id"][shots],
            s["position"][shots],
            r["group_id"][:],
            r["point_id"][:],
            r["position"][:],
            read("tau"),
            status,
            reflector,
            miss,
            read("length"),
            read("launch", True),
            read("arrival", True),
            read("endpoint", True),
            read("reflection", True),
            angles,
            read("iterations"),
            read("trials"),
            read("interactions"),
            read("reason"),
            read("trace_code"),
            read("seed_retry").astype(bool),
            tuple(events),
            mode,
        )


@dataclass(frozen=True)
class MultipathArrivals:
    """One phase with time-ranked tables and per-request search diagnostics.

    Branch and crossing have axes (rank, shot, receiver). Zero means unused.
    Crossing counts visits to this section in the arrival direction on the
    last leg, starting at one. Older files imply one for every live rank. Signed IDs
    refer to sampled monotone runs or connected 3D sheets on a single shot and receiver section.
    The sign is the direction of traversal along the section axis. IDs
    need not correspond across sections, shots or search configurations.
    """

    ranks: tuple[RayArrivals, ...]
    branch: np.ndarray
    retained: np.ndarray
    flags: np.ndarray
    candidates: np.ndarray
    rejected: np.ndarray
    duplicates: np.ndarray
    trials: np.ndarray
    fan_rays: np.ndarray
    folds: np.ndarray
    policy: RayDiscovery | None = None
    refinements: np.ndarray | None = None
    fold_rays: np.ndarray | None = None
    retries: np.ndarray | None = None
    failures: np.ndarray | None = None
    phase: str | None = None
    crossing: np.ndarray | None = None

    def convergence(
        self,
        finer: Any,
        *,
        time_s: float = 0.0001,
        angle_deg: float = 0.05,
        event_m: float = 0.5,
    ) -> Any:
        """Compare this phase with a denser search on the same physical model.

        Match launch, event positions, traversal sense, crossing order and time independent
        of rank and branch ID. See MultipathConvergence for quality masks.
        """
        from .convergence import compare

        return compare(self, finer, time_s=time_s, angle_deg=angle_deg, event_m=event_m)

    @property
    def first(self) -> RayArrivals:
        """Earliest discovered arrival per pair. Missing times are NaN."""
        return self.ranks[0]

    def branch_seconds(self, branch: Any) -> np.ndarray:
        """Earliest time of this angular branch in seconds, NaN where absent."""
        if not branch:
            raise ValueError("Branch zero is reserved")
        values = np.full_like(self.first.seconds, np.nan)
        for ids, table in zip(self.branch, self.ranks):
            np.copyto(values, table.seconds, where=(ids == branch) & np.isnan(values))
        return values

    @classmethod
    def _read(
        cls, h: Any, shots: Any, phase: Any, index: Any, count: int
    ) -> MultipathArrivals:
        ns, nr = len(h["sources/source_id"]), len(h["receivers/point_id"])
        d = h["discovery"]
        n = int(d["max_arrivals"][()])
        if (
            not 1 <= n <= 64
            or h["metadata/physics"].asstr()[()] not in ("elastic", "acoustic")
            or h["sources/position"].shape != (ns, 3 if "launch_axis" in d else 2)
        ):
            raise ValueError("Invalid discovery metadata")
        from dataclasses import fields

        from frequensolve.simulation.jobs.rays import RayDiscovery, RayDiscovery3D

        cls_policy = RayDiscovery3D if "launch_axis" in d else RayDiscovery
        diagnostics = {"refinements", "fold_rays", "retries", "failures", "fold_levels"}
        if diagnostics.intersection(d) and not diagnostics.issubset(d):
            raise ValueError("Incomplete refinement diagnostics")
        policy = cls_policy(
            **{
                f.name: d[f.name][()].item()
                for f in fields(cls_policy)
                if f.name not in ("fold_levels", "max_crossings") or f.name in d
            }
        )
        start, stop, step = shots.indices(ns)
        if step != 1 or stop <= start:
            raise ValueError("Expected a nonempty contiguous shot block")

        def block(data: Any, width: Any, rank: int = 0, total: Any = 1) -> np.ndarray:
            if (
                data.shape != (count * total * ns * width,)
                or data.dtype.kind not in "iu"
            ):
                raise ValueError(f"Invalid discovery column {data.name}")
            offset = (index * total + rank) * ns
            return data[(offset + start) * width : (offset + stop) * width].reshape(
                stop - start, width
            )

        info = {
            key: block(d[key], nr)
            for key in (
                "retained",
                "flags",
                "candidates",
                "rejected",
                "duplicates",
                "trials",
            )
        }
        for key in ("fan_rays", "folds"):
            info[key] = block(d[key], 1)[:, 0]
        if "fold_levels" in d:
            for key in ("refinements", "fold_rays", "retries", "failures"):
                info[key] = block(d[key], 1)[:, 0]
            levels = info["refinements"]
            extra = info["fold_rays"]
            initial = (policy.initial_intervals + 1) * (
                getattr(policy, "cross_intervals", 0) + 1
            )
            if (
                np.any(levels > policy.max_levels + policy.fold_levels)
                or np.any(info["retries"] > info["fan_rays"])
                or np.any(info["failures"] > info["fan_rays"])
                or np.any(
                    (info["failures"][:, None] > 0)
                    != ((info["flags"] & int(DiscoveryFlag.FAN_FAILURE)) != 0)
                )
                or np.any((extra > 0) != (levels > policy.max_levels))
                or np.any(info["fan_rays"] < initial + extra)
                or np.any((levels == 0) != (info["fan_rays"] == initial))
            ):
                raise ValueError("Invalid refinement diagnostics")
        retained = info["retained"]
        if (
            any(np.any(col < 0) for col in info.values())
            or np.any(retained > n)
            or np.any(info["flags"] > 63)
            or np.any(info["fan_rays"] > d["max_fan_rays"][()])
            or np.any(info["candidates"] > d["max_candidates"][()])
            or np.any(
                info["candidates"] < retained + info["rejected"] + info["duplicates"]
            )
        ):
            raise ValueError("Invalid discovery counts")
        ids = np.stack([block(h["arrivals/branch"], nr, r, n) for r in range(n)])
        if ("max_crossings" in d) != ("arrivals/crossing" in h):
            raise ValueError("Incomplete crossing diagnostics")
        crossing = (ids != 0).astype(np.int32)
        if "max_crossings" in d:
            crossing = np.stack(
                [block(h["arrivals/crossing"], nr, r, n) for r in range(n)]
            )
            if (
                np.any(crossing < 0)
                or np.any(crossing > policy.max_crossings)
                or np.any((crossing != 0) != (ids != 0))
            ):
                raise ValueError("Invalid crossing order")
        info["crossing"] = crossing
        tables: list[RayArrivals] = []
        for r in range(n):
            item = RayArrivals._table(h, shots, phase, index * n + r, count * n, r, n)
            live = item.status == 0
            if (
                np.any(live != (retained > r))
                or np.any(live != (ids[r] != 0))
                or (r and np.any(item.seconds < tables[-1].seconds))
            ):
                raise ValueError("Inconsistent discovery rank")
            tables.append(item)
        return cls(
            tuple(tables), ids, policy=policy, phase=phase["name"].asstr()[()], **info
        )


@dataclass(frozen=True)
class Illumination:
    """Geometric fold, horizontal offset, incidence and axial azimuth coverage."""

    fold: np.ndarray
    mean_offset_m: np.ndarray
    mean_incidence_deg: np.ndarray
    azimuth_fold: np.ndarray
    requested: int
    unresolved: int
    outside: int

    @property
    def sectors(self) -> np.ndarray:
        return np.count_nonzero(self.azimuth_fold, axis=-1)


def illumination(
    rays: RayArrivals, edges: Any, *, stations: Any = None, sectors: int = 6
) -> Illumination:
    """Count one point per converged pair. Grid dimensions are x then optional y.

    Bins include the final upper edge. Azimuth is modulo 180 degrees from +x.
    Vertical offsets carry no azimuth. A 2D section returns zero azimuth sectors.
    """
    dim = rays.sources.shape[1]
    edges = [np.asarray(edge, float) for edge in edges]
    if len(edges) != dim - 1 or any(
        x.ndim != 1
        or len(x) < 2
        or not np.all(np.diff(x) > 0)
        or not np.isfinite(x).all()
        for x in edges
    ):
        raise ValueError("Supply one increasing edge vector per horizontal axis")
    if not rays.reflector_material or sectors < 1:
        raise ValueError("Reflection arrivals and positive sector count required")
    select = (
        np.ones(len(rays.receivers), bool) if stations is None else np.asarray(stations)
    )
    if select.shape != (len(rays.receivers),) or select.dtype != bool:
        raise ValueError("Station selection must be a boolean vector")
    requested = int(select.sum()) * len(rays.sources)
    i, j = np.nonzero((rays.status == 0) & select[None, :])
    xyz = rays.reflection[i, j, :-1]
    offset = rays.receivers[j, :-1] - rays.sources[i, :-1]
    length = np.linalg.norm(offset, axis=1)
    fold = np.histogramdd(xyz, bins=edges)[0].astype(np.int64)

    def mean(v: Any) -> np.ndarray:
        total = np.histogramdd(xyz, bins=edges, weights=v)[0]
        return np.divide(total, fold, out=np.full_like(total, np.nan), where=fold > 0)

    if dim == 3:
        az = np.mod(np.arctan2(offset[:, 1], offset[:, 0]), np.pi)
        coords = np.column_stack((xyz, az))[length > 0]
        counts = np.histogramdd(
            coords, bins=[*edges, np.linspace(0, np.pi, sectors + 1)]
        )[0].astype(np.int64)
    else:
        counts = np.zeros((*fold.shape, 0), dtype=np.int64)
    return Illumination(
        fold,
        mean(length),
        mean(rays.incidence_deg[i, j]),
        counts,
        requested,
        requested - len(i),
        len(i) - int(fold.sum()),
    )
