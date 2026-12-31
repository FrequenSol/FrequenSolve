"""Low-frequency, lossless, one-dimensional pressure propagation along a well."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import xarray as xr

from frequensolve.seismic.arrivals import ArrivalTable

__all__ = ["TubeWell"]


def _vector(value: Any, name: str) -> np.ndarray:
    array = np.array(value, dtype=float, ndmin=1, copy=True)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {name} vector")
    return array


def _property(value: Any, size: int, name: str) -> np.ndarray:
    array = np.broadcast_to(np.asarray(value, dtype=float), (size,)).copy()
    if not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError(f"Expected positive finite {name} per interval")
    return array


def _termination(value: Any, impedance: Any) -> float:
    if isinstance(value, str):
        loads = {"matched": 0.0, "hard": 1.0, "pressure_release": -1.0}
        if value in loads:
            return loads[value]
    elif (
        isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(value)
        and value >= 0
    ):
        return (value - impedance) / (value + impedance)
    raise ValueError(
        "Use matched, hard, pressure_release or a nonnegative load in Pa s/m³"
    )


def _budget(limit: int, *dims: int) -> None:
    if not isinstance(limit, int) or limit < 1 or math.prod(dims) > limit:
        raise ValueError("Tube prediction exceeds max_values, split shots or stations")


class TubeWell:
    """An ordered set of nodes in metres of measured depth, increasing downhole.

    Supply scalar or per-interval sound speed, fluid density and inner radius.
    Node names select reflecting junctions, including both ends. Optional
    coordinates are Cartesian positions in metres, one per node. Tapered logs
    can be sampled into intervals without requesting echoes from every node.
    End loads apply to pressure divided by volume flow.
    """

    def __init__(
        self,
        nodes_m: Any,
        *,
        speed_m_s: Any,
        density_kg_m3: Any,
        radius_m: Any,
        names: Any = None,
        coordinates_m: Any = None,
        top: Any = "matched",
        bottom: Any = "matched",
    ) -> None:
        self.md_m = _vector(nodes_m, "measured depth")
        n = len(self.md_m) - 1
        if n < 1 or (np.diff(self.md_m) <= 0).any():
            raise ValueError("Supply two or more increasing measured depths")
        self.names = (
            tuple(names) if names is not None else tuple(map(str, range(n + 1)))
        )
        if (
            len(self.names) != n + 1
            or not all(
                isinstance(x, str) and x.strip() and "/" not in x for x in self.names
            )
            or len(set(self.names)) != n + 1
        ):
            raise ValueError("Supply a unique name per well node")
        self._index = {name: i for i, name in enumerate(self.names)}
        self.coordinates_m = None
        if coordinates_m is not None:
            xyz = np.array(coordinates_m, float, copy=True)
            if xyz.shape not in ((n + 1, 2), (n + 1, 3)) or not np.isfinite(xyz).all():
                raise ValueError("Expected 2D or 3D coordinates per node")
            distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            if (distance > np.diff(self.md_m) + 1e-5).any():
                raise ValueError("Well chords cannot exceed measured lengths")
            self.coordinates_m = xyz
            xyz.setflags(write=False)
        self.speed_m_s = _property(speed_m_s, n, "tube speed")
        density = _property(density_kg_m3, n, "fluid density")
        radius = _property(radius_m, n, "radius")
        self.impedance = density * self.speed_m_s / (np.pi * radius**2)
        z = self.impedance
        self._clock = np.r_[0.0, np.cumsum(np.diff(self.md_m) / self.speed_m_s)]
        if (
            not np.isfinite(z).all()
            or (z <= 0).any()
            or not np.isfinite(self._clock).all()
        ):
            raise ValueError("Invalid derived impedance or traveltime")
        self._ends = (_termination(top, z[0]), _termination(bottom, z[-1]))
        # Positive incidence travels toward increasing MD. Cache log transmission
        # prefixes separately for each direction to avoid products over long logs.
        self._jump = (z[1:] - z[:-1]) / (z[1:] + z[:-1])
        self._down = np.r_[0.0, np.cumsum(np.log(2 * z[1:] / (z[:-1] + z[1:])))]
        self._up = np.r_[0.0, np.cumsum(np.log(2 * z[:-1] / (z[:-1] + z[1:])))]
        for a in (self.speed_m_s, z, self.md_m):
            a.setflags(write=False)

    @classmethod
    def compliant(
        cls,
        nodes_m: Any,
        *,
        fluid_bulk_pa: Any,
        wall_compliance_pa_inv: Any,
        density_kg_m3: Any,
        **kwargs: Any,
    ) -> TubeWell:
        """Compute low-frequency tube speed. Use 1/shear_modulus for an open elastic well."""
        n = len(_vector(nodes_m, "measured depth")) - 1
        bulk = _property(fluid_bulk_pa, n, "fluid bulk modulus")
        density = _property(density_kg_m3, n, "fluid density")
        compliance = np.broadcast_to(np.asarray(wall_compliance_pa_inv, float), (n,))
        if not np.isfinite(compliance).all() or (compliance < 0).any():
            raise ValueError("Expected nonnegative finite wall compliance")
        speed = 1 / np.sqrt(density * (1 / bulk + compliance))
        return cls(nodes_m, speed_m_s=speed, density_kg_m3=density, **kwargs)

    def _check(self, md: Any) -> np.ndarray:
        md = np.asarray(md, float)
        if (
            not np.isfinite(md).all()
            or (md < self.md_m[0]).any()
            or (md > self.md_m[-1]).any()
        ):
            raise ValueError("Station outside measured well")
        return md

    def _time(self, md: Any) -> np.ndarray:
        return np.interp(self._check(md), self.md_m, self._clock)

    def traveltime(self, start_m: Any, end_m: Any) -> np.ndarray:
        """One-way time in seconds, using NumPy broadcasting."""
        return np.abs(self._time(end_m) - self._time(start_m))

    def position(self, md_m: Any) -> np.ndarray:
        """Interpolate Cartesian station locations on the supplied trajectory."""
        if self.coordinates_m is None:
            raise ValueError("No trajectory supplied")
        md = self._check(md_m)
        return np.stack(
            [np.interp(md, self.md_m, x) for x in self.coordinates_m.T], axis=-1
        )

    def _transmission(self, a: Any, b: Any, *, receiver: bool = False) -> np.ndarray:
        # Include the pressure-continuous far side at an interior receiver
        # exactly on a jump. Exclude the reflector itself for incident legs.
        def index(x: Any, side: Literal["left", "right"]) -> np.ndarray:
            return np.searchsorted(self.md_m[1:-1], x, side=side)

        down = (
            self._down[index(b, "right" if receiver else "left")]
            - self._down[index(a, "right")]
        )
        up = (
            self._up[index(a, "left")]
            - self._up[index(b, "left" if receiver else "right")]
        )
        return np.exp(np.where(a < b, down, np.where(a > b, up, 0.0)))

    def predict(
        self,
        source_m: Any,
        receivers_m: Any,
        *,
        echoes: Mapping[str, tuple[str, ...]] | None = None,
        max_values: int = 10_000_000,
    ) -> xr.Dataset:
        """Direct and explicitly ordered reflected paths from one or more tube sources.

        Results use dimensions shot, phase and receiver. The pressure factor is
        relative to the outgoing pulse. It excludes loss, source response and
        geometric spreading. Impossible reflection paths have NaN times.
        A matched junction has a zero echo factor even for a valid path.
        """
        sources = self._check(_vector(source_m, "source"))
        stations = self._check(_vector(receivers_m, "receiver"))
        paths: dict[str, tuple[int, ...]] = {"direct": ()}
        if echoes is not None:
            for name, events in echoes.items():
                if (
                    not isinstance(name, str)
                    or not name.strip()
                    or name == "direct"
                    or not isinstance(events, (list, tuple))
                    or not 1 <= len(events) <= 64
                    or any(x not in self._index for x in events)
                ):
                    raise ValueError("Expected named echoes with 1–64 known junctions")
                indices = tuple(self._index[x] for x in events)
                if len(indices) > 1 and (np.diff(indices) == 0).any():
                    raise ValueError("Consecutive reflections need distinct junctions")
                paths[name] = indices
        shape = (len(sources), len(paths), len(stations))
        _budget(max_values, *shape)
        # Cache the clock at every requested turning point, including revisits.
        turns = max(map(len, paths.values()))
        if turns:
            _budget(max_values, shape[0], shape[1], turns)
            times = np.full((shape[0], shape[1], turns), np.nan)
            depths = np.full((shape[1], turns), np.nan)
        time = np.full(shape, np.nan)
        weight = np.full(shape, np.nan)
        direction = np.zeros(shape, dtype=np.int8)
        source = sources[:, None]
        z = stations[None, :]
        clock = self._time(z)
        start = self._time(source)
        for k, chain in enumerate(paths.values()):
            a, ta = source, start
            elapsed = np.zeros_like(source)
            factor = np.ones_like(source)
            incoming = np.zeros_like(source)
            valid = np.ones_like(source, dtype=bool)
            for slot, node in enumerate(chain):
                b = self.md_m[node]
                sign = np.sign(b - a)
                valid = valid & (sign != 0) & (sign * incoming <= 0)
                if node == 0:
                    reflection = self._ends[0]
                elif node == len(self.md_m) - 1:
                    reflection = self._ends[1]
                else:
                    reflection = sign * self._jump[node - 1]
                factor = factor * self._transmission(a, b) * reflection
                elapsed = elapsed + np.abs(self._clock[node] - ta)
                times[:, k, slot] = np.where(valid, elapsed, np.nan).ravel()
                depths[k, slot] = b
                a, ta, incoming = b, self._clock[node], sign
            outgoing = np.sign(z - a)
            valid = valid & ((outgoing * incoming < 0) if chain else True)
            time[:, k] = np.where(valid, elapsed + np.abs(clock - ta), np.nan)
            direction[:, k] = np.where(valid, outgoing, 0)
            weight[:, k] = np.where(
                valid, factor * self._transmission(a, z, receiver=True), np.nan
            )
        dims = ("shot", "phase", "receiver")
        table = xr.Dataset(
            {
                "seconds": (dims, time),
                "pressure_factor": (dims, weight),
                "direction": (dims, direction),
            },
            coords={
                "phase": list(paths),
                "source_m": ("shot", sources),
                "receiver_m": ("receiver", stations),
                "reflections": (
                    "phase",
                    [
                        "/".join(self.names[i] for i in chain)
                        for chain in paths.values()
                    ],
                ),
            },
            attrs={
                "direction_convention": "+1 increasing measured depth, -1 decreasing, 0 coincident or unresolved"
            },
        )

        if turns:
            table["event_seconds"] = (("shot", "phase", "event"), times)
            table["event_m"] = (("phase", "event"), depths)
        return table

    def generate(
        self,
        body: ArrivalTable,
        depths_m: Any,
        receivers_m: Any,
        *,
        max_values: int = 10_000_000,
    ) -> xr.Dataset:
        """Convert each incident ray or Eikonal time at a well node to two outgoing branches.

        Body receiver order must match the intersection depths. If a trajectory
        is supplied, Cartesian positions must also match. No excitation amplitude
        is inferred. Failed incident times propagate as NaN.
        """
        depths = self._check(_vector(depths_m, "conversion depth"))
        stations = self._check(_vector(receivers_m, "receiver"))
        if not isinstance(body, ArrivalTable) or len(depths) != len(body.receivers):
            raise ValueError("Expected one incident station per conversion depth")
        if self.coordinates_m is not None and (
            self.coordinates_m.shape[1] != body.receivers.shape[1]
            or not np.allclose(self.position(depths), body.receivers, atol=1e-5, rtol=0)
        ):
            raise ValueError("Body stations do not match well intersections")
        _budget(max_values, len(body.sources), len(depths), len(stations))
        delays = self.traveltime(depths[:, None], stations[None, :])
        dims = ("shot", "conversion", "receiver")
        return xr.Dataset(
            {
                "seconds": (dims, body.seconds[:, :, None] + delays),
                "body_seconds": (dims[:2], body.seconds),
                "body_status": (dims[:2], body.status),
                "direction": (
                    dims[1:],
                    np.sign(stations[None, :] - depths[:, None]).astype(np.int8),
                ),
            },
            coords={
                "shot": body.source_ids,
                "conversion_m": ("conversion", depths),
                "group_id": ("conversion", body.group_ids),
                "point_id": ("conversion", body.point_ids),
                "receiver_m": ("receiver", stations),
            },
        )
