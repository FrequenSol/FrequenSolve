"""Compile acquisition-owned trajectories without changing stationary acquisitions."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from frequensolve.simulation.source_motion import Motion
from frequensolve.simulation.time import _GRID_RTOL, TimeFunction, TimeIntegration
from frequensolve.units import contract_quantity, contract_value

if TYPE_CHECKING:
    from frequensolve.seismic.acquisition import Acquisition
    from frequensolve.seismic.sources import PointSource, SourceGeometry
    from frequensolve.simulation.jobs.base import BaseJob
    from frequensolve.simulation.simulation import SeismicSimulation


def source_points(acquisition: Acquisition) -> list[PointSource]:
    geometry = acquisition.source_geometry
    return (
        geometry.sources
        if geometry is not None and geometry.geometry_type == "Inline"
        else []
    )


def has_source_motion(acquisition: Acquisition) -> bool:
    return any(
        p.motion is not None or p.time_function is not None
        for p in source_points(acquisition)
    )


def has_receiver_motion(acquisition: Acquisition) -> bool:
    return any(g.motion is not None for g in acquisition.receiver_groups)


def _source_rows(
    acquisition: Acquisition,
) -> tuple[SourceGeometry, list[dict[str, Any]]]:
    if (
        acquisition.source_encoding is not None
        or acquisition.source_signature is not None
        or acquisition.boundary_loadings
        or acquisition.surveys
    ):
        raise ValueError(
            "Acquisition motion requires unencoded point sources without signatures, boundary loads or surveys"
        )
    geometry = acquisition.source_geometry
    if geometry is None:
        raise ValueError("Coherent source loads require a source geometry")
    g = geometry.to_fs()
    return geometry, [{**g.get("defaults", {}), **p} for p in g["sources"]]


def transient_sources(
    acquisition: Acquisition,
    time: TimeIntegration,
    default_source: TimeFunction,
    physics: str,
    dimension: int | None = None,
    *,
    length_units: str | None = None,
) -> list[dict[str, Any]]:
    """Describe coherent source loads; the native solver caches each path at load nodes."""
    from frequensolve.seismic.sources import _effective_source_kind

    if physics not in {"acoustic", "elastic", "poroelastic"}:
        raise ValueError(
            "Source motion requires acoustic, elastic or poroelastic physics"
        )
    source_geometry, rows = _source_rows(acquisition)
    result = []
    for i, p in enumerate(rows):
        kind = _effective_source_kind(p, source_geometry.kind)
        allowed = (
            {"pressure_monopole", "scalar", "dipole"}
            if physics == "acoustic"
            else {
                "vector",
                "scalar",
                "isotropic_moment",
                "monopole",
                "tensor",
                "gradient",
            }
        )
        if kind not in allowed or (physics == "poroelastic" and kind == "gradient"):
            raise ValueError(f"Unsupported {physics} transient moving source {kind!r}")
        motion = p.get("motion")
        if motion is None:
            from frequensolve.units import default_units, ureg

            coords = p["coordinates"]
            if isinstance(coords, dict):
                if coords.get("system", "global") != "global":
                    raise ValueError(
                        "Coherent transient source coordinates require the global system"
                    )
                x = (
                    ureg.Quantity(
                        coords["value"],
                        coords.get("units") or length_units or default_units("length"),
                    )
                    .to("m")
                    .magnitude
                )
            else:
                x = (
                    ureg.Quantity(coords, length_units or default_units("length"))
                    .to("m")
                    .magnitude
                )
            motion = Motion([time.start, time.end], ureg.Quantity([x, x], "m")).to_fs()
        if motion is not None:
            m = Motion.from_fs(motion)
            if dimension is not None and m.positions.shape[1] != dimension:
                raise ValueError("Source motion dimension must match the simulation")
            if m.directions is not None and kind not in {"dipole", "vector"}:
                raise ValueError("Source directions require a dipole or vector force")
            if (
                m.rotation_angles is not None or m.rotations is not None
            ) and kind not in {"dipole", "vector", "tensor"}:
                raise ValueError(
                    "Source rotations require a dipole, vector force or tensor"
                )
            support = p.get("support", {})
            if (
                support
                and (support.get("type") != "gaussian" or support.get("surface"))
            ) or "footprint" in p:
                raise ValueError(
                    "Source motion requires Dirac or volume Gaussian support"
                )
            if m.times[0] > time.start or m.times[-1] < time.end:
                raise ValueError("Source motion must cover the integration interval")
        result.append(
            dict(
                source_id=i + 1,
                source=p.get("time_function", default_source.to_fs()),
                **({"source_motion": motion} if motion is not None else {}),
            )
        )
    return result


def frequency_sources(
    acquisition: Acquisition, physics: str, dimension: int | None = None
) -> Acquisition:
    """Combine independent physical waveforms into one coherent frequency RHS."""
    from frequensolve.seismic import Acquisition, SourceEncoding, SourceGeometry
    from frequensolve.units import ureg

    source_geometry, rows = _source_rows(acquisition)
    motions = [Motion.from_fs(p["motion"]) for p in rows if "motion" in p]
    if dimension is None:
        coords = rows[0]["coordinates"]
        dimension = len(coords["value"] if isinstance(coords, Mapping) else coords)
    if dimension not in (2, 3):
        raise ValueError(
            "Coherent frequency sources require Cartesian 2D or 3D coordinates"
        )
    dimension = int(dimension)
    if any(m.positions.shape[1] != dimension for m in motions):
        raise ValueError("Source motion dimension must match the simulation")
    default_dt = min(
        (m.quadrature_dt for m in motions if m.quadrature_dt is not None), default=None
    )
    default_window = (
        (min(m.times[0] for m in motions), max(m.times[-1] for m in motions))
        if motions
        else None
    )
    geometry: list[dict[str, Any]] = []
    times: list[float] = []
    amplitudes: list[float] = []
    ids: list[int] = []
    for p in rows:
        p = copy.deepcopy(p)
        motion = p.pop("motion", None)
        signal = p.pop("time_function", None)
        window = p.pop("emission_window", None)
        dt = p.pop("quadrature_dt", None)
        if signal is None:
            raise ValueError(
                "Every source in a coherent frequency acquisition needs time_function"
            )
        waveform = TimeFunction.from_fs(signal)
        if motion is None:
            # Preserve the authored coordinates and native coordinate-system conversion.
            window = default_window if window is None else window
            if window is None:
                raise ValueError("Stationary frequency sources require emission_window")
            if dt is None:
                dt = default_dt
                if dt is None and waveform.wavelet is not None:
                    dt = waveform.wavelet.dt
            if dt is None:
                raise ValueError("Stationary frequency sources require quadrature_dt")
            m = Motion(
                window,
                np.zeros((2, dimension)) * ureg.m,
                quadrature_dt=dt,
            )
        else:
            m = Motion.from_fs(motion)
        a = Acquisition(
            source_geometry=SourceGeometry(
                kind=source_geometry.kind,
                domain=source_geometry.domain,
                sources=[p],
            )
        )
        compiled = m.frequency_acquisition(a, source=waveform, physics=physics)
        assert (
            compiled.source_encoding is not None
            and compiled.source_geometry is not None
        )
        q = compiled.source_encoding._to_fs_weights()
        points = compiled.source_geometry.to_fs()["sources"]
        if motion is None:
            for point in points:
                point["coordinates"] = p["coordinates"]
        offset = len(geometry)
        for j, point in enumerate(points):
            point["name"] = f"motion_{offset + j + 1:06d}"
        geometry.extend(points)
        times.extend(contract_value(q["times"], "s", "times"))
        amplitudes.extend(q["amplitudes"])
        ids.extend(offset + v for v in q["source_ids"])
    result = copy.deepcopy(acquisition)
    result.source_geometry = SourceGeometry(
        kind=source_geometry.kind,
        domain=source_geometry.domain,
        sources=geometry,
    )
    result.source_encoding = SourceEncoding(
        encoding_type="TimeQuadrature",
        name="simultaneous",
        times=times,
        amplitudes=amplitudes,
        source_ids=ids,
    )
    return result


def compile_receivers(
    acquisition: Acquisition,
    times: ArrayLike | Mapping[str, ArrayLike],
    *,
    transient: bool,
    dimension: int,
    steps: ArrayLike | Mapping[str, ArrayLike] | None = None,
    length_units: str | None = None,
) -> Acquisition:
    """Expand only moving point groups into time-major path points and orientations."""
    from frequensolve.seismic.receivers import CoordsArray, ReceiverNode
    from frequensolve.units import default_units, ureg
    from frequensolve.util.mixins import ExportContext

    result = copy.deepcopy(acquisition)
    for group in result.receiver_groups:
        m = group.motion
        if m is None:
            continue
        t = np.asarray(
            times[group.name] if isinstance(times, Mapping) else times, dtype=float
        )
        if (
            t.ndim != 1
            or not t.size
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError(
                "Receiver recording times must be a finite increasing vector"
            )
        if (
            not isinstance(group.device, ReceiverNode)
            or not isinstance(group.coordinates, CoordsArray)
            or group.sampling is not None
            or group.materials
            or group.extra.get("n_avg", 1) != 1
        ):
            raise ValueError(
                "Moving receivers require point nodes with explicit coordinates and no sparse survey or material diagnostics"
            )
        tolerance = _GRID_RTOL * max(
            abs(t[0]), abs(t[-1]), abs(m.times[0]), abs(m.times[-1])
        )
        if (
            m.positions.shape[1] != dimension
            or t[0] < m.times[0] - tolerance
            or t[-1] > m.times[-1] + tolerance
        ):
            raise ValueError(
                "Receiver motion must match the dimension and cover recording times"
            )
        if group.coordinates.system not in {None, "", "global"}:
            raise ValueError(
                "Moving receiver coordinates must use the global Cartesian system"
            )
        group.resolve_expressions(ExportContext(dimension=dimension))
        x = np.asarray(group.coordinates.coordinates, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != dimension
            or len(x) == 0
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Moving receiver coordinates must be a nonempty finite Cartesian array"
            )
        units = group.coordinates.units or length_units or default_units("length")
        x = np.asarray(ureg.Quantity(x, units).to("m").magnitude)
        offset = x - x[0]
        anchor = np.column_stack([np.interp(t, m.times, v) for v in m.positions.T])
        rotation = m.rotation_matrices(np.clip(t, m.times[0], m.times[-1]))
        path = anchor[:, None, :] + (
            offset[None, :, :]
            if rotation is None
            else np.einsum("tij,rj->tri", rotation, offset)
        )
        group.coordinates = CoordsArray(
            coordinates=path.reshape(-1, dimension), units="m"
        )
        directions: list[list[list[float]] | None] = []
        for component in group.device.components:
            if component.transfer is not None or group.device.transfer is not None:
                raise ValueError(
                    "Moving receivers do not support instrument transfer functions"
                )
            d = component.direction
            if d is None:
                directions.append(None)
                continue
            if not isinstance(d, (list, tuple, np.ndarray)):
                raise ValueError(
                    "Moving receiver directions must be explicit Cartesian vectors"
                )
            if m.directions is not None:
                v = np.column_stack([np.interp(t, m.times, v) for v in m.directions.T])
                v /= np.linalg.norm(v, axis=1)[:, None]
            elif rotation is not None:
                v = np.einsum("tij,j->ti", rotation, np.asarray(d))
            else:
                directions.append(None)
                continue
            directions.append(np.repeat(v, len(x), axis=0).tolist())
        group.motion = None
        group.extra["motion_sampling"] = dict(
            times=contract_quantity(t, "s"),
            receiver_count=len(x),
            transient=transient,
            directions=directions,
        )
        if steps is not None:
            group.extra["motion_sampling"]["steps"] = np.asarray(
                steps[group.name] if isinstance(steps, Mapping) else steps,
                dtype=np.int64,
            ).tolist()
    return result


def receiver_trace_coordinates(
    job: BaseJob, group: str, times: ArrayLike
) -> dict[str, tuple[tuple[str, str], NDArray[np.float64], dict[str, str]]]:
    """Return time-dependent metre coordinates from a job's compiled receiver catalog."""
    if not has_receiver_motion(
        cast("SeismicSimulation", job.simulation).acquisition
    ) and not job.simulation_overrides.get("Acquisition"):
        return {}
    acquisition = cast("SeismicSimulation", job.effective_simulation).acquisition
    groups = {g.name: g for g in acquisition.receiver_groups}
    if group not in groups:
        return {}
    receiver = groups[group]
    sampling = receiver.extra.get("motion_sampling")
    if sampling is None:
        return {}
    clock = np.asarray(contract_value(sampling["times"], "s", "motion_sampling.times"))
    times = np.asarray(times)
    indices = np.searchsorted(clock, times).clip(0, len(clock) - 1)
    lower = np.maximum(indices - 1, 0)
    indices = np.where(
        abs(clock[lower] - times) < abs(clock[indices] - times), lower, indices
    )
    if not np.allclose(clock[indices], times, rtol=1e-12, atol=1e-14):
        raise ValueError("Receiver trace times do not match the compiled trajectory")
    from frequensolve.seismic.receivers import CoordsArray

    if not isinstance(receiver.coordinates, CoordsArray):
        raise ValueError("Compiled receiver motion requires explicit coordinates")
    points = np.asarray(receiver.coordinates.coordinates).reshape(
        len(clock), sampling["receiver_count"], -1
    )[indices]
    axes = ("x", "z") if points.shape[-1] == 2 else ("x", "y", "z")
    return {
        axis: (("time", "receiver"), points[:, :, i], {"units": "m"})
        for i, axis in enumerate(axes)
    }


def synthesize_samples(
    frequencies: ArrayLike,
    times: ArrayLike,
    samples: Iterable[ArrayLike],
    *,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Stream time-major receiver samples into real traces using Fourier/Laplace synthesis.

    samples yields one array per frequency with leading dimension len(times).
    Default weights implement the uniform nonnegative-frequency Fourier sum
    ``df*u(0) + 2*df*sum_k Re(u(k*df))`` on a grid of spacing ``df`` that
    starts at ``df`` or at zero, with one shared Laplace damping. On a damped
    grid the zero-frequency sample is ``f = -i*sigma``; it is used with weight
    ``df`` when present and keeps the mean of the damped trace. A grid that
    starts at ``df`` treats that term as zero: exact for an undamped zero-mean
    source, while a damped reconstruction is then offset by minus the mean of
    the damped trace.
    """
    f = np.asarray(frequencies, dtype=complex)
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Receiver recording times must be a finite increasing vector")
    if (
        f.ndim != 1
        or len(f) < (2 if weights is None else 1)
        or not np.isfinite(f).all()
        or np.any(f.real < 0)
        or np.any(f.imag > 0)
    ):
        raise ValueError(
            "Synthesis needs finite nonnegative frequencies with nonpositive Laplace parts"
        )
    if weights is None:
        df = np.diff(f.real)
        if (
            not np.allclose(df, df[0])
            or df[0] <= 0
            or not (f.real[0] == 0 or np.isclose(f.real[0], df[0]))
            or not np.all(f.imag == f.imag[0])
        ):
            raise ValueError(
                "Default synthesis requires a uniform grid of spacing df starting "
                "at df (DC treated as zero) or at zero, with constant Laplace damping"
            )
        weights = np.full(len(f), 2 * df[0])
        if f.real[0] == 0:
            weights[0] = df[0]
    weights = np.asarray(weights, dtype=float)
    if weights.shape != f.shape or not np.isfinite(weights).all():
        raise ValueError("Synthesis weights must match the frequencies")
    result = None
    count = 0
    for k, a in enumerate(samples):
        if k >= len(f):
            raise ValueError("Too many frequency samples")
        a = np.asarray(a)
        if a.ndim == 0 or a.shape[0] != len(t):
            raise ValueError("Samples must have a leading recording-time dimension")
        if not np.isfinite(a).all():
            raise ValueError("Frequency receiver samples must be finite")
        if result is None:
            result = np.zeros(a.shape, dtype=float)
        if a.shape != result.shape:
            raise ValueError("Frequency sample shapes differ")
        phase = weights[k] * np.exp(2j * np.pi * f[k] * t)
        result += np.real(a * phase.reshape((-1,) + (1,) * (a.ndim - 1)))
        count += 1
    if result is None or count != len(f):
        raise ValueError("Missing frequency samples")
    return result
