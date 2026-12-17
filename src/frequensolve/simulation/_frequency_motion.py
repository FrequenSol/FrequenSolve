"""Compile a moving physical source into one frequency-dependent encoded RHS."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from frequensolve.units import _magnitude_in

if TYPE_CHECKING:
    from frequensolve.seismic.acquisition import Acquisition
    from frequensolve.simulation.source_motion import SourceMotion
    from frequensolve.simulation.time import TimeFunction


def bare_template_angles(acquisition: Acquisition) -> list[tuple[str, str, Any]]:
    """Return ``(name, "angle", value)`` for the moving source's bare angles.

    :func:`frequency_acquisition` serializes the source's mechanism when
    called, so its bare angles are read in the default angle then.
    """
    from frequensolve.seismic.sources import _bare_mechanism_angles

    geometry = getattr(acquisition, "source_geometry", None)
    if geometry is None or geometry.geometry_type != "Inline":
        return []
    mechanisms = [
        ("source_geometry.defaults.mechanism", geometry.defaults.get("mechanism"))
    ]
    if geometry.point_count:
        point = geometry.point(0)
        mechanisms.append(("source_geometry.sources[0].mechanism", point.mechanism))
    return [
        (name, "angle", value)
        for path, mechanism in mechanisms
        for name, _, value in _bare_mechanism_angles(path, mechanism, None)
    ]


def frequency_acquisition(
    motion: SourceMotion,
    acquisition: Acquisition,
    *,
    source: TimeFunction,
    frequencies: Any,
    dt: float | None,
    physics: str,
) -> Acquisition:
    """Integrate q(t) exp(-2πift) against source positions on a finite path."""
    from frequensolve.seismic.acquisition import Acquisition
    from frequensolve.seismic.sources import (
        SourceEncoding,
        SourceGeometry,
        _effective_source_kind,
    )
    from frequensolve.simulation.time import TimeFunction

    if not isinstance(acquisition, Acquisition) or not isinstance(source, TimeFunction):
        raise TypeError("Expected Acquisition and TimeFunction")
    if (
        acquisition.source_encoding is not None
        or acquisition.source_signature is not None
        or acquisition.boundary_loadings
        or acquisition.surveys
    ):
        raise ValueError(
            "Motion requires unencoded sources without signatures, boundary loads or surveys"
        )
    geometry = acquisition.source_geometry
    if (
        geometry is None
        or geometry.geometry_type != "Inline"
        or geometry.point_count != 1
    ):
        raise ValueError("Motion requires one Inline physical source")
    catalog = geometry.to_fs()
    template = {**catalog.get("defaults", {}), **catalog["sources"][0]}
    kind = _effective_source_kind(template, catalog["kind"])
    kinds = {
        "acoustic": {
            "pressure_monopole",
            "scalar",
            "volume_injection",
            "isotropic_moment",
            "monopole",
            "dipole",
            "vector",
        },
        "elastic": {
            "vector",
            "scalar",
            "isotropic_moment",
            "monopole",
            "tensor",
            "gradient",
        },
        "poroelastic": {"vector", "scalar", "isotropic_moment", "monopole", "tensor"},
    }
    if physics not in kinds or kind not in kinds[physics]:
        raise ValueError(f"Unsupported {physics} moving source kind {kind!r}")
    if motion.directions is not None and kind not in {"vector", "dipole"}:
        raise ValueError("Moving directions require a dipole or vector force")
    rotating = motion.rotations is not None or motion.rotation_angles is not None
    if rotating and kind not in {"vector", "dipole", "tensor"}:
        raise ValueError("Rotations require a dipole, vector force or moment tensor")
    if (rotating or motion.directions is not None) and any(
        k in template for k in ("rotation", "orientation")
    ):
        raise ValueError("Specify orientation on SourceMotion, not also on the source")
    support = template.get("support", {})
    if "footprint" in template or (
        support and (support.get("type") != "gaussian" or support.get("surface"))
    ):
        raise ValueError("Motion requires a point or volume Gaussian source")
    f = (
        None
        if frequencies is None
        else np.asarray(
            _magnitude_in(frequencies, "Hz", "frequencies"), dtype=np.complex128
        )
    )
    if f is not None and (
        f.ndim != 1
        or not f.size
        or not np.isfinite(f).all()
        or np.any(f.real < 0)
        or np.any(f.imag > 0)
        or np.unique(f.real).size != f.size
    ):
        raise ValueError(
            "Frequencies need unique nonnegative real parts and nonpositive Laplace parts"
        )
    if dt is None or isinstance(dt, (bool, np.bool_)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            "Motion quadrature dt must be finite and positive seconds; set SourceMotion(quadrature_dt=...)"
        )

    breaks = motion.times
    nodes = np.array([-1, 1]) / np.sqrt(3)
    gauss_weights: NDArray[np.float64] = np.ones(2)
    if source.kind == "sampled":
        w = source.wavelet
        assert w is not None
        knots = source.delay + w.t0 + w.dt * np.arange(len(w.samples))
        breaks = np.union1d(breaks, knots[(knots > breaks[0]) & (knots < breaks[-1])])
        # Three Gauss nodes integrate each quintic spline segment at zero frequency.
        nodes = np.array([-1, 0, 1]) * np.sqrt(3 / 5)
        gauss_weights = np.array([5, 8, 5]) / 9
    elif source.kind == "step" and breaks[0] < source.delay < breaks[-1]:
        breaks = np.union1d(breaks, source.delay)
    # Equal sample/quadrature intervals must not split because of clock roundoff.
    roundoff = (
        8 * np.finfo(float).eps * np.maximum(np.abs(breaks[:-1]), np.abs(breaks[1:]))
    )
    counts = np.maximum(1, np.ceil((np.diff(breaks) - roundoff) / dt))
    if np.sum(counts) > np.iinfo(np.int32).max // nodes.size:
        raise ValueError("Motion quadrature exceeds the source catalog index range")
    edges = np.concatenate(
        [
            np.linspace(a, b, int(n) + 1)[:-1]
            for a, b, n in zip(breaks[:-1], breaks[1:], counts)
        ]
        + [breaks[-1:]]
    )
    half = np.diff(edges) / 2
    times = ((edges[:-1] + half)[:, None] + half[:, None] * nodes).ravel()
    amplitudes = (half[:, None] * gauss_weights).ravel() * source.evaluate(times)
    if not np.isfinite(amplitudes).all():
        raise ValueError("Source quadrature must be finite")
    active = amplitudes != 0
    times, amplitudes = times[active], amplitudes[active]
    if not times.size:
        raise ValueError("Source is zero throughout the motion interval")
    positions = np.column_stack(
        [np.interp(times, motion.times, axis) for axis in motion.positions.T]
    )
    orientations = None
    rotations = motion.rotation_matrices(times)
    if motion.directions is not None:
        orientations = np.column_stack(
            [np.interp(times, motion.times, axis) for axis in motion.directions.T]
        )
        orientations /= np.linalg.norm(orientations, axis=1)[:, None]
    # A revisited location with a different mechanism is a different physical load.
    key = positions
    if orientations is not None:
        key = np.column_stack((key, orientations))
    if rotations is not None:
        key = np.column_stack((key, rotations.reshape(len(times), -1)))
    _, selected, inverse = np.unique(
        key, axis=0, return_index=True, return_inverse=True
    )
    positions = positions[selected]
    encoding = SourceEncoding(
        encoding_type="TimeQuadrature",
        name=template.get("name", "moving_source"),
        times=times.tolist(),
        amplitudes=amplitudes.tolist(),
        source_ids=(inverse + 1).tolist(),
    )
    if f is not None:
        weights = np.zeros((f.size, 1, len(positions)), dtype=np.complex64)
        # Bound temporary complex128 phase storage; retain only backend-native FP32 weights.
        batch = max(1, 32 * 1024**2 // (16 * len(times)))
        for start in range(0, len(f), batch):
            stop = min(start + batch, len(f))
            phase = np.exp(-2j * np.pi * f[start:stop, None] * times) * amplitudes
            if not np.isfinite(phase).all():
                raise ValueError(
                    "Motion spectrum overflowed; check times and Laplace damping"
                )
            if len(positions) == len(times):
                weights[start:stop, 0, inverse] = phase
            else:
                for row, values in zip(weights[start:stop, 0], phase):
                    # Accumulate repeats in double precision before storing the encoded row.
                    row[:] = np.bincount(
                        inverse, weights=values.real, minlength=len(positions)
                    ) + 1j * np.bincount(
                        inverse, weights=values.imag, minlength=len(positions)
                    )
            if not np.isfinite(weights[start:stop]).all():
                raise ValueError("Motion spectrum exceeds the encoding precision range")
        encoding = SourceEncoding.frequency_dense(
            weights, f.real, names=[template.get("name", "moving_source")]
        )
    rows = []
    for i, position in enumerate(positions):
        point = copy.deepcopy(template)
        point.update(
            name=f"motion_{i + 1:06d}",
            coordinates={"value": position.tolist(), "units": "m"},
        )
        if orientations is not None:
            point["orientation"] = orientations[selected[i]].tolist()
        if rotations is not None:
            point["rotation"] = rotations[selected[i]].tolist()
        rows.append(point)
    result = copy.deepcopy(acquisition)
    result.source_geometry = SourceGeometry(
        kind=geometry.kind,
        domain=geometry.domain,
        sources=rows,
    )
    result.source_encoding = encoding
    return result
