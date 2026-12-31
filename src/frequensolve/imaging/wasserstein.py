"""Reference trace-by-trace squared Wasserstein objective for real time samples.

Transient FWI evaluates this objective natively in Sauce
(:meth:`frequensolve.imaging.Misfit.wasserstein`). :class:`TraceWasserstein`
evaluates the same softplus transport cost and its trace covector in NumPy,
for checks and plots of individual traces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from frequensolve.seismic.trace_conversion import _axis

__all__ = ["TraceWasserstein"]


@dataclass(frozen=True)
class TraceWasserstein:
    """Squared 1D transport with a fixed observed amplitude scale.

    ``density="softplus"`` (the default) matches the native transient
    comparison of :meth:`Misfit.wasserstein`: each pair is scaled by the
    observed RMS and mapped to positive mass with a softplus.
    The signed-energy density transports positive and negative squared
    pressure separately and weights their costs by observed energy.
    A completely zero observed trace contributes zero for either density.
    """

    density: Literal["softplus", "signed_energy"] = "softplus"

    def __post_init__(self) -> None:
        if self.density not in {"softplus", "signed_energy"}:
            raise ValueError("Unsupported Wasserstein density")

    def value_and_gradient(
        self, predicted: np.ndarray, observed: np.ndarray, *, times: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Sum squared transport times in seconds squared along the last axis.

        Bare clocks use seconds. Labelled time coordinates are converted to seconds.
        """
        if np.iscomplexobj(predicted) or np.iscomplexobj(observed):
            raise ValueError("Wasserstein requires real time samples")
        simulated = np.asarray(predicted, dtype=np.float64)
        data = np.asarray(observed, dtype=np.float64)
        clock = _axis(times, "time")
        if simulated.ndim == 0 or simulated.shape != data.shape:
            raise ValueError("Predicted and observed traces must have the same shape")
        if clock.ndim != 1 or clock.size < 2 or simulated.shape[-1] != clock.size:
            raise ValueError(
                "The time axis must match the traces and contain at least two samples"
            )
        if (
            not np.all(np.isfinite(clock))
            or not np.all(np.isfinite(simulated))
            or not np.all(np.isfinite(data))
        ):
            raise ValueError("Wasserstein requires finite traces and sample times")
        intervals = np.diff(clock)
        if np.any(intervals <= 0) or not np.all(np.isfinite(intervals)):
            raise ValueError("Sample times must be strictly increasing")
        widths = np.concatenate(
            (intervals[:1], (intervals[:-1] + intervals[1:]) / 2, intervals[-1:])
        )
        clock = clock - clock[0]
        dual = np.zeros(simulated.shape, dtype=np.float64)
        value = 0.0
        for index in np.ndindex(simulated.shape[:-1]):
            observed_trace = data[index]
            amplitude = float(np.max(np.abs(observed_trace)))
            if amplitude == 0:
                continue
            scale = amplitude * max(
                float(np.sqrt(np.mean((observed_trace / amplitude) ** 2))),
                1.0 / np.sqrt(clock.size),
            )
            simulated_scaled = simulated[index] / scale
            observed_scaled = observed_trace / scale
            if self.density == "signed_energy":
                observed_energy = np.dot(observed_scaled**2, widths)
                for polarity in (-1, 1):
                    observation = np.maximum(polarity * observed_scaled, 0.0) ** 2
                    weight = np.dot(observation, widths) / observed_energy
                    if weight == 0:
                        continue
                    positive = np.maximum(polarity * simulated_scaled, 0.0)
                    trace_value, density_dual = _density_transport(
                        clock,
                        widths,
                        positive**2,
                        observation,
                    )
                    value += weight * trace_value
                    dual[index] += (
                        (2 * polarity * weight / scale) * positive * density_dual
                    )
            else:
                trace_value, density_dual = _density_transport(
                    clock,
                    widths,
                    np.logaddexp(0.0, simulated_scaled),
                    np.logaddexp(0.0, observed_scaled),
                )
                value += trace_value
                dual[index] = (
                    density_dual * np.exp(-np.logaddexp(0.0, -simulated_scaled)) / scale
                )
        return float(value), dual


def _density_transport(
    clock: np.ndarray,
    widths: np.ndarray,
    predicted: np.ndarray,
    observed: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Normalize sampled mass and apply the normalization transpose."""
    rho = widths * (predicted + 1e-12)
    reference = widths * (observed + 1e-12)
    mass = np.sum(rho)
    if not np.isfinite(mass):
        raise ValueError("Predicted trace exceeds the supported amplitude range")
    rho /= mass
    reference /= np.sum(reference)
    value, dual = _transport(clock, rho, reference)
    return value, (dual - np.dot(dual, rho)) * (widths / mass)


def _transport(
    times: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, np.ndarray]:
    """Integrate the sorted quantile pairing and its mass subgradient."""
    a_end, b_end = np.minimum(np.cumsum(a), 1.0), np.minimum(np.cumsum(b), 1.0)
    a_end[-1] = b_end[-1] = 1.0
    boundary_dual = np.zeros(times.size - 1)
    previous = 0.0
    value = 0.0
    i = j = 0
    while i < times.size and j < times.size:
        source_end, target_end = a_end[i], b_end[j]
        end = min(source_end, target_end)
        value += (end - previous) * (times[i] - times[j]) ** 2
        previous = end
        if source_end <= target_end:
            if i < boundary_dual.size:
                target = times[j]
                if source_end == target_end and j < boundary_dual.size:
                    target = (target + times[j + 1]) / 2
                boundary_dual[i] = (times[i] - times[i + 1]) * (
                    times[i] + times[i + 1] - 2 * target
                )
            i += 1
        if target_end <= source_end:
            j += 1
    return float(value), np.append(np.cumsum(boundary_dual[::-1])[::-1], 0.0)
