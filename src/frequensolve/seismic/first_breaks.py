"""First-break QC and frozen objective windows for unencoded physical data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrivals import ArrivalTable

__all__ = [
    "guided_picks",
    "PickQC",
    "tapered_gate",
    "receiver_windows",
    "export_windows",
]


@dataclass(frozen=True)
class PickQC:
    observed_s: np.ndarray
    residual_s: np.ndarray
    snr: np.ndarray
    uncertainty_s: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.observed_s)


def guided_picks(
    traces: Any,
    clock_s: Any,
    prediction: ArrivalTable,
    *,
    trigger_delay_s: float = 0.0,
    before_s: float = 0.02,
    after_s: float = 0.06,
    fraction: float = 0.15,
    min_snr: float = 5.0,
    consecutive: int = 3,
    block_size: int = 512,
) -> PickQC:
    """First sustained absolute-amplitude crossing, with a robust pre-gate noise floor.

    Supply (source, receiver, time) in catalog order after geometry alignment.
    The reference delay maps the chosen onset convention to propagation time.
    Uncertainty is a local slope/noise estimate with a sample-interval floor.
    """
    clock = np.asarray(clock_s, float)
    shape = prediction.seconds.shape
    data = np.asarray(traces)
    if (
        data.shape != (*shape, clock.size)
        or np.iscomplexobj(data)
        or clock.ndim != 1
        or len(clock) < 8
        or not np.isfinite(clock).all()
        or not np.all(np.diff(clock) > 0)
    ):
        raise ValueError("Expected real shot by station traces and an increasing clock")
    if (
        not 0 < fraction < 1
        or min_snr <= 0
        or min(before_s, after_s) <= 0
        or not np.isfinite([trigger_delay_s, before_s, after_s, min_snr]).all()
        or not 1 <= consecutive <= len(clock)
        or block_size < 1
    ):
        raise ValueError("Invalid search controls")
    centers = prediction.seconds.ravel() + trigger_delay_s
    picked = np.full_like(centers, np.nan)
    snr = picked.copy()
    error = picked.copy()
    dt = np.median(np.diff(clock))
    for start in range(0, centers.size, block_size):
        stop = min(start + block_size, centers.size)
        index = np.arange(start, stop)
        y = data[np.unravel_index(index, shape)].astype(float)
        left = np.searchsorted(clock, centers[index] - before_s)
        right = np.searchsorted(clock, centers[index] + after_s, side="right")
        usable = (
            (left >= 6) & (right - left >= consecutive) & np.isfinite(y).all(axis=1)
        )
        if not usable.any():
            continue
        index = index[usable]
        y = y[usable]
        left, right = left[usable], right[usable]
        # Limit the baseline to the last 64 samples before the gate.
        k = min(int(left.min()), 64)
        pre = np.take_along_axis(y, left[:, None] - np.arange(1, k + 1), axis=1)
        base = np.median(pre, axis=1)
        noise = 1.4826 * np.median(abs(pre - base[:, None]), axis=1)
        amplitude = abs(y - base[:, None])
        grid = np.arange(clock.size)
        gate = (grid >= left[:, None]) & (grid < right[:, None])
        peak = np.max(amplitude, where=gate, initial=0.0, axis=1)
        snr[index] = peak / np.maximum(
            noise, np.maximum(peak, 1.0) * np.finfo(float).eps
        )
        level = np.maximum(noise * min_snr, peak * fraction)
        over = gate & (amplitude >= level[:, None])
        windows = np.lib.stride_tricks.sliding_window_view(over, consecutive, axis=1)
        hits = np.all(windows, axis=-1)
        first = hits.argmax(axis=1)
        live = (
            np.any(hits, axis=1) & (peak > 0) & (snr[index] >= min_snr) & (first > left)
        )
        rows = np.flatnonzero(live)
        j = first[live]
        lo = amplitude[rows, j - 1]
        slope = amplitude[rows, j] - lo
        width = clock[j] - clock[j - 1]
        t = clock[j - 1] + width * (level[live] - lo) / slope - trigger_delay_s
        picked[index[live]] = np.where(t >= 0, t, np.nan)
        error[index[live]] = np.maximum(dt, noise[live] * width / slope)
    observed = picked.reshape(shape)
    return PickQC(
        observed,
        observed - prediction.seconds,
        snr.reshape(shape),
        error.reshape(shape),
    )


def receiver_windows(
    times_s: Any,
    *,
    before_s: float,
    after_s: float,
    taper_s: float = 0.0,
    delay_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Make one TransientJob window for a complete global receiver axis."""
    times = np.asarray(times_s, float)
    if (
        times.ndim != 2
        or not times.size
        or not np.isfinite(times).all()
        or (times < 0).any()
        or not np.isfinite([delay_s, before_s, after_s, taper_s]).all()
        or min(before_s, after_s, taper_s) < 0
        or before_s + after_s <= 0
        or 2 * taper_s > before_s + after_s
    ):
        raise ValueError("Need complete nonnegative times and valid taper widths")
    return [
        {
            "start": (times + delay_s - before_s).tolist(),
            "end": (times + delay_s + after_s).tolist(),
            "receiver_ids": list(range(1, times.shape[1] + 1)),
            "taper": float(taper_s),
        }
    ]


def tapered_gate(clock_s: Any, window: Any) -> np.ndarray:
    """Cosine shoulders on the same shot-specific bounds, for trace QC."""
    clock = np.asarray(clock_s, float)
    start = np.asarray(window["start"], float)[..., None]
    end = np.asarray(window["end"], float)[..., None]
    distance = np.minimum(clock - start, end - clock)
    if not window["taper"]:
        return (distance >= 0).astype(float)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(distance / window["taper"], 0.0, 1.0))


def export_windows(
    prediction: ArrivalTable,
    acquisition: ArrivalTable,
    path: Any,
    *,
    before_s: float,
    after_s: float,
    taper_s: float = 0.0,
    delay_s: float = 0.0,
    coefficients: Any = (0, 0, 0, 0, 1),
) -> Any:
    """Check physical ordering against the complete unencoded acquisition.

    The spectral polynomial is two-sided. It is distinct from a transient gate.
    Pass the full catalog with one source per field and point receivers only.
    """
    from frequensolve.imaging.windows import write_receiver_window

    groups = acquisition.group_ids
    if (
        not np.array_equal(
            acquisition.source_ids, np.arange(1, len(acquisition.sources) + 1)
        )
        or np.any(groups <= 0)
        or np.any(np.diff(groups) < 0)
        or not np.array_equal(np.unique(groups), np.arange(1, groups.max() + 1))
    ):
        raise ValueError("Expected a complete acquisition in field and group order")
    for group in np.unique(groups):
        ids = acquisition.point_ids[groups == group]
        if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
            raise ValueError("Expected ordered point receivers")
    times = acquisition.align(prediction)
    windows = receiver_windows(
        times, before_s=before_s, after_s=after_s, taper_s=taper_s, delay_s=delay_s
    )
    dataset = write_receiver_window(
        path, (times + delay_s).T, coefficients=coefficients
    )
    return windows, dataset
