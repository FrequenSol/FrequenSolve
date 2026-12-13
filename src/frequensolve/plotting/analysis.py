"""Numerical analysis helpers for trace arrays."""

from __future__ import annotations

import numpy as np
import xarray as xr

from frequensolve.seismic.trace_geometry import (
    as_trace_array,
    coordinate_values,
    receiver_offsets,
    require_dims,
    sampling_rate,
    select_time,
    trace_values,
)

__all__ = [
    "time_gain",
    "hilbert_envelope",
    "pick_first_arrivals",
    "window_first_arrivals",
    "compute_timelag",
    "compute_nrms",
    "phase_velocity_transform",
]


def time_gain(trace: xr.DataArray, power: float = 1.0) -> xr.DataArray:
    """Return a gather multiplied by ``max(t, 0) ** power``, keeping metadata.

    Unlike ``trace * trace["time"]``, the result keeps the trace attributes
    (source, receiver group and wavelet metadata) and coordinates; its
    ``units`` attribute becomes the gained unit (``"Pa*s"`` for ``Pa`` and
    ``power=1``) and ``time_gain`` records the power.

    Example:
        >>> gained = fs.time_gain(gather)
        >>> clip = float(np.percentile(np.abs(gained), 97))

    Args:
        trace: Gather with a ``time`` dimension, in any dimension order.
        power: Gain power ``p``; ``1`` is the linear time gain.

    Returns:
        Gained copy of ``trace``.
    """

    from frequensolve.units import Q_, unit_expression

    require_dims(trace, "time")
    if not np.isfinite(float(power)):
        raise ValueError("power must be finite")
    time = coordinate_values(trace, "time", require_numeric=True)
    weights = xr.DataArray(np.maximum(time, 0.0) ** float(power), dims="time")
    gained = (trace * weights).transpose(*trace.dims)
    gained.attrs = dict(trace.attrs)
    gained.attrs["time_gain"] = float(power)
    units = trace.attrs.get("units")
    if units is not None:
        time_units = trace.coords["time"].attrs.get("units", "s")
        try:
            gained.attrs["units"] = unit_expression(
                (Q_(1.0, str(units)) * Q_(1.0, time_units) ** float(power)).units
            )
        except Exception:
            gained.attrs.pop("units")
    return gained


def hilbert_envelope(signal: np.ndarray, axis: int = 0) -> np.ndarray:
    """Return the analytic-signal envelope along ``axis``.

    Args:
        signal: Real-valued signal array.
        axis: Axis along which to compute the Hilbert transform.

    Returns:
        Envelope magnitude array with the same shape as ``signal``.
    """

    from scipy.signal import hilbert

    return np.abs(hilbert(np.asarray(signal), axis=axis))


def pick_first_arrivals(
    signal: np.ndarray,
    threshold_ratio: float = 0.2,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Pick first samples whose envelope exceeds a fraction of trace peak."""

    values = np.asarray(signal)
    envelope = hilbert_envelope(values, axis=axis)
    if axis != 0:
        envelope = np.moveaxis(envelope, axis, 0)
    threshold = threshold_ratio * np.nanmax(envelope, axis=0)
    return np.argmax(envelope >= threshold, axis=0)


def window_first_arrivals(
    reference: xr.DataArray | np.ndarray,
    signal: xr.DataArray | np.ndarray,
    sampling_rate_hz: float,
    *,
    threshold_ratio: float = 0.2,
    window_length: float = 0.01,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Window ``signal`` around first arrivals picked from ``reference``."""

    from scipy.signal.windows import tukey

    ref = (
        trace_values(reference)
        if isinstance(reference, xr.DataArray)
        else np.asarray(reference)
    )
    values = (
        trace_values(signal) if isinstance(signal, xr.DataArray) else np.asarray(signal)
    )
    if ref.shape != values.shape:
        raise ValueError("reference and signal must have the same shape")
    if ref.ndim != 2:
        raise ValueError("first-arrival windowing expects a 2D time/receiver array")

    picks = pick_first_arrivals(ref, threshold_ratio=threshold_ratio, axis=0)
    half_width = max(int(round(window_length * sampling_rate_hz / 2.0)), 1)
    window = tukey(2 * half_width, alpha=alpha)
    out = np.zeros_like(values)

    for receiver, pick in enumerate(np.ravel(picks)):
        start = int(pick) - half_width
        stop = int(pick) + half_width
        w_start = max(0, -start)
        w_stop = len(window) - max(0, stop - values.shape[0])
        start = max(start, 0)
        stop = min(stop, values.shape[0])
        if stop > start:
            out[start:stop, receiver] = (
                values[start:stop, receiver] * window[w_start:w_stop]
            )

    return out, np.asarray(picks, dtype=int)


def _aligned_time_pair(
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    T_max: float | None = None,
    Tf: float | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    baseline = select_time(as_trace_array(baseline), T_max)
    monitor = select_time(as_trace_array(monitor), T_max)
    require_dims(baseline, "time", "receiver")
    require_dims(monitor, "time", "receiver")
    return xr.align(
        baseline.transpose("time", "receiver"),
        monitor.transpose("time", "receiver"),
        join="exact",
    )


def _receiver_coords(trace: xr.DataArray) -> dict:
    """Return the receiver labels and positions carried along ``receiver``."""

    coords = {
        name: coord
        for name, coord in trace.coords.items()
        if coord.dims == ("receiver",)
    }
    coords.setdefault("receiver", np.arange(1, trace.sizes["receiver"] + 1))
    return coords


def compute_timelag(
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    threshold: float = 0.1,
    window_length: float = 0.01,
    max_lag: float | None = None,
    T_max: float | None = None,
    Tf: float | None = None,
) -> xr.DataArray:
    """Estimate receiver-by-receiver time lag in milliseconds.

    Args:
        baseline: Baseline time-domain gather with ``time`` and ``receiver``
            dimensions.
        monitor: Monitor time-domain gather aligned to ``baseline``.
        threshold: First-arrival envelope threshold relative to each trace peak.
        window_length: Window length around picked first arrivals in seconds.
        max_lag: Optional maximum correlation lag in seconds.
        T_max: Optional final time to include.
        Tf: Deprecated alias retained for compatibility.

    Returns:
        One-dimensional ``DataArray`` of receiver time lags in milliseconds.
    """

    baseline, monitor = _aligned_time_pair(baseline, monitor, T_max=T_max, Tf=Tf)
    rate = sampling_rate(baseline)
    base_window, _ = window_first_arrivals(
        baseline,
        baseline,
        rate,
        threshold_ratio=threshold,
        window_length=window_length,
    )
    monitor_window, _ = window_first_arrivals(
        baseline,
        monitor,
        rate,
        threshold_ratio=threshold,
        window_length=window_length,
    )

    max_shift = None if max_lag is None else max(int(round(max_lag * rate)), 1)
    lag = np.zeros(baseline.sizes["receiver"], dtype=np.float32)
    n_time = base_window.shape[0]
    for i in range(baseline.sizes["receiver"]):
        corr = np.correlate(base_window[:, i], monitor_window[:, i], mode="full")
        shifts = np.arange(-n_time + 1, n_time)
        if max_shift is not None:
            keep = np.abs(shifts) <= max_shift
            corr = corr[keep]
            shifts = shifts[keep]
        lag[i] = -float(shifts[int(np.argmax(corr))]) / rate * 1000.0

    out = xr.DataArray(
        lag, dims=("receiver",), coords=_receiver_coords(baseline), name="timelag"
    )
    out.attrs["units"] = "ms"
    return out


def compute_nrms(
    reference: xr.DataArray,
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    threshold: float = 0.2,
    window_length: float = 0.01,
    T_max: float | None = None,
    Tf: float | None = None,
) -> xr.DataArray:
    """Compute normalized RMS difference around reference first arrivals."""

    reference = select_time(as_trace_array(reference), T_max)
    baseline = select_time(as_trace_array(baseline), T_max)
    monitor = select_time(as_trace_array(monitor), T_max)
    require_dims(reference, "time", "receiver")
    aligned = xr.align(
        reference.transpose("time", "receiver"),
        baseline.transpose("time", "receiver"),
        monitor.transpose("time", "receiver"),
        join="exact",
    )
    reference = aligned[0]
    baseline = aligned[1]
    monitor = aligned[2]
    rate = sampling_rate(reference)
    baseline_window, _ = window_first_arrivals(
        reference,
        baseline,
        rate,
        threshold_ratio=threshold,
        window_length=window_length,
    )
    monitor_window, _ = window_first_arrivals(
        reference,
        monitor,
        rate,
        threshold_ratio=threshold,
        window_length=window_length,
    )
    diff = baseline_window - monitor_window
    rms1 = np.sqrt(np.mean(np.square(baseline_window), axis=0))
    rms2 = np.sqrt(np.mean(np.square(monitor_window), axis=0))
    rmsd = np.sqrt(np.mean(np.square(diff), axis=0))
    denominator = (rms1 + rms2) / 2.0
    nrms = np.divide(
        100.0 * rmsd,
        denominator,
        out=np.zeros_like(rmsd, dtype=float),
        where=denominator > 0,
    )
    out = xr.DataArray(
        nrms, dims=("receiver",), coords=_receiver_coords(reference), name="nrms"
    )
    out.attrs["units"] = "%"
    return out


def phase_velocity_transform(
    trace: xr.DataArray,
    *,
    c_min: float = 0.5,
    c_max: float = 6.0,
    n_c: int = 500,
    units: str = "",
    smooth: float | None = None,
) -> xr.DataArray:
    """Compute a quick frequency/phase-velocity diagnostic transform."""

    trace = as_trace_array(trace)
    require_dims(trace, "frequency", "receiver")
    trace = trace.transpose("frequency", "receiver")

    data = trace_values(trace, complex_=True).copy()
    # Velocities are in the offset units per second; receiver positions carried
    # with units are converted to kilometres (the SDK length default) unless
    # ``units`` names another length.
    offset, _ = receiver_offsets(trace, units=units or "km")
    data[:, offset < 0] = 0.0

    frequencies = coordinate_values(trace, "frequency", require_numeric=True)
    velocities = np.linspace(c_min, c_max, n_c)

    taper = np.ones(offset.size, dtype=float)
    if offset.size > 4:
        from scipy.ndimage import gaussian_filter1d

        width = max(offset.size // 8, 1)
        taper[:] = 0.0
        taper[width : offset.size - width] = 1.0
        taper = gaussian_filter1d(taper, sigma=max(offset.size // 16, 1))

    transform = np.empty((frequencies.size, velocities.size), dtype=np.float32)
    for i, frequency in enumerate(frequencies):
        phase = np.exp(1j * 2.0 * np.pi * frequency * offset[:, None] / velocities)
        transform[i, :] = np.abs(data[i, :] @ (phase * taper[:, None]))

    if smooth is not None and smooth > 0:
        from scipy.ndimage import gaussian_filter

        transform = gaussian_filter(transform, sigma=float(smooth))

    out = xr.DataArray(
        transform,
        dims=("frequency", "phase_velocity"),
        coords={"frequency": frequencies, "phase_velocity": velocities},
        name="phase_velocity_transform",
    )
    if "frequency" in trace.coords:
        out.coords["frequency"].attrs.update(trace.coords["frequency"].attrs)
    out.coords["frequency"].attrs.setdefault("units", "Hz")
    if units:
        out.coords["phase_velocity"].attrs["units"] = f"{units}/s"
    return out
