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

    The record is zero-padded to at least twice its length before the
    Hilbert transform, so the envelope treats it as a finite record rather
    than one period of a periodic signal: an event cut by the end of the
    record does not wrap around to its start.

    Args:
        signal: Real-valued signal array.
        axis: Axis along which to compute the Hilbert transform.

    Returns:
        Envelope magnitude array with the same shape as ``signal``.
    """

    from scipy.fft import next_fast_len
    from scipy.signal import hilbert

    values = np.asarray(signal)
    count = values.shape[axis]
    if count == 0:
        return np.abs(values.astype(float))
    analytic = hilbert(values, N=next_fast_len(2 * count), axis=axis)
    return np.abs(np.take(analytic, np.arange(count), axis=axis))


def pick_first_arrivals(
    signal: np.ndarray,
    threshold_ratio: float = 0.2,
    *,
    axis: int = 0,
) -> np.ndarray:
    """Pick first samples whose envelope exceeds a fraction of trace peak.

    The envelope is that of the finite record (see :func:`hilbert_envelope`),
    so a strong event truncated by the end of the record does not produce
    picks near its start.
    """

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


def _dominant_period(trace: xr.DataArray, rate: float) -> float:
    """Return the period of the power-weighted mean frequency of a gather."""

    values = np.nan_to_num(np.asarray(trace_values(trace), dtype=float))
    power = np.sum(np.abs(np.fft.rfft(values, axis=0)) ** 2, axis=1)
    frequency = np.fft.rfftfreq(values.shape[0], 1.0 / rate)
    total = float(np.sum(power[1:]))
    if not total > 0:
        return values.shape[0] / rate
    return 1.0 / float(np.sum(frequency[1:] * power[1:]) / total)


def _fourier_delay(values: np.ndarray, delay: np.ndarray) -> np.ndarray:
    """Delay each column by ``delay`` samples (band-limited, zero-padded)."""

    from scipy.fft import irfft, next_fast_len, rfft

    count = values.shape[0]
    size = next_fast_len(2 * count)
    wavenumber = 2.0 * np.pi * np.arange(size // 2 + 1) / size
    spectrum = rfft(values, size, axis=0)
    spectrum *= np.exp(-1j * wavenumber[:, None] * delay[None, :])
    return irfft(spectrum, size, axis=0)[:count]


def _correlation_peaks(
    baseline: np.ndarray,
    monitor: np.ndarray,
    *,
    max_shift: int | None,
    subsample: bool,
) -> np.ndarray:
    """Return the lag, in samples, maximizing ``sum_t monitor(t + lag) baseline(t)``.

    Columns are receivers. The correlation is linear (zero-padded). With
    ``subsample`` the whole-sample peak is refined by Newton steps on the
    band-limited (Fourier) interpolation of the correlation, which is exact
    for a sampled band-limited signal; the refinement stays within one
    sample of the whole-sample peak.
    """

    from scipy.fft import irfft, next_fast_len, rfft

    count, receivers = baseline.shape
    size = next_fast_len(2 * count)
    spectrum = rfft(monitor, size, axis=0) * np.conj(rfft(baseline, size, axis=0))
    correlation = irfft(spectrum, size, axis=0)
    shifts = np.concatenate([np.arange(count), np.arange(-count + 1, 0)])
    rows = np.concatenate([np.arange(count), np.arange(size - count + 1, size)])
    keep = np.ones(shifts.shape, dtype=bool)
    if max_shift is not None:
        keep = np.abs(shifts) <= max_shift
    shifts, rows = shifts[keep], rows[keep]
    peak = shifts[np.argmax(correlation[rows], axis=0)].astype(float)
    if not subsample:
        return peak

    # r(tau) = Re sum_j w_j R_j exp(2 pi i j tau / size) / size, the
    # irfft interpolated between samples.
    wavenumber = 2.0 * np.pi * np.arange(spectrum.shape[0]) / size
    weights = np.full(spectrum.shape[0], 2.0)
    weights[0] = 1.0
    if size % 2 == 0:
        weights[-1] = 1.0
    terms = weights[:, None] * spectrum
    lag = peak.copy()
    for _ in range(8):
        phase = np.exp(1j * wavenumber[:, None] * lag[None, :])
        slope = np.real(np.sum(1j * wavenumber[:, None] * terms * phase, axis=0))
        curvature = np.real(np.sum(-(wavenumber[:, None] ** 2) * terms * phase, axis=0))
        step = np.divide(
            -slope, curvature, out=np.zeros(receivers), where=curvature < 0
        )
        lag = np.clip(lag + step, peak - 1.0, peak + 1.0)
        if np.all(np.abs(step) < 1e-9):
            break
    return lag


def compute_timelag(
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    threshold: float = 0.1,
    window_length: float | None = None,
    max_lag: float | None = None,
    T_max: float | None = None,
    Tf: float | None = None,
    subsample: bool = True,
) -> xr.DataArray:
    """Estimate receiver-by-receiver time lag in milliseconds.

    Both gathers are windowed around first arrivals picked on ``baseline``
    and cross-correlated per receiver. The lag is positive when ``monitor``
    arrives later. By default it is estimated between samples, on the
    band-limited interpolation of the cross-correlation, so gathers need not
    be read with a large ``upscale`` for smooth lags.

    Example:
        >>> lag = fs.compute_timelag(baseline, monitor)
        >>> lag = fs.compute_timelag(baseline, monitor, window_length=0.08)

    Args:
        baseline: Baseline time-domain gather with ``time`` and ``receiver``
            dimensions.
        monitor: Monitor time-domain gather aligned to ``baseline``.
        threshold: First-arrival envelope threshold relative to each trace peak.
        window_length: Window length around picked first arrivals in seconds.
            Defaults to two periods of the baseline's power-weighted mean
            frequency.
        max_lag: Optional maximum correlation lag in seconds.
        T_max: Optional final time to include.
        Tf: Deprecated alias retained for compatibility.
        subsample: Estimate lags between samples (default). ``False`` returns
            whole-sample lags.

    Returns:
        One-dimensional ``DataArray`` of receiver time lags in milliseconds.
    """

    baseline, monitor = _aligned_time_pair(baseline, monitor, T_max=T_max, Tf=Tf)
    rate = sampling_rate(baseline)
    if window_length is None:
        window_length = 2.0 * _dominant_period(baseline, rate)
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
    base_window = np.asarray(base_window, dtype=float)
    shift = _correlation_peaks(
        base_window,
        np.asarray(monitor_window, dtype=float),
        max_shift=max_shift,
        subsample=subsample,
    )
    if subsample:
        # The baseline's window cuts a delayed monitor event differently from
        # the baseline event, which biases the lag toward zero (by tens of
        # percent for windows near one period). Advance the monitor by the
        # current estimate and measure the residual until it vanishes.
        values = np.asarray(trace_values(monitor), dtype=float)
        for _ in range(50):
            aligned = _fourier_delay(values, -shift)
            aligned_window, _ = window_first_arrivals(
                baseline,
                aligned,
                rate,
                threshold_ratio=threshold,
                window_length=window_length,
            )
            residual = _correlation_peaks(
                base_window, aligned_window, max_shift=1, subsample=True
            )
            shift = shift + residual
            if np.all(np.abs(residual) < 1e-6):
                break
    lag = (shift / rate * 1000.0).astype(np.float32)

    out = xr.DataArray(
        lag, dims=("receiver",), coords=_receiver_coords(baseline), name="timelag"
    )
    out.attrs["units"] = "ms"
    out.attrs["window_length"] = float(window_length)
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
    """Compute a quick frequency/phase-velocity diagnostic transform.

    Offsets come from the gather's receiver positions (see
    :func:`frequensolve.seismic.trace_geometry.receiver_offsets`); traces on
    the negative-offset side of the source are left out. Velocities are in
    ``units`` per second, kilometres by default.

    Example:
        >>> fd = traces.fd("line", "v_z", source=1)
        >>> pv = fs.phase_velocity_transform(fd, c_min=100, c_max=700, units="m")

    Raises:
        ValueError: If the gather has no receiver positions.
    """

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
    out.coords["phase_velocity"].attrs["units"] = f"{units or 'km'}/s"
    return out
