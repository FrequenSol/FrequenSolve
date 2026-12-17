"""First-arrival picks and receiver time lags on finite records."""

import numpy as np
import pytest
import xarray as xr

from frequensolve.plotting.analysis import compute_timelag, pick_first_arrivals


def ricker(t, f=10.0):
    arg = (np.pi * f * t) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def gather(arrivals, *, dt=0.004, end=1.2):
    time = np.arange(0.0, end, dt)
    data = np.column_stack([ricker(time - arrival) for arrival in arrivals])
    return xr.DataArray(
        data,
        dims=("time", "receiver"),
        coords={
            "time": ("time", time, {"units": "s"}),
            "receiver": np.arange(1, len(arrivals) + 1),
        },
    )


def test_event_cut_by_the_record_end_does_not_pick_near_the_start():
    # A weak first arrival, then a strong event cut by the end of the record.
    time = np.arange(0.0, 1.2, 0.004)
    trace = 0.3 * ricker(time - 0.4) + 3.0 * ricker(time - 1.19)
    pick = pick_first_arrivals(trace[:, None], threshold_ratio=0.05)[0]
    assert time[pick] == pytest.approx(0.4, abs=0.08)
    assert time[pick] > 0.25


def test_timelag_resolves_subsample_delays_without_upscaling():
    delays = np.array([0.0, 0.0007, 0.0013, 0.0021, 0.0032, -0.0018])
    baseline = gather(np.full(delays.size, 0.3))
    monitor = gather(0.3 + delays)
    lag = compute_timelag(baseline, monitor)
    np.testing.assert_allclose(lag.values, 1e3 * delays, atol=0.02)
    assert lag.attrs["units"] == "ms"
    # Two periods of the ~11 Hz mean frequency, not the old 10 ms window.
    assert 0.12 < lag.attrs["window_length"] < 0.25


def test_whole_sample_lags_remain_available():
    baseline = gather([0.3, 0.3])
    monitor = gather([0.3 + 0.004, 0.3 + 0.0052])
    lag = compute_timelag(baseline, monitor, window_length=0.12, subsample=False)
    np.testing.assert_allclose(lag.values, [4.0, 4.0])
    exact = compute_timelag(baseline, baseline.shift(time=2, fill_value=0.0))
    np.testing.assert_allclose(exact.values, 8.0, atol=1e-6)
