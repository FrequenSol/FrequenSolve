"""Gather display: receiver-position axes, time units, gain and shared clips."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.plotting.analysis import compute_timelag, time_gain
from frequensolve.plotting.traces import diff_gathers, plot_gather
from frequensolve.units import ureg as u


def _gather(n_time=101, n_receiver=6, scale=1.0):
    time = np.linspace(-0.1, 0.9, n_time)
    data = np.zeros((n_time, n_receiver))
    for i in range(n_receiver):
        data[:, i] = scale * np.exp(-0.5 * ((time - 0.2 - 0.05 * i) / 0.02) ** 2)
    gather = xr.DataArray(
        data,
        dims=("time", "receiver"),
        coords={
            "time": ("time", time, {"units": "s", "long_name": "Time"}),
            "receiver": np.arange(1, n_receiver + 1),
            "x": ("receiver", 100.0 + 25.0 * np.arange(n_receiver), {"units": "m"}),
            "z": ("receiver", np.full(n_receiver, 5.0), {"units": "m"}),
        },
        attrs={"units": "Pa", "source_id": 1, "receiver_group": "line"},
    )
    gather["x"].attrs["long_name"] = "X"
    gather["z"].attrs["long_name"] = "Z"
    return gather


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_receiver_axis_uses_positions_and_selected_coordinates():
    gather = _gather()
    _, ax = plot_gather(gather)
    assert ax.get_xlabel() == "X [m]"
    assert ax.images[0].get_extent()[:2] == [100.0, 225.0]

    _, ax = plot_gather(gather, receiver_coord="x", units="km")
    assert ax.get_xlabel() == "X [km]"
    assert ax.images[0].get_extent()[:2] == pytest.approx([0.1, 0.225])

    _, ax = plot_gather(gather, receiver_coord="receiver")
    assert ax.images[0].get_extent()[:2] == [1.0, 6.0]
    with pytest.raises(ValueError, match="available: receiver, x, z"):
        plot_gather(gather, receiver_coord="offset")


def test_time_axis_label_follows_scale_and_units():
    gather = _gather()
    _, ax = plot_gather(gather)
    assert ax.get_ylabel() == "Time [s]"
    _, ax = plot_gather(gather, T_scale=1e3)
    assert ax.get_ylabel() == "Time [ms]"
    assert ax.images[0].get_extent()[2:] == pytest.approx([900.0, -100.0])
    _, ax = plot_gather(gather, time_units="ms", T_max=500 * u.ms)
    assert ax.get_ylabel() == "Time [ms]"
    assert ax.images[0].get_extent()[2] == pytest.approx(500.0)
    _, ax = plot_gather(gather, T_scale=2.0)
    assert ax.get_ylabel() == "Time [0.5 s]"
    with pytest.raises(ValueError, match="either T_scale or time_units"):
        plot_gather(gather, T_scale=1e3, time_units="ms")


def test_time_gain_keeps_metadata_and_gains_units():
    gather = _gather()
    gained = time_gain(gather)
    assert fs.time_gain is time_gain
    assert gained.attrs["source_id"] == 1 and gained.attrs["time_gain"] == 1.0
    assert u(gained.attrs["units"]) == u("Pa*s")
    np.testing.assert_allclose(gained["x"], gather["x"])
    expected = gather.values * np.maximum(gather["time"].values, 0)[:, None]
    np.testing.assert_allclose(gained.values, expected)
    # Any dimension order.
    np.testing.assert_allclose(time_gain(gather.T).T.values, expected)


def test_diff_gathers_share_the_baseline_percentile_clip_after_gain():
    baseline = _gather()
    monitor = _gather(scale=3.0)
    fig, axes = diff_gathers(
        baseline,
        monitor,
        time_gain=1,
        clip_percentile=97,
        amplify_diff=2.0,
        titles=("A", "B", "B - A"),
        stack="vertical",
        time_units="ms",
    )
    gained = time_gain(baseline).values
    expected = np.percentile(np.abs(gained), 97)
    for axis in axes:
        assert axis.images[0].get_clim() == pytest.approx((-expected, expected))
        assert axis.get_ylabel() == "Time [ms]"
    np.testing.assert_allclose(
        axes[2].images[0].get_array(), 2.0 * (3.0 * gained - gained)
    )
    assert [axis.get_title() for axis in axes] == ["A", "B", "B - A"]
    assert [axis.get_xlabel() for axis in axes] == ["", "", "X [m]"]
    assert fig.get_size_inches().tolist() == [10.0, 9.0]


def test_diff_gathers_rejects_a_clip_and_an_amplitude_together():
    with pytest.raises(ValueError, match="either A or clip_percentile"):
        diff_gathers(_gather(), _gather(), A=1.0, clip_percentile=97)


def test_timelag_keeps_receiver_positions():
    baseline = _gather()
    lag = compute_timelag(baseline, baseline.shift(time=2).fillna(0.0))
    np.testing.assert_allclose(lag["x"], baseline["x"])
    assert lag["x"].attrs["units"] == "m"
