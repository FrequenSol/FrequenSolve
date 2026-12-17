"""2D layered-model plots: acquisition overlays, legends, units, and styles."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from frequensolve.model.layered import LayeredModel
from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.receivers import ReceiverFiber
from frequensolve.units import ureg as u


def _model():
    model = LayeredModel(dimension=2, x_limits=[0.0, 2000.0] * u.m)
    model.add_surface(name="top", depth=0.0 * u.m)
    model.add_layer(name="rock", properties={"Vp": 2000.0 * u.m / u.s})
    model.add_surface(name="bottom", depth=1000.0 * u.m)
    return model


def _acquisition(fiber, coords):
    acquisition = Acquisition()
    acquisition.add_sources(kind="scalar", coords=u.Quantity([[500.0, 10.0]], "m"))
    acquisition.add_receiver_group(name="well", device=fiber, coords=coords)
    return acquisition


def _fiber_overlay(fiber, coords):
    fig, ax = plt.subplots()
    try:
        _model().plot(
            "vp", resolution=[4, 4], ax=ax, acquisition=_acquisition(fiber, coords)
        )
        (path,) = [line for line in ax.lines if line.get_label() == "Fiber (well)"]
        channels = np.asarray(ax.collections[-2].get_offsets())
        return path.get_xydata(), channels, ax
    finally:
        plt.close(fig)


def test_fiber_channels_follow_the_solver_layout_along_a_straight_cable():
    fiber = ReceiverFiber(gauge_length=10 * u.m, channel_spacing=5 * u.m)
    path, channels, _ = _fiber_overlay(
        fiber, u.Quantity([[1000.0, 0.0], [1000.0, 100.0]], "m")
    )

    # The model is in metres, and so are the plot axes.
    np.testing.assert_allclose(path[[0, -1]], [[1000.0, 0.0], [1000.0, 100.0]])
    # Channel i integrates [5 i, 5 i + 10] m, so 19 centres from 5 m to 95 m.
    np.testing.assert_allclose(channels[:, 0], 1000.0)
    np.testing.assert_allclose(channels[:, 1], np.arange(5.0, 96.0, 5.0))


def test_helical_fiber_channels_are_closer_along_the_cable():
    # A 30 degree winding makes the fiber 1/cos(30 deg) longer than its cable.
    # Bare fiber lengths are in the default length, metres.
    fiber = ReceiverFiber(
        gauge_length=10.0, channel_spacing=5.0, radius=0.1, angle=30.0
    )
    _, channels, _ = _fiber_overlay(
        fiber, u.Quantity([[1000.0, 0.0], [1000.0, 100.0]], "m")
    )

    winding = 1.0 / np.cos(np.deg2rad(30.0))
    count = int((100.0 * winding - 10.0) / 5.0) + 1
    expected = (np.arange(count) * 5.0 + 5.0) / winding
    np.testing.assert_allclose(channels[:, 1], expected)


def test_fiber_path_is_the_solver_hermite_curve_through_its_points():
    fiber = ReceiverFiber(gauge_length=10 * u.m)
    path, _, _ = _fiber_overlay(
        fiber, u.Quantity([[1000.0, 0.0], [1000.0, 500.0], [1500.0, 500.0]], "m")
    )

    np.testing.assert_allclose(
        path[[0, 32, -1]], [[1000.0, 0.0], [1000.0, 500.0], [1500.0, 500.0]]
    )
    # Chord-length cubic Hermite with averaged knot tangents rounds the corner.
    np.testing.assert_allclose(path[16], [968.75, 281.25])


def test_gauge_centre_fibers_mark_their_points_as_channels():
    fiber = ReceiverFiber(gauge_length=10 * u.m, coordinate_mode="gauge_centers")
    points = [[1000.0, 20.0], [1000.0, 50.0], [1000.0, 90.0]]
    path, channels, _ = _fiber_overlay(fiber, u.Quantity(points, "m"))

    np.testing.assert_allclose(channels, points)
    np.testing.assert_allclose(path[[0, -1]], [[1000.0, 15.0], [1000.0, 95.0]])


def test_acquisition_legend_stays_inside_the_axes():
    fiber = ReceiverFiber(gauge_length=10 * u.m)
    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        _model().plot(
            "vp",
            resolution=[4, 4],
            ax=ax,
            acquisition=_acquisition(
                fiber, u.Quantity([[1000.0, 0.0], [1000.0, 500.0]], "m")
            ),
        )
        fig.canvas.draw()
        legend = ax.get_legend().get_window_extent()
        axes = ax.get_window_extent()
        assert axes.x0 <= legend.x0 and legend.x1 <= axes.x1
        assert axes.y0 <= legend.y0 and legend.y1 <= axes.y1
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            "Fiber (well)",
            "Sources",
        ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("length", ["ft", "m"])
def test_tabulated_surfaces_are_drawn_in_the_requested_axes_units(length):
    # The interface is tabulated on its own x axis in the model's units.
    x = np.linspace(0.0, 6000.0, 61)
    interface = xr.DataArray(
        1200.0 + 0.1 * x,
        dims=["x"],
        coords={"x": ("x", x, {"units": length})},
        attrs={"units": length},
    )
    model = LayeredModel(dimension=2, x_limits=[0.0, 6000.0] * u(length))
    model.add_surface(name="top", depth=0.0 * u(length))
    model.add_layer(name="upper", properties={"Vp": 2000.0 * u.m / u.s})
    model.add_surface(name="interface", depth=interface)
    model.add_layer(name="lower", properties={"Vp": 3000.0 * u.m / u.s})
    model.add_surface(name="bottom", depth=3000.0 * u(length))

    km = (1.0 * u(length)).to("km").magnitude
    fig, ax = plt.subplots()
    try:
        image = model.plot(
            "vp",
            resolution=[7, 4],
            ax=ax,
            axes_units={"x": "km", "z": "km"},
            aspect="equal",
        )
        x_min, x_max, z_max, z_min = image.get_extent()
        interface_line = ax.lines[1].get_xydata()
        assert ax.get_xlim() == pytest.approx((x_min, x_max))
    finally:
        plt.close(fig)

    np.testing.assert_allclose(interface_line[[0, -1], 0], [0.0, 6000.0 * km])
    np.testing.assert_allclose(interface_line[[0, -1], 1], [1200.0 * km, 1800.0 * km])


def test_model_plot_font_size_does_not_leak_into_global_style(monkeypatch):
    before = plt.rcParams["font.size"]
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        _model().plot("vp", resolution=[4, 4], fontsize=before + 5)
        fig = plt.gcf()
        fig.canvas.draw()
        assert fig.axes[0].xaxis.label.get_size() == before + 5
        assert plt.rcParams["font.size"] == before
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    ("upper", "lower", "units", "values", "label"),
    [
        (1.5 * u.km / u.s, 2500.0 * u.m / u.s, None, [1.5, 2.5], "km/s"),
        (1500.0 * u.m / u.s, 2.5 * u.km / u.s, None, [1500.0, 2500.0], "m/s"),
        # A bare vp is read in the default velocity, m/s; declared units
        # set the display unit.
        (1500.0, 2.5 * u.km / u.s, None, [1.5, 2.5], "km/s"),
        (1.5 * u.km / u.s, 2500.0, None, [1.5, 2.5], "km/s"),
        (1500.0, 2.5 * u.km / u.s, "m/s", [1500.0, 2500.0], "m/s"),
        (1500.0, 2500.0, None, [1500.0, 2500.0], "m/s"),
    ],
)
def test_layers_in_mixed_units_share_one_colourbar_unit(
    upper, lower, units, values, label
):
    model = LayeredModel(dimension=2, x_limits=[0.0, 1000.0] * u.m)
    model.add_surface(name="top", depth=0.0 * u.m)
    model.add_layer(name="upper", properties={"vp": upper})
    model.add_surface(name="middle", depth=500.0 * u.m)
    model.add_layer(name="lower", properties={"vp": lower})
    model.add_surface(name="bottom", depth=1000.0 * u.m)

    fig, ax = plt.subplots()
    try:
        image = model.plot(
            "vp", resolution=[3, 4], ax=ax, **({"units": units} if units else {})
        )
        column = np.asarray(image.get_array())[:, 0]
        colourbar_label = image.colorbar.ax.get_ylabel()
        limits = image.get_clim()
    finally:
        plt.close(fig)

    np.testing.assert_allclose(column, [values[0]] * 2 + [values[1]] * 2)
    np.testing.assert_allclose(limits, values)
    assert colourbar_label == f"vp [{label}]"


@pytest.mark.parametrize(
    ("upper", "lower", "units", "values"),
    [
        (1500.0, 2.5 * u.km / u.s, "km/s", [1.5, 2.5]),
        (1500.0 * u.m / u.s, 2500.0, "m/s", [1500.0, 2500.0]),
    ],
)
def test_1d_logs_convert_bare_layers_to_one_unit(upper, lower, units, values):
    model = LayeredModel(dimension=2, x_limits=[0.0, 1000.0] * u.m)
    model.add_surface(name="top", depth=0.0 * u.m)
    model.add_layer(name="upper", properties={"vp": upper})
    model.add_surface(name="middle", depth=500.0 * u.m)
    model.add_layer(name="lower", properties={"vp": lower})
    model.add_surface(name="bottom", depth=1000.0 * u.m)

    depths, log = model.get_1D_log("vp", x=500.0, dz=250.0)

    np.testing.assert_allclose(depths, [0.0, 250.0, 500.0, 750.0])
    np.testing.assert_allclose(log, [values[0]] * 2 + [values[1]] * 2)
    assert model.property_units("vp") == units


@pytest.mark.parametrize(
    ("name", "label"), [("fiber", "Fiber"), ("well", "Fiber (well)")]
)
def test_fiber_legend_label_does_not_repeat_a_generic_name(name, label):
    acquisition = Acquisition()
    acquisition.add_sources(kind="scalar", coords=u.Quantity([[500.0, 10.0]], "m"))
    acquisition.add_receiver_group(
        name=name,
        device=ReceiverFiber(gauge_length=10 * u.m),
        coords=u.Quantity([[1000.0, 0.0], [1000.0, 500.0]], "m"),
    )
    fig, ax = plt.subplots()
    try:
        _model().plot("vp", resolution=[4, 4], ax=ax, acquisition=acquisition)
        assert ax.get_legend_handles_labels()[1] == [label, "Sources"]
    finally:
        plt.close(fig)
