import matplotlib

matplotlib.use("Agg")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from frequensolve.model.layered import LayeredModel
from frequensolve.plotting.analysis import compute_nrms, compute_timelag
from frequensolve.plotting.animate import animate_gather, animate_wavefield
from frequensolve.plotting.layered import _plot_acquisition
from frequensolve.plotting.traces import (
    diff_gathers,
    plot_cf,
    plot_gather,
    plot_timelag,
    plot_wavefield,
    plot_xf,
)
from frequensolve.plotting.vtu import (
    _scalar_bar_args,
    plot_vtu,
    plot_vtu_slice,
    read_vtu,
    vtu_clim,
    vtu_fields,
)
from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.receivers import ReceiverNode
from frequensolve.seismic.sources import SourceGeometry
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.jobs.artifacts import TraceManifest
from frequensolve.simulation.simulation import SeismicSimulation
from frequensolve.units import ureg as u


def _time_trace(n_time=64, n_receiver=8):
    time = np.linspace(0.0, 0.63, n_time)
    receiver = np.linspace(0.0, 0.7, n_receiver)
    data = np.zeros((n_time, n_receiver), dtype=float)
    for i in range(n_receiver):
        center = 12 + i
        data[:, i] = np.exp(-0.5 * ((np.arange(n_time) - center) / 3.0) ** 2)
    trace = xr.DataArray(
        data,
        dims=("time", "receiver"),
        coords={"time": time, "receiver": receiver},
    )
    trace.coords["time"].attrs["units"] = "s"
    trace.coords["receiver"].attrs["units"] = "km"
    return trace


def _frequency_trace(n_frequency=24, n_receiver=8):
    frequency = np.linspace(0.0, 30.0, n_frequency)
    receiver = np.linspace(0.0, 0.7, n_receiver)
    phase = np.exp(1j * 2.0 * np.pi * frequency[:, None] * receiver[None, :] / 2.0)
    return xr.DataArray(
        phase,
        dims=("frequency", "receiver"),
        coords={"frequency": frequency, "receiver": receiver},
    )


@pytest.mark.parametrize("geometry_type", ["HDF5", "SPSFiles"])
def test_plot_acquisition_skips_external_source_catalogs(geometry_type):
    if geometry_type == "HDF5":
        geometry = SourceGeometry.hdf5("sources.h5", dataset="/sources", kind="scalar")
    else:
        geometry = SourceGeometry.sps("sources.sps", kind="scalar")
    acquisition = Acquisition(source_geometry=geometry)
    acquisition.add_receiver_group(
        name="line",
        device=ReceiverNode(name="hydrophone"),
        coords=[[0.0, 0.0], [1.0, 0.0]],
    )

    model = LayeredModel(dimension=2, x_limits=[0.0, 1.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="layer", properties={"Vp": 1.0})
    model.add_surface(name="bottom", depth=1.0)

    fig, ax = plt.subplots()
    try:
        _plot_acquisition(model, acquisition, ax)

        assert [collection.get_label() for collection in ax.collections] == [
            "Receivers (line)"
        ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("coordinate_attrs", [{"units": "m"}, {}])
@pytest.mark.parametrize("receiver_count", [3, 201])
def test_layered_plot_draws_acquisition_in_axes_units_on_its_surface(
    tmp_path, receiver_count, coordinate_attrs
):
    # 201 receivers keep the compact surface carpet; 3 become explicit points.
    # A surface coordinate without units is in the model's units (metres).
    sim = SeismicSimulation(
        name="overlay", physics="acoustic", dimension=2, project_path=tmp_path
    )
    model = LayeredModel(dimension=2, x_limits=[0.0, 2000.0] * u.m)
    model.add_surface(name="sea_surface", depth=0.0 * u.m)
    model.add_layer(name="water", properties={"Vp": 1500.0 * u.m / u.s})
    seabed = xr.DataArray(
        [100.0, 300.0],
        dims=["x"],
        coords={"x": ("x", [0.0, 2000.0], coordinate_attrs)},
        attrs={"units": "m"},
    )
    model.add_surface(name="seabed", depth=seabed)
    model.add_layer(name="rock", properties={"Vp": 2500.0 * u.m / u.s})
    model.add_surface(name="bottom", depth=1000.0 * u.m)
    sim += model

    acquisition = Acquisition()
    acquisition.add_sources(kind="scalar", coords=u.Quantity([[500.0, 10.0]], "m"))
    acquisition.add_receiver_carpet(
        "seabed_nodes",
        ReceiverNode(name="hydrophone"),
        surface=sim.model_surface("seabed"),
        x=np.linspace(0.0, 2000.0, receiver_count),
        units="m",
    )
    sim += acquisition

    fig, ax = plt.subplots()
    try:
        # Plots default to the model's units; ask for km axes.
        model.plot(
            "vp",
            resolution=[3, 3],
            ax=ax,
            acquisition=acquisition,
            axes_units={"x": "km", "z": "km"},
        )
        receivers, sources = (
            np.asarray(collection.get_offsets()) for collection in ax.collections[-2:]
        )
    finally:
        plt.close(fig)

    # Default axes are in km, and receivers sit on the dipping seabed.
    np.testing.assert_allclose(
        receivers[[0, receiver_count // 2, -1]], [[0.0, 0.1], [1.0, 0.2], [2.0, 0.3]]
    )
    np.testing.assert_allclose(sources, [[0.5, 0.01]])


def test_plot_gather_named_panels_preserve_scale_and_order():
    trace = _time_trace()
    panels = {"Original": trace, "Doubled": 2 * trace, "Zero": trace * 0}
    fig, axes = plot_gather(panels, ncols=2, A=1.5, T_max=0.4, title="Compare")
    try:
        assert len(fig.axes) == 3
        assert [ax.get_title() for ax in axes] == list(panels)
        assert [ax.images[0].get_clim() for ax in axes] == [(-1.5, 1.5)] * 3
        assert all(ax.images[0].get_array().shape[0] == 41 for ax in axes)
        assert axes[2].get_subplotspec().rowspan.start == 1
    finally:
        plt.close(fig)


def test_plot_gather_named_panels_clip_independently_on_given_axes():
    trace = _time_trace()
    fig, axes = plt.subplots(2, 1)
    try:
        actual, panels = plot_gather(
            {"Weak": trace, "Strong": trace * 5}, ax=axes, clip_percentile=90
        )
        assert actual is fig
        assert list(panels) == list(axes)
        first, second = [ax.images[0].get_clim()[1] for ax in axes]
        assert first > 0
        assert second == pytest.approx(5 * first)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("ncols", [0, True, 1.5, 3])
def test_plot_gather_rejects_invalid_panel_shape(ncols):
    with pytest.raises(ValueError, match="ncols"):
        plot_gather({"A": _time_trace(), "B": _time_trace()}, ncols=ncols)


def test_plot_gather_rejects_missing_panels():
    with pytest.raises(ValueError, match="at least one"):
        plot_gather({})


def test_plot_gather_returns_figure_and_axis():
    fig, ax = plot_gather(_time_trace(), A=1.0)

    assert fig is ax.figure
    assert len(ax.images) == 1


@pytest.mark.parametrize("supplied_axes", [False, True])
def test_plot_gather_preserves_all_wavenumbers_and_shared_scale(
    tmp_path, supplied_axes
):
    base = _time_trace()
    trace = xr.concat([base, -2 * base, 3 * base], dim="wavenumber")
    trace = trace.assign_coords(wavenumber=[-0.01, 0.0, 0.01])
    trace.coords["wavenumber"].attrs["units"] = "1/km"
    original = trace.copy(deep=True)
    fig, supplied = plt.subplots(1, 3) if supplied_axes else (None, None)
    target = tmp_path / "wavenumber-gathers.png"
    try:
        fig, axes = plot_gather(
            trace,
            ax=supplied,
            title="2.5D pressure",
            T_max=0.4,
            interpolation="nearest",
            grid=True,
            save=target,
        )
        assert len(axes) == 3
        assert fig._suptitle.get_text() == "2.5D pressure"
        assert target.is_file() and target.stat().st_size > 0
        xr.testing.assert_identical(trace, original)
        expected = trace.sel(time=slice(None, 0.4))
        limit = float(np.abs(expected).max())
        for i, axis in enumerate(axes):
            assert axis.figure is fig
            if supplied_axes:
                assert axis is supplied[i]
            np.testing.assert_array_equal(
                axis.images[0].get_array(), expected.isel(wavenumber=i).values
            )
            assert axis.images[0].get_clim() == (-limit, limit)
            assert axis.images[0].get_interpolation() == "nearest"
            assert (
                axis.get_title()
                == f"Wavenumber [1/km] = {trace.wavenumber[i].item():g}"
            )
            assert any(line.get_visible() for line in axis.get_xgridlines())
    finally:
        plt.close(fig)


def test_gather_preserves_subplot_layout():
    fig, ax = plt.subplots(layout="constrained")
    try:
        layout = fig.get_layout_engine()
        plot_gather(_time_trace(), ax=ax)
        assert fig.get_layout_engine() is layout
    finally:
        plt.close(fig)


def test_ring_gather_keeps_receiver_order_and_accepts_azimuth():
    trace = _time_trace().assign_coords(
        receiver=np.arange(1, 9),
        x=("receiver", [3, 2, 1, 0, 0, 1, 2, 3]),
        azimuth=("receiver", np.arange(8) * 45, {"units": "deg"}),
    )
    fig, ax = plot_gather(trace)
    try:
        assert ax.get_xlabel() == "Receiver"
        assert list(ax.images[0].get_extent())[:2] == [1, 8]
        np.testing.assert_array_equal(ax.images[0].get_array(), trace)
    finally:
        plt.close(fig)
    fig, axes = diff_gathers(trace, 0.8 * trace, receiver_coord="azimuth")
    try:
        for panel in axes:
            assert list(panel.images[0].get_extent())[:2] == [0, 315]
    finally:
        plt.close(fig)


def test_nonfinite_explicit_clip_cannot_silently_blank_a_gather():
    trace = _time_trace()
    with pytest.raises(ValueError, match="finite and positive"):
        plot_gather(trace, A=np.nan)
    with pytest.raises(ValueError, match="finite and positive"):
        diff_gathers(trace, trace, A=np.inf)


def test_plot_gather_applies_the_percentile_clip():
    trace = _time_trace()
    limit = float(np.percentile(np.abs(trace.values), 97))
    fig, ax = plot_gather(trace, clip_percentile=97)
    try:
        np.testing.assert_allclose(ax.images[0].get_array(), trace.values)
        assert ax.images[0].get_clim() == pytest.approx((-limit, limit))
    finally:
        plt.close(fig)

    fig, ax = plot_gather(trace)
    try:
        np.testing.assert_array_equal(ax.images[0].get_array(), trace.values)
        maximum = float(np.abs(trace).max())
        assert ax.images[0].get_clim() == (-maximum, maximum)
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="either A or clip_percentile"):
        plot_gather(trace, A=1.0, clip_percentile=97)


def test_plot_gather_shares_the_clip_across_wavenumbers():
    base = _time_trace()
    trace = xr.concat([base, -4 * base], dim="wavenumber")
    trace = trace.assign_coords(wavenumber=[-0.01, 0.01])
    limit = float(np.percentile(np.abs(trace.values), 90))
    fig, axes = plot_gather(trace, clip_percentile=90)
    try:
        for i, axis in enumerate(axes):
            np.testing.assert_allclose(axis.images[0].get_array(), trace.values[i])
            assert axis.images[0].get_clim() == pytest.approx((-limit, limit))
    finally:
        plt.close(fig)


def test_plot_gather_accepts_time_quantities():
    trace = _time_trace()
    fig, ax = plot_gather(trace, T_max=400 * u.ms)
    try:
        np.testing.assert_array_equal(
            ax.images[0].get_array(), trace.sel(time=slice(None, 0.4)).values
        )
    finally:
        plt.close(fig)


def test_plot_gather_rejects_ambiguous_wavenumber_axes():
    trace = xr.concat([_time_trace(), _time_trace()], dim="wavenumber")
    with pytest.raises(ValueError, match="explicit wavenumber coordinates"):
        plot_gather(trace)
    trace = trace.assign_coords(wavenumber=[-1.0, 1.0])
    fig, axis = plt.subplots()
    try:
        with pytest.raises(ValueError, match="one axis per wavenumber"):
            plot_gather(trace, ax=axis)
    finally:
        plt.close(fig)


def test_diff_gathers_returns_three_axes():
    trace = _time_trace()
    fig, axes = diff_gathers(trace, 0.8 * trace)

    assert len(axes) == 3
    assert all(axis.figure is fig for axis in axes)


@pytest.mark.parametrize("stack", ["horizontal", "vertical"])
def test_diff_gathers_labels_each_panel_once(stack):
    trace = _time_trace()
    fig, axes = diff_gathers(trace, 0.8 * trace, stack=stack)
    try:
        xlabels = [axis.get_xlabel() for axis in axes]
        ylabels = [axis.get_ylabel() for axis in axes]
        receiver, time = xlabels[-1], ylabels[0]
        assert receiver and time
        if stack == "vertical":
            # shared receiver axis below the bottom panel; time on every panel
            assert xlabels == ["", "", receiver]
            assert ylabels == [time] * 3
            width, height = fig.get_size_inches()
            assert height > 2 * 4  # three panels, each as tall as side by side
        else:
            assert xlabels == [receiver] * 3
            assert ylabels == [time, "", ""]
        assert [axis.get_title() for axis in axes] == [
            "Baseline",
            "Monitor",
            "Difference",
        ]
    finally:
        plt.close(fig)


def test_frequency_plots_accept_dataarrays():
    trace = _frequency_trace()

    fig_xf, ax_xf = plot_xf(trace)
    fig_cf, ax_cf = plot_cf(trace, n_c=16)

    assert fig_xf is ax_xf.figure
    assert fig_cf is ax_cf.figure
    assert len(ax_cf.images) == 1


def test_gather_plots_accept_common_image_options():
    trace = _frequency_trace()

    for plotter, kwargs in ((plot_xf, {}), (plot_cf, {"n_c": 16})):
        fig, ax = plotter(
            trace,
            title="Common title",
            grid=True,
            colorbar=True,
            aspect="auto",
            interpolation="nearest",
            **kwargs,
        )

        assert fig is ax.figure
        assert ax.get_title() == "Common title"
        assert any(line.get_visible() for line in ax.get_xgridlines())
        assert len(fig.axes) == 2

    time_trace = _time_trace()
    fig, axes = diff_gathers(
        time_trace,
        0.8 * time_trace,
        title="Difference title",
        grid=True,
        colorbar=True,
        interpolation="nearest",
    )

    assert fig._suptitle.get_text() == "Difference title"
    assert all(any(line.get_visible() for line in ax.get_xgridlines()) for ax in axes)
    assert len(fig.axes) == 6


def test_plot_gather_points_frequency_domain_traces_to_right_api():
    trace = _frequency_trace()

    with pytest.raises(ValueError, match=r"traces\.td.*plot_xf"):
        plot_gather(trace, T_max=0.3)


def test_timelag_and_nrms_helpers_return_per_receiver_arrays():
    trace = _time_trace()
    shifted = trace.shift(time=1, fill_value=0.0)

    lag = compute_timelag(trace, shifted, window_length=0.12)
    nrms = compute_nrms(trace, trace, shifted, window_length=0.12)
    fig, ax = plot_timelag(trace, shifted, window_length=0.12)

    assert lag.dims == ("receiver",)
    assert nrms.dims == ("receiver",)
    assert lag.shape == (trace.sizes["receiver"],)
    assert nrms.shape == (trace.sizes["receiver"],)
    assert lag.attrs["units"] == "ms"
    assert nrms.attrs["units"] == "%"
    assert fig is ax.figure


def test_animate_gather_returns_animation():
    trace = _time_trace(n_time=4, n_receiver=4)

    animation = animate_gather(trace, grid_shape=(2, 2))

    assert animation is not None
    text = animation._fig.axes[0].texts[0]
    assert text.get_text() == "t = 0 s"
    assert text.get_position() == pytest.approx((0.02, 0.02))
    assert text.get_ha() == "left"
    assert text.get_va() == "bottom"
    animation._func(1)
    assert text.get_text() == "t = 0.21 s"


def test_animate_gather_preserves_manual_grid_shape_orientation():
    trace = _time_trace(n_time=2, n_receiver=6)

    animation = animate_gather(trace, grid_shape=(2, 3))
    image = animation._fig.axes[0].images[0]

    assert image.get_array().shape == (3, 2)


def _wavefield_trace_attrs(tmp_path):
    return {
        "wavefield_output": "wavefield",
        "wavefield_grid": {
            "_type": "XArrayGrid",
            "dims": ["z", "r"],
            "coords": {
                "z": {"data": [0.0, 1.0], "units": "km"},
                "r": {"data": [0.0, 1.0, 2.0], "units": "km"},
            },
            "units": "km",
        },
        "project_path": str(tmp_path),
    }


def _fixed_axis_wavefield_trace_attrs(tmp_path):
    return {
        "wavefield_output": "wavefield",
        "wavefield_grid": {
            "_type": "XArrayGrid",
            "dims": ["x", "y", "z"],
            "coords": {
                "x": {"data": [0.0], "units": "m"},
                "y": {"data": [0.0, 1.0], "units": "m"},
                "z": {"data": [0.0, 1.0, 2.0], "units": "m"},
            },
            "units": "m",
        },
        "project_path": str(tmp_path),
    }


def test_animate_wavefield_infers_grid_receiver_shape(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)

    trace = xr.DataArray(
        np.arange(12, dtype=float).reshape(2, 6),
        dims=("time", "receiver"),
        coords={"time": [0.0, 1.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    animation = animate_wavefield(trace)
    image = animation._fig.axes[0].images[0]

    assert image.get_array().shape == (2, 3)
    assert list(image.get_extent()) == [0.0, 2.0, 1.0, 0.0]


def test_animate_wavefield_accepts_singleton_3d_grid_dimension(tmp_path):
    attrs = _fixed_axis_wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        np.arange(12, dtype=float).reshape(2, 6),
        dims=("time", "receiver"),
        coords={"time": [0.0, 1.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    animation = animate_wavefield(trace)
    image = animation._fig.axes[0].images[0]

    assert image.get_array().shape == (2, 3)
    assert list(image.get_extent()) == [0.0, 2.0, 1.0, 0.0]


def test_plot_wavefield_uses_single_frequency_grid_metadata(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    data = np.array(
        [np.arange(6, dtype=float) + 1j * np.arange(10, 16, dtype=float)],
        dtype=np.complex128,
    )
    trace = xr.DataArray(
        data,
        dims=("frequency", "receiver"),
        coords={"frequency": [10.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    expected_by_mode = {
        "real": data[0].real.reshape(2, 3),
        "imag": data[0].imag.reshape(2, 3),
        "abs": np.abs(data[0]).reshape(2, 3),
    }
    for mode, expected in expected_by_mode.items():
        fig, ax = plot_wavefield(trace, mode=mode)
        image = ax.images[0]

        assert fig is ax.figure
        assert image.get_array().shape == (2, 3)
        np.testing.assert_allclose(np.asarray(image.get_array()), expected)
        assert list(image.get_extent()) == [0.0, 2.0, 1.0, 0.0]
        expected_vmin = 0 if mode == "abs" else -image.get_clim()[1]
        assert image.get_clim()[0] == expected_vmin


def test_plot_wavefield_accepts_named_axis_selectors(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    values = np.arange(6, dtype=float)
    trace = xr.DataArray(
        values + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    fig, ax = plot_wavefield(trace, x="z", y="r", mode="real")
    image = ax.images[0]

    assert fig is ax.figure
    np.testing.assert_allclose(np.asarray(image.get_array()), values.reshape(2, 3).T)
    assert list(image.get_extent()) == [0.0, 1.0, 2.0, 0.0]
    assert ax.get_xlabel() == "Z [km]"
    assert ax.get_ylabel() == "R [km]"


def test_plot_wavefield_infers_other_named_axis(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        np.arange(6, dtype=float) + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    _, ax = plot_wavefield(trace, x="z", mode="real")

    assert ax.get_xlabel() == "Z [km]"
    assert ax.get_ylabel() == "R [km]"


def test_plot_wavefield_rejects_invalid_named_axes(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        np.arange(6, dtype=float) + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    with pytest.raises(ValueError, match="x='bad'.*expected one of 'z', 'r'"):
        plot_wavefield(trace, x="bad")
    with pytest.raises(ValueError, match="x and y must select different"):
        plot_wavefield(trace, x="z", y="z")


def test_plot_wavefield_explains_dimension_named_axis_typo(tmp_path):
    attrs = {
        "wavefield_output": "wavefield",
        "wavefield_grid": {
            "_type": "XArrayGrid",
            "dims": ["z", "x"],
            "coords": {
                "z": {"data": [0.0, 1.0], "units": "km"},
                "x": {"data": [0.0, 1.0, 2.0], "units": "km"},
            },
        },
        "project_path": str(tmp_path),
    }
    trace = xr.DataArray(
        np.arange(6, dtype=float) + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    with pytest.raises(
        TypeError,
        match=r"received z='z'.*use y='z'.*y is inferred",
    ):
        plot_wavefield(trace, x="x", z="z")


def test_plot_wavefield_accepts_singleton_3d_grid_dimension(tmp_path):
    attrs = _fixed_axis_wavefield_trace_attrs(tmp_path)
    data = np.array([np.arange(6, dtype=float) + 1j], dtype=np.complex128)
    trace = xr.DataArray(
        data,
        dims=("frequency", "receiver"),
        coords={"frequency": [10.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    fig, ax = plot_wavefield(trace, mode="real")

    assert fig is ax.figure
    np.testing.assert_allclose(
        np.asarray(ax.images[0].get_array()), data[0].real.reshape(2, 3)
    )
    assert ax.get_xlabel() == "Z [m]"
    assert ax.get_ylabel() == "Y [m]"


def test_plot_wavefield_supports_nonuniform_grid_metadata(tmp_path):
    attrs = {
        "wavefield_output": "wavefield",
        "wavefield_grid": {
            "_type": "XArrayGrid",
            "dims": ["z", "r"],
            "coords": {
                "z": {"data": [0.0, 0.25, 1.0]},
                "r": {"data": [0.0, 2.0]},
            },
        },
        "project_path": str(tmp_path),
    }
    trace = xr.DataArray(
        np.arange(6, dtype=float) + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    fig, ax = plot_wavefield(trace, mode="real")

    assert fig is ax.figure
    assert len(ax.images) == 0
    assert len(ax.collections) == 1


def test_plot_wavefield_swaps_nonuniform_named_axes(tmp_path):
    attrs = {
        "wavefield_output": "wavefield",
        "wavefield_grid": {
            "_type": "XArrayGrid",
            "dims": ["z", "r"],
            "coords": {
                "z": {"data": [0.0, 0.25, 1.0]},
                "r": {"data": [0.0, 2.0]},
            },
        },
        "project_path": str(tmp_path),
    }
    values = np.arange(6, dtype=float)
    trace = xr.DataArray(
        values + 1j,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    _, ax = plot_wavefield(trace, x="z", y="r", mode="real")
    mesh = ax.collections[0]

    np.testing.assert_allclose(
        np.asarray(mesh.get_array()).reshape(2, 3), values.reshape(3, 2).T
    )
    assert ax.get_xlabel() == "Z"
    assert ax.get_ylabel() == "R"


def test_plot_wavefield_accepts_scalar_frequency_coordinate(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    data = np.arange(6, dtype=float) + 1j
    trace = xr.DataArray(
        data,
        dims=("receiver",),
        coords={"frequency": 10.0, "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    fig, ax = plot_wavefield(trace, mode="real")

    assert fig is ax.figure
    assert ax.images[0].get_array().shape == (2, 3)


def test_plot_wavefield_reads_grid_from_wavefield_manifest(tmp_path):
    grid = {
        "_type": "XArrayGrid",
        "dims": ["z", "r"],
        "coords": {
            "z": {"data": [0.0, 1.0]},
            "r": {"data": [0.0, 1.0, 2.0]},
        },
    }
    output_path = tmp_path / "results" / "wavefields"
    output_path.mkdir(parents=True)
    trace_file = output_path / "traces_1.h5"
    values = np.arange(6, dtype=np.float32)

    with h5py.File(trace_file, "w") as h5:
        h5.create_dataset("frequency", data=10.0)
        dset = h5.create_dataset(
            "pressure_wavefield",
            data=np.stack([values, np.zeros_like(values)], axis=-1).reshape(6, 1, 1, 2),
        )
        dset.attrs["dims"] = ["receiver", "component", "shot"]
        dset.attrs["component"] = ["pressure"]
        dset.attrs["shot"] = [1]

    wavefields = TraceDataset.from_manifest(
        TraceManifest(
            files=[trace_file],
            frequencies={1: 10.0},
            groups=["pressure_wavefield"],
            simulation=tmp_path / "simulation.json",
            result_path=tmp_path / "results",
            output_path=output_path,
            project_path=tmp_path,
            wavefields={
                "pressure_wavefield": {
                    "grid": grid,
                    "fields": ["pressure"],
                    "sources": ["1"],
                }
            },
        )
    )

    trace = wavefields.fd("pressure_wavefield", "pressure", source=1)
    fig, ax = plot_wavefield(trace, mode="real")

    assert fig is ax.figure
    np.testing.assert_allclose(
        np.asarray(ax.images[0].get_array()), values.reshape(2, 3)
    )


def test_plot_wavefield_rejects_frequency_sweeps(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        np.zeros((2, 6), dtype=np.complex128),
        dims=("frequency", "receiver"),
        coords={"frequency": [5.0, 10.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    with pytest.raises(ValueError, match="exactly one frequency"):
        plot_wavefield(trace)


def test_animate_wavefield_supports_single_frequency_harmonic(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        1j * np.ones((1, 6), dtype=np.complex128),
        dims=("frequency", "receiver"),
        coords={"frequency": [5.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    animation = animate_wavefield(trace, frames=4)
    image = animation._fig.axes[0].images[0]
    text = animation._fig.axes[0].texts[0]

    assert text.get_text() == "t = 0 s"
    np.testing.assert_allclose(np.asarray(image.get_array()), np.zeros((2, 3)))
    animation._func(1)
    np.testing.assert_allclose(np.asarray(image.get_array()), -np.ones((2, 3)))
    assert text.get_text() == "t = 0.05 s"


def test_wavefield_plots_accept_dask_backed_amplitude_limit(tmp_path):
    pytest.importorskip("dask.array")
    attrs = _wavefield_trace_attrs(tmp_path)
    values = np.arange(6, dtype=float) + 1j * np.arange(1, 7, dtype=float)
    trace = xr.DataArray(
        values[None, :],
        dims=("frequency", "receiver"),
        coords={"frequency": [5.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    ).chunk({"frequency": 1, "receiver": 6})
    A = np.std(np.abs(trace))
    expected_A = float(np.std(np.abs(values)))

    fig, ax = plot_wavefield(trace, A=A, mode="real")
    animation = animate_wavefield(trace, A=A, frames=2)

    assert fig is ax.figure
    np.testing.assert_allclose(ax.images[0].get_clim(), (-expected_A, expected_A))
    np.testing.assert_allclose(
        animation._fig.axes[0].images[0].get_clim(),
        (-expected_A, expected_A),
    )


def test_animate_wavefield_rejects_frequency_sweeps(tmp_path):
    attrs = _wavefield_trace_attrs(tmp_path)
    trace = xr.DataArray(
        np.zeros((2, 6), dtype=np.complex128),
        dims=("frequency", "receiver"),
        coords={"frequency": [5.0, 10.0], "receiver": np.arange(1, 7)},
        attrs=attrs,
    )

    with pytest.raises(ValueError, match="exactly one frequency"):
        animate_wavefield(trace)


def _write_sample_vtu(tmp_path):
    pv = pytest.importorskip("pyvista")
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    cells = np.array([4, 0, 1, 2, 3])
    cell_types = np.array([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, cell_types, points)
    mesh.point_data["pressure_real"] = np.array([0.0, 1.0, 0.5, -0.25])
    mesh.point_data["pressure_imag"] = np.array([0.0, 0.25, 0.5, 1.0])
    mesh.point_data["pressure_1_re"] = np.array([0.0, 1.0, 0.5, -0.25])
    mesh.point_data["pressure_1_im"] = np.array([0.0, 0.25, 0.5, 1.0])
    mesh.point_data["velocity"] = np.column_stack(
        [
            np.linspace(0.0, 1.0, 4),
            np.linspace(1.0, 2.0, 4),
            np.linspace(2.0, 3.0, 4),
        ]
    )
    mesh.point_data["strain"] = np.column_stack(
        [
            np.linspace(0.0, 1.0, 4),
            np.linspace(1.0, 2.0, 4),
            np.linspace(2.0, 3.0, 4),
            np.linspace(3.0, 4.0, 4),
        ]
    )
    mesh.point_data["stress_re"] = np.column_stack(
        [
            np.linspace(0.0, 1.0, 4),
            np.linspace(1.0, 2.0, 4),
            np.linspace(2.0, 3.0, 4),
        ]
    )
    mesh.point_data["stress_im"] = 2.0 * mesh.point_data["stress_re"]
    path = tmp_path / "fields.vtu"
    mesh.save(path, binary=False)
    text = path.read_text()
    metadata = {
        "pressure_real": ('fs_display_name="pressure (Real)"', 'fs_units="Pa"'),
        "pressure_imag": ('fs_display_name="pressure (Imaginary)"', 'fs_units="Pa"'),
        "pressure_1_re": ('FS_DISPLAY_NAME="pressure (Real)"', 'FS_UNITS="Pa"'),
        "pressure_1_im": ('fs_display_name="pressure (Imaginary)"', 'fs_units="Pa"'),
        "velocity": ('fs_display_name="velocity"', 'fs_units="m/s"'),
        "strain": (
            'fs_display_name="strain"',
            'fs_units="1"',
            'fs_components="rr,zz,rz,tt"',
        ),
        "stress_re": (
            'fs_display_name="stress (Real)"',
            'fs_units="Pa"',
            'fs_components="xx,zz,xz"',
        ),
        "stress_im": (
            'fs_display_name="stress (Imaginary)"',
            'fs_units="Pa"',
            'fs_components="xx,zz,xz"',
        ),
    }
    for name, attrs in metadata.items():
        text = text.replace(
            f'Name="{name}"',
            f'Name="{name}" {" ".join(attrs)}',
        )
    path.write_text(text)
    return path


def _write_source_indexed_pressure_vtu(tmp_path):
    pv = pytest.importorskip("pyvista")
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    cells = np.array([4, 0, 1, 2, 3])
    cell_types = np.array([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, cell_types, points)
    mesh.point_data["pressure_1_re"] = np.array([0.0, 1.0, 0.5, -0.25])
    mesh.point_data["pressure_1_im"] = np.array([0.0, 0.25, 0.5, 1.0])
    mesh.point_data["pressure_1_abs"] = np.hypot(
        mesh.point_data["pressure_1_re"],
        mesh.point_data["pressure_1_im"],
    )
    path = tmp_path / "source_indexed_pressure.vtu"
    mesh.save(path, binary=False)
    return path


def _write_multi_source_strain_vtu(tmp_path):
    pv = pytest.importorskip("pyvista")
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    cells = np.array([4, 0, 1, 2, 3])
    cell_types = np.array([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, cell_types, points)
    mesh.point_data["strain_1_im"] = np.column_stack(
        [
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([10.0, 20.0, 30.0, 40.0]),
            np.array([100.0, 200.0, 300.0, 400.0]),
        ]
    )
    mesh.point_data["strain_2_im"] = 2.0 * mesh.point_data["strain_1_im"]
    path = tmp_path / "multi_source_strain.vtu"
    mesh.save(path, binary=False)
    return path


def test_plot_vtu_named_files_and_lines(tmp_path):
    path = _write_sample_vtu(tmp_path)
    plotter, meshes = plot_vtu(
        {"First": path, "Second": read_vtu(path)},
        "pressure",
        ncols=1,
        lines={"Boundary": {"coords": [[0, 0], [1, 1]], "color": "red"}},
        scalar_bar={"title": "Pressure"},
        show=False,
        return_mesh=True,
    )
    try:
        assert plotter.shape == (2, 1)
        assert list(meshes) == ["First", "Second"]
        for i, name in enumerate(meshes):
            plotter.subplot(i, 0)
            assert plotter.scalar_bars[name].GetTitle() == "Pressure"
            lines = [
                actor.mapper.dataset
                for actor in plotter.actors.values()
                if getattr(actor, "mapper", None) is not None
                and getattr(actor.mapper.dataset, "n_lines", 0)
            ]
            assert len(lines) == 1
            np.testing.assert_allclose(lines[0].points, [[0, 0, 0], [1, 1, 0]])
    finally:
        plotter.close()


def test_plot_vtu_named_bounds_preserve_the_source_mesh(tmp_path):
    path = _write_sample_vtu(tmp_path)
    mesh = read_vtu(path)
    views = {"Full": (0, 1, 0, 1, 0, 1), "Corner": (0, 0.5, 0, 0.5, 0, 0.5)}
    plotter, meshes = plot_vtu(
        mesh, "pressure", bounds=views, scalar_bar=False, show=False, return_mesh=True
    )
    try:
        assert list(meshes) == list(views)
        assert plotter.shape == (1, 2)
        assert meshes["Full"] is not meshes["Corner"]
        assert mesh.n_points == 4
    finally:
        plotter.close()


def test_plot_vtu_rejects_ambiguous_panel_options(tmp_path):
    path = _write_sample_vtu(tmp_path)
    with pytest.raises(ValueError, match="either"):
        plot_vtu({"First": path}, bounds={"View": (0, 1, 0, 1)})
    with pytest.raises(ValueError, match="at least two"):
        plot_vtu(path, lines=[[0, 0]], show=False)


def test_vtu_helpers_read_fields_and_plot(tmp_path):
    path = _write_sample_vtu(tmp_path)

    mesh = read_vtu(path)
    fields = vtu_fields(mesh)
    plotter, plotted_mesh = plot_vtu(
        path,
        "pressure",
        part="abs",
        show=False,
        return_mesh=True,
    )

    assert "pressure_real" in fields
    assert "pressure_imag" in fields
    assert "Pressure (Magnitude) [Pa]" in plotted_mesh.point_data
    assert plotter is not None
    plotter.close()


@pytest.mark.parametrize("cell_type", ["LINE", "QUAD"])
def test_vtu_optional_edges_preserve_line_and_surface_geometry(cell_type):
    pv = pytest.importorskip("pyvista")
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    count = 2 if cell_type == "LINE" else 4
    mesh = pv.UnstructuredGrid(
        np.array([count, *range(count)]),
        np.array([getattr(pv.CellType, cell_type)], dtype=np.uint8),
        points[:count],
    )
    mesh.point_data["vp"] = np.linspace(1500.0, 2600.0, count)
    has_edges = bool(mesh.extract_all_edges().n_points)
    assert has_edges == (cell_type == "QUAD")
    plotter, plotted = plot_vtu(
        mesh, "vp", show_edges=True, show=False, return_mesh=True, scalar_bar=False
    )
    try:
        assert plotted.n_points == count
        np.testing.assert_array_equal(plotted.point_data["vp"], mesh.point_data["vp"])
        assert len(plotter.renderer.actors) == 1 + int(has_edges)
    finally:
        plotter.close()


def test_vtu_field_kwargs_stay_on_the_field_and_edges_keep_their_style():
    pv = pytest.importorskip("pyvista")
    mesh = pv.ImageData(dimensions=(3, 3, 1)).cast_to_unstructured_grid()
    mesh.point_data["vp"] = np.linspace(1500.0, 2600.0, mesh.n_points)
    plotter = pv.Plotter(off_screen=True)
    try:
        plot_vtu(
            mesh,
            "vp",
            show_edges=True,
            edge_color="red",
            edge_width=3.0,
            edge_kwargs={"opacity": 0.5},
            opacity=0.25,
            smooth_shading=True,
            scalar_bar=False,
            plotter=plotter,
            show=False,
        )
        field, edges = plotter.renderer.actors.values()
        assert field.prop.opacity == pytest.approx(0.25)
        assert field.mapper.scalar_visibility
        assert edges.prop.opacity == pytest.approx(0.5)
        assert edges.prop.line_width == pytest.approx(3.0)
        assert edges.prop.color == pv.Color("red")
        assert not edges.mapper.scalar_visibility
    finally:
        plotter.close()


def test_vtu_optional_edges_do_not_suppress_empty_input_error():
    pv = pytest.importorskip("pyvista")
    mesh = pv.UnstructuredGrid()
    mesh.point_data["vp"] = np.array([])
    plotter = pv.Plotter(off_screen=True)
    try:
        with pytest.raises(ValueError, match="Empty meshes"):
            plot_vtu(mesh, "vp", show_edges=True, show=False, plotter=plotter)
    finally:
        plotter.close()


def test_vtu_base_field_alias_accepts_unique_source_indexed_pressure(tmp_path):
    path = _write_source_indexed_pressure_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "pressure",
        part="re",
        show=False,
        return_mesh=True,
    )

    assert "Pressure (Real)" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Pressure (Real)"],
        plotted_mesh.point_data["pressure_1_re"],
    )
    plotter.close()


@pytest.mark.parametrize("unit_suffix", ["[Pa]", "(Pa)"])
def test_native_vtu_display_name_and_units_produce_one_scalar_bar_unit(
    tmp_path, unit_suffix
):
    path = _write_source_indexed_pressure_vtu(tmp_path)
    path.write_text(
        path.read_text().replace(
            'Name="pressure_1_abs"',
            f'Name="pressure_1_abs" fs_display_name="Pressure (Magnitude) {unit_suffix}" fs_units="Pa"',
        )
    )
    plotter, mesh = plot_vtu(
        path, field="pressure", source=1, part="abs", show=False, return_mesh=True
    )
    try:
        assert "Pressure (Magnitude) [Pa]" in mesh.point_data
        np.testing.assert_allclose(
            mesh.point_data["Pressure (Magnitude) [Pa]"],
            mesh.point_data["pressure_1_abs"],
        )
        assert list(plotter.scalar_bars.keys()) == ["Pressure (Magnitude) [Pa]"]
    finally:
        plotter.close()


def test_vtu_units_survive_clip_box_and_caller_plotter_stays_open(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = _write_source_indexed_pressure_vtu(tmp_path)
    path.write_text(
        path.read_text().replace(
            'Name="pressure_1_abs"', 'Name="pressure_1_abs" fs_units="Pa"'
        )
    )
    mesh = read_vtu(path)
    clipped = mesh.clip_box(mesh.bounds, invert=False)
    plotter = pv.Plotter(off_screen=True, shape=(1, 2))
    try:
        for column, dataset in enumerate((mesh, clipped)):
            plotter.subplot(0, column)
            plot_vtu(
                dataset,
                field="pressure",
                source=1,
                part="abs",
                show=False,
                plotter=plotter,
            )
            assert any("[Pa]" in title for title in plotter.scalar_bars.keys())
        # A caller's plotter is never closed by plot_vtu.
        assert plotter.render_window is not None
        assert not plotter._closed
    finally:
        plotter.close()


def test_vtu_plot_accepts_source_number_for_source_indexed_fields(tmp_path):
    path = _write_multi_source_strain_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "strain",
        part="im",
        component="zz",
        source=2,
        show=False,
        return_mesh=True,
    )

    assert "Strain ZZ (Imaginary)" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Strain ZZ (Imaginary)"],
        plotted_mesh.point_data["strain_2_im"][:, 1],
    )
    plotter.close()


def test_vtu_plot_requires_source_for_ambiguous_source_indexed_fields(tmp_path):
    path = _write_multi_source_strain_vtu(tmp_path)

    with pytest.raises(KeyError, match="ambiguous"):
        plot_vtu(
            path,
            "strain",
            part="im",
            component="zz",
            show=False,
        )


def test_vtu_abs_accepts_solver_re_im_names(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "pressure_1",
        part="abs",
        show=False,
        return_mesh=True,
    )

    assert "Pressure (Magnitude) [Pa]" in plotted_mesh.point_data
    plotter.close()


def test_vtu_part_aliases_accept_solver_re_im_names(tmp_path):
    path = _write_sample_vtu(tmp_path)

    real_plotter, real_mesh = plot_vtu(
        path,
        "pressure_1",
        part="re",
        show=False,
        return_mesh=True,
    )
    imag_plotter, imag_mesh = plot_vtu(
        path,
        "pressure_1",
        part="im",
        vmin=-1.0,
        vmax=1.0,
        show=False,
        return_mesh=True,
    )

    assert "Pressure (Real) [Pa]" in real_mesh.point_data
    assert "Pressure (Imaginary) [Pa]" in imag_mesh.point_data
    np.testing.assert_allclose(
        real_mesh.point_data["Pressure (Real) [Pa]"],
        real_mesh.point_data["pressure_1_re"],
    )
    np.testing.assert_allclose(
        imag_mesh.point_data["Pressure (Imaginary) [Pa]"],
        imag_mesh.point_data["pressure_1_im"],
    )
    real_plotter.close()
    imag_plotter.close()


def test_vtu_default_view_orients_x_right_and_depth_down(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = _write_sample_vtu(tmp_path)

    plotter, _ = plot_vtu(
        path,
        "pressure_1",
        part="re",
        show=False,
        return_mesh=True,
    )

    np.testing.assert_allclose(plotter.camera.GetViewUp(), (0.0, -1.0, 0.0))
    np.testing.assert_allclose(
        plotter.camera.GetDirectionOfProjection(),
        (0.0, 0.0, 1.0),
    )
    coordinate = pv._vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToWorld()
    coordinate.SetValue(0.0, 0.0, 0.0)
    origin = coordinate.GetComputedDisplayValue(plotter.renderer)
    coordinate.SetValue(1.0, 0.0, 0.0)
    positive_x = coordinate.GetComputedDisplayValue(plotter.renderer)
    coordinate.SetValue(0.0, 1.0, 0.0)
    positive_depth = coordinate.GetComputedDisplayValue(plotter.renderer)
    assert positive_x[0] > origin[0]
    assert positive_depth[1] < origin[1]
    plotter.close()


def test_vtu_plot_accepts_camera_zoom(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, _ = plot_vtu(
        path,
        "pressure_1",
        part="re",
        zoom=1.25,
        show=False,
        return_mesh=True,
    )

    assert plotter is not None
    plotter.close()


def test_vtu_plot_rejects_non_positive_camera_zoom(tmp_path):
    path = _write_sample_vtu(tmp_path)

    with pytest.raises(ValueError, match="zoom must be positive"):
        plot_vtu(path, "pressure_1", zoom=0.0, show=False)


def test_vtu_default_scalar_bar_is_horizontal_centered_and_wide():
    show, args = _scalar_bar_args(True, None, title="Pressure")

    assert show is True
    assert args["title"] == "Pressure"
    assert args["vertical"] is False
    assert args["position_x"] == pytest.approx(0.22)
    assert args["position_y"] == pytest.approx(0.06)
    assert args["width"] == pytest.approx(0.56)
    assert args["height"] == pytest.approx(0.08)
    # Labels only at the ends, so the centred title never sits on a label.
    assert args["n_labels"] == 2
    assert args["title_font_size"] > args["label_font_size"]


def test_vtu_scalar_bar_options_override_defaults():
    show, args = _scalar_bar_args(
        {"vertical": True, "width": 0.1},
        {"title": "Custom"},
        title="Pressure",
    )

    assert show is True
    assert args["title"] == "Custom"
    assert args["vertical"] is True
    assert args["width"] == pytest.approx(0.1)
    assert args["position_x"] == pytest.approx(0.22)


def test_vtu_part_aliases_accept_explicit_solver_array_names(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "pressure_1_im",
        part="imag",
        show=False,
        return_mesh=True,
    )

    assert "Pressure (Imaginary) [Pa]" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Pressure (Imaginary) [Pa]"],
        plotted_mesh.point_data["pressure_1_im"],
    )
    plotter.close()


def test_vtu_slice_supports_vector_components(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu_slice(
        path,
        "velocity",
        component="z",
        show=False,
        return_mesh=True,
    )

    assert "Velocity Z [m/s]" in plotted_mesh.point_data
    assert plotter is not None
    plotter.close()


def test_vtu_plot_supports_metadata_tensor_components(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "strain",
        component="rz",
        show=False,
        return_mesh=True,
    )

    assert "Strain RZ [1]" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Strain RZ [1]"],
        plotted_mesh.point_data["strain"][:, 2],
    )
    plotter.close()


def test_vtu_abs_supports_components_from_paired_real_imag_fields(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "stress",
        part="abs",
        component="xz",
        show=False,
        return_mesh=True,
    )

    assert "Stress XZ (Magnitude) [Pa]" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Stress XZ (Magnitude) [Pa]"],
        np.hypot(
            plotted_mesh.point_data["stress_re"][:, 2],
            plotted_mesh.point_data["stress_im"][:, 2],
        ),
    )
    plotter.close()


def test_vtu_plot_supports_solver_tensor_component_fallbacks(tmp_path):
    path = _write_sample_vtu(tmp_path)

    plotter, plotted_mesh = plot_vtu(
        path,
        "velocity",
        component="z",
        show=False,
        return_mesh=True,
    )

    assert "Velocity Z [m/s]" in plotted_mesh.point_data
    np.testing.assert_allclose(
        plotted_mesh.point_data["Velocity Z [m/s]"],
        plotted_mesh.point_data["velocity"][:, 2],
    )
    plotter.close()


@pytest.mark.parametrize("cell_type", ["LINE", "QUADRATIC_EDGE", "QUAD"])
def test_vtu_edge_overlay_handles_interface_and_surface_cells(cell_type):
    pv = pytest.importorskip("pyvista")
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    if cell_type == "LINE":
        points = points[:2]
    elif cell_type == "QUAD":
        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        )
    mesh = pv.UnstructuredGrid(
        np.r_[len(points), np.arange(len(points))],
        np.array([getattr(pv.CellType, cell_type)], dtype=np.uint8),
        points,
    )
    values = np.arange(mesh.n_points, dtype=float) + 1.0
    mesh.point_data["vp"] = values
    plotter = pv.Plotter(off_screen=True, window_size=(240, 180))
    try:
        _, plotted = plot_vtu(
            mesh,
            "vp",
            show_edges=True,
            scalar_bar=False,
            plotter=plotter,
            show=False,
            return_mesh=True,
        )
        np.testing.assert_allclose(plotted.point_data["vp"], values)
        assert plotted.n_cells == 1
        assert len(plotter.renderer.actors) == (2 if cell_type == "QUAD" else 1)
        pixels = plotter.screenshot(return_img=True)
        assert pixels.shape[:2] == (180, 240)
        assert np.ptp(pixels) > 0
    finally:
        plotter.close()


def test_vtu_edge_overlay_does_not_allow_empty_input():
    pv = pytest.importorskip("pyvista")
    mesh = pv.UnstructuredGrid()
    plotter = pv.Plotter(off_screen=True)
    try:
        with pytest.raises(ValueError):
            plot_vtu(mesh, show_edges=True, plotter=plotter, show=False)
    finally:
        plotter.close()


def test_gather_axis_uses_receiver_group_coordinates(tmp_path):
    import json

    import frequensolve as fs
    from frequensolve.seismic.trace_geometry import receiver_axis

    acquisition = Acquisition()
    acquisition.add_sources(kind="scalar", coords=fs.Q_([[100, 25]], "m"))
    node = fs.ReceiverNode(name="h")
    node.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(
        name="line", device=node, coords=fs.Q_([[0, 50], [100, 50], [250, 50]], "m")
    )
    simulation = tmp_path / "simulation.json"
    simulation.write_text(json.dumps({"Acquisition": acquisition.to_fs()}))
    gather = xr.DataArray(
        np.zeros((4, 3)),
        dims=["time", "receiver"],
        coords={"time": np.arange(4) * 0.01, "receiver": [1, 2, 3]},
        attrs={"simulation": str(simulation), "receiver_group": "line", "source_id": 1},
    )

    axis = receiver_axis(gather)
    np.testing.assert_allclose(axis.values, [0.0, 100.0, 250.0])
    assert axis.coordinate_index == 0
    assert axis.label == "X [m]"
    source = gather.fs.source_coordinates
    np.testing.assert_allclose(source.to("km").magnitude, [0.1, 0.025])


@pytest.mark.parametrize(
    "stored, requested", [("vp", "Vp"), ("Vp", "vp"), ("Subdomain", "Rank")]
)
def test_vtu_property_lookup_ignores_case_and_reads_the_former_rank_name(
    stored, requested
):
    pv = pytest.importorskip("pyvista")
    mesh = pv.ImageData(dimensions=(3, 3, 1)).cast_to_unstructured_grid()
    mesh.cell_data[stored] = np.arange(mesh.n_cells, dtype=float)
    plotter = pv.Plotter(off_screen=True)
    try:
        _, plotted = plot_vtu(
            mesh, requested, show=False, plotter=plotter, return_mesh=True
        )
        np.testing.assert_allclose(
            plotted.cell_data[stored], np.arange(mesh.n_cells, dtype=float)
        )
    finally:
        plotter.close()


def _graded_strip(pv, value, name="pressure_1_re"):
    """A 2D strip with ``value(points)``: 400 small quads on [0, 1] x [0, 1], 10 large ones on [1, 11].

    The small cells cover 1/11 of the area but hold most of the points, as the
    graded cells around a source do.
    """

    blocks = []
    for x0, x1, nx, ny in [(0.0, 1.0, 20, 20), (1.0, 11.0, 10, 1)]:
        grid = pv.RectilinearGrid(
            np.linspace(x0, x1, nx + 1), np.linspace(0.0, 1.0, ny + 1), [0.0]
        )
        blocks.append(grid.cast_to_unstructured_grid())
    mesh = blocks[0].merge(blocks[1])
    mesh.point_data[name] = value(mesh.points)
    return mesh


def _fine_or_coarse(fine, coarse):
    """Values ``fine`` inside the small cells (x < 0.99) and ``coarse(points)`` elsewhere."""

    return lambda p: np.where(p[:, 0] < 0.99, fine, coarse(p))


def test_vtu_clim_percentile_weights_values_by_area():
    pv = pytest.importorskip("pyvista")
    mesh = _graded_strip(
        pv,
        _fine_or_coarse(
            10.0, lambda p: np.where(p[:, 0] > 6.0, 1.0, -1.0) * (p[:, 0] - 1.0) / 10.0
        ),
    )
    point_limit = float(np.percentile(np.abs(mesh["pressure_1_re"]), 98))
    assert point_limit == pytest.approx(
        10.0
    )  # the small cells decide a point percentile

    low, high = vtu_clim(mesh, "pressure", percentile=80)
    assert (low, high) == pytest.approx((-high, high))  # signed field: symmetric
    assert 0.5 < high < 1.0  # the large cells, 91 % of the area, decide

    plotter, _ = plot_vtu(
        mesh, "pressure", clim_percentile=80, show=False, return_mesh=True
    )
    try:
        mapper = plotter.renderer.actors[next(iter(plotter.renderer.actors))].mapper
        assert mapper.scalar_range == pytest.approx((low, high))
    finally:
        plotter.close()


def test_vtu_clim_percentile_of_a_positive_field_starts_at_its_minimum():
    pv = pytest.importorskip("pyvista")
    mesh = _graded_strip(
        pv, _fine_or_coarse(5000.0, lambda p: 1500.0 + 100.0 * p[:, 0]), name="vp"
    )

    low, high = vtu_clim(mesh, "vp", percentile=50)
    assert low == pytest.approx(1600.0)  # the smallest value, at x = 1
    assert 1600.0 < high < 2600.0


def test_vtu_clim_percentile_follows_component_part_and_window():
    pv = pytest.importorskip("pyvista")
    mesh = _graded_strip(pv, _fine_or_coarse(100.0, lambda p: np.full(len(p), 2.0)))
    signed = np.where(mesh.points[:, 0] < 6.0, -1.0, 1.0)
    real = mesh["pressure_1_re"]
    mesh.point_data["velocity_1_re"] = np.column_stack([3.0 * real, signed * real])
    mesh.point_data["velocity_1_im"] = np.column_stack([real, 7.0 * signed * real])
    mesh.point_data.remove("pressure_1_re")

    assert vtu_clim(mesh, "velocity", component="x", percentile=90) == pytest.approx(
        (6.0, 6.0)
    )
    assert vtu_clim(mesh, "velocity", component="z", percentile=90) == pytest.approx(
        (-2.0, 2.0)
    )
    assert vtu_clim(
        mesh, "velocity", component="z", part="imag", percentile=90
    ) == pytest.approx((-14.0, 14.0))
    # A window over the small cells sees only their values.
    window = vtu_clim(
        mesh, "velocity", component="z", percentile=90, bounds=(0.0, 0.9, 0.0, 1.0)
    )
    assert window == pytest.approx((-100.0, -100.0))  # all negative there: (-p, max)


def test_vtu_plot_rejects_percentile_with_explicit_limits(tmp_path):
    path = _write_sample_vtu(tmp_path)
    with pytest.raises(ValueError, match="clim_percentile"):
        plot_vtu(path, "pressure_1", clim=(0.0, 1.0), clim_percentile=98, show=False)


def _write_real_only_velocity_vtu(tmp_path, *, with_imaginary):
    pv = pytest.importorskip("pyvista")
    grid = pv.RectilinearGrid(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3), [0.0])
    mesh = grid.cast_to_unstructured_grid()
    mesh.point_data["velocity_1_re"] = np.column_stack(
        [np.arange(mesh.n_points), -np.arange(mesh.n_points)]
    ).astype(float)
    names = ["velocity_1_re"]
    if with_imaginary:
        mesh.point_data["velocity_1_im"] = 2.0 * mesh.point_data["velocity_1_re"]
        names.append("velocity_1_im")
    path = tmp_path / ("frequency.vtu" if with_imaginary else "transient.vtu")
    mesh.save(path, binary=False)
    text = path.read_text()
    for name, part in zip(names, ["Real", "Imaginary"]):
        text = text.replace(
            f'Name="{name}"',
            f'Name="{name}" fs_display_name="Velocity ({part}) [mm/s]" fs_units="mm/s" '
            'fs_components="x,z"',
        )
    path.write_text(text)
    return path


def test_vtu_title_omits_real_for_real_transient_fields(tmp_path):
    path = _write_real_only_velocity_vtu(tmp_path, with_imaginary=False)

    plotter, mesh = plot_vtu(
        path, "velocity", component="z", show=False, return_mesh=True
    )
    try:
        assert list(plotter.scalar_bars.keys()) == ["Velocity Z [mm/s]"]
        np.testing.assert_allclose(
            mesh["Velocity Z [mm/s]"], mesh["velocity_1_re"][:, 1]
        )
    finally:
        plotter.close()


def test_plot_vtu_reads_real_transient_samples_without_a_part_suffix():
    pv = pytest.importorskip("pyvista")
    mesh = pv.ImageData(dimensions=(3, 3, 1)).cast_to_unstructured_grid()
    values = np.linspace(-1.0, 1.0, mesh.n_points)
    mesh.point_data["pressure_1"] = values
    plotter = pv.Plotter(off_screen=True)
    try:
        for part, expected in (("real", values), ("abs", np.abs(values))):
            _, plotted = plot_vtu(
                mesh.copy(),
                "pressure",
                part=part,
                show=False,
                plotter=plotter,
                return_mesh=True,
            )
            name = plotted.active_scalars_name
            np.testing.assert_allclose(plotted.point_data[name], expected)
    finally:
        plotter.close()


def _write_planar_pvtu(tmp_path):
    pv = pytest.importorskip("pyvista")
    mesh = pv.ImageData(
        dimensions=(5, 3, 1), spacing=(100.0, 50.0, 1.0)
    ).cast_to_unstructured_grid()
    mesh.point_data["vp"] = np.linspace(1500.0, 3000.0, mesh.n_points)
    piece = tmp_path / "mesh_0.vtu"
    mesh.save(piece, binary=False)
    text = piece.read_text().replace('Name="vp"', 'Name="vp" fs_units="m/s"')
    piece.write_text(text)
    points_type = text.split("<Points>")[1].split('type="')[1].split('"')[0]
    header = tmp_path / "mesh.pvtu"
    header.write_text(
        '<?xml version="1.0"?>\n'
        '<VTKFile type="PUnstructuredGrid" version="1.0" byte_order="LittleEndian">\n'
        '  <PUnstructuredGrid GhostLevel="0">\n'
        '    <PPointData><PDataArray type="Float64" Name="vp"/></PPointData>\n'
        f'    <PPoints><PDataArray type="{points_type}" NumberOfComponents="3"/></PPoints>\n'
        '    <Piece Source="mesh_0.vtu"/>\n'
        "  </PUnstructuredGrid>\n"
        "</VTKFile>\n"
    )
    return header


def test_plot_vtu_reads_pvtu_and_frames_a_panel(tmp_path):
    pv = pytest.importorskip("pyvista")
    from frequensolve.plotting.vtu import _vtu_metadata

    path = _write_planar_pvtu(tmp_path)
    mesh = read_vtu(path)
    assert mesh.n_points == 15
    assert _vtu_metadata(mesh)["point"]["vp"]["units"] == "m/s"

    plotter = pv.Plotter(shape=(1, 2), window_size=(800, 300), off_screen=True)
    try:
        for column, exaggeration in enumerate((1.0, 4.0)):
            plotter.subplot(0, column)
            before = len(plotter.renderer.actors)
            plot_vtu(
                path,
                "vp",
                plotter=plotter,
                show=False,
                bounds=[0.1, 0.3, 0.0, 0.1] * u.km,
                vertical_exaggeration=exaggeration,
                points={"sources": [[150.0, 25.0]], "receivers": [[0.1, 0.05]] * u.km},
                title="panel",
                scalar_bar=False,
            )
            # mesh, two point sets and the title
            assert len(plotter.renderer.actors) == before + 4
            assert plotter.camera.parallel_projection
            assert plotter.renderer.scale[1] == exaggeration
        # The caller's plotter is still open for more panels.
        plotter.subplot(0, 0)
        plotter.add_text("still open")
    finally:
        plotter.close()


def test_vtu_title_keeps_part_for_complex_frequency_fields(tmp_path):
    path = _write_real_only_velocity_vtu(tmp_path, with_imaginary=True)

    for part, title in [
        ("real", "Velocity Z (Real) [mm/s]"),
        ("imag", "Velocity Z (Imaginary) [mm/s]"),
    ]:
        plotter, _ = plot_vtu(
            path, "velocity", component="z", part=part, show=False, return_mesh=True
        )
        try:
            assert list(plotter.scalar_bars.keys()) == [title]
        finally:
            plotter.close()


def test_vtu_title_keeps_the_source_of_a_multi_source_display_name(tmp_path):
    path = _write_real_only_velocity_vtu(tmp_path, with_imaginary=True)
    path.write_text(
        path.read_text().replace("Velocity (Real)", "Velocity (Source 2, Real)")
    )

    plotter, _ = plot_vtu(path, "velocity", component="x", show=False, return_mesh=True)
    try:
        assert list(plotter.scalar_bars.keys()) == [
            "Velocity (Source 2) X (Real) [mm/s]"
        ]
    finally:
        plotter.close()


def _display_xy(plotter, point):
    pv = pytest.importorskip("pyvista")
    coordinate = pv._vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToWorld()
    coordinate.SetValue(*point)
    return np.asarray(coordinate.GetComputedDisplayValue(plotter.renderer), dtype=float)


def test_vtu_bounds_crop_and_frame_a_window_above_the_scalar_bar():
    pv = pytest.importorskip("pyvista")
    mesh = _graded_strip(pv, lambda p: p[:, 0])
    width, height = 600, 400
    plotter = pv.Plotter(off_screen=True, window_size=(width, height))
    try:
        result = plot_vtu(
            mesh,
            "pressure",
            bounds=(2.0, 5.0, 0.0, 1.0),
            vertical_exaggeration=2.0,
            plotter=plotter,
            show=False,
            return_mesh=True,
        )
        _, shown = result
        assert (
            shown.bounds[0] >= 1.0 and shown.bounds[1] <= 6.0
        )  # whole cells reaching into x in [2, 5]
        assert plotter.camera.parallel_projection
        np.testing.assert_allclose(plotter.scale, [1.0, 2.0, 1.0])
        # The drawing is cut at the window; the whole cells stay in the data.
        for actor in plotter.renderer.actors.values():
            if hasattr(actor, "mapper") and actor.mapper is not None:
                assert actor.mapper.GetClippingPlanes().GetNumberOfItems() == 4
        plotter.render()
        corners = [
            _display_xy(plotter, (x, 2.0 * z, 0.0))
            for x in (2.0, 5.0)
            for z in (0.0, 1.0)
        ]
        corners = np.array(corners)
        bar_top = (0.06 + 0.08) * height
        assert corners[:, 0].min() >= 0.0 and corners[:, 0].max() <= width
        assert corners[:, 1].min() > bar_top and corners[:, 1].max() <= height
        # The window fills the free height: only a small margin is left.
        assert np.ptp(corners[:, 1]) > 0.8 * (height - bar_top - 0.07 * height)
    finally:
        plotter.close()


def test_vtu_plot_leaves_a_callers_plotter_open(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = _write_sample_vtu(tmp_path)
    plotter = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(400, 200))
    try:
        for column in range(2):
            plotter.subplot(0, column)
            assert plot_vtu(path, "pressure_1", plotter=plotter, show=False) is None
        assert plotter.screenshot(return_img=True).shape[:2] == (200, 400)
    finally:
        plotter.close()


def test_vtu_bounds_reject_an_empty_window(tmp_path):
    path = _write_sample_vtu(tmp_path)
    with pytest.raises(ValueError, match="bounds"):
        plot_vtu(path, "pressure_1", bounds=(5.0, 6.0, 5.0, 6.0, 5.0, 6.0), show=False)


def _write_grid_vtr(tmp_path, layout="xz", coordinate_units=None):
    """A 2D grid output as Sauce writes it, depth in z (``"xz"``, older solvers)
    or in the second coordinate (``"xy"``, like 2D VTU), optionally with
    ``fs_units`` on the coordinate arrays (coordinates are then in those units).
    """

    pv = pytest.importorskip("pyvista")
    scale = 1.0 if coordinate_units is None else (1 * u.m).to(coordinate_units).m
    x = np.linspace(0.0, 2000.0, 41) * scale
    z = np.linspace(0.0, 1000.0, 21) * scale
    if layout == "xz":
        grid = pv.RectilinearGrid(x, np.array([0.0]), z)
        depth = grid.points[:, 2] / scale
    else:
        grid = pv.RectilinearGrid(x, z, np.array([0.0]))
        depth = grid.points[:, 1] / scale
    grid.point_data["vp"] = np.where(depth < 400.0, 1500.0, 3000.0).astype(np.float32)
    grid.point_data["pressure_1_re"] = np.cos(grid.points[:, 0] / 200.0).astype(
        np.float32
    )
    grid.point_data["pressure_1_im"] = np.sin(grid.points[:, 0] / 200.0).astype(
        np.float32
    )
    path = tmp_path / "grid_00000.vtr"
    grid.save(path, binary=False)
    text = path.read_text()
    for name, extra in [
        ("vp", 'fs_display_name="Vp [m/s]" fs_units="m/s"'),
        ("pressure_1_re", 'fs_display_name="Pressure (Real) [Pa]" fs_units="Pa"'),
        ("pressure_1_im", 'fs_display_name="Pressure (Imaginary) [Pa]" fs_units="Pa"'),
    ]:
        text = text.replace(f'Name="{name}"', f'Name="{name}" {extra}')
    if coordinate_units is not None:
        head, rest = text.split("<Coordinates>")
        coords, tail = rest.split("</Coordinates>")
        coords = coords.replace(
            "<DataArray ", f'<DataArray fs_units="{coordinate_units}" '
        )
        text = f"{head}<Coordinates>{coords}</Coordinates>{tail}"
    path.write_text(text)
    return path


@pytest.mark.parametrize("layout", ["xz", "xy"])
def test_vtu_helpers_read_and_plot_grid_vtr_outputs_in_x_depth(tmp_path, layout):
    pv = pytest.importorskip("pyvista")
    path = _write_grid_vtr(tmp_path, layout)

    mesh = read_vtu(path)
    # The file's own layout is kept on reading.
    assert mesh.dimensions == ((41, 1, 21) if layout == "xz" else (41, 21, 1))
    assert vtu_fields(path) == ["vp", "pressure_1_re", "pressure_1_im"]

    plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
    try:
        _, shown = plot_vtu(
            path,
            "vp",
            bounds=(500.0, 1500.0, 200.0, 800.0),
            plotter=plotter,
            show=False,
            return_mesh=True,
        )
        assert list(plotter.scalar_bars.keys()) == ["Vp [m/s]"]
        # Depth moves to the second coordinate, as in 2D domain outputs.
        assert np.ptp(shown.points[:, 2]) == 0
        assert shown.bounds[2] <= 200.0 and shown.bounds[3] >= 800.0
        plotter.render()
        shallow = _display_xy(plotter, (1000.0, 250.0, 0.0))
        deep = _display_xy(plotter, (1000.0, 750.0, 0.0))
        assert shallow[1] > deep[1]  # depth increases down the picture
        pixels = plotter.screenshot(return_img=True)
        assert np.ptp(pixels[: int(0.7 * 300)]) > 0  # the panel is not empty
    finally:
        plotter.close()

    assert vtu_clim(path, "pressure", percentile=100) == pytest.approx(
        (-1.0, 1.0), abs=1e-3
    )
    plotter, _ = plot_vtu(path, "pressure", show=False, return_mesh=True)
    try:
        assert list(plotter.scalar_bars.keys()) == ["Pressure (Real) [Pa]"]
    finally:
        plotter.close()


@pytest.mark.parametrize("layout", ["xz", "xy"])
def test_vtu_bounds_and_points_follow_the_coordinate_units_the_file_records(
    tmp_path, layout
):
    pv = pytest.importorskip("pyvista")
    path = _write_grid_vtr(tmp_path, layout, coordinate_units="km")

    window = [(0.5, 1.5, 0.2, 0.8), [500.0, 1500.0, 200.0, 800.0] * u.m]
    for bounds in window:  # bare numbers are in the file's km; Pint converts
        plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
        try:
            before = len(plotter.renderer.actors)
            _, shown = plot_vtu(
                path,
                "vp",
                bounds=bounds,
                points={"sources": [[1000.0, 0.0]] * u.m, "receivers": [[1.2, 0.0]]},
                plotter=plotter,
                show=False,
                return_mesh=True,
            )
            assert np.ptp(shown.points[:, 2]) == 0
            assert shown.bounds[0] <= 0.5 and shown.bounds[1] >= 1.5
            assert shown.bounds[1] < 2.0 and shown.bounds[3] < 1.0  # cropped, km
            sources = [
                actor
                for actor in list(plotter.renderer.actors.values())[before:]
                if getattr(actor, "mapper", None) is not None
                and actor.mapper.dataset is not None
                and actor.mapper.dataset.n_points == 1
            ]
            np.testing.assert_allclose(
                sorted(actor.mapper.dataset.points[0, 0] for actor in sources),
                [1.0, 1.2],
            )
        finally:
            plotter.close()
    assert vtu_clim(path, "vp", bounds=window[1]) == vtu_clim(
        path, "vp", bounds=window[0]
    )


def test_read_vtu_rejects_other_file_types(tmp_path):
    with pytest.raises(ValueError, match=r"\.vtr"):
        read_vtu(tmp_path / "traces.h5")


def test_vtu_plot_draws_curved_cells_with_fine_chords():
    pv = pytest.importorskip("pyvista")
    # One biquadratic quad with a bulging top edge.
    points = np.array(
        [
            [0, 0, 0],
            [2, 0, 0],
            [2, 2, 0],
            [0, 2, 0],
            [1, 0, 0],
            [2, 1, 0],
            [1, 2.5, 0],
            [0, 1, 0],
            [1, 1.2, 0],
        ],
        dtype=float,
    )
    mesh = pv.UnstructuredGrid(
        np.r_[9, np.arange(9)],
        np.array([pv.CellType.BIQUADRATIC_QUAD], np.uint8),
        points,
    )
    mesh.point_data["vp"] = points[:, 1]
    plotter = pv.Plotter(off_screen=True)
    try:
        _, shown = plot_vtu(mesh, "vp", plotter=plotter, show=False, return_mesh=True)
        assert shown.n_cells == 1  # the returned mesh keeps the cell
        drawn = next(iter(plotter.renderer.actors.values())).mapper.dataset
        assert drawn.n_cells >= 2 * 8 * 8  # eight chords per curved edge
    finally:
        plotter.close()
