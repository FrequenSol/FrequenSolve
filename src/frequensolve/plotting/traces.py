"""Plotting helpers for trace arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from frequensolve._optional import optional_dependency_error
from frequensolve.plotting._panels import panel_shape
from frequensolve.plotting.analysis import compute_timelag, phase_velocity_transform
from frequensolve.plotting.animate import animate_gather, animate_wavefield
from frequensolve.seismic.trace_geometry import (
    AxisInfo,
    _receiver_grid_display_shape,
    _selected_frequency_value,
    as_trace_array,
    coordinate_label,
    coordinate_values,
    ensure_monotonic,
    receiver_axis,
    require_dims,
    select_time,
    to_numpy,
    trace_values,
    wavefield_grid_display,
)

__all__ = [
    "plot_gather",
    "animate_gather",
    "animate_wavefield",
    "diff_gathers",
    "plot_xf",
    "plot_wavefield",
    "plot_cf",
    "plot_timelag",
]


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "Seismic plotting",
            extra="visual",
            dependencies=("matplotlib",),
            error=exc,
        ) from exc

    return plt


def _amplitude_limit(values: np.ndarray, limit: Any | None) -> float:
    if limit is not None:
        scalar = to_numpy(limit.data if isinstance(limit, xr.DataArray) else limit)
        if scalar.size != 1:
            raise ValueError("A must be a scalar")
        value = float(scalar.reshape(-1)[0])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                "A must be finite and positive. For gaps use clip_percentile."
            )
        return value
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    maximum = float(np.nanmax(np.abs(finite)))
    return maximum if maximum > 0 else 1.0


def _clip_options(A: Any | None, clip_percentile: float | None) -> None:
    if clip_percentile is not None:
        if A is not None:
            raise ValueError("Pass either A or clip_percentile, not both")
        if not 0.0 < float(clip_percentile) <= 100.0:
            raise ValueError("clip_percentile must be in (0, 100]")


def _percentile_limit(values: np.ndarray, percentile: float) -> float:
    magnitude = np.abs(np.asarray(values))
    finite = magnitude[np.isfinite(magnitude)]
    if finite.size == 0:
        return 1.0
    limit = float(np.percentile(finite, float(percentile)))
    return limit if limit > 0 else _amplitude_limit(finite, None)


def _time_coordinate_units(trace: xr.DataArray) -> str:
    if "time" in trace.coords and trace.coords["time"].attrs.get("units"):
        return str(trace.coords["time"].attrs["units"])
    return str(trace.attrs.get("time_units") or "s")


def _time_limit(trace: xr.DataArray, value: Any) -> Any:
    """Return a time limit in the gather's time units (quantities converted)."""

    from frequensolve.units import is_quantity

    if value is None or not is_quantity(value):
        return value
    return float(value.to(_time_coordinate_units(trace)).magnitude)


_TIME_DISPLAY_UNITS = ("s", "ms", "us", "ns", "min", "h")


def _time_axis(
    trace: xr.DataArray, *, T_scale: float = 1.0, time_units: Any = None
) -> tuple[np.ndarray, str]:
    """Return displayed time values and their axis label.

    ``time_units`` converts the time coordinate (seconds unless its ``units``
    attribute says otherwise). Otherwise ``T_scale`` multiplies it and the
    label names the resulting unit, e.g. ``"Time [ms]"`` for ``T_scale=1e3``.
    """

    from frequensolve.units import Q_, unit_expression

    values = coordinate_values(trace, "time", require_numeric=True)
    coord = trace.coords["time"] if "time" in trace.coords else None
    name = (coord.attrs.get("long_name") if coord is not None else None) or "Time"
    stored = coord.attrs.get("units") if coord is not None else None
    base = str(stored or trace.attrs.get("time_units") or "s")
    if time_units is not None:
        if T_scale != 1.0:
            raise ValueError("Pass either T_scale or time_units, not both")
        label = unit_expression(time_units)
        factor = float(Q_(1.0, base).to(label).magnitude)
        return values * factor, f"{name} [{label}]"
    if T_scale == 1.0:
        return values, f"{name} [{stored}]" if stored else str(name)
    for candidate in _TIME_DISPLAY_UNITS:
        try:
            factor = float(Q_(1.0, base).to(candidate).magnitude)
        except Exception:
            continue
        if np.isclose(factor, T_scale, rtol=1e-9):
            return values * T_scale, f"{name} [{candidate}]"
    return values * T_scale, f"{name} [{1.0 / T_scale:g} {base}]"


def _finalize_figure(fig, *, save: str | Path | None, show: bool) -> None:
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    if show:
        _pyplot().show()


def _image_extent(x: np.ndarray, y: np.ndarray) -> list[float]:
    return [float(x[0]), float(x[-1]), float(y[-1]), float(y[0])]


def _image_extent_for_origin(
    x: np.ndarray,
    y: np.ndarray,
    *,
    origin: str,
) -> list[float]:
    if origin == "upper":
        return _image_extent(x, y)
    return [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]


def _grid_display(
    trace: xr.DataArray,
    *,
    x: str | None = None,
    y: str | None = None,
):
    return wavefield_grid_display(trace, x=x, y=y)


def _prepare_time_gather(
    trace: xr.DataArray,
    *,
    T_max: float | None = None,
    Tf: float | None = None,
) -> xr.DataArray:
    trace = as_trace_array(trace, caller="plot_gather")
    if "time" not in trace.dims and "frequency" in trace.dims:
        raise ValueError(
            "plot_gather expects time-domain traces. Use traces.td(...) before "
            "plot_gather, or use plot_xf(...) for frequency-domain traces."
        )
    trace = select_time(trace, _time_limit(trace, T_max if T_max is not None else Tf))
    require_dims(trace, "time", "receiver")
    trace = trace.transpose("time", "receiver")
    time = coordinate_values(trace, "time", require_numeric=True)
    ensure_monotonic(time, name="time")
    return trace


def _prepare_frequency_gather(trace: xr.DataArray) -> xr.DataArray:
    trace = as_trace_array(trace)
    require_dims(trace, "frequency", "receiver")
    trace = trace.transpose("frequency", "receiver")
    frequency = coordinate_values(trace, "frequency", require_numeric=True)
    ensure_monotonic(frequency, name="frequency")
    return trace


def _prepare_frequency_wavefield(
    trace: xr.DataArray,
) -> tuple[xr.DataArray, float | None]:
    if not isinstance(trace, xr.DataArray):
        raise TypeError("plot_wavefield expects an xarray.DataArray")
    require_dims(trace, "receiver")
    if "frequency" in trace.dims:
        if trace.sizes["frequency"] != 1:
            raise ValueError(
                "plot_wavefield expects frequency-domain wavefields to contain "
                "exactly one frequency"
            )
        trace = trace.isel(frequency=0)
    frequency_value = _selected_frequency_value(trace)
    trace = as_trace_array(trace, caller="plot_wavefield")
    require_dims(trace, "receiver")
    if trace.dims != ("receiver",):
        remaining = ", ".join(repr(dim) for dim in trace.dims if dim != "receiver")
        raise ValueError(
            "plot_wavefield expects one selected wavefield component/source; "
            f"remaining dimension(s): {remaining}"
        )
    return trace.transpose("receiver"), frequency_value


def _frequency_wavefield_grid(
    trace: xr.DataArray,
    *,
    x: str | None = None,
    y: str | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    shape = _receiver_grid_display_shape(trace, caller="plot_wavefield")
    values = trace_values(trace, complex_=True).reshape(*shape)
    display = _grid_display(trace, x=x, y=y)
    if display is None and (x is not None or y is not None):
        raise ValueError("plot_wavefield x/y selectors require a 2D named grid")
    if display is not None and display.get("transpose", False):
        values = values.T
    return values, display


def _complex_mode_values(
    values_complex: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, bool]:
    if mode == "real":
        return values_complex.real, True
    if mode == "imag":
        return values_complex.imag, True
    if mode == "abs":
        return np.abs(values_complex), False
    raise ValueError("mode must be 'real', 'imag', or 'abs'")


def _apply_font_size(fontsize: float | None) -> None:
    if fontsize is not None:
        _pyplot().rcParams.update({"font.size": fontsize})


def _figure_axis(
    ax,
    *,
    figsize: tuple[float, float],
    fontsize: float | None,
):
    plt = _pyplot()
    _apply_font_size(fontsize)
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def _image_clim(
    values: np.ndarray,
    limit: Any | None,
    *,
    symmetric: bool,
) -> tuple[float, float]:
    amplitude = _amplitude_limit(values, limit)
    return (-amplitude if symmetric else 0.0, amplitude)


def _imshow(
    ax,
    values: np.ndarray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    origin: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
    aspect: str | float,
    interpolation: str,
    **imshow_kwargs: Any,
):
    return ax.imshow(
        values,
        origin=origin,
        cmap=cmap,
        extent=_image_extent_for_origin(x, y, origin=origin),
        vmin=vmin,
        vmax=vmax,
        aspect=aspect,
        interpolation=interpolation,
        **imshow_kwargs,
    )


def _decorate_image(
    fig,
    ax,
    image,
    *,
    title: str | None = None,
    grid: bool = False,
    colorbar: bool = False,
) -> None:
    if title is not None:
        ax.set_title(title)
    if colorbar:
        fig.colorbar(image, ax=ax)
    if grid:
        ax.grid(True)


def _gather_axis(
    trace: xr.DataArray, *, units: str, coord: str | None = None
) -> AxisInfo:
    """Use trace order when the projected line folds back on itself."""
    axis = receiver_axis(trace, units=units, coord=coord)
    if coord is None and axis.values.size > 1:
        steps = np.diff(axis.values.astype(float))
        if not (np.all(steps > 0) or np.all(steps < 0)):
            # Image extents use the first and last positions, which may
            # coincide on a ring or a curved fibre. Never reorder traces.
            return receiver_axis(trace, coord="receiver")
    return axis


def plot_gather(
    trace: xr.DataArray | Mapping[str, xr.DataArray],
    *,
    ax=None,
    ncols: int | None = None,
    A: float | None = None,
    units: str = "",
    cmap: str = "Greys",
    figsize: tuple[float, float] | None = None,
    fontsize: float | None = 12,
    Tf: float | None = None,
    T_max: float | None = None,
    T_scale: float = 1.0,
    aspect: str | float = "auto",
    interpolation: str = "bilinear",
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    grid: bool = False,
    colorbar: bool = False,
    clip_percentile: float | None = None,
    receiver_coord: str | None = None,
    time_units: Any = None,
    **imshow_kwargs: Any,
):
    """Plot a time-domain trace gather.

    Each gather must have ``time`` and ``receiver`` dimensions. A mapping
    of panel titles to gathers returns a flat array of axes in input order.
    Use ``A`` for a common amplitude scale or ``clip_percentile`` to scale
    each panel independently. For a single gather the function
    returns ``(fig, ax)`` and never mutates the input trace. When a non-singleton
    ``wavenumber`` dimension is present, every slice is shown in a labeled panel
    with a shared amplitude range, and the return value is ``(fig, axes)`` where
    ``axes`` is a one-dimensional array. In that case, ``ax`` may supply one axis
    per wavenumber. The panels preserve k-domain values; no spatial inverse
    transform or averaging is performed.

    The receiver axis shows the receiver position that varies most along the
    gather (``x``, ``y`` or ``z``, with its units), or the coordinate named by
    ``receiver_coord``. If the inferred position doubles back along the line,
    the axis uses receiver order. For a ring or curved fibre, supply a
    coordinate such as azimuth or distance along the fibre.

    Example:
        >>> fs.plot_gather(gather, cmap="gray", clip_percentile=97, aspect=1.5,
        ...                time_units="ms")

    Args:
        trace: Time-domain gather or a mapping of titles to gathers.
        ax: Optional Matplotlib axes, or one axis per panel.
        ncols: Number of panel columns when creating axes. Defaults to one row.
        A: Optional symmetric amplitude limit. Defaults to the largest
            absolute amplitude.
        units: Receiver axis display units label.
        cmap: Matplotlib colormap.
        figsize: Figure size when creating axes.
        fontsize: Optional global font size.
        Tf: Deprecated alias for ``T_max``.
        T_max: Optional final time to show, in the time coordinate's units or
            as a time quantity.
        T_scale: Time-axis display scale factor; the axis label names the
            resulting unit (``"Time [ms]"`` for ``1e3`` on a time axis in
            seconds).
        aspect: Image aspect setting.
        interpolation: Image interpolation method.
        title: Optional axes title (figure title for panels).
        save: Optional output image path.
        show: Whether to show the figure.
        grid: Whether to draw grid lines.
        colorbar: Whether to add a colorbar.
        clip_percentile: Optional percentile in ``(0, 100]`` of the absolute
            amplitude used as the symmetric color limit, shared by
            all wavenumber panels. Mutually exclusive with ``A``.
        receiver_coord: Optional coordinate along ``receiver`` to label the
            receiver axis, such as ``"x"``, ``"z"``, ``"distance"`` (DAS) or
            ``"receiver"`` for receiver numbers.
        time_units: Optional time display units, such as ``"ms"``; exclusive
            with ``T_scale``.
        **imshow_kwargs: Additional image keyword arguments.

    Returns:
        ``(fig, ax)``, or ``(fig, axes)`` for titled or wavenumber panels.
    """

    _clip_options(A, clip_percentile)
    panels = True
    names: list[str | None]
    amplitude = A
    if isinstance(trace, Mapping):
        named = True
        names = list(trace)
        gathers = [
            _prepare_time_gather(value, T_max=T_max, Tf=Tf) for value in trace.values()
        ]
    else:
        named = False
        trace = as_trace_array(trace, caller="plot_gather")
        if "wavenumber" not in trace.dims:
            panels = False
            names = [title]
            gathers = [_prepare_time_gather(trace, T_max=T_max, Tf=Tf)]
        else:
            if "wavenumber" not in trace.coords:
                raise ValueError(
                    "Wavenumber gathers require explicit wavenumber coordinates"
                )
            wavenumbers = coordinate_values(trace, "wavenumber", require_numeric=True)
            if not len(wavenumbers) or not np.all(np.isfinite(wavenumbers)):
                raise ValueError("Wavenumber coordinates must be nonempty and finite")
            gathers = [
                _prepare_time_gather(trace.isel(wavenumber=i), T_max=T_max, Tf=Tf)
                for i in range(len(wavenumbers))
            ]
            stacked = np.stack([trace_values(gather) for gather in gathers])
            amplitude = (
                _percentile_limit(stacked, clip_percentile)
                if clip_percentile is not None
                else _amplitude_limit(stacked, A)
            )
            label = coordinate_label(trace, "wavenumber", "Wavenumber")
            names = [f"{label} = {value:g}" for value in wavenumbers]
            clip_percentile = None
    if panels:
        rows, cols = panel_shape(len(gathers), ncols)
        _apply_font_size(fontsize)
        if ax is None:
            fig, axes = _pyplot().subplots(
                rows,
                cols,
                figsize=figsize or (5 * cols, 4 * rows),
                squeeze=False,
                sharex=not named,
                sharey=not named,
                layout="constrained" if named else None,
            )
            axes = axes.ravel()
            for extra in axes[len(gathers) :]:
                extra.remove()
            axes = axes[: len(gathers)]
        else:
            axes = np.asarray(ax, dtype=object).reshape(-1)
            if len(axes) != len(gathers):
                raise ValueError(
                    "Provide one axis per gather"
                    if named
                    else "Provide one axis per wavenumber"
                )
            fig = axes[0].figure
            if any(axis.figure is not fig for axis in axes):
                raise ValueError("Panel axes must belong to the same figure")
        if title is not None:
            fig.suptitle(title)
    else:
        if ncols is not None:
            raise ValueError("ncols requires multiple gathers or wavenumbers")
        fig, ax = _figure_axis(ax, figsize=figsize or (5, 5), fontsize=fontsize)
        axes = [ax]
    for ax, name, trace in zip(axes, names, gathers):
        values = trace_values(trace)
        x_axis = _gather_axis(trace, units=units, coord=receiver_coord)
        time, time_label = _time_axis(trace, T_scale=T_scale, time_units=time_units)
        limit = (
            _percentile_limit(values, clip_percentile)
            if clip_percentile is not None
            else amplitude
        )
        vmin, vmax = _image_clim(values, limit, symmetric=True)

        image = _imshow(
            ax,
            values,
            origin="upper",
            cmap=cmap,
            x=x_axis.values,
            y=time,
            vmin=vmin,
            vmax=vmax,
            aspect=aspect,
            interpolation=interpolation,
            **imshow_kwargs,
        )
        ax.set_xlabel(x_axis.label)
        ax.set_ylabel(time_label)
        _decorate_image(fig, ax, image, title=name, grid=grid, colorbar=colorbar)

    _finalize_figure(fig, save=save, show=show)
    return fig, axes if panels else axes[0]


def diff_gathers(
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    ax=None,
    A: float | None = None,
    units: str = "",
    cmap: str = "Greys",
    figsize: tuple[float, float] | None = None,
    fontsize: float | None = 12,
    Tf: float | None = None,
    T_max: float | None = None,
    T_scale: float = 1.0,
    aspect: str | float = "auto",
    interpolation: str = "bilinear",
    amplify_diff: float = 1.0,
    titles: Sequence[str] = ("Baseline", "Monitor", "Difference"),
    title: str | None = None,
    stack: str = "horizontal",
    save: str | Path | None = None,
    show: bool = False,
    grid: bool = False,
    colorbar: bool = False,
    clip_percentile: float | None = None,
    receiver_coord: str | None = None,
    time_units: Any = None,
    **imshow_kwargs: Any,
):
    """Plot baseline, monitor, and difference gathers on one color scale.

    The three panels share one symmetric color limit: ``A`` when given; with
    ``clip_percentile``, that percentile of the absolute baseline amplitude; otherwise the largest absolute amplitude of all three panels.
    The difference is ``amplify_diff * (monitor - baseline)``.

    Example:
        >>> fs.diff_gathers(intact, fractured, cmap="gray",
        ...                 clip_percentile=97, amplify_diff=5,
        ...                 titles=("Intact", "Fractured", "Difference x5"),
        ...                 stack="vertical")

    Args:
        baseline: Baseline time-domain gather.
        monitor: Monitor time-domain gather aligned to ``baseline``; time and
            receiver coordinates must match exactly.
        ax: Optional sequence of three Matplotlib axes.
        A: Optional symmetric amplitude limit.
        units: Receiver axis display units (see :func:`plot_gather`).
        cmap: Matplotlib colormap.
        figsize: Figure size when creating axes. Defaults to ``(10, 4)``
            side by side and ``(10, 9)`` stacked vertically.
        fontsize: Optional global font size.
        Tf: Deprecated final-time alias.
        T_max: Optional final time to include, in the time coordinate's units
            or as a time quantity.
        T_scale: Time-axis scale factor; the axis label names the unit.
        aspect: Image aspect setting.
        interpolation: Image interpolation method.
        amplify_diff: Multiplicative factor applied to the difference panel.
        titles: Three panel titles.
        title: Optional figure title.
        stack: ``"horizontal"`` (side by side) or ``"vertical"`` (one wide
            panel above the other) layout. Panels share the receiver axis when
            stacked and the time axis side by side; every panel carries the
            label of its own axis, and the shared one is labelled once (bottom
            row or left column).
        save: Optional output image path.
        show: Whether to show the figure.
        grid: Whether to draw grid lines on each axes.
        colorbar: Whether to add colorbars.
        clip_percentile: Optional percentile in ``(0, 100]`` of the absolute
            baseline amplitude used as the shared color limit.
            Mutually exclusive with ``A``.
        receiver_coord: Optional receiver-axis coordinate (see
            :func:`plot_gather`).
        time_units: Optional time display units, such as ``"ms"``.
        **imshow_kwargs: Additional image keyword arguments.

    Returns:
        ``(fig, axes)``.
    """

    _clip_options(A, clip_percentile)
    if stack not in {"horizontal", "vertical"}:
        raise ValueError("stack must be 'horizontal' or 'vertical'")
    baseline = _prepare_time_gather(baseline, T_max=T_max, Tf=Tf)
    monitor = _prepare_time_gather(monitor, T_max=T_max, Tf=Tf)
    baseline, monitor = xr.align(baseline, monitor, join="exact")

    data = [trace_values(baseline), trace_values(monitor)]
    data.append(amplify_diff * (data[1] - data[0]))
    if clip_percentile is not None:
        A = _percentile_limit(data[0], clip_percentile)
    vmin, vmax = _image_clim(np.stack(data), A, symmetric=True)
    x_axis = _gather_axis(baseline, units=units, coord=receiver_coord)
    time, time_label = _time_axis(baseline, T_scale=T_scale, time_units=time_units)

    if stack not in ("horizontal", "vertical"):
        raise ValueError("stack must be 'horizontal' or 'vertical'")
    vertical = stack == "vertical"
    plt = _pyplot()
    _apply_font_size(fontsize)
    if ax is None:
        if figsize is None:
            figsize = (10, 9) if vertical else (10, 4)
        if vertical:
            fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        else:
            fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
    else:
        axes = np.asarray(ax).ravel()
        if axes.size != 3:
            raise ValueError("ax must contain three axes")
        fig = axes[0].figure

    for axis, values, panel_title in zip(axes, data, titles):
        image = _imshow(
            axis,
            values,
            origin="upper",
            cmap=cmap,
            x=x_axis.values,
            y=time,
            vmin=vmin,
            vmax=vmax,
            aspect=aspect,
            interpolation=interpolation,
            **imshow_kwargs,
        )
        _decorate_image(
            fig,
            axis,
            image,
            title=panel_title,
            grid=grid,
            colorbar=colorbar,
        )
    last = len(axes) - 1
    for index, axis in enumerate(axes):
        # The shared axis is labelled once: bottom panel / left panel.
        axis.set_xlabel(x_axis.label if not vertical or index == last else "")
        axis.set_ylabel(time_label if vertical or index == 0 else "")
    if title is not None:
        fig.suptitle(title)

    _finalize_figure(fig, save=save, show=show)
    return fig, axes


def plot_xf(
    trace: xr.DataArray,
    *,
    ax=None,
    A: float | None = None,
    units: str = "",
    cmap: str = "Greys",
    figsize: tuple[float, float] = (5, 5),
    fontsize: float | None = 12,
    mode: str = "real",
    aspect: str | float = "auto",
    interpolation: str = "bilinear",
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    grid: bool = False,
    colorbar: bool = False,
    **imshow_kwargs: Any,
):
    """Plot a frequency-domain receiver gather.

    Args:
        trace: Frequency-domain gather with ``frequency`` and ``receiver``
            dimensions.
        ax: Optional Matplotlib axes.
        A: Optional amplitude limit.
        units: Receiver axis display units label.
        cmap: Matplotlib colormap.
        figsize: Figure size when creating axes.
        fontsize: Optional global font size.
        mode: Complex display mode, such as ``"real"``, ``"imag"``, or
            ``"abs"``.
        aspect: Image aspect setting.
        interpolation: Image interpolation method.
        title: Optional axes title.
        save: Optional output image path.
        show: Whether to show the figure.
        grid: Whether to draw grid lines.
        colorbar: Whether to add a colorbar.
        **imshow_kwargs: Additional image keyword arguments.

    Returns:
        ``(fig, ax)``.
    """

    trace = _prepare_frequency_gather(trace)
    values_complex = trace_values(trace, complex_=True)
    values, symmetric = _complex_mode_values(values_complex, mode=mode)

    x_axis = _gather_axis(trace, units=units)
    frequency = coordinate_values(trace, "frequency", require_numeric=True)
    vmin, vmax = _image_clim(values, A, symmetric=symmetric)

    fig, ax = _figure_axis(ax, figsize=figsize, fontsize=fontsize)
    image = _imshow(
        ax,
        values,
        origin="lower",
        cmap=cmap,
        x=x_axis.values,
        y=frequency,
        vmin=vmin,
        vmax=vmax,
        aspect=aspect,
        interpolation=interpolation,
        **imshow_kwargs,
    )
    ax.set_xlabel(x_axis.label)
    ax.set_ylabel(coordinate_label(trace, "frequency", "Frequency"))
    _decorate_image(fig, ax, image, title=title, grid=grid, colorbar=colorbar)

    _finalize_figure(fig, save=save, show=show)
    return fig, ax


def plot_wavefield(
    trace: xr.DataArray,
    *,
    ax=None,
    x: str | None = None,
    y: str | None = None,
    A: float | None = None,
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (5, 5),
    fontsize: float | None = 12,
    mode: str = "real",
    show_axes: bool | None = None,
    aspect: str | float = "auto",
    interpolation: str = "nearest",
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    colorbar: bool = False,
    **imshow_kwargs: Any,
):
    """Plot one grid-backed frequency-domain wavefield.

    ``trace`` must contain one selected component/source and either exactly one
    ``frequency`` sample or a scalar ``frequency`` coordinate. The receiver
    grid is read from the wavefield output metadata. Use ``x`` and ``y`` to
    select which named grid dimensions appear on each plot axis; specifying one
    infers the other.
    """

    unsupported = {"frequency", "frequency_index", "grid_shape"}.intersection(
        imshow_kwargs
    )
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise TypeError(
            f"plot_wavefield does not accept {names}. Select one frequency "
            "before plotting and use the receiver grid from the output metadata."
        )
    trace, frequency_value = _prepare_frequency_wavefield(trace)
    values_complex, display = _frequency_wavefield_grid(trace, x=x, y=y)
    if display is not None:
        dimensions = set(display.get("dimensions", ()))
        selector_typos = [
            name
            for name, value in imshow_kwargs.items()
            if name in dimensions and value == name
        ]
        if selector_typos:
            name = selector_typos[0]
            if x is not None and y is None:
                correction = f"use y={name!r}, or omit it because y is inferred"
            elif y is not None and x is None:
                correction = f"use x={name!r}, or omit it because x is inferred"
            elif x is None and y is None:
                correction = f"use x={name!r} or y={name!r}"
            else:
                correction = "remove the extra selector"
            raise TypeError(
                f"plot_wavefield received {name}={name!r}; grid dimensions are "
                f"selected with the x= and y= parameters. Please {correction}."
            )
    values, symmetric = _complex_mode_values(values_complex, mode=mode)
    limit = _amplitude_limit(values, A)

    fig, ax = _figure_axis(ax, figsize=figsize, fontsize=fontsize)

    if display is not None and not display.get("uniform", True):
        mesh_kwargs = {
            key: value
            for key, value in imshow_kwargs.items()
            if key not in {"origin", "interpolation"}
        }
        image = ax.pcolormesh(
            display["x"],
            display["y"],
            values,
            cmap=cmap,
            vmin=-limit if symmetric else 0,
            vmax=limit,
            shading="auto",
            **mesh_kwargs,
        )
        ax.invert_yaxis()
        ax.set_aspect(aspect)
    else:
        image = ax.imshow(
            values,
            origin="upper",
            cmap=cmap,
            vmin=-limit if symmetric else 0,
            vmax=limit,
            extent=None if display is None else display["extent"],
            aspect=aspect,
            interpolation=interpolation,
            **imshow_kwargs,
        )
    if show_axes is None:
        show_axes = display is not None
    if show_axes and display is not None:
        ax.set_xlabel(display["xlabel"])
        ax.set_ylabel(display["ylabel"])
    elif not show_axes:
        ax.set_axis_off()
    default_title = (
        None
        if frequency_value is None
        else f"{mode} wavefield at {frequency_value:g} Hz"
    )
    _decorate_image(
        fig,
        ax,
        image,
        title=title if title is not None else default_title,
        colorbar=colorbar,
    )

    _finalize_figure(fig, save=save, show=show)
    return fig, ax


def plot_cf(
    trace: xr.DataArray,
    *,
    ax=None,
    A: float | None = 1.0,
    units: str = "",
    cmap: str = "RdYlBu_r",
    figsize: tuple[float, float] = (5, 5),
    fontsize: float | None = 14,
    c_min: float = 0.5,
    c_max: float = 6.0,
    n_c: int = 500,
    smooth: float | None = None,
    aspect: str | float = "auto",
    interpolation: str = "bilinear",
    title: str | None = None,
    save: str | Path | None = None,
    show: bool = False,
    grid: bool = False,
    colorbar: bool = False,
    **imshow_kwargs: Any,
):
    """Plot a frequency/phase-velocity diagnostic transform.

    Args:
        trace: Frequency-domain receiver gather.
        ax: Optional Matplotlib axes.
        A: Optional amplitude limit.
        units: Receiver/offset display units label.
        cmap: Matplotlib colormap.
        figsize: Figure size when creating axes.
        fontsize: Optional global font size.
        c_min: Minimum phase velocity.
        c_max: Maximum phase velocity.
        n_c: Number of phase-velocity samples.
        smooth: Optional smoothing parameter passed to the transform.
        aspect: Image aspect setting.
        interpolation: Image interpolation method.
        title: Optional axes title.
        save: Optional output image path.
        show: Whether to show the figure.
        grid: Whether to draw grid lines.
        colorbar: Whether to add a colorbar.
        **imshow_kwargs: Additional image keyword arguments.

    Returns:
        ``(fig, ax)``.
    """

    transform = phase_velocity_transform(
        trace,
        c_min=c_min,
        c_max=c_max,
        n_c=n_c,
        units=units,
        smooth=smooth,
    )
    values = trace_values(transform)
    frequency = coordinate_values(transform, "frequency", require_numeric=True)
    velocity = coordinate_values(transform, "phase_velocity", require_numeric=True)
    vmax = None if A is None else float(A) * _amplitude_limit(values, None)

    fig, ax = _figure_axis(ax, figsize=figsize, fontsize=fontsize)
    image = _imshow(
        ax,
        values.T,
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        x=frequency,
        y=velocity,
        aspect=aspect,
        interpolation=interpolation,
        **imshow_kwargs,
    )
    ax.set_xlabel(coordinate_label(transform, "frequency", "Frequency"))
    ax.set_ylabel(coordinate_label(transform, "phase_velocity", "Phase velocity"))
    _decorate_image(fig, ax, image, title=title, grid=grid, colorbar=colorbar)

    _finalize_figure(fig, save=save, show=show)
    return fig, ax


def plot_timelag(
    baseline: xr.DataArray,
    monitor: xr.DataArray,
    *,
    ax=None,
    units: str = "",
    figsize: tuple[float, float] = (5, 3),
    fontsize: float | None = 12,
    save: str | Path | None = None,
    show: bool = False,
    **kwargs: Any,
):
    """Plot receiver-by-receiver lag computed by ``analysis.compute_timelag``."""

    baseline = as_trace_array(baseline)
    lag = compute_timelag(baseline, monitor, **kwargs)
    x_axis = _gather_axis(baseline, units=units)

    plt = _pyplot()
    _apply_font_size(fontsize)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.plot(x_axis.values, trace_values(lag), linewidth=2)
    ax.set_xlabel(x_axis.label)
    ax.set_ylabel("Lag [ms]")
    _finalize_figure(fig, save=save, show=show)
    return fig, ax
