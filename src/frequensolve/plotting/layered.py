"""Plotting helpers for layered seismic models."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from frequensolve._optional import optional_dependency_error
from frequensolve.model.property import canonical_property_name
from frequensolve.seismic.receivers import (
    ReceiverFiber,
    _receiver_fiber_angle_degrees,
)
from frequensolve.units import default_units, is_quantity, unit_expression, ureg

__all__ = ["plot_layered_model"]


def _model_axes_units(model: Any, axes: str) -> Dict[str, str]:
    """Return plot axes in the model's own length units.

    Bare model lengths are in the default length, so a model plots in the
    numbers it was authored in unless ``axes_units`` says otherwise.
    """

    units = (
        getattr(model, "_x_units", None)
        or model._default_z_units()
        or default_units("length")
    )
    return {axis: units for axis in axes}


def _plot_value_limits(
    model: Any,
    property_key: str,
    samples: xr.DataArray,
    units: str | None,
    vmin: float | None,
    vmax: float | None,
) -> tuple[float, float]:
    """Resolve plot limits, falling back to materialized expression values."""

    if vmin is not None and vmax is not None:
        return vmin, vmax

    try:
        default_min, default_max = model.extreme_values(property_key, units=units)
    except (TypeError, ValueError):
        values = np.asarray(samples.values, dtype=float)
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            raise ValueError(
                f"Cannot determine finite plot limits for property '{property_key}'"
            ) from None
        default_min = float(finite_values.min())
        default_max = float(finite_values.max())

    return (
        default_min if vmin is None else vmin,
        default_max if vmax is None else vmax,
    )


def plot_layered_model(model: Any, property: str, resolution: List[int], **kwargs):
    """Plot a layered model property.

    This keeps plotting and optional visualization imports out of the model
    authoring class while preserving ``LayeredModel.plot(...)`` as the user API.
    """

    if model.dimension == 3:
        return _plot_layered_model_3d(model, property, resolution, **kwargs)
    if model.dimension == 2:
        return _plot_layered_model_2d(model, property, resolution, **kwargs)
    raise NotImplementedError(f"Plotting is not implemented for {model.dimension}D")


def _plot_layered_model_3d(model: Any, property: str, resolution: List[int], **kwargs):
    try:
        import pyvista as pv
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "3D layered-model plotting",
            extra="visual",
            dependencies=("pyvista",),
            error=exc,
        ) from exc

    if len(resolution) == 2:
        resolution = [*resolution, resolution[1]]

    property_key = canonical_property_name(property)
    axes_units = kwargs.pop("axes_units", None) or _model_axes_units(model, "xyz")
    interactive = bool(kwargs.pop("interactive", False))
    flip_z = bool(kwargs.pop("flip_z", not interactive))
    jupyter_backend = kwargs.pop(
        "jupyter_backend",
        "html" if interactive else "static",
    )
    samples = model.sample_uniform(
        resolution,
        axes_units=axes_units,
        properties=property_key,
    )[property_key]
    units = kwargs.pop("units", samples.attrs.get("units"))
    samples = model.convert_property_units(samples, property_key, units)
    x = samples.coords["x"].values
    y = samples.coords["y"].values
    z = samples.coords["z"].values

    vmin, vmax = _plot_value_limits(
        model,
        property_key,
        samples,
        units,
        kwargs.pop("vmin", None),
        kwargs.pop("vmax", None),
    )
    cmap = kwargs.pop("cmap", "viridis")
    label = kwargs.pop("label", property)
    if units:
        label = f"{label} [{units}]"

    grid = pv.RectilinearGrid(x, y, z)
    grid[property] = samples.values.flatten(order="F")

    plotter = pv.Plotter(
        window_size=kwargs.pop("window_size", (1100, 750)),
    )
    plotter.set_background(kwargs.pop("background_color", "#f8fafc"))
    scalar_bar_args = dict(
        vertical=True,
        height=0.45,
        width=0.05,
        position_x=0.88,
        position_y=0.275,
        title_font_size=15,
        label_font_size=12,
        n_labels=5,
        fmt="%.3g",
        title=label,
        color="#111827",
    )

    if kwargs.pop("slices", True):
        slice_mesh = grid.slice_orthogonal()
        plotter.add_mesh(
            slice_mesh,
            scalars=property,
            cmap=cmap,
            clim=[vmin, vmax],
            scalar_bar_args=scalar_bar_args,
            show_edges=False,
            lighting=False,
        )
    else:
        plotter.add_mesh(
            grid,
            scalars=property,
            cmap=cmap,
            opacity=kwargs.pop("opacity", 1.0),
            clim=[vmin, vmax],
            scalar_bar_args=scalar_bar_args,
            show_edges=False,
            lighting=False,
        )

    plotter.set_scale(zscale=kwargs.pop("z_scale", 1))

    if kwargs.pop("surfaces", True):
        surface_color = kwargs.pop("surface_color", "#64748b")
        surface_opacity = kwargs.pop("surface_opacity", 0.12)
        for surface in model.surfaces:
            try:
                sx, sy = np.meshgrid(x, y, indexing="ij")
                # The sample coordinates carry the plot axes units.
                surf_coords = xr.DataArray(
                    dims=["x", "y"],
                    coords={"x": samples.coords["x"], "y": samples.coords["y"]},
                )
                sz = model._property_on_samples(surface.depth, surf_coords)
                z_units = axes_units.get("z") if axes_units else None
                if z_units is not None:
                    source_units = surface.depth.units or sz.attrs.get("units")
                    if source_units is not None and source_units != z_units:
                        from frequensolve.units import ureg

                        sz = sz.copy(deep=True)
                        sz.data = (sz.data * ureg(source_units)).to(z_units).magnitude
                sz = sz.values
                sgrid = pv.StructuredGrid(sx, sy, sz)
                plotter.add_mesh(
                    sgrid,
                    color=surface_color,
                    opacity=surface_opacity,
                    style="surface",
                    show_edges=False,
                    lighting=False,
                )
            except Exception:
                continue

    def axis_title(axis: str) -> str:
        axis_units = axes_units.get(axis) if axes_units else None
        return f"{axis.upper()} [{axis_units}]" if axis_units else axis.upper()

    if kwargs.pop("show_bounds", True):
        plotter.show_bounds(
            grid=None,
            location="outer",
            all_edges=False,
            font_size=kwargs.pop("fontsize", 12),
            color="#374151",
            xtitle=axis_title("x"),
            ytitle=axis_title("y"),
            ztitle=axis_title("z"),
        )
    if kwargs.pop("show_axes", True):
        plotter.show_axes()
    if kwargs.pop("anti_aliasing", True):
        plotter.enable_anti_aliasing("fxaa")
    plotter.camera_position = kwargs.pop("camera_position", "iso")
    if flip_z:
        camera = plotter.camera
        px, py, pz = camera.position
        fx, fy, fz = camera.focal_point
        ux, uy, uz = camera.up
        camera.position = (px, py, 2.0 * fz - pz)
        camera.up = (ux, uy, -uz)
    plotter.reset_camera()
    return plotter.show(jupyter_backend=jupyter_backend)


def _plot_layered_model_2d(model: Any, property: str, resolution: List[int], **kwargs):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "2D layered-model plotting",
            extra="visual",
            dependencies=("matplotlib",),
            error=exc,
        ) from exc

    property_key = canonical_property_name(property)
    kwargs.pop("interactive", None)
    kwargs.pop("flip_z", None)
    axes_units = kwargs.pop("axes_units", None) or _model_axes_units(model, "xz")
    samples = model.sample_uniform(
        resolution,
        axes_units=axes_units,
        properties=property_key,
    )[property_key]

    units = kwargs.pop("units", samples.attrs.get("units"))
    samples = model.convert_property_units(samples, property_key, units)
    units = samples.attrs.get("units")
    label = kwargs.pop("label", property)
    origin = kwargs.pop("origin", "upper")
    aspect = kwargs.pop("aspect", None)
    axes_names = kwargs.pop("axes_names", {"x": "X", "z": "Depth"})
    add_colorbar = kwargs.pop("add_colorbar", True)

    show_surfaces = kwargs.pop("surfaces", True)
    show_boreholes = kwargs.pop("boreholes", False)
    surface_kwargs = {
        "color": kwargs.pop("linecolor", "k"),
        "linestyle": kwargs.pop("linestyle", "-"),
        "linewidth": kwargs.pop("linewidth", 1),
    }
    borehole_kwargs = kwargs.pop("borehole_kwargs", {})

    acquisition = kwargs.pop("acquisition", None)
    scatter_kwargs = kwargs.pop("scatter_kwargs", {})

    figsize = kwargs.pop("figsize", None)
    fontsize = kwargs.pop("fontsize", 12)
    save = kwargs.pop("save", None)
    dpi = kwargs.pop("dpi", None)

    # A local style keeps the font size from leaking into later figures.
    with plt.rc_context({"font.size": fontsize}):
        show = True
        if "ax" in kwargs:
            ax = kwargs.pop("ax")
            show = False
        else:
            fig = plt.figure(**({"figsize": figsize} if figsize is not None else {}))
            ax = fig.gca()

        _annotate_samples(samples, units, label, axes_names, axes_units)

        vmin, vmax = _plot_value_limits(
            model,
            property_key,
            samples,
            units,
            kwargs.pop("vmin", None),
            kwargs.pop("vmax", None),
        )

        samples = samples.clip(min=vmin, max=vmax)
        image = samples.plot.imshow(
            ax=ax,
            x="x",
            vmin=vmin,
            vmax=vmax,
            extend="neither",
            add_colorbar=add_colorbar,
            **kwargs,
        )

        if show_surfaces:
            # Evaluate each surface on the image's x samples, as sample_uniform
            # does, so a surface tabulated in other units lands in plot units.
            x_units, z_units = _plot_axis_units(model, axes_units)
            x_plot = np.asarray(samples.coords["x"].values, dtype=float)
            for surface in model.surfaces:
                depths = _surface_depths(model, surface, x_plot, x_units, z_units)
                ax.plot(x_plot, depths, **surface_kwargs)

        if show_boreholes and getattr(model, "boreholes", None):
            _plot_boreholes(model, ax, axes_units=axes_units, **borehole_kwargs)

        if acquisition is not None:
            _plot_acquisition(
                model, acquisition, ax, axes_units=axes_units, **scatter_kwargs
            )
        if aspect == "equal":
            ax.set_aspect("equal")
        if origin == "upper":
            ax.invert_yaxis()
        if save is not None:
            plt.savefig(
                save,
                bbox_inches="tight",
                **({"dpi": dpi} if dpi is not None else {}),
            )
            plt.close()
            return image
        if show:
            plt.show()
        return image


def _length_value(value: Any, units: str | None = None) -> float:
    if isinstance(value, dict):
        raw = value.get("value")
        if raw is None:
            raise ValueError("Length mappings require a value")
        source_units = value.get("units")
        if units is not None and source_units is not None:
            from frequensolve.units import ureg

            return float((float(raw) * ureg(source_units)).to(units).magnitude)
        return float(raw)
    if hasattr(value, "to") and hasattr(value, "magnitude"):
        return (
            float(value.to(units).magnitude)
            if units is not None
            else float(value.magnitude)
        )
    return float(value)


def _surface_by_ref(model: Any, ref: Any) -> Any:
    if hasattr(ref, "depth") and hasattr(ref, "name"):
        return ref
    if isinstance(ref, dict):
        if "surface" in ref:
            ref = ref["surface"]
        elif "index" in ref:
            ref = ref["index"]
    if isinstance(ref, int):
        return model.surfaces[ref - 1]
    if isinstance(ref, str):
        if ref == "top":
            return model.surfaces[0]
        if ref == "bottom":
            return model.surfaces[-1]
        if ref.startswith("surface_"):
            try:
                return model.surfaces[int(ref.split("_", 1)[1]) - 1]
            except (ValueError, IndexError):
                pass
        for surface in model.surfaces:
            if surface.name == ref:
                return surface
    raise ValueError(f"Unknown borehole extent surface reference: {ref!r}")


def _surface_depths(
    model: Any,
    surface: Any,
    x: ArrayLike,
    x_units: str | None = None,
    units: str | None = None,
) -> np.ndarray:
    """Evaluate a surface's depth at ``x`` (in ``x_units``) in ``units``."""

    samples = np.atleast_1d(np.asarray(x, dtype=float))
    coord_attrs = {"units": x_units} if x_units is not None else {}
    coords = xr.DataArray(dims=["x"], coords={"x": ("x", samples, coord_attrs)})
    depth = model._property_on_samples(surface.depth, coords)
    values = np.broadcast_to(np.asarray(depth.values, dtype=float), samples.shape)
    source_units = surface.depth.units or depth.attrs.get("units")
    if units is not None and source_units is not None:
        values = (values * ureg(source_units)).to(units).magnitude
    return np.array(values, dtype=float)


def _surface_depth_at_x(
    model: Any,
    surface: Any,
    x: float,
    x_units: str | None = None,
    units: str | None = None,
) -> float:
    return float(_surface_depths(model, surface, [x], x_units, units)[0])


def _plot_boreholes(
    model: Any,
    ax: Any,
    *,
    axes_units: Dict[str, str] | None = None,
    color: str = "white",
    axis_color: str = "black",
    linewidth: float = 1.2,
    linestyle: str = "--",
    alpha: float = 0.95,
    label: bool = True,
    labels: bool | None = None,
    fill: bool = False,
    fill_alpha: float = 0.12,
    colors: List[str] | None = None,
) -> None:
    if labels is not None:
        label = labels
    x_units = axes_units.get("x") if axes_units else None
    z_units = axes_units.get("z") if axes_units else None
    palette = colors or ["#76b7b2", "#f28e2b", "#59a14f", "#e15759", "#4e79a7"]

    for borehole in model.boreholes:
        try:
            axis_x = borehole.axis_x(x_units)
            x_limits = (
                model.x_limits_in(x_units)
                if hasattr(model, "x_limits_in")
                else model.x_limits
            )
            top = _surface_by_ref(model, borehole.extent["top"])
            bottom = _surface_by_ref(model, borehole.extent["bottom"])
            z_top = _surface_depth_at_x(model, top, axis_x, x_units, z_units)
            z_bottom = _surface_depth_at_x(model, bottom, axis_x, x_units, z_units)
        except Exception:
            continue

        z0, z1 = sorted([z_top, z_bottom])
        ax.plot(
            [axis_x, axis_x],
            [z0, z1],
            color=axis_color,
            linestyle=":",
            linewidth=linewidth,
            alpha=alpha,
            label=f"{borehole.name} axis" if label else None,
            zorder=5,
        )

        previous = None
        for ipart, part in enumerate(borehole.parts):
            try:
                z_values, radii = borehole.radius_profile(
                    part,
                    units=x_units,
                    depth_units=z_units,
                )
            except Exception:
                continue
            if len(radii) == 1:
                z_plot = np.asarray([z0, z1], dtype=float)
                radii_plot = np.full_like(z_plot, radii[0], dtype=float)
            else:
                inner = z_values[(z_values >= z0) & (z_values <= z1)]
                z_plot = np.unique(np.concatenate(([z0], inner, [z1])))
                radii_plot = np.interp(z_plot, z_values, radii)

            left = axis_x - radii_plot
            right = axis_x + radii_plot
            color_i = palette[ipart % len(palette)]
            for side in (left, right):
                if np.all(side < x_limits[0]) or np.all(side > x_limits[1]):
                    continue
                ax.plot(
                    side,
                    z_plot,
                    color=color,
                    linestyle=linestyle,
                    linewidth=linewidth,
                    alpha=alpha,
                    zorder=5,
                )
            if fill:
                inner_radius = (
                    np.zeros_like(radii_plot)
                    if previous is None
                    else np.interp(z_plot, previous[0], previous[1])
                )
                ax.fill_betweenx(
                    z_plot,
                    axis_x + inner_radius,
                    right,
                    color=color_i,
                    alpha=fill_alpha,
                    zorder=4,
                )
                ax.fill_betweenx(
                    z_plot,
                    left,
                    axis_x - inner_radius,
                    color=color_i,
                    alpha=fill_alpha,
                    zorder=4,
                )
            if label:
                mid = len(z_plot) // 2
                ax.text(
                    axis_x + radii_plot[mid],
                    z_plot[mid],
                    part.name,
                    color=color,
                    fontsize=8,
                    ha="left",
                    va="center",
                    zorder=6,
                )
            previous = (z_plot, radii_plot)


def _annotate_samples(
    samples: xr.DataArray,
    units: str | None,
    label: str | None,
    axes_names: Dict[str, str] | None,
    axes_units: Dict[str, str] | None,
) -> None:
    if units is not None:
        samples.attrs["units"] = units
    if label is not None:
        samples.attrs["long_name"] = label
    if axes_names is not None:
        samples.coords["x"].attrs["long_name"] = axes_names["x"]
        samples.coords["z"].attrs["long_name"] = axes_names["z"]
        if axes_units is not None:
            samples.coords["x"].attrs["units"] = axes_units["x"]
            samples.coords["z"].attrs["units"] = axes_units["z"]


_GENERIC_GROUP_NAMES = {
    "Receivers": {"", "receiver", "receivers", "rcv", "rcvs"},
    "Fiber": {"", "fiber", "fibers", "fibre", "fibres", "das"},
}


def _receiver_label(name: Any, kind: str = "Receivers") -> str:
    """Legend label of a receiver group, without repeating a generic name.

    ``kind`` is ``"Receivers"`` for point receivers or ``"Fiber"`` for a fiber
    cable; a group named only by its kind (``"receivers"``, ``"fiber"``) is
    labelled by the kind alone.
    """

    name = str(name or "").strip()
    if name.casefold() in _GENERIC_GROUP_NAMES.get(kind, {""}):
        return kind
    return f"{kind} ({name})"


def _receiver_points(
    model: Any, group: Any, axes_units: Dict[str, str] | None
) -> np.ndarray:
    """Return a receiver group's coordinates as physical plot coordinates."""

    coords = group.coordinates
    grid = getattr(coords, "grid", None)
    units = getattr(coords, "units", None) or getattr(grid, "units", None)
    system = getattr(coords, "system", None) or getattr(grid, "system", None)
    return model._physical_points(
        coords.get(), units=units, system=system, axes_units=axes_units
    )


def _source_points(
    model: Any, acquisition: Any, axes_units: Dict[str, str] | None
) -> np.ndarray:
    """Return inline source points as physical plot coordinates."""

    from frequensolve.seismic.receivers import coordinate_array_metadata

    geometry = acquisition.source_geometry
    if geometry is None:
        return np.empty((0, 0), dtype=float)
    rows: Dict[tuple, List[int]] = {}
    batches: Dict[tuple, tuple] = {}
    values = []
    for index, coordinates in enumerate(geometry.coordinate_values()):
        row, units, system = coordinate_array_metadata(coordinates)
        # Per-component units (a list) batch like one shared unit.
        key = (
            (
                tuple(None if item is None else unit_expression(item) for item in units)
                if isinstance(units, (list, tuple))
                else unit_expression(units) if units is not None else None
            ),
            system,
        )
        rows.setdefault(key, []).append(index)
        batches[key] = (units, system)
        values.append(row.reshape(-1))
    if not values:
        return np.empty((0, 0), dtype=float)
    stacked = np.asarray(values, dtype=float)
    points = np.empty_like(stacked)
    for key, indices in rows.items():
        units, system = batches[key]
        points[indices] = model._physical_points(
            stacked[indices], units=units, system=system, axes_units=axes_units
        )
    return points


def _plot_axis_units(
    model: Any, axes_units: Dict[str, str] | None
) -> tuple[str | None, str | None]:
    """Return the ``(x, z)`` length units of 2D plot coordinates."""

    axes_units = axes_units or {}
    x_units = axes_units.get("x", getattr(model, "_x_units", None))
    z_units = axes_units.get("z")
    if z_units is None and hasattr(model, "_default_z_units"):
        z_units = model._default_z_units()
    return x_units, z_units


def _metres_per_unit(units: str | None) -> float:
    # Bare lengths are in the default length.
    units = unit_expression(units or default_units("length"))
    return float((1.0 * ureg(units)).to("m").magnitude)


def _fiber_length_m(value: Any) -> float | None:
    """Return a fiber length in metres; bare numbers are in the default length."""

    if value is None:
        return None
    if isinstance(value, dict) and value.get("units") is None:
        value = value["value"]
    if is_quantity(value) or isinstance(value, dict):
        return _length_value(value, "m")
    return float(value) * _metres_per_unit(None)


def _hermite_path(knots: np.ndarray, samples_per_segment: int = 32) -> np.ndarray:
    """Sample the solver's cable curve through ``knots``.

    The solver joins cable points with cubic Hermite segments, parametrised by
    chord length, whose knot tangents average the neighbouring chords.
    """

    chords = np.diff(knots, axis=0)
    lengths = np.linalg.norm(chords, axis=1)
    total = float(lengths.sum())
    if total <= 0.0:
        return knots.copy()
    du = np.maximum(lengths / total, 1.0e-14)
    slopes = chords / du[:, None]
    tangents = np.empty_like(knots)
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    tangents[1:-1] = 0.5 * (slopes[:-1] + slopes[1:])

    eta = np.linspace(0.0, 1.0, samples_per_segment + 1)[:, None]
    h1 = 2.0 * eta**3 - 3.0 * eta**2 + 1.0
    h2 = -2.0 * eta**3 + 3.0 * eta**2
    h3 = eta**3 - 2.0 * eta**2 + eta
    h4 = eta**3 - eta**2
    pieces = []
    for i in range(len(knots) - 1):
        piece = (
            h1 * knots[i]
            + h2 * knots[i + 1]
            + du[i] * (h3 * tangents[i] + h4 * tangents[i + 1])
        )
        pieces.append(piece if i == 0 else piece[1:])
    return np.concatenate(pieces)


def _fiber_path_and_channels(
    device: ReceiverFiber,
    points: np.ndarray,
    plot_units: tuple[str | None, str | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a fiber's cable path and channel centres in plot coordinates.

    Channels follow the solver's layout: channel ``i`` integrates the fiber
    over ``[i * channel_spacing, i * channel_spacing + gauge_length]``, so
    its centre sits half a gauge further along. A helical fiber is longer
    than its cable by the winding factor, which moves the channel centres
    closer together along the cable. Gauge-centre coordinates are the
    channels themselves.
    """

    scale = np.array([_metres_per_unit(units) for units in plot_units])
    knots = np.asarray(points, dtype=float) * scale
    gauge = _fiber_length_m(device.gauge_length) or 0.0

    if device.coordinate_mode == "gauge_centers":
        first = knots[1] - knots[0]
        last = knots[-1] - knots[-2]
        knots = np.vstack(
            [
                knots[0] - 0.5 * gauge * first / np.linalg.norm(first),
                knots,
                knots[-1] + 0.5 * gauge * last / np.linalg.norm(last),
            ]
        )
        return _hermite_path(knots) / scale, np.asarray(points, dtype=float)

    path = _hermite_path(knots)
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    )
    cable_length = float(arc[-1])

    winding = 1.0
    radius = _fiber_length_m(device.radius)
    if radius is not None and (device.pitch is not None or device.angle is not None):
        if device.pitch is not None:
            pitch = _fiber_length_m(device.pitch)
            if pitch is None:
                raise ValueError("Fiber pitch must be a length")
        else:
            angle = np.deg2rad(_receiver_fiber_angle_degrees(device.angle))
            pitch = 2.0 * np.pi * radius / np.tan(angle)
        winding = float(np.hypot(2.0 * np.pi * radius, pitch) / pitch)
    fiber_length = winding * cable_length

    spacing = _fiber_length_m(device.channel_spacing) or gauge
    tolerance = 1.0e-10 * max(1.0, fiber_length, gauge, spacing)
    if fiber_length <= 0.0 or spacing <= 0.0:
        count = 0
    elif fiber_length <= gauge + tolerance:
        count = 1
    else:
        count = int((fiber_length - gauge + tolerance) / spacing) + 1
    centres = np.clip(
        (np.arange(count) * spacing + 0.5 * gauge) / winding, 0.0, cable_length
    )
    channels = np.column_stack(
        [np.interp(centres, arc, path[:, axis]) for axis in range(path.shape[1])]
    )
    return path / scale, channels / scale


def _source_marker_area(ax: Any, coords: np.ndarray) -> float:
    """Fit stars to typical shot spacing in display points, including vertical wells."""
    from scipy.spatial import cKDTree

    points = np.unique(coords[:, [0, -1]], axis=0)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return 120.0
    pixels = ax.transData.transform(points)
    distances, _ = cKDTree(pixels).query(pixels, k=2)
    spacing = np.median(distances[:, 1]) * 72 / ax.figure.dpi
    return float(np.clip((0.8 * spacing) ** 2, 9.0, 120.0))


def _plot_acquisition(
    model: Any,
    acquisition: Any,
    ax,
    *,
    axes_units: Dict[str, str] | None = None,
    **kwargs,
) -> None:
    colors = ["b", "g", "orange", "y", "c", "m"]

    plot_sources = kwargs.pop("plot_sources", True)
    size = kwargs.pop("s", None)
    groups = kwargs.pop("groups", None)
    if groups is None:
        groups = acquisition.receiver_groups

    for igrp, group in enumerate(groups):
        coords = _receiver_points(model, group, axes_units)
        color = colors[igrp % len(colors)]

        device = getattr(group, "device", None)
        if isinstance(device, ReceiverFiber) and len(coords) >= 2:
            # A fiber's coordinates describe its cable, not its channels.
            path, channels = _fiber_path_and_channels(
                device, coords, _plot_axis_units(model, axes_units)
            )
            ax.plot(
                path[:, 0],
                path[:, -1],
                color=color,
                linewidth=1.5,
                label=_receiver_label(group.name, "Fiber"),
                zorder=6,
            )
            ax.scatter(
                channels[:, 0],
                channels[:, -1],
                marker=".",
                s=12 if size is None else size,
                zorder=6,
                color=color,
                **kwargs,
            )
            continue

        ax.scatter(
            coords[:, 0],
            coords[:, -1],
            marker=".",
            s=30 if size is None else size,
            label=_receiver_label(group.name),
            zorder=6,
            color=color,
            **kwargs,
        )

    if not plot_sources:
        return

    if acquisition.known_source_point_count() is None:
        return

    coords = _source_points(model, acquisition, axes_units)
    if coords.size:
        ax.scatter(
            coords[:, 0],
            coords[:, -1],
            marker="*",
            s=_source_marker_area(ax, coords) if size is None else size,
            label="Sources",
            zorder=7,
            facecolors="#fff700",
            edgecolors="r",
            linewidths=0.5,
            **kwargs,
        )
        # Inside the axes, so a figure saved without a tight bounding box
        # keeps the legend.
        ax.legend(loc="best")
