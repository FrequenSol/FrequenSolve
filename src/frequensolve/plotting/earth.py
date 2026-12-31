"""Orthographic Earth views and geographic vertical sections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import LinearSegmentedColormap

    from frequensolve.model.earth import EarthModel
    from frequensolve.model.topography import Topography


def _relief_palettes() -> tuple[LinearSegmentedColormap, LinearSegmentedColormap]:
    from matplotlib.colors import LinearSegmentedColormap

    sea = LinearSegmentedColormap.from_list(
        "ocean", ["#071837", "#124d7e", "#2285a3", "#67bcc1"]
    )
    land = LinearSegmentedColormap.from_list(
        "land", ["#428169", "#a0ad66", "#c59a5c", "#966049", "#fcf4dd"]
    )
    return sea, land


def _longitude(value: float, _: int | None = None) -> str:
    wrapped = (value + 180) % 360 - 180
    return f"{180 if wrapped == -180 else wrapped:g}°"


def plot_topography(terrain: Topography, *, ax: Axes | None = None) -> Axes:
    """Plot the native relief grid with light from the northwest."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.ticker import FuncFormatter

    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    x, y, z = terrain.longitude, terrain.latitude, terrain.elevation
    sea, land = _relief_palettes()
    lo, hi = min(z.min(), 0), max(z.max(), 0)
    if lo == hi:
        hi = 1.0
    levels = np.linspace(lo, hi, 512)
    colors = np.where(
        (levels < 0)[:, None],
        sea(1 + levels / max(1, -lo)),
        land(levels / max(1, hi)),
    )
    scale = plt.cm.ScalarMappable(Normalize(lo, hi), ListedColormap(colors))
    # Use the actual grid spacing even for a nonuniform geographic grid.
    dy, dx = np.gradient(z, y, x)
    shade = (dx - dy) / max(1, np.percentile(np.hypot(dx, dy), 98))
    rgb = scale.to_rgba(z)[:, :, :3] * (0.95 + 0.38 * np.tanh(shade[:, :, None]))
    ax.pcolormesh(x, y, np.clip(rgb, 0, 1), shading="nearest", rasterized=True)
    ax.set(
        xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), xlabel="Longitude", ylabel="Latitude"
    )
    ax.locator_params(axis="x", nbins=4)
    ax.xaxis.set_major_formatter(FuncFormatter(_longitude))
    ax.yaxis.set_major_formatter("{x:g}°")
    ax.set_aspect("equal")
    ax.figure.colorbar(scale, ax=ax, pad=0.025, aspect=26, label="Elevation (m)")
    return ax


def plot_globe(
    model: EarthModel,
    *,
    longitude: float,
    cutaway: bool,
    ax: Axes | None,
    resolution: int,
) -> Axes:
    """Trace an orthographic view with an optional octant removed."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    if model.regional:
        raise ValueError("Use plot_section for a geographic window")
    if cutaway and model.max_depth != model.radius:
        raise ValueError("Cutaways need a solid globe. Use cutaway=False for a shell")
    if not isinstance(resolution, int) or resolution < 16:
        raise ValueError("resolution must be an integer of at least 16 pixels")
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6))
    # In the view frame, removing the positive octant exposes two meridians
    # and the equator. For each ray take the first uncut surface it hits.
    az, el = np.deg2rad([23, 24])
    eye = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    east = np.array([-np.sin(az), np.cos(az), 0])
    north = np.cross(eye, east)
    axis = np.linspace(-1, 1, resolution)
    x, y = np.meshgrid(axis, axis)
    disk = x * x + y * y <= 1
    t = np.sqrt(np.maximum(0, 1 - x[disk] ** 2 - y[disk] ** 2))
    origin = x[disk, None] * east + y[disk, None] * north
    front = origin + t[:, None] * eye
    cut = np.all(front > 0, axis=1) & cutaway
    hits = -origin[cut] / eye
    front[cut] = origin[cut] + hits.max(axis=1)[:, None] * eye
    r = np.linalg.norm(front, axis=1)
    lat = np.rad2deg(np.arctan2(front[:, 2], np.hypot(front[:, 0], front[:, 1])))
    lon = np.rad2deg(np.arctan2(front[:, 1], front[:, 0]) - az) + longitude
    # Relief colour and illumination on the reference sphere. The plot
    # keeps the outline circular to avoid vertical exaggeration.
    h = np.zeros(disk.shape)
    terrain = (
        model.topography
        if model.has_reduced_water and model.topography is not None
        else model.elevation
    )
    h[disk] = terrain(latitude=lat, longitude=lon).magnitude
    sea, land = _relief_palettes()
    rgb = np.where(
        (h[disk] < 0)[:, None], sea((h[disk] + 7000) / 7000), land(h[disk] / 5100)
    )[:, :3]
    dy, dx = np.gradient(h)
    shade = np.clip(
        0.47
        + 0.54 * t
        - 0.21 * x[disk]
        + 0.24 * y[disk]
        + 0.13 * np.tanh((dx - dy)[disk] * resolution / 100000),
        0.22,
        1.23,
    )
    rgb *= shade[:, None]
    if cutaway:
        density = (
            model.sample(
                "rho",
                latitude=lat[cut],
                longitude=lon[cut],
                depth=model.radius * (1 - r[cut]),
            )
            .to("g/cm^3")
            .magnitude
        )
        # Ocean-floor relief may leave a narrow gap at the reference outline.
        norm = Normalize(2.5, 13.2, clip=True)
        thermal = LinearSegmentedColormap.from_list(
            "density",
            [
                (0, "#412532"),
                (0.10, "#99322a"),
                (0.29, "#ed6530"),
                (0.60, "#fb9240"),
                (0.90, "#ffcf63"),
                (1, "#fff5be"),
            ],
        )
        rgb[cut] = thermal(norm(np.nan_to_num(density, nan=2.5)))[:, :3]
        # Shade each exposed plane separately so the cut edges are visible.
        rgb[cut] *= np.array([0.84, 1.0, 0.92])[hits.argmax(axis=1), None]
        bar = ax.figure.colorbar(
            plt.cm.ScalarMappable(norm, cmap=thermal),
            ax=ax,
            shrink=0.63,
            pad=0.035,
            aspect=28,
        )
        bar.set_label("Density (g/cm³)")

    rgba = np.zeros((*disk.shape, 4))
    rgba[disk, :3] = np.clip(rgb, 0, 1)
    rgba[disk, 3] = 1
    ax.imshow(rgba, origin="lower", extent=(-1, 1, -1, 1))
    ax.set_axis_off()
    return ax


def plot_section(
    model: EarthModel,
    *,
    latitude: Any,
    property: str,
    units: str | None,
    ax: Axes | None,
    cmap: str,
) -> Axes:
    """Show the material sampled on an unwrapped constant-latitude section."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from frequensolve.model.topography import _values

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    y = float(_values(latitude, "degree"))
    lon = np.linspace(model.longitude[0], model.longitude[1], 601)
    lat, _ = model._points(y, lon)
    levels = model._depths(lat, lon)
    depth = np.linspace(levels[0].min(), levels[-1].max(), 401)
    values = model.sample(property, latitude=lat, longitude=lon, depth=depth[:, None])
    if units:
        values = values.to(units)
    mesh = ax.pcolormesh(
        lon, depth, values.magnitude, shading="nearest", cmap=cmap, rasterized=True
    )
    ax.plot(lon, levels[0], color="#202538", lw=1.3)
    ax.set_ylim(depth[-1], depth[0] - 0.04 * np.ptp(depth))
    ax.set_xlim(lon[0], lon[-1])
    ax.xaxis.set_major_formatter(FuncFormatter(_longitude))
    ax.set_xlabel(f"Longitude at {y:g}° latitude")
    ax.set_ylabel("Depth below reference sphere (km)")
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.025, aspect=26)
    bar.set_label(f"{property} ({values.units:~P})")
    return ax
