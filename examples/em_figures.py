"""Plot the results of em_survey.py using only the compact survey archives."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from scipy.interpolate import RegularGridInterpolator

from frequensolve import em

INK = "#132e42"
TEAL = "#008784"
RUST = "#be4929"
GOLD = "#df9a2b"
PALETTE = [INK, TEAL, GOLD, RUST]
EARTH = LinearSegmentedColormap.from_list(
    "earth", ["#edf4f3", "#80c8c2", "#178485", "#16435d", "#141d38"]
)


def axes_style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a4b5be")
    ax.tick_params(length=3, color="#a4b5be")
    ax.grid(axis="y", color="#e1e9e9", lw=0.7)
    ax.set_axisbelow(True)


def section(ax, coefficients, label):
    nodes = np.zeros((5, 4))
    nodes[1:-1, 1:-1] = coefficients.reshape((3, 2), order="F")
    sample = RegularGridInterpolator(
        (np.arange(2, 7), [0.2, 0.8, 1.4, 2.0]), nodes, bounds_error=False, fill_value=0
    )
    x = np.linspace(1.0, 7.0, 601)
    depth = np.linspace(0, 2.4, 241)
    grid = np.meshgrid(x, depth)
    sigma = 10 * np.exp(sample(tuple(grid)))
    image = ax.imshow(
        sigma, extent=(1.0, 7.0, 2.4, 0), cmap=EARTH, aspect="auto", vmin=10, vmax=40
    )
    ax.contour(
        *grid, sigma, levels=[15, 25, 35], linewidths=0.6, colors="#ffffff", alpha=0.85
    )
    ax.plot(
        np.linspace(1.07, 6.93, 49), np.full(49, 0.035), "v", ms=3, c=INK, clip_on=False
    )
    ax.set_title(label, loc="left", fontweight="bold")
    ax.set(
        xlabel="Profile distance (km)", ylabel="Depth (km)", yticks=[0, 0.8, 1.6, 2.4]
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def recovery(root):
    archives = [np.load(root / f"{mode}.npz") for mode in ("mt", "csem")]
    reports = [
        json.loads((root / mode / "inversion/recovery.json").read_text())
        for mode in ("mt", "csem")
    ]
    fig = plt.figure(figsize=(15, 8.8))
    fig.text(
        0.057,
        0.947,
        "Can two surveys recover the same buried conductor?",
        weight="bold",
        fontsize=23,
    )
    fig.text(
        0.058,
        0.906,
        "Six log-conductivity controls   /   49 stations   /   4 Hz training with 1% complex noise   /   Held out 8 Hz",
        fontsize=12,
    )
    g = fig.add_gridspec(
        2,
        3,
        left=0.06,
        right=0.973,
        bottom=0.115,
        top=0.823,
        wspace=0.32,
        hspace=0.56,
        height_ratios=[0.87, 1],
    )
    for i, (name, coef) in enumerate(
        zip(
            ["Synthetic earth", "MT recovery", "Controlled-source recovery"],
            [
                archives[0]["log_contrast"],
                archives[0]["recovered"],
                archives[1]["recovered"],
            ],
        )
    ):
        image = section(fig.add_subplot(g[0, i]), coef, name)
    cb = fig.colorbar(
        image,
        cax=fig.add_axes([0.82, 0.905, 0.153, 0.009]),
        orientation="horizontal",
        ticks=[10, 20, 30, 40],
    )
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_ticks_position("top")
    fig.text(0.808, 0.906, "Conductivity (mS/m)", ha="right", fontsize=10)
    ax = fig.add_subplot(g[1, 0])
    for r, c, label in zip(reports, [TEAL, RUST], ["MT", "CSEM"]):
        y = [step["relative_error"] for step in r["history"]]
        ax.semilogy(
            range(len(y)), 100 * np.asarray(y), "o-", c=c, label=label, lw=2, ms=5
        )
    ax.set(
        xlabel="Gauss–Newton update",
        ylabel="Relative residual (%)",
        xticks=range(len(y)),
    )
    ax.set_title("Fit to noisy 4 Hz data", loc="left", weight="bold")
    ax.legend(frameon=False)
    axes_style(ax)
    for i, (data, r) in enumerate(zip(archives, reports)):
        ax = fig.add_subplot(g[1, i + 1])
        x = np.linspace(1.07, 6.93, 49)
        f = float(data["frequencies"][-1])
        bg = data["background"][-1]
        for a, ls, c, label in [
            (data["target"][-1], "-", INK, "Truth"),
            (data["held_out"], "--", [TEAL, RUST][i], "Prediction"),
        ]:
            if i == 0:
                y = em.MTResponse(
                    a, frequency_hz=f, dimension=2
                ).apparent_resistivity_ohm_m[:, 0, 1]
                ylabel = "NE apparent resistivity (Ω m)"
            else:
                y = 1e6 * np.abs(a[:, 2, 2] - bg[:, 2, 2])
                ylabel = "Secondary |E| (µV/m)"
            ax.plot(x, y, ls, color=c, lw=2.5, label=label)
        ax.set(xlabel="Profile distance (km)", ylabel=ylabel)
        ax.set_title(
            ["MT at 8 Hz", "CSEM at 8 Hz  ·  central source"][i],
            loc="left",
            weight="bold",
        )
        ax.legend(frameon=False, fontsize=9)
        axes_style(ax)
    note = "Held-out relative anomaly error     " + "      /      ".join(
        f"{key}  {row['held_out_secondary_error']:.2%}"
        for key, row in zip(["MT", "CSEM"], reports)
    )
    fig.text(0.06, 0.032, note, weight="bold", fontsize=10)
    fig.text(
        0.973,
        0.032,
        "2D   /   Earth-only impedance boundaries   /   Shared inversion and truth grid",
        ha="right",
        fontsize=10,
    )
    fig.savefig(root / "recovery.png", dpi=145)
    plt.close(fig)


def map_values(root):
    """Return NE apparent resistivity, tipper magnitude and secondary east E."""
    with np.load(root / "mt.npz") as mt, np.load(root / "csem.npz") as cs:
        freq = mt["frequencies"]
        if not np.array_equal(freq, cs["frequencies"]):
            raise ValueError("MT and CSEM frequency grids differ")
        rho, tip = [], []
        for f, fields in zip(freq, mt["target"]):
            response = em.MTResponse(fields, frequency_hz=f, dimension=3)
            rho.append(response.apparent_resistivity_ohm_m[:, 0, 1])
            tip.append(np.linalg.norm(response.tipper, axis=-1))
        delta = cs["target"][:, :, 1, :] - cs["background"][:, :, 1, :]
    return (
        freq,
        np.array(rho).reshape(-1, 17, 49),
        np.array(tip).reshape(-1, 17, 49),
        1.0e6 * np.abs(delta).reshape(-1, 17, 49, 5),
    )


def amplitude_scale(values):
    """Keep a common logarithmic amplitude scale across sources and frequencies."""
    positive = values[values > 0]
    if not positive.size:
        raise ValueError("The secondary field vanishes at every station")
    return LogNorm(vmin=positive.min(), vmax=positive.max())


def explore(root):
    """Select a station in either panel to track it across the two experiments."""
    from matplotlib.widgets import Slider

    freq, rho, tip, delta = map_values(root)
    north = np.linspace(1.07, 6.93, 49)
    east = np.linspace(1.05, 4.95, 17)
    sources = np.array([1.61, 2.83, 4.03, 5.17, 6.39])
    fig = plt.figure(figsize=(12, 7.4))
    fig.text(0.066, 0.92, "Explore the 3D survey", fontsize=21, weight="bold")
    fig.text(
        0.066,
        0.868,
        "Select a station on either map to compare its response.   ★   Active transmitter",
        fontsize=11,
    )
    maps = []
    stations = []
    for j, (label, data, cmap) in enumerate(
        [
            ("MT  ·  NE apparent resistivity (Ω m)", rho, EARTH.reversed()),
            ("CSEM  ·  Secondary |E east| (µV/m)", delta[:, :, :, 2], "inferno"),
        ]
    ):
        ax = fig.add_axes([0.066 + 0.496 * j, 0.397, 0.408, 0.367])
        ax.set(title=label, xlabel="North (km)", ylabel="East (km)")
        im = ax.pcolormesh(
            north,
            east,
            data[0],
            shading="nearest",
            cmap=cmap,
            norm=amplitude_scale(delta) if j else Normalize(rho.min(), rho.max()),
        )
        fig.colorbar(
            im,
            cax=fig.add_axes([0.066 + 0.496 * j, 0.294, 0.408, 0.014]),
            orientation="horizontal",
        )
        maps.append(im)
        stations.append(ax.plot([], [], "o", ms=9, mfc="none", mec="#f6af31", mew=2)[0])
    source = maps[1].axes.plot([], [], "*", ms=14, color="white", mec=INK)[0]
    row = fig.text(0.066, 0.177, "", weight="bold", size=11)
    hz = Slider(
        fig.add_axes([0.151, 0.072, 0.255, 0.04]),
        "Frequency",
        0,
        len(freq) - 1,
        valinit=1,
        valstep=1,
        color=TEAL,
    )
    tx = Slider(
        fig.add_axes([0.658, 0.072, 0.22, 0.04]),
        "Transmitter",
        1,
        5,
        valinit=3,
        valstep=1,
        color=RUST,
    )
    station = [24, 8]

    def draw(_=None):
        k = np.argsort(freq)[int(hz.val)]
        s = int(tx.val) - 1
        x, y = station
        hz.valtext.set_text(f"{freq[k]:g} Hz")
        tx.valtext.set_text(f"{s+1}  ·  {sources[s]:g} km")
        source.set_data([sources[s]], [3.11])
        for cursor in stations:
            cursor.set_data([north[x]], [east[y]])
        maps[0].set_array(rho[k].ravel())
        maps[1].set_array(delta[k, :, :, s].ravel())
        row.set_text(
            f"Station {y*49+x+1}    ·    N {north[x]:.2f} km    E {east[y]:.2f} km"
            f"       |       ρ NE  {rho[k,y,x]:.2f} Ω m       |       Tipper  {tip[k,y,x]:.4f}"
            f"       |       Secondary E  {delta[k,y,x,s]:.4g} µV/m"
        )
        fig.canvas.draw_idle()

    def pick(event):
        if event.inaxes in [im.axes for im in maps] and not getattr(
            fig.canvas.toolbar, "mode", None
        ):
            station[:] = [
                np.argmin(abs(north - event.xdata)),
                np.argmin(abs(east - event.ydata)),
            ]
            draw()

    hz.on_changed(draw)
    tx.on_changed(draw)
    fig.canvas.mpl_connect("button_press_event", pick)
    draw()
    return fig, hz, tx


def maps(root):
    """Compare frequency slices on the 49 by 17 station lattice."""
    freq, rho, tip, delta = map_values(root)
    values = np.stack([rho[:3], tip[:3], delta[:3, :, :, 2]], axis=1)
    fig = plt.figure(figsize=(14.5, 10.4))
    fig.text(
        0.069, 0.943, "One conductor seen by two 3D surveys", weight="bold", fontsize=23
    )
    fig.text(
        0.07,
        0.903,
        "833 stations at 35 m depth    /    Two incident polarizations    /    Five electric dipoles    /    100 Ω m background",
        fontsize=12,
    )
    g = fig.add_gridspec(
        3, 3, left=0.082, right=0.97, bottom=0.148, top=0.826, wspace=0.18, hspace=0.22
    )
    labels = [
        "MT   ·   NE apparent resistivity (Ω m)",
        "MT   ·   Tipper magnitude",
        "CSEM   ·   Secondary |E east| (µV/m)",
    ]
    for j in range(3):
        data = values[:, j]
        lo, hi = np.min(data), np.max(data)
        if j > 0:
            lo = 0.0
        for i, layer in enumerate(data):
            ax = fig.add_subplot(g[i, j])
            im = ax.pcolormesh(
                np.linspace(1.07, 6.93, 49),
                np.linspace(1.05, 4.95, 17),
                layer,
                norm=amplitude_scale(data) if j == 2 else Normalize(lo, hi),
                shading="nearest",
                cmap=[EARTH.reversed(), EARTH, "inferno"][j],
            )
            if i == 0:
                ax.set_title(labels[j], loc="left", weight="bold", size=12.5)
            if j == 0:
                ax.set_ylabel("East (km)")
                ax.text(
                    -0.208,
                    0.5,
                    f"{freq[i]:g} Hz",
                    ha="center",
                    va="center",
                    rotation=90,
                    transform=ax.transAxes,
                    weight="bold",
                    size=13,
                )
            else:
                ax.tick_params(labelleft=False)
            if j == 2:
                ax.plot(4.03, 3.11, "*", c="white", mec=INK, ms=12)
            if i == len(data) - 1:
                ax.set_xlabel("North (km)")
            else:
                ax.tick_params(labelbottom=False)
            ax.set_yticks([1, 2, 3, 4, 5])
            ax.set_xticks([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
            ax.tick_params(length=2, color="#a4b5be")
            for spine in ax.spines.values():
                spine.set_visible(False)
        box = ax.get_position()
        cb = fig.colorbar(
            im,
            cax=fig.add_axes([box.x0, 0.077, box.width, 0.012]),
            orientation="horizontal",
        )
        cb.outline.set_visible(False)
    fig.text(
        0.082,
        0.017,
        "Columns share a scale across frequency.   ★   Central transmitter at 160 m depth.   Secondary field = target − background, shown on a log scale.",
        fontsize=10,
    )
    fig.savefig(root / "maps.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--explore",
        action="store_true",
        help="Interactive 3D station and transmitter comparison",
    )
    args = parser.parse_args()
    if not args.explore:
        plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlepad": 12,
            "font.size": 10.5,
            "axes.titlesize": 13,
        }
    )
    with np.load(args.directory / "mt.npz") as data:
        dimension = int(data["dimension"])
    if args.explore:
        if dimension != 3:
            parser.error("--explore needs a 3D survey")
        controls = explore(args.directory)
        plt.show()
    elif dimension == 3:
        maps(args.directory)
    else:
        recovery(args.directory)


if __name__ == "__main__":
    main()
