"""Figures use saved Sauce samples. A common scale is kept across model steps."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm

INK = "#162e46"
TEAL = "#007875"
RUST = "#b64220"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#537085",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.8,
        "axes.titlepad": 8,
        "axes.labelsize": 11,
        "figure.dpi": 100,
        "savefig.dpi": 160,
    }
)


def emit(fig, name):
    path = Path("figures")
    path.mkdir(exist_ok=True)
    fig.savefig(
        path / (name + ".png"), facecolor="white", bbox_inches="tight", pad_inches=0.13
    )
    plt.close(fig)
    return path / (name + ".png")


def gathers(a, old, name="gathers", label="After one step"):
    fig, ax = plt.subplots(3, 3, figsize=(14.6, 10), sharex=True, sharey=True)
    fig.subplots_adjust(
        wspace=0.115, hspace=0.11, bottom=0.086, top=0.872, left=0.087, right=0.915
    )
    fig.text(
        0.087, 0.958, "Marmousi    /    Common-image gathers", size=20, weight="bold"
    )
    fig.text(
        0.087,
        0.919,
        "5 m spatial steps   ·   2 ms time steps   ·   Each column uses its starting peak for all three rows",
        size=12,
    )
    before, after = a["image0"], a["image1"]
    peak = np.max(abs(before), axis=(1, 2))[:, None, None]
    mx = np.ceil(10 * max(1.0, np.max(abs(after / peak)))) / 10
    for i, (block, label) in enumerate(
        zip((before, after, after - before), ("Initial", label, "Change"))
    ):
        for j, k in enumerate(a["ids"]):
            b = ax[i, j]
            im = b.imshow(
                (block / peak)[j].T,
                cmap="RdBu_r",
                vmin=-mx,
                vmax=mx,
                interpolation="nearest",
                aspect="auto",
                extent=(-302.5, 302.5, 101, -101),
            )
            b.set_xticks([-300, -150, 0, 150, 300])
            b.set_yticks([-100, -50, 0, 50, 100])
            b.tick_params(labelsize=10)
            if i == 0:
                b.set_title(
                    f"x = {old['cip_x'][k] / 1000:.2f} km     z = {old['cip_z'][k] / 1000:.3f} km",
                    fontsize=12,
                )
            if j == 0:
                b.set_ylabel(label + "\nHalf-time shift (ms)", labelpad=7)
            if i == 2:
                b.set_xlabel("Horizontal half-offset (m)")
            b.plot(0, 0, "+", ms=8, mew=2.5, color="white", alpha=0.8)
            b.plot(0, 0, "+", ms=8, mew=1, color=INK)
    fig.colorbar(
        im,
        cax=fig.add_axes([0.932, 0.17, 0.013, 0.62]),
        label="Signed amplitude / initial peak",
    )
    return emit(fig, name)


def cross(
    ax,
    field,
    x,
    z,
    *,
    cmap="RdBu_r",
    vmax=None,
    norm=None,
    bar="",
    title="",
    label=False,
    bottom=False,
):
    dx = (x[1] - x[0]) / 2
    dz = (z[1] - z[0]) / 2
    image = ax.imshow(
        field,
        extent=np.array([x[0] - dx, x[-1] + dx, z[-1] + dz, z[0] - dz]) / 1000.0,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        **(dict(norm=norm) if norm is not None else dict(vmin=-vmax, vmax=vmax)),
    )
    ax.set(xlim=(0, 8), ylim=(3, 0), yticks=np.arange(0, 3.1, 0.5))
    ax.set_title(title, loc="left")
    if label:
        ax.set_ylabel("Depth (km)")
    if bottom:
        ax.set_xlabel("Distance (km)")
    if bar:
        ax.figure.colorbar(
            image, ax=ax, pad=0.016, aspect=19, fraction=0.045, label=bar
        )
    return image


def q1(a):
    # Evaluate the raw independent covector as nodal values only for visualization.
    x = np.arange(0, 8001, 10)
    z = np.arange(0, 3001, 10)
    raw = np.full((len(z), len(x)), np.nan)
    for i, j, k, last in a["cells"]:
        x0, z0 = a["nodes"][i]
        x1, z1 = a["nodes"][k]
        ix = np.where((x >= x0 - 1.0e-7) & (x <= x1 + 1.0e-7))[0]
        iz = np.where((z >= z0 - 1.0e-7) & (z <= z1 + 1.0e-7))[0]
        fx = (x[ix] - x0) / (x1 - x0)
        fz = (z[iz, None] - z0) / (z1 - z0)
        g = a["raw"]
        raw[np.ix_(iz, ix)] = (1 - fz) * ((1 - fx) * g[i] + fx * g[j]) + fz * (
            (1 - fx) * g[last] + fx * g[k]
        )
    assert np.isfinite(raw).all()
    return x, z, raw


def gradient(a, old):
    x, z, g = q1(a)
    fig, ax = plt.subplots(2, 2, figsize=(15, 7.8), layout="constrained")
    fig.suptitle(
        "Marmousi    /    What the first velocity step changed",
        fontsize=19,
        weight="bold",
    )
    scale = abs(a["g"]).max()
    cross(
        ax[0, 0],
        g / scale,
        x,
        z,
        vmax=1,
        title="Raw mesh gradient  ·  linear scale",
        bar="Fraction of peak",
        label=True,
    )
    m = a["gradient_grid"].T
    v = cross(
        ax[0, 1],
        m / abs(m).max(),
        old["x"],
        old["z"],
        norm=AsinhNorm(linear_width=0.003, vmin=-1, vmax=1),
        title="Gradient per unit area  ·  asinh scale",
        bar="Fraction of peak",
    )
    v.colorbar.set_ticks(
        [-1, -0.1, -0.01, 0, 0.01, 0.1, 1],
        labels=["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"],
    )
    cross(
        ax[1, 0],
        (old["truth"] - old["initial"]).T,
        old["x"],
        old["z"],
        vmax=1000,
        title="Required Vp change  ·  clipped at ±1,000 m/s",
        bar="m/s",
        label=True,
        bottom=True,
    )
    cross(
        ax[1, 1],
        a["update"].T,
        old["x"],
        old["z"],
        vmax=80,
        title="Accepted Vp change  ·  ±80 m/s",
        bar="m/s",
        bottom=True,
    )
    return emit(fig, "gradient")


def migration(a, old):
    fig, ax = plt.subplots(3, 1, figsize=(13, 11.4), layout="constrained")
    base, after = a["rtm"], a["rtm_updated"]
    lim = np.percentile(abs(base), 99.5)
    for i, (field, label) in enumerate(
        zip(
            (base, after, after - base),
            (
                "Initial migration",
                "Migration after one step",
                "Change in signed amplitude",
            ),
        )
    ):
        cross(
            ax[i],
            field / lim,
            a["x"],
            a["z"],
            vmax=1,
            title=label,
            label=True,
            bottom=i == 2,
            cmap="gray" if i < 2 else "RdBu_r",
            bar="Relative amplitude",
        )
        if i == 0:
            ax[i].scatter(
                old["cip_x"][a["ids"]] / 1000,
                old["cip_z"][a["ids"]] / 1000,
                s=75,
                facecolors="none",
                edgecolors="#FF9900",
                lw=2,
            )
    return emit(fig, "migration")


def controls(old, a, fine, balanced):
    fig, ax = plt.subplots(
        3,
        2,
        figsize=(15, 10.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.68, 1.0]},
    )
    fig.suptitle(
        "Marmousi    /    How much of the gradient reaches the deeper model?",
        fontsize=18,
        weight="bold",
    )
    for i, (d, name, color) in enumerate(
        zip(
            (a, fine, balanced),
            (
                "Original objective, EPW 4",
                "Same objective, EPW 8",
                "Balanced normalized objective, EPW 8",
            ),
            (INK, TEAL, RUST),
        )
    ):
        field = d["gradient_grid"].T
        img = cross(
            ax[i, 0],
            field / abs(field).max(),
            old["x"],
            old["z"],
            norm=AsinhNorm(linear_width=0.003, vmin=-1, vmax=1),
            title=name,
            label=True,
            bottom=i == 2,
            bar="Relative amplitude",
        )
        img.colorbar.set_ticks(
            [-1, -0.1, -0.01, 0, 0.01, 0.1, 1],
            labels=["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"],
        )
        g = abs(d["g"] if i == 0 else d["gradient"])
        zz = np.round(d["points"][:, 1], 5)
        bins = np.arange(0, 3001, 200)
        hist, _ = np.histogram(zz, bins, weights=100 * g / g.sum())
        b = ax[i, 1]
        b.barh((bins[1:] + bins[:-1]) / 2000, hist, height=0.173, color=color)
        b.set(xlim=(0, 40), ylim=(3, 0), yticks=np.arange(0, 3.1, 0.5))
        b.axhline(1, color="#82919b", lw=1, ls="--")
        b.set_title(
            f"{100 * g[zz >= 1000].sum() / g.sum():.1f}% at 1 km or deeper", loc="left"
        )
        if i == 2:
            b.set_xlabel("Share of absolute nodal gradient (%)")
        b.set_axisbelow(True)
        b.grid(axis="x", color="#e7ecf0")
        b.set_xlim(0, max(40, hist.max() * 1.03))
    return emit(fig, "controls")


def balanced_update(o, a, b):
    fig, ax = plt.subplots(3, 1, figsize=(13, 10.8), layout="constrained")
    target = o["truth"] - o["initial"]
    for i, (v, label) in enumerate(
        zip(
            (target, a["update"], b["update"]),
            (
                "Required change   ·   ±1,000 m/s",
                "Original step   ·   ±80 m/s",
                "Balanced step   ·   ±80 m/s",
            ),
        )
    ):
        cross(
            ax[i],
            v.T,
            o["x"],
            o["z"],
            vmax=80 if i else 1000,
            title=label,
            label=True,
            bottom=i == 2,
            bar="m/s",
        )
    return emit(fig, "updates")


def panels(rows, name):
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(13, 3.55 * len(rows)),
        layout="constrained",
        squeeze=False,
    )
    for i, (d, tag, title, scale) in enumerate(rows):
        for j, (cut, kind, axis) in enumerate(
            [
                ("hx", "Space", "Horizontal half-offset (m)"),
                ("tau", "Time", "Half-time shift (ms)"),
            ]
        ):
            x = d[cut]
            y = d["z"]
            h = (x[1] - x[0]) / 2
            v = (y[1] - y[0]) / 2
            b = axes[i, j]
            values = d[tag + "_" + cut] / scale
            im = b.imshow(
                values,
                aspect="auto",
                extent=[x[0] - h, x[-1] + h, y[-1] + v, y[0] - v],
                vmin=-1,
                vmax=1,
                cmap="RdBu_r",
                interpolation="nearest",
            )
            b.axhline(640, ls="--", lw=1.05, color="#423f31")
            b.set_title(title + "   /   " + kind, loc="left", fontsize=12)
            b.set_xticks(np.linspace(x[0], x[-1], 5))
            b.set_yticks([200, 360, 520, 640, 760, 920])
            if not j:
                b.set_ylabel("Depth (m)")
            if i == len(rows) - 1:
                b.set_xlabel(axis)
    fig.colorbar(
        im,
        ax=axes,
        shrink=0.76,
        label="Signed amplitude / reference peak",
        fraction=0.032,
        pad=0.015,
    )
    return emit(fig, name)


def peak(a, tag="true"):
    return max(np.max(abs(a[tag + "_" + k])) for k in ("hx", "tau"))


def elastic_coupled(e, t):
    return panels(
        [
            (d, key, label, max(peak(d), peak(d, "slow")))
            for d, p in [(e, "Elastic"), (t, "Coupled")]
            for key, label in [
                ("slow", p + "   ·   both speeds 6% low"),
                ("true", p + "   ·   true speeds"),
            ]
        ],
        "reflector",
    )


def comparison(t, b, f):
    return panels(
        [
            (d, "true", title, peak(d))
            for d, title in [
                (t, "Transient"),
                (b, "Frequency   ·   old receiver weight"),
                (f, "Frequency   ·   corrected"),
            ]
        ],
        "comparison",
    )


def sensitivity(p):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.7), layout="constrained")
    x = p["rx"] - p["sx"][len(p["sx"]) // 2]
    dt = p["dt"]
    lim = np.quantile(abs(p["echo_central"]), 0.998)
    for b, key, label in zip(
        axes.ravel(),
        ["echo", "echo_vp", "echo_vs"],
        ["Baseline reflection", "Change for +2% Vp", "Change for +2% Vs"],
    ):
        y = p[key + "_central"]
        b.imshow(
            y / lim,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
            extent=(x.min() - 5, x.max() + 5, dt * (len(y) - 0.5), -dt / 2),
        )
        b.set_title(label, loc="left")
        b.set(
            xlabel="Receiver minus source position (m)",
            ylabel="Time (s)",
            ylim=(1.5, 0.55),
        )
        b.set_xticks([-800, -400, 0, 400, 800])
    b = axes[1, 1]
    bins = np.arange(0, 1801, 150)

    def energy(key):
        return np.histogram(p["separation"], bins, weights=p[key + "_norm2"])[0]

    for k, c, label in zip(["vp", "vs"], [TEAL, RUST], ["+2% Vp", "+2% Vs"]):
        v = np.sqrt(energy("echo_" + k) / energy("echo"))
        b.plot((bins[1:] + bins[:-1]) / 2, 100 * v, "o-", color=c, label=label, lw=2.5)
    b.legend(frameon=False)
    b.set(
        xlabel="Absolute source–receiver distance (m)",
        ylabel="Relative L2 change (%)",
        ylim=(0, None),
    )
    b.grid(axis="y", color="#e7ecf0")
    b.set_title("Reflected pressure sensitivity   ·   all shots", loc="left")
    return emit(fig, "pressure")
