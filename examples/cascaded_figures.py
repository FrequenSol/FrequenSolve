"""Render the synthetic tomography results saved by cascaded.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK = "#172940"
SUB = "#435970"
CMAP = LinearSegmentedColormap.from_list(
    "velocity",
    ["#253388", "#526abc", "#a4bce1", "#f9f9f7", "#f5b69d", "#e46243", "#a92028"],
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#687787",
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "font.size": 10,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.facecolor": "white",
        "savefig.dpi": 180,
    }
)


def header(fig, number, title, note):
    ht = fig.get_figheight()
    fig.text(0.085, 1 - 0.29 / ht, number, fontsize=9, color="#006d71", weight="bold")
    fig.text(0.085, 1 - 0.60 / ht, title, fontsize=16, weight="bold")
    fig.text(0.085, 1 - 0.84 / ht, note, fontsize=9.2, color=SUB)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def sections(data, path, number, title, rows):
    height = 1.02 + len(rows) * 2.74 + 0.53
    fig = plt.figure(figsize=(9.2, height))
    header(
        fig,
        number,
        title,
        (
            "Smoothed second time derivative of the observed reflections. The filtered initial migration sets the gain."
            if path.name == "filtered"
            else "Vp is clipped at 2.5 and 3.5 km/s. All unfiltered migrations share one depth gain and amplitude scale."
        ),
    )
    gain = (0.3 + data["z"] / 1000) ** 1.25
    loc = (data["x_rtm"] >= 1000) & (data["x_rtm"] <= 7000)
    clip = np.percentile(abs(data["rtm_truth"][loc] * gain), 99.65)
    if path.name == "filtered":
        clip = np.percentile(abs(data["rtm_filtered_start"][loc] * gain), 99.65)
    for i, (name, label) in enumerate(rows):
        bottom = 1 - (1.29 + i * 2.74 + 2.09) / height
        ax = fig.add_axes([0.086, bottom, 0.783, 2.09 / height])
        is_rtm = name.startswith("rtm")
        v = data[name]
        extent = (
            [-0.025, 8.025, 2.0125, -0.0125]
            if is_rtm
            else [-0.0125, 8.0125, 2.0125, -0.0125]
        )
        image = ax.imshow(
            (v * gain / clip if is_rtm else v / 1000).T,
            extent=extent,
            cmap="gray" if is_rtm else CMAP,
            interpolation="bicubic",
            aspect="auto",
            vmin=-1 if is_rtm else 2.5,
            vmax=1 if is_rtm else 3.5,
        )
        ax.set(xlim=(1, 7), ylim=(2, 0), ylabel="Depth (km)")
        ax.set_title(f"({chr(97 + i)})   {label}", loc="left")
        if not is_rtm and name != "truth":
            rmse = (
                np.mean(
                    (
                        v[(data["x"] >= 1000) & (data["x"] <= 7000)]
                        - data["truth"][(data["x"] >= 1000) & (data["x"] <= 7000)]
                    )
                    ** 2
                )
                ** 0.5
            )
            ax.set_title(f"RMSE   {rmse:.1f} m/s", loc="right", fontsize=9, color=SUB)
        if i == len(rows) - 1:
            ax.set_xlabel("Position  x  (km)")
        if name == "truth":
            ax.vlines(data["sources"] / 1000, 0.029, 0.071, color="#007579", lw=1.6)
        cax = fig.add_axes([0.888, bottom, 0.013, 2.09 / height])
        bar = fig.colorbar(
            image, cax=cax, ticks=[-1, 0, 1] if is_rtm else [2.5, 3, 3.5]
        )
        bar.set_label("Amplitude" if is_rtm else "Vp (km/s)", size=9)
        bar.ax.tick_params(labelsize=8)
    save(fig, path)


def panels(d, out):
    fig = plt.figure(figsize=(9.2, 8.2))
    header(
        fig,
        "FIGURE 3    /    ISOLATED REFLECTOR",
        "Focusing in space and time",
        "A 5 Hz reflection at 1.2 km. The data use a tapered aperture and a quadrature rotation.",
    )
    names = ["correct", "slow", "dso_penalty", "highlight"]
    labels = [
        "True velocity  ·  z = 1.200 km",
        "10% slow  ·  z = 1.075 km",
        "DSO penalty  P",
        "Illumination weight  H",
    ]
    for i, (name, title) in enumerate(zip(names, labels)):
        ax = fig.add_axes(
            [0.108 + 0.456 * (i % 2), 0.531 - 0.405 * (i // 2), 0.365, 0.304]
        )
        img = d[name].T
        img = img / np.max(abs(img))
        ax.imshow(
            img,
            cmap="gray",
            vmin=-1 if i < 2 else 0,
            vmax=1,
            aspect="auto",
            interpolation="bicubic",
            extent=[-1.2125, 1.2125, 162, -162],
        )
        ax.set(
            xlim=(-1.2, 1.2),
            ylim=(160, -160),
            xticks=[-1, -0.5, 0, 0.5, 1],
            yticks=[-150, -75, 0, 75, 150],
            ylabel="Half-time shift  τ  (ms)",
            xlabel="Horizontal half-offset  (km)",
        )
        ax.set_title(f"({chr(97 + i)})   {title}", loc="left")
    fig.text(
        0.085,
        0.026,
        "Each gather uses its own signed peak. Grey is zero. The two operators are scaled from black (0) to white (1).",
        color=SUB,
        fontsize=9,
    )
    save(fig, out / "figure-3")


def diagnostics(d, out):
    fig = plt.figure(figsize=(10.6, 7.9))
    header(
        fig,
        "CHECKS    /    VELOCITY AND GATHERS",
        "How much of each anomaly returned?",
        "At 1 km depth the two extrema in the true model are 2.5 and 3.5 km/s. The profiles use the same depth for every model.",
    )
    ax = fig.add_axes([0.089, 0.57, 0.856, 0.27])
    for k, label, color, ls in [
        ("truth", "True", "#14283f", "-"),
        ("dso", "DSO", "#a34f1f", "--"),
        ("normalized_dso", "Normalized DSO", "#4c67ac", "-."),
        ("illumination", "Illumination", "#007665", "-"),
    ]:
        ax.plot(
            d["x"] / 1000, d[k][:, 40] / 1000, label=label, color=color, ls=ls, lw=2
        )
    ax.axhline(3, color=SUB, alpha=0.4, lw=0.7)
    ax.set(xlim=(1, 7), ylim=(2.3, 3.7), xlabel="Position  x  (km)", ylabel="Vp (km/s)")
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=9)
    ax.text(
        0,
        -0.44,
        "Original four-reflector data at x = 4 km",
        transform=ax.transAxes,
        fontsize=13,
        weight="bold",
    )
    ax.text(
        0,
        -0.55,
        "Same traces as the inversion, with no phase rotation or event isolation. Each panel uses its own signed peak.",
        transform=ax.transAxes,
        color=SUB,
        fontsize=9.4,
    )
    for j, (key, label) in enumerate(
        [
            ("survey_correct", "True  ·  1.200 km"),
            ("survey_fixed", "10% slow  ·  1.200 km"),
            ("survey_slow", "10% slow  ·  1.075 km"),
        ]
    ):
        box = fig.add_axes([0.089 + 0.301 * j, 0.102, 0.257, 0.237])
        m = d[key].T
        box.imshow(
            m / np.max(abs(m)),
            vmin=-1,
            vmax=1,
            cmap="gray",
            extent=[-1.2125, 1.2125, 162, -162],
            interpolation="bicubic",
            aspect="auto",
        )
        box.set(
            xlim=(-1.2, 1.2),
            ylim=(160, -160),
            xticks=[-1, 0, 1],
            yticks=[-150, -75, 0, 75, 150],
            xlabel="Half-offset (km)",
        )
        if not j:
            box.set_ylabel("Half-time shift (ms)")
        box.set_title(label, loc="left", fontsize=10)
    save(fig, out / "checks")


def comparison(d, out):
    """Make the resolution and amplitude errors visible on a common scale."""
    fig = plt.figure(figsize=(9.2, 7.9))
    header(
        fig,
        "FINITE-ELEMENT INVERSION    /    16 SHOTS    ·    157 RECEIVERS",
        "How much of each velocity anomaly came back?",
        "Both sections show the same 6 km interval. The profiles sample the true anomaly depth of 1 km.",
    )
    for i, (key, title) in enumerate(
        [
            ("truth", "True velocity"),
            ("normalized_dso", "Inverted velocity    /    normalized DSO"),
        ]
    ):
        bottom = 0.598 - i * 0.27
        ax = fig.add_axes([0.086, bottom, 0.775, 0.22])
        img = ax.imshow(
            d[key].T / 1000,
            extent=[-0.0125, 8.0125, 2.0125, -0.0125],
            vmin=2.5,
            vmax=3.5,
            cmap=CMAP,
            aspect="auto",
            interpolation="bilinear",
        )
        ax.set(xlim=(1, 7), ylim=(2, 0), ylabel="Depth (km)")
        ax.tick_params(labelbottom=False)
        ax.set_title(title, loc="left")
        ax.axhline(1, lw=0.65, color=INK, ls="--", alpha=0.6)
        bar = fig.colorbar(
            img, cax=fig.add_axes([0.88, bottom, 0.013, 0.22]), ticks=[2.5, 3.0, 3.5]
        )
        bar.set_label("Vp (km/s)", size=9)
    ax = fig.add_axes([0.086, 0.086, 0.775, 0.18])
    for key, label, color, ls in [
        ("truth", "True", INK, "--"),
        ("normalized_dso", "Normalized DSO", "#006d71", "-"),
        ("illumination", "Illumination", "#c55932", "-"),
        ("filtered", "Filtered illumination", "#7861a0", "-."),
    ]:
        if key not in d:
            continue
        ax.plot(
            d["x"] / 1000,
            d[key][:, 40] - 3000.0,
            label=label,
            color=color,
            ls=ls,
            lw=1.9,
        )
    ax.set(
        xlim=(1, 7),
        ylim=(-560, 560),
        ylabel="ΔVp (m/s)",
        xlabel="Position  x  (km)",
        yticks=[-500, -250, 0, 250, 500],
    )
    ax.grid(axis="y", alpha=0.16)
    ax.legend(
        frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.31), fontsize=9
    )
    save(fig, out / "recovery")


def plot(out):
    with np.load(out / "results.npz") as d:
        sections(
            d,
            out / "figure-1",
            "FIGURE 1    /    SYNTHETIC SURVEY",
            "Two anomalies and four horizontal reflectors",
            [
                ("truth", "True velocity and shot positions"),
                ("rtm_truth", "Migration at the true velocity"),
                ("rtm_initial", "Migration at the starting velocity of 3 km/s"),
            ],
        )
        sections(
            d,
            out / "figure-2",
            "FIGURE 2    /    IMAGE-DOMAIN INVERSION",
            "Two focusing criteria, ten updates each",
            [
                ("rtm_dso", "Migration after pick-equalized DSO"),
                ("dso", "Velocity after pick-equalized DSO"),
                ("rtm_illumination", "Migration after illumination-based focusing"),
                ("illumination", "Velocity after illumination-based focusing"),
            ],
        )
        sections(
            d,
            out / "normalized",
            "ADDITIONAL TEST    /    ENERGY NORMALIZATION",
            "Velocity recovery with normalized DSO",
            [
                ("truth", "True velocity"),
                ("normalized_dso", "Recovered velocity"),
                ("rtm_normalized_dso", "Migration after normalized DSO"),
            ],
        )
        if "filtered" in d:
            sections(
                d,
                out / "filtered",
                "ADDITIONAL TEST    /    DIFFERENTIATED DATA",
                "Illumination focusing with filtered reflections",
                [
                    ("filtered", "Recovered velocity"),
                    ("rtm_filtered", "Migration after illumination focusing"),
                ],
            )
        comparison(d, out)
        panels(d, out)
        diagnostics(d, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
