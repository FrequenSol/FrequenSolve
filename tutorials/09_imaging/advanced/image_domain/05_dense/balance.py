"""Controlled Marmousi trial with fixed point weights and a normalized image loss."""

import argparse
from pathlib import Path

import numpy as np
from dense import Run, fs, im, local_site, log, u, velocity_update
from scipy.spatial import cKDTree


def experiment(work, old, site):
    ctx = Run(work, "balanced", site, old, epw=8.0)
    hx = np.arange(-300, 301, 25)
    tau = np.arange(-100, 101, 10)
    p = im.ImageDomainProblem(
        ctx.base,
        grid=fs.CartesianGrid(
            x=np.arange(0, 8001, 25) * u.m, z=np.arange(0, 3001, 25) * u.m
        ),
        shifts=im.HalfShifts(x=hx * u.m, time=tau * u.ms),
        midpoints=ctx.picks(slice(None)),
    )
    # Freeze these pilot weights. A floor limits the influence of low-amplitude sites.
    energy = np.mean(old["image0"] ** 2, axis=(1, 2))
    w = 1 / np.maximum(energy, np.quantile(energy, 0.1))
    w /= max(w)
    operator = p.dso(2500 * u.m / u.s) / 400
    obj = p.objective(operator, weights=w, normalize=True)
    log("balanced gradient")
    lin = obj.linearize()
    first = p.read_image(lin).values
    diff = np.linalg.norm(first[:, ::2, ::2] - old["image0"]) / np.linalg.norm(
        old["image0"]
    )
    log("common EIV", diff)
    mesh, points, xy, support = ctx.geometry()
    g = lin.gradient.values
    # A symmetric normalized Gaussian maps the native dual into a smooth field.
    tree = cKDTree(xy)
    r = tree.sparse_distance_matrix(tree, 800, output_type="coo_matrix")
    r.data = np.exp(-0.5 * (r.data / 200.0) ** 2)
    kernel = r.tocsr()
    x, z = xy.T
    taper = np.clip(
        np.minimum.reduce([x - 500, 7500 - x, z - 200, 2900 - z]) / 250, 0, 1
    )
    d = -taper * (kernel @ (taper * g))
    d *= 0.080 / np.max(abs(d))
    dot = float(g @ d)
    assert dot < 0
    out = dict(
        gradient=g,
        points=xy,
        support=support,
        gradient_grid=velocity_update(mesh, g / support) / 1000,
        d=d,
        hx=hx,
        tau=tau,
        first=first,
        value=lin.value,
        weight=w,
        common=diff,
        adjoint=dot,
        proposed=velocity_update(mesh, d),
    )

    def save():
        np.savez_compressed(ctx.work / "trial.npz", **out)

    save()
    log(
        "gradient",
        g.shape,
        "nonzero",
        np.count_nonzero(g),
        "slope",
        dot,
        "initial J",
        lin.value,
    )
    for factor in [1.0, 0.5, 0.25, 0.125, 0.0625]:
        trial = obj.linearize(factor * d, gradient=False)
        step = p.read_image(trial).values
        out["J_" + str(factor)] = trial.value
        out["trial_image"] = step
        out["trial_alpha"] = factor
        log("trial", factor, trial.value, "ratio", trial.value / lin.value)
        if trial.value < lin.value:
            out["accepted"] = factor
            save()
            break
        save()
    if "accepted" not in out:
        out["accepted"] = 0.0
    out["update"] = out["accepted"] * out["proposed"]
    save()
    target = old["truth"] - old["initial"]
    log(
        "RMS error",
        np.sqrt(np.mean(target**2)),
        np.sqrt(np.mean((target - out["update"]) ** 2)),
    )
    log("finished")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", type=Path)
    ap.add_argument("old", type=Path)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    with local_site(args.solver.resolve(), args.work.resolve() / "active") as site:
        experiment(args.work.resolve(), dict(np.load(args.old)), site)
