"""Vary the control discretization alone, or check the balanced step."""

import argparse
from pathlib import Path

import numpy as np
from dense import Run, fs, im, local_site, log, u, velocity_update


def experiment(work, old, site, part):
    ctx = Run(work, part, site, old, epw=8.0)
    a = dict(np.load(work / "balanced/trial.npz"))

    # All inversion sites have grid spacing 50 m in x and 25 m in z.
    def problem(h, t, dx, indices=slice(None)):
        return im.ImageDomainProblem(
            ctx.base,
            grid=fs.CartesianGrid(
                x=np.arange(0, 8001, dx) * u.m, z=np.arange(0, 3001, 25) * u.m
            ),
            shifts=im.HalfShifts(x=h * u.m, time=t * u.ms),
            midpoints=ctx.picks(indices),
        )

    out = {}
    if part == "mesh_only":
        p = problem(old["hx"], old["tau"], 50)
        obj = p.objective(p.dso(old["speed"] * u.m / u.s) / 400, weights=old["weights"])
        lin = obj.linearize()
        mesh, points, xy, support = ctx.geometry()
        g = lin.gradient.values
        diff = np.linalg.norm(
            p.read_image(lin).values - old["image0"]
        ) / np.linalg.norm(old["image0"])
        out = dict(
            gradient=g,
            points=xy,
            support=support,
            gradient_grid=velocity_update(mesh, g / support) / 1000,
            value=lin.value,
            common=diff,
        )
        log(
            "mesh only",
            lin.value,
            old["j0"],
            diff,
            np.count_nonzero(g),
            len(g),
            abs(g[xy[:, 1] < 1000]).sum() / abs(g).sum(),
        )
        assert diff < 1.0e-5
        np.testing.assert_allclose(lin.value, old["j0"], rtol=1.0e-5, atol=0.0)
    elif part == "derivative":
        p = problem(a["hx"], a["tau"], 25)
        obj = p.objective(
            p.dso(2500 * u.m / u.s) / 400, weights=a["weight"], normalize=True
        )
        eps = 0.001
        for sign, tag in [(-1, "minus"), (1, "plus")]:
            out[tag] = obj.value(sign * eps * a["d"])
            log(tag, out[tag])
        out["epsilon"] = eps
        out["slope"] = (out["plus"] - out["minus"]) / (2 * eps)
        out["error"] = abs(out["slope"] / a["adjoint"] - 1)
        log(out["slope"], a["adjoint"], out["error"])
    else:
        ref = dict(np.load(work / "dense/dense.npz"))
        p = problem(ref["hx"], ref["tau"], 5, ref["ids"])
        out["image"] = p.image(a["accepted"] * a["d"]).values
        delta = np.linalg.norm(
            out["image"][:, ::5, ::5] - a["trial_image"][ref["ids"]]
        ) / np.linalg.norm(out["image"][:, ::5, ::5])
        log("dense accepted balanced", delta)
        out["common"] = delta
        assert delta < 1.0e-5
    np.savez_compressed(ctx.work / "check.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", type=Path)
    ap.add_argument("old", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("part", choices=["mesh_only", "derivative", "balanced_cips"])
    args = ap.parse_args()
    with local_site(
        args.solver.resolve(), args.work.resolve() / (args.part + "_run")
    ) as site:
        experiment(args.work.resolve(), dict(np.load(args.old)), site, args.part)
