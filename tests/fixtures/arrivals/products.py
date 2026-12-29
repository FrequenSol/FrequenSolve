import json

import numpy as np
from scipy.optimize import brentq

from frequensolve.seismic.arrivals import ArrivalTable
from frequensolve.simulation.jobs import (
    EikonalJob,
    RayJob,
    RayTargets,
)

from .survey import catalog, run, survey


def solve(sim, solver, threads, name, **options):
    job = RayJob(name, sim, RayTargets(**options))
    wall = run(job, solver, threads)
    meta = json.loads(job.result_manifest_file.read_text())
    return job.results, [meta["solve_seconds"], wall]


def targets(root, solver, threads):
    """Independent mirror and Snell solutions for a dipping two-layer model."""
    sim = survey(root / "phase", depth=(500.0, 740.0))
    source = np.array([[350.0, 100.0]])
    rec = np.column_stack((np.linspace(90, 2300, 75), np.full(75, 145.0)))
    options = catalog(source, rec)
    direct, _ = solve(sim, solver, threads, "direct", **options)
    refl, _ = solve(
        sim,
        solver,
        threads,
        "reflection",
        reflector_material=2,
        seed_depth_m=620.0,
        **options,
    )
    bad, _ = solve(
        sim,
        solver,
        threads,
        "absent",
        reflector_material=9,
        seed_depth_m=620.0,
        **options,
    )
    assert np.all(bad.status != 0)
    deep = rec.copy()
    deep[:, 1] = 1040.0
    trans, _ = solve(sim, solver, threads, "transmission", **catalog(source, deep))
    normal = np.array([-0.1, 1.0]) / np.sqrt(1.01)
    tangent = np.array([1.0, 0.1]) / np.sqrt(1.01)
    origin = np.array([0.0, 500.0])
    h1 = (origin - source[0]) @ normal
    mirror = source + 2 * h1 * normal
    exact = np.linalg.norm(rec - mirror, axis=1) / 2000.0
    chord = np.linalg.norm(rec - source, axis=1) / 2000.0

    def snell(target):
        h2 = (target - origin) @ normal
        distance = (target - source[0]) @ tangent

        def slope(a):
            return (
                a / np.hypot(a, h1) / 2000.0
                - (distance - a) / np.hypot(distance - a, h2) / 3200.0
            )

        a = brentq(slope, -5000, 5000)
        return np.hypot(a, h1) / 2000.0 + np.hypot(distance - a, h2) / 3200.0

    refracted = np.array([snell(p) for p in deep])
    errors = []
    for table, reference in [(direct, chord), (refl, exact), (trans, refracted)]:
        good = table.status == 0
        errors.append(
            [
                good.sum(),
                table.miss_m[good].max(),
                np.max(abs(table.seconds - reference)[good]),
            ]
        )
        if not good.all() or errors[-1][1] > 0.02 or errors[-1][2] > 0.0005:
            raise RuntimeError(
                f"Failed analytic checks {errors}, codes {np.unique(table.status,return_counts=True)}"
            )
    reverse, _ = solve(
        sim,
        solver,
        threads,
        "reciprocal",
        reflector_material=2,
        seed_depth_m=620.0,
        **catalog(rec, source),
    )
    np.testing.assert_allclose(refl.seconds, reverse.seconds.T, atol=2.0e-5, rtol=0)
    # Off-line source neighbors provide a full-dimensional Eikonal launch gradient.
    neighborhood = source + np.array(
        [[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]]
    )
    small = catalog(neighborhood, rec[::10])
    first = EikonalJob(
        "seed",
        sim,
        **small,
        solver={"batch_size": 4},
        products={
            "field": False,
            "characteristics": True,
            "max_points_per_characteristic": 2,
            "max_characteristic_points": 4,
            "allow_partial_paths": True,
        },
        output={"overwrite": True},
    )
    run(first, solver, threads)
    result = first.results
    times = ArrivalTable.from_eikonal(result)
    assert np.isfinite(times.seconds).all() and result.manifest["failed_paths"] > 0
    seeds = times.shooting_seeds()
    assert (seeds[..., -1] > 0).all()
    warm, _ = solve(sim, solver, threads, "warm", **small, seeds=seeds)
    np.testing.assert_allclose(
        warm.seconds,
        np.linalg.norm(neighborhood[:, None] - rec[None, ::10], axis=-1) / 2000.0,
        atol=2.0e-5,
        rtol=0,
    )
