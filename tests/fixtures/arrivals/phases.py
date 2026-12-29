import numpy as np
from scipy.optimize import brentq

import frequensolve as fs

from .survey import catalog, run, survey


def branches():
    horizon = fs.RayInterface("marker", 620.0, 1, 2)
    reverse = fs.RayInterface("marker", 620.0, 2, 1)
    top = fs.RayInterface("surface", 0.0, boundary="z_min")
    bottom = fs.RayInterface("floor", 1300.0, boundary="z_max", policy="rigid")
    return [
        fs.RayPhase("direct"),
        fs.RayPhase("primary").reflect(horizon),
        fs.RayPhase("multiple").reflect(horizon).reflect(top).reflect(horizon),
        fs.RayPhase("deep", leg_speeds_m_s=(2000.0, 3200.0, 3200.0, 2000.0))
        .transmit(horizon)
        .reflect(bottom)
        .transmit(reverse),
    ]


def check(tables, shots, stations):
    """A folded homogeneous image and a separate two-speed scalar root solve."""
    h = np.linalg.norm(shots[:, None, :-1] - stations[None, :, :-1], axis=-1)
    src = shots[:, None, -1]
    rec = stations[None, :, -1]
    upper = 1240 - src - rec
    times = [
        np.hypot(h, src - rec) / 2000,
        np.hypot(h, upper) / 2000,
        np.hypot(h, upper + 1240) / 2000,
    ]

    def deep(x, d):
        def distance(a):
            return (
                d * np.tan(np.arcsin(a * 2000 / 3200))
                + 1360 * a / np.sqrt(1 - a * a)
                - x
            )

        a = brentq(distance, 0.0, 1.0 - 1.0e-9)
        return d / 2000 / np.sqrt(1 - (a * 2000 / 3200) ** 2) + 1360 / 3200 / np.sqrt(
            1 - a * a
        )

    times.append(np.vectorize(deep)(h, upper))
    for phase, expected in zip(branches(), times):
        table = tables[phase.name]
        np.testing.assert_array_equal(table.status, 0, err_msg=phase.name)
        np.testing.assert_allclose(table.seconds, expected, rtol=0, atol=1.1e-5)
        assert len(table.events) == len(phase.events)
        for event, (action, interface) in zip(table.events, phase.events):
            assert (event.action, event.name) == (action, interface.name)
            np.testing.assert_allclose(
                event.position[..., -1], interface.depth_m, atol=1.0e-5
            )
    np.testing.assert_allclose(tables["multiple"].events[1].pressure, -1.0)
    np.testing.assert_allclose(tables["deep"].events[1].pressure, 1.0)


def phase_survey(root, solver, threads, dim=2):
    sim = survey(root / f"earth{dim}", dim=dim)
    shots = np.array([[350.0, 90.0], [2050.0, 90.0]])
    stations = np.column_stack((np.linspace(100.0, 2300.0, 89), np.full(89, 150.0)))
    if dim == 3:
        shots = np.insert(shots, 1, [240.0, 1360.0], axis=1)
        stations = np.insert(
            stations, 1, np.linspace(1110.0, 490.0, len(stations)), axis=1
        )
    cfg = fs.RayTargets(**catalog(shots, stations), phases=branches())
    job = fs.RayJob("sequences", sim, cfg)
    run(job, solver, threads)
    assert job.results_exist()
    tables = job.results
    check(tables, shots, stations)
    one = fs.load(job.result_hdf5_file, shots=slice(1, 2), phase="multiple")
    np.testing.assert_array_equal(one.seconds, tables["multiple"].seconds[1:])
    return tables


def verify_paths(root, solver, threads):
    """Failure slots, new seeds and deterministic results on a dipping marker."""
    sim = survey(root / "dipping", depth=(500.0, 740.0))
    shots = np.array([[350.0, 90.0], [2050.0, 90.0]])
    stations = np.column_stack((np.linspace(120.0, 2280.0, 39), np.full(39, 150.0)))
    plane = fs.RayInterface("slope", 620.0, 1, 2)
    top = fs.RayInterface("surface", 0.0, boundary="z_min")
    bad = fs.RayInterface("opposite", 620.0, 2, 1)
    patch = fs.RayInterface(
        "west", 620.0, 1, 2, bounds_m=((0.0, 400.0), (1150.0, 750.0))
    )
    phase = (
        fs.RayPhase("dipping", leg_speeds_m_s=(2000.0,) * 4)
        .reflect(plane)
        .reflect(top)
        .reflect(plane)
    )
    templates = [
        phase,
        fs.RayPhase("west").reflect(patch),
        fs.RayPhase("wrong").reflect(bad),
    ]
    anchors = [[0.0, 500.0], [0.0, 0.0], [0.0, 500.0]]
    normals = [[-0.1, 1.0], [0.0, 1.0], [-0.1, 1.0]]
    seeds = phase.planar_seeds(shots, stations, anchors, normals)
    assert np.all(seeds[..., -1] > 0.0)
    warm = np.stack((seeds, np.zeros_like(seeds), np.zeros_like(seeds)))
    warm[0, 0, 0] = [0.0, -1.0, 0.1]

    def shoot(name, n, seeding=warm):
        cfg = fs.RayTargets(**catalog(shots, stations), phases=templates, seeds=seeding)
        job = fs.RayJob(name, sim, cfg)
        run(job, solver, n)
        assert job.results_exist()
        return job.results

    a = shoot("single", 1)
    b = shoot("parallel", threads)
    for name in a:
        for key in ("seconds", "status", "launch", "trials"):
            np.testing.assert_array_equal(getattr(a[name], key), getattr(b[name], key))
    assert a["dipping"].seed_retry[0, 0]
    assert np.isnan(a["wrong"].seconds).all()
    accepted = a["west"].status == 0
    assert accepted.any() and not accepted.all()
    assert (a["west"].reflection[accepted, 0] <= 1150.0).all()
    assert np.isnan(a["west"].events[0].position[~accepted]).all()
    np.testing.assert_allclose(
        a["dipping"].seconds, seeds[..., -1], atol=1.1e-5, rtol=0.0
    )
    repeated = shoot(
        "restart", threads, np.stack([t.launch_seeds() for t in a.values()])
    )
    assert (repeated["dipping"].trials == 1).all()
    assert repeated["dipping"].events[1].boundary == "z_min"
    rerouted = a["dipping"].launch_seeds(receivers=stations[::-1])
    np.testing.assert_array_equal(rerouted, a["dipping"].launch_seeds()[:, ::-1])
