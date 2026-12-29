import json

import numpy as np
from scipy.optimize import brentq

import frequensolve as fs

from .survey import catalog, run

VP = 2000.0
RECEIVER_Z = 60.0
STATIONS = np.arange(-800.0, 801.0, 10.0)
SHOT = [0.0, 0.0]
PEAK = 32.0
WIDTH = 430.0
HEIGHT = 330.0
DEPTH = 550.0


def depth(x):
    return DEPTH + HEIGHT * np.exp(-((x / WIDTH) ** 2))


def stationary(rx, sx=0.0):
    """Independent extrema of the continuous two-leg distance along the analytic graph."""

    def derivative(x):
        h = depth(x)
        slope = -2 * x * (h - DEPTH) / WIDTH**2
        return (x - sx + h * slope) / np.hypot(x - sx, h) + (
            x - rx + (h - RECEIVER_Z) * slope
        ) / np.hypot(x - rx, h - RECEIVER_Z)

    x = np.linspace(-1450.0, 1450.0, 5801)
    values = derivative(x)
    cuts = np.flatnonzero(values[1:] * values[:-1] < 0)
    roots = sorted(
        list(x[values == 0]) + [brentq(derivative, x[j], x[j + 1]) for j in cuts]
    )
    h = depth(np.array(roots))
    times = (
        np.hypot(np.subtract(roots, sx), h)
        + np.hypot(np.subtract(roots, rx), h - RECEIVER_Z)
    ) / VP
    return np.asarray(roots), times


def earth(root, *, refined=False, flat=False, elastic=False):
    project = fs.Project(name="fold", path=root, load_if_exists=False)
    sim = project.new_simulation(
        name="syncline", physics="elastic" if elastic else "acoustic", dimension=2
    )
    sim += fs.SolverConfig(
        grids=1, solver="mumps", gpu_backend="none", forms_backend="cpu"
    )
    model = fs.LayeredModel(dimension=2, x_limits=[-1700.0, 1700.0])
    model.attenuation_model = "none"
    model.add_surface(name="top", depth=-1150.0)
    model.add_layer(
        name="cover",
        properties=dict(Vp=VP, Rho=1900.0, **({"Vs": 1000.0} if elastic else {})),
    )
    if flat:
        model.add_surface(name="marker", depth=DEPTH)
    else:
        x = np.linspace(-1700.0, 1700.0, 851)
        model.add_surface(name="marker", x=x, depth=depth(x), units="m")
        model.surfaces[-1].depth.extra["interpolation"] = "bezier"
    model.add_layer(
        name="base",
        properties=dict(Vp=2500.0, Rho=2800.0, **({"Vs": 1300.0} if elastic else {})),
    )
    model.add_surface(name="bottom", depth=1620.0)
    sim += model
    sim += model.hex_mesh_generator(n=[1, 1])
    sim.mesh.set_adapt(
        elems_per_wave=1.25,
        order=4 if refined else 3,
        f_adapt=2.5 * PEAK,
        adapt_sources=0,
        adapt_order=False,
    )
    sim += fs.BoundaryCondition(
        name="outside",
        boundaries=["x_min", "x_max", "z_min", "z_max"],
        conditions=["impedance"],
    )
    if not elastic:
        acq = fs.Acquisition()
        acq.add_sources(kind="scalar", coords=[SHOT])
        phone = fs.ReceiverNode(name="hydrophone")
        phone.add_component(name="pressure", field="pressure")
        acq.add_receiver_group("profile", phone, coords=phones(STATIONS))
        sim += acq
    sim.save()
    return sim


def phones(x):
    return [[float(a), RECEIVER_Z] for a in x]


def policy(dense=False):
    return fs.RayDiscovery(
        min_angle_deg=-59.0,
        max_angle_deg=59.0,
        initial_intervals=192 if dense else 48,
        max_levels=7 if dense else 4,
        max_gap_m=8.0 if dense else 24.0,
        max_fan_rays=2049 if dense else 769,
        max_arrivals=4,
    )


def targets(
    sim,
    solver,
    threads,
    *,
    name="paths",
    stations=STATIONS,
    shots=None,
    search=None,
    phases=None,
    receivers=None,
    **kwargs,
):
    if phases is None:
        phases = [
            fs.RayPhase("primary").reflect(
                fs.RayInterface("marker", DEPTH + HEIGHT, 1, 2)
            )
        ]
    cfg = fs.RayTargets(
        **catalog(
            [SHOT] if shots is None else shots,
            phones(stations) if receivers is None else receivers,
        ),
        phases=phases,
        discovery=search or policy(),
        tolerance_m=0.001,
        max_time_s=2.0,
        **kwargs,
    )
    job = fs.RayJob(name, sim, cfg)
    wall = run(job, solver, threads)
    manifest = json.loads(job.result_manifest_file.read_text())
    if not job.results_exist():
        raise ValueError(f"Incomplete arrival product {job.result_hdf5_file}")
    return job, manifest, wall


def gather(table):
    """Collect live primary events in increasing order of launch angle at each station."""
    rows = []
    for i, x in enumerate(table.first.receivers[:, 0]):
        station = []
        for rank, t in enumerate(table.ranks):
            if t.status[0, i]:
                continue
            event = t.events[0]
            station.append(
                dict(
                    station=i,
                    x_m=float(x),
                    rank=rank + 1,
                    branch=int(table.branch[rank, 0, i]),
                    time_s=float(t.seconds[0, i]),
                    angle_deg=float(np.degrees(np.arctan2(*t.launch[0, i]))),
                    bounce_x_m=float(event.position[0, i, 0]),
                    bounce_z_m=float(event.position[0, i, 1]),
                    miss_m=float(t.miss_m[0, i]),
                )
            )
        rows.append(sorted(station, key=lambda r: r["angle_deg"]))
    return rows


def reference(rows, stations=STATIONS):
    timing = []
    position = []
    mismatched = []
    for x, station in zip(stations, rows):
        bx, times = stationary(x)
        if len(bx) != len(station):
            mismatched.append([float(x), len(bx), len(station)])
            continue
        for row, b, t in zip(station, bx, times):
            timing.append(abs(row["time_s"] - t) * 1000.0)
            position.append(abs(row["bounce_x_m"] - b))
    return dict(
        mismatched=mismatched,
        compared=len(timing),
        max_ms=max(timing, default=None),
        max_x_m=max(position, default=None),
    )
