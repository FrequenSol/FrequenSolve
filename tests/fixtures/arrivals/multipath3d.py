import json

import numpy as np
from scipy.optimize import brentq

import frequensolve as fs

from .survey import catalog, run

VP = 2000.0
SHOT = np.zeros(3)
Z = 40.0
PEAK = 17.0
X = np.arange(-500.0, 501.0, 25.0)
Y = np.arange(-200.0, 201.0, 50.0)
ARRAY = np.array([[x, y, Z] for y in Y for x in X])
DIP = 0.32
ROT = np.array([[1.0, -DIP], [DIP, 1.0]]) / np.hypot(1.0, DIP)
DEPTH = 310.0
HEIGHT = 315.0
WIDTH = 255.0
LENGTH = 1540.0


def depth(x, y):
    u, v = ROT @ np.stack(np.broadcast_arrays(x, y)).reshape(2, -1)
    h = DEPTH + HEIGHT * np.exp(-((u / WIDTH) ** 2) - (v / LENGTH) ** 2)
    return h.reshape(np.broadcast(x, y).shape)


def earth(root, *, order=3, epw=0.65, elastic=False):
    project = fs.Project(name="trough", path=root, load_if_exists=False)
    sim = project.new_simulation(
        name="survey3d", physics="elastic" if elastic else "acoustic", dimension=3
    )
    sim += fs.SolverConfig(
        grids=1, solver="mumps", gpu_backend="none", forms_backend="cpu"
    )
    model = fs.LayeredModel(
        dimension=3, x_limits=[-1100.0, 1100.0], y_limits=[-950.0, 950.0]
    )
    model.attenuation_model = "none"
    model.add_surface(name="top", depth=-820.0)
    model.add_layer(
        name="cover",
        properties=dict(Vp=VP, Rho=1900.0, **({"Vs": 1050.0} if elastic else {})),
    )
    x = np.linspace(-1100.0, 1100.0, 221)
    y = np.linspace(-950.0, 950.0, 96)
    model.add_surface(
        name="trough", x=x, y=y, depth=depth(x[:, None], y[None, :]), units="m"
    )
    model.surfaces[-1].depth.extra["interpolation"] = "bezier"
    model.add_layer(
        name="base",
        properties=dict(Vp=2450.0, Rho=2900.0, **({"Vs": 1250.0} if elastic else {})),
    )
    model.add_surface(name="bottom", depth=980.0)
    sim += model
    sim += model.hex_mesh_generator(n=[1, 1, 1])
    sim.mesh.set_adapt(
        elems_per_wave=epw,
        order=order,
        f_adapt=2 * PEAK,
        adapt_sources=0,
        adapt_order=False,
    )
    sim += fs.BoundaryCondition(
        name="outside",
        boundaries=[f"{a}_{b}" for a in "xyz" for b in ("min", "max")],
        conditions=["impedance"],
    )
    if not elastic:
        acq = fs.Acquisition()
        acq.add_sources(kind="scalar", coords=[SHOT.tolist()])
        phone = fs.ReceiverNode(name="hydrophone")
        phone.add_component(name="pressure", field="pressure")
        acq.add_receiver_group("carpet", phone, coords=ARRAY.tolist())
        sim += acq
    sim.save()
    return sim


def stationary(receiver):
    """Stationary two-leg distance on the smooth graph, solved in its principal axes."""
    a, b = ROT @ receiver[:2]

    def gradient(u, v):
        excess = HEIGHT * np.exp(-((u / WIDTH) ** 2) - (v / LENGTH) ** 2)
        h = DEPTH + excess
        du = -2 * u / WIDTH**2 * excess
        dv = -2 * v / LENGTH**2 * excess
        src = np.sqrt(u * u + v * v + h * h)
        rcv = np.sqrt((u - a) ** 2 + (v - b) ** 2 + (h - receiver[2]) ** 2)
        return (
            (u + h * du) / src + (u - a + (h - receiver[2]) * du) / rcv,
            (v + h * dv) / src + (v - b + (h - receiver[2]) * dv) / rcv,
            (src + rcv) / VP,
        )

    # The broad crossline curve has a single minimum in v for each u in this survey.
    def valley(u):
        lo = np.full_like(u, -700.0)
        hi = -lo
        for _ in range(39):
            mid = (lo + hi) / 2
            test = gradient(u, mid)[1] < 0
            lo = np.where(test, mid, lo)
            hi = np.where(test, hi, mid)
        return (lo + hi) / 2

    u = np.linspace(-850.0, 850.0, 1701)
    d = gradient(u, valley(u))[0]

    def location(q):
        return brentq(lambda v: gradient(q, v)[1], -700.0, 700.0)

    roots = list(u[d == 0])
    for i in np.flatnonzero(d[:-1] * d[1:] < 0):
        roots.append(brentq(lambda q: gradient(q, location(q))[0], u[i], u[i + 1]))
    paths = []
    for q in sorted(roots):
        v = location(q)
        x, y = ROT.T @ [q, v]
        paths.append((x, y, float(depth(x, y)), gradient(q, v)[2]))
    return np.asarray(paths)


def policy(dense=False):
    return fs.RayDiscovery3D(
        min_angle_deg=-55.0,
        max_angle_deg=55.0,
        min_cross_angle_deg=-32.0,
        max_cross_angle_deg=32.0,
        initial_intervals=24 if dense else 16,
        cross_intervals=14 if dense else 10,
        max_levels=2,
        max_gap_m=40.0 if dense else 80.0,
        max_fan_rays=5600 if dense else 2700,
        max_arrivals=5,
    )


def targets(
    sim,
    solver,
    threads,
    *,
    name="paths",
    receivers=ARRAY,
    shots=None,
    search=None,
    phases=None,
    **kwargs,
):
    if phases is None:
        phases = [
            fs.RayPhase("primary").reflect(
                fs.RayInterface("trough", DEPTH + HEIGHT, 1, 2)
            )
        ]
    cfg = fs.RayTargets(
        **catalog(
            [SHOT.tolist()] if shots is None else shots, np.asarray(receivers).tolist()
        ),
        phases=phases,
        discovery=search or policy(),
        tolerance_m=0.002,
        max_time_s=1.4,
        **kwargs,
    )
    job = fs.RayJob(name, sim, cfg)
    wall = run(job, solver, threads)
    manifest = json.loads(job.result_manifest_file.read_text())
    if not job.results_exist():
        raise ValueError(f"Incomplete arrival product {job.result_hdf5_file}")
    return job, manifest, wall


def gather(table):
    """Sort physical hits across the fold. Rank and signed branch ID remain in each record."""
    rows = []
    for i, (x, y, z) in enumerate(table.first.receivers):
        station = []
        for rank, t in enumerate(table.ranks):
            if t.status[0, i]:
                continue
            bx, by, bz = t.events[0].position[0, i]
            station.append(
                dict(
                    station=i,
                    x_m=x,
                    y_m=y,
                    z_m=z,
                    rank=rank + 1,
                    branch=int(table.branch[rank, 0, i]),
                    time_s=t.seconds[0, i],
                    bounce_x_m=bx,
                    bounce_y_m=by,
                    bounce_z_m=bz,
                    miss_m=t.miss_m[0, i],
                )
            )
        station.sort(key=lambda r: r["bounce_x_m"] - DIP * r["bounce_y_m"])
        rows.append(station)
    return rows


def reference(rows, stations=ARRAY):
    timing = []
    position = []
    mismatch = []
    for i, (r, line) in enumerate(zip(stations, rows, strict=True)):
        points = stationary(r)
        if len(points) != len(line):
            mismatch.append([i, len(points), len(line)])
            continue
        for row, (x, y, z, t) in zip(line, points):
            timing.append(abs(row["time_s"] - t) * 1000)
            position.append(
                np.linalg.norm(
                    [
                        x - row["bounce_x_m"],
                        y - row["bounce_y_m"],
                        z - row["bounce_z_m"],
                    ]
                )
            )
    return dict(
        mismatched=mismatch,
        compared=len(timing),
        max_ms=max(timing, default=None),
        max_hit_m=max(position, default=None),
    )
