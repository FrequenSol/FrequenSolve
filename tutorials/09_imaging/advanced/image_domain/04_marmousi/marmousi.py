"""Reduced Marmousi experiment using Sauce FE propagators through FrequenSolve."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import spsolve

import frequensolve as fs
from frequensolve import imaging as im

u = fs.ureg
X, Z = np.arange(0, 8001, 20), np.arange(0, 3001, 20)
RX = np.arange(10, 8000, 10)
HX, TAU = np.arange(-300, 301, 50), np.arange(-100, 101, 20)
FC, DT = 4.0, 0.001
SIGNATURE = "644597dd0789f16b832c61e3f7c35fc64633e54a54ac26419970b6daa92c99b0"
START = time.monotonic()


def log(*items):
    print(f"[{time.monotonic() - START:.1f}s]", *items, flush=True)


def models(path):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SIGNATURE:
        raise ValueError("Expected Madagascar marmvel.hh. See README.md.")
    raw = np.frombuffer(blob[-2301 * 751 * 4 :], dtype=">f4").reshape(2301, 751)
    raw = raw[150:2151].astype(float)

    def velocity(width):
        return 1 / gaussian_filter(1 / raw, width / 4)[::5, ::5]

    truth = velocity(60)
    initial = velocity(280)
    # Omit the uppermost 200 m of scatterers to reduce source-side arrivals.
    perturbation = (velocity(12) - truth) * np.clip((Z - 200) / 100, 0, 1)
    return truth, initial, perturbation


def survey(project, name, velocity, sx):
    sim = project.new_simulation(name=name, physics="acoustic", dimension=2)
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 8.0], attenuation_model="none")
    model.add_surface(name="top", depth=0.0)
    vp = xr.DataArray(
        velocity / 1000,
        dims=("x", "z"),
        coords={
            "x": ("x", X / 1000, {"units": "km"}),
            "z": ("z", Z / 1000, {"units": "km"}),
        },
        attrs={"units": "km/s"},
    )
    model.add_layer(name="layer0", properties={"Vp": vp, "Rho": 2.0})
    model.add_surface(name="bottom", depth=3.0)
    sim += model
    sim += model.hex_mesh_generator(n=[40, 15])
    sim.mesh.set_adapt(order=4, elems_per_wave=1.5, f_adapt=FC)
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        boundaries=["x_min", "x_max", "z_min", "z_max"],
        pml_wavelengths=0.6,
    )
    sim.solver = fs.SolverConfig.from_fs({"execution": "cpu"})

    def surface(x):
        return np.column_stack((x, np.full_like(x, 50))) * u.m

    sim.acquisition = fs.Acquisition()
    sim.acquisition.add_sources(kind="pressure_monopole", coords=surface(sx))
    gauge = fs.ReceiverNode(
        components=[fs.ReceiverComponent(name="p", field="pressure", units="Pa")]
    )
    sim.acquisition.add_receiver_group("pressure", gauge, coords=surface(RX))
    return fs.TransientJob(
        name,
        sim,
        time=fs.TimeIntegration(
            0.0, 4.0, dt=DT, scheme="central_difference", pml_frequency=FC
        ),
        point_source="dirac",
        source=fs.TimeFunction.ricker(FC, delay=1.8 / FC),
    )


def velocity_update(mesh, coefficients):
    """Bilinearly evaluate the constrained quadrilateral Vp perturbation in m/s."""
    vertex = 1000 * (mesh.basis @ coefficients)
    answer = np.full((len(X), len(Z)), np.nan)
    for _, a, b, c, d in mesh.cells.reshape(-1, 5):
        x0, z0 = mesh.points[a, [0, 2]]
        x1, z1 = mesh.points[c, [0, 2]]
        ix = np.flatnonzero((X >= x0 - 1e-7) & (X <= x1 + 1e-7))
        iz = np.flatnonzero((Z >= z0 - 1e-7) & (Z <= z1 + 1e-7))
        x = (X[ix, None] - x0) / (x1 - x0)
        z = (Z[None, iz] - z0) / (z1 - z0)
        answer[np.ix_(ix, iz)] = (1 - z) * ((1 - x) * vertex[a] + x * vertex[b]) + z * (
            (1 - x) * vertex[d] + x * vertex[c]
        )
    if not np.isfinite(answer).all():
        raise ValueError("Incomplete Q1 control coverage")
    return answer


def experiment(work, model, site, shots, iterations, local_speed):
    project = fs.Project(
        name="marmousi",
        path=work,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
        missing_units="assume",
    )
    truth, initial, scatter = models(model)
    sx = np.linspace(1000, 7000, shots)
    arrays = dict(
        truth=truth,
        initial=initial,
        perturbation=scatter,
        x=X,
        z=Z,
        sx=sx,
        rx=RX,
        dt=DT,
        fc=FC,
        hx=HX,
        tau=TAU,
    )

    def save(**items):
        arrays.update(items)
        np.savez_compressed(work / "results.npz", **arrays)

    def record(name, vp):
        log("Starting", name)
        job = survey(project, name, vp, sx)
        site.run(job, check=True, procs_per_job=1, timeout=1200)
        data = job.traces.open().read("pressure").load()
        log(name, data.dims, data.shape, "peak", abs(data.values).max())
        return data

    # Centered finite difference of two full-wave FE simulations.
    step = 0.05
    records = record("plus", truth + step * scatter)
    other = record("minus", truth - step * scatter)
    records.data = (records.values - other.values) / (2 * step)
    del other
    log("Observations peak", abs(records.values).max())
    save(
        shot=records.isel(source=shots // 2, component=0)
        .transpose("time", "receiver")
        .values[::4, ::2]
        .copy()
    )
    store = fs.convert_traces(records, work / "observed.h5", component="p")
    del records

    base = im.ImagingProblem.from_forward(
        survey(project, "initial", initial, sx),
        controls=im.MeshParameters("vp", "layer0", frequency=FC * u.Hz, epw=4.0),
        observed=store,
        site=site,
        submit_options={"procs_per_job": 1, "timeout": 1200},
    )
    grid = fs.CartesianGrid(
        x=np.arange(0, 8001, 50) * u.m, z=np.arange(0, 3001, 25) * u.m
    )
    zero = im.ImageDomainProblem(base, grid=grid, shifts=im.HalfShifts(x=[0] * u.m))
    log("Migrating observations")
    rtm = zero.image().squeeze(drop=True).transpose("z", "x")
    log("RTM", rtm.shape, rtm.x.attrs, rtm.z.attrs, float(abs(rtm).max()))
    save(rtm=rtm.values, grid_x=rtm.x.values, grid_z=rtm.z.values)
    picks = im.pick_cips(
        rtm,
        along=100 * u.m,
        across=200 * u.m,
        window=125 * u.m,
        max_points=360,
        min_score=0.02,
        mask=(rtm.x >= 900) & (rtm.x <= 7100) & (rtm.z >= 400) & (rtm.z <= 2800),
    )
    if not len(picks):
        raise ValueError(
            "No eligible CIPs. Check the data, migration and picking aperture."
        )
    x, z = (picks.midpoints[k].values for k in ("x", "z"))
    log("CIPs", len(picks), "depth range", z.min(), z.max())
    save(
        cip_x=x,
        cip_z=z,
        **{key: arr.values for key, arr in picks.attributes.data_vars.items()},
    )
    log("Illumination calibration")
    r = rtm / abs(rtm).max()
    ri = zero.point_spread(reflectivity=r.values).squeeze(drop=True).transpose("z", "x")
    gain = ri * r / (r**2 + 0.01**2)
    gain = gain / abs(gain).max()
    weights = gain.sel(**picks.midpoints).values ** 2
    if not np.isfinite(weights).all() or weights.max() <= 0:
        raise ValueError("Empty or non-finite illumination at selected CIPs")
    save(gain=gain.values, weights=weights)
    log("Effective weighted points", weights.sum() ** 2 / (weights**2).sum())
    p = im.ImageDomainProblem(
        base,
        grid=grid,
        shifts=im.HalfShifts(x=HX * u.m, time=TAU * u.ms),
        midpoints=picks.midpoints,
    )
    # Equation 8 uses a single speed. Optionally test a frozen local reference.
    speed = (
        RegularGridInterpolator((X, Z), initial)((x, z))
        if local_speed
        else np.full(len(x), 2500.0)
    )

    op = p.dso(speed * u.m / u.s) / 400
    obj = p.objective(op, weights=weights)
    v = base.state.values.copy()
    mesh = im.PropertyMesh.read(work / "vp.h5", material=1)
    b = mesh.basis
    points = spsolve((b.T @ b).tocsc(), b.T @ mesh.points)
    np.testing.assert_allclose(b @ points, mesh.points, atol=1e-7)
    sampling = points[:, [0, 2]].clip([0, 0], [8000, 3000])
    target = RegularGridInterpolator((X, Z), truth - initial)(sampling)
    save(points=sampling, target=target, v0=v, speed=speed)
    log("Control", len(v), "range", v.min(), v.max(), "RMSE", np.mean(target**2) ** 0.5)
    invert(obj, p, zero, v, points, save, iterations)

    if "g0" in arrays:
        save(raw_q1=velocity_update(mesh, arrays["g0"]) / 1000)
    for k in range(iterations + 1):
        if f"v{k}" in arrays:
            save(
                **{f"update{k}": velocity_update(mesh, arrays[f"v{k}"] - arrays["v0"])}
            )

    log("Reference migration with smooth truth")
    reference = im.ExtendedImageJob.from_forward(
        survey(project, "reference", truth, sx),
        name="reference_migration",
        grid=grid,
        shifts=im.HalfShifts(x=[0] * u.m),
        observed=store,
        backpropagate="data",
    )
    site.run(reference, procs_per_job=1, check=True, timeout=1200)
    save(
        rtm_truth=reference.images.open()
        .image.squeeze(drop=True)
        .transpose("z", "x")
        .values
    )
    log("Finished")


def invert(obj, p, zero, v, points, save, iterations):
    from scipy.spatial import cKDTree

    # Symmetric Gaussian preconditioner with a smooth aperture taper on both sides.
    pts = points[:, [0, 2]]
    tree = cKDTree(pts)
    distance = tree.sparse_distance_matrix(tree, 800, output_type="coo_matrix")
    distance.data = np.exp(-0.5 * (distance.data / 200) ** 2)
    kernel = distance.tocsr()
    x, z = pts.T
    taper = np.clip(
        np.minimum.reduce([x - 500, 7500 - x, z - 200, 2900 - z]) / 250, 0, 1
    )
    for k in range(iterations):
        log("Computing DSO gradient", k)
        lin = obj.linearize(v)
        value, g = lin.value, lin.gradient.values
        gather = p.read_image(lin)
        log("DSO", value, "gradient peak", abs(g).max(), "image shape", gather.shape)
        d = -taper * (kernel @ (taper * g))
        if not np.isfinite(d).all() or not np.any(d):
            raise ValueError("No finite model update")
        d *= 0.08 / abs(d).max()
        derivative = g @ d
        save(
            **{
                f"g{k}": g,
                f"j{k}": value,
                f"d{k}": d,
                f"image{k}": gather.values,
                f"v{k}": v,
            }
        )
        if k == 0:
            eps = 0.001
            fp = obj.value(v + eps * d)
            fm = obj.value(v - eps * d)
            fd = (fp - fm) / (2 * eps)
            rel = abs(fd - derivative) / max(abs(fd), abs(derivative))
            log("Gradient check", derivative, fd, rel)
            save(
                adjoint=derivative,
                central=fd,
                relative_error=rel,
                epsilon=eps,
                fp=fp,
                fm=fm,
            )
            if rel > 1e-3 or not np.isfinite(rel):
                log("Gradient check failed. No model update applied.")
                return
        trials = []
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = obj.linearize(v + alpha * d, gradient=False)
            log("Trial", alpha, trial.value / value)
            trials.append((alpha, trial.value))
            save(**{f"trials{k}": np.array(trials)})
            if trial.value < value:
                v = v + alpha * d
                save(
                    **{
                        f"v{k + 1}": v,
                        f"j{k + 1}": trial.value,
                        f"image{k + 1}": p.read_image(trial).values,
                    }
                )
                if k == 0:
                    log("Migrating after first search")
                    save(
                        rtm_updated=zero.image(v)
                        .squeeze(drop=True)
                        .transpose("z", "x")
                        .values
                    )
                break
        else:
            log("No decreasing step found")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument(
        "--local-speed",
        action="store_true",
        help="Use a spatially varying frozen velocity for a sensitivity comparison.",
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.shots < 2:
        parser.error("Use positive iterations and at least two shots.")
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    tmp = work / "tmp"
    tmp.mkdir(exist_ok=True)
    with fs.LocalSite(
        solver=args.solver.resolve(),
        n_workers=1,
        threads_per_worker=2,
        environment={"OMPI_MCA_btl": "self", "TMPDIR": str(tmp)},
        local_directory=work / "workers",
        shutdown_on_completion=False,
    ) as site:
        experiment(
            work,
            args.model.resolve(),
            site,
            args.shots,
            args.iterations,
            args.local_speed,
        )
