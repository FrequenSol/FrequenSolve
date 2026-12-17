"""Finite-element reconstruction of the two-anomaly test in Díaz and Sava (2017).

Use the double-precision Sauce seismic executable with the transient tomography
capability. The true model enters synthetic generation and independent scoring.
All inversion runs start with the constant background and fixed data.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.signal import hilbert

import frequensolve as fs
from frequensolve import imaging as im

u = fs.ureg
X = np.arange(0, 8001, 25)
Z = np.arange(0, 2001, 25)
SX = np.linspace(475, 7525, 16)
RX = X[4:-4:2]
DT = 0.001
BACKGROUND = np.full((len(X), len(Z)), 3000.0)
HORIZONS = (800, 1200, 1600)
SHIFTS = im.HalfShifts(
    x=np.arange(-400, 401, 50) * u.m, time=np.arange(-80, 81, 8) * u.ms
)
GRID = fs.CartesianGrid(x=X[::2] * u.m, z=Z * u.m)


def truth():
    def anomaly(center):
        return np.exp(
            -((X[:, None] - center) ** 2 + (Z[None, :] - 1000) ** 2) / (2 * 220**2)
        )

    return BACKGROUND + 500 * (anomaly(5000) - anomaly(3000))


def survey(project, name, velocity, *, contrasts=None, fc=7.5):
    def surface(x):
        return np.column_stack((x, np.full_like(x, 50))) * u.m

    sim = project.new_simulation(name=name, physics="acoustic", dimension=2)
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 8.0], attenuation_model="none")
    model.add_surface(name="top", depth=0.0)
    if np.ndim(velocity):
        velocity = xr.DataArray(
            velocity / 1000,
            dims=["x", "z"],
            coords={
                "x": ("x", X / 1000, {"units": "km"}),
                "z": ("z", Z / 1000, {"units": "km"}),
            },
            attrs={"units": "km/s"},
        )
    rho = 2.0
    for k, (depth, jump) in enumerate([*(contrasts or []), (2000, 0)]):
        model.add_layer(name=f"layer{k}", properties={"Vp": velocity, "Rho": rho})
        model.add_surface(name=f"bottom{k}", depth=depth / 1000)
        rho += 2.0 * jump
    sim += model
    sim += model.hex_mesh_generator(n=[40, 10])
    sim.mesh.set_adapt(order=4, elems_per_wave=1.5, f_adapt=6.0)
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        boundaries=["x_min", "x_max", "z_min", "z_max"],
        pml_wavelengths=0.6,
    )
    sim.solver = fs.SolverConfig.from_fs({"execution": "cpu"})
    sim.acquisition = fs.Acquisition()
    sim.acquisition.add_sources(kind="pressure_monopole", coords=surface(SX))
    gauge = fs.ReceiverNode(
        components=[fs.ReceiverComponent(name="p", field="pressure", units="Pa")]
    )
    sim.acquisition.add_receiver_group("pressure", gauge, coords=surface(RX))
    return fs.TransientJob(
        name,
        sim,
        time=fs.TimeIntegration(
            0.0, 2.2, dt=DT, scheme="central_difference", pml_frequency=7.5
        ),
        point_source="dirac",
        source=fs.TimeFunction.ricker(fc, delay=1.8 / fc),
    )


def reflections(project, site, name, contrasts, fc=7.5):
    def record(tag, factor):
        j = survey(
            project,
            tag,
            truth(),
            contrasts=[(depth, factor * jump) for depth, jump in contrasts],
            fc=fc,
        )
        site.run(j, check=True, procs_per_job=1, timeout=1200)
        data = j.traces.open().read("pressure").load()
        print(data.dims, data.shape, data.max().item(), flush=True)
        return data

    a = record(name + "full", 1.0)
    b = record(name + "direct", 0.0)
    a.data -= b.data
    print("reflections", a.max().item(), flush=True)
    return a


def project_at(work):
    work.mkdir(exist_ok=True, parents=True)
    project = fs.Project(
        name="cascaded",
        path=work,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
        missing_units="assume",
    )
    return project


def experiment(work, site):
    project = project_at(work)
    records = reflections(
        project,
        site,
        "multi",
        [(400, 0.012), (800, 0.045), (1200, -0.045), (1600, 0.055)],
    )
    store = fs.convert_traces(
        records, work / "observed.h5", component="p", overwrite=True
    )
    return store, records


def pick(rtm, lateral):
    env = np.abs(hilbert(rtm, axis=1))
    picks = []
    for depth in HORIZONS:
        samples = np.flatnonzero(abs(Z - depth) <= 150)
        peaks = samples[env[lateral // 50][:, samples].argmax(axis=1)]
        picks.append(Z[peaks])
    return np.array(picks)


def controls():
    # A uniform tensor product of smooth velocity functions. Neither anomaly
    # centres nor their amplitudes enter this construction.
    def basis(axis, spacing, width):
        centers = np.arange(axis[0], axis[-1] + 1, spacing)
        a = np.exp(-0.5 * ((axis[:, None] - centers) / width) ** 2)
        return a / a.sum(axis=1, keepdims=True)

    bx = basis(X, 250, 190)
    bz = basis(Z, 200, 180)
    # Assume the mean background is known, taper above and below the
    # interval sampled by reflected rays.
    edge = np.minimum(X - X.min(), X.max() - X)
    taper = np.clip((edge[:, None] - 1200) / 800, 0, 1)
    bx = (bx - (bx * taper).sum(axis=0) / taper.sum()) * taper
    bz *= np.clip((1700 - Z[:, None]) / 275, 0, 1) * np.clip(
        (Z[:, None] - 350) / 350, 0, 1
    )
    return bx, bz


def functional(p, v, method, *, speed=None):
    """Freeze every operator in a stage. The dso baseline includes pick equalization."""
    if method in ("local_dso", "single_dso"):
        # Equations 7 and 8 at the current reflector picks. The positive
        # constant rescales both cost and derivative and cancels in fun().
        if speed is None:
            raise ValueError("Supply the stage velocity at each midpoint")
        return p.objective(p.dso(speed) / 400)

    # Equalize initial illumination between picks. Freeze every factor during
    # the inner solve. The three depths share one weight.
    def groups(a):
        return a.reshape(len(a) // 3, -1)

    def spread(a):
        return np.repeat(a, 3)[:, None, None]

    power = spread(groups(p.image(v).values ** 2).sum(axis=1))
    if method in ("illumination", "filtered"):
        h = p.illumination(v, sigma=(0.8, 1.2))
        return p.objective(
            h / spread(groups(h).max(axis=1)), maximize=True, weights=1 / power
        )
    return p.objective(
        p.dso(3000 * u.m / u.s) / 400,
        weights=1 / power,
        normalize=method == "normalized_dso",
    )


def score(v, rtm, target):
    # Validation midpoints are displaced by 50 m from the training lines.
    # Measure depth variation by subcell interpolation of envelope maxima.
    ix = np.arange(1550, 6501, 150) // 50
    env = abs(hilbert(rtm[ix], axis=1))
    relief = []
    for level in HORIZONS:
        iz = np.flatnonzero(abs(Z - level) <= 150)
        j = iz[env[:, iz].argmax(axis=1)]
        a, b, c = env[np.arange(len(ix))[:, None], j[:, None] + np.arange(-1, 2)].T
        depth = Z[j] + np.clip(12.5 * (a - c) / (a - 2 * b + c), -12.5, 12.5)
        relief.append(float(np.std(depth)))
    region = (X >= 1000) & (X <= 7000)
    m = v[region]
    ref = target[region]

    def peak(i):
        ix, iz = np.unravel_index(i, m.shape)
        return [int(X[region][ix]), int(Z[iz]), float(m[ix, iz] - 3000)]

    return dict(
        rmse=float(np.mean((m - ref) ** 2) ** 0.5),
        full_rmse=float(np.mean((v - target) ** 2) ** 0.5),
        correlation=(
            float(np.corrcoef(m.ravel(), ref.ravel())[0, 1]) if m.std() > 0 else None
        ),
        center_changes=(v[[120, 200], 40] - 3000).tolist(),
        minimum=peak(m.argmin()),
        maximum=peak(m.argmax()),
        horizon_depth_std=relief,
        mean_depth_std=float(np.mean(relief)),
    )


def picks(base, rtm, *, single=False, **options):
    lateral = np.arange(1500, 6600, 150)
    depths = pick(rtm, lateral).ravel()
    x = np.repeat(np.tile(lateral, len(HORIZONS)), 3)
    z = np.repeat(depths, 3) + np.tile([-50, 0, 50], len(depths))
    if single:
        x, z = x[1::3], z[1::3]
    return im.ImageDomainProblem(
        base,
        grid=GRID,
        shifts=SHIFTS,
        **options,
        midpoints={
            "x": xr.DataArray(x, dims="cip", attrs={"units": "m"}),
            "z": xr.DataArray(z, dims="cip", attrs={"units": "m"}),
        },
    )


def invert(project, work, store, site, method, iterations):
    from scipy.optimize import minimize

    # Vp is authored in km/s. Sauce discovers additive control coefficients in those units.
    forward = survey(project, "background", 3.0)
    base = im.ImagingProblem.from_forward(
        forward,
        controls=im.MeshParameters("vp", "layer0", frequency=6.0 * u.Hz, epw=4.0),
        observed=store,
        site=site,
        submit_options={"procs_per_job": 1, "timeout": 1200},
    )
    zero = im.ImageDomainProblem(base, grid=GRID, shifts=im.HalfShifts(x=[0] * u.m))

    def rtm_at(v):
        return zero.image(v).values[:, :, 0].T

    initial = rtm_at(None)

    v0 = base.state.values.copy()

    mesh = im.PropertyMesh.read(work / "vp.h5", material=1)
    B = mesh.basis

    # Recover the independent node coordinates from the constrained vertex map.
    from scipy.sparse.linalg import spsolve

    points = spsolve((B.T @ B).tocsc(), B.T @ mesh.points)
    np.testing.assert_allclose(B @ points, mesh.points, atol=1.0e-7)
    bx, bz = controls()

    def interpolate(a, axis, t):
        return np.stack([np.interp(t, axis, c) for c in a.T], axis=1)

    P = (
        interpolate(bx, X, points[:, 0])[:, :, None]
        * interpolate(bz, Z, points[:, 2])[:, None, :]
    ).reshape(len(v0), -1)

    arrays = dict(
        x=X,
        z=Z,
        x_rtm=X[::2],
        truth=truth(),
        initial=BACKGROUND,
        rtm_initial=initial,
        points=points,
        sources=SX,
    )
    metrics = dict(initial=score(BACKGROUND, initial, truth()))
    print(metrics)

    def save():
        np.savez_compressed(work / "results.npz", **arrays)
        (work / "metrics.json").write_text(json.dumps(metrics, indent=2))

    save()

    rtm = initial
    metrics[method] = []
    # Freeze picks, normalization and illumination inside each inner solve.
    for stage in range(2):
        p = picks(base, rtm, single=method == "single_dso")
        speed = None
        if method in ("local_dso", "single_dso"):
            model = sample_model(mesh, v0)
            ix, iz = (
                np.rint(p.midpoints[d].values / 25).astype(int) for d in ("x", "z")
            )
            speed = model[ix, iz] * u.m / u.s
        obj = functional(p, v0, method, speed=speed)
        if stage == 0 and method in ("dso", "illumination", "normalized_dso"):
            metrics["verification"] = verify(obj, v0, points)
        hist = []
        scale = 0.55
        eps = 0.008 / scale
        damping = 0.005

        def fun(a):
            t = time.monotonic()
            cost, g = obj.value_and_gradient(v0 + scale * (P @ a))
            if not hist:
                arrays[f"{method}_{stage}_gradient"] = g
            hist.append((cost, float(np.linalg.norm(g))))
            norm = 2 / abs(hist[0][0])
            length = np.hypot(a, eps)
            value = norm * cost + damping * (length - eps).sum()
            print(
                "TRIAL",
                stage,
                len(hist),
                round(time.monotonic() - t, 2),
                cost,
                value,
                np.linalg.norm(g),
                np.min(P @ a),
                np.max(P @ a),
                flush=True,
            )
            return value, norm * scale * (P.T @ g) + damping * a / length

        result = minimize(
            fun,
            np.zeros(P.shape[1]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * P.shape[1],
            options={"maxiter": iterations, "gtol": 1e-4},
        )
        v0 = v0 + scale * (P @ result.x)
        model = sample_model(mesh, v0)
        rtm = rtm_at(v0)
        key = f"{method}_{stage}"
        arrays[key + "_state"] = v0
        arrays[key + "_rtm"] = rtm
        arrays[key + "_trials"] = hist
        arrays[key + "_model"] = model
        arrays[method] = model
        arrays["rtm_" + method] = rtm
        metric = score(model, rtm, truth())
        metric.update(
            start_value=hist[0][0],
            end_value=hist[-1][0],
            iterations=result.nit,
            stop=result.message,
        )
        metrics[method].append(metric)
        print("RESULT", metric, flush=True)
        save()

    if method == "normalized_dso":
        metrics["recovered_gradient_check"] = verify(obj, v0, points)
        save()
    return arrays, metrics


def verify(obj, v, points):
    """Test a random direction on the native Vp mesh with frozen picks and weights."""
    rng = np.random.default_rng(665)
    dv = rng.normal(size=v.shape) * 0.1
    dv[
        (points[:, 0] < 300)
        | (points[:, 0] > 7700)
        | (points[:, 2] < 300)
        | (points[:, 2] > 1700)
    ] = 0.0
    f, g = obj.value_and_gradient(v)
    derivative = g @ dv
    eps = 0.0001
    fd = (obj.value(v + eps * dv) - obj.value(v - eps * dv)) / (2 * eps)
    steps = np.array([0.04, 0.02, 0.01])
    remainder = np.array(
        [abs(obj.value(v + t * dv) - f - t * derivative) for t in steps]
    )
    orders = np.log2(remainder[:-1] / remainder[1:])
    error = abs(fd - derivative) / max(abs(fd), abs(derivative))
    assert error < 1.0e-5 and orders[-1] > 1.8
    return dict(
        value=f,
        adjoint=derivative,
        central_difference=fd,
        relative_error=error,
        orders=orders.tolist(),
    )


def sample_model(mesh, v):
    """Evaluate the actual Q1 control with its hanging-node constraints at the plot samples."""
    values = 3000.0 + 1000.0 * (mesh.basis @ v)
    result = np.full(BACKGROUND.shape, np.nan)
    for _, a, b, c, d in mesh.cells.reshape(-1, 5):
        x0, z0 = mesh.points[a, [0, 2]]
        x1, z1 = mesh.points[c, [0, 2]]
        ix = np.flatnonzero((X >= x0 - 1.0e-6) & (X <= x1 + 1.0e-6))
        iz = np.flatnonzero((Z >= z0 - 1.0e-6) & (Z <= z1 + 1.0e-6))
        x = (X[ix, None] - x0) / (x1 - x0)
        z = (Z[iz] - z0) / (z1 - z0)
        result[np.ix_(ix, iz)] = (1 - z) * ((1 - x) * values[a] + x * values[b]) + z * (
            (1 - x) * values[d] + x * values[c]
        )
    assert np.isfinite(result).all()
    return result


def compare(project, work, store, site):
    arrays = {}

    def migration(name, forward, observed, grid, shifts, midpoints=None):
        job = im.ExtendedImageJob.from_forward(
            forward,
            name=name,
            grid=grid,
            shifts=shifts,
            midpoints=midpoints,
            observed=observed,
            backpropagate="data",
        )
        site.run(job, procs_per_job=1, check=True, timeout=1200)
        return job.images.open().image.values

    arrays["rtm_truth"] = migration(
        "truth_migration",
        survey(project, "truth", truth()),
        store,
        GRID,
        im.HalfShifts(x=[0] * u.m),
    )[:, :, 0].T
    print("true model", score(truth(), arrays["rtm_truth"], truth()))
    np.savez_compressed(work / "comparison.npz", **arrays)
    data = reflections(project, site, "single", [(1200, 0.05)], fc=5.0)
    aperture = np.clip((3400 - abs(SX[:, None] - RX[None, :])) / 1100, 0, 1)
    data.data = hilbert(data.values, axis=0).imag * aperture[None, :, None, :]
    single = fs.convert_traces(data, work / "single.h5", component="p", overwrite=True)
    h, tau = np.arange(-1200, 1201, 25), np.arange(-160, 161, 4)
    arrays.update(h=h, tau=tau)
    grid = fs.CartesianGrid(x=X * u.m, z=Z * u.m)
    shifts = im.HalfShifts(x=h * u.m, time=tau * u.ms)

    def at(depth):
        return dict(x=[4000] * u.m, z=np.atleast_1d(depth) * u.m)

    for key, obs, fc in [("survey", store, 7.5), ("isolated", single, 5.0)]:
        use = survey(project, key + "_correct", truth(), fc=fc)
        true = migration(key + "_true", use, obs, grid, shifts, at(1200))[0, 0]
        low = migration(
            key + "_low",
            survey(project, key + "_slow", truth() * 0.9, fc=fc),
            obs,
            grid,
            shifts,
            at([1075, 1200]),
        )[:, 0]
        arrays.update(
            {key + "_correct": true, key + "_slow": low[0], key + "_fixed": low[1]}
        )
        np.savez_compressed(work / "comparison.npz", **arrays)
    arrays.update(correct=true, slow=low[0], same_depth=low[1])
    base = im.ImagingProblem.from_forward(
        use,
        controls=im.MeshParameters(
            "vp", "layer0", frequency=6.0 * u.Hz, epw=4.0, artifact="reference_vp.h5"
        ),
        observed=single,
        site=site,
        submit_options={"procs_per_job": 1, "timeout": 1200},
    )
    q = im.ImageDomainProblem(base, grid=grid, shifts=shifts, midpoints=at(1200))
    arrays["dso_penalty"] = q.dso(3000 * u.m / u.s)[0, 0]
    arrays["highlight"] = q.illumination(None, sigma=(2.0, 3.0))[0, 0]
    np.savez_compressed(work / "comparison.npz", **arrays)
    return arrays


def reproduce(output, site, filtered=False, *, ablations=False):
    """Keep each control registry and job history in a separate project."""
    from scipy.ndimage import gaussian_filter1d

    store, records = experiment(output / "data", site)
    reference = output / "reference"
    arrays = compare(project_at(reference), reference, store, site)
    metrics = {
        "truth": score(truth(), arrays["rtm_truth"], truth()),
        "survey_gradient_check": {},
    }
    methods = ["dso", "illumination", "normalized_dso"]
    if ablations:
        methods.extend(["local_dso", "single_dso"])
    if filtered:
        methods.append("filtered")
    for method in methods:
        if method == "filtered":
            records.data = -gaussian_filter1d(
                records.values, 0.009 / DT, axis=0, order=2
            )
            store = fs.convert_traces(
                records, output / "filtered.h5", component="p", overwrite=True
            )
        work = output / method
        result, report = invert(project_at(work), work, store, site, method, 5)
        if method in ("dso", "illumination", "normalized_dso"):
            arrays.update(result)
            metrics["initial"] = report["initial"]
            metrics["survey_gradient_check"][method] = report["verification"]
        else:
            arrays.update({k: v for k, v in result.items() if method in k})
            if method == "filtered":
                arrays["rtm_filtered_start"] = result["rtm_initial"]
        metrics[method] = report[method]
        if "recovered_gradient_check" in report:
            metrics["recovered_gradient_check"] = report["recovered_gradient_check"]
        np.savez_compressed(output / "results.npz", **arrays)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    best = metrics["normalized_dso"][-1]
    assert best["rmse"] < metrics["initial"]["rmse"] and best["correlation"] > 0.8
    assert best["center_changes"][0] < -200 and best["center_changes"][1] > 200


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solver",
        type=Path,
        required=True,
        help="Double precision Sauce fs2d executable",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--filtered",
        action="store_true",
        help="Also test temporally differentiated reflections",
    )
    parser.add_argument(
        "--ablations", action="store_true", help="Include both local-speed DSO variants"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with fs.LocalSite(
        solver=args.solver.resolve(),
        n_workers=1,
        threads_per_worker=args.threads,
        environment={"OMPI_MCA_btl": "self"},
        local_directory=output / "workers",
        shutdown_on_completion=False,
    ) as site:
        reproduce(output, site, args.filtered, ablations=args.ablations)
