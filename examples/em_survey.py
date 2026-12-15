"""Compare MT and controlled-source responses over a buried conductor.

Run the 2D reference with --output NEW_DIR --solver /path/to/fs2d.
The 3D default uses single-precision GPU-resident SYCL with fs3d_s.
Use --prepare to author a portable project for a separate launch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import warnings
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np

import frequensolve as fs
from frequensolve import em, imaging

FREQUENCIES = [1.0, 4.0, 16.0, 8.0]
TRUTH = np.log([1.4, 4.0, 2.5, 1.1, 2.0, 3.0])


def conductivity(coefficients, dimension):
    # Two rows of three interior nodes with a zero-contrast rim.
    shape = (5, 4) if dimension == 2 else (5, 3, 4)
    values = np.zeros(shape)
    interior = values[(slice(1, -1),) * dimension]
    interior[:] = np.asarray(coefficients).reshape(interior.shape, order="F")
    grid = fs.TensorHatControl(
        axes=list("xz" if dimension == 2 else "xyz"),
        shape=shape,
        origin=[2.0, 0.2] if dimension == 2 else [2.0, 1.0, 0.2],
        spacing=[1.0, 0.6] if dimension == 2 else [1.0, 2.0, 0.6],
        coefficients=values.ravel(order="F"),
        units="km",
    )
    return fs.ParameterizedProperty(
        {"value": 0.01, "units": "S/m"},
        id="sigma",
        control=grid,
        transform="log",
    )


def acquisition(mode, dimension):
    x = np.linspace(1.07, 6.93, 49)
    if dimension == 2:
        sites = [[i, 0.035] for i in x]
        tx = [[i, 0.16] for i in [1.61, 2.83, 4.03, 5.17, 6.39]]
        direction = [0.0, 0.0, -1.0]
    else:
        sites = [[i, j, 0.035] for j in np.linspace(1.05, 4.95, 17) for i in x]
        tx = [[i, 3.11, 0.16] for i in [1.61, 2.83, 4.03, 5.17, 6.39]]
        direction = [0.0, 1.0, 0.0]
    if mode == "mt":
        return em.magnetotelluric(sites, resistivity_ohm_m=[100.0])
    return em.controlled_source(sites, tx, direction=direction, moment=1000.0)


def build(
    root,
    mode,
    coefficients,
    *,
    dimension=2,
    nx=24,
    order=3,
    ranks=1,
    backend="direct",
    frequencies=FREQUENCIES,
    fixed_grid=False,
    tolerance=1e-4,
):
    project = fs.Project(name="em", path=root, load_if_exists=False)
    sim = project.new_simulation(
        name=mode,
        physics="em",
        dimension=dimension,
        units={"length": "km", "velocity": "km/s"},
    )
    sim.extra.update(em_reference_conductivity=0.01, l2_projection={"enabled": False})
    extent = {} if dimension == 2 else {"y_limits": [0.0, 6.0]}
    model = fs.LayeredModel(
        name="earth", dimension=dimension, x_limits=[0.0, 8.0], **extent
    )
    model.add_surface(0.0, name="top")
    properties = {"conductivity": conductivity(coefficients, dimension)}
    model.add_layer(
        name="earth",
        physics="em:geophysics",
        properties=properties,
    )
    model.add_surface(4.0, name="base")
    sim += model
    # Four physical roots in either dimension keep the initial partition coarse.
    # nx controls only the size cap on the adapted mesh.
    n = [4, 1] if dimension == 2 else [2, 2, 1]
    sim += model.hex_mesh_generator(n)
    hmax = 8.01 / nx
    if fixed_grid and mode == "csem":
        # Freeze the upper size limit across this known model family. Leave
        # local attenuation, interfaces and dipole grading to the backend.
        sigma_max = 0.01 * np.exp(TRUTH.max())
        skin_m = 1 / np.sqrt(np.pi * max(frequencies) * em.MU0 * sigma_max)
        hmax = min(hmax, 0.5 * skin_m / 1000)
    sim.mesh.set_adapt(
        order=order,
        elems_per_wave=2.0,
        adapt_order=False,
        hmax=hmax,
        f_low=min(frequencies),
        f_high=max(frequencies),
    )
    if mode == "csem" and fixed_grid:
        sim.mesh.adapt.f_adapt = max(frequencies)
    if ranks > 1:
        sim.mesh.set_parallel(distribute=True, ranks_per_part=ranks)
    sim += fs.BoundaryCondition(
        conditions=["impedance"],
        boundaries=[
            axis + side
            for axis in ("xz" if dimension == 2 else "xyz")
            for side in ("_min", "_max")
        ],
    )
    sim += acquisition(mode, dimension)
    sim += fs.Discretization(form_execution="compiled", DPG_alpha=1.0)
    if backend == "direct":
        sim += fs.SolverConfig(
            precision="double",
            gpu_backend="none",
            grids=1,
            coarse_solver="mumps",
            relaxed_assembly=False,
            schur_precision="fp64",
        )
    else:
        device = backend == "sycl"
        sim += fs.SolverConfig(
            precision="single",
            mode="fast",
            schur_precision="fp32",
            iterative_refinement=True,
            grids=3,
            coarse_solver="pcg",
            tolerance=tolerance,
            max_iter=500,
            gpu_backend="sycl:fp32" if device else "none",
            **(
                dict(
                    execution="gpu",
                    forms_backend="sycl",
                    forms_precision="fast",
                    forms_contraction_precision="fp32",
                    gpu_diagnostics="trace",
                )
                if device
                else {}
            ),
        )
    sim.validate().raise_for_errors()
    outputs = fs.JobOutputs(units={"fields": {"electric": "V/m", "magnetic": "T"}})
    job = fs.FrequencyDomainJob("survey", sim, list(frequencies), outputs=outputs)
    return sim, job


def verify_residency(task, ranks, *, require_refinement=False):
    """Require a completed resident Krylov iteration on every participating rank."""
    if task["status"]["state"] != "success" or task["resources"]["mpi_ranks"] != ranks:
        raise RuntimeError("Failed task or unexpected MPI rank count")
    phases = task["resources"]["assembly_phases"]
    counters = phases["counters"]
    if phases["ranks"] != ranks or (ranks > 1 and not phases["reduced"]):
        raise RuntimeError("Missing rank reduction")
    for key in ("solve/resident_calls", "solve/resident_iterations"):
        row = counters[key]
        if row["max"] <= 0 or row["sum"] != row["max"] * ranks:
            raise RuntimeError(f"Incomplete device execution for {key}: {row}")
    for key in (
        "forms/cpu_elements",
        "forms/fallback",
        "forms/resident_failed",
        "forms/resident_recovered",
        "forms/host_sampled",
        "patches/cpu",
        "patches/cpu_retry",
        "recover/cpu_macros",
        "macro/coarse_device_failed",
        "macro/device_failed",
    ):
        if counters.get(key, {}).get("sum", 0):
            raise RuntimeError(f"Unexpected fallback or failure for {key}")
    if (
        counters["forms/device"]["sum"] != counters["forms/elements"]["sum"]
        or counters["forms/device"]["sum"] <= 0
    ):
        raise RuntimeError("Incomplete device assembly")
    if not sum(
        counters.get("patches/" + key, {}).get("sum", 0)
        for key in ("device", "resident")
    ):
        raise RuntimeError("Missing GPU patch assembly")
    conv = task["solver"]["convergence"]
    solves = conv["solves"]
    # In mixed precision the inner PCG target can be much looser than the
    # global acceptance threshold. Only a resident wide correction with
    # a verified final residual can accept these inner exits.
    rejected = counters.get("solve/resident_failures", {}).get("sum", 0)
    if require_refinement or rejected:
        misc = task.get("misc", {})
        if (
            misc.get("refinement_resident_rank0") != 1
            or misc.get("refinement_device_peak_bytes_rank0", 0) <= 0
            or misc.get("refinement_device_nanoseconds_rank0", 0) <= 0
            or rejected > counters["solve/resident_calls"]["sum"]
            or not all(0 <= s["residual"] <= s["tolerance"] for s in solves)
        ):
            raise RuntimeError(
                "Missing or unsuccessful resident iterative refinement (fallback risk)"
            )
    if (
        not solves
        or not conv["converged"]
        or any(not row["converged"] for row in solves)
    ):
        raise RuntimeError("Krylov iteration failed")
    if counters["solve/resident_calls"]["max"] < len(solves) or counters[
        "solve/resident_iterations"
    ]["max"] != sum(row["iterations"] for row in solves):
        raise RuntimeError("Not all reported Krylov solves have device evidence")


def check_log(log, ranks):
    """Check the chosen device and the transport printed by FS_MG."""
    routes = [
        line
        for line in log.read_text(errors="replace").splitlines()
        if "FS_MG backend:" in line
    ]
    if not routes or any(
        "FS_MG backend: sycl" not in line
        or (ranks > 1 and "comm: device MPI" not in line)
        for line in routes
    ):
        raise RuntimeError(f"Missing SYCL or device MPI evidence in {log}")
    return routes[0].strip()


def solve(solver, job, dest, *, threads=4, ranks=1, mesh=False, index=1, gpu=False):
    dest.mkdir(parents=True, exist_ok=True)
    project = Path(json.loads(job.read_text())["project_path"])
    command = [
        str(solver),
        "-j",
        str(job),
        "-i",
        str(index),
        "--result-dir",
        str(dest),
        "--tmp-directory",
        str(project / "tmp"),
        "-nthreads",
        str(threads),
    ]
    if mesh:
        command.extend(["--mesh", "--work-directory", str(project)])
    elif ranks > 1:
        command = ["mpirun", "-np", str(ranks)] + command
    log = dest / f"task-{index}.log"
    with log.open("w") as stream:
        run = subprocess.run(
            command, cwd=project, stdout=stream, stderr=subprocess.STDOUT
        )
    if run.returncode:
        raise RuntimeError(f"Solver exited with {run.returncode}, see {log}")
    if not mesh:
        task = json.loads(
            (dest / f"_fs_run/tasks/task_{index:06d}/result.json").read_text()
        )
        if (
            task["status"]["state"] != "success"
            or not task["solver"]["convergence"]["converged"]
        ):
            raise RuntimeError(f"Solver did not converge, see {log}")
        if gpu:
            verify_residency(task, ranks, require_refinement=True)
            check_log(log, ranks)


def forward(
    solver,
    root,
    mode,
    coefficients,
    *,
    threads=4,
    ranks=1,
    backend="direct",
    frequencies=FREQUENCIES,
    **kwargs,
):
    sim, survey = build(
        root,
        mode,
        coefficients,
        ranks=ranks,
        backend=backend,
        frequencies=frequencies,
        **kwargs,
    )
    job = survey.save()
    solve(solver, job, root / "mesh", mesh=True, threads=threads)
    fields = []
    for index, f in enumerate(frequencies, 1):
        result = root / f"result{index}"
        solve(
            solver,
            job,
            result,
            threads=threads,
            ranks=ranks,
            index=index,
            gpu=backend == "sycl",
        )
        (shard,) = (result / "traces/shards").glob("*.h5")
        fields.append(em.read_fields(shard, frequency_hz=f))
    return sim, np.stack(fields)


def born_job(root, sim, index, frequency):
    """One assembled total-Gram Maxwell tangent, with exterior excitation fixed."""
    direction = conductivity(np.eye(len(TRUTH))[index], 2).coefficients
    input_file = root / f"direction{index}.h5"
    with h5py.File(input_file, "w") as h5:
        h5["controls/sigma"] = direction
    job = imaging.ControlGradientJob(
        f"born{index}",
        sim,
        [frequency],
        kind="born",
        direction=input_file,
        gram_derivative="total",
        outputs=fs.JobOutputs(units={"fields": {"electric": "V/m", "magnetic": "T"}}),
    )
    return job


def born(solver, root, sim, index, frequency, threads, ranks=1, backend="direct"):
    job = born_job(root, sim, index, frequency)
    result = root / f"born{index}"
    solve(
        solver, job.save(), result, threads=threads, ranks=ranks, gpu=backend == "sycl"
    )
    (shard,) = (result / "traces/shards").glob("*.h5")
    return em.read_fields(shard, frequency_hz=frequency, group="field_inc")


def mt_scale(frequency):
    return np.array([np.sqrt(2 * np.pi * frequency * em.MU0 * 100)] * 2 + [1])[:, None]


def observable(mode, fields, frequency, tangent=None):
    """Scale Z by the background impedance magnitude and use along-strike E for CSEM."""
    if mode == "mt":
        response = em.MTResponse(fields, frequency_hz=frequency, dimension=2)
        transfer = response.transfer if tangent is None else response.jvp(tangent)
        return transfer / mt_scale(frequency)
    return (fields if tangent is None else tangent)[:, 2, :]


def real_vector(values):
    return np.stack([values.real, values.imag], axis=-1).ravel()


def check_adjoint(
    solver,
    root,
    sim,
    mode,
    fields,
    weights,
    jac,
    *,
    threads=3,
    ranks=1,
    backend="direct",
    whitening=None,
):
    """Compare a random observable covector against all six Born columns.

    Encode the field dual as a synthetic L2 residual in a disposable copy
    of this example's dense SI trace. Never modify the measured trace.
    """
    frequency = FREQUENCIES[1]
    expected = jac.T @ real_vector(weights)
    if whitening is not None:
        weights = whitening.adjoint(weights)
    if mode == "mt":
        scale = mt_scale(frequency)
        dual = em.MTResponse(fields, frequency_hz=frequency, dimension=2).vjp(
            weights / scale
        )
    else:
        dual = np.zeros_like(fields)
        dual[:, 2, :] = weights
    (shard,) = (root / "result1/traces/shards").glob("*.h5")
    observed = root / "adjoint_test.h5"
    copyfile(shard, observed)
    with h5py.File(observed, "r+") as h5:
        d = h5["field"]

        def labels(key):
            return (
                np.asarray(d.attrs["value_convention_" + key])
                .astype(str)
                .ravel()
                .tolist()
            )

        if (
            labels("representation") != ["physical"]
            or labels("components") != "e1 e2 e3 h1 h2 h3".split()
            or labels("primal_units") != ["V/m"] * 3 + ["T"] * 3
        ):
            raise ValueError(
                "The adjoint check needs the original physical SI channel order"
            )
        obs = (fields - dual).transpose(2, 1, 0)
        d[:] = np.stack((obs.real, obs.imag), axis=-1)
    job = imaging.ControlGradientJob(
        "pullback",
        sim,
        [frequency],
        kind="rtm",
        observed={"field": observed},
        gradient=root / "gradient.h5",
        objective_file=root / "objective.h5",
        gram_derivative="total",
        sensitivity_quadrature="wavefield",
        outputs=fs.JobOutputs(units={"fields": {"electric": "V/m", "magnetic": "T"}}),
    )
    solve(
        solver,
        job.save(),
        root / "pullback",
        ranks=ranks,
        threads=threads,
        gpu=backend == "sycl",
    )
    with h5py.File(root / "gradient_1.h5") as h:
        gradient = (
            h["controls/sigma"][:]
            .reshape((5, 4), order="F")[1:-1, 1:-1]
            .ravel(order="F")
        )
    return float(np.linalg.norm(gradient - expected) / np.linalg.norm(expected))


def recover(
    solver,
    root,
    mode,
    background,
    truth,
    *,
    threads,
    nx,
    order,
    backend="direct",
    ranks=1,
    iterations=4,
    uncertainty_weighted=False,
    tolerance=1e-4,
):
    """Small Gauss-Newton inverse problem using native Born fields at 4 Hz."""
    freq = FREQUENCIES[1]
    anomaly = observable(mode, truth[1], freq) - observable(mode, background[1], freq)
    anomaly_norm = np.linalg.norm(anomaly)
    rng = np.random.default_rng(91)
    noise = rng.normal(size=anomaly.shape) + 1j * rng.normal(size=anomaly.shape)
    clean = observable(mode, truth[1], freq)
    whitening = None
    if uncertainty_weighted:
        # Give every fifth station five times the per-quadrature noise.
        # The expected squared noise norm is 1% squared of the anomaly power.
        sigma = np.ones(clean.shape)
        sigma[::5] = 5.0
        sigma *= 0.01 * anomaly_norm / (np.sqrt(2) * np.linalg.norm(sigma))
        data = clean + sigma * noise
        whitening = em.DataWhitening(data, floor=sigma)
    else:
        data = clean + 0.01 * anomaly_norm * noise / np.linalg.norm(noise)

    def weighted(values):
        return values if whitening is None else whitening.apply(values)

    scale = np.linalg.norm(weighted(anomaly))
    x = np.zeros_like(TRUTH)
    history = []
    for step in range(iterations + 1):
        path = root / f"step{step}"
        sim, fields = forward(
            solver,
            path,
            mode,
            x,
            nx=nx,
            order=order,
            frequencies=[freq],
            threads=threads,
            ranks=ranks,
            backend=backend,
            tolerance=tolerance,
        )
        raw = observable(mode, fields[0], freq) - data
        residual = real_vector(weighted(raw)) / scale
        cost = float(np.linalg.norm(residual))
        history.append(dict(relative_error=cost, log_contrast=x.tolist()))
        if whitening is not None:
            history[-1]["whitened_rms"] = float(
                np.linalg.norm(weighted(raw)) / np.sqrt(2 * raw.size)
            )
        print(mode, step, cost, x, flush=True)
        if step == iterations:
            break
        columns = []
        for j in range(len(x)):
            tangent = born(solver, path, sim, j, freq, threads, ranks, backend)
            columns.append(
                real_vector(weighted(observable(mode, fields[0], freq, tangent)))
                / scale
            )
        jac = np.column_stack(columns)
        if step == 0:
            gen = np.random.default_rng(42)
            weights = gen.normal(size=anomaly.shape) + 1j * gen.normal(
                size=anomaly.shape
            )
            error = check_adjoint(
                solver,
                path,
                sim,
                mode,
                fields[0],
                weights,
                jac * scale,
                threads=threads,
                ranks=ranks,
                backend=backend,
                whitening=whitening,
            )
            history[-1]["adjoint_relative_error"] = error
            if not np.isfinite(error) or (backend == "direct" and error > 1.0e-5):
                raise RuntimeError(f"Receiver and native adjoints disagree by {error}")
        # Levenberg damping limits steps in poorly illuminated directions.
        update = np.linalg.lstsq(
            np.vstack([jac, 0.025 * np.eye(len(x))]),
            np.concatenate([-residual, np.zeros_like(x)]),
            rcond=None,
        )[0]
        x += update / max(1.0, np.max(np.abs(update)) / 0.65)
    _, predicted = forward(
        solver,
        root / "held_out",
        mode,
        x,
        nx=nx,
        order=order,
        frequencies=[FREQUENCIES[-1]],
        threads=threads,
        ranks=ranks,
        backend=backend,
        tolerance=tolerance,
    )

    def held(y):
        return observable(mode, y, FREQUENCIES[-1])

    error = np.linalg.norm(held(predicted[0]) - held(truth[-1])) / np.linalg.norm(
        held(truth[-1]) - held(background[-1])
    )
    report = {
        "mode": mode,
        "history": history,
        "training_hz": freq,
        "uncertainty_weighted": uncertainty_weighted,
        "unseen_hz": FREQUENCIES[-1],
        "held_out_secondary_error": float(error),
        "relative_model_error": float(
            np.linalg.norm(x - TRUTH) / np.linalg.norm(TRUTH)
        ),
    }
    (root / "recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return x, predicted[0]


def prepare_remote(project, remote, mode, coefficients, *, linearize=False, **options):
    """Stage portable inputs with the SDK's project-path rewrite."""
    sim, job = build(project, mode, coefficients, **options)
    stage(job, project, remote)
    if linearize:
        for j in range(len(TRUTH)):
            stage(born_job(project, sim, j, FREQUENCIES[1]), project, remote)


def stage(job, project, remote):
    for local, target in (
        job.save_for_remote("pvc", remote),
        job.save_simulation_for_remote("pvc", remote),
        *job.remote_input_files(remote),
    ):
        path = project / "upload" / target.relative_to(remote)
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(local, path)


def retrieve(dest, index, f, ranks, group="field"):
    task = json.loads(
        (dest / f"_fs_run/tasks/task_{index:06d}/result.json").read_text()
    )
    verify_residency(task, ranks, require_refinement=True)
    route = check_log(dest / "task.log", ranks)
    (shard,) = (dest / "traces/shards").glob("*.h5")
    fields = em.read_fields(shard, frequency_hz=f, group=group)
    evidence = {
        "frequency_hz": f,
        "ranks": ranks,
        "route": route,
        "refinement": {
            k: v for k, v in task["misc"].items() if k.startswith("refinement_")
        },
        "total_dofs": task["misc"]["fine_grid_dofs"],
        "active_dofs": task["misc"].get("active_solve_dofs"),
        "device_log": [
            line.strip()
            for line in (dest / "task.log").read_text(errors="replace").splitlines()
            if "FS SYCL memory:" in line
            or "Resident iterative refinement after step" in line
        ],
        "job": dest.name,
        "threads": task["resources"]["openmp_threads"],
        "solves": task["solver"]["convergence"]["solves"],
        "counters": {
            k: v
            for k, v in task["resources"]["assembly_phases"]["counters"].items()
            if k.startswith(("forms/", "patches/", "solve/", "macro/"))
        },
    }
    return fields, evidence


def collect(root, ranks, *, linearize=False):
    fields, results = [], []
    for i, f in enumerate(FREQUENCIES, 1):
        sample, report = retrieve(root / f"result{i}", i, f, ranks)
        fields.append(sample)
        results.append(report)
    if linearize:
        for j in range(len(TRUTH)):
            tangent, report = retrieve(
                root / f"born{j}", 1, FREQUENCIES[1], ranks, "field_inc"
            )
            results.append(report)
            fields.append(tangent)
    (root / "residency.json").write_text(json.dumps(results, indent=2))
    return np.stack(fields)


def check_grids(root, fixed_grid):
    """Catch obvious grid changes before subtracting two large primary fields."""
    for i, frequency in enumerate(FREQUENCIES, 1):
        sizes = []
        for key in ("background", "target"):
            result = root / key / f"result{i}/_fs_run/tasks/task_{i:06d}/result.json"
            misc = json.loads(result.read_text())["misc"]
            sizes.append(
                (
                    misc["fine_grid_elements"],
                    misc["fine_grid_dofs"],
                    misc["active_solve_dofs"],
                )
            )
        if sizes[0] != sizes[1]:
            message = (
                f"Different CSEM grids at {frequency:g} Hz ({sizes[0]} vs {sizes[1]}). "
                "Near-source differences may be dominated by mesh changes."
            )
            if fixed_grid:
                raise RuntimeError(message)
            warnings.warn(
                message + " Rerun both models with --fixed-grid.", stacklevel=2
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["mt", "csem", "both"], default="both")
    parser.add_argument("--dimension", type=int, choices=[2, 3], default=2)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--nx", type=int, default=24, help="Target cells across 8 km")
    parser.add_argument(
        "--backend",
        choices=["direct", "mg", "sycl"],
        help="Default to direct in 2D and GPU-resident SYCL in 3D",
    )
    parser.add_argument(
        "--tolerance", type=float, help="Relative FS_MG solve tolerance (default 1e-4)"
    )
    parser.add_argument("--invert", action="store_true")
    parser.add_argument(
        "--uncertainty-weighted",
        action="store_true",
        help="Invert synthetic data with known station-dependent standard errors",
    )
    parser.add_argument(
        "--fixed-grid",
        action="store_true",
        help="Use a common adaptation frequency and skin-depth cap for 3D CSEM",
    )
    parser.add_argument(
        "--linearize",
        action="store_true",
        help="Include six 4 Hz background Born columns for remote 2D execution",
    )
    exclusive = parser.add_mutually_exclusive_group()
    exclusive.add_argument("--prepare", type=Path, metavar="REMOTE_ROOT")
    exclusive.add_argument(
        "--collect", action="store_true", help="Check retrieved SYCL results"
    )
    args = parser.parse_args()
    if args.backend is None:
        args.backend = "sycl" if args.dimension == 3 else "direct"
    if args.tolerance is not None:
        if args.backend == "direct" or args.collect:
            parser.error("--tolerance requires an MG or SYCL solve or preparation")
        if not 0 < args.tolerance < 1:
            parser.error("Use a relative tolerance between zero and one")
        if args.tolerance <= 1e-7:
            parser.error("Single-precision multigrid requires tolerance above 1e-7")
    if (
        args.threads < 1
        or args.ranks < 1
        or args.nx < 8
        or args.nx % 8
        or args.order < 1
    ):
        parser.error(
            "Use positive thread/rank counts and order, and nx a positive multiple of 8"
        )
    if args.invert and (args.dimension != 2 or args.collect or args.prepare):
        parser.error("Recovery runs a 2D solver on the current machine")
    if args.uncertainty_weighted and not args.invert:
        parser.error("--uncertainty-weighted requires --invert")
    if args.linearize and (args.dimension != 2 or not (args.prepare or args.collect)):
        parser.error("Use --linearize for a 2D --prepare or --collect run")
    if args.prepare and (not args.prepare.is_absolute() or args.backend != "sycl"):
        parser.error("Use --prepare with an absolute project root and --backend sycl")
    if not args.prepare and not args.collect and not args.solver:
        parser.error("--solver is required for local runs")
    if args.fixed_grid and args.dimension != 3:
        parser.error("--fixed-grid is for the 3D survey")
    options = dict(
        fixed_grid=args.fixed_grid,
        nx=args.nx,
        order=args.order,
        dimension=args.dimension,
        ranks=args.ranks,
        backend=args.backend,
        tolerance=args.tolerance or 1e-4,
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.collect)
    for mode in ["mt", "csem"] if args.mode == "both" else [args.mode]:
        summary = dict(
            frequencies=FREQUENCIES, log_contrast=TRUTH, dimension=args.dimension
        )
        for key, model in [("background", np.zeros_like(TRUTH)), ("target", TRUTH)]:
            root = output / mode / key
            linearize = args.linearize and key == "background"
            if args.prepare:
                prepare_remote(
                    root,
                    args.prepare / mode / key,
                    mode,
                    model,
                    linearize=linearize,
                    **options,
                )
            elif args.collect:
                values = collect(root, args.ranks, linearize=linearize)
                summary[key] = values[: len(FREQUENCIES)]
                if linearize:
                    summary["jacobian"] = np.stack(
                        [
                            observable(mode, values[1], FREQUENCIES[1], tangent)
                            for tangent in values[len(FREQUENCIES) :]
                        ]
                    )
            else:
                _, summary[key] = forward(
                    args.solver.resolve(),
                    root,
                    mode,
                    model,
                    threads=args.threads,
                    **options,
                )
        if args.prepare:
            continue
        if mode == "csem" and args.dimension == 3:
            check_grids(output / mode, args.fixed_grid)
        if args.invert:
            summary["recovered"], summary["held_out"] = recover(
                args.solver.resolve(),
                output / mode / "inversion",
                mode,
                summary["background"],
                summary["target"],
                threads=args.threads,
                nx=args.nx,
                order=args.order,
                backend=args.backend,
                ranks=args.ranks,
                uncertainty_weighted=args.uncertainty_weighted,
                tolerance=args.tolerance or 1e-4,
            )
        np.savez_compressed(output / f"{mode}.npz", **summary)


if __name__ == "__main__":
    main()
