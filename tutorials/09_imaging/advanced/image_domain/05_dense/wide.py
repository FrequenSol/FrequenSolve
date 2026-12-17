"""Two-way FE sensitivity and imaging of a density reflector below a water or solid layer."""

import argparse
import time
from pathlib import Path

import numpy as np
from survey_site import SOLVER, local_site

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging.data import TraceStoreRef

u = fs.ureg
SX = np.arange(200, 1801, 200)
RX = np.arange(120, 1881, 10)
VP = 2400.0
VS = 1250.0
DT = 0.0005
END = 1.6
FC = 8.0
FREQ = np.arange(2.5, 16.1, 0.625)
HX = np.arange(-320, 321, 8)
TAU = np.arange(-120, 121, 2)
DEPTH = np.arange(200, 921, 8)
start = time.monotonic()


def log(*text):
    print(round(time.monotonic() - start, 2), *text, flush=True)


def medium(project, name, kind, *, frequency=False, reflector=None, vp=VP, vs=VS):
    sim = project.new_simulation(name=name, physics=kind, dimension=2)
    earth = fs.LayeredModel(
        dimension=2, x_limits=[0.0, 2.0] * u.km, attenuation_model="none"
    )
    earth.add_surface(name="top", depth=0 * u.km)
    top = (
        dict(vp=1.5 * u.km / u.s, rho=1.0 * u.g / u.cm**3)
        if kind == "coupled"
        else dict(vp=1.9 * u.km / u.s, vs=0.95 * u.km / u.s, rho=1.8 * u.g / u.cm**3)
    )
    earth.add_layer(name="upper", properties=top)
    earth.add_surface(name="seafloor", depth=0.16 * u.km)

    def props(rho):
        return dict(vp=vp * u.m / u.s, vs=vs * u.m / u.s, rho=rho * u.g / u.cm**3)

    earth.add_layer(name="lower", properties=props(2.0))
    if reflector is not None:
        earth.add_surface(name="interface", depth=0.64 * u.km)
        earth.add_layer(name="base", properties=props(2.65 if reflector else 2.0))
    earth.add_surface(name="bottom", depth=0.96 * u.km)
    sim += earth
    sim += earth.hex_mesh_generator(n=[5, 2])
    sim.mesh.set_adapt(
        order=4,
        elems_per_wave=1.5,
        f_low=FC,
        adapt_sources=0,
        **({} if frequency else dict(f_adapt=FC)),
    )
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        pml_wavelengths=0.6,
        boundaries=["x_min", "x_max", "z_min", "z_max"],
    )
    sim.solver = fs.SolverConfig.from_fs(
        dict(**SOLVER, execution="cpu") if frequency else dict(execution="cpu")
    )
    sim.acquisition = fs.Acquisition(max_batch=len(SX))

    def location(x, z):
        return np.column_stack((x, np.full(len(x), z))) * u.m

    if kind == "coupled":
        sim.acquisition.add_sources(kind="pressure_monopole", coords=location(SX, 60))
        rc = fs.ReceiverComponent(name="p", field="acoustic:pressure", units="Pa")
    else:
        sim.acquisition.add_sources(
            kind="vector", coords=location(SX, 60), direction=[0.0, 1.0]
        )
        rc = fs.ReceiverComponent(
            name="uz", field="displacement", units="m", direction=[0.0, 1.0]
        )
    sim.acquisition.add_receiver_group(
        "surface", fs.ReceiverNode(components=[rc]), coords=location(RX, 80)
    )
    return sim


def transient(name, sim):
    return fs.TransientJob(
        name,
        sim,
        time=fs.TimeIntegration(
            0.0, END, dt=DT, scheme="central_difference", pml_frequency=FC
        ),
        source=fs.TimeFunction.ricker(FC, delay=0.24),
        point_source="dirac",
    )


def project_at(work):
    work.mkdir(parents=True, exist_ok=True)
    return fs.Project(
        name="case",
        path=work,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
        missing_units="assume",
    )


def generate(root, site, physics, part):
    folder = root / physics
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(procs_per_job=1, timeout=3600)
    project = project_at(folder / part)

    def record(tag, contrast, **kw):
        log(physics, tag)
        job = transient("data", medium(project, tag, physics, reflector=contrast, **kw))
        site.run(job, check=True, **options)
        tr = (
            job.traces.open()
            .read("surface")
            .load()
            .transpose("time", "source", "component", "receiver")
        )
        log(tag, tr.shape, float(abs(tr).max()))
        np.save(folder / (tag + ".npy"), tr.values[:, :, 0, :])
        return tr

    if part == "observations":
        truth = record("truth", True)
        other = record("direct", False)
        truth.data = truth.values - other.values
        fs.convert_traces(
            truth,
            folder / "observed.h5",
            component="p" if physics == "coupled" else "uz",
            overwrite=True,
        )
        log("Difference", float(abs(truth).max()))
    else:
        for prop, speed in [("vp", VP), ("vs", VS)]:
            a = record(prop, True, **{prop: 1.02 * speed})
            b = record(prop + "_direct", False, **{prop: 1.02 * speed})
            log("energy", prop, np.linalg.norm(a.values - b.values))


def migration(root, site, physics, part):
    folder = root / physics
    frequency = part.startswith("freq")
    project = project_at(folder / part)
    bg = medium(project, "migration", physics, frequency=frequency)
    controls = im.ControlSpace(
        **{
            k: im.MeshParameters(k, "lower", frequency=FC * u.Hz, epw=4.0)
            for k in ("vp", "vs")
        }
    )
    job = (
        fs.FrequencyDomainJob("template", bg, FREQ.tolist())
        if frequency
        else transient("template", bg)
    )
    base = im.ImagingProblem.from_forward(
        job,
        controls=controls,
        observed=TraceStoreRef(folder / "observed.h5"),
        site=site,
        submit_options=dict(procs_per_job=1, timeout=3600),
    )
    grid = fs.CartesianGrid(
        x=np.arange(680, 1321, 8) * u.m, z=np.arange(176, 945, 8) * u.m
    )
    shifts = im.HalfShifts.cuts(x=HX * u.m, time=TAU * u.ms)
    picks = dict(x=[1000], z=DEPTH)
    spec = {}
    if frequency:
        t = np.arange(round(END / DT) + 1) * DT
        a = (np.pi * FC * (t - 0.24)) ** 2
        spectrum = np.exp(-2j * np.pi * FREQ[:, None] * t) @ ((1 - 2 * a) * np.exp(-a))
        spec = dict(spectrum=spectrum, weights=np.full(len(FREQ), 2 * DT**2 * 0.625))
    if part == "frequency_old":
        spec["weights"] /= (2 * np.pi * FREQ) ** 2
    inv = im.ImageDomainProblem(
        base,
        grid=grid,
        shifts=shifts,
        midpoints=picks,
        contributions="reflections",
        **spec,
    )
    mask = np.exp(-0.5 * ((DEPTH - 640) / 120) ** 2)[:, None]
    objective = inv.objective(
        inv.dso(VP * u.m / u.s) / 320, normalize=True, weights=mask
    )
    dest = folder / (part + ".npz")
    out = dict(hx=HX, tau=TAU, z=DEPTH, mask=mask, freq=FREQ, sx=SX, rx=RX, dt=DT)

    def save(**kw):
        out.update(kw)
        np.savez_compressed(dest, **out)

    def update(vp, vs):
        return base.space.pack(
            {
                b.name: np.full(
                    b.size,
                    (dict(vp=vp, vs=vs)[b.key] * u.m / u.s).to(b.value_units).magnitude,
                )
                for b in base.space.resolved_blocks
            }
        ).values

    def trial(tag, v=None, gradient=False):
        log(physics, part, tag, "gradient" if gradient else "value")
        res = objective.linearize(v, gradient=gradient)
        stack = inv.read_image(res)
        ih = stack.values[:, 0, : len(HX)]
        it = stack.values[:, 0, np.flatnonzero(stack.offset_x.values == 0)]
        it = it[
            :,
            np.argsort(
                stack.offset_time.values[np.flatnonzero(stack.offset_x.values == 0)]
            ),
        ]
        log([(b.key, b.value_units) for b in base.space.resolved_blocks])
        log(
            tag,
            float(res.value),
            ih.shape,
            it.shape,
            np.max(abs(ih)),
            DEPTH[np.argmax(abs(ih[:, len(HX) // 2]))],
        )
        assert it.shape == (len(DEPTH), len(TAU))
        save(**{tag + "_hx": ih, tag + "_tau": it, tag + "_value": res.value})
        if gradient:
            for b in base.space.resolved_blocks:
                g = res.gradient[b.name]
                log(
                    "gradient",
                    b.name,
                    len(g),
                    np.linalg.norm(g),
                    g.sum(),
                    abs(g.sum()) / abs(g).sum(),
                )
                save(**{tag + "_" + b.key: g})
        return res

    if part.startswith("frequency_step"):
        base.restrict(frequencies=FREQ[:1]).vector()
        # A uniform fractional change in each lower-layer speed is an independent parameter.
        v = update(-0.06 * VP, -0.06 * VS)
        start = trial("initial", v, gradient=True)
        directions = np.array([update(VP, 0.0), update(0.0, VS)])
        slope = directions @ start.gradient.values
        d = -slope / np.linalg.norm(slope)
        save(slope=slope, initial_fraction=np.array([-0.06, -0.06]))
        for i, alpha in enumerate([0.03, 0.015, 0.0075, 0.00375]):
            candidate = trial("test" + str(i), v + alpha * (d @ directions))
            save(**{"fraction" + str(i): out["initial_fraction"] + alpha * d})
            log("step", alpha, slope, d, candidate.value)
            if candidate.value < start.value:
                save(accepted=i)
                break
        if "accepted" not in out:
            save(accepted=-1)
        return
    if part == "time_sensitivity":
        base.vector()
        for prop, speed in [("vp", VP), ("vs", VS)]:
            d = update(speed if prop == "vp" else 0.0, speed if prop == "vs" else 0.0)
            trial(prop + "_plus", 0.02 * d)
        return
    if part == "frequency_old":
        trial("true")
        return
    if part == "time":
        trial("true")
        trial("slow", update(-0.06 * VP, -0.06 * VS))
        return
    ref = trial("true", gradient=True)
    for prop, speed in [("vp", VP), ("vs", VS)]:
        d = update(speed if prop == "vp" else 0.0, speed if prop == "vs" else 0.0)
        if part == "frequency_small":
            d = d * 0.001
        for sign, tag in [(-1, "minus"), (1, "plus")]:
            trial(prop + "_" + tag, sign * 0.02 * d)
        adj = float(ref.gradient.values @ d)
        fd = (out[prop + "_plus_value"] - out[prop + "_minus_value"]) / 0.04
        log(prop, "directional derivative and 2% secant", adj, fd)
        save(**{prop + "_slope": adj, prop + "_secant": fd})
    trial("slow", update(-0.06 * VP, -0.06 * VS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("solver", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("physics", choices=["elastic", "coupled"])
    p.add_argument(
        "part",
        choices=[
            "observations",
            "perturbations",
            "time",
            "time_sensitivity",
            "frequency",
            "frequency_step",
            "frequency_old",
            "frequency_small",
        ],
    )
    args = p.parse_args()
    work = args.work.resolve()
    with local_site(
        args.solver.resolve(), work / (args.physics + "_" + args.part)
    ) as site:
        if args.part in ["observations", "perturbations"]:
            generate(work, site, args.physics, args.part)
        else:
            migration(work, site, args.physics, args.part)
