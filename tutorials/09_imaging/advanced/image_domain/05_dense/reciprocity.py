"""Direct, reciprocal mixed acoustic and elastic Green functions, with physical unit sources."""

import argparse
from pathlib import Path

import numpy as np
from survey_site import SOLVER, local_site

import frequensolve as fs

u = fs.ureg


def survey(project, name, fluid_source, res):
    sim = project.new_simulation(name=name, physics="coupled", dimension=2)
    m = fs.LayeredModel(
        dimension=2, x_limits=[0.0, 1.2] * u.km, attenuation_model="none"
    )
    m.add_surface(name="top", depth=0.0 * u.km)
    m.add_layer(
        name="water", properties=dict(vp=1.5 * u.km / u.s, rho=1.0 * u.g / u.cm**3)
    )
    m.add_surface(name="base", depth=0.2 * u.km)
    m.add_layer(
        name="solid",
        properties=dict(
            vp=2.3 * u.km / u.s, vs=1.2 * u.km / u.s, rho=2.0 * u.g / u.cm**3
        ),
    )
    m.add_surface(name="bottom", depth=0.8 * u.km)
    sim += m
    sim += m.hex_mesh_generator(n=[3, 2])
    sim.mesh.set_adapt(
        order=4, elems_per_wave=res, f_adapt=10.0, f_low=6.0, adapt_sources=0
    )
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        pml_wavelengths=0.65,
        boundaries=["x_min", "x_max", "z_min", "z_max"],
    )
    sim.solver = fs.SolverConfig.from_fs(dict(**SOLVER, execution="cpu"))
    sim.acquisition = fs.Acquisition()
    water = fs.Q_([[0.453, 0.092]], "km")
    rock = fs.Q_([[0.749, 0.483]], "km")
    if fluid_source:
        sim.acquisition.add_sources(
            kind="pressure_monopole", coords=water, amplitude=1 * u.m**3 / u.s**2
        )
        rec = fs.ReceiverComponent(
            name="uz", field="elastic:displacement", direction=[0, 1], units="m"
        )
    else:
        sim.acquisition.add_sources(
            kind="vector", coords=rock, direction=[0, 1], amplitude=1 * u.N
        )
        rec = fs.ReceiverComponent(name="p", field="acoustic:pressure", units="Pa")
    sim.acquisition.add_receiver_group(
        "port",
        fs.ReceiverNode(components=[rec]),
        coords=rock if fluid_source else water,
    )
    return sim


def experiment(solver, work, res):
    project = fs.Project(
        name="mixed",
        path=work,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
        missing_units="assume",
    )
    f = np.array([4.0, 6.0, 8.0, 10.0])
    pairs = []
    with local_site(solver, work) as site:
        for fluid, name in [(True, "monopole"), (False, "force")]:
            sim = survey(project, name, fluid, res)
            job = fs.FrequencyDomainJob("green", sim, f.tolist())
            site.run(job, check=True, procs_per_job=1, timeout=1200)
            record = job.traces.open().open_frequency_domain("port").load()
            print(record.dims, record.shape, record.values.ravel())
            pairs.append(
                record.sel(complex="real").values.ravel().astype(float)
                + 1j * record.sel(complex="imag").values.ravel()
            )
    u, p = pairs
    ratio = p / (u * (2 * np.pi * f) ** 2)
    print("p/(omega^2*u)", ratio)
    print("complex relative error", abs(ratio - 1))
    np.testing.assert_allclose(ratio, 1.0, rtol=0.005 if res >= 3 else 0.05, atol=0.0)
    np.savez(work / "test.npz", f=f, u=u, p=p, ratio=ratio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("solver", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--epw", type=float, default=3.0)
    args = parser.parse_args()
    experiment(args.solver.resolve(), args.work.resolve(), args.epw)
