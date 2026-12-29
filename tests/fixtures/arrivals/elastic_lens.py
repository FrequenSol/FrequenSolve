import numpy as np
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.seismic.traces import TraceDataset

u = fs.ureg
X = np.arange(0.0, 1601.0, 10)
Z = np.arange(0.0, 1201.0, 10)
SHOTS = 13


def lens(x, z):
    return np.exp(-0.5 * (((x - 800) / 140) ** 2 + ((z - 600) / 105) ** 2))


def model(project, name, field, dvp=0.0, dvs=0.0, reflection=False):
    sim = project.new_simulation(name=name, physics="elastic", dimension=2)
    earth = fs.LayeredModel(
        dimension=2, x_limits=[0, 1600] * u.m, attenuation_model="none"
    )
    x, z = X, Z

    def speed(v, change):
        return xr.DataArray(
            v * (1 + change),
            dims=("x", "z"),
            coords={"x": ("x", x, {"units": "m"}), "z": ("z", z, {"units": "m"})},
            attrs={"units": "m/s"},
        )

    earth.add_surface(name="top", depth=0 * u.m)
    earth.add_layer(
        name="upper",
        properties=dict(
            vp=speed(3000, dvp), vs=speed(1500, dvs), rho=2000 * u.kg / u.m**3
        ),
    )
    if reflection:
        earth.add_surface(name="reflector", depth=950 * u.m)
        earth.add_layer(
            name="lower",
            properties=dict(
                vp=3300 * u.m / u.s, vs=1650 * u.m / u.s, rho=2450 * u.kg / u.m**3
            ),
        )
    earth.add_surface(name="base", depth=1200 * u.m)
    sim += earth
    sim += earth.hex_mesh_generator(n=[4, 3])
    sim.mesh.set_adapt(order=4, elems_per_wave=2.0, f_adapt=9.0, adapt_sources=0)
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        pml_wavelengths=0.55,
        pml_cfs_frequency=1.0,
        boundaries=["x_min", "x_max", "z_min", "z_max"],
    )
    sim.solver = fs.SolverConfig.from_fs(dict(mode="fast"))
    acq = fs.Acquisition(max_batch=SHOTS)
    sx = np.linspace(140, 1460, SHOTS)
    acq.add_sources(
        kind="vector",
        direction=[1.0, 0.0],
        coords=fs.Q_(np.c_[sx, np.full(sx.size, 100.0)], "m"),
    )
    rx = np.arange(100.0, 1501.0, 20.0)
    node = fs.ReceiverNode(
        components=[
            fs.ReceiverComponent(name=k, field=field, direction=d, units="m/s")
            for k, d in [("vx", [1, 0]), ("vz", [0, 1])]
        ]
    )
    acq.add_receiver_group(
        "line",
        node,
        coords=fs.Q_(np.c_[rx, np.full(rx.size, 80.0 if reflection else 1100.0)], "m"),
    )
    sim += acq
    return sim


def traces(job):
    with TraceDataset.open(job.trace_manifest.packed_file) as ds:
        return np.stack(
            [
                ds.fd("line", c, source=i).values
                for i in range(1, SHOTS + 1)
                for c in ("vx", "vz")
            ]
        ).astype(np.complex128)


def migrate(site, project, field, reflection, frequencies):
    # Only the observed data use the lens. The migration and trial step have no location prior.
    contrast = -0.06 * lens(X[:, None], Z[None, :])
    truth = model(project, "truth", field, reflection=reflection, dvs=contrast)
    background = model(project, "background", field, reflection=reflection)
    # Ricker power spectrum, applied once to the image stack.
    ratio = frequencies / 5.0
    weights = ratio**4 * np.exp(-2 * ratio**2)
    weights /= weights.sum()
    observed = fs.FrequencyDomainJob("data", truth, frequencies)
    site.run(observed, check=True, procs_per_job=1)
    forward = fs.FrequencyDomainJob("forward", background, frequencies)
    grid = fs.CartesianGrid(
        x=np.arange(100, 1501, 10) * u.m, z=np.arange(150, 1051, 10) * u.m
    )
    modes = {pair: f"energy:{pair}" for pair in ("PP", "PS", "SP", "SS")}
    job = im.ExtendedImageJob.from_forward(
        forward,
        name="images",
        grid=grid,
        images={
            "full": "energy:elastic",
            **modes,
            "vp": ("fwi:elastic", "vp"),
            "vs": ("fwi:elastic", "vs"),
        },
        observed=observed,
        backpropagate="residual",
        shifts=im.HalfShifts(x=[0] * u.m),
        weights=weights,
    )
    site.run(job, check=True, procs_per_job=1)
    ds = job.images.open().sel(offset_x=0)
    fields = {k: ds[k].transpose("z", "x").values for k in [*modes, "full", "vp", "vs"]}
    return (
        dict(
            x=ds.x.values,
            z=ds.z.values,
            frequencies=frequencies,
            weights=weights,
            **fields,
        ),
        observed,
        job.native_job,
    )
