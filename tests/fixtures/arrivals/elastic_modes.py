import numpy as np

import frequensolve as fs

u = fs.ureg


def model(project, name, contrast, source, shots=7):
    sim = project.new_simulation(name=name, physics="elastic", dimension=2)
    earth = fs.LayeredModel(
        dimension=2, x_limits=[0, 1200] * u.m, attenuation_model="none"
    )
    earth.add_surface(name="top", depth=0 * u.m)
    for layer, d, z in [("upper", 0, 400), ("lower", contrast, 800)]:
        earth.add_layer(
            name=layer,
            properties=dict(
                vp=(1900 + 350 * d) * u.m / u.s,
                vs=(950 + 230 * d) * u.m / u.s,
                rho=(1800 + 200 * d) * u.kg / u.m**3,
            ),
        )
        earth.add_surface(
            name="interface" if layer == "upper" else "base", depth=z * u.m
        )
    sim += earth
    sim += earth.hex_mesh_generator(n=[3, 2])
    sim.mesh.set_adapt(order=4, elems_per_wave=2.0, f_low=8.0, adapt_sources=0)
    sim += fs.BoundaryCondition(
        conditions="pml:fixed",
        pml_wavelengths=0.55,
        pml_cfs_frequency=1.0,
        boundaries=["x_min", "x_max", "z_min", "z_max"],
    )
    sim.solver = fs.SolverConfig.from_fs(dict(mode="fast"))
    # Include a partial final batch to check accumulation across shots.
    acq = fs.Acquisition(max_batch=min(6, shots))
    x = np.linspace(180, 1020, shots) if shots > 1 else np.array([600.0])
    options = (
        dict(kind="vector", direction=[0.0, 1.0])
        if source == "force"
        else dict(kind="isotropic_moment", amplitude=1.0e9 * u.N * u.m)
    )
    acq.add_sources(coords=fs.Q_(np.c_[x, np.full(shots, 80.0)], "m"), **options)
    line = np.arange(80, 1121, 10)
    node = fs.ReceiverNode(
        components=[
            fs.ReceiverComponent(name=k, field="velocity", direction=d, units="m/s")
            for k, d in [("vx", [1, 0]), ("vz", [0, 1])]
        ]
    )
    acq.add_receiver_group(
        "line", node, coords=fs.Q_(np.c_[line, np.full(len(line), 70.0)], "m")
    )
    sim += acq
    return sim
