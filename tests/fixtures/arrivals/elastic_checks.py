import numpy as np
from scipy.optimize import brentq

import frequensolve as fs

from .elastic_vsp import BASE, CONTACT, COVER, branches
from .survey import catalog, run


def earth(root, dim, *, fluid=False, cover=None):
    project = fs.Project(name="test", path=root, load_if_exists=False)
    sim = project.new_simulation(
        name="layered", physics="coupled" if fluid else "elastic", dimension=dim
    )
    sim += fs.SolverConfig(
        grids=1, solver="mumps", gpu_backend="none", forms_backend="cpu"
    )
    model = fs.LayeredModel(
        dimension=dim,
        x_limits=[0.0, 2400.0],
        **({"y_limits": [0.0, 1200.0]} if dim == 3 else {}),
    )
    model.attenuation_model = "none"
    model.add_surface(name="top", depth=0.0)
    model.add_layer(
        name="cap",
        properties=cover if cover is not None else COVER.copy(),
        physics="elastic",
    )
    model.add_surface(name="contact", depth=CONTACT)
    if fluid:
        model.add_layer(
            name="water", physics="acoustic", properties=dict(Vp=1480.0, Rho=1000.0)
        )
        model.add_surface(name="floor", depth=1150.0)
        model.add_layer(name="rock", physics="elastic", properties=BASE.copy())
    else:
        model.add_layer(name="base", physics="elastic", properties=BASE.copy())
    model.add_surface(name="bottom", depth=1600.0)
    sim += model
    sim += model.hex_mesh_generator(n=[1] * dim)
    sim += fs.BoundaryCondition(
        conditions=["free"],
        boundaries=[
            f"{axis}_{side}"
            for axis in ("xz" if dim == 2 else "xyz")
            for side in ("min", "max")
        ],
    )
    sim.mesh.set_adapt(
        elems_per_wave=1.25, order=3, f_adapt=8.0, adapt_sources=0, adapt_order=False
    )
    sim.save()
    return sim


def reference(a, b, depth, v, w):
    """Solve for physical crossing distance, independently of the ray parameter."""
    h = np.linalg.norm(b[:-1] - a[:-1])
    d, e = abs(depth - a[-1]), abs(depth - b[-1])
    x = brentq(
        lambda r: r / (v * np.hypot(d, r)) - (h - r) / (w * np.hypot(e, h - r)), 0, h
    )
    point = np.r_[a[:-1] + (b[:-1] - a[:-1]) * x / h, depth]
    return np.hypot(x, d) / v + np.hypot(h - x, e) / w, point


def solve(sim, solver, threads, name, shots, stations, phases, **kwargs):
    cfg = fs.RayTargets(
        **catalog(shots, stations), phases=phases, tolerance_m=0.002, **kwargs
    )
    job = fs.RayJob(name, sim, cfg)
    run(job, solver, threads)
    assert job.results_exist()
    return job


def verify(root, solver, threads, dim=2):
    sim = earth(root / f"elastic{dim}", dim)
    top = fs.RayInterface("top", 0.0, boundary="z_min")
    shots = np.array([[350.0, 250.0], [810.0, 450.0]])
    stations = np.array([[1550.0, 385.0], [625.0, 310.0], [1670.0, 460.0]])
    if dim == 3:
        shots = np.insert(shots, 1, [320.0, 880.0], axis=1)
        stations = np.insert(stations, 1, [825.0, 660.0, 540.0], axis=1)
    phases = branches() + [fs.RayPhase("free", mode="P").reflect(top, outgoing="S")]
    job = solve(sim, solver, threads, "elastic", shots, stations, phases)
    tables = job.results
    serial = solve(sim, solver, 1, "serial", shots, stations, phases).results
    for name, table in tables.items():
        np.testing.assert_array_equal(table.status, 0, err_msg=name)
        np.testing.assert_array_equal(table.seconds, serial[name].seconds)
        np.testing.assert_array_equal(table.launch, serial[name].launch)
        sub = fs.load(job.result_manifest_file, phase=name, shots=slice(1, 2))
        np.testing.assert_array_equal(sub.seconds, table.seconds[1:])
        code = "PS" if name == "free" else name
        assert table.mode == code[0]
        v, w = COVER["V" + code[0].lower()], COVER["V" + code[-1].lower()]
        for i, a in enumerate(shots):
            for j, b in enumerate(stations):
                if len(code) == 1:
                    t = np.linalg.norm(b - a) / v
                else:
                    depth = 0.0 if name == "free" else CONTACT
                    t, x = reference(a, b, depth, v, w)
                    hit = table.events[0]
                    assert hit.pressure is None and hit.incoming + hit.outgoing == code
                    np.testing.assert_allclose(hit.position[i, j], x, atol=0.002)
                    np.testing.assert_allclose(
                        np.sin(np.deg2rad(hit.incidence_deg[i, j])) / v,
                        np.sin(np.deg2rad(hit.outgoing_deg[i, j])) / w,
                        rtol=1e-7,
                    )
                np.testing.assert_allclose(table.seconds[i, j], t, atol=2e-6)
    reverse = solve(
        sim, solver, threads, "reverse", stations, shots, branches()
    ).results
    np.testing.assert_allclose(tables["PS"].seconds, reverse["SP"].seconds.T, atol=2e-6)
    np.testing.assert_allclose(tables["SP"].seconds, reverse["PS"].seconds.T, atol=2e-6)
    base = stations.copy()
    base[:, -1] = [1290.0, 1400.0, 1250.0]
    face = fs.RayInterface("base", CONTACT, 1, 2)
    transmitted = []
    for name in ("PP", "PS", "SP", "SS"):
        speeds = COVER["V" + name[0].lower()], BASE["V" + name[1].lower()]
        transmitted.append(
            fs.RayPhase(name, mode=name[0], leg_speeds_m_s=speeds).transmit(
                face, outgoing=name[1]
            )
        )
    trans = solve(sim, solver, threads, "transmit", shots, base, transmitted).results
    for phase in transmitted:
        table = trans[phase.name]
        np.testing.assert_array_equal(table.status, 0)
        for i, a in enumerate(shots):
            for j, b in enumerate(base):
                t, x = reference(a, b, CONTACT, *phase.leg_speeds_m_s)
                np.testing.assert_allclose(table.seconds[i, j], t, atol=2e-6)
                np.testing.assert_allclose(
                    table.events[0].position[i, j], x, atol=0.002
                )
    # Force an off-axis re-shoot. This P-S-P path spans an interface and the free surface.
    multiple = (
        fs.RayPhase("PSP", mode="P")
        .reflect(face, outgoing="S")
        .reflect(top, outgoing="P")
    )
    warm = np.zeros((1, len(shots), len(stations), dim + 1))
    xh = stations[None, :, :-1] - shots[:, None, :-1]
    depth = CONTACT - shots[:, None, -1] + stations[None, :, -1]
    dx = np.linalg.norm(xh, axis=-1)
    t_ref = np.empty_like(dx)
    for i, j in np.ndindex(dx.shape):
        horizontal = dx[i, j]
        d = depth[i, j]
        # Both P legs share an angle. Unfold into one P and one S segment.
        total, x = reference(
            np.array([0.0, -d]),
            np.array([horizontal, CONTACT]),
            0.0,
            COVER["Vp"],
            COVER["Vs"],
        )
        t_ref[i, j] = total
        warm[0, i, j, :-2] = xh[i, j] * x[0] / horizontal
        warm[0, i, j, -2] = d * 1.01
        warm[0, i, j, -1] = total * 1.01
    path = solve(
        sim, solver, threads, "multiple", shots, stations, [multiple], seeds=warm
    ).results["PSP"]
    np.testing.assert_array_equal(path.status, 0)
    np.testing.assert_allclose(path.seconds, t_ref, atol=2e-6)
    assert (path.trials > 1).all() and not path.seed_retry.any()
    assert [e.outgoing for e in path.events] == ["S", "P"]
    for mode in "PS":
        field = fs.EikonalJob(
            "field" + mode,
            sim,
            mode=mode,
            **catalog(shots[:1], stations[1:2]),
            mesh={"capture": True} if dim == 2 and mode == "S" else None,
            products=dict(field=True, characteristics=True),
        )
        run(field, solver, threads)
        data = field.results
        assert data.mode == mode and data.characteristic_count == 1
        assert data.characteristic(1).successful
        assert field.results_exist()
        np.testing.assert_allclose(
            data.receiver_times, tables[mode].seconds[:1, 1:2], atol=2e-6
        )
    if dim == 2:
        verify_materials(root, solver, threads)
        # Both the native capture and a fresh solve must be independent of unused FEM grids.
        for variant in ("pinned", "multigrid"):
            alternate = earth(root / variant, 2)
            alternate += fs.SolverConfig(
                grids=4, gpu_backend="none", forms_backend="cpu"
            )
            alternate.save()
            check = fs.EikonalJob(
                "shear",
                alternate,
                mode="S",
                **catalog(shots[:1], stations[1:2]),
                mesh=field.replay_mesh() if variant == "pinned" else None,
            )
            run(check, solver, threads)

            # Replay can renumber vertices. Compare the entire field by physical location.
            def ordered(result):
                field_data = result.field()
                ids = np.lexsort(field_data.position.T)
                return np.column_stack([field_data.position, field_data.travel_time])[
                    ids
                ]

            np.testing.assert_allclose(
                ordered(check.results), ordered(data), atol=1e-10
            )
            np.testing.assert_allclose(
                check.results.receiver_times, data.receiver_times, atol=1e-10
            )
        # A narrow patch excludes all subcritical trials after a supercritical launch.
        patch = fs.RayInterface(
            "patch", CONTACT, 1, 2, bounds_m=((1340.0, 899.0), (1360.0, 901.0))
        )
        bad = fs.RayPhase("critical", mode="S").transmit(patch, outgoing="P")
        trial = solve(
            sim,
            solver,
            threads,
            "critical",
            [[350.0, 400.0]],
            [[2150.0, 1300.0]],
            [bad],
        ).results["critical"]
        assert trial.status.item() == fs.TargetStatus.CRITICAL


def verify_materials(root, solver, threads):
    """Vertical line integrals for parameterized Vs, slowness and elastic moduli."""
    from frequensolve.model.parameterization import HatControl, ParameterizedProperty
    from frequensolve.model.property import Property

    vp, vs, rho = COVER["Vp"], COVER["Vs"], COVER["Rho"]
    a, b = 160.0, 700.0
    rate = 0.2 / CONTACT
    shear = ParameterizedProperty(
        Property(vs),
        id="vs",
        transform="log",
        control=HatControl(
            axis="z", origin=0.0, spacing=CONTACT, coefficients=[0.0, 0.2]
        ),
    )
    for name, properties, expected in (
        (
            "profile",
            dict(vp=vp, vs=shear, rho=rho),
            (np.exp(-a * rate) - np.exp(-b * rate)) / (rate * vs),
        ),
        ("slow", dict(sp=1 / vp, ss=1 / vs, rho=rho), (b - a) / vs),
        ("moduli", dict(kp=vp**2 * rho, ks=vs**2 * rho, rho=rho), (b - a) / vs),
    ):
        sim = earth(root / name, 2, cover=properties)
        shot, phone = [[460.0, a]], [[460.0, b]]
        tables = solve(sim, solver, threads, name, shot, phone, branches()[:2]).results
        np.testing.assert_allclose(tables["S"].seconds, expected, atol=3e-6)
        np.testing.assert_allclose(tables["P"].seconds, (b - a) / vp, atol=3e-6)
        field = fs.EikonalJob(
            "shear",
            sim,
            mode="S",
            **catalog(shot, phone),
            mesh=dict(speed_variation=0.015),
        )
        run(field, solver, threads)
        np.testing.assert_allclose(
            field.results.receiver_times,
            expected,
            atol=0.001 if name == "profile" else 2e-6,
        )


def verify_fluid(root, solver, threads):
    sim = earth(root / "fluid", 2, fluid=True)
    shot = [[400.0, 540.0]]
    fluid = [[615.0, 1060.0]]
    solid = [[615.0, 520.0]]
    face = fs.RayInterface("water", CONTACT, 1, 2)
    into = [
        fs.RayPhase("PS", mode="P").transmit(face, outgoing="S"),
        fs.RayPhase("SP", mode="S", leg_speeds_m_s=(1550.0, 1480.0)).transmit(
            face, outgoing="P"
        ),
    ]
    tables = solve(sim, solver, threads, "water", shot, fluid, into).results
    assert tables["PS"].status.item() == fs.TargetStatus.UNAVAILABLE_MODE
    np.testing.assert_allclose(
        tables["SP"].seconds.item(),
        reference(np.array(shot[0]), np.array(fluid[0]), CONTACT, 1550.0, 1480.0)[0],
        atol=2e-6,
    )
    back = fs.RayInterface("rock", CONTACT, 2, 1)
    phases = [
        fs.RayPhase("S", mode="S").transmit(back),
        fs.RayPhase("PS", mode="P", leg_speeds_m_s=(1480.0, 1550.0)).transmit(
            back, outgoing="S"
        ),
    ]
    tables2 = solve(sim, solver, threads, "solid", fluid, shot, phases).results
    assert tables2["S"].status.item() == fs.TargetStatus.UNAVAILABLE_MODE
    np.testing.assert_allclose(tables["SP"].seconds, tables2["PS"].seconds, atol=2e-6)
    for paths in (False, True):
        field = fs.EikonalJob(
            "shear" + str(paths),
            sim,
            mode="S",
            **catalog(shot, solid + fluid + [[615.0, 1320.0]]),
            products=dict(field=True, characteristics=paths, allow_partial_paths=True),
        )
        run(field, solver, threads)
        data = field.results
        np.testing.assert_array_equal(data.receiver_status, [[0, 8, 8]])
        assert np.isnan(data.receiver_times[0, 1:]).all()
        field_data = data.field()
        assert not field_data.reachable[field_data.position[:, -1] >= 1150.0].any()
        if paths:
            assert data.characteristic(1).successful
            assert not data.characteristic(2).successful
        np.testing.assert_allclose(
            data.receiver_times[0, 0],
            np.linalg.norm(np.subtract(shot, solid)) / 1550.0,
            atol=2e-6,
        )
    invalid = fs.EikonalJob("invalid", sim, mode="S", **catalog(fluid, solid))
    try:
        run(invalid, solver, threads)
    except RuntimeError as error:
        if "source" not in str(error).lower():
            raise
    else:
        raise AssertionError("S source in water accepted")
