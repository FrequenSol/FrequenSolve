"""End-to-end root construction and native adaptive sizing for Earth models."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.seismic.receivers import ReceiverNode

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "case,n,expected",
    [
        ("globe", 1, 67),
        ("relief", 1, 67),
        ("globe", 2, 272),
        ("shell", 1, 18),
        ("ocean", 1, 73),
        ("wide", 1, 8),
        ("window", 1, 3),
        ("rbf", 1, 3),
        ("window", (2, 4), 24),
    ],
)
def test_native_earth_roots_and_sizing(tmp_path, case, n, expected):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("set FS_SAUCE_EXECUTABLE_3D to an Earth-capable 3D solver")
    u = fs.ureg
    if case in ("window", "rbf"):
        surface = fs.Topography(
            latitude=np.linspace(-0.25, 0.25, 21),
            longitude=np.linspace(179.75, 180.25, 21),
            elevation=lambda lat, lon: 1500
            * np.exp(-100 * (lat**2 + (lon - 180) ** 2)),
        )
        model = fs.EarthModel.prem(
            latitude=(-0.25, 0.25),
            longitude=(179.75, -179.75),
            max_depth=40,
            topography=surface,
        )
        if case == "rbf":
            centers = model.cartesian(latitude=0, longitude=180, depth=[6, 10])
            model.add_rbf_inclusion(
                fs.RBFSurface(
                    "melt",
                    centers=centers,
                    support_radius=7 * u.km,
                    coefficients=[-1.5, -2.0] * u.km,
                    bias=0.5 * u.km,
                ),
                layer="upper_crust",
                width=0.8 * u.km,
                properties={"Vp": 4300, "Vs": 1500},
            )
        else:
            model.add_inclusion(
                name="melt",
                latitude=0,
                longitude=180,
                depth=8,
                radius=3,
                properties={"Vp": 4300, "Vs": 1500},
            )
    elif case == "wide":
        model = fs.EarthModel.prem(
            latitude=(33, 60),
            longitude=(156, -159),
            max_depth=1500,
            topography="earth_relief",
        )
    elif case == "ocean":
        model = fs.EarthModel.prem(ocean=True)
    elif case == "shell":
        model = fs.EarthModel.prem(max_depth=30)
    else:
        model = fs.EarthModel.prem(
            topography="earth_relief" if case == "relief" else None
        )
    project = fs.Project(name="earth", path=tmp_path / "project")
    sim = project.new_simulation(case, physics=model.physics, dimension=3)
    sim += model
    if n != 1:
        sim += model.mesh_generator(n)
    freq = (0.06 if case in ("window", "rbf") else 0.00015) * u.Hz
    sim.mesh.set_adapt(order=2, epw=1, f_adapt=freq)
    bc = [
        fs.BoundaryCondition(
            name="outside", boundaries=["surface"], conditions=["free"]
        )
    ]
    sides = []
    if model.max_depth < model.radius:
        sides.append("bottom")
    if model.regional:
        sides.extend(["south", "east", "north", "west"])
    if case in ("window", "rbf"):
        sim.mesh.add_surface_grading("melt", d1=5 * u.km, factor=2)
    if sides:
        bc.append(
            fs.BoundaryCondition(name="walls", boundaries=sides, conditions=["fixed"])
        )
    sim.BCs = fs.BoundaryConditions(bc)
    sim.acquisition.add_sources(
        kind="force",
        direction=[1, 0, 0],
        amplitude=1e6 * u.N,
        coords=model.cartesian(
            latitude=[45 if case == "wide" else 0.05], longitude=179.9, depth=9
        ),
    )
    if case == "relief":
        # Near the face centres, the curved mantle and outer core extend well
        # beyond the box of their eight corners on the coarsest globe.
        gauge = ReceiverNode(name="pressure")
        gauge.add_component(name="p", field="pressure")
        sim.acquisition.add_receiver_group(
            name="equator",
            device=gauge,
            coords=model.cartesian(
                latitude=0,
                longitude=np.arange(-180, 180, 6),
                depth=np.array([859, 1071, 2977, 3189])[:, None] * u.km,
            ).reshape(-1, 3),
        )
    job = fs.FrequencyDomainJob("sample", sim, f_list=[freq.magnitude] * u.Hz)
    if model.regional and n == 1:
        job += fs.VtkOutput.domain(
            name="mesh", properties=["vp", "vs"], order=2, upscale=int(case == "wide")
        )
    job_file = job.save()
    mesh = Path(sim.save()).parent / "mesh.gmp"
    assert not mesh.exists()

    def run(*args):
        process = subprocess.run(
            [
                solver,
                "-nthreads",
                "2",
                "-j",
                str(job_file),
                *args,
                "--result-dir",
                str(tmp_path / "results"),
                "--tmp-directory",
                str(tmp_path / "native-tmp"),
            ],
            cwd=tmp_path,
            env=dict(os.environ, OMPI_MCA_btl="self"),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        assert process.returncode == 0, process.stdout
        return process.stdout

    log = run("--init")
    assert "zero root records" not in log
    assert float(log.split("minimum sampled scaled Jacobian:")[1].split()[0]) > 0
    assert "Sized sample" in log
    gmp = mesh.read_text()
    count = int(gmp.split("$Hexas\n@Count = ")[1].splitlines()[0])
    assert count == model.root_count(n) == expected
    assert set(re.findall(r"Set\(\d+,2,(\w+)\)", gmp)) == {"surface", *sides}
    assert "$GeometryReferences" in gmp
    if model.regional and n != 1:
        # An interior root corner lies on the 1.5 km summit at 180 degrees.
        xyz = [
            line.split()[2:5] for line in gmp.splitlines() if line.startswith("Point ")
        ]
        assert np.linalg.norm(np.asarray(xyz, float), axis=1).max() == pytest.approx(
            6372.5, abs=1e-7
        )

    if model.regional and n == 1:
        # No summit corner in the starting column. Adaptation must still
        # find both the model's relief and the local melt proxy.
        pv = pytest.importorskip("pyvista")
        run("-i", "1")
        grid = pv.read(tmp_path / "results" / "ParaView" / "mesh_00000.vtu")
        assert grid.n_cells > count
        if case == "wide":
            # Check quarter points along the arcs, away from root corners.
            x, y, z = grid.points.astype(float).T
            lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
            for limit in model.latitude:
                edge = lat[abs(lat - limit) < 1]
                assert len(edge) > 4
                np.testing.assert_allclose(edge, limit, atol=5e-6, rtol=0)
            return
        assert np.linalg.norm(grid.points, axis=1).max() == pytest.approx(
            6372500, abs=1
        )
        assert grid["vp"].min() == pytest.approx(4300)
        assert grid["vs"].min() == pytest.approx(1500)

        if case == "rbf":
            # Check intermediate velocities against the SDK at the actual
            # output coordinates, allowing for rounded single-precision xyz.
            transition = (grid["vp"] > 4300) & (grid["vp"] < 5800)
            assert np.any(transition)
            x, y, z = grid.points[transition].astype(float).T
            for name in ("vp", "vs"):
                values = model.sample(
                    name,
                    latitude=np.rad2deg(np.arctan2(z, np.hypot(x, y))),
                    longitude=np.rad2deg(np.arctan2(y, x)),
                    depth=6371 - np.hypot(np.hypot(x, y), z) / 1000,
                )
                np.testing.assert_allclose(
                    grid[name][transition], values.magnitude, atol=1
                )


@pytest.mark.parametrize(
    "water_sigma, mixed_axes", [(3.2, False), (0.001814, False), (3.2, True)]
)
def test_maxwell_preview_defers_solve(tmp_path, water_sigma, mixed_axes):
    """Only material contrast should refine the ocean in this mesh-only window."""
    from frequensolve import em

    pv = pytest.importorskip("pyvista")
    solver = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not solver or not Path(solver).is_file():
        pytest.skip("Set FS_SAUCE_EXECUTABLE_3D to an Earth-capable 3D solver")
    u = fs.ureg
    project = fs.Project(name="earth", path=tmp_path / "inputs")
    sim = project.new_simulation("preview", physics="em", dimension=3)
    earth = fs.EarthModel.prem(
        max_depth=100,
        topography="earth_relief",
        ocean=True,
        latitude=(-2, 2),
        longitude=(1, 18),
    )
    sigma = fs.presets.properties.puthe2015()
    if mixed_axes:
        # The same radial field, stored from deep to shallow on two meridians.
        sigma = fs.DataArray(
            np.tile(sigma.values[::-1], (2, 1)) * u.S / u.m,
            dims=("longitude", "depth"),
            coords={"longitude": [0, 20] * u.degree, "depth": sigma.depth[::-1]},
            attrs={"interpolation": {"depth": "floor", "longitude": "linear"}},
        )
    earth.conductivity = sigma
    earth.layers["ocean"].conductivity = water_sigma * u.S / u.m
    earth.add_atmosphere(height=3000 * u.km)
    sim += earth
    sim += earth.geographic()
    # Use symmetric acquisition to isolate changes in the material.
    sites = dict(latitude=0, longitude=[5, 14])
    receivers = earth.cartesian(**sites, depth=-1 * u.km).to("m").magnitude
    sources = earth.cartesian(**sites, depth=-2000 * u.km).to("m").magnitude
    sim += em.controlled_source(
        receivers,
        sources,
        direction=sources / np.linalg.norm(sources, axis=1, keepdims=True),
        moment=1,
        kind="magnetic_dipole",
    )
    sim.extra.update(
        em.conductive_scaling(
            conductivity_s_m=0.01, length_m=1e5, scale_frequency_hz=1 / 3600
        )
    )
    sim.mesh.set_adapt(order=1, epw=1, f_adapt=1 / 3600 * u.Hz)
    sim.BCs = fs.BoundaryConditions(
        [
            fs.BoundaryCondition(
                name="walls",
                boundaries=["surface", "bottom", "west", "east", "south", "north"],
                conditions=["impedance"],
            )
        ]
    )
    sim += fs.SolverConfig(grids=1)
    job = fs.FrequencyDomainJob("mesh", sim, f_list=[1 / 3600] * u.Hz)
    job += fs.VtkOutput.domain(
        name="adapted", properties=["conductivity", "Order", "Domain"], order=1
    )
    result = tmp_path / "results"
    work = tmp_path / "native"
    result.mkdir()
    work.mkdir()
    run = subprocess.run(
        [
            solver,
            "-nthreads",
            "2",
            "-j",
            str(job.save()),
            "--result-dir",
            str(result),
            "--tmp-directory",
            str(work),
            "--init-no-size",
            "--preview-mesh",
            "--fresh",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (result / "_fs_run/operations/init/result.json").exists()
    assert not (result / "_fs_run/tasks").exists()
    grid = pv.read(result / "ParaView/adapted_00000.vtu")
    assert grid.n_cells > earth.for_physics("em").root_count()
    assert f"owned elements: {grid.n_cells}" in run.stdout
    assert np.all(grid["Order"] == 1)
    assert grid["conductivity"].min() == 0
    # The Püthe jump at 60 km lies within the same PREM mantle block.
    mantle = grid["conductivity"][grid["Domain"] == 4]
    np.testing.assert_allclose(np.unique(mantle), [0.001829, 0.001918], rtol=1e-6)
    # Native tensor corner order. Keep one sample per exposed top face.
    upper = grid["Domain"][::8] == 2
    points = grid.points.reshape(-1, 8, 3)[upper][:, [4, 5, 7, 6]].astype(float)
    top = points[np.linalg.norm(points, axis=2).min(1) >= 6371000 - 5]
    lon = np.degrees(np.arctan2(top[:, :, 1], top[:, :, 0])).mean(1)
    edge = np.linalg.norm(top - np.roll(top, 1, axis=1), axis=2).max(1)
    offshore = edge[lon < 6]
    inland = edge[lon > 14]
    assert offshore.size and inland.size
    if water_sigma == 3.2:
        assert grid["conductivity"].max() == pytest.approx(water_sigma)
        assert np.median(inland) > 2 * np.median(offshore)
    else:
        # Same coastline and profile, but the water now matches upper crust.
        assert np.median(inland) == pytest.approx(np.median(offshore), rel=0.15)
        # Check the uniform control. Linear VTU output on an adapted mesh moves
        # hanging points to the chord of the neighboring coarse element.
        x, y, z = top.reshape(-1, 3).T
        bed = earth.topography(
            latitude=np.degrees(np.arctan2(z, np.hypot(x, y))),
            longitude=np.degrees(np.arctan2(y, x)),
        ).m_as("m")
        assert np.min(bed) < 0 < np.max(bed)
        heights = np.linalg.norm(top.reshape(-1, 3), axis=1) - 6371000
        # Float32 output near a 6,371 km radius has ~0.5 m spacing.
        np.testing.assert_allclose(heights, np.maximum(bed, 0), atol=0.6)
