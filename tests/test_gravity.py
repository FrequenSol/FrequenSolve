"""Steady survey authoring, material derivatives and native operation coverage."""

import inspect
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging._steady_problem import _observations
from frequensolve.simulation.jobs import _gravity
from frequensolve.units import ureg as u


def gravity(tmp_path, density=2450.0, name="gravity"):
    model = fs.LayeredModel(
        name="body", dimension=3, x_limits=[-100, 100], y_limits=[-100, 100]
    )
    model.add_surface(name="top", depth=0)
    model.add_layer(name="rock", properties=dict(density=density))
    model.add_surface(name="bottom", depth=200)
    sim = fs.SeismicSimulation(
        name=name, physics="gravity", dimension=3, model=model, project_path=tmp_path
    )
    sim.solver = fs.SolverConfig(precision="double")
    sim.acquisition.add_receiver_group(
        "stations", fs.PointProbe(["gz", "gzz"]), coords=[[0, 0, -100], [100, 0, -200]]
    )
    return sim


def test_point_probe_and_compatibility():
    assert fs.ReceiverNode is fs.PointProbe
    for probe in [
        fs.PointProbe("pressure"),
        fs.PointProbe({"p": "pressure"}),
        fs.PointProbe(["electric", "magnetic"]),
    ]:
        wire = probe.to_fs()
        assert wire["_type"] == "ReceiverNode"
        assert fs.ReceiverDevice.from_fs(wire).to_fs() == wire
    assert [c.name for c in probe.components] == ["e1", "e2", "e3", "h1", "h2", "h3"]
    with pytest.raises(ValueError, match="unique"):
        fs.PointProbe(["gz", "gz"])
    assert "method" not in inspect.signature(fs.Discretization).parameters
    assert not {"method", "grid"}.intersection(
        inspect.signature(fs.SteadyJob).parameters
    )


def test_gravity_reference_and_reload(tmp_path):
    sim = gravity(tmp_path)
    ref = gravity(tmp_path, 2.4 * u.g / u.cm**3).model
    job = fs.SteadyJob("change", sim, reference_model=ref)
    assert not job.validate().issues
    path = job.save()
    restored = job.load_saved()
    assert isinstance(restored, fs.SteadyJob)
    assert restored.to_fs()["_gravity_input"] == job.to_fs()["_gravity_input"]
    layer = sim.model.layers[0]
    assert layer.properties["density"] is layer.properties["rho"]
    with h5py.File(path.with_name("gravity.h5")) as h:
        assert set(h) == {"stations"}
        assert h["stations"].shape == (2, 3)
    ref.surfaces[-1].depth = fs.Property(180.0)
    assert job.to_fs()["reference_model"] != restored.to_fs()["reference_model"]


def test_time_series_and_validation(tmp_path):
    rho = xr.DataArray(
        [2100.0, 2200.0, 2150.0],
        dims="time",
        coords={"time": ("time", [0.0, 48.0, 72.0], {"units": "hour"})},
        attrs={"units": "kg/m^3"},
    )
    sim = gravity(tmp_path, rho)
    sim.save()
    with pytest.raises(ValueError, match="baseline"):
        fs.SteadyJob("survey", sim).to_fs()
    job = fs.SteadyJob("monitor", sim, baseline=1)
    cfg, arrays = _gravity.inputs(job)
    np.testing.assert_allclose(arrays["times"], [0.0, 2.0, 3.0])
    np.testing.assert_allclose(
        [m["subdomains"][0]["properties"]["rho"]["value"] for m in cfg["models"]], rho
    )
    assert cfg["baseline"] == 1
    assert sim.model.layers[0].properties["rho"].data.dims == ("time",)
    job.save()
    assert job.load_saved().to_fs()["_gravity_input"] == job.to_fs()["_gravity_input"]
    with pytest.raises(ValueError, match="reference_model"):
        fs.SteadyJob("bad", sim, baseline=1, reference_model=sim.model)
    with pytest.raises(ValueError, match="baseline"):
        fs.SteadyJob("bad", sim, baseline=3).to_fs()
    sim.acquisition.add_sources(kind="scalar", coords=[[0, 0, 20]])
    with pytest.raises(ValueError, match="density alone"):
        job.validate_outputs()


@pytest.mark.integration
def test_native_reference_geometry_and_epochs(tmp_path):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    sim = gravity(tmp_path)
    background = gravity(tmp_path, 2400.0, "shorter")
    background.model.surfaces[-1].depth = fs.Property(120.0)
    survey = fs.SteadyJob("survey", sim)
    reference = fs.SteadyJob("background", background)
    difference = fs.SteadyJob("difference", sim, reference_model=background.model)
    rho = xr.DataArray(
        [2100.0, 2200.0, 2150.0],
        dims="time",
        coords={"time": ("time", [0.0, 24.0, 48.0], {"units": "hour"})},
        attrs={"units": "kg/m^3"},
    )
    series = fs.SteadyJob("series", gravity(tmp_path, rho, "series"), baseline=1)
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        for job in (survey, reference, difference, series):
            site.run(job, check=True)
    actual = survey.results.to_array().values
    expected = actual - reference.results.to_array().values
    assert np.max(abs(expected)) > 1.0
    np.testing.assert_allclose(difference.results.to_array(), expected, rtol=1.0e-7)
    np.testing.assert_allclose(
        series.results.to_array(),
        actual[:, None, :] * np.array([-100.0, 0.0, -50.0])[None, :, None] / 2450.0,
        rtol=2.0e-6,
    )
    np.testing.assert_array_equal(series.results.time, [0.0, 1.0, 2.0])


def reservoir_section(tmp_path):
    pv = pytest.importorskip("pyvista")
    points = np.array([[0.0, 0, 0], [5.0, 0.0, 0], [5.0, 3.0, 0], [0.0, 3.0, 0]])
    frames = []
    # Remesh the same section between epochs, from one quad to two triangles.
    cells = [([4, 0, 1, 2, 3], [9]), ([3, 0, 1, 2, 3, 0, 2, 3], [5, 5])]
    for t, (connectivity, kinds) in enumerate(cells):
        grid = pv.UnstructuredGrid(connectivity, kinds, points)
        grid["porosity"] = np.full(4, 0.2)
        for phase, sat, rho in (
            ("water", 0.5 + t * 0.1, 1000.0),
            ("oil", 0.4 - t * 0.1, 800.0),
            ("gas", 0.1, 150.0),
        ):
            grid[phase + "_saturation"] = np.full(4, sat)
            grid[phase + "_density_kg_m3"] = np.full(4, rho)
        grid.save(tmp_path / f"{t}.vtu")
        frames.append(f'<DataSet timestep="{t * 10}" file="{t}.vtu"/>')
    path = tmp_path / "run.pvd"
    path.write_text(
        "<VTKFile><Collection>" + "".join(frames) + "</Collection></VTKFile>"
    )
    sim = gravity(tmp_path)
    sim.model = fs.load_reservoir_frames(path)
    job = fs.SteadyJob("monitor", sim, baseline=0)
    with pytest.raises(ValueError, match="width"):
        _gravity.inputs(job)
    sim.model = fs.load_reservoir_frames(path, width=0.1 * u.km)
    return job


def test_reservoir_section(tmp_path):
    job = reservoir_section(tmp_path)
    cfg, arrays = _gravity.inputs(job)
    np.testing.assert_allclose(
        arrays["vertex_density_1"] - arrays["vertex_density_0"], np.full(8, 4.0)
    )
    assert len(cfg["models"]) == 2
    job.save()
    assert job.load_saved().to_fs()["_gravity_input"] == job.to_fs()["_gravity_input"]


@pytest.mark.integration
def test_native_reservoir_section(tmp_path):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    job = reservoir_section(tmp_path)
    box = fs.LayeredModel(dimension=3, x_limits=[0, 5], y_limits=[-50, 50])
    box.add_surface(name="top", depth=0)
    box.add_layer(name="fluid", properties={"rho": 4.0})
    box.add_surface(name="bottom", depth=3)
    sim = gravity(tmp_path, name="change")
    sim.model = box
    change = fs.SteadyJob("change", sim)
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        site.run(job, check=True)
        site.run(change, check=True)
    np.testing.assert_array_equal(job.results.to_array().isel(time=0), 0.0)
    np.testing.assert_allclose(
        job.results.to_array().isel(time=1), change.results.to_array(), rtol=1.0e-6
    )


def data():
    return xr.Dataset({"gz": ("station", [0.2, 0.1]), "gzz": ("station", [15.0, 5.0])})


def test_station_units_and_identity(tmp_path):
    sim = gravity(tmp_path)
    observed = data()
    noise = im.Misfit.l2(noise_std={"gz": 0.01, "gzz": 2.0})
    arrays = _observations(sim, observed, noise)
    np.testing.assert_allclose(arrays["observed"], [2.0e-6, 15.0e-9, 1.0e-6, 5.0e-9])
    np.testing.assert_allclose(arrays["uncertainty"], [1.0e-7, 2.0e-9] * 2)
    with pytest.raises(ValueError, match="station coordinates"):
        _observations(sim, observed.assign_coords(x=("station", [2.0, 3.0])), noise)


@pytest.mark.parametrize(
    "control",
    [
        im.DepthProfile("density", "rock", count=3),
        im.DepthProfile("water_saturation", "rock", count=2),
        im.DepthProfile("rho", "rock", count=3, transform="log"),
        im.MeshParameters("density", "rock"),
    ],
)
@pytest.mark.integration
def test_material_transpose(tmp_path, control):
    sim = gravity(tmp_path)
    if getattr(control, "prop", None) == "water_saturation":
        layer = sim.model.layers[0]
        layer.set_field("water_saturation", fs.Property(0.4, units="dimensionless"))
        assert layer.to_fs()["fields"]["water_saturation"]["units"] == "1"
        layer.properties["rho"] = 2200 + 400 * fs.PropertyExpression.field(
            "water_saturation"
        )
    job = fs.SteadyJob("forward", sim)
    exe = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not exe or not Path(exe).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    with fs.LocalSite(
        solver=exe,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        problem = im.ImagingProblem.from_forward(
            job, controls=control, observed=data(), site=site
        )
        grad = problem.gradient()
        direction = problem.space.random(seed=4).values
        h = 1.0e-5
        fd = (problem.value(h * direction) - problem.value(-h * direction)) / (2 * h)
        np.testing.assert_allclose(direction @ grad.values, fd, rtol=1.0e-6)


def test_steady_control_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("FS_INTERNAL_GRID_CONTROLS", raising=False)
    job = fs.SteadyJob("forward", gravity(tmp_path))
    with pytest.raises(ValueError, match="GridParameters are disabled"):
        im.ImagingProblem.from_forward(
            job,
            controls=im.GridParameters("density", "rock", shape=[2, 2, 2]),
            observed=data(),
        )


def test_joint_stage_selection(tmp_path):
    job = fs.SteadyJob("forward", gravity(tmp_path))
    surveys = {"north": job, "south": job}
    problem = im.ImagingProblem.from_forward(
        surveys,
        controls=im.DepthProfile("density", "rock", count=3),
        observed={name: data() for name in surveys},
    )
    assert isinstance(problem, im.JointProblem)
    refined = problem.with_controls(im.DepthProfile("density", "rock", count=5))
    assert refined.full_space.sizes == {"model.density": 5}
    assert list(refined.datasets) == list(surveys)
    assert list(im.Stage(iterations=1, datasets=["north"]).view(problem).datasets) == [
        "north"
    ]
    assert list(im.Stage(iterations=1).view(problem).datasets) == list(surveys)
    with pytest.raises(ValueError, match="does not solve"):
        im.Stage(frequencies={"north": [5.0]}, iterations=1).view(problem)
    assert im.Inversion is im.FWI


@pytest.mark.integration
def test_native_station_gradient_and_recovery(tmp_path):
    executable = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not executable or not Path(executable).is_file():
        pytest.skip("Provide a local 3D Sauce solver")
    truth = gravity(tmp_path)
    ref = gravity(tmp_path, 2400.0).model
    forward = fs.SteadyJob("survey", truth, reference_model=ref)
    with fs.LocalSite(
        solver=executable,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        site.submit(forward, check=True).wait()
        assert forward.is_run_current()
        np.testing.assert_allclose(forward.results.gz.values[0], 0.0629385, rtol=1.0e-5)
        problem = im.ImagingProblem.from_forward(
            forward,
            simulation=gravity(tmp_path, 2150.0, "initial"),
            controls=im.DepthProfile(
                "density", "rock", count=2, limits=(1900.0, 2800.0)
            ),
            observed=forward,
            misfit=im.Misfit.l2(noise_std={"gz": 0.01, "gzz": 1.0}),
            site=site,
        )
        step = np.array([0.0001, -0.0001])
        fd = (problem.value(step) - problem.value(-step)) / 2
        np.testing.assert_allclose(problem.gradient().values @ step, fd, rtol=1.0e-7)
        result = im.Inversion(
            problem, stages=[im.Stage(iterations=6)], regularization=im.Tikhonov(0.1)
        ).run()
        np.testing.assert_allclose(result.state.values, [0.3, 0.3], atol=1.0e-4)


def test_saved_spatial_reference_and_station_errors(tmp_path):
    profile = xr.DataArray(
        [2250.0, 2450],
        dims="z",
        coords={"z": ("z", [0.0, 200.0], {"units": "m"})},
        attrs={"units": "kg/m^3"},
    )
    sim = gravity(tmp_path)
    survey = fs.SteadyJob(
        "reference", sim, reference_model=gravity(tmp_path, profile).model
    )
    survey.save()
    assert (
        survey.load_saved().to_fs()["_gravity_input"]
        == survey.to_fs()["_gravity_input"]
    )
    observed = im.ObservedData(
        data(), uncertainty={"gz": [1.0, 2.0] * u.mGal, "gzz": 3.0 * u.Eotvos}
    )
    problem = im.ImagingProblem.from_forward(
        survey, observed=observed, controls=im.DepthProfile("density", "rock", count=2)
    )
    arrays = _observations(
        sim, data(), problem.misfit, problem.observed_data.uncertainty
    )
    np.testing.assert_allclose(arrays["uncertainty"], [1.0e-5, 3.0e-9, 2.0e-5, 3.0e-9])


def test_joint_physics_and_gradient_assembly(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from frequensolve.imaging.controls import ControlVector
    from tests.imaging_fakes import FakeImagingSite

    seismic = gravity(tmp_path, name="seismic")
    seismic.physics = "acoustic"
    seismic.model.layers[0].properties["vp"] = 2350.0
    em = gravity(tmp_path, name="electric")
    em.physics = "em"
    em.model.layers[0].properties["conductivity"] = 0.12
    for sim, field, kind, options in [
        (seismic, "pressure", "scalar", {}),
        (em, "electric", "electric_current", dict(direction=[1.0, 0, 0])),
    ]:
        sim.acquisition.receiver_groups.clear()
        sim.acquisition.add_receiver_group(
            "rx", fs.PointProbe(field), coords=[[10, 10, 40]]
        )
        sim.acquisition.add_sources(kind=kind, coords=[[20, 20, 20]], **options)
    jobs = {
        "seismic": fs.FrequencyDomainJob("shots", seismic, [5, 10]),
        "em": fs.FrequencyDomainJob("electric", em, [50, 100]),
        "gravity": fs.SteadyJob("survey", gravity(tmp_path)),
    }
    space = im.ControlSpace(
        im.DepthProfile("density", "rock", count=2),
        im.DepthProfile("conductivity", "rock", count=2),
    )
    observed = {"seismic": jobs["seismic"], "em": jobs["em"], "gravity": data()}
    joint = im.ImagingProblem.from_forward(
        jobs, controls=space, observed=observed, site=FakeImagingSite()
    )
    view = im.Stage(frequencies={"seismic": [5], "em": [100]}, iterations=1).view(joint)
    assert tuple(view.datasets["seismic"].frequencies) == (5.0,)
    assert tuple(view.datasets["em"].frequencies) == (100.0,)
    for name in ("seismic", "em"):
        child = view.datasets[name]
        assert (
            child._linearize_job(child.space, None, gradient=True).gram_derivative
            == "total"
        )
    assert view.datasets["gravity"].space.blocks == ("model.density",)
    for key, child in view.datasets.items():

        def quadratic(
            state,
            gradient=True,
            child=child,
            weight={"gravity": 2, "em": 3, "seismic": 5}[key],
        ):
            vector = state.vector(child.space)
            # Express this synthetic quadratic in g/cm³ for both surveys.
            if child.simulation.physics == "acoustic":
                np.testing.assert_allclose(vector.values, [1000, 2000], rtol=1e-13)
                weight /= 1000**2
            return SimpleNamespace(
                job=None,
                value=weight * vector.values @ vector.values / 2,
                gradient=ControlVector(weight * vector.values, child.space),
                space=child.space,
                receiver_diagonal=ControlVector(
                    np.full_like(vector.values, weight), child.space
                ),
                apply_normal_batch=lambda directions, cache: [
                    ControlVector(weight * d.values, child.space) for d in directions
                ],
            )

        monkeypatch.setattr(child, "linearize", quadratic)
    lin = view.linearize([1, 2, 3, 4])
    np.testing.assert_allclose(lin.gradient.values, [7, 14, 9, 12], rtol=1e-13)
    assert lin.value == pytest.approx((7 * 5 + 3 * 25) / 2)
    np.testing.assert_allclose(lin.receiver_diagonal.values, [7, 7, 3, 3], rtol=1e-13)
    np.testing.assert_allclose(
        lin.apply_normal(lin.point).values, lin.gradient.values, rtol=1e-13
    )


def electrical(tmp_path, sigma, name):
    from frequensolve import em

    model = fs.LayeredModel(
        name="body", dimension=3, x_limits=[-100, 100], y_limits=[-100, 100]
    )
    model.add_surface(name="top", depth=0)
    model.add_layer(
        name="rock", physics="em:geophysics", properties={"conductivity": sigma}
    )
    model.add_surface(name="bottom", depth=200)
    sim = fs.SeismicSimulation(
        name=name, physics="em", dimension=3, model=model, project_path=tmp_path
    )
    sim += model.hex_mesh_generator(n=[4, 4, 1])
    sim.mesh.set_adapt(
        elems_per_wave=1.0, order=2, f_low=100, f_high=100, adapt_order=False
    )
    sim += fs.BoundaryCondition(
        conditions=["impedance"],
        boundaries=["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"],
    )
    sim.extra.update(
        em.conductive_scaling(
            conductivity_s_m=0.1, length_m=60.0, scale_frequency_hz=100.0
        )
    )
    sim.acquisition.add_sources(
        kind="electric_current",
        coords=[[-40.0, 0, 50.0]],
        direction=[1, 0, 0],
        amplitude=1.0 * u.A * u.m,
    )
    sim.acquisition.add_receiver_group(
        "field",
        fs.PointProbe(["electric", "magnetic"]),
        coords=[[20.0, 0, 30.0], [50.0, 0, 30.0]],
    )
    sim.solver = fs.SolverConfig(precision="double", mode="robust")
    return sim


@pytest.mark.long
@pytest.mark.integration
def test_native_joint_saturation_with_differential_em(tmp_path):
    executable = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not executable or not Path(executable).is_file():
        pytest.skip("Provide a local 3D Sauce solver")

    jobs = {
        "em": fs.FrequencyDomainJob(
            "contrast",
            electrical(tmp_path, 0.1, "electric"),
            [100.0],
            reference_model=electrical(tmp_path, 0.08, "background").model,
        ),
        "gravity": fs.SteadyJob("mass", gravity(tmp_path)),
    }
    initial = {
        "em": electrical(tmp_path, 0.09, "em_start"),
        "gravity": gravity(tmp_path, 2400.0, "mass_start"),
    }
    saturation = fs.PropertyExpression.field("saturation")
    for sim in initial.values():
        layer = sim.model.layers[0]
        layer.set_field("saturation", fs.Property(0.4, units="dimensionless"))
        if sim.physics == "em":
            layer.properties["conductivity"] = fs.Property.expr(
                saturation * (0.1 * u.S / u.m) + (0.05 * u.S / u.m), units="S/m"
            )
        else:
            layer.properties["rho"] = fs.Property.expr(
                saturation * (500 * u.kg / u.m**3) + (2200 * u.kg / u.m**3),
                units="kg/m^3",
            )
    with fs.LocalSite(
        solver=executable,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        for job in jobs.values():
            site.run(job, check=True)
        em = jobs["em"]
        assert em.load_saved().reference_model.layers[0].properties[
            "conductivity"
        ].get() == pytest.approx(0.08)
        with em.traces.open() as traces:
            assert np.linalg.norm(traces.open_frequency_domain("field").values) > 0
        problem = im.ImagingProblem.from_forward(
            jobs,
            simulation=initial,
            observed=jobs,
            controls=im.DepthProfile("saturation", "rock", count=2, limits=(0.0, 1.0)),
            site=site,
            misfit={"em": im.Misfit.l2(noise_std=1.0e-6), "gravity": im.Misfit.l2()},
        )
        h = np.array([0.002, 0.002])
        first = problem.linearize()
        fd = (problem.value(h) - problem.value(-h)) / 2
        np.testing.assert_allclose(first.gradient.values @ h, fd, rtol=1.0e-4)
        fit = im.Inversion(
            problem,
            stages=[im.Stage(frequencies={"em": [100.0]}, iterations=2)],
            regularization=im.Tikhonov(0.01),
        ).run()
        assert problem.value(fit.state) < first.value * 0.01
        assert np.all((fit.state.values >= -0.4) & (fit.state.values <= 0.6))


@pytest.mark.integration
def test_native_joint_gradients_by_survey(tmp_path):
    """Check each pullback separately so a large gravity signal cannot hide errors."""
    executable = os.environ.get("FS_SAUCE_EXECUTABLE_3D")
    if not executable or not Path(executable).is_file():
        pytest.skip("Provide a local 3D Sauce solver")

    def acoustic(density, name):
        sim = gravity(tmp_path, density, name)
        sim.physics = "acoustic"
        sim.model.layers[0].properties["vp"] = 2250.0
        sim += sim.model.hex_mesh_generator(n=[4, 4, 1])
        sim.mesh.set_adapt(
            elems_per_wave=1.0, order=2, f_low=5, f_high=5, adapt_order=False
        )
        sim += fs.BoundaryCondition(
            conditions=["free"],
            boundaries=["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"],
        )
        sim.acquisition.receiver_groups.clear()
        sim.acquisition.add_sources(kind="scalar", coords=[[-40.0, 0, 50.0]])
        sim.acquisition.add_receiver_group(
            "surface",
            fs.PointProbe({"p": "pressure"}),
            coords=[[20.0, 0, 30.0], [50.0, 0, 30.0]],
        )
        sim.solver = fs.SolverConfig(precision="double", mode="robust")
        return sim

    jobs = {
        "seismic": fs.FrequencyDomainJob(
            "shots",
            acoustic(2450.0, "wave"),
            [5.0],
            reference_model=acoustic(2150.0, "reference").model,
        ),
        "em": fs.FrequencyDomainJob(
            "electric",
            electrical(tmp_path, 0.1, "electric"),
            [100.0],
            reference_model=electrical(tmp_path, 0.08, "background").model,
        ),
        "gravity": fs.SteadyJob("mass", gravity(tmp_path)),
    }
    initial = {
        "seismic": acoustic(2400.0, "wave_start"),
        "em": electrical(tmp_path, 0.09, "em_start"),
        "gravity": gravity(tmp_path, 2400.0, "mass_start"),
    }
    with fs.LocalSite(
        solver=executable,
        n_workers=1,
        threads_per_worker=2,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        for job in jobs.values():
            site.run(job, check=True)
        problem = im.ImagingProblem.from_forward(
            jobs,
            simulation=initial,
            observed=jobs,
            site=site,
            controls=im.ControlSpace(
                im.DepthProfile("density", "rock", count=2, limits=(1800, 2800)),
                im.DepthProfile("conductivity", "rock", count=2),
            ),
            misfit={
                "seismic": im.Misfit.l2(noise_std=0.1),
                "em": im.Misfit.l2(noise_std=1.0e-5),
                "gravity": im.Misfit.l2(),
            },
        )
        step = np.array([0.002, 0.002, 0.0003, 0.0003])
        projections = []
        for name in jobs:
            survey = im.Stage(datasets=[name], iterations=1).view(problem)
            fd = (survey.value(step) - survey.value(-step)) / 2
            projected = survey.gradient().values @ step
            assert abs(fd) > 1.0e-5
            np.testing.assert_allclose(projected, fd, rtol=0.002)
            projections.append(projected)
        linearization = problem.linearize()
        np.testing.assert_allclose(
            linearization.gradient.values @ step, sum(projections), rtol=1.0e-6
        )
        # The seismic job has no active conductivity. The joint prior must
        # still act on the electrical block as well as the shared density.
        from frequensolve.imaging._native_regularization import (
            bind_workflow_regularization,
        )

        _, prior = bind_workflow_regularization(
            im.Tikhonov(0.01), problem.space, problem, linearization
        )
        assert prior.value(np.array([0.01, -0.01, 0.0, 0.0])) > 0
        assert prior.value(np.array([0.0, 0.0, 0.01, -0.01])) > 0
