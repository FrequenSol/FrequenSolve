"""Dimensional inputs given as bare numbers: the report, the table and the submit gate."""

import copy
import json
import pickle
import warnings

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.units import MissingUnitsError, MissingUnitsWarning

u = fs.ureg


def _simulation(tmp_path, *, rho, missing_units=None, **units):
    options = {} if missing_units is None else {"missing_units": missing_units}
    project = fs.Project(name="project", path=tmp_path / "project", **options)
    sim = project.new_simulation(
        name="sim", physics="acoustic", dimension=2, units=units or None
    )
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 1] * u.km)
    model.add_surface(name="top", depth=0 * u.km)
    model.add_layer(name="sed", properties={"vp": 1.8 * u.km / u.s, "rho": rho})
    model.add_surface(name="bottom", depth=0.5 * u.km)
    sim += model
    sim.mesh = MeshManager(
        HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 0.5], n=[2, 1], units="km")
    )
    return project, sim


def test_bare_density_is_reported_with_its_assumed_units(tmp_path):
    _, sim = _simulation(tmp_path, rho=2000.0)

    report = sim.check_units()

    assert [(m.path, m.dimension, m.assumed) for m in report] == [
        ("model.subdomains['sed'].properties['rho']", "density", "kg/m^3")
    ]
    assert report.missing[0].source == "built-in"
    table = str(report)
    assert table.splitlines()[0] == "1 input has no units:"
    assert (
        "model.subdomains['sed'].properties['rho']  density   kg/m^3   built-in  2000"
        in table
    )
    assert 'Project(missing_units="assume")' in table


@pytest.mark.parametrize(
    "rho",
    [
        2.0 * u.g / u.cm**3,
        0.0,
        xr.DataArray([2000.0, 2100.0], attrs={"units": "kg/m^3"}),
    ],
    ids=["quantity", "zero", "dataarray-units"],
)
def test_inputs_with_units_or_zero_are_not_reported(tmp_path, rho):
    _, sim = _simulation(tmp_path, rho=rho)

    report = sim.check_units()

    assert not report
    assert str(report) == "Every dimensional input has units."


def test_frequencies_times_and_lengths_count(tmp_path):
    _, sim = _simulation(tmp_path, rho=2.0 * u.g / u.cm**3)
    sim.mesh.set_adapt(elems_per_wave=2.0, order=3, f_low=5.0, f_high=30 * u.Hz)
    sim.mesh.mesh = HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 0.5], n=[2, 1])
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[0.5, 0.025]])
    sim += acquisition
    job = fs.FrequencyDomainJob("freq", sim, [10.0, 20 * u.Hz])

    assert {m.path: m.assumed for m in job.check_units()} == {
        "f_list": "Hz",
        "simulation.mesh.mesh.u_bound": "m",
        "simulation.mesh.adapt.f_low": "Hz",
        "simulation.acquisition.source_geometry.coordinates": "m",
    }


def test_default_length_units_cover_every_bare_length(tmp_path):
    _, sim = _simulation(tmp_path, rho=2.0 * u.g / u.cm**3, length="m")
    sim.mesh.mesh = HexMeshGenerator(l_bound=[0, 0], u_bound=[1000, 500], n=[2, 1])
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[500, 25]] * u.m)
    node = fs.ReceiverNode()
    node.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(name="line", device=node, coords=[[100, 50]])
    sim += acquisition

    # The simulation's default length applies to every bare length.
    assert {m.path: (m.assumed, m.source) for m in sim.check_units()} == {
        "mesh.mesh.u_bound": ("m", "simulation"),
        "acquisition.receiver_groups['line'].coordinates.coordinates": (
            "m",
            "simulation",
        ),
    }


def test_model_derived_mesh_bounds_are_reported_once_at_the_model(tmp_path):
    project = fs.Project(name="project", path=tmp_path / "project")
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 1000])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="sed", properties={"vp": 1800 * u.m / u.s, "rho": 2000})
    model.add_surface(name="bottom", depth=500)
    sim += model
    sim += model.hex_mesh_generator([2, 1])

    paths = {m.path for m in sim.check_units()}
    # The bounds copy the model's limits: the user gave them once, there.
    assert not any(path.startswith("mesh.") for path in paths)
    assert "model.x_limits" in paths

    sim.mesh.mesh.u_bound = [2000, 500]  # an edited bound is the user's input
    assert "mesh.mesh.u_bound" in {m.path for m in sim.check_units()}


def test_converted_inputs_keep_their_units_through_copies(tmp_path):
    _, sim = _simulation(tmp_path, rho=2.0 * u.g / u.cm**3)
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz, (20 - 1j) * u.Hz])
    time = fs.TimeIntegration(0 * u.s, 2 * u.s, dt=1 * u.ms)

    assert not job.check_units()
    assert not copy.deepcopy(job).check_units()
    assert not fs.units.check_units(pickle.loads(pickle.dumps(time)))
    assert not fs.units.check_units(time.replace(end=3 * u.s))
    assert [m.path for m in fs.units.check_units(time.replace(dt=1e-3))] == ["dt"]
    assert type(time.dt * 2) is float
    assert json.dumps(time.dt) == "0.001"


def test_reloaded_simulation_trusts_values_the_sdk_converted(tmp_path):
    _, sim = _simulation(tmp_path, rho=2.0 * u.g / u.cm**3)
    sim.mesh.set_adapt(elems_per_wave=2.0, order=3, f_adapt=12 * u.Hz)
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz])
    job.save()

    restored = fs.FrequencyDomainJob.load(job.job_file)

    assert not restored.check_units()


def test_time_domain_job_sweep_with_units_is_unit_known(tmp_path):
    _, sim = _simulation(tmp_path, rho=2.0 * u.g / u.cm**3)
    bare = fs.TimeDomainJob("bare", sim, f_max=25.0, T_max=2.0)
    job = fs.TimeDomainJob("td", sim, f_max=25 * u.Hz, T_max=2000 * u.ms)
    by_df = fs.TimeDomainJob("df", sim, f_max=0.025 * u.kHz, df=500 * u.mHz)
    damped = fs.TimeDomainJob(
        "damped",
        sim,
        f_min=1 * u.Hz,
        f_max=25 * u.Hz,
        T_max=2 * u.s,
        laplace=0.5 * u.Hz,
    )

    assert job.f_list == pytest.approx(bare.f_list)
    assert by_df.f_list == pytest.approx(bare.f_list)
    assert job.target_df == pytest.approx(0.5)
    assert damped.f_list[0] == pytest.approx(1.0 - 0.5j)
    for unit_job in (job, by_df, damped):
        assert not unit_job.check_units()
    assert [(m.path, m.assumed) for m in bare.check_units()] == [("f_list", "Hz")]
    mixed = fs.TimeDomainJob("mixed", sim, f_max=25 * u.Hz, T_max=2.0)
    assert [m.path for m in mixed.check_units()] == ["f_list"]

    hermite = fs.TimeDomainJob(
        "hermite",
        sim,
        f_max=25 * u.Hz,
        T_max=2 * u.s,
        reconstruction="hermite",
        high_frequency_taper=500 * u.mHz,
        interpolation_time_shift=100 * u.ms,
    )
    assert hermite.high_frequency_taper == pytest.approx(0.5)
    assert hermite.interpolation_time_shift == pytest.approx(0.1)

    job.save()
    assert not fs.TimeDomainJob.load(job.job_file).check_units()
    assert not fs.TimeDomainJob.from_fs(job.to_fs()).check_units()

    with pytest.raises(ValueError, match="compatible with s"):
        fs.TimeDomainJob("bad", sim, f_max=25 * u.Hz, T_max=2 * u.Hz)


def test_project_setting_validates_and_persists(tmp_path):
    with pytest.raises(ValueError, match="missing_units"):
        fs.Project(name="p", path=tmp_path / "bad", missing_units="ignore")

    default = fs.Project(name="p", path=tmp_path / "default")
    assert default.missing_units == "warn"
    assert "missing_units" not in json.loads(default.save().read_text())

    strict = fs.Project(name="p", path=tmp_path / "strict", missing_units="error")
    strict.save()
    assert fs.Project.load(strict.path / "p.json").missing_units == "error"
    reopened = fs.Project(
        name="p", path=tmp_path / "strict", load_if_exists=True, missing_units="assume"
    )
    assert reopened.missing_units == "assume"


def _submit(monkeypatch, job):
    monkeypatch.setattr(LocalSite, "_get_solver_path", lambda self: "/bin/echo")
    site = LocalSite(solver_policy="off")
    monkeypatch.setattr(site, "_submit_local_tasks", lambda job, **kwargs: [])
    return site.submit(job)


def test_submit_warns_with_the_table_by_default(monkeypatch, tmp_path):
    _, sim = _simulation(tmp_path, rho=2000.0)
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz])

    with pytest.warns(MissingUnitsWarning, match=r"properties\['rho'\]") as caught:
        _submit(monkeypatch, job)

    assert caught[0].filename == __file__
    assert job.job_file.exists()


def test_submit_raises_before_saving_when_units_are_required(monkeypatch, tmp_path):
    _, sim = _simulation(tmp_path, rho=2000.0, missing_units="error")
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz])

    with pytest.raises(MissingUnitsError) as raised:
        _submit(monkeypatch, job)

    assert [m.path for m in raised.value.report] == [
        "simulation.model.subdomains['sed'].properties['rho']"
    ]
    assert not job.job_file.exists()


def test_submit_accepts_assumed_units_when_asked(monkeypatch, tmp_path):
    _, sim = _simulation(tmp_path, rho=2000.0, missing_units="assume")
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz])

    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingUnitsWarning)
        _submit(monkeypatch, job)


def test_declared_defaults_times_and_frequencies_pass_the_submit_gate(
    monkeypatch, tmp_path
):
    _, sim = _simulation(tmp_path, rho=2.0, missing_units="error", density="g/cm^3")
    sim.mesh.mesh = HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 0.5], n=[2, 1])
    sim.mesh.set_adapt(elems_per_wave=2.0, order=3, f_low=5.0, f_high=30.0)
    job = fs.FrequencyDomainJob("freq", sim, [10.0, 20.0])

    report = job.check_units()

    # Every bare input is listed, but none is read in an undeclared default.
    assert {m.path: m.source for m in report} == {
        "f_list": "built-in",
        "simulation.model.subdomains['sed'].properties['rho']": "simulation",
        "simulation.mesh.mesh.u_bound": "built-in",
        "simulation.mesh.adapt.f_low": "built-in",
        "simulation.mesh.adapt.f_high": "built-in",
    }
    assert [m.path for m in report.undeclared] == ["simulation.mesh.mesh.u_bound"]

    sim.mesh.mesh.units = "km"
    assert not job.check_units().undeclared
    _submit(monkeypatch, job)
    assert job.job_file.exists()


def test_a_dimension_the_project_did_not_declare_still_warns(monkeypatch, tmp_path):
    project = fs.Project(
        name="p", path=tmp_path / "p", units={"length": "km", "velocity": "km/s"}
    )
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 1])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="sed", properties={"vp": 1.8, "rho": 2000.0})
    model.add_surface(name="bottom", depth=0.5)
    sim += model
    sim += model.hex_mesh_generator([2, 1])
    job = fs.FrequencyDomainJob("freq", sim, [10.0])

    with pytest.warns(MissingUnitsWarning) as caught:
        _submit(monkeypatch, job)

    message = str(caught[0].message)
    assert message.splitlines()[0] == '1 input has no units (missing_units="warn"):'
    assert "properties['rho']  density   kg/m^3   built-in  2000" in message
    assert "look like" not in message


def test_values_written_in_older_units_are_named_in_the_warning(monkeypatch, tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 1.2])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="water", properties={"vp": 1.5, "rho": 1.0})
    model.add_surface(name="bottom", depth=0.85)
    sim += model
    sim += model.hex_mesh_generator([2, 1])
    job = fs.FrequencyDomainJob("freq", sim, [10.0])

    assert job.check_units().likely_units() == {
        "length": "km",
        "velocity": "km/s",
        "density": "g/cm^3",
    }
    with pytest.warns(
        MissingUnitsWarning,
        match=r"look like km, km/s, g/cm\^3, the units bare numbers had before FrequenSolve 0\.10\.0",
    ):
        _submit(monkeypatch, job)


@pytest.mark.parametrize(
    ("properties", "likely"),
    [
        ({"vp": 1500.0, "rho": 1000.0}, {}),
        ({"vp": 1500.0, "rho": 1.0}, {"density": "g/cm^3"}),
        ({"vp": 1.5, "rho": 1000.0}, {"length": "km", "velocity": "km/s"}),
        ({"vp": 1500.0, "rho": 1000.0, "k": 2.25}, {"pressure": "GPa"}),
        ({"sp": 0.66, "rho": 1000.0}, {"length": "km", "slowness": "s/km"}),
    ],
    ids=["si", "density", "velocity", "modulus", "slowness"],
)
def test_older_units_are_named_only_for_implausible_si_materials(properties, likely):
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 1000])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="water", properties=properties)
    model.add_surface(name="bottom", depth=850)

    assert fs.check_units(model).likely_units() == likely


def test_table_gives_list_items_one_row():
    report = fs.UnitReport(
        tuple(
            fs.MissingUnit(
                f"acquisition.sources[{i}].coordinates", "km", [0.1 * i, 0.02]
            )
            for i in range(1, 301)
        )
    )

    lines = report.table().splitlines()

    assert len(report) == 300
    assert lines[0] == "1 input has no units:"
    assert lines[2].split() == [
        "acquisition.sources[*].coordinates",
        "length",
        "km",
        "built-in",
        "0.02",
        "..",
        "30",
    ]


def _report(obj):
    return {m.path: m.assumed for m in fs.check_units(obj)}


def test_geometry_lengths_report_bare_numbers_and_accept_quantities():
    from frequensolve.model.implicit_geometry import RBFSurface

    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0, 4] * u.km)
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(
        name="l", properties={"vp": 2 * u.km / u.s, "rho": 2 * u.g / u.cm**3}
    )
    depth = xr.DataArray(
        [1.0, 1.2], dims=("x",), coords={"x": [0.0, 4.0]}, attrs={"units": "km"}
    )
    model.add_surface(name="bottom", depth=depth)
    model += RBFSurface(
        name="salt",
        support_radius=800.0,
        centers=[[1000.0, 900.0]],
        coefficients=[-100.0],
        bias=50.0,
    )
    assert _report(model) == {
        "surfaces['bottom'].depth.coords['x']": "m",
        "implicit_surfaces['salt'].support_radius": "m",
        "implicit_surfaces['salt'].centers": "m",
        "implicit_surfaces['salt'].coefficients": "m",
        "implicit_surfaces['salt'].bias": "m",
    }

    salt = RBFSurface(
        name="salt",
        support_radius=0.8 * u.km,
        centers=[[1000, 900]] * u.m,
        coefficients=[-100] * u.m,
        bias=50 * u.m,
    )
    assert not fs.check_units(salt)
    assert (salt.support_radius, salt.units) == (800.0, "m")
    assert RBFSurface.from_fs(salt.to_fs()).units == "m"
    with pytest.raises(ValueError, match="no units"):
        RBFSurface(
            name="s", support_radius=1 * u.km, centers=[[0.0, 1.0]], coefficients=[1.0]
        )

    builder = fs.ModelBuilder(name="b", dimension=3)
    rho = 1 * u.g / u.cm**3
    builder.add_region(
        fs.Region(
            "ball",
            volume=fs.geometry.Sphere((0, 7, 1), radius=4, name="ball"),
            physics="acoustic",
            properties={"Vp": 1.5 * u.km / u.s, "Rho": rho},
        )
    )
    axis = fs.geometry.Line(origin=(1, 0, 0), direction="x", units="mm")
    builder.add_region(
        fs.Region(
            "pipe",
            volume=fs.geometry.Cylinder(axis=axis, radius=26, name="pipe"),
            physics="acoustic",
            properties={"Vp": 1.5 * u.km / u.s, "Rho": rho},
        )
    )
    assert _report(builder) == {
        "implicit_surfaces['ball'].center": "m",
        "implicit_surfaces['ball'].radius": "m",
    }


def test_receiver_motion_and_fracture_inputs_report_bare_numbers():
    fiber = fs.ReceiverFiber(
        gauge_length=10.0, sample_spacing=2 * u.m, angle=60, radius=0.02
    )
    assert _report(fiber) == {"gauge_length": "m", "radius": "m", "angle": "deg"}

    source = fs.PointSource(
        [0.4, 0.5] * u.km, motion=fs.Motion([0, 1], [[400, 500], [700, 500]])
    )
    assert _report(source) == {"motion.times": "s", "motion.positions": "m"}
    assert not fs.check_units(fs.Motion([0, 1] * u.s, [[400, 500], [700, 500]] * u.m))

    fracture = fs.Fracture(
        name="f",
        depth=0.5 * u.km,
        gap=xr.DataArray(
            [0.0, 1e-3, 0.0],
            dims=("x",),
            coords={
                "x": xr.DataArray([1.0, 1.5, 2.0], dims=("x",), attrs={"units": "km"})
            },
            attrs={"units": "m"},
        ),
        fracture_model="lower_dimensional_fluid",
        constitutive={"fluid_density": 1 * u.g / u.cm**3, "dynamic_viscosity": 1e-3},
    )
    assert fracture.to_fs()["constitutive"] == pytest.approx(
        {"fluid_density": 1000.0, "dynamic_viscosity": 1e-3}
    )
    assert _report(fracture) == {"constitutive['dynamic_viscosity']": "Pa*s"}


def test_perturbation_lengths_accept_quantities():

    depth = xr.DataArray(
        np.linspace(1.0, 1.2, 9), dims=("x",), coords={"x": np.linspace(0.0, 4.0, 9)}
    )
    a, b = fs.SimpleSurface("a", True, depth=depth), fs.SimpleSurface(
        "b", True, depth=depth
    )
    a.perturb(std=0.005 * u.km, L0=[0.2 * u.km], seed=1)
    b.perturb(std=5.0, L0=200.0, seed=1)  # bare lengths: metres, like the depth
    np.testing.assert_allclose(a.depth.darr.values, b.depth.darr.values)
