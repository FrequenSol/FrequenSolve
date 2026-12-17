"""Default units: one table, set per project or simulation, written into the payload."""

import json
import warnings

import pytest

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.units import (
    BUILTIN_DEFAULT_UNITS,
    FIXED_DIMENSIONS,
    MissingUnitsWarning,
    UnitDefaults,
    UnitInputs,
    default_units,
    using_unit_defaults,
)
from frequensolve.util.encoders import CustomJSONEncoder

u = fs.ureg


def _plain(payload):
    return json.loads(json.dumps(payload, cls=CustomJSONEncoder))


KM = {"length": "km", "velocity": "km/s", "density": "g/cm^3", "pressure": "GPa"}


def test_builtin_table_is_si_with_angles_in_degrees():
    assert BUILTIN_DEFAULT_UNITS["length"] == "m"
    assert BUILTIN_DEFAULT_UNITS["velocity"] == "m/s"
    assert BUILTIN_DEFAULT_UNITS["density"] == "kg/m^3"
    assert BUILTIN_DEFAULT_UNITS["pressure"] == "Pa"
    assert BUILTIN_DEFAULT_UNITS["angle"] == "deg"
    for dimension, units in BUILTIN_DEFAULT_UNITS.items():
        if dimension == "angle":
            continue
        quantity = u.Quantity(1, units)
        assert quantity.to_base_units().magnitude == pytest.approx(1.0), dimension
    assert default_units("length") == "m"
    assert default_units("km/s") == "m/s"


def test_simulation_overrides_project_overrides_builtin():
    defaults = UnitDefaults(
        simulation={"velocity": "ft/s"}, project={"length": u.km, "velocity": "km/s"}
    )
    assert defaults.resolve("length") == ("km", "project")
    assert defaults.resolve("velocity") == ("ft/s", "simulation")
    assert defaults.resolve("density") == ("kg/m^3", "built-in")
    assert defaults.resolve("modulus") == ("Pa", "built-in")
    assert defaults.table()["length"] == ("km", "project")


@pytest.mark.parametrize(
    "units, match",
    [
        ({"lenght": "km"}, "unknown dimension"),
        ({"length": "km/s"}, "not a length unit"),
        ({"time": "ms"}, "fixed"),
        ({"angle": "m"}, "not a angle unit"),
        ({"length": 2 * u.km}, "must be a unit"),
        ("km", "must map"),
    ],
)
def test_project_units_are_validated(tmp_path, units, match):
    with pytest.raises((ValueError, TypeError), match=match):
        fs.Project(name="p", path=tmp_path, units=units)


def test_project_units_accept_strings_pint_units_and_aliases(tmp_path):
    project = fs.Project(
        name="p",
        path=tmp_path,
        units={"Length": u.km, "speed": "km/s", "modulus": u.GPa, "time": "s"},
    )
    assert project.units == {
        "length": "km",
        "velocity": "km/s",
        "pressure": "GPa",
        "time": "s",
    }


def _simulation(project, name="sim", **kwargs):
    sim = project.new_simulation(name=name, physics="acoustic", dimension=2, **kwargs)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[2, 1], n=[2, 1]))
    return sim


def test_project_units_persist_and_reach_loaded_and_copied_simulations(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p", units=KM)
    sim = _simulation(project)
    assert json.loads(project.save().read_text())["units"] == KM

    loaded = fs.Project.load(tmp_path / "p" / "p.json")
    assert loaded.units == KM
    restored = loaded.simulations["sim"]
    assert restored.unit_defaults().resolve("length") == ("km", "project")
    assert restored.to_fs()["Mesh"]["generator"]["units"] == "km"

    copied = sim.copy("copy")
    assert copied.unit_defaults().resolve("length") == ("km", "project")

    reopened = fs.Project(name="p", path=tmp_path / "p", load_if_exists=True)
    assert reopened.units == KM
    forked = fs.Project.copy(tmp_path / "p", tmp_path / "q")
    assert forked.units == KM


def test_simulation_default_overrides_project_and_round_trips(tmp_path):
    project = fs.Project(name="p", path=tmp_path, units=KM)
    sim = _simulation(project, units={"length": "m"})
    assert sim.unit_defaults().resolve("length") == ("m", "simulation")
    assert sim.to_fs()["Mesh"]["generator"]["units"] == "m"

    restored = fs.SeismicSimulation.load(sim.save())
    restored._project = project
    assert restored.unit_defaults().resolve("length") == ("m", "simulation")
    assert restored.unit_defaults().resolve("velocity") == ("km/s", "project")


def test_pint_inputs_ignore_defaults(tmp_path):
    project = fs.Project(name="p", path=tmp_path, units=KM)
    sim = _simulation(project)
    sim.mesh.mesh = HexMeshGenerator(
        l_bound=[0, 0] * u.m, u_bound=[2000, 1000] * u.m, n=[2, 1]
    )
    mesh = sim.to_fs()["Mesh"]["generator"]
    assert (list(mesh["u_bound"]), mesh["units"]) == ([2000, 1000], "m")


def test_report_names_declared_defaults_and_submitting_accepts_them(tmp_path):
    project = fs.Project(name="p", path=tmp_path, units={"length": "km"})
    sim = _simulation(project)
    sim.units.defaults["density"] = "g/cm^3"
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0, 2] * u.km)
    model.add_surface(name="top", depth=0 * u.km)
    model.add_layer(name="sed", properties={"vp": 1.8 * u.km / u.s, "rho": 2.0})
    model.add_surface(name="bottom", depth=1 * u.km)
    sim += model

    report = sim.check_units()
    rows = {m.path: (m.assumed, m.source) for m in report}
    assert rows == {
        "mesh.mesh.u_bound": ("km", "project"),
        "model.subdomains['sed'].properties['rho']": ("g/cm^3", "simulation"),
    }
    table = report.table("warn")
    assert "mesh.mesh.u_bound" in table and "project" in table
    assert "Project(units=" in table

    # Both defaults were declared, so submitting reads them as written.
    assert not report.undeclared
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingUnitsWarning)
        report.enforce("warn")
        report.enforce("error")


def test_job_payload_uses_the_simulation_defaults(tmp_path):
    project = fs.Project(name="p", path=tmp_path, units={"length": "km"})
    sim = _simulation(project)
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[1.0, 0.5]])
    sim += acquisition
    job = fs.FrequencyDomainJob("freq", sim, [10 * u.Hz])

    with using_unit_defaults(UnitDefaults(project={"length": "mm"})):
        assert {m.path: m.assumed for m in job.check_units()} == {
            "simulation.mesh.mesh.u_bound": "km",
            "simulation.acquisition.source_geometry.coordinates": "km",
        }
        assert sim.to_fs()["Mesh"]["generator"]["units"] == "km"


def _unit_input_classes():
    seen, stack = set(), [UnitInputs]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return seen


def test_every_declared_unit_input_names_a_dimension():
    """New dimensional inputs must declare a dimension, not a unit."""

    import frequensolve.imaging  # noqa: F401  (load every UnitInputs subclass)
    import frequensolve.model  # noqa: F401
    import frequensolve.seismic  # noqa: F401
    import frequensolve.simulation  # noqa: F401

    classes = _unit_input_classes()
    assert len(classes) > 10
    for cls in classes:
        for name, dimension in cls._unit_inputs.items():
            where = f"{cls.__module__}.{cls.__qualname__}.{name}"
            assert dimension in BUILTIN_DEFAULT_UNITS, where


def test_fixed_dimensions_are_si():
    assert {BUILTIN_DEFAULT_UNITS[d] for d in FIXED_DIMENSIONS} == {"s", "Hz"}


def test_angle_default_is_configurable(tmp_path):
    project = fs.Project(name="a", path=tmp_path / "a", units={"angle": "rad"})
    sim = project.new_simulation(name="s", physics="acoustic", dimension=2)
    assert sim.unit_defaults().table()["angle"] == ("rad", "project")
    sim.units.defaults["angle"] = "grad"
    assert sim.unit_defaults().table()["angle"] == ("grad", "simulation")


def test_bare_lengths_follow_project_default_exactly_like_quantities(tmp_path):
    bare = _simulation(fs.Project(name="a", path=tmp_path / "a", units=KM))
    bare.mesh.mesh = HexMeshGenerator(l_bound=[0, 0], u_bound=[2, 1], n=[2, 1])
    explicit = _simulation(fs.Project(name="b", path=tmp_path / "b"))
    explicit.mesh.mesh = HexMeshGenerator(
        l_bound=[0, 0] * u.km, u_bound=[2, 1] * u.km, n=[2, 1]
    )
    mesh = _plain(bare.to_fs()["Mesh"]["generator"])
    assert mesh == _plain(explicit.to_fs()["Mesh"]["generator"])
    assert (mesh["u_bound"], mesh["units"]) == ([2, 1], "km")


def _source_codes(sim, coords):
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[coords])
    sim += acquisition
    return {issue.code for issue in sim.validate().issues}


def test_mixed_bare_and_tagged_model_lengths_mesh_like_the_model(tmp_path):
    project = fs.Project(name="p", path=tmp_path, units={"length": "km"})
    sim = project.new_simulation(name="s", physics="acoustic", dimension=2)
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 1.0])
    model.add_surface(name="top", depth=0 * u.km)
    model.add_layer(name="w", properties={"Vp": 1.5, "Rho": 1.0})
    model.add_surface(name="bottom", depth=0.75)
    sim += model
    sim += model.hex_mesh_generator(n=[2, 2])

    mesh = sim.mesh.mesh
    assert (mesh.l_bound, mesh.u_bound, mesh.units) == ([0, 0], [1, 0.75], None)
    payload = _plain(sim.to_fs()["Mesh"]["generator"])
    assert (payload["u_bound"], payload["units"]) == ([1, 0.75], "km")
    assert "coordinates.domain.outside" not in _source_codes(sim, [0.5, 0.7])
    mesh.u_bound[0] = 2.0  # an edited bound is the user's
    assert _plain(sim.to_fs()["Mesh"]["generator"])["u_bound"] == [2, 0.75]


@pytest.mark.parametrize("tagged", ["none", "all", "top", "middle", "x"])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("units", [None, {"length": "km"}])
def test_model_mesh_bounds_read_bare_lengths_in_the_simulation_units(
    tmp_path, units, dimension, tagged
):
    project = fs.Project(name="p", path=tmp_path, units=units)
    sim = project.new_simulation(name="s", physics="acoustic", dimension=dimension)
    default = u.Unit(sim.unit_defaults().unit_for("length"))

    def length(value, name):
        # The same length, tagged in km or bare in the simulation's default.
        tag = tagged == "all" or tagged == name
        return (value * default).to(u.km) if tag else value

    horizontal = {"x_limits": [length(0, "x"), length(2, "x")]}
    if dimension == 3:
        horizontal["y_limits"] = [length(0, "x"), length(1, "x")]
    model = fs.LayeredModel(dimension=dimension, **horizontal)
    for name, depth in (("top", 0.0), ("middle", 0.5), ("bottom", 1.5)):
        if name != "top":
            model.add_layer(name=f"above_{name}", properties={"vp": 1500, "rho": 1000})
        model.add_surface(name=name, depth=length(depth, name))
    sim += model
    sim += model.hex_mesh_generator()

    payload = _plain(sim.to_fs()["Mesh"]["generator"])
    box = [
        u.Quantity(payload[key], payload["units"]).to(default).magnitude
        for key in ("l_bound", "u_bound")
    ]
    upper = [2, 1, 1.5] if dimension == 3 else [2, 1.5]
    assert box[0] == pytest.approx([0] * dimension)
    assert box[1] == pytest.approx(upper)
    inside = [value - 0.1 for value in upper]
    assert "coordinates.domain.outside" not in _source_codes(sim, inside)
    assert "coordinates.domain.outside" in _source_codes(sim, [2.1, *inside[1:]])
