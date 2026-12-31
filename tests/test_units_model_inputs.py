"""Bare numbers in model inputs: expressions, fields, controls, radial models."""

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager

u = fs.ureg

KM = {"length": "km", "velocity": "km/s", "density": "g/cm^3", "pressure": "GPa"}


def _report(obj):
    return {m.path: m.assumed for m in fs.check_units(obj)}


def _gradient(**kwargs):
    """vp = 2000 + 0.5 z, a bare plain-number expression of a coordinate."""

    z = fs.PropertyExpression({"var": "z"})
    return fs.Property.expr(2000 + 0.5 * z, **kwargs)


# --- Expressions ---------------------------------------------------------------


def test_bare_expression_result_and_coordinates_take_default_units():
    sub = fs.ModelSubdomain(
        mesh_block_id=1, properties={"vp": _gradient(symbols={"z": "global"})}
    )

    vp = sub.to_fs()["properties"]["vp"]

    assert vp["units"] == "m/s"
    assert vp["symbols"]["z"]["units"] == "m"
    assert _report(sub) == {
        "properties['vp']": "m/s",
        "properties['vp'].symbols['z']": "m",
    }


def test_bare_literal_beside_a_reference_takes_its_default_units():
    sub = fs.ModelSubdomain(
        mesh_block_id=1,
        properties={
            "vp": 2000 * u.m / u.s,
            "vs": fs.Property.expr(fs.prop("vp") - 100),
        },
    )

    vs = sub.to_fs()["properties"]["vs"]

    assert vs["expr"]["args"][1] == {"value": 100, "units": "m/s"}
    assert "units" not in vs  # a solver-unit result ignores the property units
    assert _report(sub) == {"properties['vs'].expr": "m/s"}


def test_bare_literal_beside_a_reference_takes_declared_property_units():
    sub = fs.ModelSubdomain(
        mesh_block_id=1,
        properties={
            "vp": 2000 * u.m / u.s,
            "vs": fs.Property.expr(fs.prop("vp") - 0.1, units="km/s"),
        },
    )

    vs = sub.to_fs()["properties"]["vs"]

    assert vs["expr"]["args"][1] == {"value": 0.1, "units": "km/s"}
    assert _report(sub) == {}


def test_scaled_references_stay_solver_unit_expressions():
    sub = fs.ModelSubdomain(
        mesh_block_id=1,
        properties={"vp": 2000 * u.m / u.s, "vs": 0.5 * fs.prop("vp")},
    )

    assert sub.to_fs()["properties"]["vs"] == {
        "expr": {"op": "mul", "args": [{"value": 0.5}, {"ref": "vp"}]},
        "depends_on": ["vp"],
    }
    assert _report(sub) == {}


def test_expressions_with_units_need_no_defaults():
    vp = _gradient(units="m/s", symbols={"z": fs.coord("global", "z", units="m")})
    sub = fs.ModelSubdomain(mesh_block_id=1, properties={"vp": vp})

    payload = sub.to_fs()["properties"]["vp"]

    assert payload["units"] == "m/s"
    assert payload["symbols"]["z"]["units"] == "m"
    assert _report(sub) == {}


def test_project_defaults_resolve_expressions_on_export(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p", units=KM)
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    sim.mesh = MeshManager(HexMeshGenerator(l_bound=[0, 0], u_bound=[1, 0.5], n=[2, 1]))
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0, 1])
    model.add_surface(name="top", depth=0)
    z = fs.PropertyExpression({"var": "z"})
    model.add_layer(
        name="sed",
        properties={"vp": fs.Property.expr(1.5 + 0.5 * z, symbols={"z": "global"})},
    )
    model.add_surface(name="bottom", depth=0.5)
    sim += model

    vp = sim.to_fs()["Model"]["subdomains"][0]["properties"]["vp"]

    assert vp["units"] == "km/s"
    assert vp["symbols"]["z"]["units"] == "km"
    rows = {m.path: (m.assumed, m.source) for m in sim.check_units()}
    assert rows["model.subdomains['sed'].properties['vp']"] == ("km/s", "project")
    assert rows["model.subdomains['sed'].properties['vp'].symbols['z']"] == (
        "km",
        "project",
    )


# --- Subdomain fields --------------------------------------------------------------


def test_fields_used_as_property_values_take_its_units():
    field = fs.PropertyExpression.field
    sub = fs.ModelSubdomain(
        mesh_block_id=1,
        fields={"base": 1500.0, "step": 0.1 * u.km / u.s, "aux": 3.0},
        properties={"vp": fs.Property.expr(field("base") + field("step"))},
    )

    fields = sub.to_fs()["fields"]

    assert fields["base"] == {"value": 1500.0, "units": "m/s"}
    assert fields["step"]["units"] == "km/s"
    assert fields["aux"] == {"value": 3.0}  # not a property value: left as is
    assert _report(sub) == {"fields['base']": "m/s"}
    with fs.using_unit_defaults(KM):
        assert sub.to_fs()["fields"]["base"]["units"] == "km/s"
        assert _report(sub) == {"fields['base']": "km/s"}


# --- Material controls -------------------------------------------------------------


def _controlled(reference, transform="identity"):
    control = fs.HatControl(axis="z", spacing=10 * u.m, coefficients=[100.0, 0.0])
    return fs.ModelSubdomain(
        mesh_block_id=1,
        properties={
            "vp": fs.ParameterizedProperty(
                reference, id="b", control=control, transform=transform
            )
        },
    )


def test_bare_identity_coefficients_convert_with_the_reference():
    sub = _controlled(2000.0)

    vp = sub.to_fs()["properties"]["vp"]

    assert vp["units"] == "km/s"
    assert vp["parameterized"]["reference"] == {"value": 2.0}
    np.testing.assert_allclose(vp["parameterized"]["control"]["coefficients"], [0.1, 0])
    assert _report(sub) == {
        "properties['vp']": "m/s",
        "properties['vp'].control.coefficients": "m/s",
    }


def test_bare_inverse_coefficients_are_reciprocal_units():
    sub = _controlled(2000.0, transform="inverse")

    vp = sub.to_fs()["properties"]["vp"]

    np.testing.assert_allclose(vp["parameterized"]["control"]["coefficients"], [1e5, 0])
    assert _report(sub)["properties['vp'].control.coefficients"] == "s/m"


def test_coefficients_follow_a_reference_with_units():
    sub = _controlled(2000.0 * u.m / u.s)

    vp = sub.to_fs()["properties"]["vp"]

    assert vp["units"] == "m/s"
    assert vp["parameterized"]["control"]["coefficients"] == [100.0, 0.0]
    assert _report(sub) == {}


def test_coefficients_follow_project_defaults():
    sub = _controlled(2.0)
    with fs.using_unit_defaults(KM):
        vp = sub.to_fs()["properties"]["vp"]
        report = _report(sub)

    assert vp["units"] == "km/s"
    assert vp["parameterized"]["reference"] == {"value": 2.0}
    assert vp["parameterized"]["control"]["coefficients"] == [100.0, 0.0]
    assert report["properties['vp'].control.coefficients"] == "km/s"


def test_log_coefficients_are_dimensionless():
    sub = _controlled(2000.0, transform="log")

    vp = sub.to_fs()["properties"]["vp"]

    assert vp["parameterized"]["control"]["coefficients"] == [100.0, 0.0]
    assert "properties['vp'].control.coefficients" not in _report(sub)


# --- Implicit surfaces -------------------------------------------------------------


def test_implicit_surface_lengths_are_reported_without_units():
    ball = fs.ImplicitSurface("ball", "sphere", c=[1.0, 2.0], r=3.0)
    model = fs.ModelBase(name="m", dimension=2, implicit_surfaces=[ball])

    assert _report(model) == {
        "implicit_surfaces['ball'].c": "m",
        "implicit_surfaces['ball'].r": "m",
    }
    tagged = fs.ImplicitSurface("ball", "sphere", c=[1.0, 2.0], r=3.0, units="m")
    assert _report(tagged) == {}
    pipe = fs.ImplicitSurface("pipe", "cylinder", radius=0.1, half_length=2.0)
    with fs.using_unit_defaults(KM):
        assert _report(pipe) == {"radius": "km", "half_length": "km"}


# --- Radial models -----------------------------------------------------------------

WATER = {"vp": 1500.0, "rho": 1000.0}


def _bare_pipe():
    model = fs.RadialModel()
    model.add_layer(name="fluid", radius=0.01, properties=WATER, physics="acoustic")
    model.add_layer(name="bath", radius=0.02, properties=WATER, physics="acoustic")
    model.add_inclusion(
        name="grain",
        host="fluid",
        center=[0.002, 0.0],
        radius=0.001,
        properties={"vp": 1800.0},
    )
    return model


def test_radial_bare_lengths_and_inclusions_resolve_on_export():
    model = _bare_pipe()

    with fs.using_unit_defaults(KM):
        payload = model.to_fs()
        report = _report(model)
        assert fs.ModelBase.from_fs(payload).to_fs() == payload

    assert model.units == "m"
    assert payload["radial_geometry"]["units"] == "km"
    grain = next(s for s in payload["surfaces"] if s["name"] == "grain")
    assert grain["units"] == "km"
    fluid = payload["subdomains"][0]
    assert {s["units"] for s in fluid["properties"]["vp"]["symbols"].values()} == {"km"}
    assert fluid["fields"]["radial_inclusion_grain_vp"] == {
        "value": 1800.0,
        "units": "km/s",
    }
    assert fluid["fields"]["radial_background_vp"]["units"] == "km/s"
    assert {
        "layers['fluid'].radius",
        "inclusions['grain'].center",
        "inclusions['grain'].radius",
        "subdomains['fluid'].fields['radial_inclusion_grain_vp']",
    } <= set(report)
    assert not any("implicit_surfaces" in path for path in report)
    assert not any(".symbols[" in path for path in report)
    assert report["layers['fluid'].radius"] == "km"


def test_radial_lengths_with_units_are_kept_in_metres():
    model = fs.RadialModel()
    model.add_layer(name="fluid", radius=1 * u.cm, properties=WATER)

    assert model.units == "m"
    assert model.layers[0]["radii"] == [0.01, 0.01]
    assert not any(path.startswith("layers") for path in _report(model))
    with pytest.raises(ValueError, match="give every length units"):
        model.add_layer(name="bath", radius=0.02, properties=WATER)
    assert len(model.layers) == 1


def test_radial_bare_and_unit_lengths_do_not_mix():
    model = fs.RadialModel()
    model.add_layer(name="fluid", radius=0.01, properties=WATER)
    with pytest.raises(ValueError, match="give every length units"):
        model.add_layer(name="bath", radius=2 * u.cm, properties=WATER)
    assert len(model.layers) == 1
    assert [name for name, _, _ in model._assumed_units] == ["layers['fluid'].radius"]


def test_radial_units_do_not_hide_other_bare_inputs():
    model = fs.RadialModel(units="mm")
    model.reference_frequency = 10.0

    assert _report(model) == {"reference_frequency": "Hz"}


def test_radial_pml_rejects_another_export_default():
    model = _bare_pipe()
    model.pml()  # written in the default length here, metres

    model.to_fs()
    with fs.using_unit_defaults(KM), pytest.raises(ValueError, match="bare lengths"):
        model.to_fs()

    declared = fs.RadialModel(units="mm")
    declared.add_layer(name="bath", radius=20, properties=WATER, physics="acoustic")
    declared.pml()
    with fs.using_unit_defaults(KM):
        assert declared.to_fs()["radial_geometry"]["units"] == "mm"


# --- Perturbations and sampling grids ---------------------------------------------


def _depth():
    return xr.DataArray(
        np.linspace(1.0, 1.2, 9), dims=("x",), coords={"x": np.linspace(0.0, 4.0, 9)}
    )


def test_perturbation_with_units_on_bare_depths_checks_the_export_default():
    surface = fs.SimpleSurface("a", True, depth=_depth())
    surface.perturb(std=5 * u.m, L0=0.2 * u.km, seed=1)

    surface.to_fs()
    with fs.using_unit_defaults(KM), pytest.raises(ValueError, match="bare lengths"):
        surface.to_fs()


def test_perturbation_inside_the_project_defaults_exports_there():
    surface = fs.SimpleSurface("a", True, depth=_depth())
    with fs.using_unit_defaults(KM):
        surface.perturb(std=5 * u.m, L0=0.2 * u.km, seed=1)
        surface.to_fs()
    with pytest.raises(ValueError, match="bare lengths"):
        surface.to_fs()


def test_bare_perturbations_follow_any_default():
    surface = fs.SimpleSurface("a", True, depth=_depth())
    surface.perturb(std=0.005, L0=0.2, seed=1)

    with fs.using_unit_defaults(KM):
        surface.to_fs()


def test_sampling_grid_spacing_with_units_checks_the_export_default():
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 1000.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="sed", properties={"vp": 2000.0})
    model.add_surface(name="bottom", depth=500.0)

    grid = model.sampling_grid(100 * u.m)
    model.layers["sed"].perturb("vp", std=0.05, L0=[300.0, 50.0], grid=grid, seed=3)

    model.to_fs()
    with fs.using_unit_defaults(KM), pytest.raises(ValueError, match="bare lengths"):
        model.to_fs()
