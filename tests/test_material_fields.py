"""Material authoring, persistence, binding and rock-law regressions."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pint.errors import DimensionalityError

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve import rock_physics as rock

u = fs.ureg


def simulation(**properties):
    model = fs.LayeredModel(dimension=3, x_limits=[0, 1], y_limits=[0, 1])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="reservoir", properties=properties)
    model.add_surface(name="bottom", depth=1)
    return SimpleNamespace(model=model, dimension=3)


def test_survey_round_trip_and_controls():
    phi = fs.MaterialField("porosity", 0.2)
    sw = fs.MaterialField("water_saturation", 0.5)
    n = fs.MaterialField("n", 2.0)
    sigma = rock.archie(phi, sw, brine_conductivity=4 * u.S / u.m, n=n)
    assert sigma.evaluate(
        {}, fields={"porosity": 0.2, "water_saturation": 0.5, "n": 2}
    ).to("S/m").magnitude == pytest.approx(0.04)
    sim = simulation(conductivity=sigma)
    payload = json.loads(json.dumps(sim.model.to_fs()))
    sim.model = fs.LayeredModel.from_fs(payload)
    assert sim.model.to_fs() == payload
    controls = im.ControlSpace(
        phi.mesh(frequency=5 * u.Hz, epw=2, limits=(0.05, 0.4)),
        im.MeshParameters(sw, frequency=10 * u.Hz, epw=3, transform="logit"),
        n.scalar(limits=(1.0, 3.0)),
    )
    bound = controls.bind(sim)
    assert bound.blocks == ("model.porosity", "model.water_saturation", "model.n")
    assert bound.mesh_property_spaces["water_saturation"].frequency == 10
    assert bound.mesh_property_spaces["porosity"].epw == 2
    data = bound.simulation.model.layers["reservoir"].to_fs()
    assert len(data["fields"]) == 3
    assert data["fields"]["mf_n"]["parameterized"]["control"]["coefficients"] == [0.0]
    assert sim.model.to_fs() == payload
    with pytest.raises(KeyError, match="not used"):
        im.ControlSpace(fs.MaterialField("n", 2.0).scalar()).bind(sim)


@pytest.mark.parametrize("direct_first", [True, False])
def test_primary_reused_as_expression(direct_first):
    v = fs.MaterialField("vp", 3 * u.km / u.s)
    fields = dict(vp=v, vs=0.5 * v, rho=rock.gardner(v))
    sim = simulation(**(fields if direct_first else dict(reversed(fields.items()))))
    layer = sim.model.layers["reservoir"]
    assert not layer.fields
    assert layer.properties["rho"].expression.depends_on() == ["vp"]
    assert layer.properties["vs"].expression.depends_on() == ["vp"]
    bound = im.ControlSpace(copy.deepcopy(v).mesh(frequency=5, epw=2)).bind(sim)
    assert bound.simulation.model.layers["reservoir"].properties["vp"].id == "vp"


def test_arithmetic_refs_units_and_aliases():
    p = fs.MaterialField("porosity", 0.2)
    for expr in ((4 * u.S / u.m) * p**2, p**2 * (4 * u.S / u.m)):
        layer = simulation(conductivity=expr).model.layers["reservoir"]
        assert list(layer.fields) == ["mf_porosity"]
        assert expr.evaluate({}, fields={"porosity": 0.2}).to(
            "S/m"
        ).magnitude == pytest.approx(0.16)
    with pytest.raises(ValueError, match="Distinct"):
        _ = p + fs.MaterialField("porosity", 0.1)
    with pytest.raises(ValueError, match="independent"):
        fs.MaterialField("dependent", p * 2)
    with pytest.raises(ValueError, match="conflicts"):
        fs.ModelSubdomain(
            mesh_block_id=1, properties={"vp": p * 2}, fields={"mf_porosity": 1}
        )


def test_scalar_is_shared_across_entire_domain():
    n = fs.MaterialField("exponent", 2.0)
    sim = simulation(conductivity=(4 * u.S / u.m) * 0.2**n)
    bound = im.ControlSpace(n.scalar(limits=(1.0, 3.0))).bind(sim)
    assert bound.size == 1
    block = bound.resolved_blocks[0]
    assert (block.lower, block.upper) == (-1.0, 1.0)
    op = fs.ControlRepresentation(block.control).sampling_operator(
        fs.EvaluationContext({"z": np.array([-500.0, 0.0, 0.5, 1.0, 1000.0])})
    )
    np.testing.assert_allclose(op @ np.array([0.2]), 0.2)


def test_wood_gassmann_and_units():
    p = fs.MaterialField("porosity", 0.2)
    water = fs.MaterialField("sw", 0.6)
    frame = rock.Frame(10 * u.GPa, 5 * u.GPa, 37 * u.GPa, 2650)
    fluids = (rock.Fluid(2.2e9, 1000), rock.Fluid(0.8e9, 800))
    elastic = rock.gassmann(p, water, frame=frame, fluids=fluids)
    samples = dict(porosity=0.2, sw=0.6)
    kf = 1 / (0.6 / 2.2 + 0.4 / 0.8)
    ks = 10 + (1 - 10 / 37) ** 2 / (0.2 / kf + 0.8 / 37 - 10 / 37**2)
    rho = 2650 * 0.8 + 0.2 * (0.6 * 1000 + 0.4 * 800)
    assert elastic.vp.evaluate({}, fields=samples).to("m/s").magnitude == pytest.approx(
        np.sqrt((ks + 4 * 5 / 3) * 1e9 / rho)
    )
    assert elastic.vs.evaluate({}, fields=samples).to("m/s").magnitude == pytest.approx(
        np.sqrt(5e9 / rho)
    )
    layer = simulation(vp=elastic.vp, vs=elastic.vs, rho=elastic.rho).model.layers[
        "reservoir"
    ]
    assert len(layer.to_fs()["fields"]) == 2
    assert rock.castagna(3 * u.km / u.s).evaluate({}).to(
        "m/s"
    ).magnitude == pytest.approx(0.8621 * 3000 - 1172)
    with pytest.raises(DimensionalityError):
        rock.archie(0.2, 0.4, brine_conductivity=4 * u.m)
    with pytest.raises(ValueError, match="positive"):
        rock.archie(0.2, 0, brine_conductivity=4)
    with pytest.raises(ValueError, match="exceed"):
        rock.gassmann(0.2, 1.2, frame=frame, fluids=fluids)


def test_grid_payload_is_shared_while_composing():
    import xarray as xr

    data = xr.DataArray(
        np.full((5, 4, 3), 0.2),
        dims=("z", "y", "x"),
        coords={axis: np.linspace(0.0, 1.0, n) for axis, n in zip("zyx", (5, 4, 3))},
    )
    phi = fs.MaterialField("porosity", data)
    expr = phi * phi + 2 * phi
    assert expr._inputs["porosity"] is phi
    layer = simulation(vp=2000 * (1 - expr), rho=2200 * (1 - phi)).model.layers[
        "reservoir"
    ]
    assert list(layer.fields) == ["mf_porosity"]
    np.testing.assert_array_equal(
        layer.material_field("porosity")._reference.darr, data
    )


def test_field_handles_recovered_from_json():
    phi = fs.MaterialField("porosity", 0.2)
    sw = fs.MaterialField("sw", 0.5)
    sim = simulation(
        conductivity=rock.archie(phi, sw, brine_conductivity=1 * u.S / u.m)
    )
    payload = json.loads(json.dumps(sim.model.to_fs()))
    restored = fs.LayeredModel.from_fs(payload)
    layer = restored.layers["reservoir"]
    handle = layer.material_field("porosity")
    assert handle.identity == phi.identity
    layer.set_property("permittivity", handle * 1.0e-11 * u.F / u.m)
    assert len(layer.fields) == 2
    meta = payload["subdomains"][0]["material_fields"]
    meta["sw"]["id"] = meta["porosity"]["id"]
    with pytest.raises(ValueError, match="Ambiguous"):
        fs.LayeredModel.from_fs(payload)


def test_cycle_and_missing_payload_fail_before_export():
    phi = fs.MaterialField("phi", 0.1)
    layer = simulation(vp=phi * fs.prop("vs"), vs=fs.prop("vp") * 0.6).model.layers[
        "reservoir"
    ]
    with pytest.raises(ValueError, match="reservoir.*circular"):
        layer.to_fs()
    layer.set_property("vs", 1200.0)
    del layer.fields["mf_phi"]
    with pytest.raises(ValueError, match="reservoir.phi"):
        layer.to_fs()
