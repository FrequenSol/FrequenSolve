"""Control blocks are named by their space keys and authored names."""

import pytest

import frequensolve.imaging as im
from frequensolve.imaging.controls import UnresolvedControlError
from tests.test_imaging_controls import _layered_simulation


@pytest.fixture
def simulation(tmp_path):
    return _layered_simulation(tmp_path)


def test_interface_block_takes_its_space_key(simulation):
    space = im.ControlSpace(
        shallow=im.DepthProfile("vp", "sediment", count=3),
        salt=im.InterfaceParameters("salt_top", maximum_displacement=40.0),
    ).bind(simulation)

    assert space.sizes == {"model.shallow": 3, "model.salt": 3}
    salt = space.simulation.model.implicit_surfaces["salt_top"]
    assert salt.control.id == "salt"
    assert space.block("salt").name == "model.salt"


def test_interface_block_keeps_an_explicit_or_existing_id(simulation):
    explicit = im.ControlSpace(
        salt=im.InterfaceParameters("salt_top", id="boundary")
    ).bind(simulation)
    assert explicit.blocks == ("model.boundary",)
    default = im.ControlSpace(im.InterfaceParameters("salt_top")).bind(simulation)
    assert default.blocks == ("model.salt_top",)

    from frequensolve.model.implicit_geometry import ImplicitSurfaceControl

    simulation.model.implicit_surfaces["salt_top"].control = ImplicitSurfaceControl(
        "authored"
    )
    existing = im.ControlSpace(salt=im.InterfaceParameters("salt_top")).bind(simulation)
    assert existing.blocks == ("model.authored",)


def _payload(space, simulation):
    return space.bind(simulation).reflectivity_payload()["fields"]


def test_reflectivity_fields_take_layer_and_axis_names(simulation):
    def space(*fields, parameterization="vp_ip"):
        return im.ControlSpace(
            vp=im.DepthProfile("vp", "sediment", count=3),
            refl=im.ReflectivityParameters(parameterization, fields=list(fields)),
        )

    by_index = _payload(
        space(im.ReflectivityField("ip", layer=2, axis=2, basis="vp")), simulation
    )
    by_name = _payload(
        space(im.ReflectivityField("ip", layer="sediment", basis="vp")), simulation
    )
    named_axis = _payload(
        space(
            im.ReflectivityField("contrast", layer="sediment", axis="IP", basis="vp")
        ),
        simulation,
    )
    assert by_name == by_index == [{"name": "ip", "layer": 2, "axis": 2, "basis": "vp"}]
    assert named_axis == [{"name": "contrast", "layer": 2, "axis": 2, "basis": "vp"}]
    rho = _payload(
        space(
            im.ReflectivityField("rho", layer="water", basis="vp"),
            parameterization="ip_is_rho",
        ),
        simulation,
    )
    assert rho == [{"name": "rho", "layer": 1, "axis": 3, "basis": "vp"}]


@pytest.mark.parametrize(
    "field, message",
    [
        (dict(name="dv", layer=2, basis="vp"), "needs axis=, one of vp, ip"),
        (dict(name="ip", layer=2, axis="vs", basis="vp"), "not a coordinate of vp_ip"),
        (dict(name="ip", layer=2, axis="x", basis="vp"), "not a chart coordinate"),
        (dict(name="ip", layer=2, axis=3, basis="vp"), "<= 2 for vp_ip"),
        (dict(name="ip", layer=" ", basis="vp"), "must not be empty"),
    ],
)
def test_reflectivity_field_names_are_checked(field, message):
    with pytest.raises(ValueError, match=message):
        im.ReflectivityParameters("vp_ip", fields=[im.ReflectivityField(**field)])


def test_reflectivity_layer_names_resolve_on_bind(simulation):
    field = im.ReflectivityField("ip", layer="nowhere", basis="vp")
    with pytest.raises(UnresolvedControlError, match="bind"):
        field.layer_index()
    space = im.ControlSpace(
        vp=im.DepthProfile("vp", "sediment", count=3),
        refl=im.ReflectivityParameters("vp_ip", fields=[field]),
    )
    with pytest.raises(KeyError, match="nowhere"):
        space.bind(simulation)
