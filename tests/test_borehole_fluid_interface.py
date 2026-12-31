"""Physical units and borehole-wall export for reduced fluid interfaces."""

import numpy as np
import pytest
from pint.errors import DimensionalityError

import frequensolve as fs


def make_well():
    model = fs.LayeredModel(dimension=2, x_limits=[0, 10])
    model.add_surface(name="top", depth=0)
    model.add_layer(name="rock", physics="elastic", properties={"Vp": 3000, "Vs": 1500})
    model.add_surface(name="bottom", depth=20)
    return model, model.add_borehole(name="well", x=0)


def test_fluid_interface_units_and_roundtrip():
    u = fs.ureg
    fluid = fs.BoreholeFluidInterface(
        aperture=0.1 * u.mm,
        density=1 * u.g / u.cm**3,
        bulk_modulus=2.25 * u.GPa,
        viscosity=1 * u.mPa * u.s,
        aperture_modes=24,
    )
    payload = fluid.to_fs()
    assert payload["aperture"] == pytest.approx(1e-4)
    assert payload["constitutive"] == pytest.approx(
        {
            "fluid_density": 1000.0,
            "fluid_bulk_modulus": 2.25e9,
            "dynamic_viscosity": 0.001,
            "aperture_modes": 24,
        }
    )
    assert fs.BoreholeFluidInterface.from_fs(payload) == fluid
    fluid = fs.BoreholeFluidInterface(aperture=0.001, viscosity=0)
    assert fluid.to_fs()["model"] == "lower_dimensional_fluid"
    # Bare values are written in SI and come back as SI quantities.
    restored = fs.BoreholeFluidInterface.from_fs(fluid.to_fs())
    assert restored.aperture == 0.001 * u.m
    assert restored.to_fs() == fluid.to_fs()


@pytest.mark.parametrize(
    "field,value",
    [
        ("aperture", 0),
        ("aperture", -1),
        ("density", 0),
        ("bulk_modulus", np.nan),
        ("viscosity", -1),
        ("aperture", True),
        ("aperture_modes", True),
        ("aperture_modes", 0),
        ("aperture_modes", 65),
        ("aperture_modes", 1.5),
    ],
)
def test_invalid_fluid_inputs(field, value):
    args = {"aperture": 0.001, field: value}
    with pytest.raises(ValueError):
        fs.BoreholeFluidInterface(**args)


def test_incompatible_units_and_unknown_parameters():
    with pytest.raises(DimensionalityError):
        fs.BoreholeFluidInterface(aperture=1 * fs.ureg.s)
    with pytest.raises(TypeError):
        fs.BoreholeFluidInterface.from_fs(
            {
                "model": "lower_dimensional_fluid",
                "aperture": 0.001,
                "constitutive": {"unknown": 1},
            }
        )


def test_borehole_wall_fluid_preserves_geometry_and_models():
    model, well = make_well()
    well.add_layer("water", width=0.0762, physics="acoustic", properties={"Vp": 1500})
    well.add_layer(
        "casing", width=0.01, physics="elastic", properties={"Vp": 2600, "Vs": 1000}
    )
    well.add_layer(
        "cement", width=0.1, physics="elastic", properties={"Vp": 3000, "Vs": 1500}
    )
    interface = fs.BoreholeFluidInterface(aperture=0.1 * fs.ureg.mm)
    well.set_interface("casing", interface)
    payload = model.to_fs()
    wall = payload["boreholes"][0]["surfaces"][1]
    assert wall["interface"] == interface.to_fs()
    assert wall["r"]["value"] == pytest.approx(0.0862)
    assert fs.LayeredModel.from_fs(payload).to_fs() == payload
    well.set_interface("casing", None)
    assert well.surfaces[1].interface is None
    with pytest.raises(ValueError, match="axis"):
        fs.BoreholeSurface("axis", r=0, interface=interface).to_fs()


def test_fluid_interface_rejects_acoustic_wall():
    model, well = make_well()
    well.add_layer("water", width=0.0762, physics="acoustic", properties={"Vp": 1500})
    well.add_layer(
        "casing", width=0.01, physics="elastic", properties={"Vp": 2600, "Vs": 1000}
    )
    well.set_interface("water", fs.BoreholeFluidInterface(aperture=0.001))
    with pytest.raises(ValueError, match="elastic layers"):
        model.to_fs()
