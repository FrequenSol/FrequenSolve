"""Typed borehole core selection reaches the native layered mesh generator."""

import pytest

import frequensolve as fs


def model():
    layered = fs.LayeredModel(
        dimension=3, x_limits=[-3, 3] * fs.ureg.m, y_limits=[-3, 3] * fs.ureg.m
    )
    layered.add_surface(name="top", depth=0 * fs.ureg.m)
    layered.add_layer(
        name="formation",
        physics="elastic",
        properties={"Vp": 3000, "Vs": 1500, "Rho": 2300},
    )
    layered.add_surface(name="bottom", depth=50 * fs.ureg.m)
    return layered


@pytest.mark.parametrize("core_type", ["prism", "hex"])
def test_borehole_core_choice_is_serialized(core_type):
    generator = model().hex_mesh_generator(core_type=core_type)
    assert generator.to_fs()["core_type"] == core_type


def test_omitted_core_keeps_native_default():
    assert "core_type" not in model().hex_mesh_generator().to_fs()


def test_invalid_core_choice_is_rejected():
    with pytest.raises(ValueError, match="core_type"):
        model().hex_mesh_generator(core_type="tetrahedron").to_fs()
