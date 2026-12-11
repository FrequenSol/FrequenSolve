"""Layered mesh generators take one count per axis; the vertical count sets the row target."""

import warnings

import pytest

import frequensolve as fs
from frequensolve.model.layered import LayeredModel

u = fs.ureg


def _two_layer_model(dimension=2):
    limits = {"y_limits": u.Quantity([0.0, 1000.0], "m")} if dimension == 3 else {}
    model = LayeredModel(
        dimension=dimension, x_limits=u.Quantity([0.0, 2000.0], "m"), **limits
    )
    model.add_surface(depth=0.0 * u.m, name="top")
    model.add_layer(name="upper", properties={"Vp": 1500.0 * u.m / u.s})
    model.add_surface(depth=300.0 * u.m, name="mid")
    model.add_layer(name="lower", properties={"Vp": 2500.0 * u.m / u.s})
    model.add_surface(depth=1000.0 * u.m, name="bottom")
    return model


@pytest.mark.parametrize(("dimension", "n"), [(2, [8, 6]), (3, [8, 4, 6])])
def test_vertical_count_reaches_the_solver_unchanged(dimension, n):
    model = _two_layer_model(dimension)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hex_n = model.hex_mesh_generator(n).to_fs()["n"]
        tet_n = model.tet_mesh_generator(n).to_fs()["n"]
    assert hex_n == n and tet_n == n


@pytest.mark.parametrize("dimension", [2, 3])
def test_default_counts_keep_one_row_per_layer(dimension):
    n = _two_layer_model(dimension).hex_mesh_generator().to_fs()["n"]
    assert n == [8] * (dimension - 1) + [1]


@pytest.mark.parametrize("n", [[8], [8, 4, 2]])
def test_counts_need_one_value_per_axis(n):
    with pytest.raises(ValueError, match=r"takes 2 counts, \[n_x, n_z\]"):
        _two_layer_model().hex_mesh_generator(n)


def test_counts_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        _two_layer_model().hex_mesh_generator([8, 0])
