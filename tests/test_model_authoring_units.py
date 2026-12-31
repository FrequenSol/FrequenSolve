"""Tabulated depths and sampling grids authored with units."""

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.units import ureg as u


def _model():
    return fs.LayeredModel(name="m", dimension=2, x_limits=[0.0, 2.5] * u.km)


def test_depth_curve_keeps_each_inputs_units():
    x = np.linspace(0.0, 2000.0, 5) * u.m
    depth = np.array([0.5, 0.45, 0.4, 0.45, 0.5]) * u.km

    curve = fs.depth_curve(x, depth)

    assert curve.dims == ("x",)
    np.testing.assert_allclose(curve.values, depth.magnitude)
    assert curve.attrs["units"] == "km"
    np.testing.assert_allclose(curve.coords["x"].values, x.magnitude)
    assert curve.coords["x"].attrs["units"] == "m"


def test_depth_curve_reads_bare_numbers_in_units_and_broadcasts_scalars():
    curve = fs.depth_curve([0.0, 100.0, 200.0], 50.0, units="m")

    np.testing.assert_allclose(curve.values, [50.0, 50.0, 50.0])
    assert curve.attrs["units"] == "m"
    assert curve.coords["x"].attrs["units"] == "m"
    bare = fs.depth_curve([0.0, 1.0], [0.2, 0.3])
    assert "units" not in bare.attrs


@pytest.mark.parametrize(
    "x, depth, message",
    [
        ([0.0, 1.0, 1.0] * u.km, [1.0, 1.0, 1.0] * u.km, "strictly increasing"),
        ([0.0, 1.0] * u.km, [1.0, 1.0, 1.0] * u.km, "shape"),
        ([0.0, 1.0] * u.s, [1.0, 1.0] * u.km, "length units"),
        ([0.0, np.nan] * u.km, [1.0, 1.0] * u.km, "finite"),
    ],
)
def test_depth_curve_rejects_invalid_curves(x, depth, message):
    with pytest.raises(ValueError, match=message):
        fs.depth_curve(x, depth)


def test_add_surface_tabulates_pint_depths_along_x():
    model = _model()
    x = np.linspace(0.0, 2.5, 6) * u.km
    model.add_surface(name="top", depth=0.0 * u.km)
    model.add_layer(name="rock", properties={"vp": 2.0 * u.km / u.s})
    model.add_surface(name="dome", x=x, depth=0.5 * u.km - 0.1 * u.km * (x / x[-1]))

    depth = model.surfaces["dome"].depth.darr
    np.testing.assert_allclose(depth.values, 0.5 - 0.1 * x.magnitude / 2.5)
    assert depth.attrs["units"] == "km"
    assert depth.coords["x"].attrs["units"] == "km"


def test_add_surface_tabulates_3d_depths_over_x_and_y():
    model = fs.LayeredModel(
        name="m3",
        dimension=3,
        x_limits=[0.0, 1.0] * u.km,
        y_limits=[0.0, 1.0] * u.km,
    )
    x = np.linspace(0.0, 1.0, 3) * u.km
    y = np.linspace(0.0, 1.0, 4) * u.km
    model.add_surface(name="top", x=x, y=y, depth=np.zeros((3, 4)) * u.m + 5 * u.m)

    depth = model.surfaces["top"].depth.darr
    assert depth.dims == ("x", "y")
    assert depth.attrs["units"] == "m"
    with pytest.raises(ValueError, match="shape"):
        model.add_surface(name="bad", x=x, y=y, depth=np.zeros((4, 3)) * u.m)


def test_add_surface_rejects_x_with_gridded_depths():
    model = _model()
    darr = fs.depth_curve([0.0, 1.0] * u.km, [0.1, 0.2] * u.km)
    with pytest.raises(TypeError, match="without x and y"):
        model.add_surface(name="s", x=[0.0, 1.0] * u.km, depth=darr)
    with pytest.raises(TypeError, match="y requires x"):
        model.add_surface(name="s", y=[0.0, 1.0] * u.km, depth=[0.1, 0.2] * u.km)


def _perturbable_model():
    model = _model()
    model.add_surface(name="top", depth=0.1 * u.km)
    model.add_layer(name="sed", properties={"vp": 2.0 * u.km / u.s})
    model.add_surface(name="bottom", depth=1.3 * u.km)
    return model


def test_sampling_grid_covers_the_model_at_the_requested_spacing():
    model = _perturbable_model()

    grid = model.sampling_grid(10 * u.m)

    assert grid.dims == ("x", "z")
    assert grid.coords["x"].attrs["units"] == "km"
    np.testing.assert_allclose(grid.x[[0, -1]], [0.0, 2.5])
    np.testing.assert_allclose(grid.z[[0, -1]], [0.1, 1.3])
    assert np.diff(grid.x.values).max() <= 0.01 + 1e-12
    assert grid.shape == (251, 121)
    assert not grid.values.any()

    per_axis = model.sampling_grid([100 * u.m, 0.5 * u.km], units="m")
    assert per_axis.coords["z"].attrs["units"] == "m"
    assert per_axis.shape == (26, 4)
    with pytest.raises(ValueError, match="2 spacings"):
        model.sampling_grid([1 * u.m] * 3)
    with pytest.raises(ValueError, match="positive"):
        model.sampling_grid(0 * u.m)


@pytest.mark.parametrize("x_limits", [[0.0, 1000.0], [0.0, 1.0] * u.km])
def test_sampling_grid_steps_tagged_depths_in_the_spacing_units(x_limits):
    model = fs.LayeredModel(dimension=2, x_limits=x_limits)
    model.add_surface(name="top", depth=0.0)  # zero needs no units
    model.add_layer(name="sed", properties={"vp": 2.0 * u.km / u.s})
    model.add_surface(name="bottom", depth=0.5 * u.km)

    grid = model.sampling_grid(100 * u.m)

    assert grid.shape == (11, 6)
    assert grid.coords["z"].attrs["units"] == "km"
    np.testing.assert_allclose(grid.z[[0, -1]], [0.0, 0.5])


def test_constant_layer_perturbation_needs_a_grid():
    model = _perturbable_model()
    with pytest.raises(ValueError, match="sampling_grid"):
        model.layers["sed"].perturb("vp", std=0.05, L0=[0.3, 0.05], seed=3)

    model.layers["sed"].perturb(
        "vp", std=0.05, L0=[0.3, 0.05], grid=model.sampling_grid(20 * u.m), seed=3
    )

    vp = model.layers["sed"].properties["vp"].darr
    assert vp.shape == (126, 61)
    assert 0.02 < float(vp.std() / vp.mean()) < 0.08
