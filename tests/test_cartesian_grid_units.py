"""CartesianGrid stores Pint bounds as plain values with their recorded units."""

import json

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.model.representation import CartesianGridRepresentation

u = fs.ureg


def test_quantity_bounds_keep_their_units_and_serialize():
    grid = CartesianGrid(n=[3, 2], x0=[0, 0] * u.km, x1=[1, 0.5] * u.km)
    assert grid.units == "km"
    assert grid.x0 == [0.0, 0.0] and grid.x1 == [1.0, 0.5]
    assert grid.dx == [0.5, 0.5]
    payload = json.loads(json.dumps(grid.to_fs()))
    assert payload["units"] == "km"
    restored = CartesianGrid.from_fs(payload)
    assert restored == grid and restored.units == "km"
    np.testing.assert_allclose(grid.as_xarray().coords["x"].values, [0, 0.5, 1])


def test_mixed_length_units_convert_to_one_unit():
    grid = CartesianGrid(n=[3, 2], x0=[0 * u.m, 0 * u.m], x1=[1 * u.km, 500 * u.m])
    assert grid.units == "m"
    assert grid.x1 == [1000.0, 500.0]
    explicit = CartesianGrid(n=[3, 2], x0=[0, 0] * u.km, x1=[1, 0.5] * u.km, units="m")
    assert explicit.units == "m" and explicit.x1 == [1000.0, 500.0]
    # Plain values use the units of the quantities, as plain values use ``units``.
    plain = CartesianGrid(n=[3, 2], x0=[0, 0], x1=[1, 0.5] * u.km)
    assert plain.units == "km" and plain.x1 == [1.0, 0.5]


def test_axes_of_different_dimensionality_record_per_axis_units():
    grid = CartesianGrid(
        n=[3, 2], x0=[0 * u.m, 0 * u.rad], x1=[1 * u.km, 1 * u.rad], dims=["r", "theta"]
    )
    assert grid.units == ["m", "rad"]
    assert grid.x1 == [1000.0, 1.0]
    with pytest.raises(ValueError, match="'rad' do not fit length axis 'y'"):
        CartesianGrid(
            n=[2, 2, 2], x0=[0 * u.m, 0 * u.rad, 0], x1=[1 * u.m, 1 * u.rad, 1]
        )


def test_plain_grids_are_unchanged():
    grid = CartesianGrid(n=[3, 2], x0=[0, 0], x1=[1, 0.5], units="km")
    assert grid.x0 == [0, 0] and grid.units == "km"
    assert CartesianGrid(n=[2], x0=[0.0], dx=[1.0]).units is None


def test_grid_representation_samples_quantity_grids():
    grid = CartesianGrid(n=[3, 2], x0=[0, 0] * u.km, x1=[1, 0.5] * u.km)
    representation = CartesianGridRepresentation(grid)
    operator = representation.sampling_operator(representation.node_context)
    np.testing.assert_allclose(operator.toarray(), np.eye(representation.size))
