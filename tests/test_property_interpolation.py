"""Spatial sampling rules on labelled material arrays and solver descriptors."""

import json

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs

u = fs.ureg


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "method, expected",
    [
        ("floor", [1, 1, 1, 1, 3, 3, 3, 8, 8]),
        ("ceiling", [1, 1, 3, 3, 3, 8, 8, 8, 8]),
        ("nearest", [1, 1, 1, 3, 3, 3, 8, 8, 8]),
        ("linear", [1, 1, 2, 2.9, 3, 5.5, 7, 8, 8]),
    ],
)
def test_sampling_uses_physical_order(
    method: str, expected: list[float], reverse: bool
) -> None:
    data = fs.DataArray(
        [1, 3, 8] * u.S / u.m,
        dims="depth",
        coords={"depth": [0, 2, 7] * u.km},
        attrs={"interpolation": method},
    )
    if reverse:
        data = data[::-1]
    query = [-1, 0, 1, 1.9, 2, 4.5, 6, 7, 10]
    grid = fs.DataArray(
        np.zeros(len(query)), dims="depth", coords={"depth": query * u.km}
    )
    prop = fs.Property(data)
    payload = json.loads(json.dumps(prop.to_fs()))
    assert payload["interpolation"] == method
    for field in (prop, fs.Property.from_value(payload)):
        values = field.get(grid)
        np.testing.assert_allclose(values, expected)
        np.testing.assert_array_equal(values.depth, query)


@pytest.mark.parametrize("lateral", ["linear", "bezier"])
def test_independent_axis_methods_and_paired_points(lateral: str) -> None:
    rules = {"depth": "floor", "longitude": lateral}
    data = fs.DataArray(
        np.array([[1, 3, 5], [10, 30, 50]]) * u.S / u.m,
        dims=("depth", "longitude"),
        coords={"depth": [0, 10] * u.km, "longitude": [0, 1, 2] * u.deg},
        attrs={"interpolation": rules},
    )
    earth = fs.EarthModel.prem(max_depth=50, conductivity=data)
    points = dict(latitude=0, longitude=[0.5, 1.5, 2], depth=[9, 10, 15])
    np.testing.assert_allclose(
        earth.sample("conductivity", **points).magnitude, [2, 40, 50]
    )
    grid = xr.DataArray(
        np.zeros((2, 2)), coords={"depth": [1, 20], "longitude": [0.25, 1.5]}
    )
    np.testing.assert_allclose(fs.Property(data).get(grid), [[1.5, 4.0], [15.0, 40.0]])
    restored = fs.EarthModel.from_fs(json.loads(json.dumps(earth.to_fs())))
    assert restored.conductivity.attrs["interpolation"] == rules
    np.testing.assert_allclose(
        restored.sample("conductivity", **points).magnitude, [2, 40, 50]
    )


def test_unspecified_axes_are_linear_and_singletons_are_constant() -> None:
    field = xr.DataArray(
        [[2, 6]],
        coords={"z": [0], "x": [-2, 2]},
        attrs={"interpolation": {"z": "ceiling"}},
    )
    grid = xr.DataArray(
        [0, 0, 0], dims="p", coords={"z": ("p", [-1, 0, 1]), "x": ("p", [-2, 0, 2])}
    )
    np.testing.assert_allclose(fs.Property(field).get(grid), [2, 4, 6])


@pytest.mark.parametrize(
    "invalid", ["ceil", "previous", "next", {"lat": "linear"}, {"z": "low"}, None]
)
def test_reject_invalid_rules(invalid: object) -> None:
    with pytest.raises(ValueError, match="interpolation"):
        fs.Property(
            xr.DataArray([1, 3], coords={"z": [0, 1]}, attrs={"interpolation": invalid})
        )


def test_array_attrs_are_authoritative_after_edits() -> None:
    prop = fs.Property(
        fs.DataArray(
            [0, 1],
            dims="x",
            coords={"x": [0, 1000] * u.m},
            attrs={"interpolation": "floor"},
        )
    )
    grid = fs.DataArray([0, 0], dims="x", coords={"x": [0.25, 0.75] * u.km})
    np.testing.assert_array_equal(prop.get(grid), [0, 0])
    prop.data.attrs["interpolation"] = "ceiling"
    values = prop.get(grid)
    np.testing.assert_array_equal(values, [1, 1])
    np.testing.assert_array_equal(values.x, grid.x)
    assert prop.to_fs()["interpolation"] == "ceiling"


def test_decimal_midpoint_chooses_lower_coordinate() -> None:
    data = xr.DataArray(
        [3, 1], coords={"x": [0.3, 0.1]}, attrs={"interpolation": "nearest"}
    )
    grid = xr.DataArray([0], coords={"x": [0.2]})
    np.testing.assert_array_equal(fs.Property(data).get(grid), [1])
