import numpy as np
import pytest
import xarray as xr
from pint import DimensionalityError, UnitStrippedWarning

import frequensolve as fs

u = fs.ureg
pytestmark = pytest.mark.filterwarnings(
    f"error::{UnitStrippedWarning.__module__}.UnitStrippedWarning"
)


def test_surface_is_a_native_dataarray_with_units_on_both_axes():
    x = np.linspace(0, 2, 5) * u.km
    depth = np.arange(5) * u.m
    actual = fs.DataArray(depth, dims="x", coords={"x": x}, name="surface")
    expected = xr.DataArray(
        depth.magnitude,
        dims="x",
        coords={"x": ("x", x.magnitude, {"units": "km"})},
        attrs={"units": "m"},
        name="surface",
    )
    assert type(actual) is xr.DataArray
    xr.testing.assert_identical(actual, expected)
    assert actual.sel(x=1).item() == 2
    assert actual.dtype == depth.magnitude.dtype
    xr.testing.assert_identical(fs.DataArray(actual), expected)


def test_surface_serializes_like_an_explicitly_tagged_xarray():
    x = np.linspace(0, 2, 5)
    depths = np.linspace(0.2, 0.4, 5)
    explicit = xr.DataArray(
        depths, dims="x", coords={"x": ("x", x, {"units": "km"})}, attrs={"units": "km"}
    )
    compact = fs.DataArray(depths * u.km, dims=["x"], coords={"x": x * u.km})

    def model_payload(surface):
        model = fs.LayeredModel(name="example", dimension=2, x_limits=[0, 2] * u.km)
        model.add_surface(name="surface", depth=0 * u.m)
        model.add_layer(
            name="water",
            properties={"vp": 1500 * u.m / u.s, "rho": 1000 * u.kg / u.m**3},
        )
        model.add_surface(name="bottom", depth=surface)
        return model.to_fs()

    assert model_payload(compact) == model_payload(explicit)


def test_coordinate_tuples_and_explicit_units_convert_without_mutating_inputs():
    x = np.array([0, 0.5]) * u.km
    attrs = {"units": "m/s", "long_name": "P speed"}
    coord_attrs = {"units": "m", "axis": "X"}
    coords = {
        "x": ("station", x, coord_attrs, {"dtype": "float32"}),
        "shot": 2,
        "depth": 50 * u.m,
    }
    array = fs.DataArray([1, 2] * u.km / u.s, coords, "station", "vp", attrs)
    np.testing.assert_allclose(array, [1000, 2000])
    np.testing.assert_allclose(array.x, [0, 500])
    assert array.x.attrs == coord_attrs
    assert array.x.encoding["dtype"] == "float32"
    assert array.depth.attrs["units"] == "m"
    assert array.attrs == attrs
    assert array.shot.item() == 2
    assert coords["x"][1] is x
    assert x.units == u.km
    array.attrs["long_name"] = "Other"
    array.x.attrs["axis"] = "Y"
    assert attrs["long_name"] == "P speed"
    assert coord_attrs["axis"] == "X"


def test_mixed_dataset_uses_one_unit_per_variable_and_coordinate():
    section = fs.Dataset(
        {
            "vp": (("z", "x"), np.ones((2, 3)) * u.km / u.s, {"long_name": "P speed"}),
            "rho": ("z", [1, 2] * u.g / u.cm**3),
            "f": 10 * u.Hz,
            "id": ("x", [5, 6, 7]),
        },
        coords={"x": [0, 1, 2] * u.km, "z": [0, 100] * u.m},
        attrs={"title": "Section"},
    )
    assert type(section) is xr.Dataset
    assert section.attrs == {"title": "Section"}
    assert section.vp.attrs == {"units": "km/s", "long_name": "P speed"}
    assert section.rho.attrs == {"units": "g/cm^3"}
    assert section.f.attrs["units"] == "Hz"
    assert section.id.attrs == {}
    assert section.x.attrs["units"] == "km" and section.z.attrs["units"] == "m"
    assert section.vp.dims == ("z", "x")
    xr.testing.assert_identical(fs.Dataset({"vp": section.vp}), section.vp.to_dataset())


def test_sequence_of_coordinates_and_dimensionless_data():
    z, x = [0, 10] * u.m, [0, 1, 2] * u.km
    a = fs.DataArray(np.ones((2, 3)) * u.dimensionless, [z, x], ("z", "x"))
    assert a.attrs["units"] == "1"
    assert a.z.attrs["units"] == "m" and a.x.attrs["units"] == "km"
    np.testing.assert_array_equal(a.x, x.magnitude)


def test_plain_data_and_coordinate_only_constructors_match_xarray():
    plain = xr.DataArray([3, 4], dims="x", coords={"x": ["a", "b"]})
    xr.testing.assert_identical(
        fs.DataArray([3, 4], dims="x", coords=plain.coords), plain
    )
    xr.testing.assert_identical(
        fs.DataArray(dims="x", coords=plain.coords),
        xr.DataArray(dims="x", coords=plain.coords),
    )
    xr.testing.assert_identical(fs.DataArray(None), xr.DataArray(None))
    xr.testing.assert_identical(fs.Dataset(), xr.Dataset())


def test_conflicting_units_or_shapes_raise():
    with pytest.raises(DimensionalityError):
        fs.DataArray([1, 2] * u.km, attrs={"units": "s"})
    with pytest.raises(DimensionalityError):
        fs.Dataset(coords={"x": ("x", [0, 1] * u.m, {"units": "Hz"})})
    with pytest.raises(ValueError):
        fs.DataArray([0, 1] * u.km, dims="x", coords={"x": [0, 1, 2] * u.m})
