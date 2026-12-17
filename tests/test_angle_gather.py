"""Analytic tests for the release angle conventions."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.units import ureg as u


@pytest.mark.parametrize("axis", ["time", "x"])
def test_half_angle_and_direction(axis):
    z = np.arange(401)
    h = np.arange(-30, 31.0)
    tau = h * 0.001
    # A 45 degree event and a 60 degree event at a common 200 m intercept.
    if axis == "time":
        shift = tau
        center = 200 - 1000 * 1.25 * tau / 0.5
        angle = 60
        kw = dict(velocity=1 * u.km / u.s, slope=0.75)
    else:
        shift = h
        center = 200 + h
        angle = 45
        kw = {}
    vals = np.exp(-(((z[:, None] - center) / 2) ** 2))
    da = xr.DataArray(
        vals, dims=("z", "offset_" + axis), coords={"z": z, "offset_" + axis: shift}
    )
    angles = np.arange(71) * u.deg
    out = im.angle_gather(da, axis=axis, angles=angles, **kw)
    assert out.isel(z=200).idxmax("angle").item() == angle
    assert out.sel(angle=angle).idxmax("z").item() == 200
    paired = da.rename({"offset_" + axis: "offset"}).assign_coords(
        {"offset_" + axis: ("offset", shift), "offset_z": ("offset", np.zeros_like(h))}
    )
    sparse = xr.concat(
        [paired, paired.isel(offset=[0]).assign_coords(offset_z=("offset", [5]))],
        dim="offset",
    )
    np.testing.assert_allclose(
        im.angle_gather(sparse, axis=axis, angles=angles, **kw), out
    )


def test_angle_axis_and_support():
    a = xr.DataArray(
        np.ones((3, 2, 3, 3)),
        dims=("z", "midpoint", "offset_x", "offset_time"),
        coords={
            "z": [0, 10, 20],
            "offset_x": [-1, 0, 1],
            "offset_time": [-0.001, 0, 0.001],
        },
    )
    a[:, 1, :, :] = np.nan
    out = im.angle_gather(
        a,
        axis="time",
        velocity=xr.DataArray([1500, 1600, 1700], dims="z"),
        angles=[0, 45],
    )
    assert np.isnan(out[:, 1]).all()
    assert np.all(out[1, 0] == 3)
    with pytest.raises(ValueError, match="nonnegative"):
        im.angle_gather(a, axis="time", angles=[-5], velocity=1500)
    with pytest.raises(ValueError, match="velocity"):
        im.angle_gather(a, axis="time", angles=[30])


def test_angle_gather_uses_physical_time_and_profile_coordinates():
    z = np.arange(101.0)
    tau = np.arange(-8, 9) * 0.001
    event = np.exp(-(((z[:, None] - (50 - 2000 * tau)) / 2) ** 2))
    img = xr.DataArray(
        event,
        dims=("z", "offset_time"),
        coords={"z": ("z", z, {"units": "m"}), "offset_time": tau},
        attrs={"units": "Pa^2"},
    )
    profile = xr.DataArray(
        np.ones_like(z),
        dims="z",
        coords={"z": ("z", z / 1000, {"units": "km"})},
        attrs={"units": "km/s"},
    )
    reversed_time = img.assign_coords(
        offset_time=(
            "offset_time",
            -tau * 1000,
            {"units": "ms", "sign_convention": "source_later"},
        )
    )
    kw = dict(axis="time", angles=[0, 30, 60])
    ref = im.angle_gather(img, velocity=1000, **kw)
    assert ref.attrs["units"] == "Pa^2"
    assert ref.sel(z=50).idxmax().item() == 60
    out = im.angle_gather(
        reversed_time.expand_dims(offset_x=np.arange(-0.3, 0.31, 0.1)),
        velocity=profile[::-1],
        **kw,
    )
    xr.testing.assert_allclose(ref, out)
    with pytest.raises(ValueError, match="include zero"):
        im.angle_gather(
            img.expand_dims(offset_x=[-0.1, 0.01, 0.1]), velocity=profile, **kw
        )


@pytest.mark.parametrize("sign", [-1, 1])
def test_rounded_lag_only_clamps_near_depth_boundary(sign):
    def center(lag):
        image = xr.DataArray(
            [[10.0, 0.0], [20.0, 1.0], [30.0, 2.0]],
            dims=("z", "offset_time"),
            coords={"z": [0.0, 6.0, 12.0], "offset_time": [sign * lag, 0.0]},
        )
        return im.angle_gather(image, axis="time", velocity=1500, angles=[0.0]).values[
            1, 0
        ]

    assert center(float(np.float32(0.004))) == (11 if sign == 1 else 31)
    assert center(0.0041) == 1


def _direct(panel, z, h, angle):
    stack = np.zeros_like(z)
    count = np.zeros(z.shape, int)
    for trace, shift in zip(panel.T, h):
        query = z + shift * np.tan(np.deg2rad(angle))
        v = np.interp(query, z, trace, left=np.nan, right=np.nan)
        stack += np.nan_to_num(v)
        count += np.isfinite(v)
    stack[count == 0] = np.nan
    return stack, count


@pytest.mark.parametrize("axis", ["x", "time"])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("sparse", [False, True])
def test_angle_adjoint_with_cuts_and_incomplete_support(axis, reduction, sparse):
    rng = np.random.default_rng(77)
    z = np.array([0.0, 8.0, 11.0, 16.0, 24.0, 31.0])
    h = np.array([-12.0, -7.0, 0.0, 3.0, 6.0, 11.0])
    t = h * 1.0e-3
    a = rng.normal(size=(2, 9, len(z), len(h)))
    a[0, 0, :, :] = np.nan
    a[1, 1, :, 0] = np.nan
    a[1, 5, 1, 2] = np.nan
    key = "offset_" + axis
    offsets = "offset_time" if axis == "x" else "offset_x"
    shift = h if axis == "x" else t
    image = xr.DataArray(
        a, dims=("shot", "x", "z", key), coords={"x": np.arange(9), "z": z, key: shift}
    )
    if sparse:
        image = image.rename({key: "offset"}).assign_coords(
            {key: ("offset", shift), offsets: ("offset", [0, 0, 0, 0, 0, 1.0])}
        )
    else:
        image = image.expand_dims({offsets: [0.0, 1.0]})
    image = image.transpose("z", ..., "shot")
    kw = dict(axis=axis, reduction=reduction)
    if axis == "time":
        kw.update(
            velocity=xr.DataArray(
                np.linspace(1100, 1800, len(z)), dims="z", coords={"z": z}
            ),
            slope=0.25,
        )
        image.coords[key].attrs["sign_convention"] = "source_later"
    angles = np.arange(0, 61, 15.0)
    out = im.angle_gather(image, angles=angles, include_fold=True, **kw)
    assert np.array_equal(out.fold == 0, out.isnull())
    dual = xr.DataArray(rng.normal(size=out.shape), dims=out.dims, coords=out.coords)
    g = im.angle_gather_adjoint(
        dual.isel(x=slice(None, None, -1)).transpose(), image, **kw
    )
    assert g.dims == image.dims and np.isfinite(g).all()
    assert (g.isel({"offset" if sparse else offsets: -1}) == 0).all()
    np.testing.assert_allclose(
        (out * dual).sum(), (image * g).sum(), rtol=1e-12, atol=1e-12
    )
    assert (g.where(image.isnull(), 0) == 0).all()


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_plan_and_streamed_angle_match_independent_reference(monkeypatch, reduction):
    from importlib import import_module

    kernel = import_module("frequensolve.imaging.angle_gather")
    rng = np.random.default_rng(5)
    z = np.r_[0.0, 10.0, 15.0, 23.0, 25.0, 30.0, 37.0, 40.0]
    h = np.arange(-9.0, 10.0, 3.0)
    angles = np.array([-40.0, -13.0, 0.0, 20.0, 40.0])
    panel = rng.normal(size=(13, len(z), len(h)))
    panel[0, :, :] = np.nan
    panel[1:3, :, [0, 3]] = np.nan
    image = xr.DataArray(
        panel,
        dims=("x", "z", "offset_x"),
        coords={"x": np.arange(13), "z": z, "offset_x": h},
    )
    kw = dict(axis="x", reduction=reduction)
    actual = im.angle_gather(image, angles=angles, include_fold=True, **kw)
    for ix, p in enumerate(panel):
        for j, angle in enumerate(angles):
            expected, count = _direct(p, z, h, angle)
            if reduction == "mean":
                expected = expected / np.maximum(1, count)
            np.testing.assert_allclose(actual[ix, :, j], expected, atol=1e-12)
            np.testing.assert_array_equal(actual.fold[ix, :, j], count)
    dual = actual.copy(data=rng.normal(size=actual.shape))
    adj = im.angle_gather_adjoint(dual, image, **kw)
    np.testing.assert_allclose((dual * actual).sum(), (adj * image).sum(), rtol=1e-12)
    monkeypatch.setattr(kernel, "_MAX_PLAN_ENTRIES", 0)
    monkeypatch.setattr(kernel, "_TILE_ELEMENTS", 1)
    streamed = im.angle_gather(image, angles=angles, include_fold=True, **kw)
    xr.testing.assert_allclose(streamed, actual)
    xr.testing.assert_allclose(im.angle_gather_adjoint(dual, image, **kw), adj)


def test_angle_adjoint_rejects_mismatched_coordinates_and_normalization():
    image = xr.DataArray(
        np.ones((3, 2)),
        dims=("z", "offset_x"),
        coords={"z": [0.0, 10.0, 20.0], "offset_x": [0.0, 10.0]},
    )
    out = im.angle_gather(image, axis="x", angles=[0, 30], reduction="mean")
    with pytest.raises(ValueError, match="reduction"):
        im.angle_gather_adjoint(out, image, axis="x")
    with pytest.raises(ValueError, match="Coordinate"):
        im.angle_gather_adjoint(
            out.assign_coords(z=[0.0, 11.0, 20.0]), image, axis="x", reduction="mean"
        )
    with pytest.raises(ValueError, match="distinct"):
        im.angle_gather(
            image.assign_coords(offset_x=[1.0, 1.0]), axis="x", angles=[0.0]
        )
