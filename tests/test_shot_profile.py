"""One-way imaging geometry, source spectra and local angle decomposition."""

from dataclasses import replace

import h5py
import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.units import ureg as u


def job():
    v = xr.DataArray(
        np.full((7, 9), 1.5),
        dims=("z", "x"),
        coords={
            "x": ("x", np.arange(9) * 0.010, {"units": "km"}),
            "z": ("z", np.arange(7) * 5, {"units": "m"}),
        },
        attrs={"units": "km/s"},
    )
    obs = xr.DataArray(
        np.full((2, 2, 3), 3 + 2j),
        dims=("frequency", "source", "receiver"),
        coords={"frequency": ("frequency", [0.01, 0.012], {"units": "kHz"})},
    )
    return im.ShotProfileJob(
        velocity=v,
        observed=obs,
        source_x=[0.01, 0.03] * u.km,
        receiver_x=[0, 20, 40] * u.m,
        midpoints=[20, 40] * u.m,
        shifts=im.HalfShifts.cuts(
            x=[-10, 0, 10] * u.m, time=[-5, 0, 5] * u.ms, z=[-5, 0, 5] * u.m
        ),
    )


def test_native_request(tmp_path):
    p = tmp_path / "shot.h5"
    j = replace(job(), signature=[1 + 2j, 3 - 4j])
    coords = j._prepare(p)
    with h5py.File(p) as f:
        assert f["records"].shape == (2, 2, 3, 2)
        np.testing.assert_array_equal(f["signature"][:, 0, :], [[1, 2], [3, -4]])
        np.testing.assert_array_equal(f["source"][:], [2, 4])
        np.testing.assert_array_equal(f["receiver"][:], [[1, 3, 5], [1, 3, 5]])
        np.testing.assert_array_equal(f["midpoints"][:], [3, 5])
        assert f["dx"][()] == 10
        assert np.all(f["velocity"][:] == 1500)
        np.testing.assert_allclose(f["frequency"][:], [10, 12])
        g = f["geometry"][:] - 1
        assert len(g) == 7 and len(np.unique(g)) == 5
        np.testing.assert_array_equal(f["half_steps"][:][g] * 10, coords["offset_x"][1])
        np.testing.assert_array_equal(f["depth_steps"][:][g] * 5, coords["offset_z"][1])
        np.testing.assert_allclose(f["half_times"][:], [0, 0, 0, -0.005, 0.005, 0, 0])


@pytest.mark.parametrize(
    "change,msg",
    [
        (dict(source_x=[10, 22]), "coincide"),
        (dict(receiver_x=[0, 20]), "Geometry"),
        (dict(shifts=im.HalfShifts(z=[0, 3])), "sample grid"),
        (dict(shifts=im.HalfShifts(y=[0, 10])), "support x"),
        (dict(shifts=im.HalfShifts(x=[0, 50])), "support"),
        (dict(weights=[1 + 1j, 1]), "real"),
        (dict(signature=[1, 2, 3]), "signature"),
        (dict(references=0), "reference"),
    ],
)
def test_invalid_request(change, msg, tmp_path):
    with pytest.raises(ValueError, match=msg):
        replace(job(), **change)._prepare(tmp_path / "bad.h5")


def test_water_redatuming(tmp_path):
    j = job()
    j.velocity["z"] = [0, 500, 505, 510, 515, 520, 525]
    with pytest.raises(ValueError, match="uniformly sampled"):
        j._prepare(tmp_path / "bad.h5")
    replace(j, shifts=im.HalfShifts(time=[0]))._prepare(tmp_path / "good.h5")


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


def test_shot_sign_convention(tmp_path):
    shifts = im.HalfShifts(
        x=[-10, 10], time=[-5, 0, 2] * u.ms, sign_convention="source_later"
    )
    p = tmp_path / "sign.h5"
    coords = replace(job(), shifts=shifts)._prepare(p)
    with h5py.File(p) as f:
        np.testing.assert_allclose(f["half_times"][:], [0.005, 0, -0.002] * 2)
        np.testing.assert_array_equal(f["half_steps"][:], [-1, 1])
    np.testing.assert_allclose(coords["offset_time"][1], [-0.005, 0, 0.002])
    assert coords["offset_time"][2]["sign_convention"] == "source_later"
