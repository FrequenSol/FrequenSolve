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
    coords, attrs = j._prepare(p)
    assert attrs == {}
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
    coords, _ = replace(job(), shifts=shifts)._prepare(p)
    with h5py.File(p) as f:
        np.testing.assert_allclose(f["half_times"][:], [0.005, 0, -0.002] * 2)
        np.testing.assert_array_equal(f["half_steps"][:], [-1, 1])
    np.testing.assert_allclose(coords["offset_time"][1], [-0.005, 0, 0.002])
    assert coords["offset_time"][2]["sign_convention"] == "source_later"


def test_align_spectra_and_survey_axes(tmp_path):
    j = job()
    j.observed = j.observed.assign_coords(source=["A", "B"], receiver=[1, 2, 3])
    sig = xr.DataArray(
        [[1, 2], [3, 4]],
        dims=("frequency", "source"),
        coords={
            "source": ["A", "B"],
            "frequency": ("frequency", [10, 12], {"units": "Hz"}),
        },
    )
    j.signature = sig[::-1, ::-1].T
    j.weights = xr.DataArray(
        [1.5, 0.25], dims="frequency", coords={"frequency": j.observed.frequency[::-1]}
    )
    j.receiver_x = xr.DataArray(
        [[0, 20, 40], [0, 10, 50]],
        dims=("source", "receiver"),
        coords={"source": j.observed.source, "receiver": j.observed.receiver},
    )[::-1, ::-1].T
    file = tmp_path / "ordered.h5"
    j._prepare(file)
    with h5py.File(file) as f:
        np.testing.assert_array_equal(f["weight"][:], [0.25, 1.5])
        np.testing.assert_array_equal(f["signature"][:, :, 0], sig)
        np.testing.assert_array_equal(f["receiver"][:], [[1, 3, 5], [1, 2, 6]])
    j.signature = sig.assign_coords(frequency=[10, 14])
    with pytest.raises(ValueError, match="frequency labels"):
        j._prepare(tmp_path / "bad.h5")


@pytest.mark.parametrize("split", [True, False])
def test_shot_profile_damping_representations(tmp_path, split):
    j = job()
    coord = (
        {"laplace": ("frequency", [-0.25, -0.25])}
        if split
        else {"frequency": [10 - 0.25j, 12 - 0.25j]}
    )
    j.observed = j.observed.assign_coords(**coord)
    with pytest.raises(ValueError, match="undamped"):
        j._prepare(tmp_path / "damped.h5")


def test_float32_shot_coordinates_at_large_origin(tmp_path):
    x = (100000 + np.arange(1001) * 12.3).astype("f4")
    v = xr.DataArray(
        np.full((2, len(x)), 1500.0), dims=("z", "x"), coords={"z": [0.0, 5.0], "x": x}
    )
    j = replace(
        job(),
        velocity=v,
        source_x=v.x[[1, 300]],
        receiver_x=v.x[[0, 200, 400]],
        midpoints=v.x[[2, 400]],
        shifts=im.HalfShifts(time=[0]),
    )
    j._prepare(tmp_path / "float32.h5")
    with pytest.raises(ValueError, match="coincide"):
        replace(j, source_x=j.source_x + 1)._prepare(tmp_path / "offgrid.h5")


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


@pytest.mark.parametrize("pint", [False, True])
def test_pressure_and_sparse_ids_reach_output(tmp_path, monkeypatch, pint):
    j = job()
    obs = j.observed / 1000
    if pint:
        obs = obs * u.kPa
    else:
        obs.attrs["units"] = "kPa"
    labels = ["left", "center", "right"]
    axis = xr.DataArray([-10, 0, 10], dims="offset", coords={"offset": labels})
    j = replace(j, observed=obs, shifts=im.HalfShifts(x=axis))

    def solve(command, check):
        with h5py.File(command[-1]) as h:
            np.testing.assert_allclose(h["records"][..., 0], 3)
            np.testing.assert_allclose(h["records"][..., 1], 2)
        with h5py.File(command[-1] + ".image.h5", "x") as h:
            h["section"] = np.zeros((7, 9))
            h["gather"] = np.zeros((7, 3, 2))

    monkeypatch.setattr("frequensolve.imaging.shot_profile.subprocess.run", solve)
    result = j.run("solver", scratch=tmp_path)
    np.testing.assert_array_equal(result.gather.offset, labels)
    assert result.section.attrs["units"] == result.gather.attrs["units"] == "Pa"


def test_dense_geometry_validates_each_spatial_axis_once(tmp_path, monkeypatch):
    import frequensolve.imaging.shot_profile as module

    index = module._index
    calls = []

    def counted(h, step, name):
        calls.append(name)
        return index(h, step, name)

    monkeypatch.setattr(module, "_index", counted)
    shifts = im.HalfShifts(
        z=[5, -5],
        time=np.arange(101) * 0.001,
        x=[20, 0, -10],
        sign_convention="source_later",
    )
    path = tmp_path / "dense.h5"
    replace(job(), shifts=shifts)._prepare(path)
    assert len(calls) == 5
    with h5py.File(path) as h:
        ids = h["geometry"][:] - 1
        z, t, x = np.meshgrid(*(shifts.coords[d] for d in shifts.dims), indexing="ij")
        np.testing.assert_array_equal(h["half_steps"][:][ids] * 10, x.ravel())
        np.testing.assert_array_equal(h["depth_steps"][:][ids] * 5, z.ravel())
        np.testing.assert_allclose(h["half_times"][:], -t.ravel())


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


def test_pressure_signature_sets_product_units(tmp_path):
    j = job()
    path = tmp_path / "signature.h5"
    signature = xr.DataArray([1, 2], dims="frequency", attrs={"units": "kPa"})
    _, attrs = replace(
        j, observed=j.observed.assign_attrs(units="Pa"), signature=signature
    )._prepare(path)
    assert u.Unit(attrs["units"]) == u.Pa**2
    with h5py.File(path) as h:
        np.testing.assert_array_equal(h["signature"][:, 0, 0], [1000, 2000])
