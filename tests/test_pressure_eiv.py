"""Numerical checks for dense and sparse cross-correlations of sampled pressure."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.units import ureg


def fields(**axes):
    rng = np.random.default_rng(42)
    shape = tuple(len(x) for x in axes.values())

    def field():
        a = rng.standard_normal(shape)
        if "frequency" in axes:
            a = a + 1j * rng.standard_normal(shape)
        return xr.DataArray(a, dims=list(axes), coords=axes)

    return field(), field()


def test_joint_cartesian_3d_sign_units_weights_and_axis_order():
    s, r = fields(z=[0, 5, 10], frequency=[2, 9], y=[10, 20, 30], x=[2, 4, 6])
    w = np.array([1, 0.75])
    shifts = im.HalfShifts(time=[-5, 2] * ureg.ms, y=[-10, 10], x=2, z=-5)
    v = im.pressure_eiv(
        s, r.transpose(), shifts, midpoints={"x": 4, "y": 20, "z": 5}, weights=w
    )
    assert v.dims == ("z", "y", "x", "offset_time", "offset_y", "offset_x", "offset_z")
    assert v.shape == (1, 1, 1, 2, 2, 1, 1)
    assert v.offset_time.attrs["units"] == "s"
    for j, h in enumerate([-10, 10]):
        for i, t in enumerate([-0.005, 0.002]):
            expected = sum(
                (
                    weight
                    * np.conj(s.sel(x=2, y=20 - h, z=10, frequency=f).item())
                    * r.sel(x=6, y=20 + h, z=0, frequency=f).item()
                    * np.exp(4j * np.pi * f * t)
                ).real
                for f, weight in zip([2, 9], w)
            )
            assert v.values[0, 0, 0, i, j, 0, 0] == pytest.approx(expected)


def test_meridional_and_no_negative_radius():
    s, r = fields(frequency=[5, 10], z=[100, 50, 0], r=[0, 0.1, 0.2, 0.3])
    for a in s, r:
        a.r.attrs["units"] = "km"
    v = im.pressure_eiv(s, r, im.HalfShifts(r=[100, 0], z=50))
    assert np.isnan(v.sel(offset_r=100, r=[0, 0.3])).all()
    assert np.isnan(v.sel(z=[0, 100])).all()
    expected = np.vdot(s.sel(r=0, z=0), r.sel(r=0.2, z=100)).real
    assert v.sel(offset_r=100, z=50, r=0.1).item() == pytest.approx(expected)
    assert np.isfinite(v.sel(offset_r=0, z=50, r=0))
    with pytest.raises(ValueError, match="do not match"):
        im.pressure_eiv(s, r, im.HalfShifts(x=0))


def test_offsets_preserve_order_and_reuse_a_spatial_pair():
    s, r = fields(x=np.arange(7), frequency=[2, 3, 4], z=np.arange(4))
    table = [(1, 0.1), (-1, 0), (1, 0), (1, 0.1)]
    spec = im.HalfShifts.offsets(table, dims=("x", "time"))
    points = {"x": [4, 1], "z": slice(1, 2)}
    v = im.pressure_eiv(s, r, spec, midpoints=points)
    full = im.pressure_eiv(s, r, im.HalfShifts(x=[-1, 1], time=[0, 0.1]))
    assert v.dims == ("x", "z", "offset")
    assert v.shape == (2, 2, 4)
    np.testing.assert_equal(v.x.values, [4, 1])
    for i, (h, t) in enumerate(table):
        assert v.offset_x[i] == h and v.offset_time[i] == t
        np.testing.assert_allclose(
            v.isel(offset=i), full.sel(offset_x=h, offset_time=t, **points)
        )


def test_flat_reflector_cuts():
    hx = np.arange(-400, 400, 10)
    tau = np.arange(-80, 80) * 0.0025
    assert im.HalfShifts(x=hx, time=tau).shape == (80, 160)
    req = im.HalfShifts.cuts(x=hx, time=tau)
    assert req.shape == (239,)
    s, r = fields(x=np.arange(-400, 410, 10), frequency=[5, 11])
    v = im.pressure_eiv(s, r, req, midpoints={"x": 0})
    for name, values, other in [("x", hx, "time"), ("time", tau, "x")]:
        single = im.pressure_eiv(
            s, r, im.HalfShifts(**{name: values}), midpoints={"x": 0}
        )
        cut = v.isel(offset=v["offset_" + other] == 0).sortby("offset_" + name)
        np.testing.assert_allclose(cut, single)
    assert (v.offset_x * v.offset_time == 0).all()


def test_transient_and_rfft_agree_with_joint_signed_shifts():
    # Padding prevents circular correlation. A lag of half a timestep gives
    # one full sample of delay. DC and Nyquist carry half the interior weight.
    s, r = fields(x=np.arange(6), time=np.arange(10) * 0.004)
    shifts = im.HalfShifts(x=[-1, 0, 1], time=[-0.006, 0, 0.002, 0.022])
    v = im.pressure_eiv(s, r, shifts)
    assert v.sel(x=3, offset_x=1, offset_time=0.002).item() == pytest.approx(
        s.values[2, :-1] @ r.values[4, 1:]
    )
    assert v.sel(x=3, offset_x=-1, offset_time=-0.006).item() == pytest.approx(
        s.values[4, 3:] @ r.values[2, :-3]
    )
    assert v.sel(x=3, offset_time=0.022).sum() == 0

    def spectrum(a):
        return xr.DataArray(
            np.fft.rfft(a.values, n=32),
            dims=["x", "frequency"],
            coords={"frequency": np.fft.rfftfreq(32, 0.004), "x": a.x},
        )

    w = np.ones(17) / 16
    w[[0, -1]] *= 0.5
    freq = im.pressure_eiv(spectrum(s), spectrum(r), shifts, weights=w)
    xr.testing.assert_allclose(v, freq, atol=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: im.HalfShifts(x=[]),
        lambda: im.HalfShifts(x=("offset", [0]), y=[1]),
        lambda: im.HalfShifts(frequency=0),
        lambda: im.HalfShifts(time=[0, 0]),
        lambda: im.HalfShifts.offsets([[1, 2]], dims=["x"]),
        lambda: im.HalfShifts.offsets([[1, 2]], dims=["x", "x"]),
        lambda: im.HalfShifts.offsets([[np.nan]], dims=["x"]),
    ],
)
def test_invalid_spec(bad):
    with pytest.raises(ValueError):
        bad()


def test_reject_off_grid_missing_or_misaligned_axes():
    s, r = fields(x=[0, 2, 4], time=[0, 0.01, 0.02])
    for bad in ({"x": 1}, {"time": 0.002}, {"y": 0}):
        with pytest.raises(ValueError):
            im.pressure_eiv(s, r, im.HalfShifts(**bad))
    zero = im.HalfShifts(x=0)
    for bad_r in (
        r.assign_coords(x=[0, 2, 3]),
        r.assign_coords(time=[0, 0.01, 0.03]),
        r.drop_vars("x"),
    ):
        with pytest.raises(ValueError):
            im.pressure_eiv(s, bad_r, zero)
    with pytest.raises(ValueError, match="nonnegative"):
        m = s.rename(x="r").assign_coords(r=[-1, 1, 3])
        im.pressure_eiv(m, m, im.HalfShifts(r=0))


def test_windowed_cut_matches_direct_signed_sum_at_each_valid_pixel():
    s, r = fields(time=np.arange(7), x=np.arange(12), z=np.arange(8))
    shifts = im.HalfShifts.offsets(
        [(2, 1, 0), (-2, -1, 0), (1, 0, 0.5)], dims=("x", "z", "time")
    )
    image = im.pressure_eiv(
        s, r, shifts, midpoints={"x": slice(1, 5), "z": slice(2, 4)}
    )
    for i, x in enumerate(range(1, 6)):
        for j, z in enumerate(range(2, 5)):
            for k, (hx, hz, delay) in enumerate([(2, 1, 0), (-2, -1, 0), (1, 0, 1)]):
                val = image.values[i, j, k]
                if x < abs(hx):
                    assert np.isnan(val)
                    continue
                expected = sum(
                    s.values[t, x - hx, z - hz] * r.values[t + delay, x + hx, z + hz]
                    for t in range(7 - delay)
                )
                assert val == pytest.approx(expected)


def test_selected_midpoints_agree_with_summed_frequency_batches():
    s, r = fields(z=np.arange(6), x=np.arange(8), frequency=[0.8, 1.2, 1.6, 2.0])
    req = im.HalfShifts.cuts(x=[-1, 0, 1], time=[-0.01, 0, 0.01])
    result = im.pressure_eiv(s, r, req)
    parts = [
        im.pressure_eiv(
            s.isel(frequency=k), r.isel(frequency=k), req, midpoints={"x": 3}
        )
        for k in (slice(2), slice(2, 4))
    ]
    xr.testing.assert_allclose(sum(parts), result.sel(x=[3]))


@pytest.mark.parametrize("domain", ["frequency", "time"])
def test_sign_convention_preserves_labels_and_reverses_only_time(domain):
    axis = np.arange(25) * 0.001 if domain == "time" else np.array([1.0, 9.0, 26.0])
    s, r = fields(x=np.arange(7), **{domain: axis})
    times = np.array([-3.0, 0.0, 1.0]) * ureg.ms
    reverse = im.HalfShifts(x=[-1, 1], time=times, sign_convention="source_later")
    default = im.HalfShifts(x=[-1, 1], time=-times)
    a = im.pressure_eiv(s, r, reverse)
    b = im.pressure_eiv(s, r, default)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a.offset_time, [-0.003, 0, 0.001])
    assert a.offset_time.attrs["sign_convention"] == "source_later"
    assert b.offset_time.attrs["sign_convention"] == "receiver_later"
    assert not np.allclose(
        a.sel(x=3), im.pressure_eiv(s, r, im.HalfShifts(x=[-1, 1], time=times)).sel(x=3)
    )


def test_native_times_for_sparse_rows_and_cuts():
    from frequensolve.imaging._extended_result import plan

    axes = {"x": xr.DataArray(np.arange(7.0), dims="x")}
    shifts = im.HalfShifts.offsets(
        [(1, 0.002), (-1, 0.003), (1, -0.001), (1, 0.002)],
        dims=("x", "time"),
        sign_convention="source_later",
    )
    native = plan(axes, {}, shifts, None)
    assert native["half_steps"] == [1, -1]
    assert native["counts"] == [3, 1]
    assert native["half_times"] == [-0.002, 0.001, -0.002, -0.003]
    cuts = im.HalfShifts.cuts(
        {"x": [1, 0], "time": [0.002, 0, -0.003]}, sign_convention="source_later"
    )
    assert plan(axes, {}, cuts, None)["half_times"] == [0, 0, -0.002, 0.003]
    np.testing.assert_array_equal(cuts.coords["time"], [0, 0, 0.002, -0.003])
    with pytest.raises(ValueError, match="sign_convention"):
        im.HalfShifts(time=[0.01], sign_convention="other")
