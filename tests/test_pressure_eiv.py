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


def test_laplace_bins_must_match_and_time_shifts_require_real_frequencies():
    a, b = fields(x=[0, 1], frequency=[1, 4])
    damped = {"laplace": ("frequency", [-0.1, -0.2])}
    zero = im.HalfShifts(time=[0])
    with pytest.raises(ValueError, match="Laplace"):
        im.pressure_eiv(a.assign_coords(**damped), b, zero)
    with pytest.raises(ValueError, match="undamped"):
        im.pressure_eiv(
            a.assign_coords(**damped),
            b.assign_coords(**damped),
            im.HalfShifts(time=[0.1]),
        )
    xr.testing.assert_allclose(
        im.pressure_eiv(a.assign_coords(**damped), b.assign_coords(**damped), zero),
        im.pressure_eiv(a, b, zero),
    )


@pytest.mark.parametrize(
    "points, offsets, expected",
    [
        ([1022, 1, 1], [0, 1], [0, 0, 63, 63]),
        ([512], [0, 496], [1, 32, 32, 63]),
        ([511, 512], [0, 496], [0, 1, 31, 31, 32, 32, 62, 63]),
        ([512], [0, 1200], [32, 32]),
        ([512], [-496], [1, 63]),
    ],
)
def test_sparse_pressure_reads_only_donor_chunks(points, offsets, expected):
    da = pytest.importorskip("dask.array")
    import dask

    reads = []

    def read(j):
        reads.append(j)
        return np.ones((16, 2))

    blocks = [
        da.from_delayed(dask.delayed(read, pure=False)(j), (16, 2), float)
        for j in range(64)
    ]
    a = xr.DataArray(
        da.concatenate(blocks),
        dims=("x", "frequency"),
        coords={"x": np.arange(1024), "frequency": [1.0, 2.0]},
    )
    with dask.config.set(scheduler="synchronous"):
        result = im.pressure_eiv(
            a, a, im.HalfShifts(x=offsets), midpoints={"x": points}
        )
    values = [
        [2.0 if abs(h) <= p < 1024 - abs(h) else np.nan for h in offsets]
        for p in points
    ]
    np.testing.assert_array_equal(result, values)
    assert sorted(reads) == expected


def test_paired_spatial_donors_are_mapped_in_the_original_grid():
    a, b = fields(x=np.arange(35), z=np.arange(25), frequency=[4, 6])
    points = {"x": [15, 16], "z": [12]}
    pairs = [(0, 0), (13, -10), (-14, 12), (4, 99)]
    shifts = im.HalfShifts.offsets(pairs, dims=("x", "z"))
    result = im.pressure_eiv(a, b, shifts, midpoints=points)
    for i, p in enumerate(points["x"]):
        for j, (x, z) in enumerate(pairs[:-1]):
            expected = np.vdot(a.values[p - x, 12 - z], b.values[p + x, 12 + z]).real
            assert result.values[i, 0, j] == pytest.approx(expected)
    assert np.isnan(result.values[..., -1]).all()


def test_labelled_pressure_weights_and_float32_offsets():
    a, b = fields(x=np.arange(1025) * 0.1, frequency=[2, 8])
    weights = xr.DataArray([0.0, 1.0], dims="frequency", coords={"frequency": [8, 2]})

    def image(w, offset):
        return im.pressure_eiv(
            a, b, im.HalfShifts(x=offset), midpoints={"x": [51.2]}, weights=w
        )

    assert image(weights, np.float32(40.1)).item() == pytest.approx(
        image([1, 0], 40.1).item()
    )
    for labels in ([8, 8], [3, 8]):
        with pytest.raises(ValueError, match="frequency"):
            image(weights.assign_coords(frequency=labels), 40.1)
    with pytest.raises(ValueError):
        image(weights, 40.12)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("tile", [3, 13])
def test_sparse_spectral_tiles_match_direct_weighted_sum(monkeypatch, paired, tile):
    from frequensolve.imaging import extended_image

    monkeypatch.setattr(extended_image, "_TILE_ELEMENTS", tile)
    hz = np.arange(1.0, 8.0)
    weights = hz / 5
    tau = np.arange(-3, 4) * 0.01
    a, b = fields(x=np.arange(60), frequency=hz)
    shifts = (
        im.HalfShifts.offsets([(2, t) for t in tau], dims=("x", "time"))
        if paired
        else im.HalfShifts(time=tau, x=[2])
    )
    points = [55, 3, 3, 0]
    result = im.pressure_eiv(a, b, shifts, weights=weights, midpoints={"x": points})
    expected = np.array(
        [
            [
                (
                    weights
                    * a.values[x - 2].conj()
                    * b.values[x + 2]
                    * np.exp(4j * np.pi * hz * t)
                ).real.sum()
                for t in tau
            ]
            for x in points[:-1]
        ]
    )
    np.testing.assert_allclose(
        result.values[:-1].reshape(expected.shape), expected, atol=1e-12
    )
    assert np.isnan(result.values[-1]).all()


def test_float32_time_coordinates_allow_rounding_but_reject_drift_and_jitter():
    times = np.arange(2001) * 0.004
    a = xr.DataArray(
        np.ones((2, times.size)),
        dims=("x", "time"),
        coords={"x": [0, 1], "time": times},
    )
    shifts = im.HalfShifts(time=[0, 0.002])
    b = a.assign_coords(time=times.astype("f4"))
    np.testing.assert_allclose(im.eiv(a, b, shifts), im.eiv(b, b, shifts))
    rounded = a.assign_coords(time=np.arange(2001, dtype="f4") * np.float32(0.004))
    long_lag = im.HalfShifts(time=[2.0])
    np.testing.assert_allclose(im.eiv(rounded, a, long_lag), im.eiv(a, a, long_lag))
    with pytest.raises(ValueError, match="differ on time"):
        im.eiv(a, a.assign_coords(time=times * 1.0001), shifts)
    times = times.copy()
    times[800] += 0.001
    irregular = a.assign_coords(time=times)
    with pytest.raises(ValueError, match="uniformly sampled"):
        im.eiv(irregular, irregular, shifts)


@pytest.mark.parametrize(
    "label",
    [
        1 * ureg.km,
        slice(1 * ureg.km, 1 * ureg.km),
        xr.DataArray([1], attrs={"units": "km"}),
    ],
)
def test_midpoint_in_explicit_units_selects_correct_cell(label):
    x = np.arange(1001.0)
    field = xr.DataArray(
        np.broadcast_to(x[:, None], (1001, 2)),
        dims=("x", "time"),
        coords={"x": ("x", x, {"units": "m"}), "time": [0.0, 0.004]},
    )
    result = im.eiv(field, field, im.HalfShifts(x=0), midpoints={"x": label})
    np.testing.assert_array_equal(result.x, [1000.0])
    np.testing.assert_allclose(result, 2.0e6)


def test_rounded_coordinates_do_not_hide_a_shift_or_different_bin():
    x = (np.arange(2001) * 0.01).astype("f4")
    field = xr.DataArray(
        np.ones((2001, 2)),
        dims=("x", "frequency"),
        coords={
            "x": ("x", x, {"units": "km"}),
            "frequency": [4.0, 6.0],
            "laplace": ("frequency", [-0.2, -0.3]),
        },
    )
    rounded = field.assign_coords(
        frequency=("frequency", np.array([0.004, 0.006], "f4"), {"units": "kHz"}),
        laplace=("frequency", np.array([-0.0002, -0.0003], "f4"), {"units": "kHz"}),
    )
    shifts = im.HalfShifts(x=10)
    result = im.eiv(field, rounded, shifts, midpoints={"x": 10.0})
    np.testing.assert_allclose(result, 2.0)
    with pytest.raises(ValueError, match="frequency"):
        im.eiv(field, rounded.assign_coords(frequency=[4.0, 6.001]), shifts)
    x[300] += 0.001
    perturbed = field.assign_coords(x=("x", x, {"units": "km"}))
    with pytest.raises(ValueError, match="uniform"):
        im.eiv(perturbed, perturbed, shifts)


def test_paired_donor_chunks_stay_joint():
    da = pytest.importorskip("dask.array")
    import dask

    reads = []

    def read(i, j):
        reads.append((i, j))
        return np.full((4, 4, 2), 1.0 + i + 100 * j)

    grid = da.concatenate(
        [
            da.concatenate(
                [
                    da.from_delayed(
                        dask.delayed(read, pure=False)(i, j), (4, 4, 2), float
                    )
                    for j in range(9)
                ],
                axis=1,
            )
            for i in range(9)
        ],
        axis=0,
    )
    field = xr.DataArray(
        grid,
        dims=("x", "z", "frequency"),
        coords={"x": np.arange(36), "z": np.arange(36), "frequency": [1.0, 2.0]},
    )
    shifts = im.HalfShifts.offsets([(4 * j, 4 * j) for j in range(4)], dims=("x", "z"))
    with dask.config.set(scheduler="synchronous"):
        got = im.pressure_eiv(field, field, shifts, midpoints={"x": 16, "z": 16})
    expected = [2 * (1 + 101 * (4 - j)) * (1 + 101 * (4 + j)) for j in range(4)]
    np.testing.assert_array_equal(got.values.ravel(), expected)
    assert sorted(reads) == sorted((i, i) for i in (1, 2, 3, 4, 4, 5, 6, 7))


@pytest.mark.parametrize("axis", ["time", "frequency"])
def test_pressure_units(axis):
    u, v = fields(x=[0, 1, 2], **{axis: [1.0, 2.0, 3.0]})
    shifts = im.HalfShifts(x=[-1.0, 0.0, 1.0])
    ref = im.pressure_eiv(u, v, shifts)
    assert "units" not in ref.attrs
    for data in (
        (u / 1000).assign_attrs(units="kPa"),
        u.copy(data=ureg.Quantity(u.values / 1000, "kPa")),
    ):
        result = im.pressure_eiv(data, v.assign_attrs(units="Pa"), shifts)
        xr.testing.assert_allclose(result, ref)
        assert result.attrs["units"] == "Pa^2"


@pytest.mark.parametrize("missing", [False, True])
def test_wide_transient_lags_are_linear_and_bounded(monkeypatch, missing):
    from frequensolve.imaging import extended_image as eiv

    n = 257
    rng = np.random.default_rng(241)
    left, right = (
        xr.DataArray(
            rng.normal(size=(7, n)).astype("f4"),
            dims=("x", "time"),
            coords={"x": np.arange(7), "time": np.arange(n) * 0.002},
        )
        for _ in range(2)
    )
    if missing:
        left.values[1, 0] = np.nan
    lags = np.r_[np.arange(-n - 1, n + 2), [0, -5, 25, 25]]
    shifts = im.HalfShifts.offsets(
        np.column_stack([np.ones(len(lags)), lags * 0.001]), dims=("x", "time")
    )
    original = eiv.rfft
    shapes = []

    def record(x, *args, **kwargs):
        shapes.append(x.shape)
        return original(x, *args, **kwargs)

    monkeypatch.setattr(eiv, "rfft", record)
    monkeypatch.setattr(eiv, "_TILE_ELEMENTS", 1200)
    out = im.pressure_eiv(left, right, shifts, midpoints={"x": [2, 5, 3, 1]})
    for row, j in enumerate([2, 5, 3, 1]):
        full = np.correlate(
            right.values[j + 1].astype(float), left.values[j - 1].astype(float), "full"
        )
        ref = np.zeros(len(lags))
        inside = np.abs(lags) < n
        ref[inside] = full[lags[inside] + n - 1]
        np.testing.assert_allclose(out.values[row], ref, atol=1.0e-11, equal_nan=True)
    assert shapes and max(shape[0] for shape in shapes) <= 2


def test_paired_shifts_use_shared_offset_labels():
    ids = ["a", "b"]
    x = xr.DataArray(
        [0.0, 100.0], dims="offset", coords={"offset": ids}, attrs={"units": "m"}
    )
    t = xr.DataArray(
        [0.0, 1.0], dims="offset", coords={"offset": ids}, attrs={"units": "ms"}
    )
    aligned = im.HalfShifts(x=x, time=t)
    reversed_time = im.HalfShifts(x=x, time=t[::-1])
    assert aligned == reversed_time == im.HalfShifts(aligned.coords)
    s = xr.DataArray(
        np.arange(45.0).reshape(5, 9),
        dims=("x", "time"),
        coords={"x": 100.0 * np.arange(5), "time": np.arange(9) * 0.001},
    )
    img = im.eiv(s, s**2, reversed_time, midpoints={"x": [200.0]})
    np.testing.assert_array_equal(img.offset, ids)
    np.testing.assert_allclose(img.values, [[99792, 88144]])
    for labels in (["b", "c"], ["a", "a"]):
        with pytest.raises(ValueError, match="offset labels"):
            im.HalfShifts(x=x, time=t.assign_coords(offset=labels))


def test_homogeneous_offset_tables_and_repeated_rows():
    from frequensolve import Q_

    v = xr.DataArray(
        [[0.1, 0.0], [0.1, 0.0]],
        dims=("offset", "axis"),
        coords={"offset": ["l", "r"]},
        attrs={"units": "km"},
    )
    shifts = im.HalfShifts.offsets(v, dims=("x", "z"))
    np.testing.assert_allclose(shifts.coords["x"], [100.0, 100.0])
    np.testing.assert_array_equal(shifts.coords["offset"], ["l", "r"])
    t = im.HalfShifts.offsets(Q_([[1.0], [2.0]], "ms"), dims=("time",))
    np.testing.assert_allclose(t.coords["time"], [0.001, 0.002])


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


@pytest.mark.parametrize("components", [True, False])
def test_fft_masks_only_overlapping_invalid_samples(monkeypatch, components):
    from frequensolve.imaging import extended_image as eiv

    rng = np.random.default_rng(37)
    n = 257
    shape = (4, 2, n) if components else (4, n)
    x, y = rng.standard_normal((2, *shape))
    x[0, ..., 0] = np.nan
    y[1, ..., -1] = np.nan
    x[2, ..., 70] = y[2, ..., 200] = np.nan
    if components:
        x[0, 1, 9] = np.nan
    delays = list(range(-n, n + 1)) + [0, -70, -70]
    plan = eiv._LagFFT.for_delays(n, delays)
    assert plan is not None
    fft = eiv.rfft
    calls = []

    def transform(*args, **kwargs):
        calls.append(args[0].shape)
        return fft(*args, **kwargs)

    monkeypatch.setattr(eiv, "rfft", transform)
    result = plan.correlate(x, y, components=components)
    assert calls == [shape, shape]
    for k, lag in enumerate(delays):
        i, j = max(0, -lag), max(0, lag)
        count = n - abs(lag)
        expected = (x[..., i : i + count] * y[..., j : j + count]).sum(
            axis=(-1, -2) if components else -1
        )
        np.testing.assert_allclose(
            result[..., k], expected, equal_nan=True, atol=1.0e-11
        )
