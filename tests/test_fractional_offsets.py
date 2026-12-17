"""Physical half shifts checked against endpoint interpolation before imaging."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.units import ureg as u


def test_compass_sampling_and_signed_angle_recovery():
    x = np.arange(65) * 6.25
    z = np.arange(81) * 6.25
    h = np.arange(-150, 151, 6)
    # Source is flat and the receiver has a unit depth slope. At x=200
    # the response follows z=250+h. A sign reversal would peak at -45.
    source = xr.DataArray(
        np.ones((len(x), len(z), 2)),
        dims=("x", "z", "time"),
        coords={"x": x, "z": z, "time": [0.0, 0.01]},
    )
    receiver = source * np.exp(-(((source.z - source.x - 50.0) / 8.0) ** 2))
    shifts = im.HalfShifts(x=h * u.m)
    with pytest.raises(ValueError, match="grid"):
        im.eiv(source, receiver, shifts)
    out = im.pressure_eiv(
        source, receiver, shifts, midpoints={"x": [0, 200, 400]}, interpolation="linear"
    )
    assert out.dims == ("x", "z", "offset_x")
    np.testing.assert_array_equal(out.offset_x, h)
    assert out.isel(x=0).notnull().sum() == len(z)
    np.testing.assert_allclose(
        out.sel(offset_x=0), 2 * receiver.sel(x=out.x).isel(time=0)
    )
    angle = im.angle_gather(out, axis="x", angles=np.linspace(-45, 45, 51))
    assert angle.sel(x=200, z=250).idxmax().item() == 45
    assert angle.sel(x=200, angle=45).idxmax().item() == 250


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("spectral", [False, True])
def test_linear_donors_with_sparse_picks_weights_and_tiling(
    monkeypatch, paired, spectral
):
    from frequensolve.imaging import extended_image as ext

    monkeypatch.setattr(ext, "_TILE_ELEMENTS", 8)
    x = np.arange(31.0)[::-1]
    z = np.arange(17.0) * 2
    sample = "frequency" if spectral else "time"
    clock = np.arange(7.0) * (10 if spectral else 0.01)
    rng = np.random.default_rng(401)

    def field():
        a = rng.normal(size=(len(x), len(z), len(clock)))
        if spectral:
            a = a + 1j * rng.normal(size=a.shape)
        return xr.DataArray(
            a,
            dims=("x", "z", sample),
            coords={"x": ("x", x / 1000, {"units": "km"}), "z": z, sample: clock},
        )

    source, receiver = field(), field()
    hx = [-4.75, 0.0, 1.25, 2.7]
    hz = [3.4, 2.0, 0.0, -2.3]
    tau = [0.005, 0.0, -0.01, 0.005]
    shifts = (
        im.HalfShifts.offsets(list(zip(hx, hz, tau)), dims=("x", "z", "time"))
        if paired
        else im.HalfShifts(x=hx, z=hz, time=[0.005, 0.0, -0.01])
    )
    weight = np.arange(len(clock)) + 0.5 if spectral else None
    result = im.eiv(
        source,
        receiver,
        shifts,
        midpoints={"x": [15.0, 3.0] * u.m, "z": [20.0]},
        weights=weight,
        interpolation="linear",
    )

    def interp(a, m, d):
        return np.array([np.interp(m, x[::-1], v[::-1]) for v in a[:, :, d].T])

    def sample_at(a, m, d):
        return np.array([np.interp(d, z, interp(a, m, f)) for f in range(len(clock))])

    for index in np.ndindex(result.shape):
        row = result[index]
        h, k, t = map(float, [row.offset_x, row.offset_z, row.offset_time])
        m = [15.0, 3.0][index[0]]
        if abs(h) > m:
            assert np.isnan(row)
            continue
        a = sample_at(source.values, m - h, 20 - k)
        b = sample_at(receiver.values, m + h, 20 + k)
        if spectral:
            expected = np.real(
                (weight * a.conj() * b * np.exp(4j * np.pi * t * clock)).sum()
            )
        else:
            delay = round(2 * t / 0.01)
            i = max(0, -delay)
            j = max(0, delay)
            n = len(clock) - abs(delay)
            expected = a[i : i + n] @ b[j : j + n]
        assert float(row) == pytest.approx(expected, abs=1e-11)


def test_interpolate_fields_not_products_and_no_extrapolation():
    a = xr.DataArray(
        [[1.0], [3.0], [4.0]],
        dims=("x", "time"),
        coords={"x": [0.0, 1.0, 2.0], "time": [0.0]},
    )
    shifts = im.HalfShifts(x=[0.0, 0.5, 1.0, 1.01])
    out = im.eiv(a, a, shifts, interpolation="linear")
    np.testing.assert_allclose(out.sel(x=1), [9.0, 7.0, 4.0, np.nan], equal_nan=True)
    for invalid in ["cubic", False]:
        with pytest.raises(ValueError, match="interpolation"):
            im.eiv(a, a, shifts, interpolation=invalid)
    with pytest.raises(ValueError, match="pressure"):
        im.eiv(a, a, shifts, interpolation="linear", condition="energy:acoustic")
