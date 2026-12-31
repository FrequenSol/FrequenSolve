"""Independent plane-wave and discrete-time checks of extended acoustic imaging."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve.units import ureg as u


def wave(direction):
    x = np.arange(9) * 6.25
    z = np.arange(7) * 6.25
    f = np.array([15.0, 30.0])
    k = 2 * np.pi * f / 1500
    p = np.exp(1j * direction * (0.6 * x[:, None, None] + 0.8 * z[None, :, None]) * k)
    grad = np.stack([1j * direction * factor * k * p for factor in (0.6, 0.8)])
    return xr.Dataset(
        {
            "pressure": (("x", "z", "frequency"), p * 1.0e-3, {"units": "kPa"}),
            "pressure_gradient": (
                ("component", "z", "frequency", "x"),
                grad.transpose(0, 2, 3, 1),
                {"units": "Pa/m"},
            ),
        },
        coords={"x": x, "z": z, "component": ["x", "z"], "frequency": f},
    )


def test_transmission_null_reflection_phase_and_zero_shift():
    source = wave(1)
    shift = im.HalfShifts(x=[-6.25, 0.0, 6.25])
    kw = dict(
        condition="isic:acoustic",
        material={"vp": 1.5 * u.km / u.s, "rho": 1000.0},
        weights=xr.DataArray(
            [0.7, 0.3], dims="frequency", coords={"frequency": [30.0, 15.0]}
        ),
        midpoints={"x": [25.0, 12.5], "z": [12.5, 6.25, 25.0]},
    )
    null = im.eiv(source, source, shift, **kw)
    np.testing.assert_allclose(null, 0.0, atol=1.0e-18)
    reflected = im.eiv(source, wave(-1).sel(component=["z", "x"]), shift, **kw)
    assert reflected.dims == ("x", "z", "offset_x")
    assert reflected.attrs["units"] == "Pa^2*m/kg"
    phase = 0.6 * reflected.x.values[:, None] + 0.8 * reflected.z.values
    k = 2 * np.pi * np.array([15, 30]) / 1500
    expected = (2 * k**2 * np.cos(2 * phase[:, :, None] * k) * [0.3, 0.7]).sum(
        -1
    ) / 1000
    for j in range(3):
        np.testing.assert_allclose(reflected[:, :, j], expected, atol=1.0e-18)
    np.testing.assert_allclose(
        im.eiv(source, wave(-1), im.HalfShifts(x=[0.0]), **kw)[:, :, 0],
        expected,
        atol=1.0e-18,
    )


def test_transient_pressure_acceleration_and_midpoint_material():
    x = np.arange(6) * 10.0
    t = np.arange(4) * 0.01
    side = x[:, None] + np.arange(4)

    def data(sign):
        return xr.Dataset(
            {
                "pressure": (("x", "time"), side),
                "pressure_tt": (("x", "time"), -4.0 * side),
                "pressure_gradient": (
                    ("x", "time", "component"),
                    sign * (1 + side[..., None]),
                ),
            },
            coords={"x": x, "time": t, "component": ["x"]},
        )

    vp = xr.DataArray(np.arange(1.0, 7.0), dims="x", coords={"x": x})
    out = im.eiv(
        data(1),
        data(-1),
        im.HalfShifts(x=[-2.0, 2.0], time=[0.005]),
        condition="isic:acoustic",
        material={"vp": vp, "rho": 2.0},
        midpoints={"x": [30.0, 10.0]},
        interpolation="linear",
    )
    for i, m in enumerate((30.0, 10.0)):
        for j, h in enumerate((-2.0, 2.0)):
            a = m - h + np.arange(3)
            b = m + h + np.arange(1, 4)
            expected = (4 * a @ b / (1 + m / 10) ** 2 + (1 + a) @ (1 + b)) / 2
            assert out.values[i, j, 0] == pytest.approx(expected)


def test_reject_mismatched_derivatives_and_damping():
    source = wave(1)
    shifts = im.HalfShifts(x=[0])
    kw = dict(condition="isic:acoustic", material={"vp": 1500.0, "rho": 1000.0})
    with pytest.raises(ValueError, match="pressure_gradient"):
        im.eiv(source, source.drop_vars("pressure_gradient"), shifts, **kw)
    bad = source.sel(component=["x"])
    with pytest.raises(ValueError, match="component"):
        im.eiv(bad, bad, shifts, **kw)
    bad = source.assign_coords(laplace=-2.0)
    with pytest.raises(ValueError, match="undamped"):
        im.eiv(bad, bad, shifts, **kw)
