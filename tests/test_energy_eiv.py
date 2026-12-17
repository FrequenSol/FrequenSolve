"""Independent component and time-domain checks for energy imaging."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im


def test_named_coordinate_products_and_offset_pairs():
    s = xr.DataArray(
        np.arange(20).reshape(5, 4),
        dims=("line", "frequency"),
        coords={"line": np.arange(5) * 10, "frequency": [1.0, 3.0, 4.0, 7.0]},
    )
    shifts = im.HalfShifts(
        {"line": [-10, 10], "time": xr.DataArray([2, 4], attrs={"units": "ms"})}
    )
    dense = im.eiv(s, s, shifts)
    assert dense.dims == ("line", "offset_line", "offset_time")
    np.testing.assert_allclose(dense.offset_time, [0.002, 0.004])
    coords = xr.Coordinates(
        {"line": ("offset", [-10, 10]), "time": ("offset", [2, 4], {"units": "ms"})}
    )
    paired = im.HalfShifts(coords)
    assert paired == im.HalfShifts.offsets(
        [(-10, 0.002), (10, 0.004)], dims=("line", "time")
    )
    result = im.eiv(s, s, paired)
    assert result.dims == ("line", "offset")
    for i in range(2):
        np.testing.assert_allclose(
            result.isel(offset=i), dense.isel(offset_line=i, offset_time=i)
        )
    assert im.HalfShifts(paired.coords) == paired


def dataset(
    seed, components=("x", "z"), stress=("xx", "zz", "xz"), domain="time", dim="x"
):
    rng = np.random.default_rng(seed)
    x = np.arange(6)
    coords = {
        dim: x,
        domain: np.arange(7) * 0.01 if domain == "time" else np.arange(7),
        "component": list(components),
        "stress_component": list(stress),
    }

    def values(*shape):
        real = rng.normal(size=(6, 7, *shape))
        return real if domain == "time" else real + 1j * rng.normal(size=real.shape)

    return xr.Dataset(
        dict(
            pressure=((dim, domain), values()),
            velocity=((dim, domain, "component"), values(len(components))),
            stress=((dim, domain, "stress_component"), values(len(stress))),
        ),
        coords=coords,
    )


def test_acoustic_midpoint_impedance_and_component_alignment():
    s, r = dataset(3), dataset(4)
    vp = xr.DataArray([2, 4, 7, 8, 11, 14], dims="x", coords={"x": s.x})
    v = im.eiv(
        s,
        r.sel(component=["z", "x"]),
        im.HalfShifts(x=[-1, 1], time=[0.005, -0.005]),
        condition="energy:acoustic",
        material={"vp": vp, "rho": 2.0},
        midpoints={"x": [4, 2]},
    )
    for x in [4, 2]:
        for h in [-1, 1]:
            expected = 0.0
            for t in range(6):
                a = s.isel(x=x - h, time=t)
                b = r.isel(x=x + h, time=t + 1)
                expected += a.pressure.item() * b.pressure.item() + (
                    2 * vp[x].item()
                ) ** 2 * (a.velocity.values @ b.velocity.values)
            assert v.sel(x=x, offset_x=h, offset_time=0.005).item() == pytest.approx(
                expected
            )


@pytest.mark.parametrize(
    "components,stress,dim",
    [
        (["x", "z"], ["xz", "xx", "zz"], "x"),
        (["x", "y", "z"], ["xz", "xx", "yy", "yz", "zz", "xy"], "x"),
        (["r", "z"], ["zz", "rr", "rz", "tt"], "r"),
    ],
)
def test_elastic_full_tensor_against_inverse_stiffness(components, stress, dim):
    s, r = [dataset(seed, components, stress, "frequency", dim) for seed in [21, 22]]
    shifts = im.HalfShifts.offsets([(1, 0.005), (-1, -0.005)], dims=[dim, "time"])
    mat = {"rho": 2.2, "vs": 1.4, "vp": 3.0}
    v = im.eiv(
        s,
        r.sel(stress_component=stress[::-1]),
        shifts,
        condition="energy:elastic",
        material=mat,
        midpoints={dim: 2},
    )
    rho = mat["rho"]
    mu = rho * mat["vs"] ** 2
    lam = rho * mat["vp"] ** 2 - 2 * mu
    C = np.zeros((len(stress), len(stress)))
    for i, u in enumerate(stress):
        for j, w in enumerate(stress):
            if u[0] == u[1] and w[0] == w[1]:
                C[i, j] = lam + 2 * mu * (i == j)
            elif i == j:
                C[i, j] = mu
    for j, h in enumerate([1, -1]):
        expected = 0.0
        for f in range(7):
            a = s.isel({dim: 2 - h, "frequency": f})
            b = r.isel({dim: 2 + h, "frequency": f})
            term = rho * np.vdot(a.velocity.values, b.velocity.values) + np.vdot(
                a.stress.values, np.linalg.solve(C, b.stress.values)
            )
            expected -= np.real(term * np.exp(4j * np.pi * f * h * 0.005))
        assert v.values[0, j] == pytest.approx(expected)


def test_elastic_water_midpoints_and_donors():
    s = dataset(45)
    vs = xr.DataArray([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dims="x", coords={"x": s.x})
    v = im.eiv(
        s,
        s,
        im.HalfShifts(x=[0, 1]),
        condition="energy:elastic",
        material={"rho": 2.0, "vp": 2.0, "vs": vs},
    )
    assert v.sel(x=1).max().item() == 0
    assert v.sel(x=2, offset_x=1).item() == 0
    assert v.sel(x=2, offset_x=0).item() < 0
    assert np.isnan(v.sel(x=0, offset_x=1).item())


@pytest.mark.parametrize("kind", ["energy:acoustic", "energy:elastic"])
def test_transient_correlation_matches_padded_spectral_energy(kind):
    s, r = dataset(42), dataset(43)

    def fourier(ds):
        return xr.Dataset(
            {
                name: (
                    tuple("frequency" if d == "time" else d for d in var.dims),
                    np.fft.rfft(var, n=32, axis=1),
                )
                for name, var in ds.data_vars.items()
            },
            coords=dict(
                x=ds.x,
                component=ds.component,
                stress_component=ds.stress_component,
                frequency=np.fft.rfftfreq(32, 0.01),
            ),
        )

    w = np.ones(17) / 16
    w[[0, -1]] *= 0.5
    spec = im.HalfShifts(x=[0, -1], time=[-0.005, 0, 0.01])
    options = dict(condition=kind, material=dict(rho=2.2, vp=2.4, vs=1.2))
    direct = im.eiv(s, r, spec, **options)
    transformed = im.eiv(fourier(s), fourier(r), spec, weights=w, **options)
    xr.testing.assert_allclose(direct, transformed, atol=1e-12)


def test_energy_rejects_missing_and_inconsistent_fields():
    s = dataset(22)
    opt = dict(condition="energy:elastic", material={"rho": 2.0, "vp": 2.0, "vs": 1.0})
    zero = im.HalfShifts(x=0)
    with pytest.raises(ValueError, match="stress"):
        im.eiv(s, s.drop_vars("stress"), zero, **opt)
    with pytest.raises(ValueError, match="components"):
        im.eiv(s, s.assign_coords(component=["x", "y"]), zero, **opt)
    with pytest.raises(ValueError, match="Missing"):
        im.eiv(s, s, zero, condition="energy:elastic", material={})
    with pytest.raises(ValueError, match="must match"):
        im.eiv(
            s,
            s,
            zero,
            condition="energy:acoustic",
            material={
                "rho": 2.0,
                "vp": xr.DataArray([2] * 6, dims="x", coords={"x": s.x + 1}),
            },
        )


@pytest.mark.parametrize("condition", ["energy:acoustic", "energy:elastic"])
@pytest.mark.parametrize("domain", ["frequency", "time"])
def test_optimized_slice_and_irregular_midpoints_match(condition, domain):
    s, r = dataset(23, domain=domain), dataset(61, domain=domain)
    props = dict(vp=2.4, vs=1.2, rho=2.0)
    opts = dict(condition=condition, material=props)
    offsets = im.HalfShifts.offsets(
        [(1, 0), (0, 0.01), (-1, 0), (0, -0.005)], dims=("x", "time")
    )
    regular = im.eiv(s, r, offsets, **opts)
    sparse = im.eiv(s, r, offsets, midpoints={"x": [3, 1, 5]}, **opts)
    xr.testing.assert_allclose(regular.sel(x=[3, 1, 5]), sparse)
    # Zero lag embedded in a time axis must equal the direct strided reduction.
    mixed = im.eiv(s, r, im.HalfShifts(time=[0, 0.005], x=[-1, 1]), **opts)
    for j, x in [(0, 1), (2, -1)]:
        np.testing.assert_allclose(
            regular.isel(offset=j),
            mixed.sel(offset_time=0, offset_x=x),
            rtol=1.0e-12,
            atol=1.0e-12,
        )


@pytest.mark.parametrize(
    "dtype,u,v",
    [
        (np.int16, [300, 300], [300, 300]),
        (np.float32, [4097, 4096], [4097, -4098]),
        (np.complex64, [1 + 2**-12, 1], [1 + 2**-12, -1 - 2**-11]),
        (np.float64, [4097, 4096], [4097, -4098]),
    ],
)
@pytest.mark.parametrize("condition", ["pressure_correlation", "energy:acoustic"])
def test_zero_lag_is_invariant(dtype, u, v, condition):
    def field(values):
        pressure = xr.DataArray(
            np.array([values], dtype=dtype),
            dims=("x", "frequency"),
            coords={"x": [0.0], "frequency": [2.0, 4.0]},
        )
        if condition == "pressure_correlation":
            return pressure
        velocity = xr.zeros_like(pressure).expand_dims(component=["x", "z"])
        return xr.Dataset({"pressure": pressure, "velocity": velocity})

    material = None if condition == "pressure_correlation" else {"rho": 1.0, "vp": 1.0}
    expected = np.vdot(np.asarray(u, complex), np.asarray(v, complex)).real
    results = []
    for tau, weights in [([0.0], None), ([0.0], [1.0, 1.0]), ([0.0, 0.01], None)]:
        image = im.eiv(
            field(u),
            field(v),
            im.HalfShifts(time=tau),
            weights=weights,
            condition=condition,
            material=material,
        )
        results.append(image.sel(offset_time=0).item())
    np.testing.assert_allclose(results, expected, atol=0.0, rtol=1e-12)


@pytest.mark.parametrize("condition", ["energy:acoustic", "energy:elastic"])
def test_sparse_energy_with_labeled_material_and_frequency_tiles(
    monkeypatch, condition
):
    from frequensolve.imaging import extended_image

    a, b = dataset(23, domain="frequency"), dataset(61, domain="frequency")
    props = dict(
        vp=2.4, vs=1.2, rho=xr.DataArray(2.0 + a.x / 10, dims="x", coords={"x": a.x})
    )
    opts = dict(condition=condition, material=props)
    shifts = im.HalfShifts(time=[-0.01, 0, 0.01], x=[0])
    expected = im.eiv(a, b, shifts, **opts).sel(x=[5, 0, 5])
    monkeypatch.setattr(extended_image, "_TILE_ELEMENTS", 3)
    actual = im.eiv(a, b, shifts, midpoints={"x": [5, 0, 5]}, **opts)
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(("unit", "factor"), [("meter", 1.0), ("km", 0.001)])
def test_midpoint_material_with_equivalent_coordinate_units(unit, factor):
    source, receiver = dataset(3), dataset(4)
    x = np.arange(6) * 100.0
    for field in (source, receiver):
        field.coords["x"] = ("x", x, {"units": "m"})

    def image(labels, units):
        vp = xr.DataArray(
            2000.0 + x, dims="x", coords={"x": ("x", labels, {"units": units})}
        )
        return im.eiv(
            source,
            receiver,
            im.HalfShifts(x=[0]),
            condition="energy:acoustic",
            material={"vp": vp, "rho": 1000.0},
        )

    np.testing.assert_allclose(image(x * factor, unit), image(x, "m"))
    with pytest.raises(ValueError, match="coordinate"):
        image((x + 1) * factor, unit)


def test_energy_resolves_labelled_fields_and_materials_at_different_donors():
    import frequensolve as fs

    base = xr.DataArray(
        np.ones((21, 2)),
        dims=["x", "frequency"],
        coords={"x": np.arange(21), "frequency": [2.0, 8.0]},
    )

    def fields(p, v, pu, vu):
        return xr.Dataset(
            {
                "pressure": (base * p).assign_attrs(units=pu),
                "velocity": (base * v)
                .expand_dims(component=["x"])
                .assign_attrs(units=vu),
            }
        )

    left = fields(0.001, 0.001, "kPa", "km/s")
    right = fields(1, 1, "Pa", "m/s")
    material = {
        "vp": xr.DataArray(
            np.linspace(1.0, 3.0, 21),
            dims="x",
            coords={"x": np.arange(21)},
            attrs={"units": "km/s"},
        ),
        "rho": fs.Q_(1.0, "g/cm^3"),
    }
    img = im.eiv(
        left,
        right,
        im.HalfShifts(x=[0, 9]),
        midpoints={"x": [10]},
        condition="energy:acoustic",
        material=material,
    )
    np.testing.assert_allclose(img, 2 * (1 + (1000.0 * 2000.0) ** 2))


@pytest.mark.parametrize("condition", ["energy:acoustic", "energy:elastic"])
@pytest.mark.parametrize("domain", ["time", "frequency"])
def test_joint_energy_donors_match_dense_grid(condition, domain):
    s, r = (dataset(i, domain=domain).expand_dims(z=np.arange(7)) for i in (21, 27))
    shifts = im.HalfShifts.offsets(
        [(-2, 2, 0), (0, 0, 0), (1, -1, 0.005), (2, -2, 0), (1, -1, 0), (8, 1, 0)],
        dims=("x", "z", "time"),
    )
    vs = xr.DataArray([1.2, 0, 1.2, 1.2, 1.2, 1.2, 1.2], dims="z", coords={"z": s.z})
    opts = dict(
        condition=condition,
        material={"vp": 3 + s.z / 10, "rho": 2 + (s.x + s.z) / 20, "vs": vs},
    )
    ref = im.eiv(s, r, shifts, **opts)
    sel = {"x": [2], "z": [3]}
    got = im.eiv(s, r, shifts, midpoints=sel, **opts)
    xr.testing.assert_allclose(got, ref.sel(sel))


@pytest.mark.parametrize("condition", ["energy:acoustic", "energy:elastic"])
def test_wide_time_lags_match_direct_energy_with_material_mask(condition, monkeypatch):
    from frequensolve.imaging.extended_image import _LagFFT

    def field(seed):
        return (
            dataset(seed)
            .isel(time=np.arange(257) % 7)
            .assign_coords(time=np.arange(257) * 0.002)
        )

    a, b = field(11), field(12)
    shifts = im.HalfShifts(time=np.arange(-130, 132) * 0.001, x=[1, 0])
    opts = dict(
        condition=condition,
        material={"rho": 2.0 + a.x / 10, "vp": 4.0, "vs": xr.where(a.x == 0, 0.0, 1.0)},
    )
    got = im.eiv(a, b, shifts, **opts)
    monkeypatch.setattr(_LagFFT, "for_delays", staticmethod(lambda *args: None))
    ref = im.eiv(a, b, shifts, **opts)
    xr.testing.assert_allclose(got, ref, atol=1.0e-9, rtol=1.0e-10)


@pytest.mark.parametrize("physics,unit", [("acoustic", "Pa^2"), ("elastic", "Pa")])
def test_sampled_energy_declares_physical_units(physics, unit):
    a, b = dataset(0), dataset(1)
    props = {"rho": 2000.0, "vp": 2000.0}
    if physics == "elastic":
        props["vs"] = 1000.0

    def evaluate(material):
        return im.eiv(
            a,
            b,
            im.HalfShifts(x=[0.0]),
            condition=f"energy:{physics}",
            material=material,
        )

    bare = evaluate(props)
    assert "units" not in bare.attrs
    for ds in (a, b):
        for key in ("velocity", "stress", "pressure"):
            ds[key] = ds[key] / 1000.0
            ds[key].attrs["units"] = "km/s" if key == "velocity" else "kPa"
    labelled = evaluate(
        {
            k: xr.DataArray(
                v / 1000, attrs={"units": "g/cm^3" if k == "rho" else "km/s"}
            )
            for k, v in props.items()
        }
    )
    assert labelled.attrs["units"] == unit
    np.testing.assert_allclose(labelled, bare)
