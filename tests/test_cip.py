"""Behavior of the automatic common-image-point picker."""

import numpy as np
import pytest
import xarray as xr

from frequensolve import imaging as im
from frequensolve import ureg as u


def migration(slope=0.35):
    x = np.arange(0, 2010, 10)
    z = np.arange(0, 1210, 20)
    t = (z[:, None] - 600 - slope * (x[None, :] - 1000)) / 42
    return xr.DataArray(
        (1 - 2 * t**2) * np.exp(-(t**2)),
        dims=("z", "x"),
        coords={"z": ("z", z, {"units": "m"}), "x": ("x", x / 1000.0, {"units": "km"})},
    )


def test_midpoints_follow_dip_in_physical_space():
    image = migration()
    result = im.pick_cips(
        image,
        along=150 * u.m,
        across=0.09 * u.km,
        window=80 * u.m,
        max_points=8,
        min_score=0.8,
        mask=(image.x >= 0.10) & (image.x <= 1.90) & (image.z >= 100),
    )
    assert len(result) == 8
    x, z = (result.midpoints[d] for d in ("x", "z"))
    assert (
        x.dims == z.dims == ("cip",)
        and x.attrs["units"] == "km"
        and z.attrs["units"] == "m"
    )
    assert np.max(np.abs(z.values - 600 - 0.35 * (x.values * 1000 - 1000))) <= 20
    a = result.attributes
    assert a.selected.dims == image.dims and int(a.selected.sum()) == 8
    points = a.sel(x=x, z=z)
    assert np.all(np.diff(points.priority) <= 0)
    np.testing.assert_allclose(
        points.planarity * points.semblance * points.envelope, points.priority
    )
    assert np.min(points.semblance.values) > 0.94
    np.testing.assert_allclose(-points.normal_x / points.normal_z, 0.35, atol=0.045)
    for i in range(len(result) - 1):
        nx, nz = points.normal_x.values[i], points.normal_z.values[i]
        dx, dz = (
            1000 * (x.values[i + 1 :] - x.values[i]),
            z.values[i + 1 :] - z.values[i],
        )
        assert np.all(
            ((nx * dx + nz * dz) / 90) ** 2 + ((-nz * dx + nx * dz) / 150) ** 2
            >= 1 - 1e-10
        )


def test_order_polarity_units_and_mask():
    a = migration().copy()
    a.values[:3] = np.nan
    b = (-7 * a.T).assign_coords(x=("x", a.x.values * 1000, {"units": "m"}))
    options = dict(along=100, across=200, max_points=8, window=100)
    # Remove tied amplitudes along the plane before comparing sorted indices.
    rng = np.random.default_rng(7)
    perturb = rng.normal(size=a.shape) * 0.002
    p = im.pick_cips(a + perturb, **options)
    q = im.pick_cips(b - 7 * perturb.T, **options)
    np.testing.assert_allclose(p.midpoints["x"].values * 1000, q.midpoints["x"])
    np.testing.assert_allclose(p.midpoints["z"], q.midpoints["z"])
    assert not bool(p.attributes.selected[:3].any())
    assert not len(im.pick_cips(a, **options, mask=xr.zeros_like(a, dtype=bool)))
    assert not len(im.pick_cips(xr.zeros_like(a), **options))


def test_coherent_event_outranks_noise():
    im0 = migration(0).copy()
    im0.values[:, 120:] = (
        np.random.default_rng(79).normal(size=im0.values[:, 120:].shape) * 0.14
    )
    r = im.pick_cips(im0, along=100, across=75, window=100, max_points=7)
    assert np.all(r.midpoints["x"].values < 1.2)
    assert np.all(r.midpoints["z"].values == 600)


@pytest.mark.parametrize(
    "bad",
    [
        dict(along=0),
        dict(across=-1),
        dict(window=np.inf),
        dict(max_points=3.2),
        dict(max_points=False),
        dict(min_score=1.2),
        dict(mask=xr.DataArray([False, True], dims="x")),
    ],
)
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        im.pick_cips(migration(), **(dict(along=100, across=80) | bad))


def test_reject_wrong_grid_and_unselected_extensions():
    a = migration()
    for bad in (
        a.expand_dims(offset_x=[0]),
        a * 1j,
        a.isel(x=[0, 2, 3]),
        a.isel(x=[0]),
    ):
        with pytest.raises(ValueError):
            im.pick_cips(bad, along=50, across=50)


def test_picker_supplies_paired_native_midpoints(tmp_path):
    import frequensolve as fs
    from tests.imaging_fakes import layered_simulation

    image = migration()
    points = im.pick_cips(image, along=150 * u.m, across=90 * u.m, max_points=8)
    grid = fs.CartesianGrid(x=image.x.values * 1000 * u.m, z=image.z.values * u.m)
    job = im.ExtendedImageJob.from_forward(
        fs.FrequencyDomainJob("template", layered_simulation(tmp_path / "case"), [5.0]),
        grid=grid,
        shifts=im.HalfShifts(x=[-50, 0, 50] * u.m),
        midpoints=points.midpoints,
    )
    request = job.native_job.to_fs()["Imaging"]["extended_image"]
    rows = (points.midpoints["z"].values / 20).round().astype(int)
    cols = (points.midpoints["x"].values * 100).round().astype(int)
    expected = 1 + rows * image.sizes["x"] + cols
    np.testing.assert_array_equal(request["midpoints"], expected)
    assert len(np.unique(expected)) == len(points) == 8


def test_negative_dip_and_reversed_coordinates():
    a = migration(-0.35)
    a.values[:] += np.random.default_rng(5).normal(size=a.shape) * 0.001
    options = dict(max_points=12, along=100, across=80, window=70)
    forward = im.pick_cips(a, **options)
    assert len(forward) == 12
    for axis in ("x", "z"):
        reverse = im.pick_cips(a.isel({axis: slice(None, None, -1)}), **options)
        for d in ("x", "z"):
            xr.testing.assert_identical(forward.midpoints[d], reverse.midpoints[d])
    assert not len(im.pick_cips(xr.ones_like(a), **options))


def test_picker_aligns_mask_by_physical_position():
    a = migration()
    mask = xr.ones_like(a, dtype=bool)
    mask.loc[dict(x=slice(0, 1.1))] = False
    opts = dict(along=100, across=75, window=100, max_points=8)
    expected = im.pick_cips(a, mask=mask, **opts)
    metres = mask.assign_coords(x=("x", a.x.values * 1000, {"units": "m"}))
    actual = im.pick_cips(a, mask=metres.isel(x=slice(None, None, -1)).T, **opts)
    assert len(actual) == 8
    for dim in ("x", "z"):
        xr.testing.assert_identical(actual.midpoints[dim], expected.midpoints[dim])
    with pytest.raises(ValueError, match="Coordinate"):
        im.pick_cips(
            a, mask=mask.assign_coords(x=("x", a.x.values, {"units": "m"})), **opts
        )


def test_picker_accepts_float32_regular_grid_after_unit_conversion():
    a = migration()
    x = np.linspace(0, 1, a.sizes["x"], dtype=np.float32) * 1.234
    a = a.assign_coords(x=("x", x, {"units": "km"}))
    opts = dict(along=100, across=75, window=100, max_points=8)
    result = im.pick_cips(a, **opts)
    assert len(result) == 8
    assert result.midpoints["x"].attrs["units"] == "km"
    x[5] += 0.0005
    with pytest.raises(ValueError, match="uniform"):
        im.pick_cips(a.assign_coords(x=("x", x, {"units": "km"})), **opts)
