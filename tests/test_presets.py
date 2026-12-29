"""Preset composition, reproducibility and offline behavior."""

import hashlib
import io

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import presets
from frequensolve.presets import _assets

u = fs.ureg


def test_earth_presets_match_existing_providers():
    assert fs.presets is presets
    relief = presets.topography.earth_relief()
    profile = presets.properties.puthe2015()
    assert isinstance(relief, fs.Topography)
    assert isinstance(profile, xr.DataArray)
    assert profile.attrs["interpolation"] == "floor"
    assert profile.depth.attrs["units"] == "km"
    assert profile.attrs["units"] == "S/m"
    earth = presets.models.prem(topography=relief, max_depth=80 * u.km)
    earth.conductivity = profile
    old = fs.EarthModel.prem(topography="earth_relief", max_depth=80 * u.km)
    old.conductivity = presets.properties.puthe2015()
    assert isinstance(earth, fs.EarthModel)
    assert earth.to_fs() == old.to_fs()
    np.testing.assert_allclose(
        relief(latitude=0, longitude=-180).magnitude,
        relief(latitude=0, longitude=180).magnitude,
    )
    np.testing.assert_allclose(
        earth.sample("conductivity", latitude=0, longitude=0, depth=[9.9, 10])
        .to("S/m")
        .magnitude,
        [0.001814, 0.001829],
    )
    assert presets.models.prem().topography is None
    assert presets.models.prem(ocean=True).layers[0].name == "ocean"


def test_folded_section_samples_units_and_independence():
    field = presets.properties.folded_layers_vp()
    assert field.dims == ("z", "x")
    assert field.shape == (181, 481)
    assert field.attrs["units"] == "km/s"
    for axis in (field.z, field.x):
        assert axis.attrs["units"] == "km"
        np.testing.assert_allclose(np.diff(axis), 0.005)
    np.testing.assert_allclose(
        field.values[[0, 60, 130, 172], [0, 42, 305, 450]],
        [1.6595672661382592, 1.967909568384946, 1.8, 3.6],
    )
    original = presets.models.folded_layers()
    explicit = presets.models.folded_layers(vp=field)
    sediment = original.layers["sediment"]["vp"]
    xr.testing.assert_identical(sediment, explicit.layers["sediment"]["vp"])
    field.values[:] = 9
    explicit.layers["sediment"]["vp"].values[:] = 8
    xr.testing.assert_identical(sediment, presets.properties.folded_layers_vp())
    assert presets.models.folded_layers().layers["sediment"]["vp"].max() < 5


def test_override_keeps_seabed_and_skips_provider(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("overridden field fetched its default")

    monkeypatch.setattr(presets.properties, "folded_layers_vp", unexpected)
    vp = fs.DataArray(
        np.full((3, 2), 2400.0) * u.m / u.s,
        dims=("x", "z"),
        coords={"x": [0, 1200, 2400] * u.m, "z": [100, 900] * u.m},
    )
    model = presets.models.folded_layers(vp=vp, name="custom")
    assert model.name == "custom"
    assert model.x_limits_in("m") == (0, 2400)
    sampled = model.sample_uniform([3, 10], properties=["vp", "rho"])
    np.testing.assert_allclose(
        (sampled.vp.values * u(sampled.vp.attrs["units"])).to("km/s").magnitude[0],
        [1.5] + [2.4] * 9,
    )
    np.testing.assert_allclose(sampled.rho.values[0], [1] + [2.1] * 9)
    assert "vp_source" not in model.extra["preset"]


@pytest.mark.parametrize("axis", ["x", "z"])
def test_invalid_coordinates(axis):
    vp = presets.properties.folded_layers_vp()
    with pytest.raises(ValueError, match="cover"):
        presets.models.folded_layers(vp=vp.isel({axis: slice(None, -1)}))
    reverse = vp.isel({axis: slice(None, None, -1)})
    model = presets.models.folded_layers(vp=reverse)
    xr.testing.assert_identical(model.layers["sediment"]["vp"], vp)
    with pytest.raises(ValueError, match="monotonic"):
        presets.models.folded_layers(vp=vp.isel({axis: [0, 1, 1, -1]}))
    vp[axis].attrs["units"] = "s"
    with pytest.raises(ValueError, match="length units"):
        presets.models.folded_layers(vp=vp)
    vp[axis].attrs.clear()
    with pytest.raises(ValueError, match="length units"):
        presets.models.folded_layers(vp=vp)


def test_invalid_velocity():
    vp = presets.properties.folded_layers_vp()
    with pytest.raises(ValueError, match="dimensions"):
        presets.models.folded_layers(vp=vp.isel(x=0))
    with pytest.raises(ValueError, match="velocity units"):
        presets.models.folded_layers(vp=vp.assign_attrs(units="Pa"))
    vp.values[10, 20] = np.nan
    with pytest.raises(ValueError, match="finite positive"):
        presets.models.folded_layers(vp=vp)


def test_layered_model_round_trip_retains_metadata_and_checks_collisions():
    original = presets.models.folded_layers()
    restored = fs.LayeredModel.from_fs(original.to_fs())
    assert restored.to_fs()["preset"] == original.extra["preset"]
    assert restored.extra["preset"]["vp_source"] == "folded_layers_vp"
    restored.extra["ordering"] = "invalid"
    with pytest.raises(ValueError, match="ordering"):
        restored.to_fs()


def test_verified_download_cache_and_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = b"test asset"
    asset = _assets.Asset(
        "https://example.org/asset", len(data), hashlib.sha256(data).hexdigest()
    )
    calls = []
    responses = iter([data, b"bad", data])

    def fetch(url, *, timeout):
        calls.append(url)
        return io.BytesIO(next(responses))

    monkeypatch.setattr(_assets, "urlopen", fetch)
    with pytest.raises(FileNotFoundError, match="download=True"):
        asset.read(download=False)
    assert calls == []
    assert asset.read(download=True) == data
    assert asset.read(download=False) == data
    assert asset.read(download=True) == data
    assert calls == [asset.url]
    path = next(tmp_path.rglob("asset"))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid cached"):
        asset.read(download=False)
    with pytest.raises(ValueError, match="SHA-256"):
        asset.read(download=True)
    assert path.read_bytes() == b"corrupt"
    assert asset.read(download=True) == data
    assert len(calls) == 3


def test_marmousi_override_needs_no_file(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    vp = fs.DataArray(
        np.full((2, 2), 2.6) * u.km / u.s,
        dims=("z", "x"),
        coords={"x": [0, 9.2] * u.km, "z": [0, 3] * u.km},
    )
    model = presets.models.marmousi(vp=vp, rho=2.2 * u.g / u.cm**3)
    out = model.sample_uniform([3, 3], properties=["vp", "rho"])
    np.testing.assert_allclose(out.vp, 2.6)
    np.testing.assert_allclose(out.rho, 2.2)
    assert not list(tmp_path.iterdir())


def test_marmousi_xdr_layout_and_density(monkeypatch):
    # A synthetic RSF file with different values across the two axes.
    raw = np.full((2301, 751), 1500.0, dtype=">f4")
    raw[1010, 28] = 3175
    monkeypatch.setattr(
        _assets.Asset, "read", lambda self, *, download: b"header" + raw.tobytes()
    )
    model = presets.models.marmousi()
    vp = model.layers["marmousi"]["vp"]
    assert vp.attrs["units"] == "m/s"
    assert vp.dims == ("z", "x")
    assert vp.sel(x=4040, z=112).item() == 3175
    assert vp.x[-1] == 9200 and vp.z[-1] == 3000
    assert model.extra["preset"]["vp_revision"] == vp.attrs["revision"]
    np.testing.assert_allclose(model.sample_uniform([2, 2], properties="rho").rho, 1000)
