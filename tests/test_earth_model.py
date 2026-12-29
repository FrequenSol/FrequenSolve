"""Offline Earth authoring, geographic sampling and simulation round trips."""

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs

u = fs.ureg
WINDOW = dict(latitude=(-1, 1), longitude=(179, -179))
ROCK = {"Vp": 5800, "Vs": 3200, "Rho": 2600}


def hill(peak=1500):
    return fs.Topography(
        latitude=[-1, 0, 1],
        longitude=[179, 180, 181],
        elevation=[[0, 0, 0], [0, peak, 0], [0, 0, 0]],
    )


def test_prem_reference_speeds_across_discontinuities():
    earth = fs.EarthModel.prem()
    assert earth.physics == "coupled"
    assert earth.layers["outer_core"].physics == "acoustic"
    assert earth.layers["inner_core"].physics == "elastic"
    points = dict(latitude=0, longitude=30, depth=[-1, 0, 15, 100, 1000, 3000, 6371])
    mantle, lower, fluid = 1 - np.array([100, 1000, 3000]) / 6371
    np.testing.assert_allclose(
        earth.sample("vp", **points).to("km/s").magnitude,
        [
            np.nan,
            5.8,
            6.8,
            4.1875 + 3.9382 * mantle,
            24.952 - 40.4673 * lower + 51.4832 * lower**2 - 26.6419 * lower**3,
            11.0487 - 4.0362 * fluid + 4.8023 * fluid**2 - 13.5732 * fluid**3,
            11.2622,
        ],
    )
    vs = earth.sample("Vs", **points).to("km/s").magnitude
    assert np.isnan(vs[-2]) and vs[-1] == pytest.approx(3.6678)
    assert earth.sample("Rho", latitude=67, longitude=-15, depth=6371).to(
        "g/cc"
    ).magnitude == pytest.approx(13.0885)
    assert len(earth.to_fs()["earth_geometry"]["interfaces"]) == 11


def test_shell_clips_final_layer_and_can_include_ocean():
    shell = fs.EarthModel.prem(max_depth=12000 * u.m, ocean=True)
    assert shell.max_depth == 12
    assert [layer.name for layer in shell.layers] == ["ocean", "upper_crust"]
    np.testing.assert_allclose(
        shell.sample("Vp", latitude=50, longitude=-120, depth=[0, 3, 12, 13]).magnitude,
        [1450, 5800, 5800, np.nan],
    )
    assert len(shell.to_fs()["earth_geometry"]["interfaces"]) == 3


def test_reduced_ocean_follows_interpolated_terrain_across_dateline():
    bed = fs.Topography(
        latitude=[-1, 1],
        longitude=[179, 181],
        elevation=[[-2000, 2000], [-2000, 2000]],
    )
    earth = fs.presets.models.prem(**WINDOW, max_depth=30, ocean=True, topography=bed)
    assert earth.physics == "elastic"
    assert earth.layers["ocean"].physics == "acoustic"
    assert earth.root_count() == len(earth.subdomains) == 3
    assert len(earth.layers) == 4
    earth.layers["ocean"].modes = 3
    payload = earth.to_fs()
    assert payload["reduced_water"] == {
        "surface": "earth_interface_0",
        "support": "surface",
        "dry": "constrain",
        "profile": "modes",
        "modes": 3,
        "fluid_density": pytest.approx(1020),
        "fluid_bulk_modulus": pytest.approx(1020 * 1450**2),
    }
    assert payload["subdomains"][0]["name"] == "upper_crust"
    for model in (earth, fs.EarthModel.from_fs(json.loads(json.dumps(payload)))):
        assert model.layers["ocean"].modes == 3
        loc = dict(latitude=0, longitude=[179.5, 180, -179.5])
        np.testing.assert_allclose(model.elevation(**loc).m_as("m"), [0, 0, 1000])
        np.testing.assert_allclose(
            model.sample("Vp", **loc).magnitude, [1450, 5800, 5800]
        )
        np.testing.assert_allclose(
            model.sample("Vp", **loc, depth=1).magnitude, [5800, 5800, 5800]
        )
        assert np.isnan(model.sample("Vs", **loc).magnitude[0])
        assert model.sample("rho", latitude=0, longitude=179, depth=1).m_as(
            "kg/m^3"
        ) == pytest.approx(1020)
        assert np.isnan(
            model.sample("Vp", latitude=0, longitude=179, depth=-1).magnitude
        )
    earth.layers["ocean"].modes = 0
    with pytest.raises(ValueError, match="modes"):
        earth.to_fs()


def test_cartesian_axes_and_units():
    model = fs.EarthModel(radius=5000 * u.m)
    pos = model.cartesian(latitude=[0, 0, 90], longitude=[0, 90, -45], depth=1 * u.km)
    np.testing.assert_allclose(pos.to("km").magnitude, 4 * np.eye(3), atol=1e-12)
    assert model.geographic().to_fs()["earth_radius"]["value"] == 5
    with pytest.raises(ValueError, match="exceeds"):
        model.cartesian(latitude=0, longitude=0, depth=6)


def test_reduced_ocean_job_compatibility(tmp_path):
    earth = fs.EarthModel.prem(
        ocean=True, topography=hill(-2000), **WINDOW, max_depth=30
    )
    project = fs.Project(name="sheet", path=tmp_path / "sheet")
    sim = project.new_simulation("waves", physics=earth.physics, dimension=3)
    sim += earth
    sim.mesh.set_adapt(order=2, epw=1, f_adapt=0.03 * u.Hz)

    def pulse(scheme):
        return fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 10, 0.1, scheme=scheme),
            source=fs.TimeFunction.ricker(0.01, delay=2.0),
        )

    assert not pulse("newmark").validate().errors
    with pytest.raises(ValueError, match="implicit seismic"):
        pulse("central_difference")
    job = fs.FrequencyDomainJob("freq", sim, f_list=[0.01] * u.Hz)
    assert any("implicit seismic" in issue.message for issue in job.validate().errors)
    with pytest.raises(ValueError, match="implicit seismic"):
        job.save()
    saved = fs.SeismicSimulation.load(sim.save())
    assert saved.model.has_reduced_water
    assert (
        saved.to_fs()["Model"]["reduced_water"] == sim.to_fs()["Model"]["reduced_water"]
    )
    assert saved.model.root_count() == 3


def test_bundled_earth_relief_seams_and_ocean_floor():
    grid = fs.Topography.earth_relief()
    assert grid.elevation.shape == (181, 361)
    assert grid(latitude=0, longitude=-150).magnitude < -2000
    assert grid(latitude=32, longitude=87).magnitude > 3000
    assert grid(latitude=45, longitude=180) == grid(latitude=45, longitude=-180)
    assert grid(latitude=90, longitude=51) == grid(latitude=90, longitude=-14)
    model = fs.EarthModel.prem(topography=grid)
    assert model.mesh_generator().n == (1, 1)
    assert np.isnan(model.sample("Vp", latitude=0, longitude=-150, depth=0).magnitude)
    assert model.sample("Vp", latitude=0, longitude=-150).magnitude == 5800


def test_topography_periodic_and_callable():
    t = fs.Topography(
        latitude=[1, -1],
        longitude=[0, 90, 180, 270],
        elevation=lambda y, x: (y + np.cos(np.deg2rad(x))) * u.km,
        periodic=True,
    )
    np.testing.assert_allclose(
        t(latitude=0, longitude=[315, -45, 360]).magnitude, [500, 500, 1000]
    )
    with pytest.raises(ValueError, match="cover"):
        t(latitude=5, longitude=0)
    with pytest.raises(ValueError, match="seam"):
        fs.Topography(latitude=[0, 1], longitude=[0, 360], elevation=[[1, 2], [3, 3]])
    with pytest.raises(ValueError, match="pole"):
        fs.Topography(latitude=[0, 90], longitude=[0, 1], elevation=[[0, 0], [1, 2]])
    with pytest.raises(ValueError, match="monotone"):
        fs.Topography(latitude=[0, 0], longitude=[0, 1], elevation=np.zeros((2, 2)))


def test_custom_internal_interface_and_dateline():
    grid = xr.DataArray(
        [[0, 0], [2, 0], [0, 0]],
        dims=("lon", "lat"),
        coords={"lat": [1, -1], "lon": [181, 180, 179]},
        attrs={"units": "km"},
    )
    model = fs.EarthModel(**WINDOW, topography=hill())
    model.add_layer(name="cap", bottom=10, properties=ROCK, topography=grid)
    model.add_layer(name="base", bottom=20, properties={**ROCK, "Vp": 6500})
    assert model.longitude == (179, 181)
    loc = dict(latitude=0, longitude=-180)
    np.testing.assert_allclose(
        model.cartesian(**loc).magnitude, [-6372.5, 0, 0], atol=1e-12
    )
    np.testing.assert_allclose(
        model.sample("Vp", **loc, depth=[-2, -1, 8, 9, 20, 21]).magnitude,
        [np.nan, 5800, 5800, 6500, 6500, np.nan],
    )
    assert model.sample("Vp", latitude=0, longitude=-179.5, depth=9).magnitude == 5800
    with pytest.raises(ValueError, match="outside"):
        model.elevation(latitude=0, longitude=1)
    assert model.mesh_generator(n=(2, 3)).n == (2, 3)


def test_crossing_between_corners_rejected_before_export():
    model = fs.EarthModel.prem(max_depth=1, **WINDOW, topography=hill(-1500))
    with pytest.raises(ValueError, match="crosses"):
        model.mesh_generator()
    with pytest.raises(ValueError, match="cover"):
        fs.EarthModel.prem(topography=hill()).to_fs()


@pytest.mark.parametrize(
    "options",
    [
        {"latitude": (0, 1)},
        {**WINDOW, "latitude": (0, 90)},
        {**WINDOW, "longitude": (-180, 180)},
        {**WINDOW, "latitude": (30, 20)},
        {**WINDOW, "max_depth": 6371},
        {"max_depth": -1},
    ],
)
def test_bad_regions(options):
    with pytest.raises(ValueError):
        fs.EarthModel.prem(**{"max_depth": 10, **options})


def test_inclusions_preserve_radial_gradient_and_validate_first():
    model = fs.EarthModel.prem(max_depth=100, **WINDOW)
    loc = dict(latitude=0, longitude=180, depth=50)
    background = model.sample("Vp", **loc)
    params = dict(name="lens", radius=3, **loc)
    with pytest.raises(ValueError, match="no "):
        model.add_inclusion(**params, properties={"Vp": 5000, "bogus": 1})
    assert model.sample("Vp", **loc) == background
    host = model.add_inclusion(**params, properties={"Vp": 5 * u.km / u.s})
    assert host.name == "upper_mantle"
    assert model.sample("Vp", **loc).magnitude == pytest.approx(5000)
    assert model.sample(
        "Vp", latitude=0, longitude=179.8, depth=50
    ).magnitude == pytest.approx(background.magnitude)
    with pytest.raises(ValueError, match="overlap"):
        model.add_inclusion(name="again", radius=1, properties={"Vp": 5200}, **loc)
    with pytest.raises(ValueError, match="one layer"):
        model.add_inclusion(
            name="cross",
            latitude=0,
            longitude=180,
            depth=14,
            radius=2,
            properties={"Vp": 5200},
        )


def test_save_and_reload_without_external_mesh(tmp_path):
    model = fs.EarthModel.prem(name="island", **WINDOW, max_depth=40, topography=hill())
    loc = dict(latitude=0, longitude=-180, depth=8)
    model.add_inclusion(
        name="melt", **loc, radius=3000 * u.m, properties={"Vp": 4300, "Vs": 1500}
    )
    project = fs.Project(name="earth", path=tmp_path / "project")
    sim = project.new_simulation("window", dimension=3, physics=model.physics)
    sim += model
    sim += model.geographic()
    sim.mesh.set_adapt(order=3, epw=2, f_adapt=0.1 * u.Hz)
    sim.mesh.add_surface_grading("melt", d1=4 * u.km, factor=2)
    file = Path(sim.save())
    data = json.loads(file.read_text())
    assert "file" not in data["Mesh"]
    assert data["Mesh"]["generator"]["_type"] == "EarthMeshGenerator"
    assert data["Mesh"]["generator"]["n"] == [1, 1]
    assert len(data["Model"]["subdomains"]) == 3
    restored = fs.SeismicSimulation.load(file)
    assert isinstance(restored.model, fs.EarthModel)
    assert restored.model.name == "island"
    assert restored.model.sample("Vp", **loc).magnitude == pytest.approx(4300)
    assert restored.model.elevation(latitude=0, longitude=180).magnitude == 1500
    assert restored.model.to_fs()["earth_geometry"] == data["Model"]["earth_geometry"]
    assert isinstance(restored.mesh.mesh, fs.EarthMeshGenerator)
    assert restored.mesh.mesh.n == (1, 1)


@pytest.mark.parametrize("counts", [0, False, 1.5, (1,), (-1, 2), (1, 2)])
def test_invalid_globe_counts(counts):
    with pytest.raises(ValueError):
        fs.EarthModel.prem().mesh_generator(n=counts)


def test_root_counts_depend_on_geometry_and_materials_only():
    globe = fs.EarthModel.prem()
    assert globe.root_count() == 67
    assert globe.root_count(2) == 6 * 4 * 11 + 8
    globe.topography = "earth_relief"
    assert globe.root_count() == 67
    assert fs.EarthModel.prem(max_depth=30).root_count() == 18
    window = fs.EarthModel.prem(latitude=(-10, 50), longitude=(170, -100), max_depth=5)
    assert window.root_count() == 4
    assert window.root_count(n=(3, 4)) == 12


def test_prem_phase_velocity_reference_is_one_hz_without_enabling_losses():
    model = fs.EarthModel.prem(max_depth=40, **WINDOW)
    reference = {"value": 1, "units": "Hz"}
    saved = model.to_fs()
    assert saved["attenuation"] == {"model": "none", "reference_frequency": reference}
    restored = fs.EarthModel.from_fs(saved)
    assert restored.reference_frequency == reference
    restored.attenuation = fs.AttenuationConfig(
        "gsls", f_ref=restored.reference_frequency, f_min=0.1 * u.Hz, f_max=2 * u.Hz
    )
    assert restored.to_fs()["attenuation"]["reference_frequency"] == reference
    assert fs.EarthModel().attenuation is None


def test_model_selects_its_own_relief():
    earth = fs.EarthModel.prem(topography="earth_relief")
    assert isinstance(earth.topography, fs.Topography)
    expected = fs.Topography.earth_relief()
    np.testing.assert_array_equal(earth.topography.elevation, expected.elevation)
    with pytest.raises(ValueError, match="Unknown topography"):
        earth.topography = "unknown"
    earth.topography = None
    assert earth.elevation(latitude=0, longitude=-150).magnitude == 0


def test_earth_defaults_respect_overrides_and_model_replacement(tmp_path):
    earth = fs.EarthModel.prem(**WINDOW, max_depth=40, ellipticity=True)
    sim = fs.SeismicSimulation(
        name="earth",
        dimension=3,
        physics=earth.physics,
        project_path=tmp_path,
        model=earth,
    )
    assert not sim.coordinate_systems
    sim.mesh.set_adapt(order=3, epw=2)
    mesh = sim.to_fs()["Mesh"]
    assert mesh["generator"]["n"] == [1, 1]
    assert mesh["adapt"] == sim.mesh.to_fs()["adapt"]
    assert sim.mesh.mesh is None
    sim += fs.ModelBase(dimension=3)
    assert not sim.coordinate_systems
    assert "generator" not in sim.to_fs()["Mesh"]

    sim += earth.geographic("stations")
    sim += earth
    sim += earth.geographic()
    sim += earth.mesh_generator(n=(2, 4))
    assert sim.to_fs()["Mesh"]["generator"]["n"] == [2, 4]
    assert [frame.name for frame in sim.coordinate_systems] == ["stations", "geo"]
    sim += fs.MeshManager(file=tmp_path / "existing.gmp", format="gmp")
    mesh = sim.to_fs()["Mesh"]
    assert "generator" not in mesh and mesh["format"] == "gmp"
    assert sim.coordinate_systems["geo"].to_fs() == earth.geographic().to_fs()


def test_rbf_inclusion_blend_round_trip_and_clipping():
    model = fs.EarthModel.prem(**WINDOW, max_depth=40)
    loc = dict(latitude=0, longitude=180)
    surface = fs.RBFSurface(
        "melt",
        centers=model.cartesian(**loc, depth=[8, 16]),
        support_radius=4000 * u.m,
        coefficients=[-1, -1] * u.km,
        bias=187.5 * u.m,
    )
    # At half the support radius Wendland C2 is 3/16, exactly cancelling the bias.
    host = model.add_rbf_inclusion(
        surface,
        layer="upper_crust",
        width=200 * u.m,
        properties={"Vp": 4300, "Vs": 1.5 * u.km / u.s},
    )
    assert isinstance(host.properties["vp"], fs.BlendProperty)
    assert model.root_count() == 3
    for earth in (model, fs.EarthModel.from_fs(model.to_fs())):
        point = dict(latitude=0, longitude=-180, depth=[8, 10, 12, 16])
        np.testing.assert_allclose(
            earth.sample("vp", **point).magnitude, [4300, 5050, 5800, 6800]
        )
        assert earth.sample("vs", **loc, depth=10).magnitude == pytest.approx(2350)
        assert earth.sample("rho", **loc, depth=8).magnitude == pytest.approx(2600)
        assert earth.implicit_surfaces["melt"].evaluate(
            earth.cartesian(**loc, depth=10)
        ).to("m").magnitude == pytest.approx(0)


def test_rbf_inclusion_invalid_definition_is_atomic():
    earth = fs.EarthModel.prem(max_depth=40)
    shape = fs.RBFSurface("melt", 4, [[-6363, 0, 0]], [-1], bias=0.5)
    params = dict(layer="upper_crust", properties={"Vp": 4300}, width=0.1)
    with pytest.raises(ValueError, match="3D"):
        earth.add_rbf_inclusion(fs.RBFSurface("flat", 4, [[0, 0]], [-1]), **params)
    with pytest.raises(ValueError, match="bias"):
        earth.add_rbf_inclusion(shape, **{**params, "width": 1.5})
    with pytest.raises(ValueError, match="has no"):
        earth.add_rbf_inclusion(
            shape, **{**params, "properties": {"Vp": 4300, "nonsense": 0}}
        )
    with pytest.raises(ValueError, match="constant host"):
        earth.add_rbf_inclusion(shape, **{**params, "layer": earth.layers[-1].name})
    assert not earth.implicit_surfaces
    assert earth.layers["upper_crust"].properties["vp"].is_constant
    earth.add_rbf_inclusion(shape, **params)
    assert earth.sample(
        "vp", latitude=0, longitude=180, depth=8
    ).magnitude == pytest.approx(4300)
