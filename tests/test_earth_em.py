"""One editable Earth, per-physics export and local EM observables."""

import json

import numpy as np
import pytest

import frequensolve as fs
from frequensolve import em
from frequensolve.geometry.frame import CoordinateValue

u = fs.ureg


def ocean_earth():
    floor = fs.Topography(
        latitude=[-90, 0, 90],
        longitude=[-180, 0, 180],
        elevation=[[0, 0, 0], [-4000, 1200, -4000], [0, 0, 0]],
    )
    earth = fs.EarthModel.prem(max_depth=100, topography=floor)
    earth.conductivity = fs.presets.properties.puthe2015()
    earth.add_ocean(conductivity=3.2 * u.S / u.m, width=100 * u.m)
    earth.add_atmosphere(height=5000 * u.km)
    return earth


def test_independent_profile_and_units():
    profile = fs.DataArray(
        [1, 2] * u.mS / u.m,
        dims="depth",
        coords={"depth": [0, 12000] * u.m},
        attrs={"interpolation": "floor"},
    )
    earth = fs.EarthModel.prem(max_depth=80, conductivity=profile)
    loc = dict(latitude=0, longitude=0, depth=[0, 11.9, 12, 80, 81])
    np.testing.assert_allclose(
        earth.sample("conductivity", **loc).to("S/m").magnitude,
        [0.001, 0.001, 0.002, 0.002, np.nan],
    )
    view = earth.for_physics("maxwell")
    assert view.root_count() == earth.root_count()
    assert (
        view.to_fs()["earth_geometry"]["bottoms_km"]
        == earth.to_fs()["earth_geometry"]["bottoms_km"]
    )
    assert [layer.name for layer in view.layers] == [
        layer.name for layer in earth.layers
    ]
    with pytest.raises(ValueError, match="monotonic"):
        earth.conductivity = profile.assign_coords(depth=[0, 0])
    with pytest.raises(ValueError, match="positive"):
        earth.conductivity = 0 * u.S / u.m
    with pytest.raises(ValueError, match="either"):
        earth.resistivity = 3 * u.ohm * u.m
    with pytest.raises(TypeError, match="DataArray"):
        earth.conductivity = "puthe2015"
    rho = fs.EarthModel.prem(max_depth=30, resistivity=3 * u.ohm * u.m)
    assert rho.sample("resistivity", latitude=0, longitude=0).to("ohm*m").magnitude == 3
    ref = fs.EarthModel.prem(conductivity=fs.presets.properties.puthe2015())
    np.testing.assert_allclose(
        ref.sample(
            "conductivity", latitude=0, longitude=0, depth=[0, 10, 660, 2889, 2890]
        ).magnitude,
        [0.001814, 0.001829, 0.07604, 2.362, 1e5],
    )


def test_ocean_layer_override_and_roundtrip():
    earth = fs.presets.models.prem(
        ocean=True, conductivity=fs.presets.properties.puthe2015()
    )
    earth.layers["ocean"].conductivity = 3.2 * u.S / u.m
    restored = fs.EarthModel.from_fs(json.loads(json.dumps(earth.to_fs())))
    for model in (earth, restored):
        assert model.layers["ocean"].conductivity == 3.2 * u.S / u.m
        assert model.layers["ocean"].physics == "acoustic"
        assert "conductivity" not in model.layers["ocean"].properties
        assert model.for_physics("em").root_count() == model.root_count()
        values = model.sample(
            "conductivity", latitude=0, longitude=0, depth=[0, 2.999, 3, 10]
        )
        np.testing.assert_allclose(values.magnitude, [3.2, 3.2, 0.001814, 0.001829])


@pytest.mark.parametrize("atmosphere", [False, True])
def test_bathymetric_ocean_export_and_pointwise_shoreline(tmp_path, atmosphere):
    relief = fs.Topography(
        latitude=[-1, 1], longitude=[0, 2], elevation=[[-3000, 1000], [-3000, 1000]]
    )
    earth = fs.presets.models.prem(
        latitude=(-1, 1),
        longitude=(0, 2),
        max_depth=30,
        ocean=True,
        topography=relief,
        conductivity=fs.presets.properties.puthe2015(),
    )
    sea = dict(latitude=0, longitude=1)
    assert earth.sample("conductivity", **sea).m_as("S/m") == pytest.approx(3.2)
    earth.layers["ocean"].conductivity = 4000 * u.mS / u.m
    if atmosphere:
        earth.add_atmosphere(height=200 * u.km)
    project = fs.Project(name="both", path=tmp_path / "inputs")
    seismic = project.new_simulation("waves", physics=earth.physics, dimension=3)
    mt = project.new_simulation("mt", physics="em", dimension=3)
    seismic += earth
    mt += earth
    mt += earth.geographic()
    payload = mt.to_fs()["Model"]
    assert "reduced_water" not in payload
    assert len(payload["subdomains"]) == earth.root_count() + int(atmosphere)
    upper = payload["surfaces"][int(atmosphere)]
    assert upper["height"] == relief.elevation.ravel().tolist()
    assert upper["min_height"] == 0
    assert seismic.to_fs()["Model"]["reduced_water"]["dry"] == "constrain"
    assert earth.topography is relief
    mt.mesh.set_adapt(order=1, epw=1, f_adapt=0.01 * u.Hz)
    restored = fs.SeismicSimulation.load(mt.save()).model
    for model in (earth, fs.EarthModel.from_fs(earth.to_fs()), restored):
        np.testing.assert_allclose(
            model.elevation(latitude=0, longitude=[1, 1.5, 1.75]).m_as("m"), [0, 0, 500]
        )
        np.testing.assert_allclose(
            model.sample("conductivity", depth=[-0.25, 0, 0.8, 1, 10], **sea).m_as(
                "S/m"
            ),
            [np.nan, 4, 4, 0.001814, 0.001829],
        )
        np.testing.assert_allclose(
            model.sample("conductivity", latitude=0, longitude=[1.5, 1.75]).m_as("S/m"),
            [0.001814, 0.001814],
        )


@pytest.mark.parametrize("relief", [None, "earth_relief"])
def test_seawater_default_before_or_after_setting_resistivity(relief):
    options = dict(ocean=True, topography=relief, max_depth=30)
    early = fs.EarthModel.prem(**options, resistivity=1000)
    late = fs.EarthModel.prem(**options)
    late.resistivity = 1000 * u.ohm * u.m
    for earth in (early, late, fs.EarthModel.from_fs(late.to_fs())):
        values = earth.sample("resistivity", latitude=0, longitude=-150, depth=[0, 8])
        np.testing.assert_allclose(values.m_as("ohm*m"), [1 / 3.2, 1000])


def test_depth_units_and_axis_rules_survive_hdf5(tmp_path):
    sigma = fs.DataArray(
        [[1, 2], [3, 4]] * u.mS / u.m,
        dims=("depth", "longitude"),
        coords={"depth": [0, 12000] * u.m, "longitude": [0, 20] * u.degree},
        attrs={"interpolation": {"depth": "floor"}},
    )
    earth = fs.EarthModel.prem(max_depth=50, conductivity=sigma)
    project = fs.Project(name="region", path=tmp_path / "inputs")
    sim = project.new_simulation("mt", dimension=3, physics="em")
    sim += earth
    sim += earth.geographic()
    restored = fs.SeismicSimulation.load(sim.save()).model
    for model in (earth, restored):
        values = model.sample(
            "conductivity", latitude=0, longitude=10, depth=[11.9, 12, 30]
        )
        np.testing.assert_allclose(
            values.magnitude, [0.0015, 0.0035, 0.0035], rtol=1e-6
        )


def test_layer_and_inclusion_precedence():
    earth = fs.EarthModel.prem(max_depth=50, conductivity=0.1 * u.S / u.m)
    earth.layers["upper_crust"].conductivity = fs.DataArray(
        [0.2, 0.3] * u.S / u.m,
        dims="depth",
        coords={"depth": [0, 10] * u.km},
        attrs={"interpolation": "floor"},
    )
    earth.add_rbf_inclusion(
        fs.RBFSurface(
            "chamber",
            centers=earth.cartesian(latitude=0, longitude=0, depth=[10]),
            support_radius=4 * u.km,
            bias=0.5 * u.km,
            coefficients=[-2] * u.km,
        ),
        layer="upper_crust",
        width=0.1 * u.km,
        properties={"conductivity": 0.7 * u.S / u.m},
    )
    for model in (earth, fs.EarthModel.from_fs(earth.to_fs())):
        values = model.sample(
            "conductivity", latitude=0, longitude=0, depth=[5, 10, 14, 15]
        )
        np.testing.assert_allclose(values.magnitude, [0.2, 0.7, 0.3, 0.1])
        assert model.for_physics("em").root_count() == earth.root_count()


def test_shared_export_and_explicit_geo(tmp_path):
    earth = ocean_earth()
    project = fs.Project(name="planet", path=tmp_path / "models")
    elastic = project.new_simulation("seismic", physics=earth.physics, dimension=3)
    mt = project.new_simulation("electrical", physics="em", dimension=3)
    elastic += earth
    mt += earth
    assert not any(s.name == "geo" for s in mt.coordinate_systems)
    with pytest.raises(ValueError, match="Register"):
        em.local_fields(
            np.zeros((1, 6, 1)), stations=[[0, 0]], system="geo", simulation=mt
        )
    mt += earth.geographic()
    assert elastic.to_fs()["Model"]["subdomains"][0]["physics"] == "elastic"
    data = mt.to_fs()
    assert data["Mesh"]["generator"]["_type"] == "EarthMeshGenerator"
    assert "profiles" not in data["Model"]["earth_geometry"]
    assert data["Model"]["subdomains"][0]["physics"] == "em:vacuum"
    sigma = data["Model"]["subdomains"][1]["properties"]["conductivity"]
    assert sigma["blend"]["upper_surface"] == "earth_interface_1"
    assert sigma["blend"]["inside"]["interpolation"] == "floor"
    assert sigma["blend"]["inside"]["system"] == "geo"
    assert [d["physics"] for d in data["Model"]["subdomains"][1:]] == [
        "em:geophysics"
    ] * 3
    mt.mesh.set_adapt(order=1, epw=1, f_adapt=0.01 * u.Hz)
    restored = fs.SeismicSimulation.load(mt.save())
    raw = fs.EarthModel.from_fs(json.loads(json.dumps(earth.to_fs())))
    assert raw.physics == earth.physics and raw.for_physics("em").root_count() == 24
    sea = dict(latitude=0, longitude=180)
    assert raw.elevation(**sea).magnitude == -4000
    assert restored.model.elevation(**sea).magnitude == 0
    for model in (earth, raw, restored.model):
        assert model.sample("conductivity", **sea).magnitude == pytest.approx(3.2)
        assert model.sample(
            "conductivity", latitude=0, longitude=0
        ).magnitude == pytest.approx(0.001814)
        expected = [np.nan, 3.2, (3.2 + 0.001814) / 2, 0.001814, 0.001829]
        np.testing.assert_allclose(
            model.sample("conductivity", **sea, depth=[-1, 3.9, 3.95, 4, 10]).magnitude,
            expected,
        )
    assert np.isnan(earth.sample("Vp", depth=2, **sea).magnitude)
    assert not any(s.name == "geo" for s in elastic.coordinate_systems)


def test_shared_rbf_clipped_to_seismic_host():
    model = fs.EarthModel.prem(max_depth=40)
    model.conductivity = fs.presets.properties.puthe2015()
    center = model.cartesian(latitude=0, longitude=0, depth=[10])
    chamber = fs.RBFSurface(
        "magma",
        centers=center,
        support_radius=15 * u.km,
        bias=0.5 * u.km,
        coefficients=[-3] * u.km,
    )
    model.add_rbf_inclusion(
        chamber,
        layer="upper_crust",
        width=0.24 * u.km,
        properties={"Vp": 4300, "Vs": 1500, "conductivity": 500 * u.mS / u.m},
    )
    restored = fs.EarthModel.from_fs(model.to_fs())
    assert restored.sample("Vs", latitude=0, longitude=0, depth=10).magnitude == 1500
    for m in (
        model,
        restored,
        fs.EarthModel.from_fs(restored.for_physics("em").to_fs()),
    ):
        np.testing.assert_allclose(
            m.sample(
                "conductivity", latitude=0, longitude=0, depth=[9, 10, 11, 15]
            ).magnitude,
            [0.5, 0.5, 0.5, 0.001829],
        )
        np.testing.assert_allclose(
            m.sample("conductivity", latitude=0, longitude=30, depth=[9, 10]).magnitude,
            [0.001814, 0.001829],
        )


def test_ned_observables_and_single_source(tmp_path):
    earth = fs.EarthModel.prem()
    sim = fs.Project(name="local", path=tmp_path / "geo").new_simulation(
        "mt", physics="em", dimension=3
    )
    geo = earth.geographic("stations")
    sim += geo
    sites = CoordinateValue(
        [[0, 0, 0], [np.pi / 2, 0, 0]], units=["rad", "rad", "km"], system="stations"
    )
    field = np.arange(1, 7)[None, :, None] * np.ones((2, 1, 1))
    ned = em.local_fields(field, stations=sites, simulation=sim)
    np.testing.assert_allclose(
        ned[..., 0], [[3, 2, -1, 6, 5, -4], [3, -1, -2, 6, -4, -5]], atol=1e-15
    )
    enu = em.local_fields(
        field,
        stations=np.array([[0, 0], [np.pi / 2, 0]]) * u.rad,
        system=geo,
        components=("east", "north", "up"),
    )
    np.testing.assert_allclose(
        enu[..., 0], [[2, 3, 1, 5, 6, 4], [-1, 3, 2, -4, 6, 5]], atol=1e-15
    )
    x = np.array([[0, 0], [2, 3], [1, 0], [-0.1, -0.2], [0, 1], [1, 0]], dtype=complex)
    x[3:] *= em.MU0
    resp = em.MTResponse(
        x,
        frequency_hz=0.01,
        dimension=3,
        stations=[0, 0],
        system="stations",
        simulation=sim,
    )
    np.testing.assert_allclose(resp.transfer, [[1, 0], [2, 3], [0.1, 0.2]])
    with pytest.raises(ValueError, match="latitude"):
        geo.local_basis([0, 91])
    with pytest.raises(ValueError, match="axes"):
        em.local_fields(
            field, stations=sites, system=geo, components=("east", "east", "up")
        )
    with pytest.raises(ValueError, match="stations"):
        em.local_fields(field, system=geo)


def test_geographic_response_and_adjoint():
    rng = np.random.default_rng(902)

    def random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    options = dict(
        frequency_hz=0.015,
        dimension=3,
        system=fs.EarthModel.prem().geographic(),
        stations=[[0, 0], [90, 90], [180, -45], [-2, 55]],
        components=("east", "north", "up"),
    )
    x = random((3, 4, 6, 2))
    dx = random(x.shape)
    for arr in (x, dx):
        arr[..., 3:, :] *= em.MU0
    objective = em.MTObjective(random((3, 4, 3, 2)), floor=0.8, **options)
    op = objective.linearize(x)
    dual = random(op.residual.shape)
    np.testing.assert_allclose(
        np.vdot(op.jvp(dx), dual), np.vdot(dx, op.vjp(dual)), rtol=1e-12
    )
    eps = 1e-6
    diff = (
        objective.linearize(x + eps * dx).residual
        - objective.linearize(x - eps * dx).residual
    ) / (2 * eps)
    np.testing.assert_allclose(op.jvp(dx), diff, rtol=1e-7, atol=1e-8)


def test_no_silent_rotation_or_unit_mismatch():
    local = fs.CoordinateSystem.cartesian(
        "local", axis_alignment={"x": "north", "y": "west"}
    )
    field = np.array([[1], [2], [3], [4], [5], [6]])
    np.testing.assert_allclose(
        em.local_fields(field, system=local)[:, 0], [2, -1, 3, 5, -4, 6]
    )
    frame = fs.EarthModel.prem().geographic()
    with pytest.raises(ValueError, match="angular"):
        frame.local_basis([0, 0] * u.m)
    with pytest.raises(ValueError, match="Station coordinates"):
        em.local_fields(field, system=frame, stations=[[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="different system"):
        frame.local_basis(CoordinateValue([1, 2], system="other"))


def test_ocean_above_datum_and_central_sample():
    land = fs.Topography(latitude=[-90, 90], longitude=[-180, 180], elevation=100)
    earth = fs.EarthModel.prem(topography=land)
    earth.conductivity = 0.003 * u.S / u.m
    earth.add_ocean(sea_level=500 * u.m)
    np.testing.assert_allclose(
        earth.sample(
            "conductivity", latitude=0, longitude=0, depth=[-0.45, 0, 6371]
        ).magnitude,
        [3.2, 0.003, 0.003],
    )
