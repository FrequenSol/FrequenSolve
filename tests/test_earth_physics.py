"""Material, coordinate and gravity checks independent of the native solver."""

import numpy as np
import pytest
from scipy.optimize import brentq

import frequensolve as fs


def test_voigt_tensor_and_named_stiffness_agree():
    a = np.arange(36).reshape(6, 6) / 10
    C = np.eye(6) * 50 + a + a.T
    idx = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
    tensor = C[idx[:, :, None, None], idx]
    voigt = fs.Stiffness.from_voigt(C, units="GPa")
    assert len(voigt) == 21
    assert fs.Stiffness.from_tensor(tensor * fs.ureg.GPa) == voigt
    assert voigt["c45"].magnitude == pytest.approx(tensor[1, 2, 0, 2])
    model = fs.EarthModel()
    for i, properties in enumerate(
        (voigt, dict(stiffness=tensor * fs.ureg.GPa), dict(stiffness=C * fs.ureg.GPa))
    ):
        model.add_layer(
            name=str(i),
            bottom=10 * (i + 1),
            physics="elastic:anisotropic",
            orientation=fs.Orientation(azimuth=30 * fs.ureg.deg, tilt=0.2, roll=0.3),
            properties=dict(rho=2600, **properties),
        )
    assert model.physics == "elastic"
    wire = model.to_fs()["subdomains"]
    assert "c14" in wire[0]["properties"]
    assert np.shape(wire[1]["properties"]["stiffness"]["value"]) == (3, 3, 3, 3)
    assert np.shape(wire[2]["properties"]["stiffness"]["value"]) == (6, 6)
    restored = fs.EarthModel.from_fs(model.to_fs())
    assert restored.to_fs()["subdomains"] == wire
    # A spatial property must stay addressable as a component.
    restored.layers[1].set_property("c14", fs.Property.expr(0.1, units="GPa"))
    props = restored.to_fs()["subdomains"][1]["properties"]
    assert "stiffness" not in props and "expr" in props["c14"]
    for name in voigt:
        values = model.sample(name, latitude=1, longitude=20, depth=[1, 11, 21])
        np.testing.assert_allclose(values.to("GPa").magnitude, voigt[name].magnitude)
    assert model.sample("phi", latitude=0, longitude=0, depth=3).to(
        "deg"
    ).magnitude == pytest.approx(30.0)
    tensor[2, 0, 1, 0] += 1
    with pytest.raises(ValueError, match="minor"):
        fs.Stiffness.from_tensor(tensor)
    C[1, 2] += 1
    with pytest.raises(ValueError, match="symmetric"):
        fs.Stiffness.from_voigt(C)
    with pytest.raises(ValueError, match="positive definite"):
        fs.Stiffness.from_voigt(-np.eye(6))


@pytest.mark.parametrize("unpack", [True, False])
def test_orthorhombic_and_spatial_orientation(unpack):
    m = fs.LayeredModel(dimension=3, x_limits=[0, 1], y_limits=[0, 1])
    m.add_surface(name="top", depth=0)
    C = np.diag([56, 59, 63, 11, 13, 15]) * fs.ureg.GPa
    props = fs.Stiffness.from_voigt(C) if unpack else dict(stiffness=C)
    m.add_layer(
        physics="elastic:orthorhombic",
        properties=dict(rho=2700, **props),
        orientation=fs.Orientation(tilt=fs.Property.expr(0.2, units="rad")),
    )
    layer = m.layers[0]
    assert "c12" in layer.properties and "c14" not in layer.properties
    assert layer.properties["theta"].expression is not None
    with pytest.raises(ValueError, match="requires"):
        fs.EarthModel().add_layer(
            name="missing",
            bottom=40,
            physics="elastic:anisotropic",
            properties={"rho": 2700, "c11": 10},
        )
    with pytest.raises(ValueError, match="either"):
        fs.EarthModel().add_layer(
            name="duplicate",
            bottom=40,
            physics="elastic:anisotropic",
            properties={"rho": 2700, "c11": 10, "stiffness": np.eye(6)},
        )


def test_prem_ti_attenuation_and_gravity():
    model = fs.EarthModel.prem(
        ellipticity=True,
        rotation=True,
        anisotropy=True,
        attenuation=True,
        gravity="cowling",
    )
    z = np.array([24.4, 79.9, 80.0, 219.0])
    x = 1 - z / 6371

    def sample(k):
        v = model.sample(k, depth=z, latitude=[-89, 45, 0, 19], longitude=5)
        return v.to("km/s").magnitude if k in ("vp", "vs") else v.magnitude

    vp, vs = sample("vp"), sample("vs")
    np.testing.assert_allclose(vp, 0.8317 + 7.2180 * x)
    np.testing.assert_allclose(vs, 5.8582 - 1.4678 * x)
    A = vp**2 * (1 + 2 * sample("epsilon"))
    np.testing.assert_allclose(A, (3.5908 + 4.6172 * x) ** 2)
    np.testing.assert_allclose(
        vs**2 * (1 + 2 * sample("gamma")), (-1.0839 + 5.7176 * x) ** 2
    )
    F = (
        np.sqrt((vp**2 - vs**2) ** 2 + 2 * vp**2 * (vp**2 - vs**2) * sample("delta"))
        - vs**2
    )
    np.testing.assert_allclose(F / (A - 2 * vs**2), 3.3687 - 2.4778 * x)
    np.testing.assert_allclose(sample("qs"), [600, 600, 80, 80])
    w = 4 / 3 * (vs / vp) ** 2
    np.testing.assert_allclose(1 / sample("qp"), (1 - w) / 57823 + w / sample("qs"))
    assert model.layers["upper_mantle"].properties["radial_axis"].to_fs()["value"] == 1
    payload = model.to_fs()
    geo = payload["earth_geometry"]
    assert geo["rotation_rad_s"] == 7.292115e-5
    assert geo["gravity"] == "cowling"
    assert geo["background"]["acceleration_m_s2"][-1] == pytest.approx(9.82, abs=0.02)
    assert fs.EarthModel.from_fs(payload).to_fs()["earth_geometry"] == geo
    assert model.geographic().to_fs()["flattening"] == geo["flattening"]


def test_prem_toroidal_frequencies():
    """Independent radial profile check, without rotation or mesh discretization."""
    earth = fs.EarthModel.prem(anisotropy=True, attenuation=True, ocean=True)
    # The fluid core and ocean exert no tangential traction. Keep each
    # midpoint step inside a single PREM shell between the two fluid regions.
    depths = earth.to_fs()["earth_geometry"]["bottoms_km"]
    edges = 6371 - np.array(depths[depths.index(2891.0) :: -1])
    steps = [
        np.linspace(a, b, 1 + int(np.ceil((b - a) / 4)))
        for a, b in zip(edges, edges[1:])
    ]
    grid = 1000 * np.unique(np.concatenate(steps))
    r = (grid[1:] + grid[:-1]) / 2
    h = np.diff(grid) / 2

    def sample(key):
        return earth.sample(
            key, latitude=0, longitude=0, depth=6371 - r / 1000
        ).magnitude

    rho, vs, qs, gamma = map(sample, ("rho", "vs", "qs", "gamma"))

    def surface_traction(microhz, degree):
        f = microhz * 1e-6
        vertical = rho * (vs * f ** (np.arctan(1 / qs) / np.pi)) ** 2
        horizontal = vertical * (1 + 2 * np.nan_to_num(gamma))
        # Implicit midpoint for displacement W and traction T.
        # W' = W/r + T/L, T' = [(l-1)(l+2)N/r² - rho omega²] W - 3T/r.
        k = (degree - 1) * (degree + 2)
        restoring = k * horizontal / r**2 - rho * (2 * np.pi * f) ** 2
        w, t = 1.0, 0.0
        for a, b, c in zip(h / r, h / vertical, h * restoring):
            det = (1 - a) * (1 + 3 * a) - b * c
            w, t = (
                2 * ((1 + 3 * a) * w + b * t) / det - w,
                2 * (c * w + (1 - a) * t) / det - t,
            )
        return t

    # PREM 0T2, 0T3, 0T4 in microhertz, table 2, p. 4.
    # https://vmu.phys.msu.ru/file/2023/5/2350902.pdf#page=4
    for degree, reference in enumerate([379.16, 586.16, 765.66], start=2):
        frequency = brentq(
            surface_traction, reference - 8, reference + 8, args=(degree,)
        )
        assert frequency == pytest.approx(reference, rel=5e-4)


def test_custom_ellipsoid_and_uniform_sphere():
    m = fs.EarthModel(
        ellipticity=0.01, rotation=1.2 * fs.ureg.rad / fs.ureg.s, gravity="cowling"
    )
    m.add_layer(name="rock", bottom=6371, properties=dict(vp=6000, vs=3500, rho=2700))
    xyz = m.cartesian(latitude=[0, 45, 90], longitude=0, depth=10).to("km").magnitude
    a, b = xyz[0, 0], xyz[2, 2]
    assert a**2 * b == pytest.approx(6361**3)
    assert b / a == pytest.approx(0.99)
    assert xyz[1, 2] / xyz[1, 0] == pytest.approx(0.99**2)
    field = m.to_fs()["earth_geometry"]["background"]
    np.testing.assert_allclose(
        field["acceleration_m_s2"],
        np.asarray(field["radius_km"]) * 1000 * 4 * np.pi * 6.67430e-11 * 2700 / 3,
    )
    with pytest.raises(ValueError, match="flattening"):
        fs.EarthModel(ellipticity=1.1)
    with pytest.raises(ValueError, match="cowling"):
        fs.EarthModel(gravity="full")
