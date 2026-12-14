"""Geophysical Maxwell authoring, physical conventions and adjoint checks."""

import h5py
import numpy as np
import pytest

from frequensolve import em
from frequensolve.seismic import Acquisition


@pytest.mark.parametrize("dim", [2, 3])
def test_layered_survey(dim):
    survey = em.magnetotelluric(
        np.zeros((4, dim)), resistivity_ohm_m=[30, 100], thickness_m=[400]
    )
    saved = survey.to_fs()
    waves = saved["impedance_sources"]["waves"]
    assert waves[1]["electric"] == ([0, 0, -1] if dim == 2 else [0, 1, 0])
    assert saved["impedance_sources"]["background"]["layers"] == [
        {"resistivity_ohm_m": 30, "thickness_m": 400},
        {"resistivity_ohm_m": 100},
    ]
    assert Acquisition.from_fs(saved).source_field_count() == 2
    with pytest.raises(ValueError, match="half-space"):
        em.magnetotelluric([[0, 1]], resistivity_ohm_m=[100], thickness_m=[5])


@pytest.mark.parametrize(
    "kind,units",
    [
        ("electric_current", ("A", "A*m")),
        ("magnetic_current", ("V", "V*m")),
        ("magnetic_dipole", ("A*m", "A*m^2")),
    ],
)
@pytest.mark.parametrize("dim", [2, 3])
def test_source_moments(dim, kind, units):
    survey = em.controlled_source(
        np.ones((2, dim)),
        np.zeros((2, dim)),
        direction=[[1, 0, 0], [0, 1, 0]],
        kind=kind,
        moment=8,
    )
    payload = Acquisition.from_fs(survey.to_fs()).to_fs()["source_geometry"]
    assert payload["kind"] == kind
    assert payload["defaults"]["amplitude"] == {"units": units[dim - 2], "value": 8}
    assert payload["sources"][1]["direction"] == [0, 1, 0]


def test_bad_geometry():
    with pytest.raises(ValueError, match="unit direction"):
        em.controlled_source([[0, 1]], [[1, 2]], direction=[0, 1], moment=1.0)
    with pytest.raises(ValueError, match="dimensions"):
        em.controlled_source([[0, 1]], [[1, 2, 3]], direction=[1, 0, 0], moment=1.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_mixed_halfspace_and_linearization(dim):
    # A synthetic Z with known signed phases and nonzero vertical magnetic field.
    z = np.sqrt(1j * 2 * np.pi * 4 * em.MU0 * 100)
    earth = np.array([[0, z], [-z, 0], [0, 0], [1, 0], [0, 1], [0.12j, 0.05]])
    earth[3:] *= em.MU0
    if dim == 2:
        earth = earth[[0, 2, 1, 3, 5, 4]]
        earth[[2, 5]] *= -1
    fields = np.stack([earth, earth @ [[2j, 1], [1, 0.5j]]])

    def response(x):
        return em.MTResponse(x, frequency_hz=4, dimension=dim)

    base = response(fields)
    np.testing.assert_allclose(base.apparent_resistivity_ohm_m[:, 0, 1], 100)
    np.testing.assert_allclose(base.phase_deg[:, 0, 1], 45)
    np.testing.assert_allclose(base.phase_deg[:, 1, 0], -135)
    np.testing.assert_allclose(base.tipper, [[0.12j, 0.05]] * 2, atol=1e-14)
    rng = np.random.default_rng(10)
    delta = rng.normal(size=fields.shape) + 1j * rng.normal(size=fields.shape)
    delta[:, 3:] *= em.MU0
    dual = delta[:, :3]
    eps = 1e-6
    fd = (
        response(fields + eps * delta).transfer
        - response(fields - eps * delta).transfer
    ) / (2 * eps)
    np.testing.assert_allclose(base.jvp(delta), fd, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        np.vdot(base.jvp(delta), dual), np.vdot(delta, base.vjp(dual)), rtol=1e-13
    )
    with pytest.raises(ValueError, match="independent"):
        response(np.repeat(fields[..., :1], 2, axis=-1))


def test_dense_station_shard(tmp_path):
    path = tmp_path / "survey.h5"
    with h5py.File(path, "w") as h5:
        h5["frequency"] = 2.0
        d = h5.create_dataset("field", data=np.ones((2, 6, 3, 2)))
        d.attrs["value_convention_components"] = np.array(
            "h3 h2 h1 e3 e2 e1".split(), "S"
        )
        d.attrs["value_convention_primal_units"] = np.array(
            ["nT"] * 3 + ["mV/km"] * 3, "S"
        )
        d.attrs["value_convention_representation"] = "solver"
        d.attrs["value_convention_solver_to_physical_scale"] = np.arange(1, 7)
    x = em.read_fields(path, frequency_hz=2)
    assert x.shape == (3, 6, 2)
    np.testing.assert_allclose(
        x[0, :, 1], (1 + 1j) * np.array([6e-6, 5e-6, 4e-6, 3e-9, 2e-9, 1e-9])
    )
    with pytest.raises(ValueError, match="frequency"):
        em.read_fields(path, frequency_hz=3)
    with pytest.raises(ValueError, match="frequency"):
        em.read_fields(path, frequency_hz=2 + 1j)
    with h5py.File(path, "r+") as h5:
        d = h5["field"]
        d.attrs["value_convention_representation"] = "normalized"
        d.attrs["value_convention_rhs_amplitude_scale_dataset"] = "/scales"
        h5["scales"] = [2.0, 3.0]
    np.testing.assert_allclose(em.read_fields(path, frequency_hz=2), x * [2.0, 3.0])
    with h5py.File(path, "r+") as h5:
        h5["field"].attrs["value_convention_roles"] = np.array(["dual"] * 6, "S")
    with pytest.raises(ValueError, match="primal"):
        em.read_fields(path, frequency_hz=2)
