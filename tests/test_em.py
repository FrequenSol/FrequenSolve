"""Geophysical Maxwell authoring, physical conventions and adjoint checks."""

import h5py
import numpy as np
import pytest

from frequensolve import em
from frequensolve.seismic import Acquisition


@pytest.mark.parametrize("frequency", [0.1, 10.0, 20.0])
def test_conductive_length_in_metres(frequency):
    reference = em.conductive_scaling(
        conductivity_s_m=0.01, length_m=215.92822881689185, scale_frequency_hz=frequency
    )
    epsilon = reference["em_reference_conductivity"] / (2 * np.pi * frequency)
    multiplier = 1000 * reference["time_scale"] * np.sqrt(em.MU0 * epsilon)
    assert multiplier * 0.21592822881689185 == pytest.approx(1.0)
    if frequency == 10:
        assert reference["time_scale"] == pytest.approx(327.4730613319565)


@pytest.mark.parametrize("key", ["conductivity_s_m", "length_m", "scale_frequency_hz"])
@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_conductive_reference(key, value):
    args = dict(conductivity_s_m=0.01, length_m=100, scale_frequency_hz=1)
    args[key] = value
    with pytest.raises(ValueError, match=key):
        em.conductive_scaling(**args)


def test_masked_heterogeneous_errors():
    data = np.array([[0j, 3 + 4j], [np.nan, 1j]])
    op = em.DataWhitening(data, floor=[2, 3], relative=0.8, mask=np.isfinite(data))
    x = np.array([[1j, 1 + 2j], [np.nan, 3]])
    np.testing.assert_allclose(
        op.apply(x), [[0.5j, (1 + 2j) / 5], [0, 3 / np.hypot(3, 0.8)]]
    )
    np.testing.assert_allclose(op.adjoint(x), op.apply(x))


@pytest.mark.parametrize("dim", [2, 3])
def test_correlated_mt_misfit_pullback(dim):
    rng = np.random.default_rng(473)

    def random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    fields = random((3, 6, 2))
    fields[:, 3:] *= em.MU0
    direction = random(fields.shape)
    direction[:, 3:] *= em.MU0
    response = em.MTResponse(fields, frequency_hz=3, dimension=dim)
    data = random((3, 6))
    a = rng.normal(size=(3, 12, 12))
    covariance = a @ a.swapaxes(-1, -2) + np.eye(12)
    mask = rng.random(data.shape) > 0.2
    op = em.DataWhitening(data, covariance=covariance, mask=mask)
    raw = response.transfer.reshape(3, 6) - data
    residual = op.apply(raw)
    expected = 0.0
    for row, block, active in zip(raw, covariance, mask):
        sel = np.repeat(active, 2)
        vec = np.stack((row.real, row.imag), axis=-1).ravel()[sel]
        expected += vec @ np.linalg.solve(block[np.ix_(sel, sel)], vec)
    np.testing.assert_allclose(np.vdot(residual, residual).real, expected)
    dual = op.adjoint(residual).reshape(response.transfer.shape)
    gradient = response.vjp(dual)
    tangent = op.apply(response.jvp(direction).reshape(data.shape))
    value = np.vdot(gradient, direction).real
    np.testing.assert_allclose(value, np.vdot(residual, tangent).real)

    def objective(step):
        pred = em.MTResponse(fields + step * direction, frequency_hz=3, dimension=dim)
        return 0.5 * np.linalg.norm(op.apply(pred.transfer.reshape(3, 6) - data)) ** 2

    np.testing.assert_allclose(
        value, (objective(1.0e-6) - objective(-1.0e-6)) / 2.0e-6, rtol=1.0e-6
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"floor": 0},
        {"floor": -1},
        {"relative": float("nan")},
        {"floor": 1, "mask": False},
        {"floor": 1, "mask": 1},
        {"covariance": np.eye(2)},
        {"covariance": np.zeros((4, 4))},
        {"covariance": np.eye(4), "floor": 1},
        {"covariance": np.triu(np.ones((4, 4)))},
    ],
)
def test_invalid_uncertainties(kwargs):
    with pytest.raises(ValueError):
        em.DataWhitening(np.ones(2), **kwargs)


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


@pytest.mark.parametrize("covariance", [True, False])
def test_weighted_transfer_linearization(covariance):
    rng = np.random.default_rng(517)

    def sample(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    fields = sample((4, 6, 2))
    fields[:, 3:] *= em.MU0
    direction = fields * sample(fields.shape)
    observed = sample((4, 3, 2))
    mask = rng.random(observed.shape) > 0.25
    mask[-1] = False
    observed[~mask] = np.nan
    matrix = rng.normal(size=(4, 12, 12))
    errors = (
        dict(covariance=matrix @ matrix.swapaxes(-2, -1) + np.eye(12))
        if covariance
        else dict(floor=np.array([0.2, 0.3, 0.4])[:, None], relative=0.02)
    )
    obj = em.MTObjective(observed, mask=mask, frequency_hz=5.0, dimension=3, **errors)
    point = obj.linearize(fields)
    dual = sample(observed.shape)
    tangent = point.jvp(direction)
    assert np.all(tangent[~mask] == 0)
    assert np.all(point.field_gradient[-1] == 0)
    assert np.vdot(tangent, dual).real == pytest.approx(
        np.vdot(direction, point.vjp(dual)).real
    )
    assert np.vdot(tangent, tangent).real == pytest.approx(
        np.vdot(direction, point.normal(direction)).real
    )
    h = 1e-6
    diff = (
        obj.linearize(fields + h * direction).loss
        - obj.linearize(fields - h * direction).loss
    )
    assert diff / (2 * h) == pytest.approx(
        np.vdot(direction, point.field_gradient).real, rel=1e-7
    )
    with pytest.raises(ValueError):
        point.vjp(dual.reshape(4, 6))
    with pytest.raises(ValueError):
        obj.linearize(fields[1:])
    with pytest.raises(ValueError):
        em.MTObjective(observed[:, 0], dimension=3, frequency_hz=5.0, floor=1)
