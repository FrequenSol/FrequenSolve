"""Fixed-reference seismic objectives on complex physical pressure blocks."""

import numpy as np
import pytest

from frequensolve import imaging as im
from tests.imaging_fakes import FakeImagingSite, layered_simulation

pytestmark = pytest.mark.unit


@pytest.fixture
def simulation(tmp_path):
    return layered_simulation(tmp_path / "survey")


def vintage(space, values, key="matched", units="Pa"):
    return im.SurveyVintage(im.DataVector(values, space), key, units)


def test_complex_difference_and_adjoint(simulation):
    space = im.DataSpace.from_simulation(simulation, [10.0, 15.0])
    rng = np.random.default_rng(141)
    real, imag = rng.normal(size=(2, 6, space.size))
    b, m, p, q, x, offset = real + 1j * imag

    def survey(a):
        return vintage(space, a)

    weights = np.linspace(0.0, 1.7, space.size)
    obj = im.DoubleDifference(survey(b), survey(m), survey(p), weights=weights)
    value, dual = obj.value_and_dual(survey(q))
    np.testing.assert_allclose(obj.effective_target().values, p + m - b)
    assert value == pytest.approx(0.5 * np.linalg.norm(weights * (q - p - m + b)) ** 2)
    assert dual.values[0] == 0
    h = 1e-5
    fd = (
        obj.value_and_dual(survey(q + h * x))[0]
        - obj.value_and_dual(survey(q - h * x))[0]
    ) / (2 * h)
    assert fd == pytest.approx(np.vdot(dual.values, x).real, rel=1e-8)
    shifted = im.DoubleDifference(
        survey(b + offset), survey(m + offset), survey(p), weights=weights
    )
    assert shifted.value_and_dual(survey(q))[0] == pytest.approx(value)
    q[0] += 10 + 5j
    weights[:] = 1
    assert obj.value_and_dual(survey(q))[0] == pytest.approx(value)


def test_layout_identity_and_finite_data(simulation):
    space = im.DataSpace.from_simulation(simulation, [10.0, 15.0])
    other = im.DataSpace.from_simulation(simulation, [15.0, 10.0])
    values = np.ones(space.size, complex)
    a = vintage(space, values)
    for b in (
        vintage(other, values),
        vintage(space, values, key="moved"),
        vintage(space, values, units="bar"),
    ):
        with pytest.raises(ValueError):
            im.DoubleDifference(a, b, a)
        with pytest.raises(ValueError):
            im.DoubleDifference(a, a, a).value_and_dual(b)
    with pytest.raises(TypeError, match="SurveyVintage"):
        im.DoubleDifference(a.data, a, a)
    for w in (np.zeros(space.size), np.ones(space.size - 1), -1, np.inf, 2j, True):
        with pytest.raises(ValueError):
            im.DoubleDifference(a, a, a, weights=w)
    with pytest.raises(ValueError, match="finite"):
        vintage(space, np.full(space.size, np.nan))
    with pytest.raises(ValueError, match="unique"):
        vintage(im.DataSpace.from_simulation(simulation, [10.0, 10.0]), values)
    assert not a.data.values.flags.writeable


def problem(simulation, **kwargs):
    return im.ImagingProblem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=5),
        site=FakeImagingSite(seed=71),
        observed=im.ObservedData(None, frequencies=[4.0, 6.0]),
        **kwargs,
    )


def test_line_source_convention_is_part_of_survey_identity(simulation):
    from frequensolve.units import ureg

    identity = im.SurveyVintage.inline_acquisition_id
    default = identity(simulation)
    simulation.line_length = 1 * ureg.km
    assert identity(simulation) == default
    simulation.line_length = 1 * ureg.m
    one_metre = identity(simulation)
    assert one_metre != default
    simulation.line_length = 100 * ureg.cm
    assert identity(simulation) == one_metre


def test_operator_configuration_and_null(simulation):
    p = problem(simulation, sensitivity_quadrature="wavefield", gram_derivative="total")
    view = p.restrict(frequencies=[4.0])
    assert view.gram_derivative == "total"
    assert view.sensitivity_quadrature == "wavefield"
    assert p.identity() != problem(simulation).identity()
    identity = im.SurveyVintage.inline_acquisition_id(simulation)
    lin = view.linearize(gradient=False)
    assert lin.job.sensitivity_quadrature == "wavefield"
    assert lin.job.gram_derivative == "total"
    predicted = im.SurveyVintage(lin.simulated(), identity, "Pa")
    a = im.SurveyVintage(lin.data_space.zeros(), identity, "Pa")
    value, grad = im.DoubleDifference(a, a, predicted).value_and_gradient(lin)
    assert value == 0.0
    assert not grad.values.any()
    obj = im.DoubleDifference(a, predicted, predicted)
    value, grad = obj.value_and_gradient(lin)
    assert value == pytest.approx(0.5 * predicted.data.norm() ** 2)
    np.testing.assert_allclose(grad.values, lin.modeled_vjp(-predicted.data).values)
    for options in (
        {"sensitivity_quadrature": "tensor_points"},
        {"gram_derivative": "typo"},
    ):
        with pytest.raises(ValueError):
            problem(simulation, **options)


def test_rejects_non_waveform_or_sampled_adjoint(simulation):
    for options in (
        {},
        {"misfit": im.Misfit.huber(delta=2.0), "sensitivity_quadrature": "wavefield"},
    ):
        p = problem(simulation, **options)
        lin = p.linearize(gradient=False)
        a = vintage(lin.data_space, lin.data_space.zeros().values)
        with pytest.raises(ValueError, match="unweighted"):
            im.DoubleDifference(a, a, a).value_and_gradient(lin)


def test_matched_objective_requires_fixed_sources(simulation):
    p = im.ImagingProblem(
        simulation,
        controls=im.ControlSpace(
            vp=im.DepthProfile("vp", "sediment", count=4),
            src=im.SourceParameters(position=True, signature=False),
        ),
        observed=im.ObservedData(None, frequencies=[4.0, 6.0]),
        site=FakeImagingSite(seed=71),
        sensitivity_quadrature="wavefield",
    )
    lin = p.linearize(gradient=False)
    a = vintage(lin.data_space, lin.data_space.zeros().values)
    with pytest.raises(ValueError, match="fixed source"):
        im.DoubleDifference(a, a, a).value_and_gradient(lin)


def test_replay_retargets_without_changing_parent(simulation, tmp_path):
    import h5py

    p = problem(simulation, sensitivity_quadrature="wavefield", gram_derivative="total")
    terms = tuple(p.restrict([f]) for f in p.frequencies)
    band = im.WaveMeshBand(terms, tmp_path, "reference", p.data_space)
    key = im.SurveyVintage.inline_acquisition_id(simulation)
    base = vintage(p.data_space, np.zeros(p.data_space.size), key)
    monitor = vintage(p.data_space, np.full(p.data_space.size, 2 + 1j), key)
    x = np.linspace(-0.05, 0.02, p.space.size)
    predicted = band.linearize(x, gradient=False).simulated().values
    native = tmp_path / "effective.h5"
    weights = np.tile(np.arange(p.data_space.size // 2), 2)
    before = terms[0].identity()
    updated, objective = band.double_difference(
        base, monitor, baseline_controls=x, store=native, weights=weights
    )
    assert updated.identity == band.identity
    assert updated.problems[0].identity() != before
    assert terms[0].identity() == before
    np.testing.assert_allclose(objective.predicted_baseline.data.values, predicted)
    assert updated.problems[0].misfit.preprocess[0].to_fs()["params"][
        "weights"
    ] == list(weights[: weights.size // 2] ** 2)
    with h5py.File(native) as f:
        d = f["data/frequency/value"][:]
        got = d[:, :, 0] + 1j * d[:, :, 1]
    np.testing.assert_allclose(
        got, np.where(weights > 0, predicted + 2 + 1j, 0).reshape(2, -1).T, rtol=1.0e-6
    )
    with pytest.raises(FileExistsError):
        band.double_difference(base, monitor, baseline_controls=x, store=native)
    bad = vintage(p.data_space, base.data.values, "shifted")
    with pytest.raises(ValueError, match="Acquisition"):
        band.double_difference(bad, bad, baseline_controls=x, store=tmp_path / "bad.h5")
    assert not (tmp_path / "bad.h5").exists()


def test_native_double_difference_preserves_laplace_pairs(simulation, tmp_path):
    import h5py

    key = im.SurveyVintage.inline_acquisition_id(simulation)
    f = (4 - 0.5j, 4.0, 6.0)
    space = im.DataSpace.from_simulation(simulation, f)
    values = np.arange(space.size) + 2j
    base = vintage(space, np.zeros_like(values), key)
    m = vintage(space, values, key)
    store = tmp_path / "laplace.h5"
    p = im.DoubleDifference(base, m, base).native_problem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=5),
        site=FakeImagingSite(seed=9),
        store=store,
    )
    with h5py.File(store) as h:
        np.testing.assert_equal(h["data/frequency/laplace"][:], np.imag(f))
        np.testing.assert_equal(h["data/frequency/frequency"][:], np.real(f))
        data = h["data/frequency/value"][:]
        np.testing.assert_allclose(
            (data[:, :, 0] + 1j * data[:, :, 1]).T.ravel(), values
        )
    band = im.WaveMeshBand(
        tuple(p.restrict([s]) for s in f), tmp_path, "capture", space
    )
    stage = band.restrict([6.0, 4 - 0.5j], weights=[2.0, 0.5])
    assert stage.data_space.frequencies == (6.0, 4 - 0.5j)
    assert stage.problems[0].weights == (2.0,)
    assert band.problems[-1].weights is None
    for missing in ([], [4.0, 4.0], [4 + 0.5j], [4 - 0.2j]):
        with pytest.raises(ValueError):
            band.restrict(missing)
    other = im.DataSpace.from_simulation(simulation, [4 + 0.5j])
    v = vintage(other, np.ones(other.size), key)
    with pytest.raises(ValueError, match="nonpositive"):
        im.DoubleDifference(v, v, v)._native_target(simulation, store, 1e-4)


def test_window_rescales_loss_gradient_and_normal(simulation, tmp_path):
    p = problem(simulation, sensitivity_quadrature="wavefield", gram_derivative="total")
    terms = tuple(p.restrict([f]) for f in p.frequencies)
    band = im.WaveMeshBand(terms, tmp_path, "capture", p.data_space)
    low = band.restrict([4.0])
    weighted = band.restrict([4.0], weights=[2.0])
    x = np.linspace(0.08, 0.16, p.space.size)
    a = low.linearize(x)
    b = weighted.linearize(x)
    assert a.value > 0 and b.value == pytest.approx(2 * a.value)
    np.testing.assert_allclose(b.gradient.values, 2 * a.gradient.values)
    np.testing.assert_allclose(b.simulated().values, a.simulated().values)
    (u,) = a.apply_normal_batch([x], cache=False)
    (v,) = b.apply_normal_batch([x], cache=False)
    np.testing.assert_allclose(v.values, 2 * u.values)
    with pytest.raises(ValueError):
        band.restrict([4.0], weights=[-0.2])


def test_strong_band_cannot_hide_lost_damped_signal(simulation, tmp_path):
    key = im.SurveyVintage.inline_acquisition_id(simulation)
    s = im.DataSpace.from_simulation(simulation, [5 - 0.5j, 5.0])
    predicted = vintage(s, np.ones(s.size, dtype=complex), key)
    change = np.full(s.size, 1.0 + 0j)
    change[: s.size // 2] = 1.0e-9
    dd = im.DoubleDifference(
        vintage(s, np.zeros_like(change), key), vintage(s, change, key), predicted
    )
    with pytest.raises(ValueError, match="precision"):
        dd._native_target(simulation, tmp_path / "bad.h5", 1.0e-4)


def test_acquisition_uses_solver_unit_context(tmp_path):
    import frequensolve as fs

    simulation = layered_simulation(tmp_path / "bare", source_units=None)
    simulation.units.defaults["length"] = "km"
    identity = im.SurveyVintage.inline_acquisition_id
    with fs.using_unit_defaults({"length": "m"}):
        actual = identity(simulation)
    with fs.using_unit_defaults({"length": "km"}):
        assert identity(simulation) == actual


def test_deferred_double_difference_binds_one_shared_field(simulation, tmp_path):
    import frequensolve as fs

    field = fs.MaterialField("shared_speed", 1900.0 * fs.ureg.m / fs.ureg.s)
    simulation.model.layers["sediment"].set_property("vp", field)
    space = im.DataSpace.from_simulation(simulation, [4.0, 6.0])
    key = im.SurveyVintage.inline_acquisition_id(simulation)
    v = vintage(space, np.ones(space.size, dtype=complex), key)
    monitor = vintage(space, v.data.values + 1j, key)
    dd = im.DoubleDifference(v, monitor, v)
    site = FakeImagingSite()
    surveys = [
        dd.native_survey(simulation, site=site, store=tmp_path / f"target{i}.h5")
        for i in range(2)
    ]
    joint = (surveys[0] + 0.25 * surveys[1]).with_controls(field.scalar())
    assert joint.space.size == 1
    assert all(
        p.gram_derivative == "total" and p.sensitivity_quadrature == "wavefield"
        for p in joint.problems
    )
    assert len({p.name for p in joint.problems}) == 2
    with pytest.raises(FileExistsError):
        dd.native_survey(simulation, site=site, store=tmp_path / "target0.h5")

    with pytest.raises(ValueError, match="fixed source"):
        surveys[0].with_controls(im.SourceParameters(position=True, signature=False))
    simulation.line_length = 3 * fs.ureg.m
    with pytest.raises(ValueError, match="Acquisition changed"):
        surveys[0].with_controls(field.scalar())


def test_joint_frozen_bands_keep_frequency_weights_and_normals(simulation, tmp_path):
    p = problem(simulation, sensitivity_quadrature="wavefield", gram_derivative="total")
    band = im.WaveMeshBand(
        tuple(p.restrict([f]) for f in p.frequencies), tmp_path, "capture", p.data_space
    )
    a, b = band.restrict([4.0]), band.restrict([6.0], weights=[0.4])
    x = np.linspace(0.08, 0.16, p.space.size)
    lin = (a + 0.3 * b).linearize(x)
    left, right = a.linearize(x), b.linearize(x)
    assert lin.value == pytest.approx(left.value + 0.3 * right.value)
    np.testing.assert_allclose(
        lin.gradient.values, left.gradient.values + 0.3 * right.gradient.values
    )
    d = np.array([x, -x])
    results = lin.apply_normal_batch(d, cache=False)
    for h, u, v in zip(
        results, left.apply_normal_batch(d), right.apply_normal_batch(d), strict=True
    ):
        np.testing.assert_allclose(h.values, u.values + 0.3 * v.values)
