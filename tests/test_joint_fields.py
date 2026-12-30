"""Finite dimensional reference for survey composition and active sets."""

import copy

import numpy as np
import pytest

import frequensolve as fs
from frequensolve import imaging as im
from tests.imaging_fakes import FakeImagingSite, layered_simulation

u = fs.ureg


def experiments(work):
    site = FakeImagingSite(seed=7)
    vp = fs.MaterialField("vp", 1900.0 * u.m / u.s)
    rho = fs.MaterialField("rho", 2200.0 * u.kg / u.m**3)

    def survey(name, density, velocity=vp):
        sim = layered_simulation(work / name)
        layer = sim.model.layers["sediment"]
        layer.set_property("vp", velocity)
        if density:
            layer.set_property("rho", rho)
        return im.ImagingProblem(
            sim,
            observed={"surface": work / "obs.h5"},
            frequencies=[4.0 if density else 6.0],
            site=site,
            name=name,
        )

    return vp, rho, survey


def test_joint_adjoint_and_normal(tmp_path):
    vp, rho, survey = experiments(tmp_path)
    joint = (survey("A", True) + 0.3 * survey("B", False)).with_controls(
        im.ControlSpace(rho.scalar(), vp.scalar())
    )
    assert joint.space.blocks == ("model.rho", "model.vp")
    lin = joint.linearize()
    a, b = lin.parts[0][1], lin.parts[1][1]
    assert lin.value == pytest.approx(a.value + 0.3 * b.value)
    assert b.space.size == 1
    np.testing.assert_allclose(
        lin.gradient.values,
        [*a.gradient["rho"], *(a.gradient["vp"] + 0.3 * b.gradient["vp"])],
    )
    dirs = np.array([[1.0, 0.3], [-0.1, 0.4]])
    actual = lin.apply_normal_batch(dirs)
    for x, hx in zip(dirs, actual):
        np.testing.assert_allclose(
            hx.values,
            (a.normal @ x).values + 0.3 * np.r_[0.0, (b.normal @ x[1:]).values],
        )
    assert np.dot(actual[0].values, dirs[1]) == pytest.approx(
        np.dot(actual[1].values, dirs[0])
    )
    view = joint.restrict(active=["rho"])
    np.testing.assert_allclose(
        (view.normal() @ np.ones(1)).values,
        (lin.normal @ np.array([1.0, 0.0])).values[:1],
    )
    assert joint.space.size == 2
    result = im.FWI(
        joint, [im.Stage(iterations=2, active=[vp]), im.Stage(iterations=1)]
    ).run()
    assert np.isfinite(result.state.values).all()


def test_ambiguous_and_unused_inputs(tmp_path):
    vp, rho, survey = experiments(tmp_path)
    a = survey("A", True)
    b = survey("B", False)
    wrong = fs.MaterialField("vp", 1900.0 * u.m / u.s)
    with pytest.raises(ValueError, match="Distinct controls"):
        _ = (
            a.with_controls(vp.scalar())
            + survey("C", False, wrong).with_controls(wrong.scalar())
        ).state
    with pytest.raises(ValueError, match="Incompatible"):
        _ = (
            a.with_controls(vp.scalar())
            + b.with_controls(copy.deepcopy(vp).scalar(transform="log"))
        ).state
    with pytest.raises(ValueError, match="Unused"):
        (a + b).with_controls(
            im.ControlSpace(vp.scalar(), fs.MaterialField("unused", 0.5).scalar())
        )
    with pytest.raises(ValueError, match="nonnegative"):
        _ = a + (-1) * b


def test_wire_addresses_and_reassignment():
    a, b = fs.MaterialField("a", 1.0), fs.MaterialField("mf_a", 3.0)
    layer = fs.ModelSubdomain(mesh_block_id=1, properties=dict(vp=a + 2 * b, rho=a * 3))
    assert layer.properties["vp"].expression.field_names() == ["mf_a", "mf_mf_a"]
    assert layer.material_field("a").identity == a.identity
    layer.set_property("vp", 2000.0)
    assert set(layer.fields) == {"mf_a"}
    layer.set_property("rho", 2100.0)
    assert not layer.fields and not layer.properties.bindings
    layer.set_property("vp", a)
    layer.set_property("rho", 3 * a)
    with pytest.raises(ValueError, match="depend"):
        layer.remove_property("vp")
    layer.remove_property("rho")
    layer.remove_property("vp")
    assert not layer.properties.bindings


def test_match_physical_units_controls_and_active_selection(tmp_path):
    from frequensolve import rock_physics as rock

    vp, rho, survey = experiments(tmp_path)
    a = survey("A", True)
    b = survey("B", False)
    controls = im.ControlSpace(vp.scalar(transform="log"), rho.scalar())
    base = (a + 0.25 * b).with_controls(controls)
    trend = rock.gardner(vp)
    penalty = im.Match(rho, trend, std=0.1 * u.g / u.cm**3, weight=2.0)
    problem = base.with_penalties(penalty)
    x = np.array([0.03, -10.0])
    diff = problem.linearize(x)
    raw = base.linearize(x)
    expected = 1740 * (1.9 * np.exp(x[0])) ** 0.25
    residual = (2200 + x[1] - expected) / 100
    jac = np.array([-0.25 * expected, 1.0]) / 100
    assert diff.report["penalty_0"] == pytest.approx(residual**2)
    np.testing.assert_allclose(
        (diff.gradient - raw.gradient).values, 2 * jac * residual, atol=1e-9
    )
    for v in np.eye(2):
        np.testing.assert_allclose(
            (diff.normal @ v - raw.normal @ v).values, 2 * jac * (jac @ v), atol=1e-10
        )
    assert problem.restrict(active=["rho"]).linearize().gradient.size == 1
    assert not base._penalties
    with pytest.raises(ValueError, match="positive"):
        im.Match(rho, trend, std=0)
    with pytest.raises(ValueError, match="missing"):
        base.with_penalties(
            im.Match(fs.MaterialField("other", 3.0), 1.0, std=1.0)
        ).linearize()


def test_parameterization_view(tmp_path):
    from frequensolve import rock_physics as rock

    vp, rho, survey = experiments(tmp_path)
    a = survey("A", True)
    b = a.parameterized(subdomain="sediment", rho=rock.gardner(vp))
    assert (
        a.simulation.model.layers["sediment"].material_field("rho").identity
        == rho.identity
    )
    assert b.simulation.model.layers["sediment"].properties[
        "rho"
    ].expression.depends_on() == ["vp"]
    with pytest.raises(KeyError):
        b.simulation.model.layers["sediment"].material_field("rho")


def test_cross_gradient_reference_and_transfer():
    pytest.importorskip("pyvista")
    from scipy.sparse import eye

    from frequensolve.imaging._geological_mesh import Quadrature
    from frequensolve.imaging.geology import _BoundConstraint, _Sample
    from frequensolve.imaging.property_mesh import PropertyMesh

    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    mesh = PropertyMesh(
        xyz,
        np.array([4, 0, 1, 2, 3]),
        np.array([9], dtype=np.uint8),
        eye(4, format="csr"),
        "a",
        1,
        2,
    )
    rule = Quadrature(mesh)
    np.testing.assert_allclose(rule.sample(Quadrature(mesh)).toarray(), np.eye(4))
    assert sum(rule.nodal) == pytest.approx(1.0)
    bound = _BoundConstraint.__new__(_BoundConstraint)
    bound.rule = rule
    bound.rows = 4
    bound.term = im.CrossGradient(fs.MaterialField("a", 1), fs.MaterialField("b", 1))
    x = np.r_[xyz[:, 0], xyz[:, 2]]

    def evaluate(x):
        a = _Sample(fs.Q_(x[:4]), eye(8, format="csr")[:4])
        b = _Sample(fs.Q_(x[4:]), eye(8, format="csr")[4:])
        return bound._cross(a, b)

    residual, jac = evaluate(x)
    assert np.dot(residual, residual) == pytest.approx(1.0)
    np.testing.assert_allclose(evaluate(np.r_[xyz[:, 0], 2 * xyz[:, 0]])[0], 0.0)
    p = np.random.default_rng(0).normal(size=8)
    h = 1.0e-5
    np.testing.assert_allclose(
        jac @ p,
        (evaluate(x + h * p)[0] - evaluate(x - h * p)[0]) / (2 * h),
        atol=1.0e-9,
    )


def test_active_field_identity_and_shared_reference(tmp_path):
    vp, _, survey = experiments(tmp_path)
    a, b = survey("A", True), survey("B", False)
    joint = (a + b).with_controls(im.ControlSpace(speed=vp.scalar()))
    assert im.Stage(active=[vp], iterations=1).view(joint).space.keys == ("speed",)
    wrong = fs.MaterialField("vp", 1900.0 * u.m / u.s)
    with pytest.raises(ValueError, match="not bound"):
        im.Stage(active=[wrong], iterations=1).view(joint)
    different = copy.deepcopy(vp)
    different._reference.darr.values[...] = 2500.0
    c = survey("C", False, different)
    with pytest.raises(ValueError, match="reference"):
        _ = (a + c).with_controls(im.ControlSpace(vp.scalar())).state


def test_controlled_exponent_and_logit(tmp_path):
    from frequensolve import rock_physics as rock

    site = FakeImagingSite(seed=9)
    sw = fs.MaterialField("sw", 0.6)
    n = fs.MaterialField("n", 2.0)
    sim = layered_simulation(tmp_path / "A")
    layer = sim.model.layers["sediment"]
    layer.set_property("vp", (2000 * u.m / u.s) * (1.0 + 0.1 * sw**n))
    wave = im.ImagingProblem(
        sim,
        observed={"surface": tmp_path / "obs.h5"},
        frequencies=[4.0],
        site=site,
        controls=im.ControlSpace(
            sw.scalar(transform="logit"), n.scalar(limits=(1.0, 3.0))
        ),
    )
    trend = rock.archie(0.25, sw, brine_conductivity=4.0 * u.S / u.m, n=n)
    objective = wave.with_penalties(
        im.Match(trend, 0.08 * u.S / u.m, std=0.01 * u.S / u.m)
    )
    x = np.array([0.1, 0.2])
    result = objective.linearize(x).parts[-1][1]
    h = 1.0e-6
    for i, d in enumerate(np.eye(2)):

        def loss(t):
            return objective.linearize(x + t * d, gradient=False).parts[-1][1].value

        assert (loss(h) - loss(-h)) / (2 * h) == pytest.approx(
            result.gradient.values[i], rel=1.0e-6
        )


def test_regularized_joint_restart(tmp_path):
    from frequensolve import rock_physics as rock

    vp, rho, survey = experiments(tmp_path)
    joint = (survey("A", True) + 0.3 * survey("B", False)).with_controls(
        im.ControlSpace(vp.scalar(), rho.scalar())
    )
    objective = joint.with_penalties(
        im.Match(rho, rock.gardner(vp), std=100 * u.kg / u.m**3)
    )
    initial = objective.state.copy()

    def run(resume):
        return im.FWI(
            objective,
            [im.Stage(iterations=1, active=[vp]), im.Stage(iterations=1)],
            checkpoint=tmp_path / "joint.h5",
        ).run(resume=resume)

    first = run(False)
    objective.state = initial
    again = run(True)
    np.testing.assert_allclose(first.state.values, again.state.values)


def test_batch_projects_only_visible_directions_and_forwards_cache(
    tmp_path, monkeypatch
):
    vp, rho, survey = experiments(tmp_path)
    joint = (survey("A", True) + 0.3 * survey("B", False)).with_controls(
        im.ControlSpace(rho.scalar(), vp.scalar())
    )
    lin = joint.linearize()
    first, second = [child for _, child in lin.parts]
    directions = np.array([[1.0, 0.0], [0.0, 0.0], [-0.4, 0.7]])
    calls = []
    original = second.apply_normal_batch

    def observed(batch, *, cache):
        calls.append((len(batch), cache))
        return original(batch, cache=cache)

    monkeypatch.setattr(second, "apply_normal_batch", observed)
    hv = lin.apply_normal_batch(directions, cache=False)
    assert calls == [(1, False)]
    assert not hv[1].values.any()
    np.testing.assert_allclose(hv[0].values, first.apply_normal(directions[0]).values)
    assert lin.apply_normal_batch([]) == []


def test_grouped_controls_share_only_by_declaration(tmp_path):
    site = FakeImagingSite()

    def problem(name, spec):
        return im.ImagingProblem(
            layered_simulation(tmp_path / name),
            controls=spec,
            observed={"surface": tmp_path / "obs.h5"},
            frequencies=[4.0],
            site=site,
            name=name,
        )

    def grouped():
        return im.GridParameters(
            ["vp", "rho"], "sediment", shape=(3, 2), transform="log"
        )

    shared = grouped()
    a = problem("a", shared)
    b = problem("b", shared)
    assert (a + b).space.equivalent(a.space)
    with pytest.raises(ValueError, match="Distinct"):
        _ = (a + problem("different", grouped())).space
