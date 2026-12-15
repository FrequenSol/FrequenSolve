"""Auto (relative) damping of the RWI and extension inner fits."""

import json

import numpy as np
import pytest

import frequensolve.imaging.rwi as rwi_module
from frequensolve.imaging._inner_damping import Lanczos, resolve_damping
from frequensolve.imaging._rwi import _ReflectivitySystem
from frequensolve.imaging.extension import Extension, HalfLags
from frequensolve.imaging.rwi import _solver_options, _wire_solver
from frequensolve.units import ureg as u
from tests import test_imaging_extension as extension_tests
from tests.imaging_fakes import FakeImagingSite
from tests.test_imaging_reflectivity import _problem as reflectivity_problem

pytestmark = pytest.mark.unit

FIELDS = [HalfLags("vp", count=3, origin=-10 * u.ms, spacing=10 * u.ms)]


def test_lanczos_estimates_the_largest_eigenvalue_and_warm_starts_cg():
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.normal(size=(60, 60)))
    eigenvalues = np.geomspace(1.0, 1.0e3, 60)
    matrix = (q * eigenvalues) @ q.T
    rhs = rng.normal(size=60)
    krylov = Lanczos(lambda v: matrix @ v, rhs)
    assert krylov.products == krylov.steps <= 20
    assert 0.9 * eigenvalues[-1] <= krylov.largest <= eigenvalues[-1] * (1 + 1e-12)
    shift = 1.0e-3 * krylov.largest
    start, residual = krylov.galerkin(rhs, shift)
    exact = rhs - (matrix @ start + shift * start)
    np.testing.assert_allclose(residual, exact, atol=1e-9 * np.linalg.norm(rhs))
    # The Galerkin start is the shifted CG iterate after as many steps (shared
    # Krylov space), so the estimate's products are not lost.
    shifted = matrix + shift * np.eye(60)
    x, r = np.zeros(60), rhs.copy()
    p = r.copy()
    for _ in range(krylov.steps):
        ap = shifted @ p
        alpha = (r @ r) / (p @ ap)
        x, r_next = x + alpha * p, r - alpha * ap
        p = r_next + (r_next @ r_next) / (r @ r) * p
        r = r_next
    np.testing.assert_allclose(start, x, rtol=1e-6, atol=1e-9 * np.linalg.norm(x))


def test_auto_default_tolerances_and_one_damping_convention():
    assert resolve_damping("auto", None, label="x") == ("auto", 1e-3)
    options = _solver_options({})
    assert options["damping"] == "auto" and options["relative_damping"] == 1e-3
    assert options["relative_tolerance"] == 1e-3
    assert options["max_iterations"] == 200
    assert _wire_solver(options)["relative_damping"] == 1e-3
    assert "damping" not in _wire_solver(options)
    explicit = _wire_solver(_solver_options({"damping": 0.2}))
    assert explicit["damping"] == 0.2 and "relative_damping" not in explicit
    with pytest.raises(ValueError, match="relative_damping applies only"):
        _solver_options({"damping": 0.2, "relative_damping": 1e-2})
    with pytest.raises(ValueError, match="'auto' or a positive number"):
        _solver_options({"damping": "large"})

    extension = Extension(FIELDS)
    assert extension.damping == "auto" and extension.relative_damping == 1e-3
    assert extension.tolerance == 1e-3
    assert extension.max_iterations == 200
    solver = extension.solver_fs()
    assert solver["relative_damping"] == 1e-3 and "damping" not in solver
    # An explicit number is lambda in (B^H B + lambda I); Sauce takes sqrt(lambda).
    assert Extension(FIELDS, damping=0.04).solver_fs()["damping"] == pytest.approx(0.2)
    assert extension.solver_fs(damping=[0.04, 0.09])["damping"] == pytest.approx(
        [0.2, 0.3]
    )
    assert Extension(FIELDS, relative_damping=1e-2).relative_damping == 1e-2
    with pytest.raises(ValueError, match="relative_damping applies only"):
        Extension(FIELDS, damping=0.1, relative_damping=1e-2)
    with pytest.raises(ValueError, match="finite and positive"):
        Extension(FIELDS, damping=0.0)


def test_unconverged_response_warns_without_require_convergence():
    options = dict(
        max_iterations=0,
        relative_tolerance=1e-3,
        absolute_tolerance=0.0,
        require_convergence=False,
    )
    system = _ReflectivitySystem(
        lambda x: 2.0 * x, 2, [0], [1], damping=0.1, solver=options
    )
    with pytest.warns(RuntimeWarning, match="require_convergence=False"):
        _, report = system.solve([1.0])
    assert not report["converged"]


def _count_lanczos(monkeypatch):
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return Lanczos(*args, **kwargs)

    monkeypatch.setattr(rwi_module, "Lanczos", counted)
    return calls


@pytest.mark.usefixtures("rwi_enabled")
def test_rwi_auto_damping_is_frozen_per_stage_stored_and_restored(
    tmp_path, monkeypatch
):
    calls = _count_lanczos(monkeypatch)
    fake = FakeImagingSite(block_sizes={"reflectivity.ip": 5}, seed=3)
    _, problem = reflectivity_problem(tmp_path, fake)
    rwi = problem.rwi()
    assert rwi.inner_damping is None
    fit = rwi.linearize()
    record = rwi.inner_damping
    assert record["source"] == "estimated" and len(calls) == 1
    assert record["lambda"] == pytest.approx(1e-3 * record["normal_scale"])

    # The estimate is the largest eigenvalue of the weighted reflectivity normal.
    joint = rwi._joint_linearize(problem.state)
    system = rwi._system(joint, solver={**rwi.solver, "damping": 1.0})
    dense = np.column_stack([system.data_normal(e) for e in np.eye(system.inner.size)])
    assert record["normal_scale"] == pytest.approx(
        np.linalg.eigvalsh(0.5 * (dense + dense.T))[-1], rel=1e-6
    )
    assert fit.reports[0]["damping"] == record["lambda"]
    assert fit.reports[0]["normal_scale"] == record["normal_scale"]

    # Frozen for the stage: another background reuses lambda without estimating.
    other = rwi.linearize(fit.point + 0.01 * fit.space.ones())
    assert len(calls) == 1 and other.reports[0]["damping"] == record["lambda"]
    assert other.reports[0]["damping_source"] == "estimated"

    # A stage over other frequencies estimates its own lambda.
    stage = rwi.restrict(frequencies=[4.0])
    stage.linearize()
    assert len(calls) == 2
    assert stage.inner_damping["lambda"] != pytest.approx(record["lambda"])

    entry = json.loads(json.dumps(rwi._checkpoint_record()))
    assert entry["kind"] == "rwi" and entry["damping"] == "auto"
    assert entry["lambda"] == record["lambda"]

    # A rerun from the same starting model reuses the stored value.
    _, again = reflectivity_problem(tmp_path, fake)
    rerun = again.rwi()
    rerun.linearize()
    assert len(calls) == 2 and rerun.inner_damping["source"] == "stored"
    assert rerun.inner_damping["lambda"] == record["lambda"]

    # A restart restores the checkpoint's lambda instead of estimating.
    (problem.workdir / "rwi" / "damping.json").unlink()
    _, restarted = reflectivity_problem(tmp_path, fake)
    resumed = restarted.rwi()
    resumed._restore_checkpoint_record(entry)
    assert resumed.inner_damping["source"] == "checkpoint"
    resumed.linearize(fit.point + 0.02 * fit.space.ones())
    assert len(calls) == 2
    assert resumed.inner_damping["lambda"] == record["lambda"]
    with pytest.raises(ValueError, match="relative_damping"):
        restarted.rwi(relative_damping=1e-2)._restore_checkpoint_record(entry)


@pytest.mark.usefixtures("rwi_enabled")
def test_rwi_explicit_damping_is_absolute(tmp_path, monkeypatch):
    calls = _count_lanczos(monkeypatch)
    fake = FakeImagingSite(block_sizes={"reflectivity.ip": 5}, seed=3)
    _, problem = reflectivity_problem(tmp_path, fake)
    rwi = problem.rwi(damping=0.2)
    fit = rwi.linearize()
    assert not calls
    assert rwi.inner_damping == {"lambda": 0.2, "source": "explicit"}
    assert fit.reports[0]["damping"] == 0.2
    assert rwi._checkpoint_record() == {
        "kind": "rwi",
        "damping": "absolute",
        "lambda": 0.2,
    }


def test_extension_auto_damping_is_frozen_per_task_and_restored(tmp_path):
    fake = FakeImagingSite(seed=7)
    _, problem = extension_tests._problem(tmp_path, fake)
    xp = problem.extend(extension_tests._extension(damping="auto"))
    lin = xp.linearize()
    lin.solutions
    record = xp.inner_damping
    count = len(extension_tests.FREQUENCIES)
    assert fake.extension_scale_estimates == count
    assert record["source"] == "estimated"
    assert len(record["lambda"]) == len(record["normal_scale"]) == count
    np.testing.assert_allclose(
        record["lambda"], 1e-3 * np.asarray(record["normal_scale"])
    )
    first = [job for job in fake.jobs if job.action == "solve"][0]
    assert first.extension["solver"]["relative_damping"] == 1e-3

    xp.value(lin.point + 0.01 * lin.space.ones())
    assert fake.extension_scale_estimates == count
    last = [job for job in fake.jobs if job.action == "solve"][-1]
    np.testing.assert_allclose(
        last.extension["solver"]["damping"], np.sqrt(record["lambda"])
    )

    entry = json.loads(json.dumps(xp._checkpoint_record()))
    (problem.workdir / "extension" / "damping.json").unlink()
    _, restarted = extension_tests._problem(tmp_path, fake)
    resumed = restarted.extend(extension_tests._extension(damping="auto"))
    resumed._restore_checkpoint_record(entry)
    resumed.value(lin.point + 0.02 * lin.space.ones())
    assert fake.extension_scale_estimates == count
    assert resumed.inner_damping["source"] == "checkpoint"


def test_extension_explicit_damping_reaches_sauce_as_an_amplitude(tmp_path):
    fake = FakeImagingSite(seed=7)
    _, problem = extension_tests._problem(tmp_path, fake)
    xp = problem.extend(extension_tests._extension(damping=0.04))
    _, report = xp.restrict(frequencies=[4.0]).solve()
    assert report.damping == pytest.approx(0.04)
    assert report.raw["damping"] == pytest.approx(0.2)
    assert report.raw["damping_weight"] == pytest.approx(0.04)
    assert fake.extension_scale_estimates == 0
    assert xp.inner_damping == {"lambda": 0.04, "source": "explicit"}
