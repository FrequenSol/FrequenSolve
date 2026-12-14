"""WRI problem view: objective, gradient, curvature, calibration, stages and validation."""

import json

import h5py
import numpy as np
import pytest
from scipy.sparse.linalg import cg

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging import ControlSpace, DepthProfile, ImagingProblem
from frequensolve.imaging._artifacts import (
    ControlVectorFile,
    qualified_block_name,
)
from frequensolve.inversion import OptimizationCheckpoint
from frequensolve.solver import SolverCapabilities
from tests.imaging_fakes import FakeImagingSite, _rows, layered_simulation

pytestmark = pytest.mark.unit

FREQUENCIES = [4.0, 6.0]
BLOCKS = ("model.vp", "model.rho")


class FakeWRISite(FakeImagingSite):
    """Execute ``wri`` jobs on the fake linear surrogate.

    With ``r_f = J_f m - d_f`` and ``mu = penalty / (1 + penalty)`` each task
    writes ``value = 0.5 mu |r_f|^2 / D`` (``pde = value / (1 + penalty)``),
    the gradient ``mu Re(J^H r) / D``, the curvature ``mu Re(J^H J v) / D``
    and the diagonal ``mu sum |J|^2 / D``; ``D`` is the requested divisor and
    the observed energy is ``|d_f|^2``.
    """

    def __init__(self, *args, catalog=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.catalog = catalog
        self.wri_jobs = []

    def solver_capabilities(self, **_):
        if self.catalog is None:
            return None
        return SolverCapabilities(backend="fs2d_s", operations=frozenset(self.catalog))

    def wri_surrogate(self, simulation, frequencies):
        baselines = self._simulation_baselines(simulation)
        sizes = {name: int(baselines[name].size) for name in BLOCKS}
        m = np.concatenate([baselines[name] for name in BLOCKS])
        J, d, space = self.surrogate(simulation, BLOCKS, sizes, frequencies)
        return J, d, space, m, sizes

    def _execute(self, job):
        if getattr(job, "action", None) != "wri":
            return super()._execute(job)
        self.wri_jobs.append(job)
        options = job.wri
        J, d, space, m, sizes = self.wri_surrogate(job.simulation, job.f_list)
        penalty = options["penalty"]
        mu = penalty / (1.0 + penalty)
        offsets, start = {}, 0
        for name in BLOCKS:
            offsets[name] = slice(start, start + sizes[name])
            start += sizes[name]
        active = [qualified_block_name(n) for n in job.control_active or ()]
        columns = (
            np.concatenate([np.arange(start)[offsets[n]] for n in active])
            if active
            else np.zeros(0, dtype=int)
        )
        active_sizes = {n: sizes[n] for n in active}
        for task, frequency in enumerate(job.f_list, start=1):
            rows = _rows(space, frequency)
            energy = float(np.sum(np.abs(d[rows]) ** 2))
            policy = options.get("objective_normalization", "observed_energy")
            divisor = (
                penalty * energy
                if policy == "observed_energy"
                else 1.0 if policy == "none" else float(policy)
            )
            path = job.report_file(task)
            path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(path, "w") as h5:
                h5["observed_energy"] = energy
                h5["penalty"] = penalty
                h5["objective_normalization"] = divisor
                h5["objective_normalization"].attrs["policy"] = [
                    np.bytes_(policy if isinstance(policy, str) else "explicit")
                ]
                if options.get("normalization_only"):
                    continue
                residual = J[rows] @ m - d[rows]
                value = 0.5 * mu * float(np.vdot(residual, residual).real) / divisor
                h5["value"] = value
                h5["pde_objective"] = value / (1.0 + penalty)
                h5["reference_pde_objective"] = 0.0
                h5["data_scales"] = [1.0]
                h5["data_scales"].attrs["components"] = [np.bytes_("p")]
                h5["data_scales"].attrs["receiver_groups"] = [np.bytes_("surface")]
            if job.covector is None:
                continue
            Ja = J[rows][:, columns]
            if job.direction is not None:
                direction = ControlVectorFile.read(job.direction).pack(active)
                product = mu * np.real(Ja.conj().T @ (Ja @ direction)) / divisor
            else:
                product = mu * np.real(Ja.conj().T @ residual) / divisor
            # Sauce writes WRI covectors in the native /controls/<block> layout
            ControlVectorFile.from_packed(product, active_sizes, native=True).write(
                job.covector_file(task)
            )
            if "diagonal" in options:
                ControlVectorFile.from_packed(
                    mu * np.sum(np.abs(Ja) ** 2, axis=0) / divisor,
                    active_sizes,
                    native=True,
                ).write(job.diagonal_file(task))

    def exact(self, problem, penalty, frequencies=FREQUENCIES, weights=None):
        """Return the surrogate's WRI value, gradient and normal at the current point."""

        J, d, space, m, _ = self.wri_surrogate(problem.simulation, frequencies)
        weights = np.ones(len(frequencies)) if weights is None else np.asarray(weights)
        mu = penalty / (1.0 + penalty)
        energies = [float(np.sum(np.abs(d[_rows(space, f)]) ** 2)) for f in frequencies]
        divisor = penalty * float(np.dot(weights, energies))
        value, gradient, normal = 0.0, 0.0, 0.0
        for f, w in zip(frequencies, weights):
            rows = _rows(space, f)
            r = J[rows] @ m - d[rows]
            value += w * 0.5 * mu * float(np.vdot(r, r).real) / divisor
            gradient = gradient + w * mu * np.real(J[rows].conj().T @ r) / divisor
            normal = normal + w * mu * np.real(J[rows].conj().T @ J[rows]) / divisor
        return value, gradient, normal, divisor


def _problem(tmp_path, fake, *, subdir="project", **kwargs):
    simulation = layered_simulation(tmp_path / subdir)
    observed = tmp_path / "observed.h5"
    if not observed.exists():
        observed.write_bytes(b"observed")
    options = dict(
        controls=ControlSpace(
            vp=DepthProfile("vp", "sediment", count=5),
            rho=DepthProfile("rho", "sediment", count=3),
        ),
        observed={"surface": observed},
        frequencies=FREQUENCIES,
        site=fake,
        name="wri",
    )
    options.update(kwargs)
    return ImagingProblem(simulation, **options)


@pytest.fixture
def fake():
    return FakeWRISite()


# ---------------------------------------------------------------------------
# objective, gradient and curvature
# ---------------------------------------------------------------------------


def test_linearize_matches_surrogate_and_runs_one_job_per_action(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(10.0)
    lin = wri.linearize()
    value, gradient, normal, divisor = fake.exact(wri, 10.0)

    assert lin.value == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(lin.gradient.values, gradient, rtol=1e-10)
    # one calibration (no solves) and one evaluation job covering both frequencies
    calibration, evaluation = fake.wri_jobs
    assert calibration.wri["normalization_only"] is True
    assert list(evaluation.f_list) == FREQUENCIES
    assert evaluation.wri["objective_normalization"] == pytest.approx(divisor)
    assert evaluation.wri["receiver_groups"] == ["surface"]

    report = lin.report
    assert report.value == pytest.approx(report.pde + report.data)
    assert report.pde == pytest.approx(value / 11.0)
    assert report.normalization == pytest.approx(divisor)
    assert report.relative_data_residual == pytest.approx(np.sqrt(2 * report.data))
    assert len(report.tasks) == 2 and report.tasks[0]["data_scales"][0]["scale"] == 1

    # the same point is cached: no further job
    assert wri.linearize() is lin
    assert len(fake.wri_jobs) == 2

    product = lin.normal @ np.ones(lin.space.size)
    np.testing.assert_allclose(product, normal @ np.ones(lin.space.size), rtol=1e-10)
    direction = fake.wri_jobs[-1]
    assert direction.wri["curvature"] == "metric_frozen"


def test_gradient_passes_taylor_and_normal_solves_with_scipy_cg(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(3.0)
    lin = wri.linearize()
    rng = np.random.default_rng(1)
    direction = 0.1 * rng.standard_normal(lin.space.size)
    slope = float(lin.gradient.values @ direction)
    errors = []
    for h in (1.0, 0.5, 0.25):
        shifted = wri.value(lin.point.values + h * direction)
        errors.append(abs(shifted - lin.value - h * slope))
    # second-order remainder: halving h divides the error by about four
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.05)

    _, _, normal, _ = fake.exact(wri, 3.0)
    rhs = normal @ rng.standard_normal(lin.space.size)
    solution, info = cg(lin.normal, rhs, rtol=1e-12, maxiter=lin.space.size * 4)
    assert info == 0
    np.testing.assert_allclose(normal @ solution, rhs, rtol=1e-6, atol=1e-9)


def test_products_are_submitted_together_and_memoized(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(10.0)
    lin = wri.linearize()
    calls = []
    run_many = wri.backend.run_many
    wri.backend.run_many = lambda jobs: calls.append(len(jobs)) or run_many(jobs)
    basis = np.eye(lin.space.size)[:3]
    lin.apply_normal_batch(basis)
    lin.apply_normal_batch(basis)
    assert calls == [3]


def test_diagonal_is_one_job_and_matches_surrogate(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(10.0)
    lin = wri.linearize()
    J, _, space, _, _ = fake.wri_surrogate(wri.simulation, FREQUENCIES)
    _, _, _, divisor = fake.exact(wri, 10.0)
    expected = sum(
        (10.0 / 11.0) * np.sum(np.abs(J[_rows(space, f)]) ** 2, axis=0) / divisor
        for f in FREQUENCIES
    )
    np.testing.assert_allclose(lin.diagonal().values, expected, rtol=1e-10)
    assert lin.diagonal() is lin.diagonal()
    assert "diagonal" in fake.wri_jobs[-1].wri


def test_calibration_runs_once_across_penalties_and_restrictions(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(1.0)
    first = wri.normalization
    assert wri.restrict(penalty=4.0).normalization == pytest.approx(4.0 * first)
    assert wri.restrict(frequencies=[4.0]).normalization < first
    assert sum(j.wri.get("normalization_only", False) for j in fake.wri_jobs) == 1

    # a new problem on the same workdir reuses the stored calibration
    again = _problem(tmp_path, fake).wri(2.0)
    assert again.normalization == pytest.approx(2.0 * first)
    assert sum(j.wri.get("normalization_only", False) for j in fake.wri_jobs) == 1


def test_balance_reports_each_penalty_from_one_batch(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(1.0)
    balance = wri.balance([0.1, 1.0, 10.0])
    assert balance.penalties.tolist() == [0.1, 1.0, 10.0]
    for report, penalty in zip(balance, balance.penalties):
        value, _, _, _ = fake.exact(wri, penalty)
        assert report.value == pytest.approx(value)
        assert report.pde_fraction == pytest.approx(1.0 / (1.0 + penalty))
    assert "penalty" in repr(balance)
    balance_jobs = [j for j in fake.wri_jobs if "balance" in j.name]
    assert len(balance_jobs) == 3
    assert all(j.covector is None for j in balance_jobs)


def test_frequency_weights_scale_value_and_divisor(tmp_path, fake):
    wri = _problem(tmp_path, fake).restrict(weights=[1.0, 3.0]).wri(5.0)
    lin = wri.linearize()
    value, gradient, _, divisor = fake.exact(wri, 5.0, weights=[1.0, 3.0])
    assert lin.value == pytest.approx(value)
    assert lin.report.normalization == pytest.approx(divisor)
    np.testing.assert_allclose(lin.gradient.values, gradient, rtol=1e-10)


# ---------------------------------------------------------------------------
# workflows: stages, checkpoints
# ---------------------------------------------------------------------------


def test_fwi_runs_stages_with_inherited_and_per_band_penalties(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(1.0)
    start = wri.restrict(frequencies=FREQUENCIES).linearize().value
    stages = im.Stage.bands(
        [[4.0], [4.0, 6.0], [4.0, 6.0]], 3, penalty=[5.0, None, 10.0]
    )
    assert [s.penalty for s in stages] == [5.0, None, 10.0]
    result = im.FWI(wri, stages, optimizer=im.LBFGS(memory=3)).run()
    evaluations = [j for j in fake.wri_jobs if "normalization_only" not in j.wri]
    by_band = {}
    for job in evaluations:
        by_band.setdefault(job.wri["penalty"], set()).add(tuple(job.f_list))
    # stage 2 (penalty None) keeps stage 1's penalty, not the problem's
    assert by_band[5.0] == {(4.0,), tuple(FREQUENCIES)}
    assert by_band[10.0] == {tuple(FREQUENCIES)}
    assert 1.0 not in by_band or by_band[1.0] == {tuple(FREQUENCIES)}
    assert [s.penalty for s in stages] == [5.0, None, 10.0]  # caller's list unchanged
    # every stage decreased its objective; the model changed the common problem state
    assert all(r.final_loss.total < r.initial_loss.total for r in result.stages)
    assert wri.restrict(frequencies=FREQUENCIES).linearize().value < start


def test_fwi_checkpoint_records_and_verifies_the_wri_stage(tmp_path, fake):
    class Interrupt(RuntimeError):
        pass

    def interrupt(event):
        if event.stage_iteration == 1:
            raise Interrupt("simulated crash")

    wri = _problem(tmp_path, fake).wri(2.0)
    checkpoint = tmp_path / "run" / "fwi.ckpt.h5"
    stages = [im.Stage(FREQUENCIES, 3, penalty=8.0)]
    with pytest.raises(Interrupt):
        im.FWI(wri, stages, checkpoint=checkpoint, callback=interrupt).run()
    record = json.loads(
        OptimizationCheckpoint.load(checkpoint).metadata["objective_record"]
    )
    assert record["kind"] == "wri" and record["penalty"] == 8.0
    assert record["normalization"] == pytest.approx(fake.exact(wri, 8.0)[3])

    changed = [im.Stage(FREQUENCIES, 3, penalty=9.0)]
    with pytest.raises(ValueError, match="penalty 8.0 -> 9.0"):
        im.FWI(wri, changed, checkpoint=checkpoint).run(resume=True)

    jobs = len(fake.wri_jobs)
    result = im.FWI(wri, stages, checkpoint=checkpoint).run(resume=True)
    assert result.stages[0].resumed
    assert not any(
        j.wri.get("normalization_only") for j in fake.wri_jobs[jobs:]
    ), "the restored calibration is reused"


def test_stage_penalty_validation():
    assert im.Stage([4.0], 1).penalty is None
    with pytest.raises(ValueError, match="finite and positive"):
        im.Stage([4.0], 1, penalty=0.0)
    with pytest.raises(ValueError, match="one per band"):
        im.Stage.bands([[4.0], [6.0]], 1, penalty=[1.0, 2.0, 3.0])
    assert "penalty=5" in repr(im.Stage([4.0], 1, penalty=5))


def test_stage_penalty_needs_a_wri_problem(tmp_path, fake):
    problem = _problem(tmp_path, fake)
    with pytest.raises(ValueError, match="regularization="):
        im.FWI(problem, [im.Stage(FREQUENCIES, 1, penalty=2.0)])
    assert fake.submissions == []


# ---------------------------------------------------------------------------
# validation before any job
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(misfit=im.Misfit.huber()), "Misfit.l2"),
        (dict(misfit=im.Misfit.l2(comparison="phase_derivative")), "Misfit.l2"),
        (
            dict(misfit=im.Misfit.l2(normalization=im.Normalization.observed_rms())),
            "Normalization",
        ),
    ],
)
def test_unsupported_misfits_fail_before_any_job(tmp_path, fake, kwargs, message):
    problem = _problem(tmp_path, fake, **kwargs)
    with pytest.raises(ValueError, match=message):
        problem.wri(1.0)
    assert fake.submissions == []


def test_source_dependent_preprocessing_needs_single_source_batches(tmp_path, fake):
    misfit = im.Misfit.l2(preprocess=[im.Preprocess.offset_taper(100.0, 200.0)])
    problem = _problem(tmp_path, fake, misfit=misfit)
    with pytest.raises(ValueError, match="max_batch=1"):
        problem.wri(1.0)
    problem.simulation.acquisition.max_batch = 1
    assert problem.wri(1.0).penalty == 1.0
    assert fake.submissions == []


def test_coupling_preprocessing_is_rejected(tmp_path, fake):
    misfit = im.Misfit.l2(preprocess=[im.Preprocess.receiver_ar1_whiten(0.5)])
    with pytest.raises(ValueError, match="couples receivers"):
        _problem(tmp_path, fake, misfit=misfit).wri(1.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(penalty=0.0), "finite and positive"),
        (dict(penalty=1.0, curvature="newton"), "curvature must be one of"),
        (dict(penalty=1.0, formulation="reduced"), "formulation"),
        (dict(penalty=1.0, data_scale="rms"), "data_scale"),
        (
            dict(penalty=1.0, formulation="original", curvature="exact_gn"),
            "joint_schur",
        ),
    ],
)
def test_invalid_settings_fail_before_any_job(tmp_path, fake, kwargs, message):
    problem = _problem(tmp_path, fake)
    with pytest.raises(ValueError, match=message):
        problem.wri(**kwargs)
    assert fake.submissions == []


def test_capability_catalog_is_enforced_only_when_it_lists_wri(tmp_path):
    older = FakeWRISite(catalog={"imaging", "imaging.waveform"})
    assert _problem(tmp_path, older, subdir="a").wri(1.0).penalty == 1.0

    partial = FakeWRISite(catalog={"imaging", "imaging.wri.curvature.exact_gn"})
    with pytest.raises(ValueError, match="'imaging.wri'"):
        _problem(tmp_path, partial, subdir="b").wri(1.0)

    gradient_only = FakeWRISite(catalog={"imaging", "imaging.wri"})
    wri = _problem(tmp_path, gradient_only, subdir="c").wri(1.0)
    lin = wri.linearize()
    with pytest.raises(ValueError, match="imaging.wri.curvature.metric_frozen"):
        lin.normal
    # GaussNewton needs the curvature action: rejected when FWI is built
    with pytest.raises(ValueError, match="imaging.wri.curvature.metric_frozen"):
        im.FWI(wri, [im.Stage(FREQUENCIES, 1)], optimizer=im.GaussNewton())


def test_workflows_without_wri_support_fail_early(tmp_path, fake):
    wri = _problem(tmp_path, fake).wri(1.0)
    with pytest.raises(ValueError, match="lin.normal"):
        im.LSRTM(wri)
    with pytest.raises(ValueError, match="lin.normal"):
        wri.jacobian()
    assert fake.submissions == []


def test_view_shares_state_and_reports_identity(tmp_path, fake):
    problem = _problem(tmp_path, fake)
    wri = problem.wri(10.0)
    assert wri.problem is problem
    assert wri.identity()["wri"]["penalty"] == 10.0
    assert wri.identity() != wri.restrict(penalty=20.0).identity()
    new = wri.state.with_update(im.ControlVector(wri.vector().values * 1.01, wri.space))
    wri.state = new
    np.testing.assert_allclose(problem.state.values, new.values)
    assert isinstance(im.WRIProblem(problem, 1.0), im.WRIProblem)


def test_low_level_wri_job_reduces_native_covectors(tmp_path, fake):
    from frequensolve.imaging._backend import reduce_covectors
    from frequensolve.imaging.problem import _vector_from_file

    wri = _problem(tmp_path, fake).wri(10.0)
    lin = wri.linearize()
    job = im.FWIOperatorJob(
        "low_level",
        wri.simulation,
        FREQUENCIES,
        action="wri",
        wri={"penalty": 10.0, "objective_normalization": lin.report.normalization},
        objective="objective.h5",
        covector="gradient.h5",
        control_active=["vp", "rho"],
    )
    fake.submit(job).wait()
    reduced = reduce_covectors(job)
    assert reduced.native
    np.testing.assert_allclose(
        _vector_from_file(reduced, lin.space).values, lin.gradient.values, rtol=1e-12
    )
    assert job.objective_value() == pytest.approx(lin.value, rel=1e-12)


def test_stage_frequencies_accept_quantities():
    u = fs.ureg
    stages = im.Stage.bands([[3, 4] * u.Hz, [4000, 5000, 6000] * u.mHz], 2)
    assert [list(s.frequencies) for s in stages] == [[3.0, 4.0], [4.0, 5.0, 6.0]]
    assert list(im.Stage([3, 4] * u.Hz, 1).frequencies) == [3.0, 4.0]
    assert list(im.Stage(5 * u.Hz, 1).frequencies) == [5.0]
    assert list(im.Stage([3.0, 4.0], 1).frequencies) == [3.0, 4.0]
    with pytest.raises(TypeError, match="hertz"):
        im.Stage([3, 4] * u.m, 1)
