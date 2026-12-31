"""Fake-site tests of :mod:`frequensolve.imaging.extension` (FWIME layer)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from frequensolve.imaging import (
    ControlSpace,
    ControlVector,
    DataVector,
    DepthProfile,
    ImagingProblem,
    Misfit,
    SourceParameters,
)
from frequensolve.imaging._artifacts import ExtensionSolveReport, ExtensionVectorFile
from frequensolve.imaging.extension import (
    ExtendedProblem,
    Extension,
    ExtensionLinearization,
    ExtensionSpace,
    ExtensionVector,
    HalfLags,
    HalfOffsets,
    Lags,
)
from frequensolve.imaging.jobs import FWIOperatorJob
from frequensolve.imaging.operators import (
    ExtensionJacobian,
    ExtensionNormal,
    ModelOperator,
    ReducedNormal,
)
from frequensolve.imaging.regularization import Quadratic
from frequensolve.imaging.workflows import FWI, NewtonCG, Stage
from frequensolve.inversion.validation import gradient_taylor_test
from frequensolve.simulation import SolverConfig
from frequensolve.solver import EXTENSION_HALF_LAGS
from frequensolve.units import ureg as u
from tests.imaging_fakes import FakeImagingSite, layered_simulation
from tests.test_imaging_jobs import _assert_valid

pytestmark = pytest.mark.unit

FREQUENCIES = [4.0, 6.0]


def _space():
    return ControlSpace(
        vp=DepthProfile("vp", "sediment", count=5),
        rho=DepthProfile("rho", "sediment", count=3),
    )


def _extension(**kwargs):
    options = dict(
        damping=0.09,  # lambda; Sauce receives the amplitude 0.3
        lag_penalty=1.0,
        lag_scale=20 * u.ms,
        tolerance=1e-8,
        frequency_coupling="independent",
    )
    options.update(kwargs)
    return Extension(
        [HalfLags("vp", count=3, origin=-10 * u.ms, spacing=10 * u.ms)], **options
    )


def test_shared_frequency_fit_dispatches_one_grouped_solve(tmp_path, fake, monkeypatch):
    _, problem = _problem(tmp_path, fake)
    xp = problem.extend(_extension(frequency_coupling="shared"))
    lin = xp.linearize()
    captured = []
    monkeypatch.setattr(lin.view, "_run_job", captured.append)
    job = lin._solve(model_gradient=True, covector="gradient.h5")
    assert captured == [job]
    assert job.frequency_groups == 2
    assert job.extension["solver"]["frequency_weights"] == [1.0, 1.0]
    _assert_valid(job.to_fs())
    assert job.extension_solution_file(2) == job.extension_solution_file(1)
    assert job.extension_report_file(2) != job.extension_report_file(1)
    job.extension["cache_solution"] = False
    assert job.extension_solution_file(2) != job.extension_solution_file(1)


def test_gradient_checkpoint_prefix_reaches_native_solver(tmp_path, fake, monkeypatch):
    _, problem = _problem(tmp_path, fake)
    extension = _extension(
        gradient_checkpoints="iterations/gradient", gradient_checkpoint_interval=10
    )
    assert extension.solver_fs()["gradient_checkpoints"] == "iterations/gradient"
    lin = problem.extend(extension).linearize()
    monkeypatch.setattr(lin.view, "_run_job", lambda job: None)
    job = lin._solve(model_gradient=True, covector="gradient.h5")
    document = job.to_fs()
    _assert_valid(document)
    assert (
        document["fwi_operator"]["extension"]["solver"]["gradient_checkpoint_interval"]
        == 10
    )
    assert str(
        document["fwi_operator"]["extension"]["solver"]["gradient_checkpoints"]
    ).endswith("iterations/gradient")
    with pytest.raises(ValueError, match="nonempty"):
        _extension(gradient_checkpoints=" ")


@pytest.mark.parametrize("interval", [0, -1, 1.5, True, "10"])
def test_gradient_checkpoint_interval_requires_positive_integer(interval):
    with pytest.raises(ValueError, match="positive integer"):
        _extension(gradient_checkpoint_interval=interval)


def test_extension_space_refreshes_after_registry_replaces_provisional_basis(setup):
    sim, problem, xp = setup
    provisional = xp.extension_space
    assert provisional.size == 15
    problem._shared.space = ControlSpace(
        vp=DepthProfile("vp", "sediment", count=7),
        rho=DepthProfile("rho", "sediment", count=3),
    ).bind(sim)
    assert xp.extension_space is not provisional
    assert xp.extension_space.size == 21
    assert xp.extension_space.space is problem.full_space


def test_shared_single_frequency_weight_scales_data_not_regularizer(
    tmp_path, fake, monkeypatch
):
    _, problem = _problem(tmp_path, fake)
    xp = problem.restrict(frequencies=[4.0], weights=[0.7]).extend(
        _extension(frequency_coupling="shared")
    )
    lin = xp.linearize()
    monkeypatch.setattr(lin.view, "_run_job", lambda job: None)
    job = lin._solve()
    assert job.frequency_groups == 1
    assert job.extension["solver"]["frequency_weights"] == [0.7]
    _assert_valid(job.to_fs())


def test_shared_frequency_objective_counts_regularization_once(tmp_path, fake):
    _, problem = _problem(tmp_path, fake)
    lin = problem.extend(_extension(frequency_coupling="shared")).linearize()
    lin.frequency_weights = np.array([0.7, 1.3])
    lin._solve_reports = [
        ExtensionSolveReport(
            baseline="baseline",
            fingerprint="fingerprint",
            damping=1.0,
            method="cg",
            iterations=2,
            converged=True,
            regularization=3.0,
            data_objective=value,
            reduced_objective=value + 3.0,
            raw={"scope": "frequency_band"},
        )
        for value in (2.0, 4.0)
    ]
    assert lin.value == pytest.approx(9.6)
    assert lin.report["regularization"] == 3.0
    assert lin.report["data_objective"] == pytest.approx(6.6)
    with pytest.raises(NotImplementedError, match="Schur"):
        _ = lin.normal


def test_frequency_coupling_default_and_validation():
    fields = [HalfLags("vp", count=3, origin=0, spacing=1)]
    assert Extension(fields, damping=0.3).frequency_coupling == "shared"
    with pytest.raises(ValueError, match="frequency_coupling"):
        Extension(fields, damping=0.3, frequency_coupling="average")


def _simulation(tmp_path, *, relaxed=False):
    sim = layered_simulation(tmp_path / "project")
    sim += SolverConfig(relaxed_assembly=relaxed)
    sim.save()
    return sim


def _problem(tmp_path, fake, **kwargs):
    sim = _simulation(tmp_path)
    options = dict(
        controls=_space(),
        observed={"surface": tmp_path / "observed.h5"},
        frequencies=FREQUENCIES,
        site=fake,
        name="fwime",
    )
    options.update(kwargs)
    return sim, ImagingProblem(sim, **options)


@pytest.fixture
def fake():
    return FakeImagingSite(seed=7)


@pytest.fixture
def setup(tmp_path, fake):
    sim, problem = _problem(tmp_path, fake)
    xp = problem.extend(_extension())
    return sim, problem, xp


def _surrogates(fake, lin):
    """Return ``(FakeLinearization, FakeExtension)`` behind ``lin``."""

    base = fake.linearizations[lin.state_fingerprint]
    sizes = lin.problem.full_space.sizes
    return base, fake.extension_surrogate(base, lin.extension_space.fields_fs(), sizes)


def _dense_reduced_normal(fake, lin):
    base, ext = _surrogates(fake, lin)
    solver = lin.extension.solver_fs()
    total = np.zeros((base.J.shape[1], base.J.shape[1]))
    for weight, frequency in zip(lin.frequency_weights, lin.frequencies):
        rows = base.rows(frequency)
        total += weight * ext.reduced_normal_matrix(rows, base.J[rows], solver)
    return total


# ---------------------------------------------------------------------------
# fields and extension
# ---------------------------------------------------------------------------


def test_lags_and_half_offsets_normalize_units():
    lags = HalfLags("vp", count=3, origin=-10 * u.ms, spacing=0.01 * u.s)
    assert (lags.count, lags.origin, lags.spacing, lags.units) == (3, -10.0, 10.0, "ms")
    np.testing.assert_allclose(lags.coordinates(), [-0.01, 0.0, 0.01])
    assert lags.to_fs("acoustic_vp") == {
        "control": "acoustic_vp",
        "half_lags": {"count": 3, "origin": -10.0, "spacing": 10.0, "units": "ms"},
    }
    # Solvers without imaging.extension.half_lags read full source delays 2*tau.
    assert lags.to_fs("acoustic_vp", legacy_lags=True) == {
        "control": "acoustic_vp",
        "lags": {"count": 3, "origin": -20.0, "spacing": 20.0, "units": "ms"},
    }
    offsets = HalfOffsets("vp", [[-25.0, 0.0], [0.0, 0.0], [25.0, 0.0]], packet_mb=8)
    # bare half-offsets are in the default length (m) until bound
    assert offsets.n_axis == 3 and offsets.units is None
    assert offsets.length_units == "m"
    np.testing.assert_allclose(offsets.coordinates()[:, 0], [-25.0, 0.0, 25.0])
    assert offsets.to_fs()["offsets"]["packet_mb"] == 8.0
    assert offsets.to_fs()["offsets"]["units"] == "m"
    bound = offsets.with_default_length("km")
    assert bound.units == "km"
    np.testing.assert_allclose(bound.coordinates()[:, 0], [-25e3, 0.0, 25e3])
    km = HalfOffsets("vp", np.array([[0.1, 0.0]]) * u.km)
    np.testing.assert_allclose(km.coordinates(), [[100.0, 0.0]])
    assert km.units == "km" and km.with_default_length("m") == km

    with pytest.raises(TypeError, match="replaced by HalfLags.*origin / 2"):
        Lags("vp", count=3, origin=-20 * u.ms, spacing=10 * u.ms)
    with pytest.raises(ValueError, match="count"):
        HalfLags("vp", count=0, origin=0.0, spacing=1.0)
    with pytest.raises(ValueError, match="spacing"):
        HalfLags("vp", count=2, origin=0.0, spacing=0.0)
    with pytest.raises(ValueError, match="quantity"):
        HalfLags("vp", count=2, origin=1 * u.m, spacing=1.0)
    with pytest.raises(ValueError, match="half_offsets"):
        HalfOffsets("vp", [[1.0, 2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="packet_mb"):
        HalfOffsets("vp", [[1.0, 0.0]], packet_mb=0.0)


def test_labelled_extension_axes_and_penalty_scales(setup):
    _, problem, _ = setup

    def labelled(value, unit):
        return xr.DataArray(value, attrs={"units": unit})

    lag = HalfLags("vp", 3, labelled(-0.01, "s"), labelled(10, "ms"))
    assert lag.to_fs("vp") == HalfLags("vp", 3, -10, 10).to_fs("vp")
    offsets = labelled([[0.025, 0], [-0.025, 0]], "km")
    h = HalfOffsets("rho", offsets, units="m")
    for axis in (h, HalfOffsets("rho", offsets)):
        np.testing.assert_allclose(axis.coordinates(), [[25, 0], [-25, 0]])
    ext = Extension(
        [lag, h],
        damping=0.09,
        lag_penalty=1.0,
        lag_scale=labelled(20.0, "ms"),
        offset_penalty=1.0,
        offset_scale=labelled(0.05, "km"),
    )
    assert ext.lag_scale_seconds() == pytest.approx(0.02)
    assert ext.offset_scale_meters() == pytest.approx(50.0)
    space = ExtensionSpace(problem.full_space, ext)
    penalty = space.unpack(ext.axis_penalties(space))
    np.testing.assert_allclose(penalty["vp"], np.tile([0.25, 0, 0.25], (5, 1)))
    np.testing.assert_allclose(penalty["rho"], 0.25)
    with pytest.raises(ValueError):
        HalfLags("vp", 3, 0, labelled(1.0, "m"))
    with pytest.raises(ValueError):
        HalfOffsets("rho", labelled([[1.0, 0]], "ms"), units="m")
    with pytest.raises(ValueError):
        Extension(lag, damping=0.09, lag_scale=labelled(1.0, "m"))


def test_extension_validates_and_serializes():
    ext = _extension(
        field_scales=[1500.0], cache_mb=0, reduced_normal={"max_iterations": 10}
    )
    payload = ext.to_fs({"vp": "acoustic_vp"})
    assert payload["fields"][0]["control"] == "acoustic_vp"
    assert payload["solver"] == {
        "damping": 0.3,
        "relative_tolerance": 1e-8,
        "absolute_tolerance": 0.0,
        "max_iterations": 200,
        "require_convergence": True,
        "lag_penalty": 1.0,
        "lag_scale": {"value": 20.0, "units": "ms"},
        "field_scales": [1500.0],
        "cache_mb": 0.0,
    }
    assert payload["reduced_normal"] == {"max_iterations": 10}
    assert ext.lag_scale_seconds() == pytest.approx(0.02)
    assert ext.controls == ("vp",)

    with pytest.raises(ValueError, match="damping"):
        _extension(damping=0.0)
    with pytest.raises(ValueError, match="lag_penalty > 0 requires lag_scale"):
        Extension(
            [HalfLags("vp", count=2, origin=0.0, spacing=1.0)],
            damping=0.1,
            lag_penalty=1.0,
        )
    with pytest.raises(ValueError, match="offset_penalty > 0"):
        Extension([HalfOffsets("vp", [[1.0, 0.0]])], damping=0.1, offset_penalty=1.0)
    with pytest.raises(ValueError, match="field_scales"):
        _extension(field_scales=[1.0, 2.0])
    with pytest.raises(ValueError, match="duplicate"):
        Extension(
            [
                HalfLags("vp", count=2, origin=0.0, spacing=1.0),
                HalfOffsets("vp", [[1.0, 0.0]]),
            ],
            damping=0.1,
        )
    with pytest.raises(ValueError, match="reduced_normal"):
        _extension(reduced_normal={"bogus": 1})
    with pytest.raises(ValueError, match="at least one field"):
        Extension([], damping=0.1)
    with pytest.raises(ValueError, match="convertible"):
        Extension(
            [HalfLags("vp", count=2, origin=0.0, spacing=1.0)],
            damping=0.1,
            lag_penalty=1.0,
            lag_scale=(1.0, "m"),
        )


# ---------------------------------------------------------------------------
# tap space and vectors
# ---------------------------------------------------------------------------


def test_extension_space_layout_and_vector_round_trip(setup, tmp_path):
    sim, problem, xp = setup
    space = xp.extension_space
    assert isinstance(space, ExtensionSpace)
    assert space.controls == ("vp",)
    assert space.control_ids == {"vp": "vp"}
    assert space.spatial_counts == {"vp": 5}
    assert space.size == 15 and space.shapes() == {"vp": (5, 3)}
    assert space.slices == {"vp": slice(0, 15)}
    np.testing.assert_allclose(space.axis_coordinates("vp"), [-0.01, 0.0, 0.01])
    assert space.fields_fs()[0]["control"] == "vp"

    taps = space.pack({"vp": np.arange(15.0).reshape(5, 3, order="F")})
    np.testing.assert_array_equal(taps.values, np.arange(15.0))
    np.testing.assert_array_equal(taps["vp"], np.arange(15.0).reshape(5, 3, order="F"))
    assert taps.fields()["vp"].shape == (5, 3)

    other = space.random(3)
    assert isinstance(taps + other, ExtensionVector)
    np.testing.assert_allclose(
        (2.0 * taps - other).values, 2.0 * taps.values - other.values
    )
    assert taps.dot(other) == pytest.approx(float(taps.values @ other.values))
    assert taps.norm() == pytest.approx(np.linalg.norm(taps.values))
    assert (-taps).values[1] == -1.0 and taps == taps.copy()

    file = taps.to_file(
        fingerprint="sha256:ext", baseline="sha256:state", role="tangent"
    )
    assert isinstance(file, ExtensionVectorFile) and file.size == 15
    assert file.fields[0].axis == "lag" and file.fields[0].control == "vp"
    path = file.write(tmp_path / "taps.h5")
    back = ExtensionVector.from_file(path, space)
    assert back == taps
    np.testing.assert_array_equal(ExtensionVectorFile.read(path).pack(), taps.values)

    dataset = taps.to_xarray()
    assert dataset["vp"].dims[-1] == "tau"
    np.testing.assert_allclose(dataset["vp"].coords["tau"].values, [-0.01, 0.0, 0.01])
    assert dataset["vp"].coords["tau"].attrs["units"] == "s"
    np.testing.assert_array_equal(dataset["vp"].values, taps["vp"])

    with pytest.raises(ValueError, match="entries"):
        ExtensionVector(np.zeros(4), space)
    with pytest.raises(ValueError, match="real"):
        ExtensionVector(np.zeros(15, dtype=complex), space)
    wrong = ExtensionSpace(
        problem.full_space, HalfLags("vp", count=2, origin=0.0, spacing=1.0)
    )
    with pytest.raises(ValueError, match="shape"):
        ExtensionVector.from_file(path, wrong)
    with pytest.raises(ValueError, match="material"):
        ExtensionSpace(
            ControlSpace(
                vp=DepthProfile("vp", "sediment", count=2), src=SourceParameters()
            ).bind(sim),
            HalfLags("src", count=2, origin=0.0, spacing=1.0),
        )
    with pytest.raises(ValueError, match="not a block"):
        ExtensionSpace(
            problem.full_space, HalfLags("qp", count=2, origin=0.0, spacing=1.0)
        )


def test_half_offset_vector_to_xarray_labels_offset_components(setup):
    sim, problem, xp = setup
    offsets = [[-25.0, 0.0], [0.0, 0.0], [25.0, 10.0]]
    space = ExtensionSpace(problem.full_space, HalfOffsets("vp", offsets))
    taps = space.pack({"vp": np.arange(15.0).reshape(5, 3, order="F")})

    image = taps.to_xarray()["vp"]

    assert image.dims[-1] == "offset" and image.shape[-1] == 3
    np.testing.assert_array_equal(image.coords["offset"].values, [0, 1, 2])
    np.testing.assert_allclose(image.coords["half_offset_x"].values, [-25.0, 0.0, 25.0])
    np.testing.assert_allclose(image.coords["half_offset_z"].values, [0.0, 0.0, 10.0])
    assert image.coords["half_offset_x"].attrs["units"] == "m"
    np.testing.assert_array_equal(image.values, taps["vp"])
    gather = image.swap_dims(offset="half_offset_x")
    assert space.pack({"vp": gather.isel(half_offset_x=[2, 0, 1])}) == taps
    np.testing.assert_array_equal(
        gather.sel(half_offset_x=25.0).values, taps["vp"][:, 2]
    )


# ---------------------------------------------------------------------------
# construction and capabilities
# ---------------------------------------------------------------------------


def test_extend_shares_state_and_rejects_unsupported_setups(tmp_path, fake, setup):
    sim, problem, xp = setup
    assert isinstance(xp, ExtendedProblem)
    assert xp.problem is problem and xp.state is problem.state
    assert xp.space.blocks == ("model.vp", "model.rho")
    assert xp.frequencies == FREQUENCIES and xp.smoothing is None
    assert xp.identity()["extension"]["fields"][0]["control"] == "vp"
    report = xp.capabilities()
    assert report["ok"] and report["taps"] == 15 and report["losses"] == ["l2"]

    view = xp.restrict(frequencies=[4.0], active=["vp"])
    assert isinstance(view, ExtendedProblem)
    assert view.frequencies == [4.0] and view.space.blocks == ("model.vp",)
    assert view.extension is xp.extension and view.state is problem.state

    # source block active
    with pytest.raises(ValueError, match="material control blocks"):
        problem.restrict(active=["vp"])  # sanity: base restrict is fine
        ImagingProblem(
            sim,
            controls=ControlSpace(
                vp=DepthProfile("vp", "sediment", count=2), src=SourceParameters()
            ),
            observed={"surface": "observed.h5"},
            frequencies=FREQUENCIES,
            site=fake,
            name="src",
        ).extend(_extension())
    # phase comparison
    with pytest.raises(ValueError, match="waveform"):
        problem.restrict(misfit=Misfit(comparison="phase_derivative")).extend(
            _extension()
        )
    # relaxed assembly is an accepted approximation
    relaxed = ImagingProblem(
        _simulation(tmp_path / "relaxed", relaxed=True),
        controls=_space(),
        observed={"surface": "observed.h5"},
        frequencies=FREQUENCIES,
        site=fake,
        name="relaxed",
    )
    assert relaxed.extend(_extension()).capabilities()["ok"]
    # field must borrow a block of the space
    with pytest.raises(ValueError, match="not a block"):
        problem.extend(
            Extension([HalfLags("qp", count=2, origin=0.0, spacing=1.0)], damping=0.1)
        )
    with pytest.raises(TypeError):
        problem.extend({"fields": []})


def test_reflectivity_blocks_are_rejected(tmp_path, fake):
    from frequensolve.imaging import ReflectivityField, ReflectivityParameters

    sim = _simulation(tmp_path)
    problem = ImagingProblem(
        sim,
        controls=ControlSpace(
            vp=DepthProfile("vp", "sediment", count=3),
            refl=ReflectivityParameters(
                parameterization="vp_ip",
                fields=[ReflectivityField("ip", layer=2, axis=2, basis="vp")],
            ),
        ),
        observed={"surface": "observed.h5"},
        frequencies=FREQUENCIES,
        site=fake,
        name="refl",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        problem.extend(_extension())
    with pytest.raises(ValueError, match="mutually exclusive"):
        problem.restrict(active=["vp"]).extend(_extension())


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------


def _extension_jobs(fake):
    return [
        job
        for job in fake.jobs
        if isinstance(job, FWIOperatorJob) and job.extension is not None
    ]


def test_solver_without_half_lags_receives_full_delays(tmp_path, fake, monkeypatch):
    _, problem = _problem(tmp_path, fake, frequencies=[4.0])
    native, _ = problem.extend(_extension()).solve()
    monkeypatch.setattr(
        problem, "_solver_supports", lambda operation: operation != EXTENSION_HALF_LAGS
    )
    legacy, _ = problem.extend(_extension()).solve()
    jobs = _extension_jobs(fake)
    payloads = [job.to_fs()["fwi_operator"]["extension"] for job in jobs]
    old = [p for p in payloads if "lags" in p["fields"][0]]
    assert old and len(old) + sum(
        "half_lags" in p["fields"][0] for p in payloads
    ) == len(payloads)
    for payload in old:
        assert payload["fields"][0]["lags"] == {
            "count": 3,
            "origin": -20.0,
            "spacing": 20.0,
            "units": "ms",
        }
        if "solver" in payload:
            assert payload["solver"]["lag_scale"] == {"value": 40.0, "units": "ms"}
    # The doubled delays and lag_scale give the same penalty, so the same taps.
    np.testing.assert_allclose(legacy.values, native.values, rtol=1e-12)


@pytest.mark.parametrize("frequency", [4.0, 4.0 - 0.5j])
def test_extension_jobs_validate_against_the_pinned_schema(tmp_path, fake, frequency):
    sim, problem = _problem(tmp_path, fake, frequencies=[frequency])
    xp = problem.extend(_extension())
    assert xp.capabilities()["ok"]
    view = xp.restrict(frequencies=[frequency])
    lin = view.linearize()
    taps, report = view.solve()
    view.gradient()
    dv = view.space.random(1)
    view.normal() @ dv
    t = view.extension_space.random(2)
    lin.jacobian @ t
    lin.jacobian.H @ lin.data_space.random(3)
    lin.tap_normal @ t

    jobs = _extension_jobs(fake)
    kinds = {
        (job.action, job.model_gradient, job.reduced_normal is not None) for job in jobs
    }
    assert kinds == {
        ("linearize", False, False),
        ("solve", False, False),
        ("solve", True, False),
        ("solve", False, True),
        ("jvp", False, False),
        ("vjp", False, False),
        ("normal", False, False),
    }
    for job in jobs:
        payload = _assert_valid(job.to_fs())
        op = payload["fwi_operator"]
        assert op["controls"]["active"] == ["model.vp", "model.rho"]
        assert op["extension"]["fields"] == [
            {
                "control": "vp",
                "half_lags": {
                    "count": 3,
                    "origin": -10.0,
                    "spacing": 10.0,
                    "units": "ms",
                },
            }
        ]
        assert "control_sensitivities" not in payload
        if job.action == "solve":
            solver = op["extension"]["solver"]
            assert solver["damping"] == 0.3 and solver["lag_scale"] == {
                "value": 20.0,
                "units": "ms",
            }
            assert solver["solution"].endswith("taps.h5")
            assert solver["report"].endswith("inner_solve.json")
            if job.reduced_normal is not None:
                # One direction set serves every task. Pack combines the resulting covectors.
                assert (
                    "direction_set" in op and "direction" not in op and "covector" in op
                )
                assert op["reduced_normal"] == {}
            elif job.model_gradient:
                assert op["model_gradient"] is True and "covector" in op
            else:
                assert "covector" not in op
        elif job.action == "linearize":
            assert op["extension"]["manifest"].endswith("extension.json")
            assert op["extension"]["covector"].endswith("residual.h5")
            assert "covector" not in op
        elif job.action == "jvp":
            assert "direction" in op["extension"] and "direction" not in op
            # The tap vector is one file for every task, stamped with the control identity.
            taps = ExtensionVectorFile.read(op["extension"]["direction"])
            assert taps.control_identity is not None and taps.baseline is None
        elif job.action == "vjp":
            assert "covector" in op["extension"] and "covector" not in op
        else:
            assert {"direction", "covector"} <= set(op["extension"])
    # one single-frequency job per action on the saved task
    assert all(job.n_tasks == 1 for job in jobs)
    assert all(job.f_list == [frequency] for job in jobs)
    for job in jobs:
        pair = job.to_fs()["f_list"][0]
        expected = (
            [frequency.real, frequency.imag]
            if isinstance(frequency, complex)
            else frequency
        )
        np.testing.assert_allclose(pair, expected)


def test_multi_frequency_actions_submit_one_job_each(setup, fake):
    sim, problem, xp = setup
    lin = xp.linearize()
    assert lin.frequencies == [4.0, 6.0]
    before = len(fake.jobs)
    solutions = xp.solve_all()
    t = xp.extension_space.random(2)
    lin.jacobian @ t
    lin.jacobian.H @ lin.data_space.random(3)
    lin.tap_normal @ t
    lin.normal @ xp.space.random(1)

    jobs = fake.jobs[before:]
    assert [(job.action, job.reduced_normal is not None) for job in jobs] == [
        ("solve", False),
        ("jvp", False),
        ("vjp", False),
        ("normal", False),
        ("solve", True),
    ]
    assert all(job.f_list == [4.0, 6.0] for job in jobs)
    assert all(job.state == lin.job.state_file() for job in jobs)
    # per-task taps under one stem; each task's solution is read back
    jvp = jobs[1]
    assert all(jvp.task_input(jvp.extension["direction"], t).is_file() for t in (1, 2))
    assert len(solutions) == 2
    with pytest.raises(ValueError, match="single-frequency"):
        xp.solve()


def test_extension_pack_uses_operator_weights_and_requires_a_result(setup, fake):
    from frequensolve.orchestrator.sites.base import _pack_enabled

    _, _, xp = setup
    lin = xp.restrict(weights=[2.0, 0.5]).linearize()
    dual = lin.data_space.random(3)
    direction = lin.extension_space.random(2)
    forward = lin.jvp(direction)
    adjoint = lin.vjp(dual)
    normal = lin.apply_tap_normal(direction)
    np.testing.assert_allclose(
        adjoint.values @ direction.values, np.vdot(dual.values, forward.values).real
    )
    np.testing.assert_allclose(normal.values, lin.vjp(lin.weight_data(forward)).values)
    for job in _extension_jobs(fake):
        if job.action == "jvp":
            assert not job.requires_pack and not _pack_enabled(job, True)
            continue
        assert _pack_enabled(job, True)
        with pytest.raises(ValueError, match="requires the solver pack"):
            _pack_enabled(job, False)
        expected = [1.0, 1.0] if job.action == "vjp" else [2.0, 0.5]
        assert job.extension["stack_weights"] == expected
        assert job.extension_stack_file().is_file()
        assert all(not job.extension_covector_file(i).exists() for i in (1, 2))
    job = lin.job
    job.extension["stack_weights"].reverse()
    with pytest.raises(ValueError, match="frequencies, weights or saved states"):
        lin._tap_result(job)
    job.extension["stack_weights"].reverse()
    (job._result_path / "_fs_run/operations/pack/result.json").unlink()
    with pytest.raises(FileNotFoundError, match="Missing completed extension pack"):
        lin._tap_result(job)


def test_fit_retrieval_is_explicit_and_cached(setup, fake, monkeypatch):
    _, _, xp = setup
    fetched = []

    def fetch(job, *, requests, include_defaults):
        assert not include_defaults
        assert [(r.role, r.retention) for r in requests] == [
            ("model_extension_solution", "cache")
        ]
        fetched.append(job)

    monkeypatch.setattr(fake, "fetch_artifacts", fetch, raising=False)
    lin = xp.restrict(weights=[0.25, 1.75]).linearize()
    assert np.isfinite(lin.gradient.values).all()
    assert np.isfinite(lin.value) and len(lin.solve_reports) == 2
    job = fake.jobs[-1]
    assert job.extension["cache_solution"]
    assert job.extension["stack_weights"] == [0.25, 1.75]
    assert all(not job.covector_file(i).exists() for i in (1, 2))
    assert not fetched
    assert len(lin.taps) == len(lin.solutions) == 2
    assert fetched == [job]
    lin.task_fingerprints[1] = (lin.task_fingerprints[1][0], "stale-registry")
    with pytest.raises(ValueError, match="control registries"):
        lin._model_result(job)


def test_extension_pack_validation(setup):
    _, _, xp = setup
    lin = xp.linearize()
    for weights in ([1.0], [0.0, np.inf], [1.0, 2j], [True, False], ["one", "two"]):
        with pytest.raises(ValueError, match="stack weight|stack_weights"):
            lin.view._operator_job(
                lin.space,
                "linearize",
                frequencies=lin.frequencies,
                extension={**lin.job.extension, "stack_weights": weights},
            )


def test_dry_run_describes_the_extension_linearize(setup):
    sim, problem, xp = setup
    payload = xp.dry_run()
    assert payload["action"] == "linearize" and payload["n_tasks"] == 2
    assert payload["taps"] == 15
    assert payload["extension"]["fields"][0]["control"] == "vp"
    assert payload["job"]["fwi_operator"]["extension"]["manifest"].endswith(
        "extension.json"
    )
    # the authored point discovers the registry in the extension job itself
    assert payload["registry_discovery"] is False
    controls = payload["job"]["fwi_operator"]["controls"]
    assert controls["state_output"].endswith("baseline.h5")
    assert controls["manifest"].endswith("registry.json")


# ---------------------------------------------------------------------------
# linearization, solve, value, gradient
# ---------------------------------------------------------------------------


def test_linearize_caches_and_carries_the_residual_covector(setup, fake):
    sim, problem, xp = setup
    lin = xp.linearize()
    assert isinstance(lin, ExtensionLinearization)
    assert lin.frequencies == FREQUENCIES and lin.space.blocks == (
        "model.vp",
        "model.rho",
    )
    assert lin.extension_space is xp.extension_space
    assert len(lin.manifests) == 2 and len(lin.extension_fingerprints) == 2
    assert lin.registry_fingerprint == problem._shared.manifest.fingerprint
    base, ext = _surrogates(fake, lin)
    assert lin.extension_fingerprints[0] == (ext.fingerprint, base.state_fingerprint)
    np.testing.assert_allclose(
        lin.covector.values, np.real(ext.B.conj().T @ base.residual)
    )
    assert lin.baseline_value == pytest.approx(
        0.5 * np.vdot(base.residual, base.residual).real
    )
    # cached: no new jobs for the same point
    count = len(fake.jobs)
    assert xp.linearize() is lin and xp.linearize(problem.vector()) is lin
    assert len(fake.jobs) == count
    # a moved point is a new linearization
    moved = xp.linearize(problem.vector() + 0.1)
    assert moved is not lin and moved.fingerprint != lin.fingerprint


def test_model_directions_use_each_frequency_registry(setup, monkeypatch):
    from dataclasses import replace

    from frequensolve.imaging import extension as extension_module
    from frequensolve.imaging._artifacts import ControlVectorFile

    _, _, extended = setup
    read = extension_module.read_manifest

    def frequency_registry(job, task=1):
        registry = read(job, task=task)
        return replace(registry, fingerprint=f"frequency-registry-{task}")

    monkeypatch.setattr(extension_module, "read_manifest", frequency_registry)
    linearization = extended.linearize()
    directory = linearization._ops_dir()
    stem = linearization._direction_stem(extended.space.ones(), directory)
    for task in (1, 2):
        vector = ControlVectorFile.read(linearization.job.task_input(stem, task))
        assert vector.control_registry_fingerprint == f"frequency-registry-{task}"


def test_solve_matches_the_closed_form_taps(setup, fake):
    sim, problem, xp = setup
    with pytest.raises(ValueError, match="single-frequency"):
        xp.solve()
    solutions = xp.solve_all()
    assert len(solutions) == 2
    lin = xp.linearize()
    base, ext = _surrogates(fake, lin)
    solver = xp.extension.solver_fs()
    for (taps, report), frequency in zip(solutions, FREQUENCIES):
        rows = base.rows(frequency)
        _z, expected = ext.solve(rows, base.residual[rows], solver)
        assert isinstance(taps, ExtensionVector) and isinstance(
            report, ExtensionSolveReport
        )
        np.testing.assert_allclose(taps.values, expected, rtol=1e-10, atol=1e-12)
        assert report.converged and report.lag_scale_seconds == pytest.approx(0.02)
        assert report.reduced_objective is not None
    view = xp.restrict(frequencies=[6.0])
    taps, report = view.solve()
    np.testing.assert_allclose(taps.values, solutions[1][0].values)
    assert view.value() == pytest.approx(report.reduced_objective)
    assert xp.value() == pytest.approx(sum(r.reduced_objective for _, r in solutions))
    assert xp.value() < lin.baseline_value


def test_unconverged_inner_solve_is_reported(tmp_path, fake):
    sim, problem = _problem(tmp_path, fake)
    xp = problem.extend(_extension(max_iterations=0))
    with pytest.raises(RuntimeError, match="did not converge") as failure:
        xp.value()
    assert "relative residual" in str(failure.value)
    assert "raise relative_damping, damping" in str(failure.value)
    lenient = problem.extend(_extension(max_iterations=0, require_convergence=False))
    with pytest.warns(RuntimeWarning, match="require_convergence=False"):
        assert np.isfinite(lenient.value())
    assert not lenient.linearize().converged


def test_value_and_gradient_pass_the_taylor_test(setup, fake):
    sim, problem, xp = setup
    x0 = problem.vector().values + 0.05
    direction = xp.space.random(5).values

    def value(m):
        return xp.value(m)

    def gradient(m):
        g = xp.gradient(m)
        assert isinstance(g, ControlVector) and g.space.equivalent(xp.space)
        return g.values

    lin = xp.linearize(x0)
    base, ext = _surrogates(fake, lin)
    solver = xp.extension.solver_fs()
    expected = np.zeros(base.J.shape[1])
    for frequency in FREQUENCIES:
        rows = base.rows(frequency)
        _z, taps = ext.solve(rows, base.residual[rows], solver)
        expected += np.real(
            base.J[rows].conj().T @ (base.residual[rows] + ext.B[rows] @ taps)
        )
    np.testing.assert_allclose(gradient(x0), expected, rtol=1e-9, atol=1e-12)
    # the reduced gradient came from the solve + model_gradient family (no extra solve)
    before = len(fake.jobs)
    xp.value(x0)
    assert len(fake.jobs) == before

    report = gradient_taylor_test(
        value, gradient, x0, direction, steps=(1e-1, 3e-2, 1e-2, 3e-3)
    )
    assert report["passed"], report


def test_frequency_weights_scale_value_gradient_and_normal(setup):
    sim, problem, xp = setup
    weighted = xp.restrict(weights=[2.0, 0.5])
    lin = xp.linearize()
    wlin = weighted.linearize()
    parts = [r.reduced_objective for r in lin.solve_reports]
    assert weighted.value() == pytest.approx(2.0 * parts[0] + 0.5 * parts[1])
    single_a = xp.restrict(frequencies=[4.0]).gradient().values
    single_b = xp.restrict(frequencies=[6.0]).gradient().values
    np.testing.assert_allclose(
        weighted.gradient().values, 2.0 * single_a + 0.5 * single_b
    )
    dv = xp.space.random(9)
    ha = xp.restrict(frequencies=[4.0]).normal() @ dv
    hb = xp.restrict(frequencies=[6.0]).normal() @ dv
    np.testing.assert_allclose(
        (wlin.normal @ dv).values, 2.0 * ha.values + 0.5 * hb.values, rtol=1e-10
    )


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------


def test_extension_jacobian_is_typed_and_passes_the_adjoint_test(setup, fake):
    sim, problem, xp = setup
    lin = xp.linearize()
    B = lin.jacobian
    assert isinstance(B, ExtensionJacobian) and isinstance(B, ModelOperator)
    assert B.shape == (lin.data_space.size, 15) and B.dtype == np.complex128
    assert B.domain is lin.extension_space and B.range is lin.data_space
    assert "ExtensionSpace[15]" in repr(B)
    base, ext = _surrogates(fake, lin)
    t = lin.extension_space.random(1)
    b_t = B @ t
    assert isinstance(b_t, DataVector)
    np.testing.assert_allclose(b_t.values, ext.B @ t.values, rtol=1e-12)
    r = lin.data_space.random(2)
    bh_r = B.H @ r
    assert isinstance(bh_r, ExtensionVector) and bh_r.space is lin.extension_space
    np.testing.assert_allclose(
        bh_r.values, np.real(ext.B.conj().T @ r.values), rtol=1e-12
    )
    report = B.dot_test(seed=4, tolerance=1e-10)
    assert report["passed"], report
    with pytest.raises(ValueError, match="different extension space"):
        B @ ExtensionSpace(
            problem.full_space, HalfLags("vp", count=3, origin=0.0, spacing=2.0)
        ).random(1)

    N = lin.tap_normal
    assert isinstance(N, ExtensionNormal) and N.H is N and N.shape == (15, 15)
    n_t = N @ t
    np.testing.assert_allclose(
        n_t.values, np.real(ext.B.conj().T @ (ext.B @ t.values)), rtol=1e-12
    )
    np.testing.assert_allclose(n_t.values, (B.H @ (B @ t)).values, rtol=1e-12)
    # memoized per input
    count = len(fake.jobs)
    B @ t
    N @ t
    assert len(fake.jobs) == count


def test_reduced_normal_is_self_adjoint_and_equals_the_schur_complement(setup, fake):
    sim, problem, xp = setup
    H = xp.normal()
    assert isinstance(H, ReducedNormal) and H.H is H and H.T is H
    assert H.shape == (8, 8) and H.domain is H.range
    assert H.linearization is xp.linearize() and H.point == xp.linearize().point
    dense = _dense_reduced_normal(fake, xp.linearize())
    a = xp.space.random(1)
    b = xp.space.random(2)
    ha = H @ a
    assert isinstance(ha, ControlVector)
    np.testing.assert_allclose(ha.values, dense @ a.values, rtol=1e-9, atol=1e-12)
    hb = H @ b
    assert np.dot(ha.values, b.values) == pytest.approx(np.dot(a.values, hb.values))
    count = len(fake.jobs)
    H @ a
    assert len(fake.jobs) == count
    # the reduced normal is the GN normal minus a positive semidefinite part
    base, ext = _surrogates(fake, xp.linearize())
    gn = np.real(base.J.conj().T @ base.J)
    assert np.all(np.linalg.eigvalsh(gn - dense) >= -1e-9)
    reports = [
        ExtensionSolveReport.load(job.extension_report_file(1))
        for job in _extension_jobs(fake)
        if job.reduced_normal is not None
    ]
    assert reports and all(
        r.reduced_normal.method == "gauss_newton_schur" for r in reports
    )
    assert ReducedNormal(xp, xp.vector()).linearization is xp.linearize()


def test_check_runs_every_identity(setup):
    sim, problem, xp = setup
    report = xp.restrict(frequencies=[4.0]).check(seed=3, tolerance=1e-8)
    assert report["adjoint"]["passed"] and report["normal"]["passed"]
    assert report["reduced_normal"]["passed"] and report["taylor"]["passed"]
    assert report["passed"]


def test_check_tolerance_follows_the_solver_precision(setup):
    from frequensolve.imaging.operators import adjoint_test_tolerance

    sim, problem, xp = setup
    view = xp.restrict(frequencies=[4.0])
    report = view.check(seed=3, taylor=False)
    # single-precision solves cannot meet a double-precision tolerance
    assert report["tolerance"] == adjoint_test_tolerance(sim) == 1.0e-2
    assert report["passed"]


# ---------------------------------------------------------------------------
# FWI on the extended problem
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regularization_weight", [0.0, 0.2])
def test_fwi_decreases_the_reduced_objective(setup, fake, regularization_weight):
    sim, problem, xp = setup
    problem.state = problem.state_from(np.linspace(-0.5, 0.5, 8))
    regularization = Quadratic(np.eye(xp.space.size), weight=regularization_weight)
    bound = regularization.bind(xp.space)
    initial = xp.value() + bound.value(problem.vector())
    fwi = FWI(
        xp,
        stages=[Stage(FREQUENCIES, iterations=10)],
        optimizer=NewtonCG(
            max_cg_iterations=20,
            initial_forcing=1e-8,
            minimum_forcing=1e-8,
            maximum_forcing=1e-8,
            # Match the inner forcing accuracy; smaller residuals vary across BLAS.
            gradient_tolerance=1e-8,
            objective_tolerance=0.0,
            step_tolerance=0.0,
        ),
        regularization=regularization,
    )
    result = fwi.run(resume=False)
    assert result.stages[0].success
    assert result.stages[0].final_loss.total < initial
    final = result.state.vector(xp.space)
    loss = result.stages[0].final_loss
    lin = xp.linearize(final)
    assert lin.report["regularization"] > 0.0  # backend tap regularization
    assert loss.data == pytest.approx(lin.value)
    assert loss.regularization == pytest.approx(bound.value(final))
    assert loss.total == pytest.approx(lin.value + bound.value(final))
    # Both terms must participate in the optimum, with the inner term counted once.
    assert np.linalg.norm(lin.gradient.values + bound.gradient(final).values) < 1e-5
    assert problem.state is result.state
    assert any(job.reduced_normal is not None for job in _extension_jobs(fake))
    assert any(job.model_gradient for job in _extension_jobs(fake))


def test_extension_workspace_budget_is_deprecated_and_not_emitted():
    with pytest.warns(DeprecationWarning, match="workspace_mb"):
        ext = _extension(workspace_mb=64.0)
    assert "workspace_mb" not in ext.solver_fs()


def test_reduced_products_evict_the_least_recent_direction(setup, fake):
    _, _, problem = setup
    linearization = problem.linearize()
    normal = linearization.normal
    a, b, c = (problem.space.random(seed) for seed in (1, 2, 3))
    first = (normal @ a).values.copy()
    normal @ b
    normal @ a
    normal @ c
    assert len(linearization._ops["reduced_normal"]) == problem.cache.capacity == 2
    count = len(fake.jobs)
    np.testing.assert_array_equal((normal @ a).values, first)
    assert len(fake.jobs) == count
    normal @ b
    assert len(fake.jobs) > count


def test_pack_aligns_labelled_extension_and_spatial_axes(setup):
    _, problem, _ = setup
    space = ExtensionSpace(
        problem.full_space, [HalfLags("vp", 3, -10, 10), HalfLags("rho", 5, -20, 10)]
    )
    taps = space.random(seed=5)
    ds = taps.to_xarray()
    assert ds.vp.dims == ("depth", "tau")
    assert ds.rho.dims == ("rho__depth", "rho__tau")
    assert ds.depth.attrs["units"] == ds.rho__depth.attrs["units"] == "m"
    assert ds.rho__tau.attrs["units"] == "s"
    assert ds.rho__depth.attrs["control_axis"] == "depth"
    assert space.pack(ds) == taps
    vp = ds.vp.isel(tau=[2, 0, 1], depth=slice(None, None, -1)).T
    vp = vp.assign_coords(
        depth=("depth", (vp.depth.values / 1000).astype("f4"), {"units": "km"}),
        tau=("tau", vp.tau.values * 1000, {"units": "ms"}),
    )
    assert space.pack({"vp": vp, "rho": ds.rho.T}) == taps
    assert space.pack({"vp": xr.DataArray(ds.vp.values), "rho": ds.rho}) == taps
    scaled = vp.copy(data=vp.values / 1000).assign_attrs(units="km/s")
    np.testing.assert_allclose(space.pack({"vp": scaled})["vp"], taps["vp"])
    with pytest.raises(ValueError, match="tau"):
        space.pack({"vp": vp.assign_coords(tau=[10, -10, 2])})


def test_pack_uses_physical_offset_rows_and_separates_tables(setup):
    _, problem, _ = setup
    space = ExtensionSpace(
        problem.full_space,
        [
            HalfOffsets("vp", [[0, 0], [25, 0], [25, 10]], units="m"),
            HalfOffsets("rho", [[0, 0], [75, 0], [75, 10]], units="m"),
        ],
    )
    taps = space.random(seed=7)
    ds = taps.to_xarray()
    assert ds.rho.dims == ("rho__depth", "rho__offset")
    assert ds.rho__half_offset_x.attrs["units"] == "m"
    assert space.pack(ds) == taps
    vp = ds.vp.isel(offset=[2, 0, 1]).assign_coords(
        offset=[0, 1, 2], half_offset_x=("offset", [0.025, 0, 0.025], {"units": "km"})
    )
    assert space.pack({"vp": vp.T, "rho": ds.rho}) == taps
    with pytest.raises(ValueError, match="half offsets"):
        space.pack({"vp": vp.assign_coords(half_offset_z=("offset", [20, 0, 0]))})


def test_shared_fit_reads_one_immutable_vector(setup, fake, monkeypatch):
    _, problem, _ = setup
    lin = problem.extend(_extension(frequency_coupling="shared")).linearize()
    monkeypatch.setattr(lin.view, "_run_job", lambda job: None)
    lin._solution_job = lin._solve()
    lin._solve_reports = [object(), object()]
    fingerprint, baseline = lin.extension_fingerprints[0]
    expected = lin.extension_space.random(seed=4)
    reads = []

    def read(path):
        reads.append(path)
        return expected.to_file(fingerprint=fingerprint, baseline=baseline)

    monkeypatch.setattr(ExtensionVectorFile, "read", read)
    first, second = lin.taps
    assert first == expected and first is second
    assert not first.values.flags.writeable
    assert first.copy().values.flags.writeable
    assert len(lin.solutions) == 2
    assert reads == [lin._solution_job.extension_solution_file(1)]
