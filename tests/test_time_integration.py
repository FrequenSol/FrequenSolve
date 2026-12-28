"""Time scheme selection and harmonic-dispersion-controlled fixed steps."""

import cmath
import json
import math
from pathlib import Path

import numpy as np
import pint
import pytest

import frequensolve as fs

_TIME_CONTRACTS = Path(__file__).parent / "contracts/sauce-time-domain-1/contracts"


@pytest.mark.parametrize("strategy", ["local_explicit", "local_implicit"])
def test_explicit_generalized_alpha_regional_roundtrip(strategy):
    step = fs.TimeIntegration.explicit(
        0,
        1,
        scheme="explicit_generalized_alpha",
        rho_b=0.25,
        regional=fs.RegionalTimeStepping(strategy),
    )
    assert step.order == 2
    assert step.to_fs()["explicit_generalized_alpha"] == {"rho_b": 0.25}
    assert fs.TimeIntegration.from_fs(step.to_fs()) == step
    assert step.with_dt(0.005).rho_b == 0.25
    assert step.replace(scheme="central_difference").rho_b is None
    with pytest.raises(ValueError, match="rho_b must be in"):
        step.replace(rho_b=1.01)


@pytest.mark.parametrize(
    "options,scheme,order",
    [
        ({}, "radau", 3),
        ({"order": 2}, "newmark", 2),
        ({"order": 4}, "radau", 3),
        ({"order": 3}, "radau", 3),
        ({"scheme": "radau"}, "radau", 3),
        ({"scheme": "radau", "order": 4}, "radau", 3),
        ({"scheme": "gauss"}, "gauss", 4),
        ({"scheme": "newmark"}, "newmark", 2),
        ({"scheme": "gauss", "order": 4}, "gauss", 4),
        ({"scheme": "newmark", "beta": 0.3}, "newmark", 2),
        ({"scheme": "newmark", "beta": 0.4, "gamma": 0.6}, "newmark", 1),
    ],
)
def test_scheme_defaults_and_legacy_roundtrip(options, scheme, order):
    time = fs.TimeIntegration(0, 1, 0.1, **options)
    assert (time.scheme, time.order, time.steps) == (scheme, order, 10)
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    assert ("newmark" in time.to_fs()) == (scheme == "newmark")
    assert time.estimated_window_error is None


def test_omitted_method_uses_radau_and_preserves_newmark_coefficients():
    payload = {"start": 0, "end": 1, "time_step": 0.1}
    assert fs.TimeIntegration.from_fs(payload).method_name == "radau3"
    newmark = fs.TimeIntegration.from_fs(payload | {"newmark": {"beta": 0.3}})
    assert (newmark.scheme, newmark.beta, newmark.gamma) == ("newmark", 0.3, 0.5)


def test_custom_newmark_replacement_and_roundtrip():
    time = fs.TimeIntegration(0, 1, 0.1, scheme="newmark", beta=0.4, gamma=0.6)
    assert time.with_dt(0.05).to_fs()["newmark"] == {"beta": 0.4, "gamma": 0.6}
    assert time.order == 1 and time.replace(gamma=0.5).order == 2
    assert time.replace(scheme="gauss").beta is None
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time


@pytest.mark.parametrize(
    "options",
    [
        {"order": 9},
        {"scheme": "radau", "order": 6},
        {"scheme": "gauss", "order": 5},
        {"order": 4.0},
        {"order": True},
        {"scheme": "unknown"},
        {"scheme": "newmark", "order": 4},
        {"scheme": "gauss", "order": 2},
        {"method": "gauss"},
        {"scheme": "gauss", "beta": 0.3},
        {"scheme": "radau", "gamma": 0.5},
        {"scheme": "newmark", "beta": 0.1},
        {"scheme": "newmark", "gamma": 0.4},
    ],
)
def test_invalid_scheme(options):
    with pytest.raises((ValueError, TypeError)):
        fs.TimeIntegration(0, 1, 0.1, **options)


def harmonic_lag(x, scheme):
    z = 1j * x
    if scheme == "newmark":
        amplification = (1 + z / 2) / (1 - z / 2)
    elif scheme == "radau":
        # Independent full tableau solve; no reduced propagator coefficients.
        tableau = np.array([[5 / 12, -1 / 12], [3 / 4, 1 / 4]])
        stages = np.linalg.solve(np.eye(2) - z * tableau, np.ones(2))
        amplification = 1 + z * np.dot([3 / 4, 1 / 4], stages)
    else:
        amplification = (1 + z / 2 + z * z / 12) / (1 - z / 2 + z * z / 12)
    return 1 - cmath.phase(amplification) / x


@pytest.mark.parametrize("scheme", ["newmark", "radau", "gauss"])
@pytest.mark.parametrize(
    "mode,target", [("period_error", 0.001), ("window_error", 0.05)]
)
def test_selected_dt_meets_phase_bound_with_fewest_steps(scheme, mode, target):
    time = fs.TimeIntegration(-1, 4, scheme=scheme, f_max=4, **{mode: target})
    phase = 2 * math.pi * 4 * 5
    bound = target if mode == "period_error" else target / phase
    actual = harmonic_lag(phase / time.steps, scheme)
    assert actual <= bound
    assert harmonic_lag(phase / (time.steps - 1), scheme) > bound
    assert time.estimated_period_error == pytest.approx(actual, abs=1e-15)
    assert time.estimated_window_error == pytest.approx(actual * phase, abs=1e-13)
    assert time.times[0] == -1 and time.times[-1] == 4
    assert (
        fs.TimeIntegration.from_fs(time.to_fs(), selection=time.selection_payload())
        == time
    )


@pytest.mark.parametrize(
    "scheme,denominator,power",
    [("newmark", 12, 2), ("radau", 270, 4), ("gauss", 720, 4)],
)
def test_small_step_phase_estimates_do_not_cancel(scheme, denominator, power):
    time = fs.TimeIntegration(0, 1, 1e-5, scheme=scheme, f_max=1)
    expected = (2 * math.pi * time.dt) ** power / denominator
    assert time.estimated_period_error == pytest.approx(expected, rel=1e-8, abs=0)


@pytest.mark.parametrize("scheme", ["newmark", "radau", "gauss"])
def test_period_target_independent_of_window_but_window_target_is_not(scheme):
    short = fs.TimeIntegration(0, 1, scheme=scheme, f_max=4, period_error=0.001)
    long = fs.TimeIntegration(0, 10, scheme=scheme, f_max=4, period_error=0.001)
    assert long.dt == pytest.approx(short.dt, rel=0.03)
    short = fs.TimeIntegration(0, 1, scheme=scheme, f_max=4, window_error=0.05)
    long = fs.TimeIntegration(0, 10, scheme=scheme, f_max=4, window_error=0.05)
    assert long.dt < short.dt


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"dt": 0.1, "period_error": 0.01},
        {"period_error": 0.01, "window_error": 0.1},
        {"period_error": 0},
        {"period_error": -0.1},
        {"period_error": 1},
        {"period_error": float("nan")},
        {"period_error": True},
        {"window_error": 0},
        {"window_error": float("inf")},
        {"window_error": True},
        {"window_error": 1e-100},
        {"window_error": 0.1, "f_max": None},
        {"period_error": 0.1, "f_max": 0},
        {"period_error": 0.1, "f_max": float("inf")},
        {"period_error": 0.1, "scheme": "newmark", "beta": 0.3},
        {"window_error": 0.1, "scheme": "newmark", "beta": 0.4, "gamma": 0.6},
    ],
)
def test_invalid_timestep_selection(options):
    with pytest.raises((ValueError, TypeError)):
        fs.TimeIntegration(0, 1, **({"f_max": 4} | options))


@pytest.mark.parametrize(
    "quantity",
    [
        fs.Q_(3, "degree"),
        fs.Q_(math.pi / 60, "radian"),
        pint.UnitRegistry().Quantity(3, "degrees"),
    ],
)
def test_window_error_accepts_pint_angles(quantity):
    time = fs.TimeIntegration(0, 5, order=4, f_max=4, window_error=quantity)
    plain = fs.TimeIntegration(0, 5, order=4, f_max=4, window_error=math.pi / 60)
    assert time.dt == plain.dt
    assert time.window_error == pytest.approx(math.pi / 60)
    assert time.estimated_window_error <= math.pi / 60
    assert isinstance(time.selection_payload()["window_error"], float)
    assert (
        fs.TimeIntegration.from_fs(time.to_fs(), selection=time.selection_payload())
        == time
    )


@pytest.mark.parametrize(
    "quantity",
    [
        fs.Q_(3, "seconds"),
        fs.Q_(1, "steradian"),
        fs.Q_(1, "dimensionless"),
        fs.Q_([1, 2], "degrees"),
        fs.Q_(-1, "radian"),
        fs.Q_(np.nan, "degree"),
    ],
)
def test_window_error_rejects_invalid_quantities(quantity):
    with pytest.raises(ValueError):
        fs.TimeIntegration(0, 1, order=4, f_max=4, window_error=quantity)


def test_selection_must_match_saved_dt():
    time = fs.TimeIntegration(0, 5, order=4, f_max=4, window_error=0.05)
    payload = time.to_fs() | {"time_step": time.dt / 2}
    with pytest.raises(ValueError, match="time_selection differs"):
        fs.TimeIntegration.from_fs(payload, selection=time.selection_payload())


def test_loose_error_target_does_not_alias():
    time = fs.TimeIntegration(0, 5, order=4, f_max=4, period_error=0.9)
    assert time.steps >= 40
    assert time.estimated_period_error is not None


@pytest.mark.parametrize("theta", [0, 1e-6, 0.01, 0.1, 0.8, 2.9])
def test_phase_fitted_propagator(theta):
    time = fs.TimeIntegration(
        0,
        1,
        0.1,
        scheme="gauss",
        f_0=theta / (2 * math.pi * 0.1),
        f_max=theta / (2 * math.pi * 0.1) if theta else 1,
    )
    assert (
        fs.TimeIntegration.from_fs(time.to_fs(), selection=time.selection_payload())
        == time
    )
    assert time.f_0 == theta / (2 * math.pi * 0.1)
    assert 1 / 12 <= time.b < 1 / math.pi**2
    if theta:
        z = 1j * theta
        propagator = (1 + z / 2 + time.b * z * z) / (1 - z / 2 + time.b * z * z)
        assert abs(propagator - cmath.exp(z)) < 2e-15
        assert abs(time.estimated_period_error) < 3e-15
    else:
        assert time.b == 1 / 12
        assert "gauss" not in time.to_fs()


@pytest.mark.parametrize("frequency", [-0.1, float("nan"), float("inf"), True])
def test_invalid_phase_fitting_frequency(frequency):
    with pytest.raises(ValueError):
        fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=frequency)


def test_phase_fitting_requires_explicit_dt_and_collocation():
    with pytest.raises(ValueError, match="explicit dt"):
        fs.TimeIntegration(0, 1, scheme="gauss", f_0=0.5, f_max=2, period_error=0.001)
    with pytest.raises(ValueError, match="Gauss or Radau"):
        fs.TimeIntegration(0, 1, 0.1, order=2, f_0=0.5)


def test_default_solver_tolerance_is_resolved_by_backend():
    solver = fs.SolverConfig()
    assert solver.tolerance is None
    assert "tolerance" not in solver.to_fs()
    solver.tolerance = 3e-4
    assert solver.to_fs()["tolerance"] == 3e-4


def test_unit_aware_time_source_and_schedule():
    other = pint.UnitRegistry()
    time = fs.TimeIntegration(
        0 * other.ms, 1000 * other.ms, 10 * other.ms, f_max=0.02 * other.kHz
    )
    assert (time.start, time.end, time.dt, time.f_max, time.steps) == (
        0,
        1,
        0.01,
        20,
        100,
    )
    assert (
        fs.TimeIntegration.from_fs(time.to_fs(), selection=time.selection_payload())
        == time
    )
    source = fs.TimeFunction.ricker(0.01 * other.kHz, delay=300 * other.ms)
    assert source.to_fs()["frequency"] == 10
    assert source.to_fs()["delay"] == 0.3
    assert source == fs.TimeFunction.ricker(10, delay=0.3)
    np.testing.assert_allclose(
        source.evaluate(np.array([200, 300]) * other.ms), source.evaluate([0.2, 0.3])
    )
    schedule = fs.TimeOutput(interval=100 * other.ms)
    np.testing.assert_array_equal(schedule.steps(time), np.arange(0, 101, 10))
    assert fs.TimeOutput(times=other.Quantity([100, 200], "ms")).times == (0.1, 0.2)
    assert fs.TimeFunction.gaussian(10 * other.ms, delay=100 * other.ms).width == 0.01
    with pytest.raises(ValueError, match="compatible"):
        fs.TimeIntegration(0, 1, other.Quantity(1, "m"))
    with pytest.raises(ValueError, match="compatible"):
        fs.TimeFunction.ricker(other.Quantity(1, "s"), delay=0)
    with pytest.raises(ValueError, match="delay must have units compatible with s"):
        fs.TimeFunction.ricker(10, delay=1 * other.m)


def test_time_replacement_preserves_scheme_and_resolves_selection():
    time = fs.TimeIntegration(0, 1, 0.1, order=4, f_max=4)
    refined = time.with_dt(fs.Q_(50, "ms"))
    assert refined.dt == 0.05 and refined.steps == 20 and refined.scheme == "radau"
    assert time.dt == 0.1
    automatic = time.replace(window_error=0.01)
    assert automatic.window_error == 0.01 and automatic.estimated_window_error <= 0.01
    explicit = automatic.with_dt(0.01)
    assert explicit.window_error is None and explicit.period_error is None
    assert explicit.dt == 0.01
    assert automatic.replace(end=2).estimated_window_error <= 0.01
    assert time.replace(scheme="newmark").scheme == "newmark"
    fitted = fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=2.0)
    assert fitted.with_dt(0.05).f_0 == 2.0
    assert fitted.with_dt(0.05).theta_0 == pytest.approx(fitted.theta_0 / 2)
    assert fitted.with_dt(0.05).b != fitted.b
    bounded = time.with_dt(0.3)
    assert bounded.dt == 0.3 and bounded.steps == 3
    assert bounded.actual_end == pytest.approx(0.9)


def test_fitted_frequency_units_and_nyquist_limit():
    time = fs.TimeIntegration(
        0, 2, dt=fs.Q_(4, "ms"), scheme="gauss", f_0=fs.Q_(0.04, "kHz")
    )
    assert time.f_0 == 40
    assert time.theta_0 == pytest.approx(2 * math.pi * 40 * 0.004)
    assert time.to_fs()["gauss"] == {"f_0": 40.0}
    with pytest.raises(ValueError, match="below Nyquist"):
        fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=5)
    with pytest.raises(ValueError):
        fs.TimeIntegration(0, 1, 0.1, scheme="gauss", f_0=fs.Q_(1, "s"))


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("mode", ["period_error", "window_error"])
def test_radau_default_phase_selection_and_replacement_roundtrip(order, mode):
    time = fs.TimeIntegration(0, 4, order=order, f_max=32, **{mode: 0.01})
    assert time.method_name == "radau3" and time.order == 3
    assert time.to_fs()["method"] == "radau3"
    assert getattr(time, "estimated_" + mode) <= 0.01
    assert (
        fs.TimeIntegration.from_fs(time.to_fs(), selection=time.selection_payload())
        == time
    )
    assert time.with_dt(time.dt / 2).method_name == "radau3"


def test_radau_explicit_step_replacement_and_phase_estimate():
    time = fs.TimeIntegration(0, 1, 0.01, scheme="radau", f_max=8)
    assert time.to_fs()["method"] == "radau3"
    assert time.b is None and time.theta_0 == 0
    assert time.estimated_period_error == pytest.approx(
        harmonic_lag(2 * math.pi * 8 * 0.01, "radau"), abs=1e-15
    )
    assert time.estimated_window_error == pytest.approx(
        time.estimated_period_error * 2 * math.pi * 8
    )
    assert time.with_dt(0.005).method_name == "radau3"
    assert time.replace(f_0=0.0) == time
    for field in ("gauss", "newmark"):
        with pytest.raises(ValueError, match="coefficients"):
            fs.TimeIntegration.from_fs({**time.to_fs(), field: {}})


@pytest.mark.parametrize("order", [3, 4])
def test_radau_defaults_support_fitting(order):
    time = fs.TimeIntegration(0, 1, 0.01, order=order, f_0=1.0)
    assert time.method_name == "radau3" and time.to_fs()["f_0"] == 1.0


@pytest.mark.parametrize("x", [0.001, 0.01, 0.099, 0.1, 0.5, 1.0, 2.0, math.pi])
def test_radau_phase_model_matches_full_tableau(x):
    time = fs.TimeIntegration(
        0, 1, 0.01, scheme="radau", f_max=x / (2 * math.pi * 0.01)
    )
    assert time.estimated_period_error == pytest.approx(
        harmonic_lag(x, "radau"), abs=6e-16
    )


@pytest.mark.parametrize("order", [2, 4, 6, 12])
def test_wavefield_adaptation_roundtrip_and_replacement(order):
    adapt = fs.WavefieldAdaptivity(interval=8, background_order=2, wave_order=order)
    time = fs.TimeIntegration(start=0, end=1, dt=0.01, adapt=adapt)
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    assert time.replace(end=2).adapt == adapt
    assert "adapt" not in fs.TimeIntegration(start=0, end=1, dt=0.01).to_fs()
    with pytest.raises(ValueError, match="Gauss or Radau"):
        fs.TimeIntegration(start=0, end=1, dt=0.01, scheme="newmark", adapt=adapt)


@pytest.mark.parametrize(
    "options",
    [
        {"interval": 0},
        {"interval": True},
        {"interval": 1.2},
        {"relative_threshold": 0},
        {"relative_threshold": float("nan")},
        {"relative_threshold": 1},
        {"background_order": 0},
        {"background_order": 4, "wave_order": 2},
        {"indicator": "integral"},
    ],
)
def test_wavefield_adaptation_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        fs.WavefieldAdaptivity(**options)


def test_wavefield_padding_defaults_to_one_remesh_interval():
    assert fs.WavefieldAdaptivity().to_fs()["buffer_factor"] == 1.0
    assert fs.WavefieldAdaptivity.from_fs({}).buffer_factor == 1.0


@pytest.mark.parametrize("factor", [0.5, 1.1, 1.5])
def test_wavefield_padding_controls(factor):
    adapt = fs.WavefieldAdaptivity(buffer_factor=factor, buffer_periods=0)
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    for values in (
        {"buffer_factor": 0},
        {"buffer_factor": -0.5},
        {"buffer_periods": -1},
        {"buffer_factor": float("inf")},
    ):
        with pytest.raises(ValueError):
            fs.WavefieldAdaptivity(**values)


@pytest.mark.parametrize("indicator", ["value", "rate"])
def test_wavefield_bands_roundtrip_and_schema(indicator):
    import jsonschema

    bands = (fs.WavefieldBand(0.001, 4, 2 / 3), fs.WavefieldBand(0.01, 6))
    adapt = fs.WavefieldAdaptivity(
        background_order=2,
        bands=bands,
        indicator=indicator,
        buffer_factor=0.5,
        backward_factor=0.5,
        speed_bound="global",
    )
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    time = fs.TimeIntegration(0, 1, 0.01, adapt=adapt)
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    schema = json.loads(
        (_TIME_CONTRACTS / "inputs/fs-time-domain-1/schema.json").read_text()
    )
    jsonschema.Draft202012Validator(schema["properties"]["adapt"]).validate(
        adapt.to_fs()
    )
    assert "bands" not in fs.WavefieldAdaptivity().to_fs()


def test_wavefield_checkpoint_schema_guard():
    import jsonschema
    from referencing import Registry, Resource

    schema = json.loads(
        (_TIME_CONTRACTS / "inputs/fs-time-domain-1/schema.json").read_text()
    )
    common = json.loads(
        (_TIME_CONTRACTS / "fragments/fs-common-defs.schema.json").read_text()
    )
    registry = Registry().with_resource(common["$id"], Resource.from_contents(common))
    validator = jsonschema.Draft202012Validator(schema, registry=registry)
    payload = dict(start=0, end=1, time_step=0.01, adapt={}, checkpoint=dict(stride=1))
    assert list(validator.iter_errors(payload))
    payload["adapt"]["enabled"] = False
    validator.validate(payload)
    payload["adapt"]["enabled"] = True
    payload["checkpoint"]["stride"] = 0
    validator.validate(payload)
    payload["restart"] = dict(path="checkpoint")
    assert list(validator.iter_errors(payload))


@pytest.mark.parametrize(
    "bands",
    [
        (),
        (fs.WavefieldBand(0.01, 1),),
        (fs.WavefieldBand(0.01, 4), fs.WavefieldBand(0.001, 6)),
        (fs.WavefieldBand(0.01, 4), fs.WavefieldBand(0.01, 6)),
        (fs.WavefieldBand(0.001, 6), fs.WavefieldBand(0.01, 4)),
        (fs.WavefieldBand(0.001, 4), fs.WavefieldBand(0.01, 6, 0.5)),
    ],
)
def test_wavefield_bands_reject_invalid_sequence(bands):
    with pytest.raises(ValueError):
        fs.WavefieldAdaptivity(bands=bands)


@pytest.mark.parametrize(
    "values",
    [
        dict(relative_threshold=0, order=4),
        dict(relative_threshold=1, order=4),
        dict(relative_threshold=float("nan"), order=4),
        dict(relative_threshold=0.001, order=True),
        dict(relative_threshold=0.001, order=4, epw_scale=0),
        dict(relative_threshold=0.001, order=4, epw_scale=1.1),
        dict(relative_threshold=0.001, order=4, epw_scale=float("inf")),
    ],
)
def test_wavefield_band_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        fs.WavefieldBand(**values)


def test_wavefield_neighbor_order_grading_roundtrip():
    adapt = fs.WavefieldAdaptivity(background_order=1, wave_order=8, max_order_jump=2)
    assert adapt.to_fs()["max_order_jump"] == 2
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    assert "max_order_jump" not in fs.WavefieldAdaptivity().to_fs()


@pytest.mark.parametrize("jump", [0, -1, 1.5, True])
def test_wavefield_neighbor_order_grading_rejects_invalid_jump(jump):
    with pytest.raises((ValueError, TypeError)):
        fs.WavefieldAdaptivity(max_order_jump=jump)


@pytest.mark.parametrize("reference", ["auto", "instantaneous"])
def test_wavefield_activity_reference_roundtrip(reference):
    adapt = fs.WavefieldAdaptivity(reference=reference)
    assert adapt.to_fs()["reference"] == reference
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    assert fs.WavefieldAdaptivity.from_fs({}).reference == "auto"
    with pytest.raises(ValueError, match="adapt.reference"):
        fs.WavefieldAdaptivity(reference="unknown")


@pytest.mark.parametrize("enabled", [True, False])
def test_wavefield_zero_inactive_is_explicit_and_roundtrips(enabled):
    adapt = fs.WavefieldAdaptivity(
        zero_inactive=enabled, buffer_factor=1.0, buffer_periods=0
    )
    assert adapt.to_fs()["zero_inactive"] is enabled
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    assert fs.WavefieldAdaptivity().to_fs()["zero_inactive"] is True
    assert fs.WavefieldAdaptivity.from_fs({}).zero_inactive is True
    for value in (1, "true", None):
        with pytest.raises(TypeError, match="zero_inactive"):
            fs.WavefieldAdaptivity(zero_inactive=value)


HIGHER_ORDERS = [("radau", 5), ("gauss", 6), ("radau", 7), ("gauss", 8)]


@pytest.mark.parametrize("scheme,order", HIGHER_ORDERS)
@pytest.mark.parametrize("target", ["period_error", "window_error"])
def test_higher_order_time_roundtrip_and_phase_selection(scheme, order, target):
    explicit = fs.TimeIntegration(0, 1, 0.1, scheme=scheme, order=order, f_max=2)
    assert explicit.to_fs()["method"] == f"{scheme}{order}"
    assert (
        fs.TimeIntegration.from_fs(
            explicit.to_fs(), selection=explicit.selection_payload()
        )
        == explicit
    )
    assert fs.TimeIntegration(0, 1, 0.1, order=order, f_max=2) == explicit
    automatic = fs.TimeIntegration(
        0, 1, scheme=scheme, order=order, f_max=8, **{target: 1e-6}
    )
    assert 0 < getattr(automatic, "estimated_" + target) <= 1e-6
    coarser = automatic.with_dt(1 / (automatic.steps - 1))
    assert getattr(coarser, "estimated_" + target) > 1e-6
    assert (
        fs.TimeIntegration.from_fs(
            automatic.to_fs(), selection=automatic.selection_payload()
        )
        == automatic
    )
    assert automatic.with_dt(0.01).method_name == explicit.method_name


@pytest.mark.parametrize("scheme,order", HIGHER_ORDERS)
@pytest.mark.parametrize("x", [0.001, 0.4, 0.5, 1.0, 2.8, math.pi])
def test_higher_order_phase_matches_independent_pade(scheme, order, x):
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        m, n = order // 2, (order + 1) // 2
        coefficients = [mp.mpf(1) / mp.factorial(k) for k in range(order + 1)]
        numerator, denominator = mp.pade(coefficients, m, n)
        z = mp.j * mp.mpf(x)
        response = mp.polyval(numerator[::-1], z) / mp.polyval(denominator[::-1], z)
        expected = float(1 - mp.arg(response) / mp.mpf(x))
    time = fs.TimeIntegration(0, 1, 1, scheme=scheme, order=order, f_max=x / math.tau)
    assert time.estimated_period_error == pytest.approx(
        expected, rel=2e-7, abs=0 if x < 0.5 else 5e-16
    )


@pytest.mark.parametrize("scheme,order", [("gauss", 4), ("radau", 3), *HIGHER_ORDERS])
def test_band_fit_versus_independent_rational_response(scheme, order):
    import mpmath as mp

    band = fs.TimeIntegration(
        0,
        2,
        0.005,
        scheme=scheme,
        order=order,
        fit_band=(fs.Q_(0.01, "kHz"), 40),
        f_max=40,
    )
    point = band.replace(f_0=40)
    assert point.fit_band is None and abs(point.estimated_period_error) < 1e-14
    assert (
        fs.TimeIntegration.from_fs(band.to_fs(), selection=band.selection_payload())
        == band
    )
    assert band.with_dt(0.0025).fit_band == (10, 40)
    assert band.with_dt(0.0025).estimated_band_error < band.estimated_band_error
    assert point.replace(fit_band=(10, 40)) == band
    assert band.replace(order=7).fit_band == (10, 40)
    assert point.replace(order=6).f_0 == 40
    # Independent direct Padé evaluation on a grid that the fit never samples.
    stages = (order + 1) // 2

    def polynomials(m, n):
        numerator, denominator = mp.pade(
            [1 / mp.factorial(k) for k in range(m + n + 1)], m, n
        )
        return tuple(
            np.polynomial.Polynomial([float(c) for c in terms])
            for terms in (numerator, denominator)
        )

    p, q = polynomials(order - stages, stages)
    p0, q0 = polynomials(stages - 1, stages - 1)
    x = math.tau * band.dt * np.linspace(10, 40, 8193)
    z = 1j * x

    def error(d):
        response = (p(z) + d * (p(z) - p0(z))) / (q(z) + d * (q(z) - q0(z)))
        return np.max(np.abs(np.angle(response * np.exp(-z)))) * band.steps

    delta = band._phase_fit[0]
    assert error(delta) == pytest.approx(band.estimated_band_error, rel=5e-7, abs=1e-11)
    assert error(delta) < error(0) * 0.2
    assert error(delta) < min(error(delta * 0.99), error(delta * 1.01))
    assert band.estimated_period_error != 0
    assert band.replace(fit_band=(40, 40)).estimated_period_error == pytest.approx(
        point.estimated_period_error, abs=1e-14
    )


@pytest.mark.parametrize(
    "options",
    [
        {"fit_band": (20, 10)},
        {"fit_band": (-1, 20)},
        {"fit_band": (0, 0)},
        {"fit_band": (0, 50)},
        {"fit_band": (1,)},
        {"fit_band": (1, float("nan"))},
        {"fit_band": (1, 10), "f_0": 5},
        {"scheme": "newmark", "fit_band": (1, 10)},
    ],
)
def test_invalid_phase_band(options):
    with pytest.raises((ValueError, TypeError)):
        fs.TimeIntegration(0, 1, 0.01, **options)


def test_radau3_near_nyquist_reports_residual_phase_lag():
    # This tone has no phase-matching root in the stable fitted family.
    standard = fs.TimeIntegration(0, 1, dt=0.01, order=3, f_max=49)
    tone = standard.replace(f_0=49)
    band = standard.replace(fit_band=(49, 49))
    assert 0 < tone.estimated_window_error < standard.estimated_window_error
    assert band.estimated_band_error == pytest.approx(tone.estimated_window_error)


def test_single_step_with_negative_quiet_start_roundtrips():
    """Subtraction at a negative start can put an integral step just below one."""
    time = fs.TimeIntegration(start=-0.00625, end=-0.005625, dt=0.000625)
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    assert round((time.end - time.start) / time.dt) == 1


@pytest.mark.parametrize("factor", [0.25, 0.5, 1.0])
def test_directional_padding_roundtrip(factor):
    adapt = fs.WavefieldAdaptivity(backward_factor=factor)
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    if factor == 1:
        assert "backward_factor" not in adapt.to_fs()


@pytest.mark.parametrize("factor", [0, -0.5, 1.01, float("inf"), float("nan")])
def test_directional_padding_rejects_invalid_factor(factor):
    with pytest.raises((ValueError, TypeError)):
        fs.WavefieldAdaptivity(backward_factor=factor)


@pytest.mark.parametrize("bound", ["support", "global"])
def test_wavefield_speed_bound_roundtrip(bound):
    adapt = fs.WavefieldAdaptivity(speed_bound=bound)
    assert fs.WavefieldAdaptivity.from_fs(adapt.to_fs()) == adapt
    if bound == "support":
        assert "speed_bound" not in adapt.to_fs()


@pytest.mark.parametrize("bound", ["local", "", None, 1])
def test_wavefield_speed_bound_rejects_invalid_value(bound):
    with pytest.raises(ValueError, match="speed_bound"):
        fs.WavefieldAdaptivity(speed_bound=bound)


@pytest.mark.parametrize("partition", ["total", "levels"])
def test_regional_time_roundtrip(partition):
    regional = fs.RegionalTimeStepping(
        "local_explicit",
        max_levels=4,
        rebalance=False,
        write_mesh=True,
        partition=partition,
    )
    time = fs.TimeIntegration.explicit(0, 1, regional=regional)
    payload = time.to_fs()
    assert payload["regional"].get("partition") == (
        "levels" if partition == "levels" else None
    )
    assert fs.TimeIntegration.from_fs(payload) == time
    assert time.with_dt(0.01).regional == regional
    with pytest.raises(ValueError, match="central_difference"):
        fs.TimeIntegration.explicit(0, 1, scheme="rk4", regional=regional)


def test_regional_time_omits_unspecified_explicit_depth():
    regional = fs.RegionalTimeStepping("local_explicit")
    payload = regional.to_fs()
    assert "max_levels" not in payload
    assert fs.RegionalTimeStepping.from_fs(payload) == regional
    assert fs.RegionalTimeStepping("local_implicit").to_fs()["max_levels"] == 3


@pytest.mark.parametrize("regional", [None, fs.RegionalTimeStepping("local_explicit")])
def test_explicit_max_dt(regional):
    time = fs.TimeIntegration.explicit(
        0, 1, regional=regional, max_dt=0.25 * fs.ureg.ms
    )
    assert time.dt is None
    assert time.max_dt == 0.00025
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    assert time.with_dt(0.00025).max_dt == time.max_dt
    assert "max_time_step" not in time.replace(max_dt=None).to_fs()
    with pytest.raises(ValueError, match="max_dt"):
        time.with_dt(0.0003)


@pytest.mark.parametrize("limit", [0, -1, True, float("nan"), float("inf"), 1e-25])
def test_explicit_max_dt_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match="max_dt"):
        fs.TimeIntegration.explicit(0, 1, max_dt=limit)


def test_max_dt_limits_substeps_of_adaptive_regional_clock():
    time = fs.TimeIntegration.explicit(
        0,
        1,
        dt=0.01,
        max_dt=0.001,
        adapt=fs.WavefieldAdaptivity(interval=10),
        regional=fs.RegionalTimeStepping("local_explicit"),
    )
    assert fs.TimeIntegration.from_fs(time.to_fs()) == time
    with pytest.raises(ValueError, match="max_dt"):
        time.replace(
            adapt=fs.WavefieldAdaptivity(interval=10, extra={"adjust_time_step": False})
        )
    with pytest.raises(ValueError, match="max_dt"):
        fs.TimeIntegration.implicit(0, 1, dt=0.01, max_dt=0.02)


@pytest.mark.parametrize("steps", [None, 0, 160.5, 320])
def test_regional_period_limit_roundtrip(steps):
    regional = fs.RegionalTimeStepping("local_explicit", steps_per_period=steps)
    time = fs.TimeIntegration.explicit(0, 1, regional=regional)
    payload = time.to_fs()
    if steps is None:
        assert "steps_per_period" not in payload["regional"]
    else:
        assert payload["regional"]["steps_per_period"] == steps
    assert fs.TimeIntegration.from_fs(payload) == time
    assert time.with_dt(0.001).regional == regional


@pytest.mark.parametrize("steps", [-1, True, float("nan"), float("inf"), "160"])
def test_regional_period_limit_rejects_invalid_values(steps):
    with pytest.raises(ValueError, match="steps_per_period"):
        fs.RegionalTimeStepping("local_explicit", steps_per_period=steps)


def test_regional_time_with_remesh_and_solver_options():
    options = {
        "adjust_time_step": True,
        "fixed_fraction": 1.01,
        "elastic_mode_marking": True,
    }
    adapt = fs.WavefieldAdaptivity(interval=100, extra=options)
    regional = fs.RegionalTimeStepping("local_explicit", max_levels=4)
    time = fs.TimeIntegration.explicit(0, 1, adapt=adapt, regional=regional)

    payload = time.to_fs()
    assert all(payload["adapt"][key] == value for key, value in options.items())
    assert fs.TimeIntegration.from_fs(payload) == time
    with pytest.raises(ValueError, match="central_difference"):
        fs.TimeIntegration.explicit(0, 1, scheme="rk4", adapt=adapt)
    with pytest.raises(ValueError, match="max_levels"):
        fs.RegionalTimeStepping("local_explicit", max_levels=13)
    with pytest.raises(ValueError, match="partition"):
        fs.RegionalTimeStepping("local_explicit", partition="unknown")


def test_regional_midpoint_cutoff_roundtrips():
    regional = fs.RegionalTimeStepping(
        "local_explicit", max_levels=9, implicit_above_level=3
    )
    time = fs.TimeIntegration.explicit(0, 1, regional=regional)
    payload = time.to_fs()
    assert payload["regional"]["implicit_above_level"] == 3
    assert fs.TimeIntegration.from_fs(payload).regional == regional
    with pytest.raises(ValueError, match="implicit_above_level"):
        fs.RegionalTimeStepping("local_explicit", implicit_above_level=3)


def test_elastic_mode_adaptivity_roundtrip_and_inheritance():
    modes = {
        "p": {"relative_threshold": 0.015, "elems_per_wave": 1.0},
        "s": {"strain_floor": 2e-5, "elems_per_wave": 0.75},
    }
    adapt = fs.WavefieldAdaptivity(
        elastic_modes=modes,
        relative_threshold=0.03,
        extra={"elastic_strain_floor": 1e-5},
    )
    time = fs.TimeIntegration.explicit(0, 2, dt=0.005, adapt=adapt)
    payload = time.to_fs()
    assert payload["adapt"]["elastic_modes"] == modes
    assert payload["adapt"]["relative_threshold"] == 0.03
    assert payload["adapt"]["elastic_strain_floor"] == 1e-5
    assert fs.TimeIntegration.from_fs(payload) == time
    assert "elastic_modes" not in fs.WavefieldAdaptivity().to_fs()
    with pytest.raises(ValueError, match="requires explicit integration"):
        fs.TimeIntegration(0, 2, 0.005, adapt=adapt)
    with pytest.raises(ValueError, match="enables elastic_mode_marking"):
        fs.WavefieldAdaptivity(
            elastic_modes=modes, extra={"elastic_mode_marking": False}
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        fs.WavefieldAdaptivity(elastic_modes=modes, bands=(fs.WavefieldBand(0.1, 4),))


@pytest.mark.parametrize(
    "modes",
    [
        {},
        {"pressure": {}},
        {"p": 0.5},
        {"s": {"epw": 1}},
        {"p": {"relative_threshold": 1}},
        {"s": {"relative_threshold": 0}},
        {"p": {"strain_floor": -1}},
        {"p": {"strain_floor": True}},
        {"s": {"elems_per_wave": 0}},
        {"s": {"elems_per_wave": float("inf")}},
    ],
)
def test_elastic_mode_adaptivity_rejects_invalid_settings(modes):
    with pytest.raises((TypeError, ValueError), match="adapt.elastic_modes"):
        fs.WavefieldAdaptivity(elastic_modes=modes)


@pytest.mark.parametrize("levels", [0, 3])
def test_local_implicit_strategy_roundtrips(levels):
    regional = fs.RegionalTimeStepping("local_implicit", max_levels=levels)
    time = fs.TimeIntegration.explicit(0, 1, regional=regional)
    payload = time.to_fs()
    assert payload["regional"]["strategy"] == "local_implicit"
    assert payload["regional"]["max_levels"] == levels
    assert "implicit_above_level" not in payload["regional"]
    assert fs.TimeIntegration.from_fs(payload).regional == regional


def test_local_implicit_strategy_rejects_legacy_fields():
    with pytest.raises(ValueError, match="implicit_above_level"):
        fs.RegionalTimeStepping("local_implicit", implicit_above_level=1)
    with pytest.raises(ValueError, match="implicit_buffer_layers"):
        fs.RegionalTimeStepping.from_fs(
            {"strategy": "local_implicit", "implicit_buffer_layers": 1}
        )


def test_amplification_describes_each_scheme_family():
    n = np.array([4.0, 10.0, 40.0])
    for scheme, order in (("gauss", 4), ("gauss", 6), ("newmark", 2)):
        step = fs.TimeIntegration.implicit(0, 1, 0.01, scheme=scheme, order=order)
        np.testing.assert_allclose(np.abs(step.amplification(n)), 1.0, atol=1e-12)
    radau = fs.TimeIntegration.implicit(0, 1, 0.01, scheme="radau", order=3)
    assert np.all(np.abs(radau.amplification(n)) < 1)
    damped = fs.TimeIntegration.implicit(
        0, 1, 0.01, scheme="generalized_alpha", rho_infinity=0.5
    )
    assert np.all(np.abs(damped.amplification(n)) < 1)
    central = fs.TimeIntegration.explicit(0, 1, 0.01, scheme="central_difference")
    lam = central.amplification([3.0, 4.0])
    assert np.isnan(lam[0]) and abs(abs(lam[1]) - 1) < 1e-12
    # The phase per period matches the period-error estimate at f_max.
    gauss = fs.TimeIntegration.implicit(0, 1, 0.01, scheme="gauss", f_max=20.0)
    steps = 1 / (20.0 * 0.01)
    phase = np.angle(gauss.amplification(steps)[0]) * steps / (2 * np.pi)
    assert 1 - phase == pytest.approx(gauss.estimated_period_error, rel=1e-9)


def test_period_error_estimates_and_selection_cover_explicit_and_generalized_alpha():
    central = fs.TimeIntegration.explicit(
        0, 1, 0.001, scheme="central_difference", f_max=20.0
    )
    assert central.estimated_period_error < 0  # a phase lead
    rk4 = fs.TimeIntegration.explicit(0, 1, 0.001, scheme="rk4", f_max=20.0)
    assert rk4.estimated_period_error > 0
    assert (
        fs.TimeIntegration.explicit(0, 1, scheme="rk4").estimated_period_error is None
    )
    alpha = fs.TimeIntegration.implicit(
        0, 2, scheme="generalized_alpha", f_max=12.0, period_error=1e-3
    )
    assert alpha.estimated_period_error <= 1e-3
    assert alpha.estimated_period_error == pytest.approx(1e-3, rel=0.01)
    assert alpha.steps * alpha.dt == pytest.approx(2.0)
