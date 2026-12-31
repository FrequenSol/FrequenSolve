"""Validated physical-time integration and source functions.

Times are seconds, frequencies are hertz, and source amplitudes multiply the
physical strengths in the simulation acquisition.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import KW_ONLY, InitVar, dataclass, field, replace
from fractions import Fraction
from functools import cache, cached_property
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, cast

import numpy as np

from frequensolve.seismic.spectra import (
    SAMPLED_END_TOLERANCE,
    SampledWavelet,
    _coordinates,
    _finite,
    _jet_order,
    _loud_ends,
)
from frequensolve.simulation._transient_compat import (
    _TIME_OUTPUT_ARGS,
    _deprecated_time_output_options,
    _LegacyTimeOutputAPI,
    _LegacyTimeOutputOptions,
)
from frequensolve.units import (
    UnitInputs,
    _known,
    _scalar_in_units,
    contract_quantity,
    contract_values,
    is_quantity,
)
from frequensolve.util.mixins import ExtraFieldsMixin

if TYPE_CHECKING:
    from pint import Quantity

__all__ = [
    "TimeIntegration",
    "RegionalTimeStepping",
    "WavefieldAdaptivity",
    "WavefieldBand",
    "TimeFunction",
    "CheckpointSchedule",
    "TimeOutput",
]

_TIME_CONTRACT_UNITS = {
    "start": "s",
    "end": "s",
    "time_step": "s",
    "max_time_step": "s",
    "f_0": "Hz",
    "fit_band": "Hz",
    "pml_frequency": "Hz",
}
"""Contract units of the fs-time-domain-1 keys the SDK writes."""

_TIME_FUNCTION_CONTRACT_UNITS = {
    "delay": "s",
    "frequency": "Hz",
    "width": "s",
    "dt": "s",
    "t0": "s",
}


def _number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _count(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _path(value: object, name: str) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty path")
    raw = str(value)
    if any(c in raw for c in ("\x00", "\n", "\r", "\\")) or ".." in Path(raw).parts:
        raise ValueError(f"{name} must be a portable path without parent traversal")
    return raw


def _fields(data: Mapping[str, Any], allowed: set[str], name: str) -> dict:
    if not isinstance(data, Mapping):
        raise TypeError(f"{name} must be a mapping")
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")
    return dict(data)


# Method identifiers stored in Sauce's version-2 checkpoint layout.
_CHECKPOINT_METHOD_IDS = {
    "newmark": 2,
    "gauss4": 3,
    "radau3": 4,
    "gauss8": 5,
    "radau7": 6,
    "radau5": 7,
    "gauss6": 8,
    "generalized_alpha": 9,
}
_EXPLICIT_SCHEMES = {
    "central_difference": 2,
    "central_difference4": 4,
    "explicit_generalized_alpha": 2,
    "rk4": 4,
    "imex4": 4,
}
_MAX_STEPS = 999_999_999_999
_GRID_RTOL = 64 * np.finfo(float).eps


def _time_grid_tolerance(offset: float, dt: float, origin: float = 0.0) -> float:
    """Float32 clock rounding in steps, bounded as in Sauce time_grid_tolerance."""
    scale = max(dt, abs(offset), abs(origin), abs(origin + offset))
    return min(0.01, float(np.finfo(np.float32).eps) * (scale / dt))


def _grid_integer(ratio: float) -> bool:
    return math.isfinite(ratio) and bool(
        abs(ratio - round(ratio)) <= _GRID_RTOL * max(1, abs(ratio))
    )


def _gauss_b(theta: float) -> float:
    """Stable quadratic coefficient of the symmetric rational propagator."""
    if theta < 0.1:
        x = theta * theta
        return 1 / 12 + x * (
            1 / 720 + x * (1 / 30240 + x * (1 / 1209600 + x / 47900160))
        )
    return (1 - theta / (2 * math.tan(theta / 2))) / theta**2


def _window_radians(value: Any) -> float:
    if not isinstance(value, Real) and is_quantity(value):
        # Pint treats angles as dimensionless; conversion alone would also
        # accept percentages or steradians. Require the supported angle units.
        if str(value.units) not in {"radian", "degree"}:
            raise ValueError("window_error requires radians or degrees")
        value = value.to("radian").magnitude
    return _number(value, "window_error")


# For each higher-order Padé propagator R, the first four coefficients of
# 1 - Im(log(R(i*x))) / x, starting at x**6 (three stages) or x**8 (four).
_LAG_SERIES = {
    "radau5": (1 / 42000, -1 / 1012500, 59 / 1980000000, -799 / 175500000000),
    "gauss6": (1 / 100800, -1 / 2592000, 1 / 190080000, -1 / 6739200000),
    "radau7": (
        1 / 11113200,
        -19 / 6655572000,
        187 / 4625017488000,
        151 / 1568948240160000,
    ),
    "gauss8": (1 / 25401600, -1 / 869299200, 1 / 71914752000, -1 / 8364238848000),
}


def _period_lag(x: float, scheme: str, b: float = 1 / 12) -> float:
    """Fractional harmonic phase lag, evaluated without small-step cancellation."""
    if scheme in _LAG_SERIES:
        if x < 0.5:
            y = x * x
            a0, a1, a2, a3 = _LAG_SERIES[scheme]
            stages = 3 if scheme in ("radau5", "gauss6") else 4
            return y**stages * (a0 + y * (a1 + y * (a2 + y * a3)))
        z = complex(0, x)
        if scheme == "radau5":
            numerator = 1 + z * (2 / 5 + z / 20)
            denominator = 1 + z * (-3 / 5 + z * (3 / 20 - z / 60))
        elif scheme == "gauss6":
            numerator = 1 + z * (1 / 2 + z * (1 / 10 + z / 120))
            denominator = numerator.conjugate()
        elif scheme == "radau7":
            numerator = 1 + z * (3 / 7 + z * (1 / 14 + z / 210))
            denominator = 1 + z * (-4 / 7 + z * (1 / 7 + z * (-2 / 105 + z / 840)))
        else:
            numerator = 1 + z * (1 / 2 + z * (3 / 28 + z * (1 / 84 + z / 1680)))
            denominator = numerator.conjugate()
        response = numerator / denominator
        return 1 - math.atan2(response.imag, response.real) / x
    if scheme == "radau3":
        # R(z)=(1+z/3)/(1-2*z/3+z*z/6); its phase is continuous below Nyquist.
        if x < 0.1:
            y = x * x
            return (
                y
                * y
                * (1 / 270 + y * (-1 / 6804 + y * (-1 / 17496 + y * 31 / 3464208)))
            )
        phase = math.atan(x / 3) + math.atan2(2 * x / 3, 1 - x * x / 6)
        return 1 - phase / x
    if x < 0.01:
        y = x * x
        if scheme == "newmark":
            return y * (1 / 12 - y * (1 / 80 - y * (1 / 448 - y / 2304)))
        if b == 1 / 12:
            return y * y * (1 / 720 - y / 12096)
        return y * (1 / 12 - b + y * (-b * b + b / 4 - 1 / 80))
    denominator = 1 if scheme == "newmark" else 1 - b * x * x
    return 1 - 2 * math.atan2(x / 2, denominator) / x


def _pade_exp(z: np.ndarray, m: int, n: int) -> np.ndarray:
    """The [m/n] Padé approximant of exp(z)."""

    def coefficient(j: int, k: int) -> float:
        return (
            math.factorial(m + n - j)
            * math.factorial(k)
            / (math.factorial(m + n) * math.factorial(j) * math.factorial(k - j))
        )

    numerator = sum(coefficient(j, m) * z**j for j in range(m + 1))
    denominator = sum(coefficient(j, n) * (-z) ** j for j in range(n + 1))
    return np.asarray(numerator / denominator)


def _newmark_root(
    w: np.ndarray, beta: float, gamma: float, alpha_m: float, explicit: bool = False
) -> np.ndarray:
    """Oscillating eigenvalue of a Newmark-family step on (u, dt*v, dt^2*a)."""
    roots = []
    for w2 in w**2:
        # (1 - alpha_m) a1 + alpha_m a0 = -w^2 u0 (explicit) or -w^2 u1 (implicit).
        if explicit:
            a1 = -np.array([w2, 0.0, alpha_m]) / (1 - alpha_m)
        else:
            a1 = -np.array([w2, w2, alpha_m + w2 * (0.5 - beta)]) / (
                1 - alpha_m + beta * w2
            )
        step = np.array(
            [[1.0, 1.0, 0.5 - beta], [0.0, 1.0, 1.0 - gamma], [0.0, 0.0, 0.0]]
        ) + np.outer([beta, gamma, 1.0], a1)
        eig = np.linalg.eigvals(step)
        roots.append(
            eig[np.argmax(eig.imag)] if np.abs(eig).max() <= 1 + 1e-9 else np.nan
        )
    return np.array(roots, dtype=complex)


def _central_root(a: np.ndarray) -> np.ndarray:
    """Root a + i*sqrt(1 - a^2) of a central-difference recurrence."""
    return np.where(
        np.abs(a) <= 1, a + 1j * np.sqrt(np.clip(1 - a**2, 0, None)), np.nan
    )


def _amplification(
    w: Any,
    scheme: str,
    *,
    b: float = 1 / 12,
    beta: float = 0.25,
    gamma: float = 0.5,
    rho_infinity: float = 0.8,
    rho_b: float = 0.5,
) -> np.ndarray:
    """Per-step amplification of u'' = -omega^2 u at w = omega*dt for a method name.

    Gauss and Radau IIA are the [s/s] and [s-1/s] Padé approximants of exp(z),
    the Newmark family is the oscillating eigenvalue of its 3 x 3 step matrix,
    and the explicit schemes are polynomials. NaN marks an unstable step.
    """
    w = np.atleast_1d(np.asarray(w, dtype=float))
    z = 1j * w
    if scheme == "gauss4":
        lam = (1 + z / 2 + b * z**2) / (1 - z / 2 + b * z**2)
    elif scheme[:5] in ("gauss", "radau"):
        stages = (int(scheme[5:]) + 1) // 2
        lam = (
            _pade_exp(z, stages, stages)
            if scheme.startswith("gauss")
            else _pade_exp(z, stages - 1, stages)
        )
    elif scheme == "newmark":
        lam = _newmark_root(w, beta, gamma, 0.0)
    elif scheme == "generalized_alpha":
        # Wood-Bossak-Zienkiewicz alpha_m with second-order beta and gamma.
        alpha_m = (rho_infinity - 1) / (rho_infinity + 1)
        lam = _newmark_root(w, 0.25 * (1 - alpha_m) ** 2, 0.5 - alpha_m, alpha_m)
    elif scheme == "central_difference":
        lam = _central_root(1 - w**2 / 2)
    elif scheme == "central_difference4":
        lam = _central_root(1 - w**2 / 2 + w**4 / 24)
    elif scheme == "explicit_generalized_alpha":
        # Hulbert-Chung explicit generalized-alpha.
        alpha_m = (2 * rho_b - 1) / (1 + rho_b)
        lam = _newmark_root(
            w,
            (5 - 3 * rho_b) / ((1 + rho_b) ** 2 * (2 - rho_b)),
            1.5 - alpha_m,
            alpha_m,
            explicit=True,
        )
    elif scheme in ("rk4", "imex4"):
        lam = sum(z**k / math.factorial(k) for k in range(5))
        if scheme == "imex4":
            # Explicit tableau of ARK4(3)6L[2]SA.
            lam = lam + z**5 / 135 + z**6 / 1250
    else:
        raise ValueError(f"No amplification factor for {scheme!r}")
    lam = np.asarray(lam, dtype=complex)
    return np.where(np.abs(lam) <= 1 + 1e-9, lam, np.nan)


def _amplification_lag(x: float, scheme: str, **coefficients: float) -> float:
    """Fractional phase lag 1 - arg(lambda)/x from the amplification factor."""
    lam = _amplification(x, scheme, **coefficients)[0]
    return math.nan if np.isnan(lam) else 1 - float(np.angle(lam)) / x


@dataclass(frozen=True)
class WavefieldBand:
    """Resolution above a fraction of the instantaneous field peak.

    ``epw_scale`` multiplies the configured elements per wavelength; values
    below one permit larger elements in weaker parts of the wavefield.
    """

    relative_threshold: float
    order: int
    epw_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < _number(self.relative_threshold, "band.relative_threshold") < 1:
            raise ValueError("band.relative_threshold must lie between zero and one")
        _count(self.order, "band.order", 1)
        if not 0 < _number(self.epw_scale, "band.epw_scale") <= 1:
            raise ValueError("band.epw_scale must lie in (0, 1]")

    def to_fs(self) -> dict:
        return dict(
            relative_threshold=float(self.relative_threshold),
            order=int(self.order),
            epw_scale=float(self.epw_scale),
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> WavefieldBand:
        return cls(
            **_fields(data, {"relative_threshold", "order", "epw_scale"}, "band")
        )


@dataclass(frozen=True)
class WavefieldAdaptivity(ExtraFieldsMixin):
    """Moving hp mesh for Cartesian 2D acoustic, elastic and coupled jobs.

    Uses maximum pressure magnitude or displacement norm, with coupled fields
    normalized independently before uniting their support. The default
    ``reference="auto"`` uses source-envelope calibration and a source-excluded
    running peak during startup. At the wavelet's peak it switches to the
    maximum of the latest accepted field, with a floor fixed at
    ``relative_threshold`` times the startup reference (the lowest band
    threshold when bands are supplied). The historical peak stops updating.
    Missing startup references initialize once from the first nonzero field.
    Fields are sampled before transfer; no extra step of lag is introduced.
    ``"instantaneous"`` uses the current field peak from the start without
    startup calibration or a calibrated floor.
    ``indicator="rate"`` marks the corresponding time derivative instead;
    ``"value"`` preserves primary-field marking. All histories are transferred
    with inactive-region filtering by default, regardless of the selected indicator.
    ``zero_inactive=True`` zeros all history projection loads on
    target elements outside buffered support and the protected source region.
    The mass matrix stays unchanged; continuity can retain nonzero values near
    the support boundary. Set ``zero_inactive=False`` for unfiltered projection.
    This is a state filter, not an exact transfer.
    Requires one stationary encoded source field (one or more source points).
    CPU supports MPI with replicated mesh
    topology and initial geometry; FP32 Metal requires one rank. Both routes
    use CPU mesh rebuilding and batched H1 projection; Metal also
    executes the projection solve on GPU. CPU centered differences transfer GSLS
    histories. PML, sponge, auxiliary carrier fields, projected outputs,
    checkpointing, and restart are unsupported. Outputs precede each remesh.
    ``interval`` counts accepted timesteps between remeshing events.
    Padding is the maximum wavespeed times ``buffer_factor * interval * dt
    + buffer_periods / source_frequency``. ``buffer_factor`` defaults to 1.0
    and must be positive. Values below one predict less than a full remeshing
    interval of travel.
    ``backward_factor`` defaults to 1 (symmetric padding). Values in (0, 1)
    enable acoustic direction estimates: full forward and lateral reach,
    shortened backward reach. ``speed_bound="support"`` bounds speeds over
    active cells and their reachable halo; ``"global"`` uses the domain-wide
    physical speed bound, constant unless material or geometry changes.
    Ambiguous directions and non-acoustic physics
    retain symmetric padding. This predicts travel, not future reflections.
    Elements intersecting the buffered
    field support receive h refinement; p requests use the cell center within
    buffered support. Optional ``bands`` replace
    ``relative_threshold`` and ``wave_order`` with increasing thresholds and
    nondecreasing order/EPW scales. Overlapping buffered bands use the highest
    resolution; the active source uses the highest band.
    Optional ``max_order_jump`` raises isotropic element requests until face
    neighbors (including hanging interfaces) differ by at most this amount,
    including during multigrid refinement, then applies the maximum trace-order
    rule. Inherited directional orders preserve nested spaces. Omit to preserve
    minimum closure. Use ``extra`` to pass additional adaptivity options to Sauce.

    For explicit isotropic elastic or acoustic–elastic jobs, ``elastic_modes``
    enables separate divergence (P) and curl (S) indicators. Each ``"p"`` or
    ``"s"`` entry may override ``relative_threshold``, ``strain_floor``, and
    ``elems_per_wave``. Each relative threshold uses its own indicator peak.
    Missing fields inherit the shared threshold, shared elastic strain floor,
    and mesh EPW, respectively.
    """

    interval: int = 10
    background_order: int = 2
    wave_order: int = 4
    relative_threshold: float = 1e-3
    mesh_output: bool = False
    buffer_factor: float = 1.0
    buffer_periods: float = 1.0
    bands: tuple[WavefieldBand, ...] | None = None
    indicator: str = "value"
    max_order_jump: int | None = None
    reference: str = "auto"
    zero_inactive: bool = True
    backward_factor: float = 1.0
    speed_bound: str = "support"
    elastic_modes: Mapping[str, Mapping[str, float]] | None = field(
        default=None, kw_only=True, hash=False
    )
    extra: dict[str, Any] = field(default_factory=dict, kw_only=True, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", self.merged_extra({}))
        if self.speed_bound not in ("support", "global"):
            raise ValueError("adapt.speed_bound must be 'support' or 'global'")
        if self.reference not in ("auto", "instantaneous"):
            raise ValueError("adapt.reference must be 'auto' or 'instantaneous'")
        if self.max_order_jump is not None:
            _count(self.max_order_jump, "adapt.max_order_jump", 1)
        if self.indicator not in ("value", "rate"):
            raise ValueError("adapt.indicator must be 'value' or 'rate'")
        if not isinstance(self.mesh_output, bool):
            raise TypeError("adapt.mesh_output must be a bool")
        if not isinstance(self.zero_inactive, bool):
            raise TypeError("adapt.zero_inactive must be a bool")
        if _number(self.buffer_factor, "adapt.buffer_factor") <= 0:
            raise ValueError("adapt.buffer_factor must be positive")
        if _number(self.buffer_periods, "adapt.buffer_periods") < 0:
            raise ValueError("adapt.buffer_periods must be nonnegative")
        if not 0 < _number(self.backward_factor, "adapt.backward_factor") <= 1:
            raise ValueError("adapt.backward_factor must lie in (0, 1]")
        _count(self.interval, "adapt.interval", 1)
        low = _count(self.background_order, "adapt.background_order", 1)
        high = _count(self.wave_order, "adapt.wave_order", 1)
        if self.bands is None and not low <= high:
            raise ValueError("Adaptation requires background_order <= wave_order")
        if not 0 < _number(self.relative_threshold, "adapt.relative_threshold") < 1:
            raise ValueError("adapt.relative_threshold must lie between zero and one")

        if self.elastic_modes is not None:
            modes = _fields(self.elastic_modes, {"p", "s"}, "adapt.elastic_modes")
            if not modes:
                raise ValueError("adapt.elastic_modes must specify p or s")
            if self.extra.get("elastic_mode_marking") is False:
                raise ValueError("adapt.elastic_modes enables elastic_mode_marking")
            if self.bands is not None:
                raise ValueError("adapt.elastic_modes and bands are mutually exclusive")
            for mode, settings in modes.items():
                prefix = f"adapt.elastic_modes.{mode}"
                settings = {
                    name: _number(value, f"{prefix}.{name}")
                    for name, value in _fields(
                        settings,
                        {"relative_threshold", "strain_floor", "elems_per_wave"},
                        prefix,
                    ).items()
                }
                if not 0 < settings.get("relative_threshold", 0.5) < 1:
                    raise ValueError(f"{prefix}.relative_threshold must lie in (0, 1)")
                if settings.get("strain_floor", 0) < 0:
                    raise ValueError(f"{prefix}.strain_floor must be nonnegative")
                if settings.get("elems_per_wave", 1) <= 0:
                    raise ValueError(f"{prefix}.elems_per_wave must be positive")
                modes[mode] = settings
            object.__setattr__(self, "elastic_modes", modes)

        if self.bands is not None:
            bands = tuple(self.bands)
            if not bands:
                raise ValueError("adapt.bands must be nonempty")
            if any(not isinstance(b, WavefieldBand) for b in bands):
                raise TypeError("adapt.bands must contain WavefieldBand objects")
            if any(b.order < low for b in bands):
                raise ValueError("Band orders must be at least background_order")
            for a, b in zip(bands, bands[1:]):
                if (
                    a.relative_threshold >= b.relative_threshold
                    or a.order > b.order
                    or a.epw_scale > b.epw_scale
                ):
                    raise ValueError("Bands must increase in threshold and resolution")
            object.__setattr__(self, "bands", bands)

    def to_fs(self) -> dict:
        data = dict(
            interval=int(self.interval),
            background_order=int(self.background_order),
            wave_order=int(self.wave_order),
            relative_threshold=float(self.relative_threshold),
            mesh_output=self.mesh_output,
            buffer_factor=float(self.buffer_factor),
            buffer_periods=float(self.buffer_periods),
            reference=self.reference,
            zero_inactive=self.zero_inactive,
        )
        if self.speed_bound != "support":
            data["speed_bound"] = self.speed_bound
        if self.backward_factor != 1:
            data["backward_factor"] = float(self.backward_factor)
        if self.max_order_jump is not None:
            data["max_order_jump"] = int(self.max_order_jump)
        if self.indicator != "value":
            data["indicator"] = self.indicator
        if self.bands is not None:
            data["bands"] = [b.to_fs() for b in self.bands]
        if self.elastic_modes is not None:
            data["elastic_modes"] = {
                mode: dict(settings) for mode, settings in self.elastic_modes.items()
            }
        data.update(self.merged_extra(dict.fromkeys(self.__dataclass_fields__)))
        return data

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> WavefieldAdaptivity:
        typed = cls.__dataclass_fields__.keys() - {"extra"}
        values = {key: data[key] for key in data.keys() & typed}
        extra = {key: data[key] for key in data.keys() - typed}
        if "bands" in values:
            values["bands"] = tuple(WavefieldBand.from_fs(b) for b in values["bands"])
        return cls(**values, extra=extra)


@dataclass(frozen=True)
class RegionalTimeStepping:
    """Select dyadic subcycling on CFL-restricting leaves.

    With rebalancing enabled, ``partition="total"`` balances work over a
    macro step. ``partition="levels"`` balances each temporal level separately.
    With an automatic macro step, leaving ``max_levels`` unset lets the solver
    choose the clock from coarse leaves and derive the required dyadic depth.
    ``strategy="local_implicit"`` uses a same-clock midpoint patch for cells
    that would need more than ``max_levels`` explicit halvings.

    For second-order centered stepping, ``steps_per_period`` optionally
    limits the automatic macro step to resolve the mesh adaptation frequency.
    Omit it to use the solver default. Zero explicitly disables this limit.
    A fixed step and fourth-order centered stepping ignore the limit.
    """

    strategy: str
    max_levels: int | None = None
    rebalance: bool = True
    write_mesh: bool = False
    partition: str = "total"
    implicit_above_level: int = 0
    steps_per_period: float | None = None

    def __post_init__(self) -> None:
        if self.strategy not in ("local_explicit", "local_implicit"):
            raise ValueError(
                "regional strategy must be local_explicit or local_implicit"
            )
        levels = self.max_levels
        if levels is None and self.strategy == "local_implicit":
            levels = 3
        if levels is not None:
            levels = _count(levels, "max_levels")
            if levels > 12:
                raise ValueError("max_levels must be in [0, 12]")
            object.__setattr__(self, "max_levels", levels)
        if not isinstance(self.rebalance, bool) or not isinstance(
            self.write_mesh, bool
        ):
            raise TypeError("rebalance and write_mesh must be booleans")
        if self.partition not in ("total", "levels"):
            raise ValueError("regional partition must be total or levels")
        implicit = _count(self.implicit_above_level, "implicit_above_level")
        if implicit and self.strategy == "local_implicit":
            raise ValueError(
                "local_implicit uses max_levels instead of implicit_above_level"
            )
        if implicit and implicit >= (3 if levels is None else levels):
            raise ValueError("implicit_above_level must be less than max_levels")
        object.__setattr__(self, "implicit_above_level", implicit)
        if self.steps_per_period is not None:
            steps = _number(self.steps_per_period, "steps_per_period")
            if steps < 0:
                raise ValueError("steps_per_period must be nonnegative")
            object.__setattr__(self, "steps_per_period", steps)

    def to_fs(self) -> dict:
        return dict(
            strategy=self.strategy,
            rebalance=self.rebalance,
            write_mesh=self.write_mesh,
            **({"max_levels": self.max_levels} if self.max_levels is not None else {}),
            **({"partition": self.partition} if self.partition != "total" else {}),
            **(
                {"steps_per_period": self.steps_per_period}
                if self.steps_per_period is not None
                else {}
            ),
            **(
                {"implicit_above_level": self.implicit_above_level}
                if self.implicit_above_level
                else {}
            ),
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> RegionalTimeStepping:
        return cls(
            **_fields(
                data,
                {
                    "strategy",
                    "max_levels",
                    "rebalance",
                    "write_mesh",
                    "partition",
                    "implicit_above_level",
                    "steps_per_period",
                },
                "regional",
            )
        )


@dataclass(frozen=True)
class TimeIntegration(UnitInputs):
    """Fixed physical-time integration, using seconds and hertz.

    Orders 3 and 4 default to third-order Radau IIA. Order 4 is a compatibility
    selector and resolves to order=3; explicit ``scheme="gauss"``
    selects fourth-order Gauss. Orders 5 and 7 select Radau, and orders 6 and 8
    select Gauss. Order 2 selects average-acceleration Newmark.
    Phase-based selection bounds temporal phase error, not amplitude damping.
    Omitting both selectors chooses Radau-3. For ``scheme="newmark"``,
    ``beta`` and ``gamma`` default to 0.25 and 0.5. The fixed-step
    ``scheme="generalized_alpha"`` uses ``rho_infinity`` in [0, 1] (default 0.8).
    For ``scheme="explicit_generalized_alpha"``, ``rho_b`` in [0, 1]
    (default 0.5) sets the spectral radius where the stable oscillatory
    pair bifurcates. Lower values damp high frequencies more strongly.
    For Gauss and Radau with explicit dt, ``fit_band=(low, high)`` in Hz minimizes peak temporal
    phase error across the band. ``f_0`` selects a single fitting frequency.

    Specify exactly one of ``dt``, ``period_error`` or ``window_error``.
    ``period_error`` bounds fractional harmonic phase lag per period at
    ``f_max``; ``window_error`` bounds accumulated phase lag in radians over
    ``end-start``. A Pint quantity in radians or degrees is also accepted.
    These estimates cover temporal dispersion of an undamped
    harmonic mode, not spatial, source, attenuation or linear-solve errors.
    Error-based selection requires ``f_max`` and at least two steps per
    highest-frequency period. It chooses a uniform grid that divides the
    interval by default. Transient jobs can adjust the step to align outputs.
    A supplied dt is preserved. Stepping stops at the last full step at or
    before ``end``. Explicit schemes can instead choose dt from the mesh CFL
    bound at setup, scaled by ``cfl`` (default 0.9). Optional ``max_dt``
    caps the explicit global or regional macro step in seconds or time units.
    ``pml_advanced={"sizing_frequency": hz}`` overrides the automatic PML
    geometry frequency. The default follows mesh adaptation. The legacy
    ``pml_frequency`` keyword remains an alias.
    """

    _unit_inputs = {
        "start": "time",
        "end": "time",
        "dt": "time",
        "max_dt": "time",
        "f_0": "frequency",
        "fit_band": "frequency",
        "f_max": "frequency",
        "pml_frequency": "frequency",
    }

    start: float
    end: float
    dt: float | None = None
    _: KW_ONLY
    order: int | None = None
    scheme: str | None = None
    beta: float | None = None
    gamma: float | None = None
    rho_infinity: float | None = None
    rho_b: float | None = None
    adapt: WavefieldAdaptivity | None = None
    f_0: float | None = None
    fit_band: tuple[float, float] | None = None
    f_max: float | None = None
    pml_frequency: float | Quantity | None = None
    pml_advanced: InitVar[Mapping[str, Any] | None] = None
    period_error: float | None = None
    window_error: float | Quantity | None = None
    cfl: float | None = None
    max_dt: float | Quantity | None = None
    regional: RegionalTimeStepping | None = None
    _step_cap: float | None = field(init=False, repr=False, compare=False, default=None)
    _stability_bound: float | None = field(
        init=False, repr=False, compare=False, default=None
    )

    @classmethod
    def explicit(
        cls,
        start: float,
        end: float,
        dt: float | None = None,
        *,
        scheme: str = "central_difference",
        cfl: float = 0.9,
        max_dt: float | Quantity | None = None,
        **kwargs: Any,
    ) -> TimeIntegration:
        """Configure explicit stepping.

        Omit ``dt`` to choose a stable step at setup. Supply ``max_dt`` to
        bound that choice in seconds or time units. With adaptive regional
        stepping, the bound applies to each subdivision of the output clock.
        """
        if scheme not in _EXPLICIT_SCHEMES:
            raise ValueError(
                f"Explicit scheme must be one of {tuple(_EXPLICIT_SCHEMES)}"
            )
        return cls(start, end, dt, scheme=scheme, cfl=cfl, max_dt=max_dt, **kwargs)

    @classmethod
    def implicit(
        cls,
        start: float,
        end: float,
        dt: float | None = None,
        *,
        scheme: str | None = None,
        **kwargs: Any,
    ) -> TimeIntegration:
        """Configure a fixed-step or collocation implicit scheme."""
        if scheme in _EXPLICIT_SCHEMES:
            raise ValueError(f"Use TimeIntegration.explicit for {scheme}")
        return cls(start, end, dt, scheme=scheme, **kwargs)

    def __post_init__(self, pml_advanced: Mapping[str, Any] | None = None) -> None:
        start = _scalar_in_units(self.start, "s", "start")
        end = _scalar_in_units(self.end, "s", "end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        pml_frequency = self.pml_frequency
        if pml_advanced is not None:
            advanced = _fields(pml_advanced, {"sizing_frequency"}, "Time.pml_advanced")
            if "sizing_frequency" in advanced:
                if pml_frequency is not None:
                    raise ValueError("Duplicate PML sizing frequency")
                pml_frequency = advanced["sizing_frequency"]
        if pml_frequency is not None:
            pml_frequency = _scalar_in_units(
                pml_frequency, "Hz", "PML sizing frequency"
            )
            if not math.isfinite(pml_frequency) or pml_frequency < 0:
                raise ValueError("pml_frequency must be finite and nonnegative")
            object.__setattr__(self, "pml_frequency", pml_frequency)
        duration = end - start
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("TimeIntegration requires a finite end > start")
        order = None if self.order is None else _count(self.order, "order", 1)
        scheme = self.scheme
        if scheme is None:
            # An unqualified order=4 historically selects Radau-3.
            scheme = {2: "newmark", 6: "gauss", 8: "gauss"}.get(order or 3, "radau")
        if (
            scheme not in ("radau", "gauss", "newmark", "generalized_alpha")
            and scheme not in _EXPLICIT_SCHEMES
        ):
            raise ValueError(f"Unknown time integration scheme {scheme!r}")
        if self.rho_infinity is not None and scheme != "generalized_alpha":
            raise ValueError("rho_infinity requires the generalized_alpha scheme")
        if self.rho_b is not None and scheme != "explicit_generalized_alpha":
            raise ValueError("rho_b requires the explicit_generalized_alpha scheme")
        if self.regional is not None:
            if not isinstance(self.regional, RegionalTimeStepping):
                raise TypeError("regional must be a RegionalTimeStepping")
            if scheme not in {"central_difference", "explicit_generalized_alpha"}:
                raise ValueError(
                    "regional stepping requires central_difference or explicit_generalized_alpha"
                )
        if scheme in _EXPLICIT_SCHEMES:
            self._configure_explicit(scheme, order)
            return
        if self.cfl is not None:
            raise ValueError("cfl requires an explicit integration scheme")
        if self.max_dt is not None:
            raise ValueError("max_dt requires an explicit integration scheme")
        if scheme == "newmark":
            beta = 0.25 if self.beta is None else _number(self.beta, "beta")
            gamma = 0.5 if self.gamma is None else _number(self.gamma, "gamma")
            if gamma < 0.5 or beta < 0.25 * (gamma + 0.5) ** 2:
                raise ValueError(
                    "Newmark requires gamma >= 0.5 and beta >= (gamma + 0.5)^2 / 4"
                )
            newmark_order = 2 if gamma == 0.5 else 1
            if order is not None and order != newmark_order:
                raise ValueError(
                    f"Newmark with gamma={gamma} requires order={newmark_order}"
                )
            order = newmark_order
            object.__setattr__(self, "beta", beta)
            object.__setattr__(self, "gamma", gamma)
        else:
            if self.beta is not None or self.gamma is not None:
                raise ValueError("beta and gamma require the newmark scheme")
            orders = {
                "radau": (3, 5, 7),
                "gauss": (4, 6, 8),
                "generalized_alpha": (2,),
            }[scheme]
            if scheme == "generalized_alpha":
                rho = (
                    0.8
                    if self.rho_infinity is None
                    else _number(self.rho_infinity, "rho_infinity")
                )
                if not 0 <= rho <= 1:
                    raise ValueError("rho_infinity must be in [0, 1]")
                object.__setattr__(self, "rho_infinity", rho)
            if order is None or (scheme == "radau" and order == 4):
                order = orders[0]
            if order not in orders:
                raise ValueError(f"{scheme} supports orders {orders}")
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "order", order)
        if scheme in ("newmark", "generalized_alpha") and (
            self.f_0 is not None or self.fit_band is not None
        ):
            raise ValueError("Phase fitting requires Gauss or Radau")
        if self.fit_band is not None:
            if self.f_0 is not None:
                raise ValueError("Choose fit_band or f_0")
            if not isinstance(self.fit_band, (tuple, list)) or len(self.fit_band) != 2:
                raise ValueError("fit_band requires two frequencies in Hz")
            low, high = (_scalar_in_units(f, "Hz", "fit_band") for f in self.fit_band)
            if not 0 <= low <= high or high == 0:
                raise ValueError(
                    "fit_band requires 0 <= low <= high with positive high"
                )
            object.__setattr__(self, "fit_band", (low, high))
        if self.f_0 is not None:
            tone = _scalar_in_units(self.f_0, "Hz", "f_0")
            if tone < 0:
                raise ValueError("f_0 must be nonnegative")
            object.__setattr__(self, "f_0", tone if tone or scheme != "radau" else None)
        if (self.f_0 or self.fit_band) and self.dt is None:
            raise ValueError("Phase fitting requires explicit dt")
        if scheme == "gauss" and self.f_0 is None and self.fit_band is None:
            object.__setattr__(self, "f_0", 0.0)
        if self.adapt is not None:
            if not isinstance(self.adapt, WavefieldAdaptivity):
                raise TypeError("adapt must be WavefieldAdaptivity()")
            if self.adapt.elastic_modes is not None:
                raise ValueError("adapt.elastic_modes requires explicit integration")
            if scheme in ("newmark", "generalized_alpha"):
                raise ValueError("Moving wavefield adaptation requires Gauss or Radau")
        if (
            sum(v is not None for v in (self.dt, self.period_error, self.window_error))
            != 1
        ):
            raise ValueError("Specify exactly one of dt, period_error or window_error")
        frequency = self.f_max
        if frequency is not None:
            frequency = _scalar_in_units(frequency, "Hz", "f_max")
            object.__setattr__(self, "f_max", frequency)
            if frequency <= 0 or not 0 < 2 * math.pi * frequency * duration < math.inf:
                raise ValueError("f_max must be positive with finite window phase")
        if self.dt is None:
            if frequency is None:
                raise ValueError("Error-based timestep selection requires f_max in Hz")
            if self._custom_newmark:
                raise ValueError(
                    "Error-based selection requires average-acceleration Newmark, "
                    "generalized-alpha, Gauss or Radau"
                )
            if self.period_error is not None:
                target = _number(self.period_error, "period_error")
                if not 0 < target < 1:
                    raise ValueError("period_error must be between 0 and 1")
            else:
                error = _window_radians(self.window_error)
                object.__setattr__(self, "window_error", error)
                if error <= 0:
                    raise ValueError("window_error must be positive (radians)")
                target = error / (2 * math.pi * frequency * duration)
            # The phase lag is monotone on this non-aliased interval. Bisection
            # is a one-time authoring cost and needs no solver or SciPy objects.
            low, high = 0.0, math.pi
            name = self.method_name
            if name == "generalized_alpha":
                rho = cast(float, self.rho_infinity)

                def lag(x: float) -> float:
                    return _amplification_lag(x, name, rho_infinity=rho)

            else:

                def lag(x: float) -> float:
                    return _period_lag(x, name)

            for _ in range(80):
                middle = (low + high) / 2
                if lag(middle) <= target:
                    low = middle
                else:
                    high = middle
            n = 2 * math.pi * frequency * duration / low if low else math.inf
            if not math.isfinite(n) or n > 999_999_999_999:
                raise ValueError(
                    "TimeIntegration step count must fit the 12-digit output index"
                )
            # Chosen here, not authored: check_units has no bare input to report.
            dt = _known(duration / max(1, math.ceil(n)))
            object.__setattr__(self, "_step_cap", min(duration, duration / n))
        else:
            dt = _scalar_in_units(self.dt, "s", "dt")
        self._validate_dt(dt)
        object.__setattr__(self, "dt", dt)
        if not 0 <= self.theta_0 < math.pi:
            raise ValueError(
                "Phase fitting requires the upper fitting frequency below Nyquist"
            )

    def _configure_explicit(self, scheme: str, order: int | None) -> None:
        if self.adapt is not None:
            if not isinstance(self.adapt, WavefieldAdaptivity):
                raise TypeError("adapt must be WavefieldAdaptivity()")
            if scheme not in {"central_difference", "central_difference4"}:
                raise ValueError(
                    "Explicit wavefield adaptation requires central_difference or central_difference4"
                )
        if any(
            value is not None
            for value in (
                self.beta,
                self.gamma,
                self.f_0,
                self.fit_band,
                self.period_error,
                self.window_error,
            )
        ):
            raise ValueError("Explicit stepping supports a fixed dt or CFL selection")
        if scheme == "explicit_generalized_alpha":
            rho = 0.5 if self.rho_b is None else _number(self.rho_b, "rho_b")
            if not 0 <= rho <= 1:
                raise ValueError("rho_b must be in [0, 1]")
            if self.adapt is not None:
                raise ValueError("Explicit generalized-alpha requires a fixed mesh")
            object.__setattr__(self, "rho_b", rho)
        degree = _EXPLICIT_SCHEMES[scheme]
        if order is not None and order != degree:
            raise ValueError(f"{scheme} requires order={degree}")
        cfl = 0.9 if self.cfl is None else _number(self.cfl, "cfl")
        if not 0 < cfl <= 1:
            raise ValueError("cfl must be in (0, 1]")
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "order", degree)
        object.__setattr__(self, "cfl", cfl)
        if self.f_max is not None:
            frequency = _scalar_in_units(self.f_max, "Hz", "f_max")
            if frequency <= 0:
                raise ValueError("f_max must be positive")
            object.__setattr__(self, "f_max", frequency)
        if self.dt is not None:
            dt = _scalar_in_units(self.dt, "s", "dt")
            self._validate_dt(dt)
            object.__setattr__(self, "dt", dt)
        if self.max_dt is not None:
            limit = _scalar_in_units(self.max_dt, "s", "max_dt")
            if (
                limit <= 0
                or self.start + limit <= self.start
                or self.end - limit >= self.end
            ):
                raise ValueError(
                    "max_dt must be positive and resolvable at the interval endpoints"
                )
            # An adaptive regional clock can span multiple macro steps.
            subdivides = (
                self.regional is not None
                and self.adapt is not None
                and self.adapt.extra.get("adjust_time_step", True)
            )
            if self.dt is not None and self.dt > limit and not subdivides:
                raise ValueError("Fixed dt must not exceed max_dt")
            object.__setattr__(self, "max_dt", limit)

    def _validate_dt(self, dt: float) -> None:
        start, end = self.start, self.end
        if dt <= 0 or start + dt <= start or end - dt >= end:
            raise ValueError(
                "dt must be positive and resolvable at the interval endpoints"
            )
        n = (end - start) / dt
        if not math.isfinite(n) or not 1 <= self._full_steps(dt) <= _MAX_STEPS:
            raise ValueError(
                "TimeIntegration requires at least one step and a 12-digit output index"
            )

    def replace(self, **changes: Any) -> TimeIntegration:
        """Return a validated configuration with selected inputs changed.

        Unlike ``dataclasses.replace``, this handles resolved scheme selectors
        and automatic timestep targets. Setting ``dt`` clears error targets;
        setting an error target clears ``dt`` and the other target. Changing the timestep
        retains the physical fitting frequency or band.
        """
        values: dict[str, Any] = dict(
            start=self.start,
            end=self.end,
            dt=self.dt,
            f_max=self.f_max,
            pml_frequency=self.pml_frequency,
            adapt=self.adapt,
            period_error=self.period_error,
            window_error=self.window_error,
        )
        if self.period_error is not None or self.window_error is not None:
            values["dt"] = None
        selectors = {k for k in ("dt", "period_error", "window_error") if k in changes}
        if selectors:
            for key in ("dt", "period_error", "window_error"):
                values[key] = None
        if "scheme" not in changes and "order" not in changes:
            values.update(
                scheme=self.scheme,
                beta=self.beta,
                gamma=self.gamma,
                rho_infinity=self.rho_infinity,
                rho_b=self.rho_b,
            )
            # Newmark's order is derived from gamma, including when gamma changes.
            if self.scheme != "newmark":
                values["order"] = self.order
        if changes.get("scheme", self.scheme) in _EXPLICIT_SCHEMES:
            values["cfl"] = self.cfl
            values["max_dt"] = self.max_dt
            values["regional"] = self.regional
        if (
            "f_0" not in changes
            and "fit_band" not in changes
            and changes.get("scheme") not in ("newmark", "generalized_alpha")
            and changes.get("order") != 2
        ):
            values.update(f_0=self.f_0, fit_band=self.fit_band)
        if "pml_advanced" in changes and "pml_frequency" not in changes:
            values["pml_frequency"] = None
        values.update(changes)
        return type(self)(**values)

    def with_dt(self, dt: Any) -> TimeIntegration:
        """Return this interval and scheme with an explicit timestep in seconds or units."""
        return self.replace(dt=dt)

    @property
    def dt_quantity(self) -> Quantity | None:
        """The timestep as a Pint quantity in seconds; ``dt`` is the same in bare seconds.

        Either form can be passed on as another configuration's ``dt``, for
        example ``TimeIntegration.implicit(..., dt=gauss.dt_quantity)``.
        ``None`` until the solver chooses a CFL timestep.
        """
        from frequensolve.units import ureg

        return None if self.dt is None else float(self.dt) * ureg.s

    @property
    def _custom_newmark(self) -> bool:
        return self.scheme == "newmark" and (self.beta, self.gamma) != (0.25, 0.5)

    @property
    def uses_multiple_shifts(self) -> bool:
        """Whether Sauce solves two shifted systems per collocation step."""
        return cast(int, self.order) > 4

    @property
    def method_name(self) -> str:
        """Method identifier used in the Sauce Time block."""
        return (
            self.scheme
            if self.scheme in (*_EXPLICIT_SCHEMES, "newmark", "generalized_alpha")
            else f"{self.scheme}{self.order}"
        )

    def _checkpoint_coefficients(self) -> tuple[float, float]:
        """Return the beta and gamma values recorded in a Sauce checkpoint."""
        if self.rho_infinity is not None:
            rho = self.rho_infinity
            gamma = 0.5 - (rho - 1) / (rho + 1)
            return 0.25 * (gamma + 0.5) ** 2, gamma
        return self.beta or 0.0, self.gamma or 0.0

    @property
    def theta_0(self) -> float:
        """Upper fitting angle in radians per step, or zero for an untuned method."""
        frequency = self.fit_band[1] if self.fit_band is not None else self.f_0
        return math.tau * (frequency or 0.0) * cast(float, self.dt)

    @property
    def _theta_min(self) -> float:
        if self.fit_band is None:
            return self.theta_0
        return math.tau * self.fit_band[0] * cast(float, self.dt)

    @cached_property
    def _phase_fit(self) -> tuple[float, float]:
        from ._phase_fit import fit_band

        return fit_band(
            self._theta_min,
            self.theta_0,
            (cast(int, self.order) + 1) // 2,
            self.scheme == "radau",
        )

    @property
    def b(self) -> float | None:
        """Resolved quadratic propagator coefficient for Gauss-4."""
        if self.method_name != "gauss4":
            return None
        if self._theta_min == self.theta_0:
            return _gauss_b(self.theta_0)
        return (1 + self._phase_fit[0]) / 12

    @property
    def steps(self) -> int:
        """Number of advances, excluding the initial state."""
        if self.dt is None:
            raise ValueError("The solver resolves the CFL timestep during mesh setup")
        return self._full_steps(self.dt)

    def _full_steps(self, dt: float) -> int:
        elapsed = self.end - self.start
        ratio = elapsed / dt
        nearest = round(ratio)
        if abs(ratio - nearest) <= _time_grid_tolerance(elapsed, dt, self.start):
            return nearest
        return math.floor(ratio)

    @property
    def stability_bound(self) -> float | None:
        """Unscaled physical CFL bound reported by a completed explicit run."""
        return self._stability_bound

    @property
    def actual_end(self) -> float:
        """Physical time of the last completed step."""
        return min(self.end, self.start + self.steps * cast(float, self.dt))

    @property
    def times(self) -> np.ndarray:
        return self.start + np.arange(self.steps + 1) * cast(float, self.dt)

    @property
    def estimated_period_error(self) -> float | None:
        """Fractional phase lag at f_max; None without a supported estimate.

        A negative value is a phase lead (explicit central differences). The
        estimate needs ``f_max`` and a known ``dt``; a CFL-selected explicit
        step is known only after the run (see ``TransientJob.result_time``).
        """
        if self.f_max is None or self.dt is None:
            return None
        x = 2 * math.pi * self.f_max * cast(float, self.dt)
        if (
            self.scheme in _EXPLICIT_SCHEMES
            or self.scheme == "generalized_alpha"
            or self._custom_newmark
        ):
            error = _amplification_lag(x, self.method_name, **self._coefficients())
            return None if math.isnan(error) else error
        if self.theta_0 and self.method_name != "gauss4" and 0 < x <= math.pi:
            from ._phase_fit import phase_error

            return (
                -phase_error(
                    x,
                    (cast(int, self.order) + 1) // 2,
                    self.scheme == "radau",
                    self._phase_fit[0],
                )
                / x
            )
        b = self.b
        return (
            _period_lag(x, self.method_name, b if b is not None else 1 / 12)
            if x <= math.pi
            else None
        )

    def _coefficients(self) -> dict[str, float]:
        """Propagator coefficients of this method for ``_amplification``."""
        values: dict[str, float] = {}
        if self.method_name == "gauss4" and self.dt is not None:
            values["b"] = cast(float, self.b)
        if self.scheme == "newmark":
            values.update(beta=cast(float, self.beta), gamma=cast(float, self.gamma))
        if self.rho_infinity is not None:
            values["rho_infinity"] = self.rho_infinity
        if self.rho_b is not None:
            values["rho_b"] = self.rho_b
        return values

    def amplification(self, steps_per_period: Any) -> np.ndarray:
        """Complex amplification per step of an undamped oscillation.

        One step multiplies a harmonic mode by ``lambda``; the exact value is
        ``exp(2j*pi/N)`` for ``N = steps_per_period`` (scalar or array, the
        period divided by ``dt``). This method's scheme and coefficients are
        used: ``rho_infinity``, ``rho_b``, Newmark ``beta``/``gamma``, and a
        Gauss-4 ``f_0`` tuning once ``dt`` is known.

        The phase error per period, as in ``estimated_period_error``, is
        ``1 - np.angle(lam) * N / (2*pi)`` (negative for a phase lead), and the
        amplitude lost per period is ``1 - np.abs(lam)**N``.

        Args:
            steps_per_period: Steps per oscillation period, greater than zero.

        Returns:
            Complex array of amplification factors, NaN where the step is
            unstable.

        Raises:
            ValueError: For phase-fitted Gauss or Radau of order above four,
                whose propagator depends on the fit.
        """
        if self.dt is not None and self.theta_0 and self.method_name != "gauss4":
            raise ValueError(
                "amplification does not cover phase-fitted Gauss or Radau above order 4"
            )
        steps = np.asarray(steps_per_period, dtype=float)
        if np.any(~(steps > 0)):
            raise ValueError("steps_per_period must be positive")
        return _amplification(
            2 * np.pi / steps, self.method_name, **self._coefficients()
        )

    @property
    def estimated_window_error(self) -> float | None:
        """Accumulated phase lag in radians at f_max."""
        error = self.estimated_period_error
        return (
            None
            if error is None
            else error * 2 * math.pi * cast(float, self.f_max) * (self.end - self.start)
        )

    @property
    def estimated_band_error(self) -> float | None:
        """Peak absolute temporal phase error over fit_band and the full run, in radians."""
        if self.fit_band is None:
            return None
        return self.steps * self._phase_fit[1]

    def selection_payload(self) -> dict:
        """Frontend-only selection metadata; excluded from Sauce's Time block."""
        return {
            key: float(getattr(self, key))
            for key in ("f_max", "period_error", "window_error")
            if getattr(self, key) is not None
        }

    def to_fs(self) -> dict:
        payload = {
            "schema": "fs-time-domain-1",
            "start": contract_quantity(float(self.start), "s"),
            "end": contract_quantity(float(self.end), "s"),
            "method": self.method_name,
        }
        if self.dt is not None:
            payload["time_step"] = contract_quantity(float(self.dt), "s")
        if self.cfl is not None:
            payload["cfl"] = self.cfl
        if self.max_dt is not None:
            payload["max_time_step"] = contract_quantity(float(self.max_dt), "s")
        if self.regional is not None:
            payload["regional"] = self.regional.to_fs()
        if self.adapt is not None:
            payload["adapt"] = self.adapt.to_fs()
        if self.pml_frequency is not None:
            payload["pml_advanced"] = {
                "sizing_frequency": contract_quantity(float(self.pml_frequency), "Hz")
            }
        if self.scheme == "newmark":
            payload["newmark"] = {"beta": self.beta, "gamma": self.gamma}
        elif self.scheme == "generalized_alpha":
            payload["generalized_alpha"] = {"rho_infinity": self.rho_infinity}
        elif self.scheme == "explicit_generalized_alpha":
            payload["explicit_generalized_alpha"] = {"rho_b": self.rho_b}
        elif self.fit_band is not None:
            payload["fit_band"] = contract_quantity(list(self.fit_band), "Hz")
        elif self.f_0:
            if self.method_name == "gauss4":
                payload["gauss"] = {"f_0": contract_quantity(self.f_0, "Hz")}
            else:
                payload["f_0"] = contract_quantity(self.f_0, "Hz")
        return payload

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        *,
        selection: Mapping[str, Any] | None = None,
        scheduled: bool = False,
    ) -> TimeIntegration:
        data = _fields(
            data,
            {
                "schema",
                "start",
                "end",
                "time_step",
                "max_time_step",
                "method",
                "newmark",
                "generalized_alpha",
                "explicit_generalized_alpha",
                "gauss",
                "f_0",
                "fit_band",
                "pml_frequency",
                "pml_advanced",
                "adapt",
                "cfl",
                "regional",
            },
            "TimeIntegration",
        )
        data = contract_values(data, _TIME_CONTRACT_UNITS)
        if "pml_advanced" in data:
            data["pml_advanced"] = contract_values(
                data["pml_advanced"], {"sizing_frequency": "Hz"}
            )
        if "gauss" in data:
            data["gauss"] = contract_values(data["gauss"], {"f_0": "Hz"})
        if data.get("schema", "fs-time-domain-1") != "fs-time-domain-1":
            raise ValueError("Expected fs-time-domain-1")
        name = data.get("method", "newmark" if "newmark" in data else "radau3")
        if name not in _CHECKPOINT_METHOD_IDS and name not in _EXPLICIT_SCHEMES:
            raise ValueError(f"Unknown time integration method {name!r}")
        if name != "newmark" and "newmark" in data:
            raise ValueError("Only Newmark accepts newmark coefficients")
        if name != "generalized_alpha" and "generalized_alpha" in data:
            raise ValueError(
                "Only generalized-alpha accepts generalized_alpha coefficients"
            )
        if (
            name != "explicit_generalized_alpha"
            and "explicit_generalized_alpha" in data
        ):
            raise ValueError(
                "Only explicit generalized-alpha accepts explicit_generalized_alpha coefficients"
            )
        if name != "gauss4" and "gauss" in data:
            raise ValueError("Only Gauss-4 accepts gauss coefficients")
        if name == "newmark":
            scheme = name
            order = None
            coefficients = _fields(
                data.get("newmark", {}), {"beta", "gamma"}, "newmark"
            )
        elif name == "generalized_alpha":
            scheme, order = name, 2
            coefficients = _fields(
                data.get("generalized_alpha", {}), {"rho_infinity"}, "generalized_alpha"
            )
        elif name == "explicit_generalized_alpha":
            scheme, order = name, 2
            coefficients = _fields(data.get(name, {}), {"rho_b"}, name)
        elif name in _EXPLICIT_SCHEMES:
            scheme, order, coefficients = name, _EXPLICIT_SCHEMES[name], {}
        else:
            scheme, order = name[:-1], int(name[-1])
            coefficients = _fields(data.get("gauss", {}), {"f_0"}, "gauss")
        if "gauss" in data and ("f_0" in data or "fit_band" in data):
            raise ValueError("Duplicate phase fitting configuration")
        coefficients.update(
            (key, data[key]) for key in ("f_0", "fit_band") if key in data
        )
        if any(value is None for value in coefficients.values()):
            raise ValueError("Time integration coefficients must be numeric")
        selection = (
            {}
            if selection is None
            else _fields(
                selection, {"f_max", "period_error", "window_error"}, "time_selection"
            )
        )
        automatic = any(
            selection.get(key) is not None for key in ("period_error", "window_error")
        )
        time = cls(
            data["start"],
            data["end"],
            None if automatic else data.get("time_step"),
            scheme=scheme,
            order=order,
            **coefficients,
            pml_frequency=data.get("pml_frequency"),
            pml_advanced=data.get("pml_advanced"),
            cfl=data.get("cfl"),
            max_dt=data.get("max_time_step"),
            regional=(
                RegionalTimeStepping.from_fs(data["regional"])
                if "regional" in data
                else None
            ),
            adapt=(
                None
                if "adapt" not in data
                else WavefieldAdaptivity.from_fs(data["adapt"])
            ),
            **selection,
        )
        if (
            automatic
            and not scheduled
            and not math.isclose(
                _number(data["time_step"], "time_step"),
                cast(float, time.dt),
                rel_tol=64 * np.finfo(float).eps,
                abs_tol=0,
            )
        ):
            raise ValueError("time_selection differs from the resolved time_step")
        return time


@dataclass(frozen=True, init=False, eq=False)
class _PulseWavelet(SampledWavelet):
    """Samples of a Ricker or Gaussian TimeFunction with its exact spectrum.

    ``at_frequencies`` and ``frequency_jet`` evaluate the pulse's continuous
    Fourier transform ``W(z) = A P(z) exp(Q(z))`` analytically at complex
    frequencies ``z = f + i laplace`` (kernel ``exp(-2 pi i z t)``), instead
    of summing the samples. ``normalization="dft"`` divides it by ``dt``, the
    convention of a recording's discrete transform.
    """

    function: TimeFunction

    def __init__(self, function: TimeFunction, *, dt: Any, normalization: str) -> None:
        frequency, width = function.frequency, function.width
        if function.kind == "ricker":
            # exp(-(pi f t)^2) and the spectrum's exp(-(f/fp)^2) fall to
            # e^-36 at these half-width and Nyquist choices.
            half = 6.0 / (math.pi * cast(float, frequency))
            default_dt = 1.0 / (12.0 * cast(float, frequency))
        else:
            half = 6.0 * math.sqrt(2.0) * cast(float, width)
            default_dt = math.sqrt(2.0) * math.pi * cast(float, width) / 12.0
        step = default_dt if dt is None else _scalar_in_units(dt, "s", "dt")
        if not math.isfinite(step) or step <= 0:
            raise ValueError("dt must be a positive time")
        count = int(math.ceil(2.0 * half / step)) + 1
        t0 = cast(float, function.delay) - 0.5 * (count - 1) * step
        times = t0 + np.arange(count) * step
        super().__init__(
            function.evaluate(times),
            dt=step,
            t0=t0,
            normalization=normalization,
        )
        object.__setattr__(self, "function", function)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "time_function": self.function.to_fs()}

    def _spectrum_terms(self) -> tuple[Any, Any]:
        """Return the polynomials ``A P(z)`` and ``Q(z)`` of the transform."""

        f = self.function
        delay = -2j * math.pi * cast(float, f.delay)
        if f.kind == "ricker":
            fp = cast(float, f.frequency)
            prefactor = [0.0, 0.0, 2.0 / (math.sqrt(math.pi) * fp**3)]
            exponent = [0.0, delay, -1.0 / fp**2]
        else:
            s = cast(float, f.width)
            prefactor = [s * math.sqrt(2.0 * math.pi)]
            exponent = [0.0, delay, -2.0 * (math.pi * s) ** 2]
        scale = f.amplitude / (self.dt if self.normalization == "dft" else 1.0)
        poly = np.polynomial.Polynomial
        return poly(np.asarray(prefactor, dtype=complex) * scale), poly(
            np.asarray(exponent, dtype=complex)
        )

    def frequency_jet(
        self,
        frequencies: Any,
        *,
        laplace: float = 0.0,
        order: int = 1,
        batch_bytes: int = 64 * 1024**2,
    ) -> np.ndarray:
        """Exact raw derivatives ``d^k W/df^k`` for ``k = 0..order``."""

        order = _jet_order(order)
        _, z = _coordinates(frequencies, laplace)
        prefactor, exponent = self._spectrum_terms()
        with np.errstate(over="ignore", invalid="ignore"):
            envelope = np.exp(exponent(z))
        slope = exponent.deriv()
        rows = []
        for _ in range(order + 1):
            rows.append(prefactor(z) * envelope)
            prefactor = prefactor.deriv() + prefactor * slope
        return _finite(np.array(rows, dtype=np.complex128))

    def at_frequencies(
        self,
        frequencies: Any,
        *,
        laplace: float = 0.0,
        derivative: bool = False,
        batch_bytes: int = 64 * 1024**2,
    ) -> np.ndarray:
        return self.frequency_jet(
            frequencies, laplace=laplace, order=1 if derivative else 0
        )[-1]


@dataclass(frozen=True)
class TimeFunction(UnitInputs):
    """Shared source multiplier evaluated in physical seconds.

    ``delay`` accepts seconds or a time quantity and shifts the function on the
    simulation clock. A Ricker or Gaussian pulse peaks at ``delay``; when
    ``ricker`` or ``gaussian`` gets no delay it uses the smallest delay whose
    value and first two derivatives are quiet at time zero (see
    ``require_quiet_start``): ``1.24 / frequency`` for a Ricker and
    ``4.98 * width`` for a Gaussian.

    Acoustic scalar/pressure monopoles and forces load its value, volume rates its first derivative, and
    isotropic moments its second derivative times local compressibility.
    Elastic forces and moments load its value. ``sampled(wavelet)`` reuses an
    existing dimensionless SampledWavelet without normalization or filtering.
    The clamped quintic spline has continuous interior derivatives through fourth
    order, zero endpoint slope and curvature, and zero values outside the record.
    Derivative loads require end samples within 1e-4 of the peak magnitude;
    ``sampled`` tapers louder ends unless ``taper=False``.
    """

    _unit_inputs = {"delay": "time", "frequency": "frequency", "width": "time"}

    kind: str
    amplitude: float = 1.0
    delay: float | Quantity = 0.0
    frequency: float | Quantity | None = None
    width: float | Quantity | None = None
    wavelet: SampledWavelet | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "constant",
            "ricker",
            "gaussian",
            "sine",
            "step",
            "sampled",
        }:
            raise ValueError(
                "TimeFunction kind must be constant, ricker, gaussian, sine, step or sampled"
            )
        _number(self.amplitude, "amplitude")
        object.__setattr__(self, "delay", _scalar_in_units(self.delay, "s", "delay"))
        for key, needed in (
            ("frequency", self.kind in {"ricker", "sine"}),
            ("width", self.kind == "gaussian"),
        ):
            value = getattr(self, key)
            if value is not None:
                value = _scalar_in_units(
                    value, "Hz" if key == "frequency" else "s", key
                )
                object.__setattr__(self, key, value)
            if needed and (value is None or _number(value, key) <= 0):
                raise ValueError(f"{self.kind} requires positive {key}")
            if not needed and value is not None:
                raise ValueError(f"{key} is not used by {self.kind}")
        if self.kind == "sampled":
            if not isinstance(self.wavelet, SampledWavelet):
                raise TypeError("sampled requires a SampledWavelet")
            if self.wavelet.units != "1":
                raise ValueError(
                    "Transient samples must be dimensionless; use wavelet.relative_to() "
                    "with the acquisition source strength first"
                )
            if len(self.wavelet.samples) < 2:
                raise ValueError(
                    "Transient sampled sources require at least two samples"
                )
            start = self.wavelet.t0 + cast(float, self.delay)
            end = start + (len(self.wavelet.samples) - 1) * self.wavelet.dt
            if (
                not np.isfinite([start, end]).all()
                or start + self.wavelet.dt <= start
                or end - self.wavelet.dt >= end
            ):
                raise ValueError("Sampled source clock must be finite and resolvable")
        elif self.wavelet is not None:
            raise ValueError(f"wavelet is not used by {self.kind}")

    def __eq__(self, other: Any) -> Any:
        if not isinstance(other, TimeFunction):
            return NotImplemented
        return self.to_fs() == other.to_fs()

    @classmethod
    def sampled(
        cls,
        wavelet: SampledWavelet,
        *,
        delay: float | Quantity = 0.0,
        amplitude: float = 1.0,
        taper: bool = True,
    ) -> TimeFunction:
        """Use recorded samples on their original clock, shifted by ``delay``.

        Fourier normalization is irrelevant to time-domain values. No resampling,
        amplitude normalization or automatic causal shift is applied. The source
        is zero outside the record, so an end sample above 1e-4 of the peak
        magnitude is a jump. ``taper=True`` removes it with ``wavelet.tapered()``,
        the shortest smooth taper, and warns which samples it changed.
        ``taper=False`` keeps the recording unchanged; loads that use its
        derivatives (acoustic volume injection and isotropic moments) then
        reject it. Start the simulation before ``wavelet.t0 + delay`` for a
        quiet initial state.
        """
        function = cls("sampled", amplitude, delay, wavelet=wavelet)
        if not taper:
            return function
        tapered, first, last = wavelet._tapered_ends(SAMPLED_END_TOLERANCE)
        if not (first or last):
            return function
        peak = np.max(np.abs(wavelet.samples))
        changes = [
            f"the {name} {f'{count} samples' if count > 1 else 'sample'} "
            f"({count * wavelet.dt:.6g} s; the {name} sample was "
            f"{100 * abs(wavelet.samples[index]) / peak:.3g}% of the peak)"
            for name, count, index in (("first", first, 0), ("last", last, -1))
            if count
        ]
        warnings.warn(
            f"TimeFunction.sampled tapered {' and '.join(changes)} of the "
            "recording. The source is zero outside its record, so a nonzero end "
            "sample is a jump. Pass taper=False to keep the recording unchanged.",
            UserWarning,
            stacklevel=2,
        )
        return cls("sampled", amplitude, delay, wavelet=tapered)

    @classmethod
    def ricker(
        cls,
        frequency: float | Quantity,
        *,
        delay: float | Quantity | None = None,
        amplitude: float = 1.0,
    ) -> TimeFunction:
        """Ricker pulse of peak ``frequency``, peaking at ``delay``.

        ``delay`` defaults to the quiet onset, ``1.24 / frequency``: the
        smallest delay (rounded up to 0.01 periods) at which the value and its
        first two derivatives are quiet at time zero.
        """
        function = cls("ricker", amplitude, 0.0, frequency=frequency)
        if delay is None:
            # A derived default, not a bare user input.
            delay = _known(_quiet_onset("ricker") / cast(float, function.frequency))
        return replace(function, delay=delay)

    @classmethod
    def gaussian(
        cls,
        width: float | Quantity,
        *,
        delay: float | Quantity | None = None,
        amplitude: float = 1.0,
    ) -> TimeFunction:
        """Gaussian pulse of standard deviation ``width``, peaking at ``delay``.

        ``delay`` defaults to the quiet onset, ``4.98 * width``, defined as for
        ``ricker``.
        """
        function = cls("gaussian", amplitude, 0.0, width=width)
        if delay is None:
            delay = _known(_quiet_onset("gaussian") * cast(float, function.width))
        return replace(function, delay=delay)

    @classmethod
    def sine(
        cls, frequency: float, *, delay: float | Quantity = 0.0, amplitude: float = 1.0
    ) -> TimeFunction:
        return cls("sine", amplitude, delay, frequency=frequency)

    @classmethod
    def constant(cls, amplitude: float = 1.0) -> TimeFunction:
        return cls("constant", amplitude)

    @classmethod
    def step(cls, *, delay: float | Quantity, amplitude: float = 1.0) -> TimeFunction:
        return cls("step", amplitude, delay)

    def as_wavelet(
        self, *, dt: float | Quantity | None = None, normalization: str = "integral"
    ) -> SampledWavelet:
        """Return this pulse as a wavelet for trace synthesis and filtering.

        The result is a dimensionless :class:`SampledWavelet` that
        ``TraceDataset.time_domain(wavelet=...)`` and the other trace readers
        accept, so a frequency-domain sweep can be read with the same pulse a
        transient job loads::

            pulse = fs.TimeFunction.ricker(8 * u.Hz, delay=0.2 * u.s)
            gather = traces.time_domain("receivers", "p", source=1, wavelet=pulse.as_wavelet())

        A Ricker or Gaussian pulse keeps its samples for display, but its
        spectrum is the exact continuous Fourier transform, evaluated
        analytically at the readers' real or complex (damped) frequencies.
        The default ``dt`` resolves the whole spectrum (a Ricker is sampled at
        ``1 / (12 frequency)``, a Gaussian at ``0.37 width``); the readers use
        the wavelet only up to its Nyquist frequency ``0.5 / dt``. A
        ``sampled`` function returns its recording, scaled and shifted by its
        amplitude and delay, with the recording's clock and normalization.

        Args:
            dt: Sample interval of a Ricker or Gaussian, in seconds or as a
                time quantity.
            normalization: ``"integral"`` (default) makes the spectrum the
                continuous transform; ``"dft"`` divides it by ``dt``, like the
                discrete transform of the samples. Time synthesis gives the
                same traces with either.

        Returns:
            A dimensionless ``SampledWavelet``.

        Raises:
            ValueError: For constant, step and sine functions, which have no
                finite spectrum, or ``dt`` given for a ``sampled`` function.
        """

        if normalization not in {"dft", "integral"}:
            raise ValueError("normalization must be 'dft' or 'integral'")
        if self.kind == "sampled":
            if dt is not None:
                raise ValueError("A sampled function keeps its recording's dt")
            w = cast(SampledWavelet, self.wavelet)
            return SampledWavelet(
                self.amplitude * w.samples,
                dt=w.dt,
                t0=w.t0 + cast(float, self.delay),
                normalization=w.normalization,
            )
        if self.kind not in {"ricker", "gaussian"}:
            raise ValueError(
                f"A {self.kind} TimeFunction has no finite spectrum to use as a wavelet"
            )
        return _PulseWavelet(self, dt=dt, normalization=normalization)

    def evaluate(self, time: Any, *, derivative: int = 0) -> np.ndarray:
        """Evaluate the value or first/second derivative of the interpolant."""
        derivative = _count(derivative, "derivative")
        if derivative > 2:
            raise ValueError("Only derivatives 0, 1 and 2 are supported")
        if is_quantity(time):
            time = time.to("s").magnitude
        t = np.asarray(time, dtype=float)
        if not np.isfinite(t).all():
            raise ValueError("time must be finite")
        if self.kind == "sampled":
            return self.amplitude * self._evaluate_sampled(t, derivative)
        t = t - cast(float, self.delay)
        if self.kind == "constant":
            value = np.ones_like(t) if derivative == 0 else np.zeros_like(t)
        elif self.kind == "step":
            if derivative:
                raise ValueError(
                    "Step derivatives are impulsive; use a smooth source function"
                )
            value = (t >= 0).astype(float)
        elif self.kind == "sine":
            rate = 2 * np.pi * cast(float, self.frequency)
            value = rate**derivative * np.sin(rate * t + derivative * np.pi / 2)
        elif self.kind == "gaussian":
            q = t / cast(float, self.width)
            value = np.exp(-0.5 * q**2)
            if derivative == 1:
                value = -q / cast(float, self.width) * value
            elif derivative == 2:
                value = (q**2 - 1) / cast(float, self.width) ** 2 * value
        else:
            rate = (np.pi * cast(float, self.frequency)) ** 2
            q = rate * t**2
            value = np.exp(-q)
            if derivative == 0:
                value = (1 - 2 * q) * value
            elif derivative == 1:
                value = 2 * rate * t * (2 * q - 3) * value
            else:
                value = 2 * rate * (12 * q - 4 * q**2 - 3) * value
        return self.amplitude * value

    @cached_property
    def _sample_spline(self) -> Any:
        """Build the C4 interpolant once in dimensionless recording coordinates."""
        from scipy.interpolate import make_interp_spline

        w = self.wavelet
        assert w is not None
        clamp = [(1, 0.0), (2, 0.0)]
        return make_interp_spline(
            np.arange(len(w.samples)), w.samples, k=5, bc_type=(clamp, clamp)
        )

    def _evaluate_sampled(self, time: np.ndarray, derivative: int) -> np.ndarray:
        w = self.wavelet
        assert w is not None
        if derivative and any(_loud_ends(w.samples, SAMPLED_END_TOLERANCE)):
            raise ValueError(
                "Sampled source derivatives require end samples within "
                f"{SAMPLED_END_TOLERANCE:g} of the peak magnitude; use "
                "TimeFunction.sampled(wavelet) or wavelet.tapered()"
            )
        first = w.t0 + cast(float, self.delay)
        last = len(w.samples) - 1
        q = (time - first) / w.dt
        eps = 64 * np.finfo(float).eps
        inside = ((time >= first) | (q >= -eps)) & (
            (time <= first + last * w.dt) | (q <= last + eps * (last + 1))
        )
        q = np.clip(q, 0, last)
        nearest = np.rint(q)
        at_knot = (time == first + nearest * w.dt) | (
            np.abs(q - nearest) <= eps * np.maximum(1, q)
        )
        q = np.where(at_knot, nearest, q)
        value = self._sample_spline(q, nu=derivative) / w.dt**derivative
        if derivative == 0:
            value = np.where(at_knot, w.samples[nearest.astype(np.intp)], value)
        else:
            value = np.where((q == 0) | (q == last), 0.0, value)
        return np.where(inside, value, 0.0)

    def _quiet_limit(self, derivative: int) -> float:
        """Largest magnitude of the checked channel that counts as quiet."""
        rate = (
            2 * np.pi * cast(float, self.frequency)
            if self.frequency is not None
            else (1 / self.width if self.width is not None else 1)
        )
        scale = abs(self.amplitude)
        if self.wavelet is not None:
            rate = 1 / self.wavelet.dt
            scale *= np.max(np.abs(self.wavelet.samples))
        return float(SAMPLED_END_TOLERANCE * scale * rate**derivative)

    def _quiet_offset(self, derivative: int) -> float:
        """Seconds before a Ricker or Gaussian peak beyond which the channel is quiet."""
        delay = cast(float, self.delay)
        limit = self._quiet_limit(derivative)
        period = (
            1 / cast(float, self.frequency)
            if self.kind == "ricker"
            else cast(float, self.width)
        )

        def loud(offset: Any) -> Any:
            # The waveform at `offset` seconds before its peak.
            return np.abs(self.evaluate(delay - offset, derivative=derivative)) > limit

        grid = np.linspace(0.0, 20 * period, 4001)
        noisy = np.nonzero(loud(grid))[0]
        if noisy.size == 0:
            return 0.0
        low, high = grid[noisy[-1]], grid[min(noisy[-1] + 1, grid.size - 1)]
        for _ in range(60):
            middle = 0.5 * (low + high)
            if loud(np.asarray(middle)):
                low = middle
            else:
                high = middle
        return float(high)

    def minimum_delay(
        self, start: float | Quantity = 0.0, *, derivative: int = 0
    ) -> float | None:
        """Smallest source delay, in seconds, that is quiet at ``start``.

        This is the delay ``require_quiet_start`` accepts for a Ricker or
        Gaussian waveform (its value, or the given derivative, within
        ``SAMPLED_END_TOLERANCE`` of the peak), rounded up to four significant
        digits. Other waveforms return None.
        """
        if self.kind not in {"ricker", "gaussian"}:
            return None
        start = _scalar_in_units(start, "s", "start")
        minimum = start + self._quiet_offset(derivative)
        if minimum <= 0:
            return minimum
        unit = 10 ** (math.floor(math.log10(minimum)) - 3)
        return float(f"{math.ceil(minimum / unit) * unit:.4g}")

    def require_quiet_start(
        self,
        time: float | Quantity,
        *,
        derivative: int = 0,
        source: str = "Transient source",
    ) -> None:
        """Reject an initial load inconsistent with the backend's zero state.

        The waveform (or the checked derivative, scaled by its angular rate)
        must be within ``SAMPLED_END_TOLERANCE`` of the peak amplitude at
        ``time``, the same bound that treats sampled-wavelet ends as quiet. A
        Ricker delayed by ``1.2 / f`` starts at about ``2e-5`` of its peak.
        """
        start = _scalar_in_units(time, "s", "start")
        value = abs(float(self.evaluate(start, derivative=derivative)))
        limit = self._quiet_limit(derivative)
        if value <= limit:
            return
        delay = cast(float, self.delay)
        channel = ("value", "first derivative", "second derivative")[derivative]
        if self.wavelet is not None:
            first = self.wavelet.t0 + delay
            guidance = (
                f"Start before the first sample at {first:.9g} s or increase the delay."
            )
        elif self.kind in {"constant", "sine"}:
            guidance = "Use a waveform with a quiet onset."
        else:
            minimum = self.minimum_delay(start, derivative=derivative)
            guidance = "Decrease time.start or increase the source delay" + (
                "." if minimum is None else f": use delay >= {minimum:.4g} s."
            )
        raise ValueError(
            f"{source} must be initially quiet for a fresh transient run. "
            f"At time.start={start:.9g} s, the {self.kind} waveform's {channel} "
            f"has magnitude {value:.6g}, above the limit {limit:.6g}. "
            f"The source delay is {delay:.9g} s. {guidance}"
        )

    def to_fs(self) -> dict:
        result = {
            "kind": self.kind,
            "amplitude": float(self.amplitude),
            "delay": contract_quantity(float(self.delay), "s"),
        }
        for key, units in (("frequency", "Hz"), ("width", "s")):
            if getattr(self, key) is not None:
                result[key] = contract_quantity(float(getattr(self, key)), units)
        if self.wavelet is not None:
            result.update(
                samples=self.wavelet.samples.tolist(),
                dt=contract_quantity(self.wavelet.dt, "s"),
                t0=contract_quantity(self.wavelet.t0, "s"),
            )
        return result

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> TimeFunction:
        data = _fields(
            data,
            {"kind", "amplitude", "delay", "frequency", "width", "samples", "dt", "t0"},
            "Time.source",
        )
        data = contract_values(data, _TIME_FUNCTION_CONTRACT_UNITS)
        if data.get("kind") == "sampled":
            if not {"samples", "dt"} <= data.keys():
                raise ValueError("Sampled sources require samples and dt")
            data["wavelet"] = SampledWavelet(
                data.pop("samples"), dt=data.pop("dt"), t0=data.pop("t0", 0.0)
            )
        elif {"samples", "dt", "t0"} & data.keys():
            raise ValueError("samples, dt and t0 are only used by sampled sources")
        return cls(**{"kind": "constant", **data})


@cache
def _quiet_onset(kind: str) -> float:
    """Quiet-onset delay in Ricker periods or Gaussian widths.

    The smallest delay at which a unit pulse's value and first two
    derivatives pass ``require_quiet_start`` at time zero, rounded up to 0.01.
    """
    pulse = (
        TimeFunction("ricker", frequency=1.0)
        if kind == "ricker"
        else TimeFunction("gaussian", width=1.0)
    )
    offset = max(pulse._quiet_offset(derivative) for derivative in (0, 1, 2))
    return math.ceil(round(offset * 100, 9)) / 100


@dataclass(frozen=True)
class CheckpointSchedule:
    """Rank-local checkpoint cadence; zero disables checkpoint writes.

    Relative paths resolve below the result directory. Preserve every rank's
    checkpoint and PML sidecar together when copying a restart directory.
    The directory keeps only the latest checkpoint: each one replaces the
    previous (implicit ``transient_state_S*.h5`` with its manifests, explicit
    ``explicit_state.h5``). Copy the directory to keep an earlier state.
    """

    stride: int = 0
    path: str | Path = "checkpoints"

    def __post_init__(self) -> None:
        _count(self.stride, "checkpoint.stride")
        _path(self.path, "checkpoint.path")

    def to_fs(self) -> dict:
        return {"stride": int(self.stride), "path": str(self.path)}

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> CheckpointSchedule:
        return cls(**_fields(data, {"stride", "path"}, "Time.checkpoint"))


@dataclass(frozen=True, init=False)
class TimeOutput(UnitInputs, _LegacyTimeOutputAPI):
    """Output at selected physical times, a physical interval, or step stride.

    Specify at most one of ``times``, ``interval`` and ``stride``. Intervals
    and strides include the initial state. ``times`` selects only listed
    samples. Automatic alignment uses the nearest step or regular stride;
    ``align="exact"`` requires the requested physical cadence.
    """

    _unit_inputs = {"interval": "time", "times": "time"}

    stride: int | None = None
    interval: float | None = None
    times: tuple[float, ...] | None = None
    align: str = "auto"
    _legacy: _LegacyTimeOutputOptions = field(init=False, repr=False)

    def __init__(
        self,
        stride: int | None = None,
        interval: float | None = None,
        times: tuple[float, ...] | None = None,
        *legacy_args: Any,
        align: str = "auto",
        **deprecated: Any,
    ) -> None:
        object.__setattr__(self, "stride", stride)
        object.__setattr__(self, "interval", interval)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "align", align)
        self._set_legacy_options(
            _deprecated_time_output_options(legacy_args, deprecated)
        )
        self.__post_init__()

    def _set_legacy_options(self, options: _LegacyTimeOutputOptions) -> None:
        if options.write_initial is not None and not isinstance(
            options.write_initial, bool
        ):
            raise TypeError("write_initial must be boolean")
        if options.shard_samples is not None:
            _count(options.shard_samples, "output.shard_samples", 1)
        if options.rate_operator is not None and not isinstance(
            options.rate_operator, bool
        ):
            raise TypeError("rate_operator must be boolean")
        object.__setattr__(self, "_legacy", options)

    def __post_init__(self) -> None:
        if sum(v is not None for v in (self.stride, self.interval, self.times)) > 1:
            raise ValueError("Specify only one of output stride, interval or times")
        if self.stride is None and self.interval is None and self.times is None:
            object.__setattr__(self, "stride", 1)
        if self.align not in {"auto", "exact"}:
            raise ValueError("Output alignment must be 'auto' or 'exact'")
        if self.stride is not None:
            _count(self.stride, "output.stride", 1)
        if self.interval is not None:
            interval = _scalar_in_units(self.interval, "s", "output.interval")
            if interval <= 0:
                raise ValueError("output.interval must be positive")
            object.__setattr__(self, "interval", interval)
        if self.times is not None:
            times = tuple(_scalar_in_units(v, "s", "output.times") for v in self.times)
            if not times or any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("output.times must be nonempty, unique and increasing")
            object.__setattr__(self, "times", times)

    def _cadence(self, time: TimeIntegration, *, legacy: bool = False) -> Any:
        """Validate alignment without allocating the complete output grid."""

        exact = (
            legacy or self._legacy.write_initial is not None or self.align == "exact"
        )

        def aligned(value: float, origin: float = 0.0) -> int:
            n = value / cast(float, time.dt)
            if not math.isfinite(n) or abs(n) > 999_999_999_999:
                raise ValueError("Output step exceeds the supported range")
            if exact and abs(n - round(n)) > _time_grid_tolerance(
                value, cast(float, time.dt), origin
            ):
                raise ValueError(
                    "Output times and interval must align with the integration grid"
                )
            return math.floor(n + 0.5)

        steps: np.ndarray | range
        elapsed = time.end - time.start
        # For a deferred CFL clock Sauce checks the final step-sized cap.
        step = time.dt or elapsed
        tolerance = step * _time_grid_tolerance(elapsed, step, time.start)
        if self.times is not None and (
            self.times[0] < time.start - tolerance
            or self.times[-1] > time.end + tolerance
        ):
            raise ValueError("Output times must lie within the integration interval")
        if time.dt is None:
            return ()  # The solver validates alignment once it knows the mesh CFL.
        if self.times is not None:
            steps = np.asarray(
                [aligned(t - time.start, time.start) for t in self.times],
                dtype=np.int64,
            )
            if exact and (np.any(steps < 0) or np.any(steps > time.steps)):
                raise ValueError(
                    "Output times must lie within the integration interval"
                )
            steps = np.clip(steps, 0, time.steps)
        else:
            dt = cast(float, time.dt)
            if self.interval is not None and self.interval < dt * (
                1 - _time_grid_tolerance(self.interval, dt)
            ):
                raise ValueError(
                    f"TimeOutput interval {self.interval:.6g} s is shorter than the "
                    f"integration step dt = {dt:.6g} s; use interval >= {dt:.6g} s, "
                    "or a smaller dt (TimeIntegration dt or period_error)"
                )
            stride = (
                aligned(self.interval)
                if self.interval is not None
                else (self.stride or 1)
            )
            stride = max(1, stride)
            steps = range(stride, time.steps + 1, stride)
        return steps

    def validate(self, time: TimeIntegration, *, legacy: bool = False) -> None:
        """Check this schedule against an integration grid without allocating it."""
        self._cadence(time, legacy=legacy)

    def steps(self, time: TimeIntegration, *, legacy: bool = False) -> np.ndarray:
        """Return the selected completed step indices."""
        if time.dt is None:
            raise ValueError("The solver resolves the CFL timestep during mesh setup")
        legacy = legacy or self._legacy.write_initial is not None
        steps = self._cadence(time, legacy=legacy)
        endpoints = [time.steps] if legacy else []
        if self._legacy.write_initial is not False and (legacy or self.times is None):
            endpoints.append(0)
        return np.unique(np.concatenate((steps, endpoints))).astype(np.int64)

    def to_fs(self, *, legacy: bool = False) -> dict:
        payload: dict[str, Any] = {}
        if legacy or self._legacy.write_initial is not None:
            payload["write_initial"] = self._legacy.write_initial is not False
        if self.align != "auto" and not legacy:
            payload["align"] = self.align
        if self.times is not None:
            payload["times"] = contract_quantity(list(self.times), "s")
        elif self.interval is not None:
            payload["interval"] = contract_quantity(float(self.interval), "s")
        else:
            payload["stride"] = int(self.stride or 1)
        if self._legacy.shard_samples is not None:
            payload["shard_samples"] = int(self._legacy.shard_samples)
        if self._legacy.rate_operator is not None:
            payload["rate_operator"] = self._legacy.rate_operator
        return payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> TimeOutput:
        fields = _fields(
            data,
            {"stride", "interval", "times", "align", *_TIME_OUTPUT_ARGS},
            "Time.output",
        )
        fields = contract_values(fields, {"interval": "s", "times": "s"})
        options = {
            name: fields.pop(name) for name in _TIME_OUTPUT_ARGS if name in fields
        }
        schedule = cls(**fields)
        schedule._set_legacy_options(_LegacyTimeOutputOptions(**options))
        return schedule


def _schedule_quanta(
    start: float, schedules: Iterable[tuple[TimeOutput, bool]]
) -> dict:
    """Find the common physical lattice of preferred and exact output times."""
    preferred = exact = Fraction(0)
    rounded_start = Fraction(format(start, ".15g"))
    for schedule, legacy in schedules:
        if schedule.interval is not None:
            offsets = [schedule.interval]
        else:
            offsets = []
            for t in schedule.times or ():
                seconds = t - start
                # Remove clock roundoff before the GCD, within the solver's
                # alignment tolerance for the actual offset.
                rounded = float(Fraction(format(t, ".15g")) - rounded_start)
                if math.isclose(rounded, seconds, rel_tol=_GRID_RTOL):
                    seconds = rounded
                offsets.append(seconds)
        for seconds in offsets:
            if seconds <= 0:
                continue
            offset = Fraction(format(seconds, ".15g"))
            for is_exact in (
                (False, True) if legacy or schedule.align == "exact" else (False,)
            ):
                value = exact if is_exact else preferred
                divisor = Fraction(
                    math.gcd(
                        value.numerator * offset.denominator,
                        offset.numerator * value.denominator,
                    ),
                    value.denominator * offset.denominator,
                )
                if is_exact:
                    exact = divisor
                else:
                    preferred = divisor
    return {"preferred": float(preferred), "exact": float(exact)}


def _aligned_timestep(
    cap: float, quanta: Mapping[str, float], window: float
) -> float | None:
    """Find the largest step within the 10% budget that divides outputs and window.

    Preferred outputs only take a step that also divides the window, so the
    run reaches ``end``; exact output times fall back to a step that divides
    them alone. Returns None when no step qualifies, so the caller keeps its
    automatic grid, which divides the window.
    """
    span = Fraction(format(window, ".15g"))

    def within_budget(quantum: Fraction) -> float | None:
        ratio = float(quantum) / cap
        count = max(1, round(ratio) if _grid_integer(ratio) else math.ceil(ratio))
        candidate = min(cap, float(quantum) / count)
        return candidate if candidate >= 0.9 * cap else None

    for key in ("preferred", "exact"):
        if quanta[key] <= 0:
            continue
        quantum = Fraction(format(quanta[key], ".15g"))
        common = Fraction(
            math.gcd(
                quantum.numerator * span.denominator,
                span.numerator * quantum.denominator,
            ),
            quantum.denominator * span.denominator,
        )
        for value in (common, quantum) if key == "exact" else (common,):
            candidate = within_budget(value)
            if candidate is not None:
                return candidate
    if quanta["exact"] > 0:
        raise ValueError(
            "Exact output times require a compatible dt within 10% of the timestep cap"
        )
    return None
