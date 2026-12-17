# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Wavefield reconstruction inversion (WRI) as a view of an imaging problem.

``problem.wri(penalty)`` returns a :class:`WRIProblem`: the same controls,
observed data, frequencies, regularization and workflows as ordinary FWI, with
Sauce's ``fwi_operator`` action ``wri`` as the objective. For every source and
frequency Sauce reconstructs the wavefield that balances the wave equation
against the data and returns the objective and its reduced model gradient.
Each action is one job over all frequencies of the view.

``penalty`` is the dimensionless weight of wave-equation violations relative to
the data misfit (van Leeuwen and Herrmann's convention): the SDK objective is

    J = (penalty / scale) * P(u) + D(u),   minimized over the wavefields u,

with ``P`` Sauce's PDE energy (centered: relative to the forward solution) and
``D`` the data misfit. ``scale`` is calibrated once per problem so that, at the
starting model, ``penalty = 1`` makes the two terms equal. Sauce minimizes
``P + lambda * D`` with ``lambda = scale / penalty``: the same wavefields, and
``lambda * J``. Larger penalties hold the wavefields closer to the wave
equation, towards FWI.

The objective is divided by a fixed divisor ``lambda * sum_f w_f E_f`` with
``E_f`` the observed-data energy at frequency ``f`` (in data-scale units) and
``w_f`` the frequency weights, so the data term is ``D / sum_f w_f E_f`` at
every penalty. The SDK calibrates ``E_f`` once per observation setup with a
cheap job that solves nothing, and pins the divisor per stage, so the
objective does not change scale during line searches. FWI checkpoints record
``E_f`` and ``scale``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._artifacts import ControlVectorFile, unqualified_block_name
from ._backend import fingerprint, reduce_covectors
from .controls import ControlState, ControlVector
from .jobs import FWIOperatorJob
from .misfit import Comparison, Loss, Normalization
from .operators import Normal
from .problem import ImagingProblem, _vector_from_file

__all__ = ["WRIBalance", "WRILinearization", "WRIProblem", "WRIReport"]

_CURVATURES = ("metric_frozen", "exact_gn", "fixed_wavefield", "joint_schur")
_CENTERED_CURVATURES = ("metric_frozen", "exact_gn")
_FORMULATIONS = ("centered", "original")
_MATERIAL_KINDS = frozenset({"profile", "grid"})
# Simulated/residual-stage hooks Sauce compiles into point-local WRI observation rows.
_LOCAL_HOOKS = frozenset(
    {
        "component_scale",
        "frequency_weight",
        "offset_power",
        "offset_taper",
        "trace_mask",
        "trace_weight",
        "source_spectrum_correction",
    }
)
_CAPABILITY = "imaging.wri"
_CACHE_SIZE = 8
# Scale calibration: objective-only evaluations at the starting model until the
# PDE share is within this distance of one half; Sauce data weights move by at
# most _SCALE_STEP per evaluation, starting from one solver unit.
_SCALE_SHARE_TOLERANCE = 0.05
_SCALE_EVALUATIONS = 8
_SCALE_STEP = 100.0
_NO_JACOBIAN = (
    "WRI has no data-space Jacobian: its curvature is the reduced normal "
    "lin.normal (scipy-compatible LinearOperator), used by im.GaussNewton and "
    "im.NewtonCG"
)


def _positive(value: Any, name: str) -> float:
    """Return a finite positive float; dimensionless Pint quantities are accepted."""

    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive number, not a bool")
    if hasattr(value, "to") and hasattr(value, "magnitude"):
        value = value.to("dimensionless").magnitude
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive (got {value!r})")
    return number


def _data_scale(value: Any) -> Any:
    if isinstance(value, str):
        if value.strip().lower() != "auto":
            raise ValueError(
                f"problem.wri(): data_scale must be 'auto' or a positive number (got {value!r})"
            )
        return "auto"
    return _positive(value, "problem.wri(): data_scale")


def _frequency_key(value: Any) -> str:
    z = complex(value)
    return f"{z.real!r},{z.imag!r}"


def _strings(value: Any) -> List[str]:
    """Return an HDF5 string attribute as a list of Python strings."""

    if value is None:
        return []
    items = np.atleast_1d(np.asarray(value)).reshape(-1)
    return [v.decode() if isinstance(v, bytes) else str(v) for v in items]


def _read_task_report(path: Path) -> Dict[str, Any]:
    """Read one task's WRI objective artifact (``/value``, ``/pde_objective``, ...)."""

    import h5py

    report: Dict[str, Any] = {}
    with h5py.File(path, "r") as h5:
        for name in (
            "value",
            "pde_objective",
            "reference_pde_objective",
            "objective_normalization",
            "observed_energy",
            "penalty",
        ):
            if name in h5:
                report[name] = float(np.asarray(h5[name][()]).reshape(-1)[0])
        if "data_scales" in h5:
            dataset = h5["data_scales"]
            values = np.asarray(dataset[()], dtype=float).reshape(-1)
            components = _strings(dataset.attrs.get("components"))
            units = _strings(dataset.attrs.get("units"))
            groups = _strings(dataset.attrs.get("receiver_groups"))
            report["data_scales"] = [
                {
                    "component": components[i] if i < len(components) else str(i),
                    "scale": float(scale),
                    **({"units": units[i]} if i < len(units) else {}),
                    **({"receiver_group": groups[i]} if i < len(groups) else {}),
                }
                for i, scale in enumerate(values)
            ]
            policy = _strings(dataset.attrs.get("policy"))
            if policy:
                report["data_scale_policy"] = policy[0]
    return report


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WRIReport:
    """Objective decomposition of one WRI evaluation (weighted over frequencies).

    ``value = pde + data``: ``pde`` is ``penalty / scale`` times the
    PDE-residual energy of the reconstructed wavefields (centered: relative
    to the ordinary forward solution), ``data`` their data misfit, both
    divided by ``sum_f w_f E_f`` (``E_f`` the observed energy).
    ``normalization`` is Sauce's divisor ``solver_penalty * sum_f w_f E_f``.
    ``relative_data_residual`` is ``|P u - d| / |d|`` of the reconstructed
    wavefields: near zero means they fit the data, the FWI residual that
    they stay at the forward solution. ``tasks`` holds the per-frequency
    values and Sauce's data scales.
    """

    value: float
    pde: float
    data: float
    penalty: float
    normalization: float
    formulation: str
    frequencies: Tuple[Any, ...]
    weights: Tuple[float, ...]
    reference_pde: Optional[float] = None
    scale: Optional[float] = None
    tasks: Tuple[Mapping[str, Any], ...] = field(default=(), repr=False)

    @property
    def solver_penalty(self) -> Optional[float]:
        """Return Sauce's data weight ``scale / penalty`` of this evaluation."""

        return None if self.scale is None else self.scale / self.penalty

    @property
    def relative_data_residual(self) -> float:
        """Return ``|P u - d| / |d|`` over all frequencies (penalty independent)."""

        return math.sqrt(max(2.0 * self.data, 0.0))

    @property
    def pde_fraction(self) -> float:
        """Return the PDE share ``pde / value`` of the objective."""

        return self.pde / self.value if self.value > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible mapping of the report."""

        return {
            "value": self.value,
            "pde": self.pde,
            "data": self.data,
            "reference_pde": self.reference_pde,
            "penalty": self.penalty,
            "scale": self.scale,
            "solver_penalty": self.solver_penalty,
            "normalization": self.normalization,
            "formulation": self.formulation,
            "relative_data_residual": self.relative_data_residual,
            "frequencies": [str(f) for f in self.frequencies],
            "weights": list(self.weights),
            "tasks": [dict(task) for task in self.tasks],
        }


@dataclass(frozen=True)
class WRIBalance:
    """PDE/data split of the WRI objective for several penalties at one model.

    Index or iterate it for the :class:`WRIReport` of each penalty; the
    array properties line up with :attr:`penalties`. A small penalty lets
    the wavefields fit the data at the cost of PDE residual: the relative
    data residual falls towards zero. A large penalty holds them at the
    forward solution: the data residual rises to the FWI residual and the
    objective to the normalized FWI misfit. ``penalty = 1`` balances the two
    terms at the starting model.
    """

    reports: Tuple[WRIReport, ...]

    def __len__(self) -> int:
        return len(self.reports)

    def __iter__(self) -> Iterator[WRIReport]:
        return iter(self.reports)

    def __getitem__(self, index: int) -> WRIReport:
        return self.reports[index]

    @property
    def penalties(self) -> np.ndarray:
        return np.array([r.penalty for r in self.reports])

    @property
    def values(self) -> np.ndarray:
        return np.array([r.value for r in self.reports])

    @property
    def pde(self) -> np.ndarray:
        return np.array([r.pde for r in self.reports])

    @property
    def data(self) -> np.ndarray:
        return np.array([r.data for r in self.reports])

    @property
    def relative_data_residual(self) -> np.ndarray:
        return np.array([r.relative_data_residual for r in self.reports])

    @property
    def pde_fraction(self) -> np.ndarray:
        return np.array([r.pde_fraction for r in self.reports])

    def __repr__(self) -> str:
        header = (
            f"{'penalty':>10} {'objective':>12} {'pde':>12} {'data':>12} "
            f"{'pde share':>10} {'data residual':>14}"
        )
        rows = [
            f"{r.penalty:>10.4g} {r.value:>12.4e} {r.pde:>12.4e} {r.data:>12.4e} "
            f"{r.pde_fraction:>10.3f} {r.relative_data_residual:>14.3f}"
            for r in self.reports
        ]
        return "\n".join([header, *rows])


# ---------------------------------------------------------------------------
# shared store (calibration and evaluated points of one WRI problem family)
# ---------------------------------------------------------------------------


class _Store:
    """Calibration and evaluated points shared by a WRI problem and its views.

    Observed energies (per calibration key and frequency) and penalty scales
    (per calibration key, frequencies and starting model) are persisted under
    ``<workdir>/wri/calibration.json``, so a rerun reuses them without
    calibration jobs. ``root`` is the view ``problem.wri()`` returned; the
    scale is calibrated over its frequencies and shared by every stage view.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.path = self.directory / "calibration.json"
        self.energies: Dict[str, Dict[str, float]] = {}
        self.scales: Dict[str, Dict[str, Any]] = {}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text())
                self.energies = {
                    str(key): {str(f): float(e) for f, e in table.items()}
                    for key, table in dict(loaded.get("energies", {})).items()
                }
                self.scales = {
                    str(key): dict(entry)
                    for key, entry in dict(loaded.get("scales", {})).items()
                    if math.isfinite(float(entry["scale"]))
                }
            except (OSError, ValueError, AttributeError, KeyError, TypeError):
                self.energies, self.scales = {}, {}
        self.points: "OrderedDict[str, WRILinearization]" = OrderedDict()
        self.counter = 0
        self.root: Optional["WRIProblem"] = None
        self.calibration: Optional[Dict[str, Any]] = None

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "schema": "fs-sdk-wri-calibration-2",
                    "energies": self.energies,
                    "scales": self.scales,
                },
                indent=1,
                sort_keys=True,
            )
        )
        temporary.replace(self.path)

    def pin(self, key: str, energies: Mapping[str, float]) -> None:
        """Record energies (checkpoint restore); a different recorded value raises."""

        table = self.energies.setdefault(key, {})
        for frequency, value in energies.items():
            known = table.get(frequency)
            if known is not None and not math.isclose(known, value, rel_tol=1e-12):
                raise ValueError(
                    "the checkpoint's WRI calibration differs from this problem's: "
                    f"observed energy {value!r} at {frequency} Hz was {known!r}; "
                    "the observed data or its preprocessing changed"
                )
            table[frequency] = float(value)
        self.save()

    def remember(self, key: str, linearization: "WRILinearization") -> None:
        self.points[key] = linearization
        self.points.move_to_end(key)
        while len(self.points) > _CACHE_SIZE:
            self.points.popitem(last=False)

    def stage_directory(self, key: str) -> Path:
        self.counter += 1
        path = self.directory / key.split(":")[-1][:16] / f"{self.counter:04d}"
        path.mkdir(parents=True, exist_ok=True)
        return path


# ---------------------------------------------------------------------------
# linearization
# ---------------------------------------------------------------------------


@dataclass
class WRILinearization:
    """One WRI evaluation: objective, reduced gradient and curvature actions.

    ``normal`` is the reduced Gauss-Newton operator of the problem's
    ``curvature`` mode, a :class:`~frequensolve.imaging.operators.Normal`
    (scipy ``LinearOperator``); each product is one ``wri`` job over all
    frequencies. ``diagonal()`` is Sauce's fixed-wavefield GN diagonal, a
    preconditioner rather than the diagonal of ``normal``.
    """

    _reduced_curvature = True

    value: float
    gradient: ControlVector
    point: ControlVector
    state: ControlState
    job: FWIOperatorJob
    report: WRIReport
    fingerprint: str
    problem: Any = field(default=None, repr=False)
    support_masks: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _products: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _diagonal: Optional[ControlVector] = field(default=None, repr=False)

    @property
    def space(self) -> Any:
        return self.point.space

    @property
    def support(self) -> Any:
        return self.space.support

    @property
    def frequencies(self) -> List[Any]:
        return list(self.report.frequencies)

    @property
    def regularization_job(self) -> FWIOperatorJob:
        return self.job

    @property
    def normal(self) -> Normal:
        """Return the reduced Gauss-Newton operator (one job per product)."""

        self.problem._require_curvature("lin.normal")
        return Normal(self)

    @property
    def jacobian(self) -> Any:
        raise ValueError(f"lin.jacobian: {_NO_JACOBIAN}")

    def apply_normal(self, direction: Any, *, regularization: Any = None) -> Any:
        return self.apply_normal_batch([direction], regularization=regularization)[0]

    def apply_normal_batch(
        self, directions: Any, *, cache: bool = True, regularization: Any = None
    ) -> List[ControlVector]:
        """Apply the curvature to every direction; independent jobs run together."""

        problem = self.problem
        problem._require_curvature("lin.normal")
        if regularization is not None and not regularization.space.equivalent(
            self.space
        ):
            raise ValueError("regularization belongs to a different control space")
        vectors = []
        for value in directions:
            vector = (
                value
                if isinstance(value, ControlVector)
                else ControlVector(np.asarray(value, dtype=np.float64), self.space)
            )
            if not vector.space.equivalent(self.space):
                raise ValueError("direction belongs to a different control space")
            vectors.append(vector)
        keys = [fingerprint(direction=v.values) for v in vectors]
        pending = {}
        for key, vector in zip(keys, vectors):
            if key not in self._products and key not in pending:
                pending[key] = vector
        if pending:
            products = problem._apply_curvature(self, list(pending.values()))
            for key, product in zip(pending, products):
                if cache:
                    self._products[key] = product
                else:
                    pending[key] = product
        operator = (
            None
            if regularization is None
            else regularization.hessian_operator(self.point)
        )
        results = []
        for key, vector in zip(keys, vectors):
            values = (
                self._products[key]
                if key in self._products
                else np.asarray(pending[key], dtype=np.float64)
            )
            result = ControlVector(np.array(values, copy=True), self.space)
            if operator is not None:
                result = result + ControlVector(operator @ vector.values, self.space)
            results.append(result)
        return results

    def diagonal(self) -> ControlVector:
        """Return Sauce's fixed-wavefield Gauss-Newton diagonal (one job, memoized).

        It ignores the wavefield's response to the model, so it overestimates
        the reduced curvature; use it to precondition, not as ``diag(normal)``.
        """

        if self._diagonal is None:
            self._diagonal = self.problem._diagonal(self)
        return self._diagonal


# ---------------------------------------------------------------------------
# problem view
# ---------------------------------------------------------------------------


class WRIProblem:
    """WRI view of an :class:`~frequensolve.imaging.ImagingProblem`.

    Create it with ``problem.wri(penalty)``. It shares the problem's state,
    controls, observed data, frequencies, weights and simulation, and follows
    the same protocol (``linearize``/``value``/``gradient``/``restrict``/
    ``state``), so :class:`~frequensolve.imaging.FWI` and
    :class:`~frequensolve.imaging.Stage` work unchanged; ``Stage(penalty=)``
    changes the penalty per stage.

    Args:
        problem: The imaging problem (or a restricted view of it).
        penalty: Dimensionless weight of wave-equation violations relative to
            the data misfit. ``1`` makes the PDE and data terms equal at the
            starting model; larger values hold the wavefields closer to the
            wave equation (towards FWI), smaller ones let them fit the data,
            which makes the objective less prone to cycle skipping. Continuation
            increases it, e.g. ``Stage.bands(..., penalty=[0.1, 1, 10])``.
            :meth:`balance` reports the PDE/data split for candidate values.
        scale: Sauce data weight at ``penalty = 1`` (Sauce uses
            ``scale / penalty``). ``None`` (default) calibrates it once, at the
            first evaluation: objective-only jobs at the current (starting)
            model until the PDE share is one half (:attr:`calibration`). Pass
            a recorded value to skip the calibration.
        curvature: Gauss-Newton mode of :attr:`WRILinearization.normal`:
            ``"metric_frozen"`` (centered default, two extra solves per source
            and frequency) or ``"exact_gn"`` (four) for the centered
            formulation; ``"joint_schur"`` (original default) or
            ``"fixed_wavefield"`` (uncentered surrogates).
        formulation: ``"centered"`` (default) subtracts the PDE energy of the
            ordinary forward solution, so exact data give a zero objective and
            gradient; ``"original"`` keeps the uncentered objective.
        data_scale: ``"auto"`` (one solver unit per receiver component) or an
            explicit positive scale in the receivers' units. A calibrated
            ``scale`` absorbs it.
    """

    _accepts_stage_penalty = True
    _problem: ImagingProblem

    def __init__(
        self,
        problem: Any,
        penalty: Any = 1.0,
        *,
        curvature: Optional[str] = None,
        formulation: str = "centered",
        data_scale: Any = "auto",
        scale: Any = None,
        _store: Optional[_Store] = None,
    ) -> None:
        if isinstance(problem, WRIProblem):
            problem = problem._problem

        if not isinstance(problem, ImagingProblem):
            raise TypeError(
                "problem.wri() needs an ImagingProblem; "
                f"{type(problem).__name__} has its own objective"
            )
        if problem._pml_stage is not None:
            raise ValueError("problem.wri() cannot use an FWI PML stage snapshot")
        self._problem = problem
        self.penalty = _positive(penalty, "problem.wri(): penalty")
        formulation = str(formulation).strip().lower()
        if curvature is None:
            curvature = "joint_schur" if formulation == "original" else "metric_frozen"
        curvature = str(curvature).strip().lower()
        if curvature not in _CURVATURES:
            raise ValueError(
                f"problem.wri(): curvature must be one of {', '.join(_CURVATURES)} "
                f"(got {curvature!r})"
            )
        if formulation not in _FORMULATIONS:
            raise ValueError(
                "problem.wri(): formulation must be 'centered' or 'original' "
                f"(got {formulation!r})"
            )
        self.curvature = curvature
        self.formulation = formulation
        self.data_scale = _data_scale(data_scale)
        self._scale = (
            None if scale is None else _positive(scale, "problem.wri(): scale")
        )
        if _store is None:
            _store = _Store(problem.workdir / "wri")
            _store.root = self
        self._store = _store
        report = self.capabilities()
        if report["errors"]:
            raise ValueError(
                "problem.wri() cannot run this problem:\n- "
                + "\n- ".join(report["errors"])
            )

    # -- delegation -----------------------------------------------------------

    _DELEGATED = frozenset(
        {
            "name",
            "simulation",
            "site",
            "backend",
            "workdir",
            "cache",
            "misfit",
            "smoothing",
            "min_support",
            "weights",
            "frequencies",
            "observed_data",
            "observed_groups",
            "full_space",
            "space",
            "data_space",
            "patches",
            "kernel_derivative",
            "mechanism_scaling",
            "vector",
            "state_from",
            "is_authored",
            "simulation_at",
            "forward",
            "residual",
            "observed_vector",
            "save_state",
            "_misfit_payload",
            "_adopt_masks",
            "_ensure_registry",
            "_pin_mechanism_scaling",
        }
    )

    def __getattr__(self, name: str) -> Any:
        # Ordinary FWI actions (jacobian, normal, check, ...) are not WRI actions.
        if name in WRIProblem._DELEGATED:
            return getattr(self._problem, name)
        raise AttributeError(name)

    @property
    def problem(self) -> Any:
        """Return the underlying imaging problem view (ordinary FWI objective)."""

        return self._problem

    @property
    def state(self) -> Any:
        return self._problem.state

    @state.setter
    def state(self, value: Any) -> None:
        self._problem.state = value

    def __repr__(self) -> str:
        return (
            f"WRIProblem(name={self.name!r}, penalty={self.penalty:g}, "
            f"blocks={list(self.space.blocks)}, frequencies={self.frequencies})"
        )

    # -- identity and validation ----------------------------------------------

    def _settings(self) -> Dict[str, Any]:
        # The scale is verified and pinned by the FWI checkpoint record.
        return {
            "penalty": self.penalty,
            "formulation": self.formulation,
            "curvature": self.curvature,
            "data_scale": self.data_scale,
        }

    def identity(self) -> Dict[str, Any]:
        """Return the view identity: the problem's plus the WRI settings."""

        return {**self._problem.identity(), "wri": self._settings()}

    def _receiver_groups(self) -> List[str]:
        terms = self.misfit.objective_terms([g.name for g in self.observed_groups])
        return list(dict.fromkeys(term.receiver_group for term in terms))

    def capabilities(self) -> Dict[str, Any]:
        """Statically check the problem for WRI; nothing is submitted.

        Returns the problem's report with WRI errors added; ``ok`` is ``not errors``.
        """

        base = self._problem.capabilities()
        errors = list(base["errors"])
        warnings = list(base["warnings"])
        problem = self._problem
        simulation = problem.simulation
        prefix = "problem.wri()"
        if problem.patches is not None:
            errors.append(
                f"{prefix}: WRI runs on the full domain; remove patches= from the ImagingProblem"
            )
        dimension = getattr(simulation, "dimension", None)
        try:
            fractional = dimension is not None and float(dimension) != int(
                float(dimension)
            )
        except (TypeError, ValueError):
            fractional = False
        if fractional:
            errors.append(
                f"{prefix}: WRI does not support 2.5-D simulations (dimension "
                f"{dimension}); use a 2D or 3D simulation"
            )
        discretization = getattr(simulation, "discretization", None)
        method = str(
            (getattr(discretization, "extra", None) or {}).get("method", "DPG")
        )
        if method.strip().upper() != "DPG":
            errors.append(
                f"{prefix}: WRI reconstructs wavefields with the DPG Gram metric; the "
                f"simulation uses Discretization(method={method!r}): remove the method "
                "to use DPG"
            )
        for block in problem.full_space.resolved_blocks:
            if block.kind in _MATERIAL_KINDS:
                continue
            if block.kind == "mesh":
                errors.append(
                    f"{prefix}: control block {block.name!r} is mesh-supported; WRI "
                    "evaluates the model authored in the simulation, so use "
                    "im.DepthProfile or im.GridParameters"
                )
            else:
                errors.append(
                    f"{prefix}: WRI updates material controls only; remove "
                    f"{block.kind} block {block.name!r} from the controls"
                )
        if self.weights is not None and not any(w > 0 for w in self.weights):
            errors.append(f"{prefix}: at least one frequency weight must be positive")
        errors.extend(self._misfit_errors())
        errors.extend(self._receiver_errors())
        kernel = self.kernel_derivative
        if kernel is not None:
            if self.formulation != "centered":
                errors.append(
                    f"{prefix}: kernel_derivative (spectral windows) needs "
                    "formulation='centered'"
                )
            if isinstance(kernel.get("window"), Mapping):
                errors.append(
                    f"{prefix}: receiver-dependent kernel windows support FWI, not WRI; "
                    "use one polynomial window for all receivers"
                )
        if self.formulation == "original" and self.curvature in _CENTERED_CURVATURES:
            errors.append(
                f"{prefix}: curvature={self.curvature!r} belongs to the centered "
                "formulation; with formulation='original' use curvature='joint_schur' "
                "or 'fixed_wavefield'"
            )
        missing = self._missing_capability(_CAPABILITY)
        if missing:
            errors.append(missing)
        return {
            **base,
            "errors": errors,
            "warnings": warnings,
            "ok": not errors,
            "wri": self._settings(),
        }

    def _misfit_errors(self) -> List[str]:
        errors: List[str] = []
        misfit = self.misfit
        groups = {g.name: g for g in self.observed_groups}
        terms = misfit.objective_terms(list(groups))
        default = Normalization.from_value(None)
        for term in terms:
            label = f"receiver group {term.receiver_group!r}"
            loss = Loss.from_value(term.loss)
            comparison = Comparison.from_value(term.comparison)
            if loss.kind != "l2" or comparison.kind != "waveform":
                used = (
                    f"{loss.kind} loss"
                    if loss.kind != "l2"
                    else f"{comparison.kind} comparison"
                )
                errors.append(
                    "problem.wri(): WRI fits waveforms with a quadratic data penalty; "
                    f"use Misfit.l2() ({label} uses a {used})"
                )
            elif comparison.reliability is not None:
                errors.append(
                    "problem.wri(): WRI fits fixed waveforms; remove the predicted "
                    f"reliability from the comparison of {label}"
                )
            normalization = Normalization.from_value(term.normalization)
            if normalization != default:
                errors.append(
                    "problem.wri(): WRI scales the data with data_scale and calibrates "
                    f"its own objective normalization; remove the {normalization.kind} "
                    f"Normalization from {label}"
                )
            projection = misfit.projection_for(term.receiver_group)
            if projection.kind != "identity":
                errors.append(
                    f"problem.wri(): WRI penalizes recorded channels directly; remove "
                    f"the {projection.kind} receiver projection from {label}"
                )
            if float(term.weight) != 1.0:
                errors.append(
                    f"problem.wri(): WRI does not apply misfit term weights ({label} "
                    f"has weight {term.weight:g}); weight traces with "
                    "Preprocess.trace_weight or frequencies with weights="
                )
            if groups.get(term.receiver_group) is None or (
                groups[term.receiver_group].observed is None
            ):
                errors.append(
                    f"problem.wri(): {label} has no observed data; WRI fits recorded data"
                )
        dependent: List[str] = []
        for term in terms:
            hooks = [
                *misfit.preprocess,
                *misfit.group_preprocess.get(term.receiver_group, ()),
                *term.preprocess,
            ]
            for hook in hooks:
                kind = hook.kind
                if hook.stage == "observed":
                    continue
                if hook.stage not in {"simulated", "residual"}:
                    errors.append(
                        f"problem.wri(): WRI cannot represent {hook.stage} preprocessing "
                        f"({kind!r} on receiver group {term.receiver_group!r}): it couples "
                        "receivers, which the point-local data penalty cannot; remove it"
                    )
                elif kind not in _LOCAL_HOOKS:
                    errors.append(
                        f"problem.wri(): WRI does not support {hook.stage}-stage "
                        f"preprocessing {kind!r}; use component_scale, frequency_weight, "
                        "offset_power, offset_taper, trace_mask, trace_weight or "
                        "source_spectrum_correction"
                    )
                elif _source_dependent(hook):
                    dependent.append(kind)
        sampled = [
            g.name
            for g in self.simulation.acquisition.receiver_groups
            if g.name in set(self._receiver_groups())
            and getattr(g, "sampling", None) is not None
        ]
        if (dependent or sampled) and _multi_source_batches(self.simulation):
            reasons = [f"preprocessing {k!r}" for k in dict.fromkeys(dependent)] + [
                f"sparse receiver group {name!r}" for name in sampled
            ]
            errors.append(
                "problem.wri(): "
                + ", ".join(reasons)
                + " can differ between sources, so WRI must reconstruct one source "
                "at a time: set Acquisition(max_batch=1) on the simulation"
            )
        return errors

    def _receiver_errors(self) -> List[str]:
        from frequensolve.seismic.receivers import ReceiverFiber

        errors: List[str] = []
        selected = set(self._receiver_groups())
        for group in self.simulation.acquisition.receiver_groups:
            if group.name not in selected:
                continue
            if isinstance(getattr(group, "device", None), ReceiverFiber):
                errors.append(
                    f"problem.wri(): receiver group {group.name!r} averages along a "
                    "fiber gauge; WRI needs one physical sample per receiver row"
                )
            if (getattr(group, "extra", None) or {}).get("post_process"):
                errors.append(
                    f"problem.wri(): receiver group {group.name!r} records "
                    "post-processed fields; WRI penalizes the solved field itself"
                )
        return errors

    def _missing_capability(self, operation: str) -> Optional[str]:
        """Describe a missing catalog entry, or ``None``.

        Only a solver whose catalog advertises WRI entries (``imaging.wri*``)
        is held to it: older catalogs predate these names but run WRI.
        """

        query = getattr(self.site, "solver_capabilities", None)
        if not callable(query):
            return None
        from frequensolve.solver import solver_backend_selection

        try:
            report = query(**solver_backend_selection(self.simulation))
        except Exception:  # pragma: no cover - a failed query is reported by the site
            return None
        operations = None if report is None else report.operations
        if not operations or not any(
            op == _CAPABILITY or op.startswith(_CAPABILITY + ".") for op in operations
        ):
            return None
        if operation in operations:
            return None
        return (
            f"problem.wri(): the solver backend {report.backend!r} does not list "
            f"{operation!r} in its capability catalog; update Sauce"
        )

    def _require_curvature(self, action: str) -> None:
        """Fail before any curvature job the solver or the objective cannot run."""

        if self.kernel_derivative is not None:
            raise ValueError(
                f"{action}: windowed WRI (kernel_derivative) has no curvature action; "
                "use im.LBFGS"
            )
        missing = self._missing_capability(f"{_CAPABILITY}.curvature.{self.curvature}")
        if missing:
            raise ValueError(missing)

    def _check_workflow(self, kind: str, workflow: Any) -> None:
        """Reject workflow settings WRI cannot run, before any job (FWI/LSRTM hook)."""

        if kind == "LSRTM":
            raise ValueError(f"LSRTM needs a data-space Jacobian. {_NO_JACOBIAN}")
        if kind != "FWI":
            return
        from .workflows import _receiver_probe_request

        if workflow.patch_updates is not None:
            raise ValueError("FWI(patch_updates=...) is not supported by WRI")
        if workflow.uncertainty is not None:
            raise ValueError(
                "FWI(uncertainty=...) needs a Gaussian data likelihood; WRI's "
                "objective is not one"
            )
        if _receiver_probe_request(workflow.preconditioner) is not None:
            raise ValueError(
                "Diagonal(probes='receiver') reads receiver probes of an FWI "
                "linearization; WRI has none, use probes='rademacher'"
            )
        from .preconditioning import CoarseCorrection
        from .regularization import Diagonal

        # Stage(penalty=None) keeps the previous stage's penalty; stage views
        # are restricted from the workflow problem, so pin it on the stage.
        stages, penalty = [], self.penalty
        for stage in workflow.stages:
            if stage.penalty is None and penalty != self.penalty:
                stage = dataclasses.replace(stage, penalty=penalty)
            penalty = self.penalty if stage.penalty is None else stage.penalty
            stages.append(stage)
        workflow.stages = stages
        curvature_scaling = (
            isinstance(workflow.scaling, str) and workflow.scaling == "curvature"
        ) or isinstance(workflow.preconditioner, (Diagonal, CoarseCorrection))
        for index, stage in enumerate(workflow.stages):
            optimizer = (
                workflow.optimizer if stage.optimizer is None else stage.optimizer
            )
            kind_name = getattr(optimizer, "kind", None)
            needs_curvature = (
                kind_name in {"gauss_newton", "newton_cg"} or curvature_scaling
            )
            # Building a stage view validates its misfit and penalty (no jobs);
            # stages that change the controls are checked when they are built.
            view = stage.view(self) if stage.controls is None else None
            if needs_curvature and view is not None:
                view._require_curvature(f"stage {stage.label(index)!r}")

    # -- views ----------------------------------------------------------------

    def _view(self, problem: Any, penalty: Optional[float] = None) -> "WRIProblem":
        return WRIProblem(
            problem,
            self.penalty if penalty is None else penalty,
            curvature=self.curvature,
            formulation=self.formulation,
            data_scale=self.data_scale,
            scale=self._scale,
            _store=self._store,
        )

    def restrict(
        self,
        frequencies: Any = None,
        active: Any = None,
        *,
        penalty: Any = None,
        **kwargs: Any,
    ) -> "WRIProblem":
        """Return a stage view; ``penalty`` replaces the PDE weight (``None`` keeps it).

        Other arguments are those of :meth:`ImagingProblem.restrict`.
        """

        return self._view(
            self._problem.restrict(frequencies, active, **kwargs),
            None if penalty is None else _positive(penalty, "penalty"),
        )

    def with_penalty(self, penalty: Any) -> "WRIProblem":
        """Return this view with another penalty."""

        return self.restrict(penalty=penalty)

    def with_misfit(self, misfit: Any = None, *, loss: Any = None) -> "WRIProblem":
        return self.restrict(misfit=misfit, loss=loss)

    def with_controls(self, controls: Any, **kwargs: Any) -> "WRIProblem":
        """Return the WRI view of ``problem.with_controls(...)``, same settings."""

        return self._view(self._problem.with_controls(controls, **kwargs))

    def jacobian(self, v: Any = None) -> Any:
        raise ValueError(f"wri.jacobian(): {_NO_JACOBIAN}")

    # -- calibration ----------------------------------------------------------

    def _calibration_key(self) -> str:
        identity = self._problem.identity()
        ignored = {
            "active",
            "frequencies",
            "weights_override",
            "smoothing",
            "smoothing_override",
            "min_support",
            "min_support_override",
            "problem",
            "patches",
            "patch_selection",
        }
        return fingerprint(
            **{k: v for k, v in identity.items() if k not in ignored},
            wri_receiver_groups=self._receiver_groups(),
            wri_data_scale=self.data_scale,
        )

    def _weights(self) -> np.ndarray:
        weights = self.weights
        return (
            np.ones(len(self.frequencies))
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )

    def _energies(self) -> np.ndarray:
        """Return the observed energy of every view frequency, calibrating missing ones."""

        key = self._calibration_key()
        table = self._store.energies.get(key, {})
        missing = [f for f in self.frequencies if _frequency_key(f) not in table]
        if missing:
            job = self._job(
                "wri_calibration",
                missing,
                penalty=1.0,
                normalization_only=True,
                objective="calibration.h5",
            )
            self._run([job])
            table = self._store.energies.setdefault(key, {})
            for task, frequency in enumerate(missing, start=1):
                report = _read_task_report(job.report_file(task))
                energy = report.get("observed_energy")
                if energy is None or not math.isfinite(energy) or energy <= 0.0:
                    raise ValueError(
                        f"WRI calibration job {job.name!r} reports observed energy "
                        f"{energy!r} at {frequency} Hz; the observed data of the "
                        "selected receiver groups must be nonzero"
                    )
                table[_frequency_key(frequency)] = energy
            self._store.save()
        return np.array([table[_frequency_key(f)] for f in self.frequencies])

    def _normalization(self, penalty: float) -> float:
        divisor = float(
            self._solver_penalty(penalty) * np.dot(self._weights(), self._energies())
        )
        if not math.isfinite(divisor) or divisor <= 0.0:
            raise ValueError(
                "the WRI normalization (scale / penalty) * sum(weights * observed "
                "energy) must be finite and positive; check the frequency weights"
            )
        return divisor

    @property
    def normalization(self) -> float:
        """Return the pinned divisor ``(scale / penalty) * sum_f w_f E_f`` of this view.

        The first access runs one calibration job (observed data only, no
        solves) unless the observed energies of these frequencies are known,
        and calibrates :attr:`scale` unless it is known.
        """

        return self._normalization(self.penalty)

    def _solver_penalty(self, penalty: float) -> float:
        """Return Sauce's data weight for an SDK penalty."""

        return self.scale / penalty

    @property
    def scale(self) -> float:
        """Return Sauce's data weight at ``penalty = 1``, calibrating it if unknown.

        A calibrated scale is the Sauce data weight at which the PDE share
        of the objective is one half at the starting model, over the
        frequencies and weights of the problem ``problem.wri()`` was called
        on. It is computed once and shared by every stage view.
        """

        if self._scale is not None:
            return self._scale
        if self._store.calibration is None:
            root = self._store.root if self._store.root is not None else self
            root._calibrate_scale()
        assert self._store.calibration is not None
        return float(self._store.calibration["scale"])

    @property
    def calibration(self) -> Dict[str, Any]:
        """Return how :attr:`scale` was obtained: value, source, cost and samples.

        ``source`` is ``"explicit"``, ``"calibrated"`` (``evaluations``
        objective-only jobs in ``seconds``; ``samples`` lists the Sauce data
        weights tried with their PDE shares), ``"stored"`` (reused from
        ``calibration.json``) or ``"checkpoint"``.
        """

        if self._scale is not None:
            return {"scale": self._scale, "source": "explicit"}
        _ = self.scale  # calibrates on first access
        assert self._store.calibration is not None
        return dict(self._store.calibration)

    def _scale_key(self, state: ControlState) -> str:
        return fingerprint(
            calibration=self._calibration_key(),
            formulation=self.formulation,
            frequencies=[_frequency_key(f) for f in self.frequencies],
            weights=self._weights().tolist(),
            state=state.values,
            rule="pde_share_one_half",
        )

    def _calibrate_scale(self) -> None:
        """Find the Sauce data weight with PDE share one half at the current model.

        Objective-only jobs over this view's frequencies. The odds
        ``pde / data`` grow like the data weight at both ends of the range,
        so each step is a secant on the log odds against the log weight,
        bracketed once the share has crossed one half and limited to a factor
        of ``_SCALE_STEP``. It starts at one solver unit and approaches the
        crossing from above, where inexact inner solves cannot dominate the
        PDE residual; a share that rises again towards small weights means
        they do, and raises.
        """

        store = self._store
        problem = self._problem
        state = problem._state_at(None)
        key = self._scale_key(state)
        entry = store.scales.get(key)
        if entry is not None:
            store.calibration = {**entry, "source": "stored"}
            return
        started = time.perf_counter()
        energy = float(np.dot(self._weights(), self._energies()))
        problem._sync_simulation(state)
        samples: List[Tuple[float, float]] = []
        weight, best = 1.0, None
        for _ in range(_SCALE_EVALUATIONS):
            job = self._job(
                "wri_scale",
                self.frequencies,
                penalty=weight,
                normalization=weight * energy,
                objective="objective.h5",
            )
            self._run([job])
            value, pde = self._objective_split(self._task_records(job))
            share = pde / value if value > 0.0 else float("nan")
            if not math.isfinite(share):
                raise RuntimeError(
                    f"WRI scale calibration job {job.name!r} reports objective "
                    f"{value!r} and PDE energy {pde!r}; pass problem.wri(scale=...)"
                )
            samples.append((weight, share))
            _check_monotone_shares(samples)
            if abs(share - 0.5) <= _SCALE_SHARE_TOLERANCE:
                best = weight
                break
            weight = _next_scale_weight(samples)
        else:
            below = [s for s in samples if s[1] < 0.5]
            above = [s for s in samples if s[1] > 0.5]
            if not (below and above):
                raise RuntimeError(
                    "WRI scale calibration did not bracket a PDE share of one half "
                    f"in {_SCALE_EVALUATIONS} evaluations (data weight, share: "
                    + ", ".join(f"{w:.3g}, {s:.3f}" for w, s in samples)
                    + "); pass problem.wri(scale=...)"
                )
            best = _next_scale_weight(samples)
        entry = {
            "scale": float(best),
            "evaluations": len(samples),
            "seconds": round(time.perf_counter() - started, 3),
            "samples": [[w, s] for w, s in samples],
            "frequencies": [_frequency_key(f) for f in self.frequencies],
        }
        store.scales[key] = entry
        store.save()
        store.calibration = {**entry, "source": "calibrated"}

    def _checkpoint_record(self) -> Dict[str, Any]:
        """Return the stage's calibration, recorded in FWI checkpoints."""

        return {
            "kind": "wri",
            "penalty": self.penalty,
            "scale": self.scale,
            "formulation": self.formulation,
            "calibration": self._calibration_key(),
            "frequencies": [_frequency_key(f) for f in self.frequencies],
            "weights": self._weights().tolist(),
            "energies": self._energies().tolist(),
            "normalization": self.normalization,
        }

    def _restore_checkpoint_record(self, record: Optional[Mapping[str, Any]]) -> None:
        """Pin a checkpointed stage calibration; a changed stage raises."""

        if not isinstance(record, Mapping) or record.get("kind") != "wri":
            raise ValueError(
                "the checkpoint has no WRI stage calibration; it was written by "
                "another objective. Rerun with run(resume=False)"
            )
        changes = []
        if not math.isclose(float(record["penalty"]), self.penalty, rel_tol=1e-12):
            changes.append(f"penalty {record['penalty']!r} -> {self.penalty!r}")
        if record.get("formulation") != self.formulation:
            changes.append("formulation")
        if record.get("calibration") != self._calibration_key():
            changes.append("observed data, misfit or data scale")
        frequencies = [_frequency_key(f) for f in self.frequencies]
        if list(record.get("frequencies", [])) != frequencies:
            changes.append("frequencies")
        if not np.allclose(record.get("weights", []), self._weights(), rtol=1e-12):
            changes.append("frequency weights")
        recorded_scale = record.get("scale")
        if recorded_scale is None:
            changes.append("penalty convention (checkpoint has no WRI scale)")
        elif self._scale is not None and not math.isclose(
            float(recorded_scale), self._scale, rel_tol=1e-12
        ):
            changes.append(f"scale {recorded_scale!r} -> {self._scale!r}")
        if changes:
            raise ValueError(
                "the checkpointed WRI stage differs from the configured one ("
                + ", ".join(changes)
                + "); rerun with run(resume=False)"
            )
        self._store.pin(
            self._calibration_key(),
            dict(zip(frequencies, (float(e) for e in record["energies"]))),
        )
        if self._scale is None:
            assert recorded_scale is not None
            self._store.calibration = {
                "scale": float(recorded_scale),
                "source": "checkpoint",
            }

    # -- jobs -----------------------------------------------------------------

    def _job(
        self,
        kind: str,
        frequencies: Sequence[Any],
        *,
        penalty: float,
        objective: str,
        normalization: Optional[float] = None,
        normalization_only: bool = False,
        covector: Optional[str] = None,
        direction: Optional[Path] = None,
        diagonal: Optional[str] = None,
    ) -> FWIOperatorJob:
        problem = self._problem
        wri: Dict[str, Any] = {
            "penalty": penalty,
            "formulation": self.formulation,
            "data_scale": self.data_scale,
            "receiver_groups": self._receiver_groups(),
        }
        if normalization_only:
            wri["normalization_only"] = True
        else:
            wri["objective_normalization"] = normalization
        if direction is not None:
            wri["curvature"] = self.curvature
        if diagonal is not None:
            wri["diagonal"] = diagonal
        sensitivities = covector is not None
        return FWIOperatorJob(
            problem.backend.job_name(kind),
            problem.simulation,
            list(frequencies),
            action="wri",
            wri=wri,
            objective=objective,
            covector=covector,
            direction=direction,
            misfit=problem._misfit_payload,
            kernel_derivative=self.kernel_derivative,
            control_active=(
                [unqualified_block_name(name) for name in self.space.blocks]
                if sensitivities
                else None
            ),
        )

    def _run(self, jobs: Sequence[FWIOperatorJob]) -> None:
        problem = self._problem
        if len(jobs) == 1:
            problem.backend.run(jobs[0])
        else:
            problem.backend.run_many(jobs)
        for job in jobs:
            problem._check_tasks(job)

    def _task_records(self, job: FWIOperatorJob) -> List[Dict[str, Any]]:
        tasks = []
        for task, (frequency, weight) in enumerate(
            zip(job.f_list, self._weights().tolist()), start=1
        ):
            values = _read_task_report(job.report_file(task))
            if "value" not in values or not math.isfinite(values["value"]):
                raise RuntimeError(
                    f"WRI job {job.name!r} task {task} wrote no finite objective"
                )
            values.setdefault("pde_objective", float("nan"))
            tasks.append({"frequency": frequency, "weight": weight, **values})
        return tasks

    @staticmethod
    def _objective_split(tasks: Sequence[Mapping[str, Any]]) -> Tuple[float, float]:
        value = float(sum(t["weight"] * t["value"] for t in tasks))
        pde = float(sum(t["weight"] * t["pde_objective"] for t in tasks))
        return value, pde

    def _reports(
        self, job: FWIOperatorJob, penalty: float, divisor: float
    ) -> WRIReport:
        weights = self._weights()
        tasks = self._task_records(job)
        value, pde = self._objective_split(tasks)
        reference = (
            float(sum(t["weight"] * t["reference_pde_objective"] for t in tasks))
            if all("reference_pde_objective" in t for t in tasks)
            else None
        )
        return WRIReport(
            value=value,
            pde=pde,
            data=value - pde,
            penalty=penalty,
            normalization=divisor,
            formulation=self.formulation,
            frequencies=tuple(job.f_list),
            weights=tuple(weights.tolist()),
            reference_pde=reference,
            scale=self.scale,
            tasks=tuple(tasks),
        )

    def _covector(self, job: FWIOperatorJob) -> ControlVectorFile:
        """Return the frequency-reduced covector of a WRI job."""

        return reduce_covectors(job, self._weights().tolist())

    # -- actions --------------------------------------------------------------

    def linearize(self, v: Any = None, *, gradient: bool = True) -> WRILinearization:
        """Evaluate WRI at ``v`` (default: the current state); one job, all frequencies.

        The reduced gradient costs no extra solves, so it is always computed;
        ``gradient`` exists for protocol compatibility.
        """

        problem = self._problem
        state = problem._state_at(v)
        divisor = self.normalization
        key = fingerprint(**self.identity(), normalization=divisor, state=state.values)
        cached = self._store.points.get(key)
        if cached is not None:
            problem._adopt_masks(cached.support_masks)
            if cached.space.equivalent(self.space):
                self._store.points.move_to_end(key)
                return cached
        problem._sync_simulation(state)
        job = self._job(
            "wri",
            self.frequencies,
            penalty=self._solver_penalty(self.penalty),
            normalization=divisor,
            objective="objective.h5",
            covector="gradient.h5",
        )
        self._run([job])
        file = self._covector(job)
        if file.support:
            masks = {
                name: np.asarray(file.support_mask(name), dtype=bool)
                for name in self.space.blocks
            }
        else:
            masks = problem._fallback_masks(self.space)
        problem._adopt_masks(masks)
        space = self.space
        report = self._reports(job, self.penalty, divisor)
        result = WRILinearization(
            value=report.value,
            gradient=_vector_from_file(file, space)._as_gradient(),
            point=state.vector(space),
            state=state,
            job=job,
            report=report,
            fingerprint=key,
            problem=self,
            support_masks=masks,
        )
        self._store.remember(result.fingerprint, result)
        return result

    def value(self, v: Any = None) -> float:
        return self.linearize(v).value

    def gradient(self, v: Any = None) -> ControlVector:
        return self.linearize(v).gradient

    def normal(self, v: Any = None) -> Normal:
        return self.linearize(v).normal

    def _apply_curvature(
        self, linearization: WRILinearization, directions: Sequence[ControlVector]
    ) -> List[np.ndarray]:
        """Run one curvature job per direction (submitted together)."""

        problem = self._problem
        problem._sync_simulation(linearization.state)
        divisor = linearization.report.normalization
        jobs = []
        for direction in directions:
            directory = self._store.stage_directory(linearization.fingerprint)
            path = direction.to_file(native=True).write(directory / "direction.h5")
            jobs.append(
                self._job(
                    "wri_normal",
                    self.frequencies,
                    penalty=self._solver_penalty(self.penalty),
                    normalization=divisor,
                    objective="objective.h5",
                    covector="normal.h5",
                    direction=path,
                )
            )
        self._run(jobs)
        return [
            _vector_from_file(self._covector(job), linearization.space).values
            for job in jobs
        ]

    def _diagonal(self, linearization: WRILinearization) -> ControlVector:
        if self.kernel_derivative is not None:
            raise ValueError(
                "lin.diagonal(): windowed WRI (kernel_derivative) has no diagonal"
            )
        problem = self._problem
        problem._sync_simulation(linearization.state)
        job = self._job(
            "wri_diagonal",
            self.frequencies,
            penalty=self._solver_penalty(self.penalty),
            normalization=linearization.report.normalization,
            objective="objective.h5",
            covector="gradient.h5",
            diagonal="diagonal.h5",
        )
        self._run([job])
        space = linearization.space
        diagonal = space.zeros()
        for task, weight in enumerate(self._weights().tolist(), start=1):
            part = ControlVectorFile.read(job.diagonal_file(task), native=None)
            diagonal = diagonal + float(weight) * _vector_from_file(part, space)
        return diagonal

    def balance(self, penalties: Sequence[Any], v: Any = None) -> WRIBalance:
        """Report the PDE/data split for each penalty at ``v`` (default: current state).

        One objective-only job per penalty, submitted together; no gradient.
        Use it to choose penalties before an inversion: the relative data
        residual rises from near zero (data fitted, small penalties) to the
        FWI residual (large penalties); ``penalty = 1`` splits the objective
        evenly at the starting model.
        """

        values = [_positive(p, "balance penalty") for p in penalties]
        if not values:
            raise ValueError("wri.balance() needs at least one penalty")
        problem = self._problem
        state = problem._state_at(v)
        divisors = [self._normalization(p) for p in values]
        problem._sync_simulation(state)
        jobs = [
            self._job(
                "wri_balance",
                self.frequencies,
                penalty=self._solver_penalty(penalty),
                normalization=divisor,
                objective="objective.h5",
            )
            for penalty, divisor in zip(values, divisors)
        ]
        self._run(jobs)
        return WRIBalance(
            tuple(
                self._reports(job, penalty, divisor)
                for job, penalty, divisor in zip(jobs, values, divisors)
            )
        )

    def clear_cache(self) -> None:
        """Forget evaluated points (calibration is kept)."""

        self._store.points.clear()


def _logit(share: float) -> float:
    share = min(max(share, 1e-12), 1.0 - 1e-12)
    return math.log(share / (1.0 - share))


def _check_monotone_shares(samples: Sequence[Tuple[float, float]]) -> None:
    """Raise if the PDE share rises towards small data weights (inexact solves)."""

    ordered = sorted(samples)
    for (small, low), (large, high) in zip(ordered, ordered[1:]):
        if low > high + 0.02:
            raise RuntimeError(
                f"WRI scale calibration: the PDE share is {low:.3f} at Sauce data "
                f"weight {small:.3g} but {high:.3f} at {large:.3g}; the inner "
                "solves' tolerance dominates the PDE residual there. Tighten "
                "SolverConfig(tolerance=...) or pass problem.wri(scale=...)"
            )


def _next_scale_weight(samples: Sequence[Tuple[float, float]]) -> float:
    """Return the next Sauce data weight of the scale calibration (see there)."""

    weight, share = samples[-1]
    below = [s for s in samples if s[1] < 0.5]
    above = [s for s in samples if s[1] > 0.5]
    if below and above:
        low = max(below)
        high = min(above)
        span = math.log(high[0] / low[0])
        t = -_logit(low[1]) / (_logit(high[1]) - _logit(low[1]))
        return low[0] * math.exp(min(max(t, 0.1), 0.9) * span)
    slope = 1.0
    if len(samples) > 1:
        previous = samples[-2]
        distance = math.log(weight / previous[0])
        if distance != 0.0:
            slope = (_logit(share) - _logit(previous[1])) / distance
        slope = min(max(slope, 0.1), 2.0)
    step = math.exp(-_logit(share) / slope)
    return weight * min(max(step, 1.0 / _SCALE_STEP), _SCALE_STEP)


def _source_dependent(hook: Any) -> bool:
    """Whether a local hook may differ between sources (Sauce's conservative rule)."""

    kind = hook.kind
    params = dict(hook.params or {})
    if kind in {"component_scale", "frequency_weight"}:
        return False
    if kind == "trace_mask":
        return bool(params.get("source_ids") or params.get("trace_ids"))
    if kind == "trace_weight":
        layout = params.get("layout")
        if layout in {"receiver", "component_receiver"}:
            return False
        values = getattr(hook, "_weight_values", None)
        return layout == "sparse_trace" or values is None or np.ptp(values) != 0
    if kind == "offset_power":
        return not (params.get("power") == 0.0 and not params.get("normalize"))
    return True


def _multi_source_batches(simulation: Any) -> bool:
    """Whether a reconstruction batch can hold several sources."""

    acquisition = simulation.acquisition
    if acquisition.max_batch == 1:
        return False
    geometry = acquisition.source_geometry
    count = None if geometry is None else getattr(geometry, "count", None)
    return count is None or int(count) > 1
