"""Imaging workflows: staged FWI, LSRTM, RTM, sensitivity kernels.

The workflow layer owns the outer loop of an inversion while
:class:`~frequensolve.imaging.problem.ImagingProblem` owns the physics:

- :class:`Stage` names the frequencies, active blocks and iteration budget of
  one continuation stage (plus optional loss, regularization, smoothing, optimizer
  and frequency-weight overrides) and produces the stage view of a problem.
- :class:`LBFGS` and :class:`NewtonCG` are thin configurations of the
  generic optimizers in :mod:`frequensolve.inversion.optimization`; they add
  an RMS step cap per block and an optional diagonal change of variables
  (per-block curvature scaling), both ported from the TCCS production driver.
  :class:`GaussNewton` configures the trust-region Gauss-Newton method of
  :mod:`frequensolve.inversion.trust_region` for small control spaces, with
  the explicit Gauss-Newton matrix from one batched ``normal`` job.
- :class:`FWI` runs the stage sequence through
  :func:`~frequensolve.inversion.continuation.run_continuation`, threads the
  complete :class:`~frequensolve.imaging.controls.ControlState` through the
  stages (transferring it when a stage changes the control layout with
  ``Stage(controls=...)``), adopts support masks from each stage's first linearization,
  records every evaluation and iteration in an
  :class:`~frequensolve.inversion.history.OptimizationHistory`, checkpoints
  after every accepted iteration and resumes from a matching checkpoint.
- :class:`LSRTM`, :func:`rtm` and :func:`sensitivity_kernel` are the
  single-linearization workflows.

Sign convention: Sauce's covector is the gradient of the misfit, i.e. the
adjoint applied to ``simulated - observed``.  :func:`rtm` returns that
gradient; the classic RTM image in the ``observed - simulated`` convention is
its negative.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import inspect
import json
import logging
import math
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
from scipy.sparse.linalg import LinearOperator

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.imaging._artifacts import (
    ControlStateFile,
    ImageSet,
    control_smoothing,
)
from frequensolve.imaging._backend import fingerprint
from frequensolve.imaging._block_digest import block_digest
from frequensolve.imaging._curvature_continuation import (
    _checkpoint_operator_configuration,
    _checkpoint_regularization_identity,
    _configuration_value,
    _CurvatureSource,
    _initial_scale,
    _prepare_seed,
    _regularization_identity,
    _require_smooth_regularization,
)
from frequensolve.imaging._curvature_transfer import (
    CurvatureTransfer,
    _history_inverse,
)
from frequensolve.imaging._restart_store import (
    RESTART_SCHEMA,
    RestartStore,
    StageFiles,
    state_files,
)
from frequensolve.imaging.controls import (
    ControlSpace,
    ControlState,
    ControlVector,
    MeshParameters,
    _BlockSpec,
    _model_bases,
)
from frequensolve.imaging.data import DataVector, TraceStoreRef
from frequensolve.imaging.jobs import ImageKernelJob, ImageSpec, _kernel_derivative
from frequensolve.imaging.misfit import Loss, Misfit, Normalization
from frequensolve.imaging.problem import ImagingProblem, Linearization, _MisfitPayload
from frequensolve.imaging.results import FWIResult, StageResult
from frequensolve.imaging.transfer import Transfer, resolve_transfer
from frequensolve.inversion._krylov import _lsqr, _preconditioned_cg, _real_vector
from frequensolve.inversion.continuation import (
    ContinuationSchedule,
    ContinuationStage,
    run_continuation,
)
from frequensolve.inversion.history import (
    LossTerms,
    OptimizationCheckpoint,
    OptimizationHistory,
    OptimizationRecord,
)
from frequensolve.inversion.optimization import (
    InexactNewtonIteration,
    InexactNewtonOptions,
    InexactNewtonResult,
    LBFGSOptions,
    LBFGSRestart,
    _read_only,
    _shares,
    _shares_arrays,
    minimize_inexact_newton,
    minimize_lbfgs,
    minimize_proximal_gradient,
)
from frequensolve.inversion.trust_region import (
    GaussNewtonIteration,
    GaussNewtonOptions,
    GaussNewtonRestart,
    GaussNewtonResult,
    minimize_gauss_newton_trust_region,
)
from frequensolve.seismic.trace_conversion import _ordered_weights
from frequensolve.units import UnitInputs, _frequencies_in_hz
from frequensolve.util.atomic import atomic_output_path

__all__ = [
    "FWI",
    "Inversion",
    "FWIIteration",
    "GaussNewton",
    "LBFGS",
    "LSRTM",
    "NewtonCG",
    "PatchUpdates",
    "Stage",
    "block_curvatures",
    "curvature_scaling",
    "relative_step_limit",
    "rms_step_limit",
    "rtm",
    "sensitivity_kernel",
    "sensitivity_kernel_job",
]

from ._patch_updates import PatchUpdates

logger = logging.getLogger(__name__)

CHECKPOINT_SCHEMA = "fs-imaging-fwi-checkpoint-2"
# Earlier checkpoints kept optimizer restart state as JSON metadata.
_LEGACY_CHECKPOINT_SCHEMAS = ("fs-imaging-fwi-checkpoint-1",)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_PENALTY_ERROR = (
    "Stage(penalty=...) is the WRI wave-equation weight and needs a "
    "problem.wri(...) problem; use regularization= for model penalties"
)


def _stage_penalty(value: Any) -> float:
    """Return a finite positive WRI penalty (dimensionless quantities accepted)."""

    if isinstance(value, bool):
        raise TypeError("stage penalty must be a positive number")
    if hasattr(value, "to") and hasattr(value, "magnitude"):
        value = value.to("dimensionless").magnitude
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"stage penalty must be finite and positive (got {value!r})")
    return number


def _stage_frequencies(values: Any) -> Tuple[Any, ...]:
    """Normalize a stage frequency list (floats, or complex Laplace samples).

    Values may be Pint quantities; bare numbers are hertz.
    """

    if np.isscalar(values):
        values = [values]
    array = np.asarray(_frequencies_in_hz(values))
    if array.size == 0:
        raise ValueError("a stage requires at least one frequency")
    out: List[Any] = []
    for value in array.reshape(-1):
        z = complex(value)
        if not math.isfinite(z.real) or not math.isfinite(z.imag):
            raise ValueError("stage frequencies must be finite")
        out.append(float(z.real) if z.imag == 0.0 else complex(z.real, -abs(z.imag)))
    if len({complex(v) for v in out}) != len(out):
        raise ValueError("stage frequencies must be unique")
    return tuple(out)


def _no_frequencies(values: Any) -> bool:
    """Whether a stage frequency argument is empty (a time-domain band stage)."""

    if values is None:
        return True
    if np.isscalar(values):
        return False
    try:
        return len(values) == 0
    except TypeError:
        return False


def _mechanism_scaling(problem: Any) -> Dict[str, float]:
    """Return a problem's mechanism reference scales (``{}`` when none)."""

    scaling = getattr(problem, "mechanism_scaling", None)
    return dict(scaling) if isinstance(scaling, Mapping) else {}


def _frequency_pairs(values: Sequence[Any]) -> List[List[float]]:
    return [[complex(v).real, complex(v).imag] for v in values]


def _stage_frequency_json(stage: Any) -> str:
    values = stage.frequencies
    return json.dumps(
        {k: _frequency_pairs(v) for k, v in values.items()}
        if isinstance(values, Mapping)
        else _frequency_pairs(values)
    )


def _state_epoch(state: ControlStateFile, bases: Optional[str] = None) -> str:
    """Bind a checkpoint to its full state, before selecting any active blocks."""
    # Older patch checkpoints covered only coefficients, bases and scaling.
    extra = (
        {}
        if bases is None
        else dict(
            model_bases=bases,
            support=state.support,
            min_support=state.support_min_support,
        )
    )
    return fingerprint(
        blocks=state.blocks,
        control_spaces=state.control_spaces,
        scaling=state.scaling,
        scaling_units=state.scaling_units,
        **extra,
    ).removeprefix("sha256:")[:20]


def _checkpoint_state(meta: Mapping[str, Any], space: ControlSpace) -> ControlState:
    """Verify the published generation before either kind of restart adopts it."""
    path = Path(str(meta.get("state_path", "")))
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint control state {path}")
    data = ControlStateFile.read(path)
    epoch = meta.get("model_epoch")
    if epoch is not None:
        bases = meta["model_bases"] if meta.get("state_version") == 2 else None
        if epoch != _state_epoch(data, bases):
            raise ValueError("Checkpoint complete model epoch changed")
    return ControlState.from_file(data, space)


def rms_step_limit(
    direction: Any, block_slices: Sequence[slice], maximum_rms: float
) -> float:
    """Return the largest step length keeping every block's RMS update below a cap.

    Ported from the TCCS driver's ``_rms_step_limit``: for each active block
    the RMS of the direction restricted to that block is compared with
    ``maximum_rms`` (a size-independent update magnitude in optimizer
    coordinates).  Returns ``inf`` for a zero direction.
    """

    maximum = float(maximum_rms)
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("step_limit must be finite and positive")
    values = np.asarray(direction, dtype=np.float64).reshape(-1)
    limit = math.inf
    for block_slice in block_slices:
        block = values[block_slice]
        if block.size == 0:
            continue
        rms = float(np.linalg.norm(block) / math.sqrt(block.size))
        if rms > 0.0:
            limit = min(limit, maximum / rms)
    return limit


def relative_step_limit(
    model: Any,
    direction: Any,
    block_slices: Sequence[slice],
    fraction: float,
    *,
    span: Optional[Any] = None,
) -> float:
    """Return the largest step length keeping each block's update relative.

    For every block the largest ``|step|`` stays at most ``fraction`` times
    the block's largest ``|model|``. A block whose model is zero uses its
    finite bound ``span`` (``upper - lower``) as the magnitude, else sets no
    limit. Returns ``inf`` when no block limits the step.
    """

    fraction = float(fraction)
    if not math.isfinite(fraction) or fraction <= 0.0:
        raise ValueError("initial_step_fraction must be finite and positive")
    values = np.asarray(model, dtype=np.float64).reshape(-1)
    step = np.asarray(direction, dtype=np.float64).reshape(-1)
    widths = None if span is None else np.asarray(span, dtype=np.float64).reshape(-1)
    limit = math.inf
    for block_slice in block_slices:
        largest_step = float(np.max(np.abs(step[block_slice]), initial=0.0))
        if largest_step == 0.0:
            continue
        magnitude = float(np.max(np.abs(values[block_slice]), initial=0.0))
        if magnitude == 0.0 and widths is not None:
            finite = widths[block_slice][np.isfinite(widths[block_slice])]
            magnitude = float(np.max(finite, initial=0.0))
        if magnitude > 0.0:
            limit = min(limit, fraction * magnitude / largest_step)
    return limit


def block_curvatures(
    linearization: Linearization,
    *,
    seed: int = 0,
    blocks: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Estimate the mean data curvature of each block with one Rademacher JVP.

    For block ``b`` with ``n_b`` active DOFs and a random ``±1`` direction
    ``z_b`` supported on the block, ``c_b = <J z_b, W J z_b> / n_b``
    approximates the mean diagonal of ``J^H W J`` over the block (TCCS
    ``estimate_block_curvatures``).  Blocks not listed in ``blocks`` receive
    a tiny positive curvature. Reduced objectives use ``z_b.T H_reduced z_b``
    instead, without constructing a data Jacobian. Returns ``qualified block -> curvature``.
    """

    space = linearization.space
    rng = np.random.default_rng(seed)
    enabled = None if blocks is None else {space.block(b).name for b in blocks}
    tiny = float(np.finfo(np.float64).tiny)
    estimates: Dict[str, float] = {}
    for name, block_slice in space.slices.items():
        size = block_slice.stop - block_slice.start
        if size == 0 or (enabled is not None and name not in enabled):
            estimates[name] = tiny
            continue
        direction = np.zeros(space.size, dtype=np.float64)
        direction[block_slice] = rng.choice((-1.0, 1.0), size=size)
        if getattr(linearization, "_reduced_curvature", False):
            product = linearization.apply_normal(ControlVector(direction, space))
            curvature = float(direction @ product.values) / size
        else:
            increment = linearization.jacobian @ ControlVector(direction, space)
            weighted = linearization.weight_data(increment)
            curvature = (
                float(np.real(np.vdot(increment.values, weighted.values))) / size
            )
        estimates[name] = max(curvature, tiny)
    return estimates


def curvature_scaling(
    curvatures: Mapping[str, float],
    space: ControlSpace,
    *,
    max_ratio: Optional[float] = None,
) -> np.ndarray:
    """Return the per-DOF change-of-variables scale from block curvatures.

    With ``x = S y`` and ``S = diag(1 / sqrt(c_b))`` the scaled Hessian
    ``S H S`` has unit mean curvature per block.  ``max_ratio`` floors every
    curvature at ``max(c) / max_ratio`` (TCCS ``_block_curvature_scales``)
    so poorly illuminated blocks are not amplified without bound.  Blocks
    missing from ``curvatures`` keep unit scale.
    """

    table = {space.block(name).name: float(value) for name, value in curvatures.items()}
    values = np.asarray(list(table.values()), dtype=np.float64)
    if values.size and (np.any(~np.isfinite(values)) or np.any(values <= 0.0)):
        raise ValueError("block curvatures must be finite and positive")
    if max_ratio is not None and values.size:
        ratio = float(max_ratio)
        if not math.isfinite(ratio) or ratio < 1.0:
            raise ValueError("max_ratio must be finite and at least one")
        floor = float(np.max(values)) / ratio
        table = {name: max(value, floor) for name, value in table.items()}
    scale = np.ones(space.size, dtype=np.float64)
    for name, block_slice in space.slices.items():
        if name in table:
            scale[block_slice] = 1.0 / math.sqrt(table[name])
    return scale


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage(UnitInputs):
    """One continuation stage of an inversion.

    Args:
        frequencies: Frequencies (real or complex Laplace samples) solved in
            the stage; must be a subset of the problem's frequencies.
        iterations: Accepted optimizer iterations budget for the stage.
        active: Block keys, addresses or qualified names activated by the
            stage; ``None`` activates the problem's blocks.
        loss: Replace the loss of every misfit term for the stage
            (``"huber"``, :class:`~frequensolve.imaging.misfit.Loss`, ...).
        misfit: Replace the whole misfit for the stage (exclusive with
            ``loss``).
        regularization: Regularization overriding the workflow-level regularization.
        smoothing: Gradient-output and search-step smoothing overriding the workflow/problem
            smoothing; ``False`` switches smoothing off for the stage.
        optimizer: :class:`LBFGS` / :class:`NewtonCG` / :class:`GaussNewton`
            overriding the workflow optimizer.
        weights: One nonnegative objective weight per stage frequency.
        patches: PatchSet overriding the problem's patch policy for this stage.
        name: Stage label (default ``stage_<index>``).
        min_support: Relative support threshold for the stage.
        metadata: Free-form scalar metadata recorded with the stage.
        mesh_averaging_wavelengths: Half-width of the material-aware slowness
            averaging window for explicit mesh changes, in material-average
            wavelengths at the largest requested control sizing frequency.
        transfer: ``im.Transfer.nodal()`` (default) or
            ``im.Transfer.l2(smooth=100 * u.m)`` for explicit mesh changes.
            Smoothing lengths accept length quantities or numbers in the
            simulation's default length (``m`` unless ``Project(units=...)``
            says otherwise).
        mesh_transfer: Legacy spelling: ``"nodal"`` or ``"l2"``.
        mesh_smoothing_length: L2 projection smoothing length, a quantity or
            a number in the default length (zero for unsmoothed projection).
            Applied once at the stage boundary.
        controls: Change the control layout from this stage on: a complete
            :class:`~frequensolve.imaging.controls.ControlSpace` or a mapping
            ``{block key: new block spec}`` replacing those blocks (e.g.
            ``{"vp": im.DepthProfile("vp", "sediment", spacing=25*u.m)}``).
            :class:`FWI` builds the stage problem with
            :meth:`ImagingProblem.with_controls`, transferring the accepted
            state of the previous stage; later stages keep the new layout
            until another stage changes it.
        kernel_derivative: Spectral-data selection for this stage, using
            ``residual="derivative"`` or ``"window"``. Defaults to the problem's selection.
        penalty: WRI wave-equation weight for this stage (``problem.wri(...)``
            problems only); ``None`` keeps the previous stage's. Continuation
            increases it, e.g. ``penalty=[0.1, 1, 10]``.
        datasets: Names of surveys active in this joint stage. By default all
            surveys contribute. Select frequencies with a mapping keyed by
            spectral survey name and omit stationary surveys from that mapping.
        band: Time-trace passband ``(low, high)`` of a time-domain (transient)
            stage, a frequency quantity such as ``(2, 8) * u.Hz`` or numbers in
            Hz; the time-domain twin of ``frequencies``. ``None`` compares the
            full band. Stages of one problem may switch ``misfit``.
    """

    frequencies: Union[Tuple[Any, ...], Mapping[str, Tuple[Any, ...]]] = ()
    iterations: int = 0
    active: Optional[Tuple[str, ...]] = None
    loss: Optional[Loss] = None
    misfit: Optional[Misfit] = None
    regularization: Any = None
    smoothing: Any = None
    optimizer: Any = None
    weights: Optional[Tuple[float, ...]] = None
    name: Optional[str] = None
    min_support: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    controls: Any = None
    mesh_averaging_wavelengths: float = 0.5
    mesh_transfer: Optional[str] = None
    mesh_smoothing_length: Optional[Any] = None
    kernel_derivative: Optional[Mapping[str, Any]] = None
    transfer: Optional[Transfer] = None
    patches: Any = None
    curvature: Optional[CurvatureTransfer] = None
    penalty: Optional[float] = None
    band: Any = None
    datasets: Optional[Tuple[str, ...]] = None

    _unit_inputs = {"mesh_smoothing_length": "length"}

    def __post_init__(self) -> None:
        if self.penalty is not None:
            object.__setattr__(self, "penalty", _stage_penalty(self.penalty))
        if self.curvature is not None and not isinstance(
            self.curvature, CurvatureTransfer
        ):
            raise TypeError("stage curvature must be a CurvatureTransfer policy")
        if self.patches is not None:
            from frequensolve.mesh.patches import PatchSet

            if not isinstance(self.patches, PatchSet):
                raise TypeError("stage patches must be a PatchSet")
        policy = resolve_transfer(
            self.transfer, self.mesh_transfer, self.mesh_smoothing_length
        )
        if self.controls is None and (
            policy.method != "nodal" or policy.smoothing_length
        ):
            raise ValueError("mesh transfer options require stage controls")
        if self.kernel_derivative is not None:
            object.__setattr__(
                self,
                "kernel_derivative",
                _kernel_derivative(
                    self.kernel_derivative, residuals=("derivative", "window")
                ),
            )
        if (
            not np.isfinite(self.mesh_averaging_wavelengths)
            or self.mesh_averaging_wavelengths <= 0
        ):
            raise ValueError("mesh_averaging_wavelengths must be finite and positive")
        if self.band is not None:
            from frequensolve.imaging.time_window import passband_hz

            object.__setattr__(self, "band", passband_hz(self.band, "Stage band"))
        if self.datasets is not None:
            survey_names = (
                (self.datasets,)
                if isinstance(self.datasets, str)
                else tuple(self.datasets)
            )
            if not survey_names or len(set(survey_names)) != len(survey_names):
                raise ValueError("datasets must name distinct surveys")
            object.__setattr__(self, "datasets", survey_names)
        if isinstance(self.frequencies, Mapping):
            if self.band is not None or self.weights is not None:
                raise ValueError("Use dataset misfits with named frequency selections")
            object.__setattr__(
                self,
                "frequencies",
                {k: _stage_frequencies(v) for k, v in self.frequencies.items()},
            )
        elif _no_frequencies(self.frequencies):
            # A time-domain stage selects a passband (or the full band) instead.
            object.__setattr__(self, "frequencies", ())
        else:
            if self.band is not None:
                raise ValueError(
                    "Stage takes frequencies= (frequency-domain FWI) or band= "
                    "(time-domain FWI), not both"
                )
            object.__setattr__(
                self, "frequencies", _stage_frequencies(self.frequencies)
            )
        iterations = int(self.iterations)
        if iterations < 1:
            raise ValueError("stage iterations must be positive")
        object.__setattr__(self, "iterations", iterations)
        active = self.active
        if active is not None:
            from frequensolve.model.material_field import MaterialField

            names: List[Any] = (
                [active] if isinstance(active, (str, MaterialField)) else list(active)
            )
            if not names:
                raise ValueError("stage active must name at least one block")
            object.__setattr__(
                self,
                "_active_fields",
                {
                    i: n.identity
                    for i, n in enumerate(names)
                    if isinstance(n, MaterialField)
                },
            )
            object.__setattr__(
                self,
                "active",
                tuple(
                    n.name if isinstance(n, MaterialField) else str(n) for n in names
                ),
            )
        if self.loss is not None and self.misfit is not None:
            raise ValueError("pass either loss or misfit to a Stage, not both")
        if self.loss is not None:
            object.__setattr__(self, "loss", Loss.from_value(self.loss))
        if self.misfit is not None and not isinstance(self.misfit, Misfit):
            raise TypeError("stage misfit must be a Misfit")
        if self.smoothing is not None and self.smoothing is not False:
            object.__setattr__(self, "smoothing", control_smoothing(self.smoothing))
        if self.optimizer is not None and not callable(
            getattr(self.optimizer, "solve", None)
        ):
            raise TypeError("stage optimizer must provide solve()")
        if self.weights is not None:
            if isinstance(self.frequencies, Mapping) or not self.frequencies:
                raise ValueError(
                    "stage weights are per frequency; a band stage has none"
                )
            weights = np.asarray(
                _ordered_weights(self.weights, self.frequencies), dtype=np.float64
            ).reshape(-1)
            if weights.size != len(self.frequencies):
                raise ValueError("stage weights must match the stage frequencies")
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError("stage weights must be finite and nonnegative")
            object.__setattr__(self, "weights", tuple(float(w) for w in weights))
        if self.name is not None:
            name = str(self.name).strip()
            if not name:
                raise ValueError("stage name cannot be empty")
            object.__setattr__(self, "name", name)
        if self.min_support is not None:
            threshold = float(self.min_support)
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("min_support must be finite and non-negative")
            object.__setattr__(self, "min_support", threshold)
        object.__setattr__(self, "metadata", dict(self.metadata))
        controls = self.controls
        if controls is not None:
            if isinstance(controls, Mapping) and not isinstance(controls, ControlSpace):
                if not controls:
                    raise ValueError("stage controls mapping cannot be empty")
                if not all(isinstance(spec, _BlockSpec) for spec in controls.values()):
                    raise TypeError(
                        "stage controls mapping values must be block specs "
                        "(DepthProfile, GridParameters, ...)"
                    )
                controls = {str(key): spec for key, spec in controls.items()}
            elif isinstance(controls, _BlockSpec):
                controls = ControlSpace(controls)
            elif not isinstance(controls, ControlSpace):
                raise TypeError(
                    "stage controls must be a ControlSpace or a {key: block} mapping"
                )
            object.__setattr__(self, "controls", controls)

    # -- constructors ---------------------------------------------------------

    @classmethod
    def bands(
        cls,
        bands: Sequence[Any],
        iterations: Union[int, Sequence[int]],
        **common: Any,
    ) -> List["Stage"]:
        """Return one stage per frequency band.

        ``iterations`` is one budget for every band or one per band;
        ``penalty`` (WRI) is likewise one value or one per band. Every other
        keyword is passed to each :class:`Stage`.
        """

        bands = list(bands)
        if not bands:
            raise ValueError("Stage.bands requires at least one band")
        if np.isscalar(iterations):
            budgets = [int(iterations)] * len(bands)  # type: ignore[arg-type]
        else:
            budgets = [int(v) for v in iterations]  # type: ignore[union-attr]
            if len(budgets) != len(bands):
                raise ValueError("iterations must match the number of bands")
        penalty = common.pop("penalty", None)
        if penalty is None or np.ndim(getattr(penalty, "magnitude", penalty)) == 0:
            penalties = [penalty] * len(bands)
        else:
            penalties = list(penalty)
            if len(penalties) != len(bands):
                raise ValueError(
                    f"penalty must be one value or one per band ({len(bands)} bands, "
                    f"{len(penalties)} penalties)"
                )
        return [
            cls(band, budget, penalty=value, **common)
            for band, budget, value in zip(bands, budgets, penalties)
        ]

    @classmethod
    def passbands(
        cls,
        bands: Any,
        iterations: Union[int, Sequence[int]],
        **common: Any,
    ) -> List["Stage"]:
        """Return one time-domain stage per trace passband.

        The time-domain twin of :meth:`bands`: ``bands`` is a sequence of
        ``(low, high)`` pairs, e.g. ``[(2, 5), (2, 8)] * u.Hz`` or numbers in Hz.
        ``iterations`` is one budget for every band or one per band; every
        other keyword is passed to each :class:`Stage`.
        """

        from frequensolve.units import is_quantity

        if is_quantity(bands):
            magnitudes = np.asarray(bands.to("Hz").magnitude, dtype=np.float64)
            if magnitudes.ndim != 2 or magnitudes.shape[1] != 2:
                raise ValueError("Stage.passbands requires (low, high) pairs")
            pairs: List[Any] = [tuple(row) for row in magnitudes]
        else:
            pairs = list(bands)
        if not pairs:
            raise ValueError("Stage.passbands requires at least one band")
        if np.isscalar(iterations):
            budgets = [int(iterations)] * len(pairs)  # type: ignore[arg-type]
        else:
            budgets = [int(v) for v in iterations]  # type: ignore[union-attr]
            if len(budgets) != len(pairs):
                raise ValueError("iterations must match the number of bands")
        return [
            cls(band=band, iterations=budget, **common)
            for band, budget in zip(pairs, budgets)
        ]

    @classmethod
    def from_schedule(
        cls,
        schedule: ContinuationSchedule,
        iterations: Optional[Union[int, Sequence[Optional[int]]]] = None,
        **common: Any,
    ) -> List["Stage"]:
        """Wrap a :class:`ContinuationSchedule` as stages.

        ``iterations`` (scalar or per stage) overrides the schedule's
        ``max_iterations``; a stage without either raises.
        """

        if not isinstance(schedule, ContinuationSchedule):
            raise TypeError("schedule must be a ContinuationSchedule")
        stages = list(schedule.stages)
        if iterations is None:
            budgets: List[Optional[int]] = [s.max_iterations for s in stages]
        elif np.isscalar(iterations):
            budgets = [int(iterations)] * len(stages)  # type: ignore[arg-type]
        else:
            budgets = [None if v is None else int(v) for v in iterations]  # type: ignore[union-attr]
            if len(budgets) != len(stages):
                raise ValueError("iterations must match the number of stages")
        shared_metadata = dict(common.pop("metadata", {}))
        out = []
        for stage, budget in zip(stages, budgets):
            if budget is None:
                budget = stage.max_iterations
            if budget is None:
                raise ValueError(
                    f"continuation stage {stage.name!r} has no iteration budget"
                )
            options: Dict[str, Any] = {}
            if stage.band_hz is not None:
                options["band"] = stage.band_hz
            out.append(
                cls(
                    stage.frequencies,
                    budget,
                    name=stage.name,
                    metadata={**dict(stage.metadata), **shared_metadata},
                    **options,
                    **common,
                )
            )
        return out

    @classmethod
    def frequency_laplace_bands(
        cls,
        bands: Sequence[Mapping[str, Any]],
        iterations: Optional[Union[int, Sequence[Optional[int]]]] = None,
        *,
        damping_sign: float = -1.0,
        **common: Any,
    ) -> List["Stage"]:
        """Expand frequency/Laplace bands into stages.

        See :meth:`ContinuationSchedule.frequency_laplace_bands`; each band
        may carry ``max_iterations`` which ``iterations`` overrides.
        """

        schedule = ContinuationSchedule.frequency_laplace_bands(
            bands, damping_sign=damping_sign
        )
        return cls.from_schedule(schedule, iterations, **common)

    @staticmethod
    def alternate(stages: Sequence["Stage"], rounds: int) -> List["Stage"]:
        """Repeat ``stages`` ``rounds`` times (variable projection, joint updates).

        Named stages receive a ``_r<round>`` suffix so labels stay unique.
        """

        rounds = int(rounds)
        if rounds < 1:
            raise ValueError("rounds must be positive")
        stages = list(stages)
        if not stages or not all(isinstance(s, Stage) for s in stages):
            raise TypeError("alternate requires a non-empty sequence of Stage")
        out: List[Stage] = []
        for round_index in range(1, rounds + 1):
            for stage in stages:
                name = None if stage.name is None else f"{stage.name}_r{round_index}"
                out.append(
                    dataclasses.replace(
                        stage,
                        name=name,
                        metadata={**stage.metadata, "round": round_index},
                    )
                )
        return out

    # -- views ----------------------------------------------------------------

    def label(self, index: int = 0) -> str:
        """Return the stage name or ``stage_<index + 1>``."""

        return self.name if self.name is not None else f"stage_{index + 1:02d}"

    def view(self, problem: ImagingProblem) -> ImagingProblem:
        """Return the restricted problem view of this stage.

        The view selects the stage frequencies and active blocks, applies the
        misfit/loss, smoothing, support threshold and weight overrides and
        adopts fresh support masks from its own first linearization
        (spec §4.1.1).
        """

        active = self.active
        if active and getattr(self, "_active_fields", {}):
            ids = {
                getattr(spec, "_field_id", None): key
                for key, spec in problem.full_space.specs.items()
            }
            choices = list(active)
            for i, fid in getattr(self, "_active_fields").items():
                if fid not in ids:
                    raise ValueError(
                        f"Stage field {active[i]!r} is not bound to this problem"
                    )
                choices[i] = ids[fid]
            active = tuple(choices)
        kwargs: Dict[str, Any] = {}
        if self.misfit is not None:
            kwargs["misfit"] = self.misfit
        elif self.loss is not None:
            kwargs["loss"] = self.loss
        if self.smoothing is not None:
            kwargs["smoothing"] = None if self.smoothing is False else self.smoothing
        if self.min_support is not None:
            kwargs["min_support"] = self.min_support
        if self.weights is not None:
            kwargs["weights"] = self.weights
        if self.kernel_derivative is not None:
            kwargs["kernel_derivative"] = self.kernel_derivative
        if self.patches is not None:
            kwargs["patches"] = self.patches
        if self.penalty is not None:
            if not getattr(problem, "_accepts_stage_penalty", False):
                raise ValueError(_PENALTY_ERROR)
            kwargs["penalty"] = self.penalty
        from .joint import JointProblem

        if isinstance(problem, JointProblem):
            return problem.restrict(
                frequencies=self.frequencies,
                active=active,
                datasets=self.datasets,
                band=self.band,
                **kwargs,
            )
        if self.datasets is not None or isinstance(self.frequencies, Mapping):
            raise ValueError("Named survey selections require a joint problem")
        if getattr(problem, "propagation_domain", "frequency") == "steady":
            if self.frequencies or self.band is not None:
                raise ValueError("A steady stage takes no frequency or time band")
            return problem.restrict(active=self.active, support="refresh", **kwargs)
        if getattr(problem, "propagation_domain", "frequency") == "time":
            if self.frequencies:
                raise ValueError(
                    f"Stage(frequencies={list(self.frequencies)}) selects solved "
                    "frequencies, but this problem compares time traces; use "
                    "Stage(band=(low, high) * u.Hz) for a passband"
                )
            from ._transient_problem import TransientImagingProblem

            return cast(TransientImagingProblem, problem).restrict(
                active=None if active is None else list(active),
                support="refresh",
                band=self.band,
                **kwargs,
            )
        if self.band is not None:
            raise ValueError(
                "Stage(band=...) is the time-trace passband of transient FWI; this "
                "problem solves frequencies, so use Stage(frequencies=...)"
            )
        if (
            not self.frequencies
            and getattr(problem, "propagation_domain", None) == "joint"
        ):
            return problem.restrict(active=active, support="refresh", **kwargs)
        if not self.frequencies:
            raise ValueError("a frequency-domain Stage requires frequencies=")
        return problem.restrict(
            frequencies=self.frequencies,
            active=None if active is None else list(active),
            support="refresh",
            **kwargs,
        )

    def _frequency_values(self) -> tuple[Any, ...]:
        if isinstance(self.frequencies, Mapping):
            return tuple(
                dict.fromkeys(f for values in self.frequencies.values() for f in values)
            )
        return self.frequencies

    def to_continuation_stage(self, index: int = 0) -> ContinuationStage:
        """Return the :class:`ContinuationStage` used by :func:`run_continuation`."""

        metadata: Dict[str, Any] = {
            **self.metadata,
            "stage_index": int(index),
        }
        if self.active is not None:
            metadata["active"] = list(self.active)
        if self.controls is not None:
            metadata["controls"] = (
                sorted(self.controls)
                if isinstance(self.controls, Mapping)
                else list(self.controls.keys)
            )
        return ContinuationStage(
            self.label(index),
            tuple(complex(v) for v in self._frequency_values()),
            max_iterations=self.iterations,
            metadata=metadata,
            domain="frequency" if self._frequency_values() else "time",
            band_hz=self.band,
        )

    def __repr__(self) -> str:
        if isinstance(self.frequencies, Mapping) or self.datasets is not None:
            return (
                f"Stage(frequencies={self.frequencies!r}, datasets={self.datasets!r}, "
                f"iterations={self.iterations}, active={self.active!r}, name={self.name!r})"
            )
        if not self.frequencies:
            return (
                f"Stage(band={self.band}, iterations={self.iterations}, "
                f"active={None if self.active is None else list(self.active)}, "
                f"name={self.name!r})"
            )
        return (
            f"Stage(frequencies={list(self.frequencies)}, iterations={self.iterations}, "
            f"active={None if self.active is None else list(self.active)}, "
            + ("" if self.penalty is None else f"penalty={self.penalty:g}, ")
            + f"name={self.name!r})"
        )


def _stage_list(stages: Any) -> List[Stage]:
    if isinstance(stages, Stage):
        return [stages]
    if isinstance(stages, ContinuationSchedule):
        return Stage.from_schedule(stages)
    out = list(stages)
    if not out:
        raise ValueError("FWI requires at least one stage")
    for stage in out:
        if not isinstance(stage, Stage):
            raise TypeError("stages must be Stage objects")
    return out


# ---------------------------------------------------------------------------
# optimizers
# ---------------------------------------------------------------------------


def _preconditioner_callable(
    preconditioner: Any, space: Optional[ControlSpace]
) -> Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Adapt a bound preconditioner or plain callable to ``(model, g) -> ndarray``."""

    if preconditioner is None:
        return None
    apply = getattr(preconditioner, "apply", None)
    if callable(apply):

        def bound(_model: np.ndarray, g: np.ndarray) -> np.ndarray:
            vector = g if space is None else ControlVector(g, space)
            return np.asarray(apply(vector), dtype=np.float64).reshape(-1)

        # An SDK preconditioner's new vector needs no copy in the optimizer.
        return _shares_arrays(bound) if _shares(apply) else bound
    if callable(preconditioner):
        return preconditioner
    raise TypeError("preconditioner must be callable or provide apply()")


# Record vectors in physical coordinates x = s * y: whether each multiplies by s
# (iterates and steps) or divides by it (gradients).
_PHYSICAL_VECTORS = {
    "model": True,
    "gradient": False,
    "linearization_gradient": False,
    "step": True,
    "raw_step": True,
}


def _trial_value(value_fn: Callable[[np.ndarray], Any], x: np.ndarray) -> float:
    """Evaluate a trial model; a failed solve makes it an infeasible trial.

    A step that makes the model unphysical (a negative wave speed, a material
    the mesher or solver rejects) fails its solve. Optimizers backtrack from
    an :class:`~frequensolve.inversion.optimization.InfeasibleTrial`; at the
    starting model it propagates with the solver's message.
    """

    from frequensolve.inversion.optimization import InfeasibleTrial

    try:
        return float(value_fn(x))
    except InfeasibleTrial:
        raise
    except RuntimeError as error:
        raise InfeasibleTrial(
            f"the solver could not evaluate this model: {error}"
        ) from error


class _PhysicalIteration(InexactNewtonIteration):
    """A scaled optimizer record presented in physical coordinates.

    Scalar fields are the record's. Each vector is rescaled on first access
    and cached, read-only like the optimizer's own, so a consumer pays only
    for the vectors it reads; the scaled source is released once rescaled.
    """

    @classmethod
    def of(
        cls, record: InexactNewtonIteration, scale: np.ndarray
    ) -> InexactNewtonIteration:
        physical = object.__new__(cls)
        state = physical.__dict__
        for item in dataclasses.fields(record):
            name = item.name
            key = name if name not in _PHYSICAL_VECTORS else f"_scaled_{name}"
            state[key] = getattr(record, name)
        state["_scale"] = scale
        return physical

    def __getattr__(self, name: str) -> Any:
        state = self.__dict__
        source = state.get(f"_scaled_{name}")
        if source is None or name not in _PHYSICAL_VECTORS:
            if name in state:  # Rescaled by another thread meanwhile.
                return state[name]
            raise AttributeError(name)
        scale = state["_scale"]
        value = _read_only(
            scale * source if _PHYSICAL_VECTORS[name] else source / scale
        )
        state[name] = value
        state.pop(f"_scaled_{name}", None)
        return value


@dataclass(frozen=True)
class _OptimizerConfig:
    """Shared options of :class:`LBFGS` and :class:`NewtonCG`.

    Gradient and objective-decrease thresholds are the corresponding
    ``absolute_tolerance + relative_tolerance * abs(initial_objective)``.
    Absolute defaults are zero; relative defaults are ``1e-6`` (gradient)
    and ``1e-9`` (objective decrease). FWI retains the initial stage objective
    through checkpoint restarts. See :class:`InexactNewtonOptions` for the
    legacy tolerance spellings.

    ``step_limit`` caps the RMS update of every block per iteration
    (optimizer coordinates); ``scaling_max_ratio`` floors curvature-based
    scaling (see :func:`curvature_scaling`); ``preconditioner_refresh``
    re-estimates a bound preconditioner every that many accepted iterations
    inside :class:`FWI`.

    The first iteration has no curvature history, so its unit trial step
    carries the gradient's scale, which depends on the objective's units.
    Without a ``step_limit``, that first trial is scaled so the largest update
    in every block is at most ``initial_step_fraction`` (default 5 %) of the
    block's largest current model magnitude (see
    :func:`relative_step_limit`); backtracking proceeds from there. Later
    iterations use the optimizer's own scaling. ``step_limit`` replaces this
    default on every iteration; ``initial_step_fraction=None`` disables it.
    """

    max_iterations: Optional[int] = None
    gradient_tolerance: Optional[float] = None
    step_tolerance: float = 1.0e-9
    objective_tolerance: Optional[float] = None
    grad_abs_tol: float = 0.0
    grad_rel_tole: Optional[float] = None
    obj_abs_tol: float = 0.0
    obj_rel_tol: Optional[float] = None
    objective_target: Optional[float] = None
    objective_tolerance_momentum: float = 0.0
    objective_minimum_iterations: int = 1
    max_objective_evaluations: Optional[int] = None
    max_line_search_trials: Optional[int] = None
    armijo_constant: float = 1.0e-4
    backtrack_factor: float = 0.5
    minimum_step_length: float = 1.0e-8
    curvature_tolerance: float = 1.0e-14
    bound_tolerance: float = 1.0e-12
    step_limit: Optional[float] = None
    scaling_max_ratio: Optional[float] = None
    preconditioner_refresh: Optional[int] = None
    # Out of repr, which FWI checkpoints compare on resume: it only sizes a
    # solve's first, curvature-free trial, so older checkpoints stay resumable.
    initial_step_fraction: Optional[float] = dataclasses.field(default=0.05, repr=False)

    kind: str = dataclasses.field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_iterations is not None and int(self.max_iterations) < 1:
            raise ValueError("max_iterations must be positive when supplied")
        if self.step_limit is not None:
            limit = float(self.step_limit)
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError("step_limit must be finite and positive")
            object.__setattr__(self, "step_limit", limit)
        if self.initial_step_fraction is not None:
            fraction = float(self.initial_step_fraction)
            if not math.isfinite(fraction) or fraction <= 0.0:
                raise ValueError("initial_step_fraction must be finite and positive")
            object.__setattr__(self, "initial_step_fraction", fraction)
        if (
            self.preconditioner_refresh is not None
            and int(self.preconditioner_refresh) < 1
        ):
            raise ValueError("preconditioner_refresh must be positive when supplied")

    def _common(self, max_iterations: Optional[int]) -> Dict[str, Any]:
        limit = max_iterations if max_iterations is not None else self.max_iterations
        return {
            "max_iterations": 50 if limit is None else int(limit),
            "max_objective_evaluations": self.max_objective_evaluations,
            "max_line_search_trials": self.max_line_search_trials,
            "gradient_tolerance": self.gradient_tolerance,
            "step_tolerance": self.step_tolerance,
            "objective_tolerance": self.objective_tolerance,
            "grad_abs_tol": self.grad_abs_tol,
            "grad_rel_tole": self.grad_rel_tole,
            "obj_abs_tol": self.obj_abs_tol,
            "obj_rel_tol": self.obj_rel_tol,
            "objective_target": self.objective_target,
            "objective_tolerance_momentum": self.objective_tolerance_momentum,
            "objective_minimum_iterations": self.objective_minimum_iterations,
            "armijo_constant": self.armijo_constant,
            "backtrack_factor": self.backtrack_factor,
            "minimum_step_length": self.minimum_step_length,
            "curvature_tolerance": self.curvature_tolerance,
            "bound_tolerance": self.bound_tolerance,
        }

    def options(self, max_iterations: Optional[int] = None) -> Any:
        """Return the :mod:`frequensolve.inversion.optimization` options."""

        raise NotImplementedError  # pragma: no cover - subclasses

    def solve(
        self,
        objective: Any,
        x0: Any,
        *,
        bounds: Optional[Tuple[Any, Any]] = None,
        preconditioner: Any = None,
        hessian_action: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        step_transform: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        history: Optional[OptimizationHistory] = None,
        callback: Optional[Callable[[InexactNewtonIteration], None]] = None,
        max_iterations: Optional[int] = None,
        initial_objective: Optional[float] = None,
        step_limit: Optional[float] = None,
        scaling: Optional[Any] = None,
        block_slices: Optional[Sequence[slice]] = None,
        space: Optional[ControlSpace] = None,
        restart: Optional[LBFGSRestart] = None,
    ) -> InexactNewtonResult:
        """Minimize ``objective`` from ``x0``.

        Args:
            objective: Object with ``value(x) -> float`` and
                ``gradient(x) -> ndarray`` (optionally ``loss(x)`` for history
                records and ``hessian_action(x, dx)`` for Newton-CG).
            x0: Initial point in optimizer coordinates.
            bounds: ``(lower, upper)`` arrays; ``space.bounds`` when a space
                is given and ``bounds`` is omitted.
            preconditioner: ``(model, g) -> ndarray`` callable or an object
                with ``apply(g)`` (a bound imaging preconditioner).
            hessian_action: ``(model, dx) -> ndarray`` (Newton-CG only);
                defaults to ``objective.hessian_action``.
            step_transform: Optional ``(model, step) -> step`` in physical
                optimizer coordinates. Applied outside CG; line searches
                check the transformed step against the raw gradient.
            history: Optional history receiving one iteration record per
                accepted iterate (``objective.loss`` required).
            callback: Called with the starting model (iteration 0) and every
                accepted :class:`InexactNewtonIteration` (physical
                coordinates).
            max_iterations: Iteration budget overriding the configuration.
            initial_objective: Original stage objective on restart; relative
                stopping tolerances retain this fixed reference.
            step_limit: RMS step cap overriding the configuration.
            scaling: Per-DOF change-of-variables scale ``s`` (``x = s * y``)
                or a ``block -> curvature`` mapping resolved with ``space``.
            block_slices: Block slices for the RMS step cap (``space.slices``
                when a space is given).
            space: Control space of ``x0`` (typed preconditioners, bounds,
                slices, curvature scaling).
        """

        x0 = _real_vector(x0, name="initial model")
        size = x0.size
        if bounds is None and space is not None:
            bounds = space.bounds
        if block_slices is None:
            block_slices = (
                tuple(space.slices.values()) if space is not None else (slice(0, size),)
            )
        limit = self.step_limit if step_limit is None else float(step_limit)
        if isinstance(scaling, Mapping):
            if space is None:
                raise ValueError("curvature scaling by block requires a space")
            scaling = curvature_scaling(
                scaling, space, max_ratio=self.scaling_max_ratio
            )
        scale = None
        if scaling is not None:
            scale = _real_vector(scaling, size=size, name="scaling")
            if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
                raise ValueError("scaling must be finite and positive")
        value_fn = objective.value
        gradient_fn = objective.gradient
        curvature_fn = hessian_action
        if curvature_fn is None:
            curvature_fn = getattr(objective, "hessian_action", None)
        precondition = _preconditioner_callable(preconditioner, space)

        def to_physical(y: np.ndarray) -> np.ndarray:
            return y if scale is None else scale * y

        def to_scaled(x: np.ndarray) -> np.ndarray:
            return x if scale is None else x / scale

        def f(y: np.ndarray) -> float:
            return _trial_value(value_fn, to_physical(y))

        def g(y: np.ndarray) -> np.ndarray:
            grad = _real_vector(gradient_fn(to_physical(y)), size=size, name="gradient")
            return grad if scale is None else scale * grad

        def h(y: np.ndarray, dy: np.ndarray) -> np.ndarray:
            assert curvature_fn is not None
            out = _real_vector(
                curvature_fn(to_physical(y), to_physical(dy)),
                size=size,
                name="curvature product",
            )
            return out if scale is None else scale * out

        def p(y: np.ndarray, r: np.ndarray) -> np.ndarray:
            assert precondition is not None
            if scale is None:
                return _real_vector(
                    precondition(y, r), size=size, name="preconditioned"
                )
            out = precondition(to_physical(y), r / scale)
            return _real_vector(out, size=size, name="preconditioned") / scale

        # A restart continues with its curvature history; a fresh solve caps
        # only its first, curvature-free trial relative to the model.
        first_step_fraction = (
            self.initial_step_fraction if limit is None and restart is None else None
        )
        first_iteration = [first_step_fraction is not None]
        bound_span = (
            None
            if bounds is None
            else np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (size,))
            - np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (size,))
        )

        def step_limit_fn(y: np.ndarray, dy: np.ndarray) -> float:
            if limit is not None:
                return rms_step_limit(to_physical(dy), block_slices, limit)
            if not first_iteration[0]:
                return math.inf
            assert first_step_fraction is not None
            return relative_step_limit(
                to_physical(y),
                to_physical(dy),
                block_slices,
                first_step_fraction,
                span=bound_span,
            )

        has_step_limit = limit is not None or first_step_fraction is not None

        def transform(y: np.ndarray, dy: np.ndarray) -> np.ndarray:
            assert step_transform is not None
            transformed = _real_vector(
                step_transform(to_physical(y), to_physical(dy)),
                size=size,
                name="transformed step",
            )
            return to_scaled(transformed)

        def share(wrapper: Callable[..., Any], wrapped: Any) -> None:
            # Only SDK callables skip the optimizer's defensive copies. Scaled
            # wrappers pass and return new arrays; unscaled ones hand over the
            # optimizer's vectors and their callable's results.
            if wrapped is not None and (scale is not None or _shares(wrapped)):
                _shares_arrays(wrapper)

        share(f, value_fn)
        share(g, gradient_fn)
        share(h, curvature_fn)
        share(p, precondition)
        share(transform, step_transform)
        _shares_arrays(step_limit_fn)

        def unscale_iteration(it: InexactNewtonIteration) -> InexactNewtonIteration:
            if scale is None:
                return it
            # Read-only like the optimizer's own records; each vector is
            # rescaled only when a consumer first reads it.
            return _PhysicalIteration.of(it, scale)

        def on_iteration(it: InexactNewtonIteration) -> None:
            if it.iteration >= 1:
                first_iteration[0] = False
            physical = unscale_iteration(it)
            if history is not None:
                loss_fn = getattr(objective, "loss", None)
                loss = (
                    loss_fn(physical.model)
                    if callable(loss_fn)
                    else LossTerms(data=physical.objective)
                )
                history.record_iteration(
                    physical.model,
                    loss,
                    gradient_norm=float(np.linalg.norm(physical.gradient)),
                    step_norm=float(np.linalg.norm(physical.step)),
                    step_length=physical.step_length,
                    metrics={"optimizer": self.kind},
                )
            if callback is not None:
                callback(physical)

        scaled_bounds = None
        if bounds is not None:
            lower = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (size,))
            upper = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (size,))
            scaled_bounds = (to_scaled(lower), to_scaled(upper))
        options = self.options(max_iterations)
        if initial_objective is not None:
            options = dataclasses.replace(options, initial_objective=initial_objective)
        kwargs: Dict[str, Any] = {
            "bounds": scaled_bounds,
            "options": options,
            "preconditioner": None if precondition is None else p,
            "step_limit": step_limit_fn if has_step_limit else None,
            "step_transform": None if step_transform is None else transform,
            "callback": on_iteration,
        }
        y0 = cast(Sequence[float], to_scaled(x0))
        if restart is not None:
            # Preserve the exact saved iterate: dividing S*y by S can round
            # differently even after its physical checkpoint was validated.
            restarted = _real_vector(restart.model, size=size, name="restart model")
            if not np.array_equal(to_physical(restarted), x0):
                raise ValueError(
                    "L-BFGS restart belongs to a different model or scaling"
                )
            y0 = cast(Sequence[float], restarted)
        native = getattr(objective, "native_regularization", None)
        if native is not None:
            if step_transform is not None:
                raise ValueError(
                    "native proximal optimization does not accept an extra step transform"
                )
            # Read-only and built once: the native term stages its metric and
            # bound files once for the whole solve instead of once per prox.
            metric = _read_only(np.ones(size) if scale is None else 1.0 / scale**2)
            boxes: Dict[str, Any] = {}

            def prox(
                y: np.ndarray, tau: float, box: Tuple[np.ndarray, np.ndarray]
            ) -> np.ndarray:
                if boxes.get("box") is not box:
                    boxes.update(
                        box=box,
                        physical=tuple(_read_only(to_physical(b)) for b in box),
                    )
                return to_scaled(
                    native.prox(to_physical(y), tau, metric, boxes["physical"])
                )

            def smooth(y: np.ndarray) -> float:
                return objective.smooth_value(to_physical(y))

            def regularizer(y: np.ndarray) -> float:
                return native.value(to_physical(y))

            share(smooth, objective.smooth_value)
            share(regularizer, native.value)
            share(prox, native.prox)
            result = minimize_proximal_gradient(
                smooth,
                g,
                regularizer,
                prox,
                y0,
                bounds=scaled_bounds,
                options=options,
                callback=on_iteration,
                step_limit=step_limit_fn if has_step_limit else None,
            )
        elif self.kind == "lbfgs":
            result = minimize_lbfgs(f, g, y0, restart=restart, **kwargs)
        else:
            if curvature_fn is None:
                raise ValueError("NewtonCG requires a hessian_action")
            result = minimize_inexact_newton(f, g, h, y0, **kwargs)
        if scale is None:
            return result
        return dataclasses.replace(
            result, model=to_physical(result.model), gradient=result.gradient / scale
        )


@dataclass(frozen=True)
class LBFGS(_OptimizerConfig):
    """Projected L-BFGS configuration (see :func:`minimize_lbfgs`).

    Args:
        memory: Number of curvature pairs kept (``history_size``).
        max_iterations: Default iteration budget (a stage's ``iterations``
            overrides it).
        until_converged: Ignore outer iteration budgets, including stage
            budgets. Convergence and failed line searches still stop a stage.
        step_limit: RMS step cap per block in optimizer coordinates.
        scaling_max_ratio: Curvature floor ratio for block scaling.
        preconditioner_refresh: Re-estimate a bound preconditioner every
            that many accepted iterations.
        initial_step_fraction: Without ``step_limit``, largest first-trial
            update per block as a fraction of the block's largest model
            magnitude (default 0.05); ``None`` disables it.
    """

    memory: int = 10
    until_converged: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.memory) < 1:
            raise ValueError("memory must be positive")
        object.__setattr__(self, "memory", int(self.memory))
        object.__setattr__(self, "kind", "lbfgs")

    def options(self, max_iterations: Optional[int] = None) -> LBFGSOptions:
        options = self._common(max_iterations)
        if self.until_converged:
            options["max_iterations"] = None
        return LBFGSOptions(history_size=self.memory, **options)


@dataclass(frozen=True)
class NewtonCG(_OptimizerConfig):
    """Inexact (Gauss-)Newton-CG configuration (see :func:`minimize_inexact_newton`).

    Args:
        max_cg_iterations: Truncation limit of the inner CG solve.
        initial_forcing, minimum_forcing, maximum_forcing: Eisenstat-Walker
            forcing controls.
    """

    max_cg_iterations: Optional[int] = 20
    initial_forcing: float = 0.7
    minimum_forcing: float = 1.0e-6
    maximum_forcing: float = 0.7

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "kind", "newton_cg")

    def options(self, max_iterations: Optional[int] = None) -> InexactNewtonOptions:
        return InexactNewtonOptions(
            max_cg_iterations=self.max_cg_iterations,
            initial_forcing=self.initial_forcing,
            minimum_forcing=self.minimum_forcing,
            maximum_forcing=self.maximum_forcing,
            **self._common(max_iterations),
        )


_NONSMOOTH_GAUSS_NEWTON = (
    "GaussNewton needs a smooth objective: native TV/TGV regularization runs "
    "the proximal-gradient method of LBFGS or NewtonCG; use Tikhonov, "
    "Quadratic or GaussianPrior with GaussNewton"
)


def _trust_region_metrics(it: Any, blocks: Mapping[str, slice]) -> Dict[str, Any]:
    """Return the scalar history metrics of a trust-region Gauss-Newton record.

    ``block_step_norms`` is the JSON ``{block: ||step||}`` of the accepted
    step (physical coordinates). Other optimizers' records add nothing.
    """

    if not isinstance(it, GaussNewtonIteration):
        return {}
    step = np.asarray(it.step)
    return {
        "trust_radius": it.trust_radius,
        "next_trust_radius": it.next_trust_radius,
        "marquardt_parameter": it.marquardt_parameter,
        "gain_ratio": it.gain_ratio,
        "predicted_reduction": it.predicted_reduction,
        "actual_reduction": it.actual_reduction,
        "trust_region_trials": it.trust_region_trials,
        "boundary_step": it.boundary_step,
        "hard_case": it.hard_case,
        "active_bounds": it.active_bounds,
        "scaled_step_norm": it.scaled_step_norm,
        "hessian_refreshed": it.hessian_refreshed,
        "hessian_seconds": it.hessian_seconds,
        "hessian_eigenvalue_min": it.eigenvalue_min,
        "hessian_eigenvalue_max": it.eigenvalue_max,
        "block_step_norms": json.dumps(
            {name: float(np.linalg.norm(step[block])) for name, block in blocks.items()}
        ),
    }


@dataclass(frozen=True)
class GaussNewton:
    """Gauss-Newton with a Levenberg-Marquardt trust region.

    A configuration of
    :func:`~frequensolve.inversion.trust_region.minimize_gauss_newton_trust_region`
    for control spaces whose Gauss-Newton matrix on the free coordinates can
    be formed explicitly (at most ``max_explicit`` free DOFs; larger spaces
    use :class:`NewtonCG`). Inside :class:`FWI` every matrix is
    ``sym(Re J^H W J)[F, F]`` from one batched ``normal`` job over the
    identity directions of the free coordinates ``F`` (coordinates with equal
    lower and upper bounds are excluded) plus the Hessian of every smooth
    regularization term, built once per stage for quadratic terms. Each step
    solves the scaled trust-region subproblem exactly, so the damping enters
    the step itself, ``p = -(H + lambda D^T D)^-1 g``, and the gain ratio
    adapts ``lambda`` through the radius (More 1978; Nocedal & Wright ch. 4).

    The trust region replaces the line search, RMS step cap and
    preconditioner of :class:`LBFGS` and :class:`NewtonCG`: :class:`FWI`'s
    ``step_limit`` and ``preconditioner`` do not apply to GaussNewton stages.
    Native TV/TGV regularization needs the proximal method of those
    optimizers. Checkpoints keep the trust radius and Marquardt scaling, so a
    resumed stage continues with the same radius.

    Args:
        max_iterations: Default iteration budget (a stage's ``iterations``
            overrides it).
        initial_radius: First trust radius in the scaled norm ``||D p||``
            (optimizer coordinates); ``None`` uses ``min(||D p_GN||, 1)``.
        max_radius: Largest trust radius; ``None`` leaves it unbounded.
        eta: Gain-ratio acceptance threshold (``0 <= eta < 1/4``).
        scaling: ``"identity"`` (Levenberg; dimensionless or logarithmic
            controls) or ``"marquardt"`` (MINPACK ``D_k = max(D_{k-1},
            sqrt(diag H_k))``; invariant to the units of each coordinate).
        max_trust_region_trials: Subproblems allowed per iteration (rejected
            trials plus the accepted one); ``None`` removes the cap.
        max_explicit: Largest number of free coordinates.
        refresh: Rebuild the matrix every that many accepted iterations.
        scaling_max_ratio: Curvature floor ratio of block scaling
            (``FWI(scaling="curvature")``, a change of variables).

    The stopping tolerances (``gradient_tolerance``, ``step_tolerance``,
    ``grad_abs_tol``, ``grad_rel_tole``, ``obj_abs_tol``, ``obj_rel_tol``,
    ``objective_tolerance``, ``objective_target``,
    ``objective_tolerance_momentum``, ``objective_minimum_iterations``) and
    ``max_objective_evaluations`` and ``bound_tolerance`` follow
    :class:`LBFGS` and :class:`NewtonCG`.
    """

    max_iterations: Optional[int] = None
    initial_radius: Optional[float] = None
    max_radius: Optional[float] = None
    eta: float = 1.0e-4
    scaling: str = "identity"
    max_trust_region_trials: Optional[int] = 10
    max_explicit: int = 256
    refresh: int = 1
    gradient_tolerance: Optional[float] = None
    step_tolerance: float = 1.0e-9
    objective_tolerance: Optional[float] = None
    grad_abs_tol: float = 0.0
    grad_rel_tole: Optional[float] = None
    obj_abs_tol: float = 0.0
    obj_rel_tol: Optional[float] = None
    objective_target: Optional[float] = None
    objective_tolerance_momentum: float = 0.0
    objective_minimum_iterations: int = 1
    max_objective_evaluations: Optional[int] = None
    bound_tolerance: float = 1.0e-12
    scaling_max_ratio: Optional[float] = None

    kind: str = dataclasses.field(default="gauss_newton", init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_iterations is not None and int(self.max_iterations) < 1:
            raise ValueError("max_iterations must be positive when supplied")
        if self.scaling_max_ratio is not None:
            ratio = float(self.scaling_max_ratio)
            if not math.isfinite(ratio) or ratio < 1.0:
                raise ValueError("scaling_max_ratio must be finite and at least one")
        self.options()  # Validate every option once, at construction.

    def options(self, max_iterations: Optional[int] = None) -> GaussNewtonOptions:
        """Return the :class:`~frequensolve.inversion.trust_region.GaussNewtonOptions`."""

        limit = max_iterations if max_iterations is not None else self.max_iterations
        return GaussNewtonOptions(
            max_iterations=50 if limit is None else int(limit),
            max_objective_evaluations=self.max_objective_evaluations,
            max_trust_region_trials=self.max_trust_region_trials,
            initial_radius=self.initial_radius,
            max_radius=self.max_radius,
            eta=self.eta,
            scaling=self.scaling,
            max_explicit=self.max_explicit,
            refresh=self.refresh,
            gradient_tolerance=self.gradient_tolerance,
            step_tolerance=self.step_tolerance,
            objective_tolerance=self.objective_tolerance,
            grad_abs_tol=self.grad_abs_tol,
            grad_rel_tole=self.grad_rel_tole,
            obj_abs_tol=self.obj_abs_tol,
            obj_rel_tol=self.obj_rel_tol,
            objective_target=self.objective_target,
            objective_tolerance_momentum=self.objective_tolerance_momentum,
            objective_minimum_iterations=self.objective_minimum_iterations,
            bound_tolerance=self.bound_tolerance,
        )

    def solve(
        self,
        objective: Any,
        x0: Any,
        *,
        bounds: Optional[Tuple[Any, Any]] = None,
        preconditioner: Any = None,
        hessian_action: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        gauss_newton_matrix: Optional[
            Callable[[np.ndarray, np.ndarray], np.ndarray]
        ] = None,
        step_transform: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        history: Optional[OptimizationHistory] = None,
        callback: Optional[Callable[[InexactNewtonIteration], None]] = None,
        max_iterations: Optional[int] = None,
        initial_objective: Optional[float] = None,
        step_limit: Optional[float] = None,
        scaling: Optional[Any] = None,
        block_slices: Optional[Sequence[slice]] = None,
        space: Optional[ControlSpace] = None,
        restart: Optional[GaussNewtonRestart] = None,
    ) -> GaussNewtonResult:
        """Minimize ``objective`` from ``x0``.

        Args:
            objective: Object with ``value(x) -> float``, ``gradient(x) ->
                ndarray`` and ``gauss_newton_matrix(x, free) -> (k, k)`` (the
                matrix on the coordinate indices ``free``) or
                ``hessian_action(x, dx)`` (one action per free coordinate
                then builds the matrix); optionally ``loss(x)`` for history
                records.
            x0: Initial point in optimizer coordinates.
            bounds: ``(lower, upper)`` arrays; ``space.bounds`` when a space
                is given and ``bounds`` is omitted.
            gauss_newton_matrix, hessian_action: Override the objective's.
            history: Optional history receiving one iteration record per
                accepted iterate, with the trust-region metrics.
            callback: Called with the starting model (iteration 0) and every
                accepted
                :class:`~frequensolve.inversion.trust_region.GaussNewtonIteration`
                (physical coordinates).
            max_iterations: Iteration budget overriding the configuration.
            initial_objective: Original stage objective on restart; relative
                stopping tolerances retain this fixed reference.
            scaling: Per-DOF change-of-variables scale ``s`` (``x = s * y``)
                or a ``block -> curvature`` mapping resolved with ``space``;
                the trust region and ``D`` act on ``y``.
            block_slices: Blocks of the per-block step norms in history
                records (``space.slices`` when a space is given).
            space: Control space of ``x0`` (bounds, slices, curvature scaling).
            restart: The ``optimizer_state`` of an earlier run's record at
                ``x0`` (same scaling); continues its radius and ``D``.
            preconditioner, step_transform, step_limit: Not supported; the
                trust region bounds and scales every step.
        """

        for name, value in (
            ("preconditioner", preconditioner),
            ("step_transform", step_transform),
            ("step_limit", step_limit),
        ):
            if value is not None:
                raise ValueError(
                    f"GaussNewton takes no {name}: its trust region bounds and "
                    "scales every step (see initial_radius, max_radius, scaling)"
                )
        if getattr(objective, "native_regularization", None) is not None:
            raise ValueError(_NONSMOOTH_GAUSS_NEWTON)
        x0 = _real_vector(x0, name="initial model")
        size = x0.size
        if bounds is None and space is not None:
            bounds = space.bounds
        if block_slices is None and space is not None:
            blocks: Dict[str, slice] = dict(space.slices)
        else:
            blocks = {
                f"block_{i}": block
                for i, block in enumerate(block_slices or (slice(0, size),))
            }
        if isinstance(scaling, Mapping):
            if space is None:
                raise ValueError("curvature scaling by block requires a space")
            scaling = curvature_scaling(
                scaling, space, max_ratio=self.scaling_max_ratio
            )
        scale = None
        if scaling is not None:
            scale = _real_vector(scaling, size=size, name="scaling")
            if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
                raise ValueError("scaling must be finite and positive")
        value_fn = objective.value
        gradient_fn = objective.gradient
        matrix_fn = gauss_newton_matrix
        if matrix_fn is None:
            matrix_fn = getattr(objective, "gauss_newton_matrix", None)
        curvature_fn = hessian_action
        if curvature_fn is None:
            curvature_fn = getattr(objective, "hessian_action", None)
        if matrix_fn is None and curvature_fn is None:
            raise ValueError(
                "GaussNewton requires a gauss_newton_matrix or hessian_action"
            )

        def to_physical(y: np.ndarray) -> np.ndarray:
            return y if scale is None else scale * y

        def to_scaled(x: np.ndarray) -> np.ndarray:
            return x if scale is None else x / scale

        def f(y: np.ndarray) -> float:
            return _trial_value(value_fn, to_physical(y))

        def g(y: np.ndarray) -> np.ndarray:
            grad = _real_vector(gradient_fn(to_physical(y)), size=size, name="gradient")
            return grad if scale is None else scale * grad

        def h(y: np.ndarray, free: np.ndarray) -> np.ndarray:
            x = to_physical(y)
            if matrix_fn is not None:
                matrix = np.asarray(matrix_fn(x, free))
            else:
                assert curvature_fn is not None
                matrix = np.empty((free.size, free.size))
                for column, index in enumerate(free):
                    direction = np.zeros(size)
                    direction[index] = 1.0
                    product = _real_vector(
                        curvature_fn(x, direction), size=size, name="curvature product"
                    )
                    matrix[:, column] = product[free]
            if scale is not None:
                matrix = matrix * np.outer(scale[free], scale[free])
            return matrix

        # Only SDK callables skip the optimizer's defensive copies (see
        # ``_OptimizerConfig.solve``).
        for wrapper, wrapped in (
            (f, value_fn),
            (g, gradient_fn),
            (h, matrix_fn if matrix_fn is not None else curvature_fn),
        ):
            if scale is not None or _shares(wrapped):
                _shares_arrays(wrapper)

        def physical(it: GaussNewtonIteration) -> GaussNewtonIteration:
            if scale is None:
                return it
            # Read-only like the optimizer's own records; spaces are small.
            return dataclasses.replace(
                it,
                model=_read_only(scale * it.model),
                gradient=_read_only(it.gradient / scale),
                linearization_gradient=_read_only(it.linearization_gradient / scale),
                step=_read_only(scale * it.step),
                raw_step=_read_only(scale * it.raw_step),
            )

        def on_iteration(it: GaussNewtonIteration) -> None:
            record = physical(it)
            if history is not None:
                loss_fn = getattr(objective, "loss", None)
                loss = (
                    loss_fn(record.model)
                    if callable(loss_fn)
                    else LossTerms(data=record.objective)
                )
                history.record_iteration(
                    record.model,
                    loss,
                    gradient_norm=float(np.linalg.norm(record.gradient)),
                    step_norm=float(np.linalg.norm(record.step)),
                    step_length=record.step_length,
                    metrics={
                        "optimizer": self.kind,
                        **_trust_region_metrics(record, blocks),
                    },
                )
            if callback is not None:
                callback(record)

        scaled_bounds: Optional[Tuple[Any, Any]] = None
        if bounds is not None:
            lower = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (size,))
            upper = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (size,))
            scaled_bounds = (to_scaled(lower), to_scaled(upper))
        options = self.options(max_iterations)
        if initial_objective is not None:
            options = dataclasses.replace(options, initial_objective=initial_objective)
        y0 = cast(Sequence[float], to_scaled(x0))
        if restart is not None:
            # Preserve the exact saved iterate: dividing S*y by S can round
            # differently even after its physical checkpoint was validated.
            restarted = _real_vector(restart.model, size=size, name="restart model")
            if not np.array_equal(to_physical(restarted), x0):
                raise ValueError(
                    "Gauss-Newton restart belongs to a different model or scaling"
                )
            y0 = cast(Sequence[float], restarted)
        result = minimize_gauss_newton_trust_region(
            f,
            g,
            h,
            y0,
            bounds=scaled_bounds,
            options=options,
            callback=on_iteration,
            restart=restart,
        )
        if scale is None:
            return result
        return dataclasses.replace(
            result, model=to_physical(result.model), gradient=result.gradient / scale
        )


# ---------------------------------------------------------------------------
# stage objective
# ---------------------------------------------------------------------------


class _StageObjective:
    """Cached misfit-plus-regularization objective of one stage.

    Trial values request no covector. A gradient is requested lazily only
    when the optimizer needs it, reusing a gradient-carrying cache entry when
    one already exists. The last point's value, covector, curvature and loss
    terms are reused.  Every new evaluation is
    appended to the history with the stage metrics. The optimizer callables
    below never write or keep their array arguments and return new arrays,
    so the optimizers pass them read-only views without copying.
    """

    def __init__(
        self,
        view: ImagingProblem,
        space: ControlSpace,
        regularization: Any,
        history: Optional[OptimizationHistory],
        metrics: Mapping[str, Any],
    ) -> None:
        if isinstance(view, ImagingProblem) and any(
            t.comparison.reliability is not None
            for t in view.misfit.objective_terms([g.name for g in view.observed_groups])
        ):
            raise ValueError(
                "predicted reliability currently requires an explicit outer loop: "
                "use problem.freeze_reliability(model) for a native FWI stage, or "
                "prepare problem.linearize(model), evaluate candidates with "
                "reference.trial(candidate), then refresh at the accepted model; "
                "automatic FWI-stage reliability refresh is not supported yet"
            )
        self.view = view
        self.space = space
        self.regularization = regularization
        self.native_regularization: Any = None
        self.history = history
        self.metrics = dict(metrics)
        self.evaluations = 0
        self._point: Optional[np.ndarray] = None
        self._linearization: Optional[Linearization] = None
        self._loss: Optional[LossTerms] = None
        self._gradient: Optional[np.ndarray] = None
        # Constant (quadratic) regularization Hessian blocks of this stage,
        # by term position and free-coordinate set.
        self._regularization_blocks: Dict[Tuple[int, bytes], np.ndarray] = {}

    def vector(self, x: Any) -> ControlVector:
        return ControlVector(
            _real_vector(x, size=self.space.size, name="model"), self.space
        )

    def _evaluate(self, x: Any, *, gradient: bool = False) -> None:
        point = _real_vector(x, size=self.space.size, name="model")
        same_point = self._point is not None and np.array_equal(point, self._point)
        if same_point and (not gradient or self._gradient is not None):
            return
        vector = ControlVector(point, self.space)
        lin = self.view.linearize(vector, gradient=gradient)
        if gradient and lin.gradient is None:  # pragma: no cover - defensive
            raise RuntimeError("linearize returned no gradient")
        covector = (
            None
            if lin.gradient is None
            else np.array(lin.gradient.values, dtype=np.float64, copy=True)
        )
        if covector is not None and self.regularization is not None:
            covector += _real_vector(
                self.regularization.gradient(vector),
                size=point.size,
                name="regularization gradient",
            )
        if not same_point:
            regularization = 0.0
            if self.regularization is not None:
                regularization = float(self.regularization.value(vector))
            if self.native_regularization is not None:
                regularization += self.native_regularization.value(vector)
            # Transient jobs add their native regularization to the objective.
            in_job = float(getattr(lin, "regularization_value", 0.0))
            self._loss = LossTerms(
                data=lin.value - in_job, regularization=regularization + in_job
            )
            self._point = np.array(point, copy=True)
            self.evaluations += 1
            if self.history is not None:
                self.history.record_evaluation(
                    point,
                    self._loss,
                    gradient_norm=(
                        None if covector is None else float(np.linalg.norm(covector))
                    ),
                    metrics=self.metrics,
                )
        # Preserve the value used to accept a trial when upgrading its gradient;
        # a covector request is not another optimizer objective evaluation.
        self._linearization = lin
        self._gradient = covector

    def linearization(self, x: Any) -> Linearization:
        self._evaluate(x, gradient=True)
        assert self._linearization is not None
        return self._linearization

    @_shares_arrays
    def value(self, x: Any) -> float:
        return self.loss(x).total

    @_shares_arrays
    def smooth_value(self, x: Any) -> float:
        loss = self.loss(x)
        return (
            loss.total
            if self.native_regularization is None
            else loss.total - self.native_regularization.value(self.vector(x))
        )

    @_shares_arrays
    def gradient(self, x: Any) -> np.ndarray:
        self._evaluate(x, gradient=True)
        assert self._gradient is not None
        return np.array(self._gradient, copy=True)

    def loss(self, x: Any) -> LossTerms:
        self._evaluate(x)
        assert self._loss is not None
        return self._loss

    @_shares_arrays
    def hessian_action(self, x: Any, dx: Any) -> np.ndarray:
        lin = self.linearization(x)
        direction = self.vector(dx)
        out = np.array(
            np.asarray(lin.normal @ direction, dtype=np.float64).reshape(-1), copy=True
        )
        if self.regularization is not None:
            operator = self.regularization.hessian_operator(self.vector(x))
            out += _real_vector(
                operator @ direction,
                size=out.size,
                name="regularization curvature product",
            )
        return out

    def hessian_actions(self, x: Any, directions: Any) -> np.ndarray:
        """Return :meth:`hessian_action` for every row of ``directions``.

        One ``normal`` job serves all rows; a native Tikhonov term is applied
        in that job when it can be, other smooth terms row by row.
        """
        from ._native_regularization import BoundNativeRegularization
        from .regularization import _BoundSum

        rows = np.asarray(directions, dtype=np.float64).reshape(-1, self.space.size)
        if not len(rows):
            return np.zeros((0, self.space.size))
        lin = self.linearization(x)
        terms = [] if self.regularization is None else [self.regularization]
        if isinstance(self.regularization, _BoundSum):
            terms = list(self.regularization.terms)
        natives = [t for t in terms if isinstance(t, BoundNativeRegularization)]
        native = natives[0] if len(natives) == 1 else None
        vectors = [self.vector(row) for row in rows]
        out = np.array(
            [p.values for p in lin.apply_normal_batch(vectors, regularization=native)]
        )
        for term in terms:
            if term is native:
                continue
            operator = term.hessian_operator(self.vector(x))
            for i, direction in enumerate(vectors):
                out[i] += _real_vector(
                    operator @ direction,
                    size=out.shape[1],
                    name="regularization curvature product",
                )
        return out

    @_shares_arrays
    def gauss_newton_matrix(self, x: Any, free: Any) -> np.ndarray:
        """Return the stage Gauss-Newton matrix on the coordinate indices ``free``.

        One ``apply_normal_batch`` over the identity directions of ``free``
        (``cache=False``: one-use directions) gives ``Re(J^H W J)[free, free]``
        at the linearization of ``x``; every smooth regularization term adds
        its ``hessian_operator`` columns, computed once per stage when the
        term is quadratic (its Hessian does not depend on the model).
        """

        indices = np.asarray(free, dtype=np.intp).reshape(-1)
        size = self.space.size
        rows = np.zeros((indices.size, size))
        rows[np.arange(indices.size), indices] = 1.0
        products = _normal_batch(self.linearization(x), rows)
        matrix = np.empty((indices.size, indices.size))
        for column, product in enumerate(products):
            matrix[:, column] = _real_vector(
                getattr(product, "values", product), size=size, name="normal product"
            )[indices]
        for position, term in enumerate(_smooth_terms(self.regularization)):
            matrix += self._regularization_block(position, term, x, indices, rows)
        return matrix

    def _regularization_block(
        self,
        position: int,
        term: Any,
        x: Any,
        indices: np.ndarray,
        rows: np.ndarray,
    ) -> np.ndarray:
        """Return one term's Hessian on ``indices``, cached when constant."""

        constant = _constant_hessian(term)
        key = (position, indices.tobytes())
        if constant:
            cached = self._regularization_blocks.get(key)
            if cached is not None:
                return cached
        operator = term.hessian_operator(self.vector(x))
        block = np.empty((indices.size, indices.size))
        for column, row in enumerate(rows):
            block[:, column] = _real_vector(
                operator @ self.vector(row),
                size=self.space.size,
                name="regularization curvature product",
            )[indices]
        if constant:
            block.flags.writeable = False
            self._regularization_blocks[key] = block
        return block


def _normal_batch(linearization: Any, rows: np.ndarray) -> List[Any]:
    """Apply a linearization's normal operator to one-use directions.

    ``cache=False`` keeps the identity directions out of the memoized
    products where the linearization supports it.
    """

    batch = linearization.apply_normal_batch
    if "cache" in inspect.signature(batch).parameters:
        return list(batch(rows, cache=False))
    return list(batch(rows))


def _smooth_terms(regularization: Any) -> List[Any]:
    """Flatten a bound regularization into its summands (nested sums included)."""

    from .regularization import _BoundSum

    if regularization is None:
        return []
    if isinstance(regularization, _BoundSum):
        return [t for term in regularization.terms for t in _smooth_terms(term)]
    return [regularization]


def _constant_hessian(term: Any) -> bool:
    """Whether a bound smooth term's Hessian is the same at every model.

    Quadratic forms (an ``operator()`` ``R`` with Hessian ``R^T R``), Gaussian
    priors and native Tikhonov (whose weights are frozen in the stage's native
    context at binding) qualify; any other term is re-evaluated at every
    matrix.
    """

    from ._native_regularization import BoundNativeRegularization
    from .regularization import _BoundScaled, _BoundSum
    from .statistics import BoundGaussianPrior

    if isinstance(term, _BoundSum):
        return all(_constant_hessian(t) for t in term.terms)
    if isinstance(term, _BoundScaled):
        return _constant_hessian(term.inner)
    if isinstance(term, BoundNativeRegularization):
        return term.is_smooth
    if isinstance(term, BoundGaussianPrior):
        return True
    operator = getattr(term, "operator", None)
    return callable(operator) and operator() is not None


# ---------------------------------------------------------------------------
# FWI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FWIIteration:
    """Event passed to the :class:`FWI` callback.

    The callback sees each stage's starting model (``iteration == 0``, no step
    taken; resume and interrupt logic keys on it) and then every accepted
    iteration.
    """

    stage_index: int
    stage: Stage
    iteration: int
    stage_iteration: int
    model: ControlVector
    loss: LossTerms
    record: OptimizationRecord
    diagnostics: InexactNewtonIteration
    mode: str = "global"
    patch_name: Optional[str] = None
    sweep: Optional[int] = None


@dataclass(frozen=True)
class _ResumePlan:
    state: ControlState
    start: int
    start_iteration: int
    checkpoint: OptimizationCheckpoint
    stage_index: int
    # The stage's optimization finished; only end-of-stage work remains.
    finalize: bool = False
    summary: Optional[Dict[str, Any]] = None


class _ContinuationResult:
    """``run_continuation`` stage result carrying the unmasked active vector."""

    def __init__(self, model: np.ndarray, stage_result: StageResult) -> None:
        self.model = model
        self.stage_result = stage_result


def _gaussian_declaration(prior: Any) -> str:
    """Fingerprint authored prior fields independently of stage mesh refinement."""

    def scale(value: Any) -> Any:
        # Arrays stay arrays: ``fingerprint`` digests large ones by their bytes.
        if isinstance(value, Mapping):
            return {str(k): scale(v) for k, v in value.items()}
        if hasattr(value, "magnitude"):
            return dict(value=np.asarray(value.magnitude), units=str(value.units))
        return np.asarray(value)

    return fingerprint(
        reference=prior.reference.values,
        basis=[
            (k, prior.reference.space.block(k).basis_identity)
            for k in prior.reference.space.blocks
        ],
        std=scale(prior.std),
        mesh_measure=prior.mesh_measure,
    )


class FWI:
    """Staged full-waveform inversion over one :class:`ImagingProblem`.

    A stage with ``controls`` switches the run (from that stage on) to
    ``problem.with_controls(stage.controls)`` with the accepted state
    transferred to the new layout; :attr:`final_problem` and
    :attr:`FWIResult.problem` are the last stage's problem.

    Args:
        problem: The problem (or any object with the same ``restrict`` /
            ``linearize`` / ``state`` protocol, e.g. an extended problem) the
            first stage runs on.
        stages: :class:`Stage` sequence, a single stage, or a
            :class:`ContinuationSchedule`.
        optimizer: :class:`LBFGS` (default), :class:`NewtonCG` or
            :class:`GaussNewton`; a stage's ``optimizer`` overrides it.
        regularization: Regularization (``bind(space)`` protocol) added to the misfit; a
            stage's ``regularization`` overrides it.
        preconditioner: Preconditioner (``bind(space)`` protocol) or plain
            ``(model, g) -> ndarray`` callable; bound preconditioners are
            updated at every stage start and every
            ``optimizer.preconditioner_refresh`` iterations. GaussNewton
            stages ignore it.
        smoothing: Search-step smoothing applied by Sauce for every stage
            (overrides the problem's; ``False`` switches it off).
        step_limit: RMS step cap per block (overrides the optimizer's);
            GaussNewton stages ignore it.
        scaling: ``None``, ``"curvature"`` (estimate block curvatures with
            one JVP per block at every stage start) or a ``block ->
            curvature`` mapping, or a positive per-DOF scale array ``s``
            (``x = s * y``). Arrays must match each stage's active space;
            applied consistently to the gradient and native proximal metric.
        checkpoint: Checkpoint path (``fs-optimization-checkpoint-1`` plus a
            ``<stem>.state.h5`` control state); relative paths live in
            ``problem.workdir``.  ``None`` disables checkpointing.
        history: History path, an :class:`OptimizationHistory`, or ``None``
            for an in-memory history.
        callback: Called with an :class:`FWIIteration` at each stage's
            starting model (``iteration == 0``) and after every accepted
            iteration.
    """

    def __init__(
        self,
        problem: ImagingProblem,
        stages: Any,
        *,
        optimizer: Any = None,
        regularization: Any = None,
        preconditioner: Any = None,
        smoothing: Any = None,
        step_limit: Optional[float] = None,
        scaling: Any = None,
        checkpoint: Optional[Union[str, Path]] = None,
        history: Any = None,
        callback: Optional[Callable[[FWIIteration], None]] = None,
        patch_updates: Optional[PatchUpdates] = None,
        uncertainty: Any = None,
        curvature: Optional[CurvatureTransfer] = None,
    ) -> None:
        if patch_updates is not None and not isinstance(patch_updates, PatchUpdates):
            raise TypeError("patch_updates must be a PatchUpdates configuration")
        from .curvature import BFGSHistory
        from .statistics import BFGSUncertainty, GaussianPrior

        if uncertainty is not None and not isinstance(uncertainty, BFGSUncertainty):
            raise TypeError("uncertainty must be a BFGSUncertainty configuration")
        if curvature is not None and not isinstance(curvature, CurvatureTransfer):
            raise TypeError("curvature must be a CurvatureTransfer policy")
        self.curvature = CurvatureTransfer.reset() if curvature is None else curvature
        self._curvature_archive: Optional[BFGSHistory] = None
        self._curvature_source: Optional[_CurvatureSource] = None
        self._curvature_output: Optional[str] = None
        self.uncertainty = uncertainty
        self._uncertainty_archive: Optional[BFGSHistory] = None
        self._uncertainty_outputs: dict[str, str] = {}
        # Restart arrays of the stage being solved (see ``_write_checkpoint``).
        self._stage_files: Optional[Tuple[int, StageFiles]] = None
        self.patch_updates = patch_updates
        self.problem = problem
        self.stages: List[Stage] = _stage_list(stages)
        if patch_updates is not None and any(
            stage.patches is None and getattr(problem, "patches", None) is None
            for stage in self.stages
        ):
            raise ValueError("Local patch updates require patches in every stage")
        self._transfer_enabled = any(
            self._curvature_policy(s).method != "reset" for s in self.stages
        )
        self.optimizer = LBFGS() if optimizer is None else optimizer
        if getattr(problem, "propagation_domain", "frequency") == "time":
            from ._transient_problem import check_transient_fwi

            check_transient_fwi(
                self,
                regularization=regularization,
                preconditioner=preconditioner,
                smoothing=smoothing,
                scaling=scaling,
                patch_updates=patch_updates,
                uncertainty=uncertainty,
            )
        if self._transfer_enabled:
            if (
                patch_updates is not None
                or getattr(problem, "patches", None) is not None
                or any(s.patches is not None for s in self.stages)
            ):
                raise ValueError(
                    "Curvature transfer currently requires full-domain FWI"
                )
            if any(
                not isinstance(
                    self.optimizer if s.optimizer is None else s.optimizer, LBFGS
                )
                for s in self.stages
            ):
                raise ValueError("Curvature transfer requires LBFGS in every stage")
            problem.backend.curvature()
        if not callable(getattr(self.optimizer, "solve", None)):
            raise TypeError("optimizer must provide solve()")
        if uncertainty is not None:
            if (
                patch_updates is not None
                or getattr(problem, "patches", None) is not None
            ):
                raise ValueError("BFGS uncertainty currently requires full-domain FWI")
            if scaling is not None:
                raise ValueError(
                    "BFGS uncertainty automatically uses Gaussian prior scaling"
                )
            problem.backend.curvature()  # fail before any propagation on unsupported sites
            for i, stage in enumerate(self.stages):
                if uncertainty.stages == "final" and i != len(self.stages) - 1:
                    continue
                selected = (
                    self.optimizer if stage.optimizer is None else stage.optimizer
                )
                prior = (
                    regularization
                    if stage.regularization is None
                    else stage.regularization
                )
                if not isinstance(selected, LBFGS) or not isinstance(
                    prior, GaussianPrior
                ):
                    raise ValueError(
                        "BFGS uncertainty requires LBFGS and GaussianPrior"
                    )
                misfit = problem.misfit if stage.misfit is None else stage.misfit
                if getattr(misfit, "noise_std", None) is None:
                    raise ValueError(
                        "BFGS uncertainty requires Misfit.l2(noise_std=...)"
                    )
                if stage.loss is not None:
                    raise ValueError(
                        "BFGS uncertainty cannot override the Gaussian data loss"
                    )
        self.regularization = regularization
        self.preconditioner = preconditioner
        if _receiver_probe_request(preconditioner) is not None and (
            patch_updates is not None
            or getattr(problem, "patches", None) is not None
            or any(stage.patches is not None for stage in self.stages)
        ):
            raise ValueError(
                "Diagonal(probes='receiver') needs full-domain receiver probes; "
                "patch FWI supports probes='rademacher' or 'unit'"
            )
        if smoothing is not None and smoothing is not False:
            smoothing = control_smoothing(smoothing)
        self.smoothing = smoothing
        if self._transfer_enabled:
            # Reject proximal penalties before any solve; an explicit penalty
            # replaces the stage, workflow and problem smoothing in that order.
            for stage in self.stages:
                declared = (
                    regularization
                    if stage.regularization is None
                    else stage.regularization
                )
                if declared is None:
                    declared = next(
                        (s for s in (stage.smoothing, smoothing) if s is not None),
                        getattr(problem, "smoothing", None),
                    )
                _require_smooth_regularization(declared)
        if step_limit is not None:
            limit = float(step_limit)
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError("step_limit must be finite and positive")
            step_limit = limit
        self.step_limit = step_limit
        if isinstance(scaling, str):
            if scaling != "curvature":
                raise ValueError(
                    "scaling must be None, 'curvature', a block mapping or a per-DOF array"
                )
        elif scaling is not None and not isinstance(scaling, Mapping):
            scaling = np.array(scaling, dtype=np.float64, copy=True)
            if (
                scaling.ndim != 1
                or np.any(~np.isfinite(scaling))
                or np.any(scaling <= 0)
            ):
                raise ValueError("scaling must be a finite positive per-DOF array")
            scaling.flags.writeable = False
        self.scaling = scaling
        self.checkpoint_path: Optional[Path] = None
        if checkpoint is not None:
            path = Path(checkpoint).expanduser()
            if not path.is_absolute():
                path = Path(problem.workdir) / path
            self.checkpoint_path = path
        # Where ``run(execution=PersistentAllocation(...))`` saved the final
        # result before releasing its allocation.
        self.result_path: Optional[Path] = None
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback
        self._history_spec = history
        self._history: Optional[OptimizationHistory] = (
            history if isinstance(history, OptimizationHistory) else None
        )
        self.results: List[StageResult] = []
        self._views: Dict[str, ImagingProblem] = {}
        self._problems: Dict[int, ImagingProblem] = {}
        self._stage_inputs: Dict[str, str] = {}
        self._pml_stages: Dict[str, Dict[str, str]] = {}
        # Objective views (e.g. WRI) reject settings they cannot run before any job.
        check = getattr(problem, "_check_workflow", None)
        if callable(check):
            check("FWI", self)
        elif any(stage.penalty is not None for stage in self.stages):
            raise ValueError(_PENALTY_ERROR)

    def _preconditioner_linearization(
        self, view: Any, objective: "_StageObjective", model: Any
    ) -> Linearization:
        """Return the linearization a bound preconditioner is updated at.

        ``Diagonal(probes="receiver")`` reads the receiver-probe diagonal of
        the linearize job, so that point is linearized with the probes. The
        stage's first linearization requests them already; a refresh point
        costs one more linearize.
        """
        lin = objective.linearization(model)
        probes = _receiver_probe_request(self.preconditioner)
        if probes is None:
            return lin
        return view.linearize(
            objective.vector(model), gradient=True, receiver_diagonal=probes
        )

    def _curvature_policy(self, stage: Stage) -> CurvatureTransfer:
        """Resolve a stage override without changing the run's default policy."""
        return self.curvature if stage.curvature is None else stage.curvature

    def _curvature_configuration(self) -> list:
        return [
            dataclasses.asdict(self._curvature_policy(stage)) for stage in self.stages
        ]

    # -- stage problems

    def _problem_for(self, index: int) -> ImagingProblem:
        """Return the problem stage ``index`` runs on (built lazily).

        A stage with ``controls`` gets
        ``previous_problem.with_controls(stage.controls)``, built when first
        requested; the state is transferred from the previous problem's
        current state at that moment (the accepted state of the previous
        stage during :meth:`run`).  Stages without ``controls`` share the
        problem of the stage before them; stage 0 starts from
        :attr:`problem`.
        """

        cached = self._problems.get(index)
        if cached is not None:
            return cached
        previous = self.problem if index == 0 else self._problem_for(index - 1)
        stage = self.stages[index]
        if stage.controls is not None and not callable(
            getattr(previous, "with_controls", None)
        ):
            raise TypeError(
                f"stage {stage.label(index)!r} changes the control layout, which "
                f"needs an ImagingProblem; {type(previous).__name__} has no "
                "with_controls"
            )
        if stage.controls is None:
            problem = previous
        elif (
            isinstance(previous, ImagingProblem)
            or getattr(previous, "_binding", None) is not None
        ):
            if isinstance(previous, ImagingProblem):
                previous._ensure_registry()
            entry = self._stage_inputs.get(str(index))
            if entry is not None:
                previous.state = ControlState.load(
                    entry, previous.full_space.without_support()
                )
            elif self.checkpoint_path is not None:
                accepted = (
                    previous._require_state()
                    if isinstance(previous, ImagingProblem)
                    else previous.state
                )
                digest = block_digest(accepted.values).rsplit(":", 1)[-1][:20]
                path = (
                    self.checkpoint_path.parent
                    / f"{self.checkpoint_path.name}.stage_{index}.{digest}.h5"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                accepted.save(path)
                self._stage_inputs[str(index)] = str(path)
            if isinstance(previous, ImagingProblem):
                problem = previous.with_controls(
                    stage.controls,
                    mesh_averaging_wavelengths=stage.mesh_averaging_wavelengths,
                    transfer=resolve_transfer(
                        stage.transfer, stage.mesh_transfer, stage.mesh_smoothing_length
                    ),
                    discovery_frequencies=stage.frequencies,
                )
            else:
                if (
                    resolve_transfer(
                        stage.transfer, stage.mesh_transfer, stage.mesh_smoothing_length
                    ).method
                    != "nodal"
                ):
                    raise ValueError("Use nodal transfer on a shared material basis")
                problem = previous.with_controls(stage.controls)
        else:
            problem = previous.with_controls(stage.controls)
        self._problems[index] = problem
        return problem

    @property
    def final_problem(self) -> ImagingProblem:
        """Return the problem of the last stage built so far (:attr:`problem` before a run)."""

        if not self._problems:
            return self.problem
        return self._problems[max(self._problems)]

    # -- bookkeeping ----------------------------------------------------------

    @property
    def history(self) -> Optional[OptimizationHistory]:
        """Return the history of the current/last run."""

        return self._history

    @property
    def state_path(self) -> Optional[Path]:
        """Return the control-state file written beside the checkpoint."""

        if self.checkpoint_path is None:
            return None
        path = self._restart_store().published_model(owned=False)
        if path is not None:
            return path
        return self.checkpoint_path.with_name(self.checkpoint_path.name + ".state.h5")

    def _history_path(self) -> Optional[Path]:
        spec = self._history_spec
        if spec is None or isinstance(spec, OptimizationHistory):
            return None
        path = Path(spec).expanduser()
        if not path.is_absolute():
            path = Path(self.problem.workdir) / path
        return path

    def _history_metadata(self) -> Dict[str, Any]:
        problem = self.problem
        return {
            "problem": problem.name,
            "control_ids": ",".join(problem.full_space.blocks),
            "stages": len(self.stages),
            "optimizer": getattr(self.optimizer, "kind", type(self.optimizer).__name__),
        }

    def _open_history(self, *, resume: bool) -> OptimizationHistory:
        path = self._history_path()
        if resume and self._history is not None:
            self._history.resume("checkpoint restart")
            return self._history
        if resume and path is not None and path.is_file():
            history = OptimizationHistory.load(path)
            history.resume("checkpoint restart")
        elif self._history is not None and self._history.status == "running":
            history = self._history
        else:
            history = OptimizationHistory(path, metadata=self._history_metadata())
        self._history = history
        return history

    def _identity(self, problem: Optional[ImagingProblem] = None) -> str:
        return fingerprint(**(self.problem if problem is None else problem).identity())

    @staticmethod
    def _layout(problem: ImagingProblem) -> Tuple[str, str]:
        """Return the ``(control_ids, control_sizes)`` record of a problem."""

        full = problem.full_space
        return (
            ",".join(full.blocks),
            ",".join(str(size) for size in full.sizes.values()),
        )

    def _stage_metrics(
        self,
        index: int,
        stage: Stage,
        space: ControlSpace,
        optimizer: Any,
        regularization: Any,
    ) -> Dict[str, Any]:
        view = self._views[stage.label(index)]
        smoothing = view.smoothing
        return {
            "stage": stage.label(index),
            "stage_index": int(index),
            "frequencies": _stage_frequency_json(stage),
            **({"band_hz": json.dumps(list(stage.band))} if stage.band else {}),
            "active": ",".join(space.blocks),
            "optimizer": getattr(optimizer, "kind", type(optimizer).__name__),
            "regularization": (
                None if regularization is None else type(regularization).__name__
            ),
            "smoothing": None if smoothing is None else smoothing.kind,
        }

    def _checkpoint_metadata(
        self,
        index: int,
        stage: Stage,
        space: ControlSpace,
        *,
        stage_iteration: int,
        completed: bool,
        history: OptimizationHistory,
    ) -> Dict[str, Any]:
        problem = self._problem_for(index)
        support = fingerprint(support=space.support_masks()).removeprefix("sha256:")
        return {
            "schema": CHECKPOINT_SCHEMA,
            "stage_inputs": json.dumps(self._stage_inputs, sort_keys=True),
            "pml_stages": json.dumps(self._pml_stages, sort_keys=True),
            "native_regularization": json.dumps(
                getattr(self, "_native_checkpoint", None)
            ),
            "problem": problem.name,
            "identity": self._identity(problem),
            # The control layout of this stage's problem (stages with
            # ``controls`` change it); resume rebuilds the same layout.
            "control_ids": self._layout(problem)[0],
            "control_sizes": self._layout(problem)[1],
            "stage_index": int(index),
            "stage_name": stage.label(index),
            "initial_objective": self._stage_initial_objective,
            "stage_iteration": int(stage_iteration),
            "stage_iterations": int(stage.iterations),
            "stage_completed": bool(completed),
            "active": ",".join(space.blocks),
            "frequencies": _stage_frequency_json(stage),
            **({"band_hz": json.dumps(list(stage.band))} if stage.band else {}),
            "support": support,
            "history_iteration": history.iteration_count,
            # The optimizer coordinates of mechanism blocks are physical /
            # s_ref; the checkpointed model is only meaningful under the same
            # reference scales (resume pins or checks them).
            "mechanism_scaling": json.dumps(
                dict(sorted(_mechanism_scaling(problem).items()))
            ),
        }

    def _write_checkpoint(
        self,
        index: int,
        stage: Stage,
        view: ImagingProblem,
        space: ControlSpace,
        model: np.ndarray,
        loss: LossTerms,
        *,
        stage_iteration: int,
        completed: bool,
        history: OptimizationHistory,
        finished: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Publish one checkpoint generation.

        Control-sized restart arrays (curvature pairs, the optimizer iterate,
        coordinate scaling and the archive seed) go to the bounded
        ``<stem>.restart`` store, each written once; the checkpoint metadata
        only references them. Once the checkpoint has atomically replaced its
        predecessor, restart files and patch model epochs it no longer
        references are deleted. ``finished`` marks an optimized stage whose
        end-of-stage factorizations are still pending.
        """
        if self.checkpoint_path is None:
            return
        state = view.state_from(ControlVector(model, space))
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        patched = getattr(view, "patches", None) is not None
        data = state.to_file()
        bases = json.dumps(_model_bases(state.space), sort_keys=True)
        epoch = _state_epoch(data, bases)
        store = self._restart_store()
        state_path = store.model_path(epoch)
        previous = store.published_model()
        # Leave the last committed state untouched until the pointer switches.
        if previous != state_path or not state_path.is_file():
            with atomic_output_path(state_path) as temporary:
                data.write(temporary)
        metadata = self._checkpoint_metadata(
            index,
            stage,
            space,
            stage_iteration=stage_iteration,
            completed=completed,
            history=history,
        )
        metadata["state_path"] = str(state_path)
        metadata.update(model_bases=bases, model_epoch=epoch, state_version=2)
        metadata.update(self._stage_declarations(index, stage, view, space))
        record = getattr(view, "_checkpoint_record", None)
        if callable(record):
            # Objective views pin per-stage settings (WRI normalization) for resume.
            metadata["objective_record"] = json.dumps(record(), sort_keys=True)
        metadata["uncertainty_config"] = json.dumps(
            None if self.uncertainty is None else dataclasses.asdict(self.uncertainty)
        )
        metadata["uncertainty_outputs"] = json.dumps(self._uncertainty_outputs)
        metadata["curvature_config"] = json.dumps(self._curvature_configuration())
        metadata["curvature_output"] = self._curvature_output
        metadata["curvature_source_stage"] = (
            None if self._curvature_source is None else self._curvature_source.index
        )
        restart, local = self._restart_record(index, completed)
        metadata["restart"] = json.dumps(restart)
        if restart is not None or patched:
            metadata["optimizer_config"] = getattr(self, "_optimizer_config", None)
        if self._uncertainty_archive is not None:
            metadata["uncertainty_prior"] = self._uncertainty_prior
        if finished is not None:
            metadata["stage_finished"] = True
            metadata["stage_status"] = int(finished["status"])
            metadata["stage_message"] = str(finished["message"])
            metadata["stage_success"] = bool(finished["success"])
        if patched:
            metadata["stage_identity"] = self._identity(view)
            assert view._patch_runtime is not None
            metadata["patch_runtime"] = json.dumps(
                view._patch_runtime.checkpoint(), sort_keys=True
            )
            metadata["patch_updates"] = json.dumps(
                None if self.patch_updates is None else self.patch_updates.to_dict()
            )
            metadata["local_updates"] = json.dumps(local)
        OptimizationCheckpoint(
            model=model,
            iteration=history.iteration_count,
            evaluations=history.evaluation_count,
            loss=loss,
            metadata=metadata,
        ).save(self.checkpoint_path)
        # The new generation is published: drop everything it superseded.
        store.commit(restart)
        if previous is not None and previous != state_path:
            previous.unlink(missing_ok=True)

    # -- restart arrays ---------------------------------------------------------

    def _restart_store(self) -> RestartStore:
        assert self.checkpoint_path is not None
        store = getattr(self, "_restarts", None)
        if store is None or store.checkpoint != self.checkpoint_path:
            store = RestartStore(self.checkpoint_path)
            self._restarts = store
        return store

    def _stage_files_for(self, index: int) -> StageFiles:
        """Return the restart directory of this run of stage ``index``."""
        current = getattr(self, "_stage_files", None)
        if current is None or current[0] != index:
            current = (index, self._restart_store().new_stage(index))
            self._stage_files = current
        return current[1]

    def _stage_declarations(
        self, index: int, stage: Stage, view: ImagingProblem, space: ControlSpace
    ) -> Dict[str, Any]:
        """Return penalty and operator declarations a resume must match.

        Computed once per stage space: fingerprinting a Gaussian prior or
        binding a custom penalty per checkpoint would repeat control-sized work.
        """
        cached = getattr(self, "_declarations", None)
        if cached is not None and cached[0] == index and cached[1] is space:
            return dict(cached[2])
        from .statistics import GaussianPrior

        prior_spec = (
            self.regularization
            if stage.regularization is None
            else stage.regularization
        )
        declarations: Dict[str, Any] = {
            "gaussian_prior": (
                None
                if not isinstance(prior_spec, GaussianPrior)
                else _gaussian_declaration(prior_spec)
            )
        }
        if self._transfer_enabled or self.uncertainty is not None:
            effective_regularization = (
                view.smoothing if prior_spec is None else prior_spec
            )
            declarations["curvature_regularization_declaration"] = (
                _checkpoint_regularization_identity(effective_regularization, space)
            )
            declarations["curvature_operator_configuration"] = (
                _checkpoint_operator_configuration(self.scaling, self.preconditioner)
            )
        self._declarations = (index, space, declarations)
        return dict(declarations)

    def _restart_record(
        self, index: int, completed: bool
    ) -> Tuple[Optional[Dict[str, Any]], Any]:
        """Persist this generation's new restart arrays; return its references.

        Returns the JSON restart record (``None`` when the checkpoint needs no
        arrays) and the local patch progress with its optimizer states and
        scalings replaced by file references. Pairs shared by the optimizer
        restart and the curvature archive are stored once.
        """
        local = getattr(self, "_local_checkpoint", None)
        live = local is not None and any(
            isinstance(entry.get("optimizer_state"), LBFGSRestart)
            or isinstance(entry.get("scaling"), np.ndarray)
            for entry in local.get("proposals", {}).values()
        )
        # A completed stage resumes at the next one: it keeps no restart arrays.
        state = None if completed else getattr(self, "_optimizer_checkpoint", None)
        archive = None if completed else self._curvature_archive
        if archive is None and not completed:
            archive = self._uncertainty_archive
        scaling = None if completed else getattr(self, "_optimizer_scaling", None)
        if state is None and archive is None and scaling is None and not live:
            return None, local
        files = self._stage_files_for(index)
        names = set()
        if archive is not None or scaling is not None:
            arrays: Dict[str, Optional[np.ndarray]] = dict(scaling=scaling)
            if archive is not None:
                arrays["base_inverse_diagonal"] = archive.base_inverse_diagonal
                if archive.seed_rank:
                    arrays["seed_modes"] = archive.seed_modes
                    arrays["seed_eigenvalues"] = archive.seed_eigenvalues
            names.add(
                files.put(
                    "stage.h5",
                    arrays,
                    attrs=dict(
                        archive=(
                            None
                            if archive is None
                            else dict(
                                state=archive.state,
                                coordinates=archive.coordinates,
                                provenance=archive.provenance,
                            )
                        ),
                        units=getattr(self, "_uncertainty_units", None),
                    ),
                )
            )
        optimizer = None
        if state is not None:
            # An unscaled optimizer iterate is the checkpoint model itself.
            optimizer = files.save_state(state, model=scaling is not None)
            names |= state_files(optimizer)
        archived = None
        if archive is not None:
            steps = () if state is None else state.steps
            if len(archive.pairs[0]) != len(steps) or any(
                a is not b for a, b in zip(archive.pairs[0], steps)
            ):
                raise RuntimeError(
                    "The curvature archive and the optimizer restart diverged"
                )
            archived = dict(
                accepted_iterations=archive.accepted_iterations, stage=archive._stage
            )
        if live:
            assert local is not None
            proposals = {}
            for key, entry in local["proposals"].items():
                entry = dict(entry)
                prefix = f"patch_{key}_"
                if isinstance(entry.get("optimizer_state"), LBFGSRestart):
                    entry["optimizer_state"] = files.save_state(
                        entry["optimizer_state"], prefix
                    )
                    names |= state_files(entry["optimizer_state"])
                if isinstance(entry.get("scaling"), np.ndarray):
                    name = files.put(
                        f"{prefix}scaling_{int(entry['iteration'])}.h5",
                        dict(scaling=entry["scaling"]),
                    )
                    entry["scaling"] = {"file": name}
                    names.add(name)
                proposals[key] = entry
            local = {**local, "proposals": proposals}
        record = dict(
            schema=RESTART_SCHEMA,
            directory=files.name,
            files=sorted(names),
            optimizer=optimizer,
            archive=archived,
        )
        return record, local

    def _restore_restart(
        self,
        index: int,
        record: Optional[Mapping[str, Any]],
        checkpoint: OptimizationCheckpoint,
        meta: Mapping[str, Any],
    ) -> None:
        """Load the restart arrays a checkpoint references for stage ``index``."""
        from .curvature import BFGSHistory

        state = None
        scaling = None
        files = None
        if record is not None:
            files = self._restart_store().open_stage(record)
            self._resume_files = (index, files)
            arrays: Dict[str, np.ndarray] = {}
            attrs: Dict[str, Any] = {}
            if "stage.h5" in record["files"]:
                arrays, attrs = files.get("stage.h5")
            scaling = arrays.get("scaling")
            if record["optimizer"] is not None:
                state = files.load_state(record["optimizer"], checkpoint.model)
            if record["archive"] is not None:
                identities = attrs["archive"]
                archive = BFGSHistory(
                    arrays["base_inverse_diagonal"],
                    state=identities["state"],
                    coordinates=identities["coordinates"],
                    seed_modes=arrays.get("seed_modes"),
                    seed_eigenvalues=arrays.get("seed_eigenvalues"),
                    provenance=identities["provenance"],
                )
                if isinstance(state, LBFGSRestart):
                    # The archive and the optimizer share the loaded pairs.
                    archive._set_pairs(
                        state.steps, state.gradient_differences, state.pair_ids
                    )
                archive._accepted_iterations = int(
                    record["archive"]["accepted_iterations"]
                )
                archive._stage = record["archive"]["stage"]
                self._resume_curvature = (index, archive)
            self._resume_units = attrs.get("units")
        self._resume_optimizer = (index, state, meta.get("optimizer_config"), scaling)
        local = getattr(self, "_resume_local", None)
        if local is not None and local[0] == index and local[1] is not None:
            for entry in local[1]["proposals"].values():
                if isinstance(entry.get("optimizer_state"), Mapping):
                    if files is None:
                        raise ValueError("Checkpoint local updates lack restart files")
                    entry["optimizer_state"] = files.load_state(
                        entry["optimizer_state"]
                    )
                if isinstance(entry.get("scaling"), Mapping):
                    if files is None:
                        raise ValueError("Checkpoint local updates lack restart files")
                    entry["scaling"] = files.get(entry["scaling"]["file"])[0]["scaling"]

    # -- resume ---------------------------------------------------------------

    def _restart_model(self) -> None:
        """Import only the accepted controls into the current problem."""
        path = self.checkpoint_path
        if path is None or not path.is_file():
            raise FileNotFoundError(
                'resume="model" requires an existing FWI checkpoint'
            )
        meta = OptimizationCheckpoint.load(path).metadata
        if meta.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"{path} is not a current FWI checkpoint")
        # Resolve the new registry before matching control bases and sizes.
        space = self.problem.full_space.without_support()
        if "model_bases" in meta:
            saved = json.loads(meta["model_bases"])
            for name, digest in _model_bases(space).items():
                if saved.get(name) != digest:
                    raise ValueError(
                        f"Checkpoint block {name!r} has a different control basis. "
                        "Load the original controls and transfer the model explicitly."
                    )
        elif meta.get("identity") != self._identity():
            raise ValueError(
                "This older checkpoint lacks control basis information. "
                "Load it with its original problem before transferring the model."
            )
        self.problem.state = _checkpoint_state(meta, space)

    def _resume_plan(self) -> Optional[_ResumePlan]:
        path = self.checkpoint_path
        if path is None or not path.is_file():
            return None
        checkpoint = OptimizationCheckpoint.load(path)
        meta = checkpoint.metadata
        schema = meta.get("schema")
        if schema in _LEGACY_CHECKPOINT_SCHEMAS:
            raise ValueError(
                f"{path} is an {schema} checkpoint, which kept optimizer restart "
                "state as JSON lists; this FrequenSolve version cannot resume it. "
                "Rerun with run(resume=False) or remove the checkpoint."
            )
        if schema != CHECKPOINT_SCHEMA:
            raise ValueError(f"{path} is not an FWI checkpoint")
        if meta.get("problem") != self.problem.name:
            raise ValueError(
                f"checkpoint {path} belongs to problem {meta.get('problem')!r}, "
                f"not {self.problem.name!r}"
            )
        index = int(meta["stage_index"])
        if not 0 <= index < len(self.stages):
            raise ValueError("Checkpoint stage index is outside the configured stages")
        from .statistics import GaussianPrior

        prior_spec = (
            self.regularization
            if self.stages[index].regularization is None
            else self.stages[index].regularization
        )
        declaration = (
            None
            if not isinstance(prior_spec, GaussianPrior)
            else _gaussian_declaration(prior_spec)
        )
        if meta.get("gaussian_prior") != declaration:
            raise ValueError("Checkpoint Gaussian prior declaration changed")
        configured = (
            None if self.uncertainty is None else dataclasses.asdict(self.uncertainty)
        )
        if json.loads(meta.get("uncertainty_config", "null")) != configured:
            raise ValueError("Checkpoint uncertainty configuration changed")
        self._uncertainty_outputs = json.loads(meta.get("uncertainty_outputs", "{}"))
        configured_curvature = meta.get("curvature_config")
        if configured_curvature is None:
            if self._transfer_enabled:
                raise ValueError("Checkpoint has no curvature-transfer configuration")
        elif json.loads(configured_curvature) != self._curvature_configuration():
            raise ValueError("Checkpoint curvature-transfer configuration changed")
        self._curvature_output = meta.get("curvature_output")
        if meta.get("uncertainty_prior") is not None:
            self._resume_uncertainty = (index, meta["uncertainty_prior"])
        self._resume_initial_objective = (index, meta.get("initial_objective"))
        self._resume_regularization = (
            index,
            json.loads(meta.get("native_regularization", "null")),
        )
        if index >= len(self.stages):
            raise ValueError(
                f"checkpoint stage index {index} exceeds the {len(self.stages)} stages"
            )
        # Rebuild the control layout the checkpointed stage ran on (stage
        # ``controls`` of every stage up to it) before comparing layouts.
        self._stage_inputs = json.loads(meta.get("stage_inputs", "{}"))
        self._pml_stages = json.loads(meta.get("pml_stages", "{}"))
        problem = self._problem_for(index)
        # A fresh problem has no mesh block sizes until Sauce supplies its
        # registry. Discover them before checking the saved layout.
        if isinstance(problem, ImagingProblem) and not problem.full_space.resolved:
            problem._ensure_registry()
        if self._curvature_output:
            from .statistics import UncertaintyResult

            source_index = int(meta["curvature_source_stage"])
            source_problem = self._problem_for(source_index)
            self._curvature_source = _CurvatureSource(
                source_index,
                UncertaintyResult.load(
                    self._curvature_output,
                    source_problem.full_space,
                    native=problem.backend.curvature(),
                ),
            )
        patch_record = meta.get("patch_runtime")
        if patch_record is not None:
            configured = (
                None if self.patch_updates is None else self.patch_updates.to_dict()
            )
            if json.loads(meta.get("patch_updates", "null")) != configured:
                raise ValueError("Checkpoint patch-update mode or settings changed")
            self._resume_local = (index, json.loads(meta.get("local_updates", "null")))
        if patch_record is not None:
            from ._patch_problem import _PatchRuntime

            view = self.stages[index].view(problem)
            runtime = _PatchRuntime.restore(view, json.loads(patch_record))
            if meta.get("stage_identity") != self._identity(
                self._smoothed_view(view, self.stages[index])
            ):
                raise ValueError("Checkpoint patch stage objective or settings changed")
            view._patch_runtime = runtime
            runtime.problem = view
            self._views[self.stages[index].label(index)] = view
        elif getattr(problem, "patches", None) is not None:
            raise ValueError("Patch checkpoint omits its frozen stage and meshes")
        control_ids, control_sizes = self._layout(problem)
        if meta.get("control_ids") != control_ids:
            raise ValueError(
                "checkpoint control blocks do not match the problem: "
                f"{meta.get('control_ids')} != {control_ids}"
            )
        if meta.get("control_sizes") != control_sizes:
            raise ValueError(
                "checkpoint control sizes do not match the problem: "
                f"{meta.get('control_sizes')} != {control_sizes}"
            )
        if meta.get("identity") != self._identity(problem):
            raise ValueError(
                "checkpoint identity does not match the problem (simulation, "
                "control layout, observed data, misfit or smoothing changed). "
                'Use run(resume="model") to import compatible controls and run all stages afresh.'
            )
        stage = self.stages[index]
        expected_active = ",".join(stage.view(problem).space.blocks)
        if meta.get("active") != expected_active:
            raise ValueError(
                f"checkpoint stage {index} activates {meta.get('active')!r}; the "
                f"configured stage activates {expected_active!r}"
            )
        expected_frequencies = _stage_frequency_json(stage)
        if meta.get("frequencies") != expected_frequencies:
            raise ValueError(
                f"checkpoint stage {index} frequencies {meta.get('frequencies')} "
                f"differ from the configured {expected_frequencies}"
            )
        expected_band = json.dumps(list(stage.band)) if stage.band else None
        if meta.get("band_hz") != expected_band:
            raise ValueError(
                f"checkpoint stage {index} passband {meta.get('band_hz')} differs "
                f"from the configured {expected_band}"
            )
        restore = getattr(stage.view(problem), "_restore_checkpoint_record", None)
        if callable(restore):
            recorded = meta.get("objective_record")
            restore(None if recorded is None else json.loads(recorded))
        state = _checkpoint_state(meta, problem.full_space.without_support())
        if self._transfer_enabled or self.uncertainty is not None:
            # Declarations were written from the stage view a solve uses,
            # including the workflow-level smoothing override.
            checkpoint_view = self._smoothed_view(stage.view(problem), stage)
            declaration_space = checkpoint_view.space.without_support()
            declaration_space = declaration_space.with_support(
                {
                    name: mask
                    for name, mask in state.space.support_masks().items()
                    if name in declaration_space.blocks
                }
            )
            effective_regularization = (
                checkpoint_view.smoothing if prior_spec is None else prior_spec
            )
            expected_declaration = _checkpoint_regularization_identity(
                effective_regularization, declaration_space
            )
            if "curvature_regularization_declaration" not in meta:
                raise ValueError(
                    "Checkpoint lacks curvature regularization declaration; start a fresh run"
                )
            if meta["curvature_regularization_declaration"] != expected_declaration:
                raise ValueError(
                    "Checkpoint curvature regularization declaration changed"
                )
            expected_operator = _checkpoint_operator_configuration(
                self.scaling, self.preconditioner
            )
            if meta.get("curvature_operator_configuration") != expected_operator:
                raise ValueError(
                    "Checkpoint scaling or fixed preconditioner configuration changed"
                )
        recorded = meta.get("mechanism_scaling")
        if recorded:
            scaling = {str(k): float(v) for k, v in json.loads(recorded).items()}
            pin = getattr(problem, "_pin_mechanism_scaling", None)
            if scaling and callable(pin):
                try:
                    pin(scaling, state.scaling_units)
                except ValueError as exc:
                    raise ValueError(
                        f"checkpoint {path} was written with other mechanism "
                        f"reference scales: {exc}"
                    ) from exc
        stage_iteration = int(meta.get("stage_iteration", 0))
        completed = bool(meta.get("stage_completed"))
        stage_optimizer = self.optimizer if stage.optimizer is None else stage.optimizer
        reached_budget = (
            not getattr(stage_optimizer, "until_converged", False)
            and stage_iteration >= stage.iterations
        )
        # A stage that still owes end-of-stage factorizations is complete only
        # once its completed checkpoint exists: its last iteration checkpoint
        # already reaches the budget, and an optimizer may also stop early.
        finalize = (
            not completed
            and any(self._stage_factorizations(index))
            and (bool(meta.get("stage_finished")) or reached_budget)
        )
        if completed or (not finalize and reached_budget):
            return _ResumePlan(state, index + 1, 0, checkpoint, index)
        self._restore_restart(
            index, json.loads(meta.get("restart", "null")), checkpoint, meta
        )
        summary = None
        if meta.get("stage_finished"):
            summary = dict(
                status=int(meta["stage_status"]),
                message=str(meta["stage_message"]),
                success=bool(meta["stage_success"]),
            )
        return _ResumePlan(
            state,
            index,
            stage_iteration,
            checkpoint,
            index,
            finalize=finalize,
            summary=summary,
        )

    def _skipped_result(
        self, index: int, stage: Stage, history: OptimizationHistory
    ) -> StageResult:
        """Summarize a stage completed by an earlier run from the history."""

        records = [
            r
            for r in history.iterations
            if r.metrics.get("stage_index") == index and r.accepted is not False
        ]
        if records:
            initial, final = records[0].loss, records[-1].loss
            stage_iteration = int(records[-1].metrics.get("stage_iteration", 0))
        else:
            initial = final = LossTerms(data=0.0)
            stage_iteration = stage.iterations
        view = stage.view(self._problem_for(index))
        uncertainty_result = None
        if str(index) in self._uncertainty_outputs:
            from .statistics import UncertaintyResult

            uncertainty_result = UncertaintyResult.load(
                self._uncertainty_outputs[str(index)],
                view.full_space,
                native=view.backend.curvature(),
            )
        return StageResult(
            index=index,
            name=stage.label(index),
            frequencies=stage._frequency_values(),
            band_hz=stage.band,
            active=view.space.blocks,
            iterations=0,
            stage_iteration=stage_iteration,
            success=True,
            status=0,
            message="completed by an earlier run",
            initial_loss=initial,
            final_loss=final,
            resumed=True,
            skipped=True,
            uncertainty=uncertainty_result,
        )

    # -- stage solves ---------------------------------------------------------

    def _scaling_for(self, lin: Linearization, space: ControlSpace) -> Optional[Any]:
        if self.scaling is None:
            return None
        if isinstance(self.scaling, Mapping):
            return dict(self.scaling)
        if isinstance(self.scaling, np.ndarray):
            if self.scaling.shape != (space.size,):
                raise ValueError(
                    "scaling array must match the active stage control space"
                )
            return self.scaling.copy()
        return block_curvatures(lin, seed=20260829)

    def solve_stage(
        self,
        stage: Stage,
        state: Optional[ControlState] = None,
        *,
        index: Optional[int] = None,
        start_iteration: int = 0,
    ) -> StageResult:
        """Solve one stage from ``state`` (default: the problem's current state).

        The accepted vector is written back into ``problem.state``.  Custom
        loops call this directly; :meth:`run` uses it through
        :func:`run_continuation`.
        """

        if not isinstance(stage, Stage):
            raise TypeError("stage must be a Stage")
        if index is None:
            index = self.stages.index(stage) if stage in self.stages else 0
        if state is not None:
            self._problem_for(index).state = state
        if self._history is None:
            self._history = self._open_history(resume=False)
        return self._solve_stage(index, stage, start_iteration)

    def _match_stage_pml(
        self,
        index: int,
        view: ImagingProblem,
        *,
        resuming: bool,
        survey: Optional[int] = None,
    ) -> ImagingProblem:
        """Pin the accepted stage-entry material across candidate evaluations."""
        from frequensolve.mesh._stage_snapshot import PatchStageSnapshot

        from .joint import JointProblem

        if isinstance(view, JointProblem):
            result = copy.copy(view)
            children = []
            for i, (weight, child) in enumerate(view.terms):
                # Snapshot the same accepted point used in the joint solve.
                child.state = view._child_state(view.state, view._names[i], child)
                children.append(
                    (
                        weight,
                        self._match_stage_pml(
                            index, child, resuming=resuming, survey=i
                        ),
                    )
                )
            result.terms = tuple(children)
            return result
        stage_key = str(index) if survey is None else f"{index}/{survey}"
        # Only frequency-domain tasks consume a frozen exterior PML snapshot.
        if getattr(view, "propagation_domain", "frequency") != "frequency":
            return view
        if not isinstance(view, ImagingProblem) or view.patches is not None:
            return view
        if view._pml_stage is not None:
            return view
        record = self._pml_stages.get(stage_key)
        if record is not None:
            manifest = Path(record["manifest"])
            snapshot = PatchStageSnapshot.read(manifest, identity=record["identity"])
            return view.freeze_pml(manifest.parent, stage=snapshot)
        if resuming or view.simulation.physics != "acoustic":
            return view
        if any(block.kind == "interface" for block in view.full_space.resolved_blocks):
            return view
        if not any(
            isinstance(spec, MeshParameters) for spec in view.full_space.specs.values()
        ):
            return view
        if not any(
            any(condition.split(":", 1)[0] == "pml" for condition in bc.conditions)
            for bc in view.simulation.BCs
        ):
            return view
        if not view._solver_supports(
            "imaging.pml.stage_boundary", require_catalog=True
        ):
            return view

        label = f"stage_{index:03d}_{uuid.uuid4().hex[:12]}"
        directory = view.workdir / "pml_stages" / label
        matched = view.freeze_pml(directory)
        assert matched._pml_stage is not None
        self._pml_stages[stage_key] = matched._pml_stage.to_fs()
        return matched

    def _solve_stage(
        self,
        index: int,
        stage: Stage,
        start_iteration: int,
        *,
        expected_model: Optional[np.ndarray] = None,
    ) -> StageResult:
        stage_started = perf_counter()
        problem = self._problem_for(index)
        history = self._history
        assert history is not None
        label = stage.label(index)
        view = self._views.get(label)
        if view is None:
            view = stage.view(problem)
            self._views[label] = view
        if self.smoothing is not None and stage.smoothing is None:
            view = view.restrict(
                smoothing=None if self.smoothing is False else self.smoothing
            )
            self._views[label] = view
        view = self._match_stage_pml(index, view, resuming=start_iteration > 0)
        self._views[label] = view
        optimizer = self.optimizer if stage.optimizer is None else stage.optimizer
        gauss_newton = getattr(optimizer, "kind", None) == "gauss_newton"
        regularization = (
            self.regularization
            if stage.regularization is None
            else stage.regularization
        )
        remaining = (
            None
            if getattr(optimizer, "until_converged", False)
            else stage.iterations - int(start_iteration)
        )
        if remaining is not None and remaining < 1:
            raise ValueError(
                f"stage {label!r} has no iterations left ({start_iteration} of "
                f"{stage.iterations} done)"
            )

        capture_uncertainty = self.uncertainty is not None and (
            self.uncertainty.stages == "all" or index == len(self.stages) - 1
        )
        capture_curvature = capture_uncertainty or self._transfer_enabled
        self._uncertainty_archive = None
        self._curvature_archive = None
        self._optimizer_checkpoint = None
        self._optimizer_scaling = None
        self._local_checkpoint = None
        self._uncertainty_units = None
        resumed_files = getattr(self, "_resume_files", None)
        self._stage_files = (
            resumed_files
            if resumed_files is not None
            and resumed_files[0] == index
            and start_iteration > 0
            else None
        )
        if self._transfer_enabled:
            optimizer = dataclasses.replace(optimizer, preconditioner_refresh=None)
        if capture_uncertainty:
            assert self.uncertainty is not None
            from .statistics import GaussianPrior

            if not isinstance(optimizer, LBFGS) or not isinstance(
                regularization, GaussianPrior
            ):
                raise ValueError("BFGS uncertainty requires LBFGS and GaussianPrior")
            if getattr(view.misfit, "noise_std", None) is None:
                raise ValueError(
                    "BFGS uncertainty requires a Gaussian noise declaration"
                )
            optimizer = dataclasses.replace(
                optimizer,
                memory=max(optimizer.memory, stage.iterations),
                curvature_tolerance=max(
                    optimizer.curvature_tolerance, self.uncertainty.curvature_tolerance
                ),
                preconditioner_refresh=None,
            )

        # Transient jobs evaluate native Tikhonov themselves: bind it to the
        # stage view (at the stage's first model) before the first job, which
        # then prepares the stage context. TV/TGV stay a proximal term bound
        # below from the first linearization, as in the frequency domain.
        in_job = None
        proximal = None
        transient = getattr(view, "propagation_domain", "frequency") == "time"
        if transient:
            from ._transient_problem import TransientImagingProblem

            view = cast(TransientImagingProblem, view).regularized(
                view.smoothing if regularization is None else regularization
            )
            in_job = view.regularization
            proximal = view.proximal_regularization
            resumed = getattr(self, "_resume_regularization", None)
            if resumed is not None and resumed[0] == index:
                if (resumed[1] is None) != (in_job is None and proximal is None):
                    raise ValueError(
                        "checkpoint native regularization configuration changed"
                    )
                if in_job is not None:
                    in_job.restore(resumed[1])

        # First linearization of the stage: adopts the support masks that
        # define the stage space (held fixed until the next transition).
        timing_backend = getattr(view, "backend", None)
        timing_snapshot = (
            timing_backend.timing_snapshot() if timing_backend is not None else None
        )
        probes = None if gauss_newton else _receiver_probe_request(self.preconditioner)
        first = (
            view.linearize(gradient=True)
            if probes is None
            else view.linearize(gradient=True, receiver_diagonal=probes)
        )
        space = view.space
        x0 = np.array(first.point.values, dtype=np.float64, copy=True)
        if expected_model is not None:
            if expected_model.shape != x0.shape or not np.allclose(
                expected_model, x0, rtol=0.0, atol=1.0e-12
            ):
                raise ValueError(
                    f"checkpoint model for stage {label!r} does not match the "
                    "state it references (support masks or block layout changed)"
                )
            x0 = np.array(expected_model, copy=True)
        lower, upper = space.bounds
        x0 = np.clip(x0, lower, upper)

        from frequensolve.imaging._native_regularization import (
            bind_workflow_regularization,
        )

        # Explicit stage/workflow regularization overrides the inherited native
        # smoothing configuration; it is never silently counted twice.
        regularization = view.smoothing if regularization is None else regularization
        if proximal is not None:
            bound_regularization, native_regularization = bind_workflow_regularization(
                proximal, space, view, first
            )
        elif transient:
            # Already in every job's objective and covector (see above).
            bound_regularization, native_regularization = None, None
        else:
            bound_regularization, native_regularization = bind_workflow_regularization(
                regularization, space, view, first
            )
        resumed = getattr(self, "_resume_regularization", None)
        if in_job is None and resumed is not None and resumed[0] == index:
            if (resumed[1] is None) != (native_regularization is None):
                raise ValueError(
                    "checkpoint native regularization configuration changed"
                )
            if native_regularization is not None:
                native_regularization.restore(resumed[1])
        self._native_checkpoint = (
            in_job.checkpoint()
            if in_job is not None
            else (
                None
                if native_regularization is None
                else native_regularization.checkpoint()
            )
        )
        # Preserve native contexts in checkpoints, while smooth Tikhonov uses
        # the requested optimizer and its exact coefficient gradient/Hessian.
        if native_regularization is not None and native_regularization.is_smooth:
            if bound_regularization is None:
                bound_regularization = native_regularization
            else:
                from .regularization import Sum, _BoundSum

                bound_regularization = _BoundSum(
                    Sum(
                        bound_regularization.regularization,
                        native_regularization.regularization,
                    ),
                    space,
                    [bound_regularization, native_regularization],
                )
            native_regularization = None
        if gauss_newton and native_regularization is not None:
            raise ValueError(_NONSMOOTH_GAUSS_NEWTON)
        if self.patch_updates is not None:
            from ._patch_updates import solve_local_stage

            local_result = solve_local_stage(
                self,
                index,
                stage,
                start_iteration,
                view,
                first,
                bound_regularization,
                native_regularization,
                stage_started=stage_started,
            )
            if timing_snapshot is not None:
                assert timing_backend is not None
                local_result = dataclasses.replace(
                    local_result,
                    metrics={
                        **local_result.metrics,
                        **timing_backend.cost_since(timing_snapshot),
                    },
                )
            return local_result
        metrics = self._stage_metrics(index, stage, space, optimizer, regularization)
        if native_regularization is not None:
            metrics["optimizer"] = "proximal_gradient"
        objective = _StageObjective(view, space, bound_regularization, history, metrics)
        objective.native_regularization = native_regularization
        initial_loss = objective.loss(x0)
        self._stage_initial_objective = initial_loss.total
        if start_iteration > 0:
            reference_index, reference = getattr(
                self, "_resume_initial_objective", (index, None)
            )
            if reference_index != index:
                reference = None
            if reference is None:
                records = [
                    r
                    for r in history.iterations
                    if r.metrics.get("stage_index") == index
                ]
                if not records:
                    raise ValueError(
                        "Cannot resume relative tolerances without the stage's initial objective"
                    )
                reference = records[0].loss.total
            self._stage_initial_objective = float(reference)
        linearizations_before = objective.evaluations

        # The trust-region scaling of GaussNewton replaces any preconditioner.
        preconditioner = (
            self.preconditioner
            if native_regularization is None and not gauss_newton
            else None
        )
        if gauss_newton and self.preconditioner is not None:
            warnings.warn(
                f"stage {label!r} uses GaussNewton, which ignores the FWI "
                "preconditioner (its trust-region scaling D replaces it)",
                stacklevel=3,
            )
        bound_preconditioner: Any = None
        if preconditioner is not None and callable(
            getattr(preconditioner, "bind", None)
        ):
            bound_preconditioner = preconditioner.bind(space)
            bound_preconditioner.update(
                self._preconditioner_linearization(view, objective, x0),
                regularization=bound_regularization,
            )
            preconditioner = bound_preconditioner
        refresh = getattr(optimizer, "preconditioner_refresh", None)
        scaling = self._scaling_for(objective.linearization(x0), space)
        curvature_provenance = {
            "mode": "reset",
            "target_stage": index,
            "hessian_actions": 0,
        }
        if capture_curvature:
            from .curvature import BFGSHistory
            from .regularization import Identity
            from .statistics import BoundGaussianPrior, _linear_materials

            if native_regularization is not None:
                raise ValueError(
                    "Curvature transfer requires a smooth objective without proximal regularization"
                )
            _linear_materials(space)
            if capture_uncertainty:
                assert isinstance(bound_regularization, BoundGaussianPrior)
                scaling = bound_regularization.std.copy()
            elif isinstance(scaling, Mapping):
                scaling = curvature_scaling(
                    scaling, space, max_ratio=optimizer.scaling_max_ratio
                )
            resumed_optimizer = getattr(self, "_resume_optimizer", None)
            if (
                resumed_optimizer is not None
                and resumed_optimizer[0] == index
                and start_iteration > 0
            ):
                if resumed_optimizer[2] != repr(optimizer):
                    raise ValueError("Checkpoint optimizer configuration changed")
                scaling = (
                    None
                    if resumed_optimizer[3] is None
                    else np.asarray(resumed_optimizer[3])
                )
            scale = np.ones(space.size) if scaling is None else np.asarray(scaling)
            if self.preconditioner is None:
                physical_base = scale**2
            elif isinstance(self.preconditioner, Identity):
                physical_base = np.ones(space.size)
            elif (
                bound_preconditioner is not None
                and getattr(bound_preconditioner, "inverse", None) is not None
            ):
                physical_base = bound_preconditioner.inverse.inverse_diagonal
            else:
                raise ValueError(
                    "BFGS curvature requires a known fixed diagonal preconditioner"
                )
            prior_identity = _regularization_identity(bound_regularization)
            # Array digests, not JSON lists: identities stay O(1) in memory.
            coordinates = fingerprint(
                prior=prior_identity,
                scaling=_configuration_value(scale),
                blocks=space.blocks,
                support={
                    k: _configuration_value(v) for k, v in space.support_masks().items()
                },
                basis=[space.block(k).basis_identity for k in space.blocks],
            )
            objective_id = fingerprint(stage=view.identity(), prior=prior_identity)
            resumed_archive = None
            resumed_curvature = getattr(self, "_resume_curvature", None)
            if (
                resumed_curvature is not None
                and resumed_curvature[0] == index
                and start_iteration > 0
            ):
                resumed_archive = resumed_curvature[1]
                resumed_uq = getattr(self, "_resume_uncertainty", None)
                if (
                    capture_uncertainty
                    and resumed_uq is not None
                    and resumed_uq[0] == index
                    and resumed_uq[1] != prior_identity
                ):
                    raise ValueError("Checkpoint Gaussian prior changed")
            if resumed_archive is not None:
                archive = resumed_archive
                if archive.coordinates != coordinates or archive.state != objective_id:
                    raise ValueError(
                        "Checkpoint curvature objective or coordinates changed"
                    )
                curvature_provenance = archive.provenance
            else:
                initial_scale = None
                seed = None
                policy = self._curvature_policy(stage)
                source = self._curvature_source
                transfer = policy.method != "reset" and source is not None
                # Plain L-BFGS rescales its initial inverse by a dynamic gamma
                # that a frozen stage history cannot follow; measure the scale
                # once instead (one Hessian action per stage, inside the
                # refresh's normal job when the stage refreshes curvature).
                measure = self.preconditioner is None and not capture_uncertainty
                fold = measure and transfer and policy.method == "refresh"
                if measure and not fold:
                    initial_scale = _initial_scale(
                        objective, x0, physical_base, (lower, upper)
                    )
                    physical_base *= initial_scale
                if transfer:
                    assert source is not None
                    if source.index >= index:
                        raise ValueError(
                            "Curvature source must precede the target stage"
                        )
                    native = view.backend.curvature()
                    seed = _prepare_seed(
                        policy,
                        source,
                        space,
                        native,
                        physical_base,
                        objective,
                        x0,
                        state=objective_id,
                        coordinates=coordinates,
                        index=index,
                        scale_bounds=(lower, upper) if fold else None,
                    )
                    curvature_provenance = seed.provenance
                    if fold:
                        initial_scale = float(seed.provenance["initial_scale"])
                        physical_base *= initial_scale
                    if capture_uncertainty and curvature_provenance.get("inherited"):
                        raise ValueError(
                            "BFGS uncertainty requires refreshed curvature; warm-start inheritance is an optimizer metric"
                        )
                curvature_provenance["history_scope"] = (
                    "full_stage" if capture_uncertainty else "limited_memory"
                )
                curvature_provenance["initial_scale"] = initial_scale
                # The history adopts the seed modes in optimizer coordinates;
                # the seed releases its block so one copy stays resident.
                modes, eigenvalues = (None, None) if seed is None else seed.take(scale)
                seed = None
                archive = BFGSHistory(
                    physical_base / scale**2,
                    state=objective_id,
                    coordinates=coordinates,
                    seed_modes=modes,
                    seed_eigenvalues=eigenvalues,
                    provenance=curvature_provenance,
                )
                del modes
            preconditioner = _history_inverse(archive, scale)
            bound_preconditioner = None
            refresh = None
            if capture_uncertainty:
                self._uncertainty_archive = archive
                self._uncertainty_prior = prior_identity
                self._uncertainty_units = dict(
                    getattr(bound_regularization, "units", {})
                )
            if self._transfer_enabled:
                self._curvature_archive = archive

        optimizer_restart = None
        # GaussNewton checkpoints its trust radius and Marquardt scaling.
        keeps_restart = (
            getattr(view, "patches", None) is not None
            or capture_curvature
            or gauss_newton
        )
        if keeps_restart:
            if isinstance(scaling, Mapping):
                scaling = curvature_scaling(
                    scaling, space, max_ratio=optimizer.scaling_max_ratio
                )
            resumed_optimizer = getattr(self, "_resume_optimizer", None)
            if (
                resumed_optimizer is not None
                and resumed_optimizer[0] == index
                and start_iteration > 0
            ):
                if resumed_optimizer[2] != repr(optimizer):
                    raise ValueError("Checkpoint optimizer configuration changed")
                optimizer_restart = resumed_optimizer[1]
                scaling = (
                    None
                    if resumed_optimizer[3] is None
                    else np.asarray(resumed_optimizer[3])
                )
            self._optimizer_checkpoint = optimizer_restart
            self._optimizer_config = repr(optimizer)
            self._optimizer_scaling = (
                None if scaling is None else np.asarray(scaling, dtype=np.float64)
            )
        step_limit = self.step_limit
        if step_limit is None:
            step_limit = getattr(optimizer, "step_limit", None)
        if gauss_newton:
            if step_limit is not None:
                warnings.warn(
                    f"stage {label!r} uses GaussNewton, which ignores the FWI "
                    "step_limit (its trust radius bounds every step)",
                    stacklevel=3,
                )
            step_limit = None

        self._write_checkpoint(
            index,
            stage,
            view,
            space,
            x0,
            initial_loss,
            stage_iteration=start_iteration,
            completed=False,
            history=history,
        )

        stage_blocks = space.slices

        def on_iteration(it: InexactNewtonIteration) -> None:
            if capture_uncertainty:
                archive(it)
            elif capture_curvature:
                if it.optimizer_state is None:
                    raise ValueError(
                        "Curvature transfer requires an optimizer checkpoint"
                    )
                # Share the optimizer's limited-memory pairs (no copies).
                archive._follow(it.optimizer_state)
            if keeps_restart:
                self._optimizer_checkpoint = it.optimizer_state
            loss = objective.loss(it.model)
            stage_iteration = start_iteration + it.iteration
            record = history.record_iteration(
                it.model,
                loss,
                gradient_norm=float(np.linalg.norm(it.gradient)),
                step_norm=float(np.linalg.norm(it.step)),
                step_length=it.step_length,
                metrics={
                    **metrics,
                    "stage_iteration": stage_iteration,
                    "projected_gradient_norm": it.projected_gradient_norm,
                    "forcing": it.forcing,
                    "cg_iterations": it.cg_iterations,
                    "cg_relative_residual": it.cg_relative_residual,
                    "negative_curvature": it.negative_curvature,
                    "steepest_descent_fallback": it.steepest_descent_fallback,
                    "line_search_evaluations": it.line_search_evaluations,
                    "directional_derivative": it.directional_derivative,
                    "objective_relative_reduction": it.objective_relative_reduction,
                    **_trust_region_metrics(it, stage_blocks),
                },
            )
            self._write_checkpoint(
                index,
                stage,
                view,
                space,
                it.model,
                loss,
                stage_iteration=stage_iteration,
                completed=False,
                history=history,
            )
            if (
                bound_preconditioner is not None
                and refresh is not None
                and it.iteration > 0
                and it.iteration % int(refresh) == 0
            ):
                bound_preconditioner.update(
                    self._preconditioner_linearization(view, objective, it.model),
                    regularization=bound_regularization,
                )
            if self.callback is not None:
                self.callback(
                    FWIIteration(
                        stage_index=index,
                        stage=stage,
                        iteration=it.iteration,
                        stage_iteration=stage_iteration,
                        model=ControlVector(it.model, space),
                        loss=loss,
                        record=record,
                        diagnostics=it,
                    )
                )

        curvature = (
            objective.hessian_action
            if getattr(optimizer, "kind", None) == "newton_cg"
            else None
        )
        result = optimizer.solve(
            objective,
            x0,
            bounds=(lower, upper),
            preconditioner=preconditioner,
            hessian_action=curvature,
            callback=on_iteration,
            max_iterations=remaining,
            initial_objective=self._stage_initial_objective,
            step_limit=step_limit,
            scaling=scaling,
            space=space,
            **(
                {"restart": optimizer_restart}
                if gauss_newton
                or (
                    (getattr(view, "patches", None) is not None or capture_curvature)
                    and getattr(optimizer, "kind", None) == "lbfgs"
                )
                else {}
            ),
        )
        final = ControlVector(result.model, space)
        # The next stage may change the mesh. Sample each accepted model on
        # its own basis, without another linearization or mass scaling.
        if getattr(first, "job", None) is not None and any(
            block.kind == "mesh" for block in space.resolved_blocks
        ):
            from ._field_export import StageFieldSource

            final._field_factory = StageFieldSource(view, first.job)
        problem.state = view.state_from(final)
        final_loss = objective.loss(result.model)
        stage_iteration = start_iteration + int(result.iterations)
        uncertainty_result = None
        if capture_curvature:
            if any(self._stage_factorizations(index)):
                # A walltime kill during the factorizations below resumes in
                # finalize-only mode instead of optimizing the stage again.
                self._write_checkpoint(
                    index,
                    stage,
                    view,
                    space,
                    result.model,
                    final_loss,
                    stage_iteration=stage_iteration,
                    completed=False,
                    history=history,
                    finished=dict(
                        status=int(result.status),
                        message=str(result.message),
                        success=bool(result.success) or int(result.status) >= 0,
                    ),
                )
            uncertainty_result = self._factorize_stage(
                index,
                view,
                space,
                final,
                archive,
                scale,
                optimizer,
                curvature_provenance,
                getattr(self, "_uncertainty_units", None),
            )
        self._write_checkpoint(
            index,
            stage,
            view,
            space,
            result.model,
            final_loss,
            stage_iteration=stage_iteration,
            completed=True,
            history=history,
        )
        # Exhausting a stage's iteration budget (status 0) is the normal way a
        # continuation stage ends; only negative optimizer statuses (failed
        # line search, evaluation limit, no descent direction) are failures.
        stage_result = StageResult(
            index=index,
            name=label,
            frequencies=stage._frequency_values(),
            band_hz=stage.band,
            active=space.blocks,
            iterations=int(result.iterations),
            stage_iteration=stage_iteration,
            success=bool(result.success) or int(result.status) >= 0,
            status=int(result.status),
            message=str(result.message),
            initial_loss=initial_loss,
            final_loss=final_loss,
            evaluations=int(result.objective_evaluations),
            linearizations=objective.evaluations - linearizations_before + 1,
            resumed=start_iteration > 0,
            vector=final,
            space=space,
            uncertainty=uncertainty_result,
            metrics={
                "optimizer": metrics["optimizer"],
                "curvature_transfer": curvature_provenance,
                "elapsed_seconds": perf_counter() - stage_started,
                "elapsed_scope": "stage preparation, evaluations, reductions and checkpoint writes",
                "gradient_evaluations": int(result.gradient_evaluations),
                "hessian_products": int(result.hessian_products),
                "cg_iterations": int(result.cg_iterations),
                "line_search_evaluations": int(result.line_search_evaluations),
                "negative_curvature_events": int(result.negative_curvature_events),
                "steepest_descent_fallbacks": int(result.steepest_descent_fallbacks),
                "frozen_dofs": int(space.support.frozen_count),
                "gradient_norm": float(np.linalg.norm(result.gradient)),
                **(
                    {
                        "trust_radius": result.trust_radius,
                        "hessian_refreshes": int(result.hessian_refreshes),
                        "trust_region_trials": int(result.trust_region_trials),
                    }
                    if isinstance(result, GaussNewtonResult)
                    else {}
                ),
            },
        )
        if timing_snapshot is not None:
            assert timing_backend is not None
            stage_result = dataclasses.replace(
                stage_result,
                metrics={
                    **stage_result.metrics,
                    **timing_backend.cost_since(timing_snapshot),
                },
            )
        self.results.append(stage_result)
        return stage_result

    def _smoothed_view(self, view: ImagingProblem, stage: Stage) -> ImagingProblem:
        """Apply the workflow-level smoothing override exactly as a stage solve does."""
        if self.smoothing is not None and stage.smoothing is None:
            return view.restrict(
                smoothing=None if self.smoothing is False else self.smoothing
            )
        return view

    def _stage_factorizations(self, index: int) -> Tuple[bool, bool]:
        """Return whether stage ``index`` ends with (uncertainty, transfer) factors.

        Transfer factors exist only for a following stage that seeds from
        them; nothing is factorized after a stage nobody reads.
        """
        uncertainty = self.uncertainty is not None and (
            self.uncertainty.stages == "all" or index == len(self.stages) - 1
        )
        transfer = (
            self._transfer_enabled
            and index + 1 < len(self.stages)
            and self._curvature_policy(self.stages[index + 1]).method != "reset"
        )
        return uncertainty, transfer

    def _factorize_stage(
        self,
        index: int,
        view: ImagingProblem,
        space: ControlSpace,
        final: ControlVector,
        archive: Any,
        scale: np.ndarray,
        optimizer: Any,
        provenance: Mapping[str, Any],
        units: Optional[Mapping[str, Any]],
    ) -> Any:
        """Run the stage's single end-of-stage BFGS factorization, if anyone uses it.

        Posterior uncertainty for this stage and the next stage's curvature
        transfer share one ``bfgs_rsvd`` of the archive at the larger of their
        ranks (an unlimited uncertainty rank covers both); its saved factors
        serve both. Returns the uncertainty result, or ``None``.
        """
        uncertainty, transfer = self._stage_factorizations(index)
        if self._transfer_enabled:
            # A later stage must never seed from an older band's factors.
            self._curvature_source = None
            self._curvature_output = None
        if not (uncertainty or transfer):
            return None
        from .statistics import UncertaintyResult

        if uncertainty:
            lower, upper = space.bounds
            tolerance = optimizer.bound_tolerance
            if np.any(
                np.isclose(final.values, lower, rtol=0, atol=tolerance)
            ) or np.any(np.isclose(final.values, upper, rtol=0, atol=tolerance)):
                raise ValueError(
                    "BFGS posterior approximation does not support active parameter bounds"
                )
        transfer_rank = (
            min(space.size, max(self._curvature_policy(s).rank for s in self.stages))
            if transfer
            else None
        )
        if uncertainty:
            assert self.uncertainty is not None
            rank = self.uncertainty.rank
            if rank is not None and transfer_rank is not None:
                rank = max(rank, transfer_rank)
            curvature_tolerance = max(
                optimizer.curvature_tolerance, self.uncertainty.curvature_tolerance
            )
        else:
            rank, curvature_tolerance = transfer_rank, optimizer.curvature_tolerance
        native = view.backend.curvature()
        factors = native.bfgs_uncertainty(
            archive,
            prior_std=scale,
            rank=rank,
            curvature_tolerance=curvature_tolerance,
        )
        result = UncertaintyResult(
            factors,
            final,
            native=native,
            units=units if uncertainty else None,
            provenance=dict(provenance),
        )
        directory = (
            Path(self._problem_for(index).workdir)
            / ("uncertainty" if uncertainty else "curvature")
            / f"stage_{index}_{factors.path.parent.name}"
        )
        saved = str(result.save(directory))
        if uncertainty:
            self._uncertainty_outputs[str(index)] = saved
        if transfer:
            self._curvature_output = saved
            self._curvature_source = _CurvatureSource(index, result)
        return result if uncertainty else None

    def _stage_optimizer(self, index: int, stage: Stage) -> Any:
        """Return the optimizer configuration a curvature-capturing stage ran with."""
        optimizer = self.optimizer if stage.optimizer is None else stage.optimizer
        if self._transfer_enabled:
            optimizer = dataclasses.replace(optimizer, preconditioner_refresh=None)
        if self._stage_factorizations(index)[0]:
            assert self.uncertainty is not None
            optimizer = dataclasses.replace(
                optimizer,
                memory=max(optimizer.memory, stage.iterations),
                curvature_tolerance=max(
                    optimizer.curvature_tolerance, self.uncertainty.curvature_tolerance
                ),
                preconditioner_refresh=None,
            )
        return optimizer

    def _finalize_stage(
        self, index: int, stage: Stage, plan: _ResumePlan
    ) -> StageResult:
        """Finish a stage whose optimization an earlier run completed.

        The earlier run reached the stage's last accepted iterate (or its
        optimizer stopped) but was interrupted before the end-of-stage
        factorizations or the completed checkpoint. Restore the archived
        curvature pairs, run only those factorizations and publish the
        completed checkpoint; no objective is evaluated and the optimizer
        does not run again.
        """
        started = perf_counter()
        problem = self._problem_for(index)
        history = self._history
        assert history is not None and problem.state is not None
        label = stage.label(index)
        view = self._smoothed_view(stage.view(problem), stage)
        view = self._match_stage_pml(index, view, resuming=True)
        view._adopt_masks(
            {
                name: mask
                for name, mask in problem.state.space.support_masks().items()
                if name in view.space.blocks
            }
        )
        self._views[label] = view
        space = view.space
        restored = getattr(self, "_resume_curvature", None)
        resumed_optimizer = getattr(self, "_resume_optimizer", None)
        if (
            restored is None
            or restored[0] != index
            or resumed_optimizer is None
            or resumed_optimizer[0] != index
        ):
            raise ValueError(
                f"checkpoint of stage {label!r} lacks the curvature archive its "
                "end-of-stage factorization needs"
            )
        optimizer = self._stage_optimizer(index, stage)
        if resumed_optimizer[2] != repr(optimizer):
            raise ValueError("Checkpoint optimizer configuration changed")
        archive = restored[1]
        scaling = resumed_optimizer[3]
        scale = np.ones(space.size) if scaling is None else np.asarray(scaling)
        model = np.array(plan.checkpoint.model, copy=True)
        final = ControlVector(model, space)
        reference = getattr(self, "_resume_initial_objective", (index, None))
        if reference[0] == index and reference[1] is not None:
            self._stage_initial_objective = float(reference[1])
        native_record = getattr(self, "_resume_regularization", (index, None))
        self._native_checkpoint = (
            native_record[1] if native_record[0] == index else None
        )
        self._optimizer_config = resumed_optimizer[2]
        self._optimizer_checkpoint = resumed_optimizer[1]
        self._optimizer_scaling = scaling
        self._local_checkpoint = None
        if self._transfer_enabled:
            self._curvature_archive = archive
        uncertainty = self._stage_factorizations(index)[0]
        self._uncertainty_archive = archive if uncertainty else None
        resumed_prior = getattr(self, "_resume_uncertainty", None)
        self._uncertainty_prior = (
            resumed_prior[1]
            if resumed_prior is not None and resumed_prior[0] == index
            else None
        )
        resumed_files = getattr(self, "_resume_files", None)
        self._stage_files = (
            resumed_files if resumed_files and resumed_files[0] == index else None
        )
        provenance = archive.provenance
        uncertainty_result = self._factorize_stage(
            index,
            view,
            space,
            final,
            archive,
            scale,
            optimizer,
            provenance,
            getattr(self, "_resume_units", None),
        )
        self._write_checkpoint(
            index,
            stage,
            view,
            space,
            model,
            plan.checkpoint.loss,
            stage_iteration=plan.start_iteration,
            completed=True,
            history=history,
        )
        records = [
            r
            for r in history.iterations
            if r.metrics.get("stage_index") == index and r.accepted is not False
        ]
        summary: Dict[str, Any] = dict(
            status=0,
            message="stage iteration budget reached by an earlier run",
            success=True,
        )
        summary.update(plan.summary or {})
        result = StageResult(
            index=index,
            name=label,
            frequencies=stage._frequency_values(),
            band_hz=stage.band,
            active=space.blocks,
            iterations=0,
            stage_iteration=plan.start_iteration,
            success=bool(summary["success"]),
            status=int(summary["status"]),
            message=str(summary["message"]),
            initial_loss=records[0].loss if records else plan.checkpoint.loss,
            final_loss=plan.checkpoint.loss,
            resumed=True,
            vector=final,
            space=space,
            uncertainty=uncertainty_result,
            metrics={
                "optimizer": getattr(optimizer, "kind", type(optimizer).__name__),
                "curvature_transfer": provenance,
                "finalized_after_resume": True,
                "elapsed_seconds": perf_counter() - started,
                "elapsed_scope": "end-of-stage factorizations and checkpoint writes",
            },
        )
        self.results.append(result)
        return result

    # -- run ------------------------------------------------------------------

    def run(
        self, resume: Union[bool, Literal["model"]] = True, *, execution: Any = None
    ) -> FWIResult:
        """Run staged inversion, optionally inside one persistent allocation.

        The run advances ``problem.state``: every accepted iterate is written
        to it, and it holds the final model on return (also
        :attr:`FWIResult.state`). Keep ``problem.state.copy()`` first to return
        to the starting model.

        Pass ``resume="model"`` after changing the survey or mesh to load just
        the checkpoint controls into a compatible parameterization. All stages
        run from the beginning with fresh optimizer history. Accepted iterates
        update the configured checkpoint.

        ``execution=PersistentAllocation(...)`` owns an allocation for the
        entire workflow and releases it on success, failure or interruption,
        unless its ``linger`` keeps it for reuse (then the workflow detaches).
        Passing an already-open ``AllocationSession`` borrows it without
        closing it. Derived problems, preparation, solver postprocessing and
        curvature all use that executor. Existing site behavior is unchanged
        when ``execution`` is omitted.

        An owned allocation's final result is saved (:meth:`FWIResult.save`)
        under ``<workdir>/fwi_results/session_<id>`` before the allocation is
        released, even without a checkpoint; :attr:`result_path` names it.
        Release failures after a successful inversion return the result with
        a ``RuntimeWarning`` naming the session and allocation.
        """
        from frequensolve.orchestrator.sites.execution import (
            PersistentAllocation,
            execution_scope,
        )

        if execution is None:
            return self._run(resume=resume)
        site = self.problem.site
        owned = isinstance(execution, PersistentAllocation)
        executor: Any = None
        result: Optional[FWIResult] = None
        try:
            with contextlib.ExitStack() as stack:
                if owned:
                    executor = stack.enter_context(execution.open(site))
                else:
                    executor = execution
                    if (
                        executor is not site
                        and getattr(executor, "base_site", None) is not site
                    ):
                        raise ValueError(
                            "execution must be an open session for the problem's site"
                        )
                    executor._require_ready()
                stack.enter_context(execution_scope(site, executor))
                result = self._run(resume=resume)
                if owned:
                    self._persist_result(result, executor)
        except Exception as error:
            if result is None:
                raise
            # Teardown must not discard a completed inversion.
            identity = _session_identity(executor)
            saved = (
                f"; it was also saved to {self.result_path}"
                if self.result_path is not None
                else ""
            )
            logger.warning(
                "Releasing %s after FWI completed failed: %s",
                identity,
                error,
                exc_info=error,
            )
            warnings.warn(
                f"FWI completed but releasing {identity} failed: {error}. The "
                f"result is returned{saved}.",
                RuntimeWarning,
                stacklevel=2,
            )
        assert result is not None
        return result

    def _persist_result(self, result: FWIResult, executor: Any) -> None:
        """Save the final result before an owned allocation is released."""

        workdir = getattr(self.problem, "workdir", None)
        if workdir is None:
            return
        name = getattr(executor, "session_id", None) or uuid.uuid4().hex
        directory = Path(workdir) / "fwi_results" / f"session_{name}"
        try:
            result.save(directory)
        except Exception as exc:  # saving must not discard the result
            warnings.warn(
                f"Could not save the FWI result to {directory} before releasing "
                f"{_session_identity(executor)}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return
        self.result_path = directory
        logger.info(
            "Saved the final FWI result to %s before releasing %s",
            directory,
            _session_identity(executor),
        )

    def _run(self, resume: Union[bool, Literal["model"]] = True) -> FWIResult:
        """Run every stage and return the :class:`FWIResult`.

        With ``resume=True`` (default) a checkpoint written by an earlier run
        of the same problem and stage list is picked up: completed stages are
        skipped and an interrupted stage continues from its last accepted
        iterate with the remaining budget.  A checkpoint of a different
        problem, block layout, stage active set or frequencies is rejected.

        Stages with ``controls`` switch to a problem built with
        :meth:`ImagingProblem.with_controls` at their transition (the
        accepted state is transferred to the new layout);
        :attr:`FWIResult.problem` and :attr:`FWIResult.state` are those of
        the last stage.
        """

        self.results = []
        self._views = {}
        self._problems = {}
        self._stage_inputs = {}
        self._pml_stages = {}
        self._curvature_source = None
        self._curvature_output = None
        self._curvature_archive = None
        self._uncertainty_archive = None
        self._uncertainty_outputs = {}
        for key in (
            "_resume_curvature",
            "_resume_initial_objective",
            "_resume_regularization",
            "_resume_uncertainty",
            "_resume_optimizer",
            "_resume_local",
            "_resume_files",
            "_resume_units",
            "_stage_files",
            "_declarations",
            "_restarts",
        ):
            self.__dict__.pop(key, None)
        if resume == "model":
            self._restart_model()
            resume = False
        elif not isinstance(resume, bool):
            raise ValueError('resume must be True, False or "model"')
        plan = self._resume_plan() if resume else None
        if plan is not None:
            # ``_resume_plan`` built the checkpointed stage's problem.
            self._problem_for(plan.stage_index).state = plan.state
            start, start_iteration = plan.start, plan.start_iteration
        else:
            start, start_iteration = 0, 0
            if self.problem.state is None:
                self.problem.linearize(gradient=False)  # registry discovery
        remaining = self.stages[start:]
        if not remaining:
            history = self._history
            if history is None:
                path = self._history_path()
                if path is not None and path.is_file():
                    history = OptimizationHistory.load(path)
                else:
                    history = OptimizationHistory(
                        path, metadata=self._history_metadata()
                    )
                self._history = history
            if history.status == "running":
                history.finish("converged", "every stage completed by an earlier run")
            stages = tuple(
                self._skipped_result(i, s, history) for i, s in enumerate(self.stages)
            )
            final_problem = self._problem_for(len(self.stages) - 1)
            assert final_problem.state is not None
            return FWIResult(
                state=final_problem.state,
                history=history,
                stages=stages,
                checkpoint=self.checkpoint_path,
                problem=final_problem,
            )
        history = self._open_history(resume=plan is not None)
        skipped = [
            self._skipped_result(i, s, history)
            for i, s in enumerate(self.stages[:start])
        ]
        expected = (
            None if plan is None or plan.start_iteration == 0 else plan.checkpoint.model
        )
        index_of = {s.label(i): i for i, s in enumerate(self.stages)}
        schedule = ContinuationSchedule(
            tuple(
                stage.to_continuation_stage(i) for i, stage in enumerate(self.stages)
            )[start:]
        )
        first_stage = self.stages[start]
        first_problem = self._problem_for(start)
        first_view = self._views.get(first_stage.label(start))
        if first_view is None:
            first_view = first_stage.view(first_problem)
            self._views[first_stage.label(start)] = first_view
        assert first_problem.state is not None
        initial = first_view.vector(first_problem.state).values

        def solve(cs: ContinuationStage, _model: np.ndarray) -> _ContinuationResult:
            index = index_of[cs.name]
            stage = self.stages[index]
            resumed = index == start
            if resumed and plan is not None and plan.finalize:
                result = self._finalize_stage(index, stage, plan)
            else:
                result = self._solve_stage(
                    index,
                    stage,
                    start_iteration if resumed else 0,
                    expected_model=expected if resumed else None,
                )
            view = self._views[cs.name]
            state = self._problem_for(index).state
            assert state is not None
            model = state.vector(view.space.without_support()).values
            return _ContinuationResult(model, result)

        def transition(
            previous: ContinuationStage,
            following: ContinuationStage,
            accepted: np.ndarray,
        ) -> Sequence[float]:
            # Write the accepted vector into the previous stage's state
            # (idempotent: the stage solve already did) and build the next
            # stage's view, which adopts fresh support masks from its first
            # linearize.  A stage with ``controls`` gets a new problem whose
            # state is the accepted state transferred to the new layout, so
            # the returned vector may differ in size from ``accepted``.
            previous_index = index_of[previous.name]
            previous_problem = self._problem_for(previous_index)
            previous_view = self._views[previous.name]
            assert previous_problem.state is not None
            previous_problem.state = previous_problem.state.with_update(
                previous_view.space.without_support(), accepted
            )
            next_index = index_of[following.name]
            next_problem = self._problem_for(next_index)
            next_view = self.stages[next_index].view(next_problem)
            self._views[following.name] = next_view
            assert next_problem.state is not None
            return cast(Sequence[float], next_view.vector(next_problem.state).values)

        try:
            run_continuation(
                schedule, cast(Sequence[float], initial), solve, transition=transition
            )
        except BaseException as exc:
            if history.status == "running":
                history.finish("stopped", f"{type(exc).__name__}: {exc}")
            raise
        stages = tuple(skipped) + tuple(self.results)
        success = all(s.success for s in self.results)
        history.finish("converged" if success else "stopped", stages[-1].message)
        final_problem = self._problem_for(len(self.stages) - 1)
        assert final_problem.state is not None
        return FWIResult(
            state=final_problem.state,
            history=history,
            stages=stages,
            checkpoint=self.checkpoint_path,
            problem=final_problem,
        )


def _session_identity(executor: Any) -> str:
    """Describe an execution session so a user can reattach or release it."""

    session = getattr(executor, "session_id", None)
    allocation = getattr(executor, "allocation_id", None)
    if session is None and allocation is None:
        return f"execution {type(executor).__name__}"
    return f"session {session} (Slurm allocation {allocation})"


# ---------------------------------------------------------------------------
# LSRTM
# ---------------------------------------------------------------------------

# Normal jobs spent on the 1/lambda_max step estimate of proximal LS-RTM.
_POWER_ITERATIONS = 2
# Rejected proximal trials per iteration (each costs a normal and a prox job).
_LINE_SEARCH_TRIALS = 10
# Fold native Tikhonov Hessian products into the Sauce normal job through
# ``Linearization.apply_normal(..., regularization=...)``; requires a Sauce build
# whose normal action carries the regularization request outside the linearization
# fingerprint.
_FUSE_NATIVE_REGULARIZATION = True
# Sauce task-result ``misc`` counters reported in ``LSRTM.info["background"]``.
_BACKGROUND_COUNTERS = {
    "background_solves_reused": "reused_solves",
    "background_reuse_misses": "misses",
}


def _receiver_probe_request(preconditioner: Any) -> Optional[Dict[str, Any]]:
    """Return the linearize request behind ``Diagonal(probes="receiver")``."""

    from .regularization import Diagonal

    request = getattr(preconditioner, "receiver_probe_request", None)
    if callable(request):
        return request()
    if isinstance(preconditioner, Diagonal) and preconditioner.probes == "receiver":
        return {"probes": preconditioner.probe_count, "seed": preconditioner.seed or 0}
    return None


def _normal_with_regularization(
    lin: Any, native: Any, space: ControlSpace
) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Return ``x -> (Re(J^H W J) + R'') x`` from one normal job, if supported.

    A linearization whose ``apply_normal`` accepts ``regularization=`` folds
    the native Tikhonov Hessian into the Sauce normal action, instead of one
    native regularization job per product (a new batch submission on SLURM
    sites and a full control vector transferred each way).
    """

    apply = getattr(lin, "apply_normal", None)
    if not _FUSE_NATIVE_REGULARIZATION or native is None or apply is None:
        return None
    try:
        parameters = inspect.signature(apply).parameters
    except (TypeError, ValueError):
        return None
    if "regularization" not in parameters:
        return None

    def action(x: np.ndarray) -> np.ndarray:
        result = apply(ControlVector(x, space), regularization=native)
        values = getattr(result, "values", result)
        return _real_vector(values, size=space.size, name="normal product")

    return action


def _task_counters(job: Any) -> Optional[Dict[str, int]]:
    """Sum the background ``misc`` counters of a job's local task results."""

    from frequensolve.simulation.artifact_contract import (
        ArtifactContractError,
        TaskResult,
        task_result_path,
    )

    root = getattr(job, "_result_path", None)
    if root is None:
        return None
    totals: Optional[Dict[str, int]] = None
    for task in range(1, int(getattr(job, "n_tasks", 1) or 1) + 1):
        path = task_result_path(root, task)
        if not path.is_file():
            continue
        try:
            misc = TaskResult.read(path, result_path=root).metadata.get("misc", {})
        except (ArtifactContractError, OSError, ValueError):
            continue
        totals = {} if totals is None else totals
        for key in _BACKGROUND_COUNTERS:
            value = misc.get(key, 0)
            if isinstance(value, (int, float)) and math.isfinite(value):
                totals[key] = totals.get(key, 0) + int(value)
    return totals


class _RealJacobian(LinearOperator):
    """``[Re; Im]`` stacking of a complex Jacobian over a real domain.

    ``matvec`` interleaves real and imaginary parts (optionally scaled by
    ``sqrt(w)`` per row) so ``||A x - b||`` equals the weighted complex
    residual norm; ``rmatvec`` restores the complex dual and applies
    ``J.H``.  Optional regularization rows ``R`` are appended.
    """

    def __init__(
        self,
        jacobian: Any,
        row_weights: np.ndarray,
        regularization_operator: Any = None,
    ) -> None:
        self.jacobian = jacobian
        self.sqrt_weights = np.sqrt(np.asarray(row_weights, dtype=np.float64))
        self.regularization_operator = regularization_operator
        rows, cols = jacobian.shape
        extra = (
            0
            if regularization_operator is None
            else int(regularization_operator.shape[0])
        )
        self.data_rows = 2 * int(rows)
        super().__init__(np.dtype(np.float64), (self.data_rows + extra, int(cols)))

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        data = np.asarray(self.jacobian @ x).reshape(-1) * self.sqrt_weights
        out = np.stack((data.real, data.imag), axis=-1).reshape(-1)
        if self.regularization_operator is not None:
            out = np.concatenate(
                [
                    out,
                    np.asarray(
                        self.regularization_operator @ x, dtype=np.float64
                    ).reshape(-1),
                ]
            )
        return out

    def _rmatvec(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        pairs = y[: self.data_rows].reshape(-1, 2)
        dual = (pairs[:, 0] + 1j * pairs[:, 1]) * self.sqrt_weights
        out = np.asarray(self.jacobian.H @ dual, dtype=np.float64).reshape(-1)
        if self.regularization_operator is not None:
            out = out + np.asarray(
                self.regularization_operator.H @ y[self.data_rows :], dtype=np.float64
            ).reshape(-1)
        return out

    def pack(self, data: Any) -> np.ndarray:
        """Realify a complex data vector with the row weights applied."""

        values = np.asarray(data, dtype=np.complex128).reshape(-1) * self.sqrt_weights
        return np.stack((values.real, values.imag), axis=-1).reshape(-1)


class LSRTM:
    """Least-squares reverse-time migration around one linearization.

    Solves ``min_dm 0.5 ||J dm + r||_W^2 + 0.5 damping ||dm||^2 + P(dm)`` with
    ``r = F(v0) - d`` (``J``, ``W`` and ``r`` frozen at ``v0``). Each solver
    iteration costs one Sauce ``normal`` job (a Born forward plus adjoint
    solve set over all frequencies) or one JVP/VJP pair:

    - ``method="cg"``, and any smooth native regularization (``Tikhonov``)
      whatever ``method``: preconditioned conjugate gradients on
      ``(H + damping I + P'') dm = -(g + P'(0))`` from ``lin.normal`` and
      ``lin.gradient`` only. Each native Tikhonov Hessian product is one
      native regularization job unless the normal job applies it
      (``info["fused_regularization"]``). ``info["method"]`` is ``"cg"``.
    - ``method="lsqr"`` otherwise: LSQR (Paige and Saunders, SciPy's
      stopping tests) on the real-stacked Jacobian with the data-space
      residual from ``problem.residual(v0)``; a regularization must expose
      ``operator()`` and is appended as extra rows ``||R dm||^2``.
    - Nonsmooth TV/TGV: composite proximal-gradient iterations with Sauce
      solving each constrained proximal problem (``"proximal_gradient"``).
      The first step is ``1/lambda_max`` of the frozen normal (two power
      iterations: two normal jobs), every trial costs one normal and one
      proximal job, and the stopping test is relative to the initial
      proximal-gradient mapping, so rescaling the data or image units does
      not change the iterates.

    ``tolerance`` is relative for every method: the CG recurrence residual
    against its right-hand side, LSQR's ``atol``/``btol`` and the
    proximal-gradient mapping against its initial value. CG and LSQR record
    ``info["relative_residual_history"]``, the normal-equation residual
    relative to its right-hand side after every iteration (LSQR from its
    recurrences, without extra jobs); LSQR also records the damped data
    residual relative to ``||r||_W`` as ``info["relative_misfit_history"]``.

    CG stops on nonpositive curvature ``p^T A p <= 0`` with
    ``info["status"] == -1`` (an FP32 normal at loose solver tolerance is
    only approximately symmetric) and raises when the preconditioner is not
    SPD. ``info["jobs"]`` counts the jobs this run submitted by action
    (``regularization_<operation>`` for native regularization callbacks) and
    ``info["background"]`` reports whether background reuse was used (it
    needs ``reuse_background``, an eligible problem and a site with
    ``supports_background_reuse``), the forward solves Sauce restored from
    the checkpoint, the cache misses it recomputed (``misses``; a
    :class:`RuntimeWarning` is issued) and the checkpoint bytes released.

    Args:
        problem: Problem (typically over ``GridParameters``/reflectivity).
        iterations: Solver iteration limit.
        regularization: Optional regularization (``bind(space)`` protocol) on the image.
        method: ``"lsqr"`` or ``"cg"``.
        damping: Tikhonov damping ``||dm||^2`` weight.
        preconditioner: Fixed SPD inverse metric (``bind(space)`` protocol),
            applied inside CG. ``Diagonal(probes="receiver", probe_count=16)``
            requests shared receiver probes with the initial gradient.
        reuse_background: Retain native background fields for subsequent
            ordinary material JVP/VJP/normal actions on the same partition;
            unsupported controls/objectives and sites automatically use
            uncached actions.
        keep_background: Keep the background checkpoint this run created.
            By default it is deleted when the run ends, locally and in the
            site's result directory (full forward-field checkpoints hold
            ``n_dof * n_src`` complex values per frequency). Kept checkpoints
            are deleted when their linearization leaves ``problem.cache`` or
            exceeds ``problem.cache.background_budget``.
        tolerance: Relative solver tolerance.
        callback: Called with the current image after every iteration.
    """

    def __init__(
        self,
        problem: ImagingProblem,
        iterations: int = 15,
        *,
        regularization: Any = None,
        method: str = "lsqr",
        damping: float = 0.0,
        tolerance: float = 1.0e-4,
        preconditioner: Any = None,
        reuse_background: bool = True,
        keep_background: bool = False,
        callback: Optional[Callable[[ControlVector], None]] = None,
    ) -> None:
        check = getattr(problem, "_check_workflow", None)
        if callable(check):
            check("LSRTM", self)
        self.problem = problem
        self.iterations = int(iterations)
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        self.regularization = regularization
        method = str(method).strip().lower()
        if method not in {"lsqr", "cg"}:
            raise ValueError("method must be 'lsqr' or 'cg'")
        self.method = method
        self.damping = float(damping)
        if not math.isfinite(self.damping) or self.damping < 0.0:
            raise ValueError("damping must be finite and nonnegative")
        self.tolerance = float(tolerance)
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if preconditioner is not None and method != "cg":
            raise ValueError("LSRTM preconditioning currently requires method='cg'")
        self.preconditioner = preconditioner
        self.reuse_background = bool(reuse_background)
        self.keep_background = bool(keep_background)
        self.bound_preconditioner: Any = None
        self.callback = callback
        self.info: Dict[str, Any] = {}
        self.linearization: Optional[Linearization] = None
        self._background: Dict[str, Any] = {}

    def run(self, v0: Any = None) -> ControlVector:
        """Return the image ``dm`` on the problem space, linearized at ``v0``."""

        self.info = {}
        self.linearization = None
        recording = getattr(self.problem.backend, "recording", None)
        empty: List[Any] = []
        context = contextlib.nullcontext(empty) if recording is None else recording()
        with context as jobs:
            try:
                image = self._solve(v0)
            finally:
                released = self._release_background(jobs)
        self.info.update(self._job_diagnostics(jobs, released))
        return image

    def _background_decision(self) -> Tuple[bool, Optional[str]]:
        """Use background checkpoints only where problem and site support them."""

        if not self.reuse_background:
            return False, "reuse_background=False"
        site = getattr(self.problem.backend, "site", None)
        if not getattr(site, "supports_background_reuse", False):
            return False, f"{type(site).__name__} does not support background reuse"
        if not self.problem._supports_background_reuse():
            return False, "controls, objective or patches require uncached actions"
        return True, None

    def _release_background(self, jobs: Sequence[Any]) -> Optional[int]:
        """Delete the background checkpoint this run created (unless kept)."""

        lin = self.linearization
        job = None if lin is None else lin.job
        release = getattr(self.problem.backend, "release_background", None)
        if (
            self.keep_background
            or job is None
            or release is None
            or getattr(job, "background", None) is None
            or not any(item is job for item in jobs)
        ):
            return None
        try:
            return int(release(job))
        except Exception as exc:  # cleanup must not discard a computed image
            warnings.warn(
                f"LS-RTM could not delete the background checkpoint of "
                f"{job.name!r}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return None

    def _job_diagnostics(
        self, jobs: Sequence[Any], released: Optional[int]
    ) -> Dict[str, Any]:
        """Count this run's jobs and sum Sauce's background reuse counters."""

        from .jobs import RegularizationJob

        counts: Dict[str, int] = {}
        totals: Optional[Dict[str, int]] = None
        for job in jobs:
            kind = (
                f"regularization_{job.operation}"
                if isinstance(job, RegularizationJob)
                else str(
                    getattr(job, "action", None)
                    or getattr(job, "workflow", None)
                    or type(job).__name__
                )
            )
            counts[kind] = counts.get(kind, 0) + 1
            if getattr(job, "background", None) is None:
                continue
            counters = _task_counters(job)
            if counters is not None:
                totals = {} if totals is None else totals
                for key, value in counters.items():
                    totals[key] = totals.get(key, 0) + value
        background = dict(self._background)
        for key, label in _BACKGROUND_COUNTERS.items():
            background[label] = None if totals is None else totals.get(key, 0)
        background["released_bytes"] = released
        if background.get("misses"):
            warnings.warn(
                f"LS-RTM background reuse missed {background['misses']} source "
                "batch(es); Sauce recomputed their forward fields (see the "
                "FS_BACKGROUND_REUSE_MISS warnings in the task logs)",
                RuntimeWarning,
                stacklevel=3,
            )
        return {"jobs": counts, "background": background}

    def _solve(self, v0: Any) -> ControlVector:
        # Operators need the covector parts (per-task registry fingerprints),
        # so the linearization always carries the gradient.
        reuse_background, reason = self._background_decision()
        self._background = {
            "requested": self.reuse_background,
            "enabled": reuse_background,
            "reason": reason,
        }
        lin = self.problem.linearize(
            v0,
            gradient=True,
            receiver_diagonal=_receiver_probe_request(self.preconditioner),
            background=reuse_background,
        )
        if not reuse_background:
            # A replay view must not reuse checkpoint-derived action memoization.
            lin = copy.copy(lin)
            lin._reuse_background = False
            lin._ops = {}
            lin._normal = lin._jacobian = None
        self.linearization = lin
        space = lin.space
        from types import SimpleNamespace

        from ._native_regularization import bind_workflow_regularization

        # LSRTM regularizes the image/update; frozen image coefficients are zero.
        image_state = ControlState(
            lin.state.space,
            np.zeros_like(lin.state.values),
            scaling=lin.state.scaling,
            scaling_units=lin.state.scaling_units,
        )
        specification = (
            self.problem.smoothing
            if self.regularization is None
            else self.regularization
        )
        bound, native = bind_workflow_regularization(
            specification,
            space,
            self.problem,
            SimpleNamespace(job=lin.job, state=image_state),
        )
        if native is not None and not native.is_smooth:
            if self.preconditioner is not None:
                raise ValueError(
                    "TV/TGV use proximal iterations; CG preconditioning requires quadratic regularization"
                )
            return self._run_proximal(lin, space, bound, native)
        # Native Tikhonov has no explicit rows for LSQR; its exact Hessian
        # makes the regularized normal equations a CG problem.
        if native is not None or self.method == "cg":
            return self._run_cg(lin, space, bound, native)
        return self._run_lsqr(lin, space, bound)

    def _run_proximal(
        self, lin: Linearization, space: ControlSpace, bound: Any, native: Any
    ) -> ControlVector:
        """Composite proximal gradient on the frozen quadratic data model.

        The data model ``q(x) = g0.x + x.Hx/2`` is evaluated from steps off
        the current iterate, ``q(x + s) = q(x) + (g0 + Hx).s + s.Hs/2``: one
        normal job per trial, with decreases and curvatures from ``s.Hs``
        directly, so approximate (FP32) normal products never enter the
        majorization test through the cancellation of ``O(q)`` values.
        """

        assert lin.gradient is not None
        size = space.size
        g0 = _real_vector(lin.gradient.values, size=size, name="gradient").copy()
        damping = self.damping
        zero = np.zeros(size)

        def normal(direction: np.ndarray) -> np.ndarray:
            product = lin.normal @ direction
            return _real_vector(product, size=size, name="normal product")

        def key(x: np.ndarray) -> bytes:
            data = np.ascontiguousarray(x).data
            return hashlib.blake2b(data, digest_size=20).digest()

        # Start from the inverse of the largest curvature: power iterations
        # from the steepest-descent direction, one normal job each.
        curvature = None
        start = g0.copy()
        if bound is not None:
            origin = ControlVector(zero, space)
            start += _real_vector(
                bound.gradient(origin), size=size, name="regularization gradient"
            )
            try:
                curvature = bound.hessian_operator(origin)
            except NotImplementedError:
                curvature = None
        if not np.any(start):
            start = space.random(0).values
        direction = start / float(np.linalg.norm(start))
        largest = 0.0
        for _ in range(_POWER_ITERATIONS):
            product = normal(direction) + damping * direction
            if curvature is not None:
                product += _real_vector(
                    curvature @ direction, size=size, name="regularization product"
                )
            norm = float(np.linalg.norm(product))
            if not math.isfinite(norm) or norm == 0.0:
                break
            largest = norm
            direction = product / norm
        del start, direction
        initial_step = 1.0 / largest if largest > 0.0 else 1.0

        base: Dict[str, Any] = {"key": key(zero), "x": zero, "q": 0.0, "dq": g0}
        trial: Dict[str, Any] = {}

        def model(x: np.ndarray) -> Tuple[bytes, float, np.ndarray]:
            name = key(x)
            if name == base["key"]:
                return name, base["q"], base["dq"]
            if trial.get("key") != name:
                step = x - base["x"]
                hs = normal(step)
                q = base["q"] + float(base["dq"] @ step) + 0.5 * float(step @ hs)
                trial.update(key=name, q=q, dq=base["dq"] + hs)
            return name, trial["q"], trial["dq"]

        # The optimizer's callables below only read their arguments.
        @_shares_arrays
        def smooth_value(x: np.ndarray) -> float:
            _, q, _ = model(x)
            value = lin.value + q + 0.5 * damping * float(x @ x)
            if bound is not None:
                value += float(bound.value(ControlVector(x, space)))
            return value

        @_shares_arrays
        def smooth_gradient(x: np.ndarray) -> np.ndarray:
            name, q, dq = model(x)
            if name != base["key"]:
                # Gradients are requested at accepted iterates only; the next
                # trials step from this point.
                base.update(key=name, x=np.array(x, copy=True), q=q, dq=dq)
                trial.clear()
            gradient = dq + damping * x
            if bound is not None:
                gradient = gradient + _real_vector(
                    bound.gradient(ControlVector(x, space)),
                    size=size,
                    name="regularization gradient",
                )
            return gradient

        def iteration(it: InexactNewtonIteration) -> None:
            if self.callback is not None:
                self.callback(ControlVector(it.model, space))

        # Read-only, like the optimizer's box: metric and bound files are staged once.
        metric = _read_only(np.ones(size))

        def prox(
            x: np.ndarray, tau: float, box: Tuple[np.ndarray, np.ndarray]
        ) -> np.ndarray:
            return native.prox(x, tau, metric, box)

        if _shares(native.prox):
            _shares_arrays(prox)
        result = minimize_proximal_gradient(
            smooth_value,
            smooth_gradient,
            native.value,
            prox,
            zero,
            options=InexactNewtonOptions(
                max_iterations=self.iterations,
                max_line_search_trials=_LINE_SEARCH_TRIALS,
                gradient_tolerance=0.0,
                objective_tolerance=0.0,
                step_tolerance=0.0,
            ),
            callback=iteration,
            initial_step=initial_step,
            relative_tolerance=self.tolerance,
            curvature_steps=True,
        )
        self.info = {
            "method": "proximal_gradient",
            "iterations": result.iterations,
            "status": result.status,
            "converged": result.success,
            "message": result.message,
            "objective": result.objective,
            "initial_step": initial_step,
            "objective_evaluations": result.objective_evaluations,
        }
        return ControlVector(result.model, space)

    def _run_cg(
        self,
        lin: Linearization,
        space: ControlSpace,
        bound: Any,
        native: Any = None,
    ) -> ControlVector:
        zero = space.zeros()
        size = space.size
        assert lin.gradient is not None
        rhs = -_real_vector(lin.gradient.values, size=size, name="gradient")
        curvature = None
        if bound is not None:
            rhs = rhs - _real_vector(
                bound.gradient(zero), size=size, name="regularization"
            )
            curvature = bound.hessian_operator(zero)
        fused = _normal_with_regularization(lin, native, space)
        native_curvature = None
        if native is not None:
            # Zero, without a native job, unless the Tikhonov term has a reference.
            rhs = rhs - _real_vector(
                native.gradient(zero), size=size, name="native regularization"
            )
            if fused is None:
                native_curvature = native.hessian_operator(zero)
        normal = lin.normal
        damping = self.damping

        def matvec(x: np.ndarray) -> np.ndarray:
            if fused is not None:
                out = fused(x)
            else:
                out = _real_vector(normal @ x, size=size, name="normal product")
            out = out + damping * x
            for operator in (native_curvature, curvature):
                if operator is not None:
                    out = out + _real_vector(
                        operator @ x, size=size, name="regularization product"
                    )
            return out

        precondition: Optional[Callable[[np.ndarray], np.ndarray]] = None
        if self.preconditioner is not None:
            from .regularization import Quadratic, _BoundSum

            bound_metric = self.preconditioner.bind(space)
            parts = [term for term in (bound, native) if term is not None]
            if damping:
                from scipy.sparse import eye

                parts.append(Quadratic(eye(size), weight=damping).bind(space))
            # Include the complete solve curvature for coarse-space corrections.
            metric_regularization = (
                None
                if not parts
                else (
                    parts[0]
                    if len(parts) == 1
                    else _BoundSum(cast(Any, None), space, parts)
                )
            )
            # Image regularization is evaluated at zero, not the background.
            image_linearization = copy.copy(lin)
            image_linearization.point = zero
            bound_metric.update(
                image_linearization, regularization=metric_regularization
            )
            self.bound_preconditioner = bound_metric

            def apply_metric(r: np.ndarray) -> np.ndarray:
                return np.asarray(bound_metric.apply(ControlVector(r, space)).values)

            precondition = apply_metric

        def on_iteration(x: np.ndarray) -> None:
            if self.callback is not None:
                self.callback(ControlVector(x, space))

        solution, info = _preconditioned_cg(
            matvec,
            rhs,
            iterations=self.iterations,
            tolerance=self.tolerance,
            precondition=precondition,
            callback=on_iteration,
        )
        self.info = {
            "method": "cg",
            "requested_method": self.method,
            "preconditioned": precondition is not None,
            "fused_regularization": fused is not None,
            "preconditioner": getattr(self.bound_preconditioner, "info", {}),
            **info,
        }
        return ControlVector(solution, space)

    def _run_lsqr(
        self, lin: Linearization, space: ControlSpace, bound: Any
    ) -> ControlVector:
        try:
            residual = lin.objective_residual()
        except NotImplementedError as exc:
            raise NotImplementedError(
                "LSRTM with method='lsqr' needs the saved objective-space residual; "
                "regenerate the linearization with a current Sauce build or use "
                "method='cg' which works from lin.normal and lin.gradient"
            ) from exc
        regularization_operator = None
        if bound is not None:
            regularization_operator = bound.operator()
            if regularization_operator is None:
                raise ValueError(
                    "LSRTM with method='lsqr' needs a regularization exposing operator(); "
                    "use method='cg' for this regularization"
                )
        weights = np.ones(lin.data_space.size, dtype=np.float64)
        weights = lin.weight_data(
            DataVector(weights.astype(np.complex128), lin.data_space)
        ).values.real
        operator = _RealJacobian(lin.jacobian, weights, regularization_operator)
        b = np.concatenate(
            [
                -operator.pack(residual.values),
                (
                    np.zeros(0, dtype=np.float64)
                    if bound is None
                    else -np.asarray(bound.residual(space.zeros()))
                ),
            ]
        )

        def on_iteration(x: np.ndarray) -> None:
            if self.callback is not None:
                self.callback(ControlVector(np.array(x, copy=True), space))

        solution, info = _lsqr(
            operator.matvec,
            operator.rmatvec,
            b,
            operator.shape[1],
            damp=math.sqrt(self.damping),
            atol=self.tolerance,
            btol=self.tolerance,
            iterations=self.iterations,
            callback=on_iteration,
        )
        self.info = {"method": "lsqr", **info}
        return ControlVector(solution, space)


# ---------------------------------------------------------------------------
# single-linearization workflows
# ---------------------------------------------------------------------------


def rtm(
    problem: ImagingProblem, v: Any = None, *, illumination: Any = None
) -> ControlVector:
    """Return the misfit gradient (RTM image on the control space) at ``v``.

    Equals ``problem.gradient(v)``: the objective's real control covector
    (the raw objective derivative). The Jacobian and its frozen
    comparison residual carry Sauce's objective-space sign and normalization.
    """

    lin = problem.linearize(v, gradient=True)
    assert lin.gradient is not None
    return (
        lin.gradient
        if illumination is None
        else lin.illumination(illumination).apply(lin.gradient)
    )


def _simulation_for(problem: ImagingProblem, v: Any) -> Any:
    """Return the simulation with the state at ``v`` installed."""

    if v is None and problem.is_authored():
        return problem.simulation
    return problem.simulation_at(v)


def _observed_paths(problem: ImagingProblem) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    for group in problem.observed_groups:
        ref = group.observed
        if ref is None:
            raise ValueError(f"observed group {group.name!r} has no observed data")
        paths[group.name] = (
            Path(ref.file) if isinstance(ref, TraceStoreRef) else Path(ref)
        )
    return paths


def sensitivity_kernel_job(
    problem: ImagingProblem,
    grid: Union[CartesianGrid, Mapping[str, Any]],
    *,
    properties: Sequence[str] = ("vp",),
    condition: str = "fwi",
    frequencies: Optional[Iterable[Any]] = None,
    observed: Any = None,
    v: Any = None,
    keep: str = "none",
    smoothing: Any = None,
    weights: Optional[Sequence[float]] = None,
    name: Optional[str] = None,
) -> ImageKernelJob:
    """Build the :class:`ImageKernelJob` behind :func:`sensitivity_kernel`.

    Args:
        problem: Problem providing simulation, misfit, observed data and site.
        grid: Cartesian image grid.
        properties: One image per property (``fwi`` conditions).
        condition: Imaging condition; ``"fwi"`` resolves to
            ``fwi:<physics>``; anything else is passed verbatim.
        frequencies: Subset of the problem frequencies (default: all).
        observed: ``None`` for zero-data sensitivity kernels, ``True`` for
            the problem's observed data, or an explicit path / mapping.
        v: Linearization point (default: the current state).
        keep: Field retention ``"none"``/``"forward"``/``"adjoint"``/``"all"``.
        smoothing: Image smoothing (``Imaging.Smoothing``); defaults to the
            problem's smoothing configuration.
        weights: Optional per-frequency weights.
        name: Job name (default from the backend).
    """

    if condition == "fwi":
        physics = getattr(problem.simulation, "physics", None)
        condition = f"fwi:{physics}" if physics else "fwi"
    names = [
        str(p) for p in ([properties] if isinstance(properties, str) else properties)
    ]
    if not names:
        raise ValueError("sensitivity_kernel requires at least one property")
    images = {prop: ImageSpec(condition, prop) for prop in names}
    view = problem if frequencies is None else problem.restrict(frequencies=frequencies)
    groups = problem.observed_groups
    if observed is True:
        observed_arg: Any = _observed_paths(problem)
        misfit: Any = problem._misfit_payload
    elif observed is None:
        observed_arg = None
        # Observed RMS is undefined without observations. Retain the reduction
        # and all other term settings, using a unit scale for zero-data kernels.
        kernel_misfit = copy.copy(problem.misfit)
        kernel_misfit._terms = tuple(
            (
                dataclasses.replace(
                    term,
                    normalization=Normalization(
                        kind="explicit",
                        value=1.0,
                        reduction=term.normalization.reduction,
                    ),
                )
                if term.normalization.kind == "observed_rms"
                else term
            )
            for term in problem.misfit.objective_terms([g.name for g in groups])
        )
        misfit = _MisfitPayload(
            kernel_misfit,
            [dataclasses.replace(g, observed=None, derivatives={}) for g in groups],
            problem._misfit_payload.unit_defaults,
        )
    else:
        observed_arg = observed
        misfit = problem._misfit_payload
    smoothing = problem.smoothing if smoothing is None else smoothing
    keep = str(keep).strip().lower()
    job = ImageKernelJob(
        name or problem.backend.job_name("kernel"),
        _simulation_for(problem, v),
        list(view.frequencies),
        grid=grid,
        images=images,
        observed=observed_arg,
        misfit=misfit,
        weights=None if weights is None else list(weights),
        smoothing=smoothing,
        field_retention=None if keep == "none" else keep,
        workflow="rtm",
    )
    job._incident_load = problem._shared.incident_load
    return job


def sensitivity_kernel(
    problem: ImagingProblem,
    grid: Union[CartesianGrid, Mapping[str, Any]],
    *,
    properties: Sequence[str] = ("vp",),
    condition: str = "fwi",
    frequencies: Optional[Iterable[Any]] = None,
    observed: Any = None,
    v: Any = None,
    keep: str = "none",
    smoothing: Any = None,
    weights: Optional[Sequence[float]] = None,
) -> ImageSet:
    """Run a Cartesian sensitivity-kernel (``Imaging.grid``) job and return its images.

    With ``observed=None`` Sauce uses zero observed data, so the images are
    the pure model sensitivity kernels; observed-RMS normalization uses a
    unit scale while retaining its reduction. ``observed=True`` images the misfit
    residual instead.  See :func:`sensitivity_kernel_job` for the arguments.
    """

    job = sensitivity_kernel_job(
        problem,
        grid,
        properties=properties,
        condition=condition,
        frequencies=frequencies,
        observed=observed,
        v=v,
        keep=keep,
        smoothing=smoothing,
        weights=weights,
    )
    problem.backend.run(job)
    return job.load_images()


# The same staged optimizer also serves stationary and joint objectives.
Inversion = FWI
