"""Auxiliary model extension (FWIME) on top of an :class:`ImagingProblem`.

An :class:`Extension` attaches a tap space to material control blocks: one
symmetric half time-lag axis (:class:`HalfLags`) or one spatial half-offset
axis (:class:`HalfOffsets`) per field.  :meth:`ImagingProblem.extend` returns an
:class:`ExtendedProblem` that shares the state, cache, site and simulation of
the problem and exposes Sauce's extension actions:

``solve``
    the regularized inner solve for the taps (``fs-extension-vector-1``
    solution and ``fs-extension-solve-1`` report per frequency task);
``value`` / ``gradient``
    the reduced objective and its background gradient (``solve`` with
    ``model_gradient``);
``normal``
    the reduced Gauss-Newton Schur action ``G*WG - G*WB (B*WB + D)^-1 B*WG``
    (``solve`` with ``reduced_normal``);
``linearize(v).jacobian`` / ``.tap_normal``
    the tap-space Jacobian (extension ``jvp`` / ``vjp``) and the unregularized
    ``B*WB`` (extension ``normal``).

By default the inner fit uses one common tap vector across the frequency band.
Persistent MPI frequency groups reuse their factors, sum the weighted data
normal actions, and add the tap regularizer once. Background covectors are
summed with the same frequency weights. This currently supports L2 values and
gradients on LocalSite; shared reduced-Schur actions are not yet available.
Set ``frequency_coupling="independent"`` to explicitly request separate fits.

Deviation from the design sketch: ``linearize(v).normal`` is the
:class:`~frequensolve.imaging.operators.ReducedNormal` on the control space
(what ``xp.normal(v)`` returns and what :class:`~frequensolve.imaging.workflows.FWI`
applies as the Hessian action); the unregularized tap-space ``B*WB`` is
``linearize(v).tap_normal``.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import h5py
import numpy as np
import xarray as xr

from frequensolve.imaging._artifacts import (
    WORKSPACE_DEPRECATION,
    ControlVectorFile,
    ControlVectorSetFile,
    ExtensionSolveReport,
    ExtensionVectorField,
    ExtensionVectorFile,
    ObjectiveReport,
    unqualified_block_name,
)
from frequensolve.imaging._backend import (
    LinearizationEntry,
    fingerprint,
    read_manifest,
    read_report,
    read_state_output,
    read_task_objective_vectors,
    task_inputs,
    total_value,
)
from frequensolve.imaging._inner_damping import (
    AUTO,
    OUTER_IDENTITY,
    DampingStore,
    checkpoint_record,
    resolve_damping,
    restore_record,
)
from frequensolve.imaging._objective import (
    ObjectiveState,
    objective_residual,
    objective_space,
)
from frequensolve.imaging.controls import (
    ControlSpace,
    ControlState,
    ControlVector,
    ResolvedBlock,
    _block_magnitudes,
    _control_dataset,
    _coordinate_order,
)
from frequensolve.imaging.data import DataSpace, DataVector
from frequensolve.imaging.jobs import FWIOperatorJob
from frequensolve.imaging.misfit import Loss
from frequensolve.imaging.operators import (
    ExtensionJacobian,
    ExtensionNormal,
    ReducedNormal,
    adjoint_test_tolerance,
)
from frequensolve.inversion.validation import gradient_taylor_test, real_adjoint_test
from frequensolve.solver import EXTENSION_HALF_LAGS, INNER_FIT_RELATIVE_DAMPING
from frequensolve.units import (
    UnitInputs,
    _as_unit_defaults,
    _assumed_inputs,
    default_units,
    is_quantity,
    simulation_default_units,
    unit_expression,
    ureg,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from frequensolve.imaging.problem import ImagingProblem

__all__ = [
    "ExtendedProblem",
    "Extension",
    "ExtensionLinearization",
    "ExtensionManifest",
    "ExtensionSpace",
    "ExtensionVector",
    "HalfLags",
    "HalfOffsets",
    "Lags",
]

EXTENSION_MANIFEST_SCHEMA = "fs-model-extension-1"
MATERIAL_KINDS = frozenset({"profile", "grid", "mesh"})
REDUCED_LOSSES = frozenset({"l2", "huber", "student_t"})
_REDUCED_NORMAL_KEYS = ("relative_tolerance", "absolute_tolerance", "max_iterations")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _physical_input(value: Any) -> Any:
    """Keep the declared units when unwrapping a labelled scalar or table."""
    if not isinstance(value, xr.DataArray):
        return value
    data = value.data
    units = value.attrs.get("units")
    if units and not is_quantity(data):
        return ureg.Quantity(data, units)
    return data


def _magnitude(value: Any, units: str, label: str) -> float:
    """Return ``value`` as a float in ``units`` (quantities are converted)."""

    value = _physical_input(value)
    if is_quantity(value):
        try:
            number = float(np.asarray(value.to(units).magnitude).item())
        except Exception as exc:
            raise ValueError(f"{label} {value!r} is not a {units} quantity") from exc
    else:
        number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _convert(values: np.ndarray, units: str, target: str) -> np.ndarray:
    """Convert magnitudes from ``units`` to ``target`` with pint."""

    if units == target:
        return np.asarray(values, dtype=np.float64)
    try:
        return np.asarray(
            ureg.Quantity(np.asarray(values, dtype=np.float64), units)
            .to(target)
            .magnitude,
            dtype=np.float64,
        )
    except Exception as exc:
        raise ValueError(f"units {units!r} are not convertible to {target!r}") from exc


def _scale_payload(
    value: Any, units: Optional[str], label: str
) -> Optional[Dict[str, Any]]:
    """Return ``{value, units}`` for a scale given as a quantity or a number.

    A bare number takes ``units``; ``None`` units mean the default of the
    simulation the scale is bound to (see :meth:`Extension.with_default_length`).
    """

    if value is None:
        return None
    value = _physical_input(value)
    if is_quantity(value):
        text = unit_expression(value.units)
        return {"value": _magnitude(value, text, label), "units": text}
    if isinstance(value, Mapping):
        if set(value) != {"value", "units"}:
            raise ValueError(f"{label} mapping needs exactly value and units")
        number = float(value["value"])
        if value["units"] is None:
            return {"value": number, "units": units}
        text = str(value["units"]).strip()
        if not text:
            raise ValueError(f"{label} units must be non-empty")
        return {"value": number, "units": text}
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return {"value": float(value[0]), "units": str(value[1]).strip()}
    return {"value": float(value), "units": units}


def _digest(values: Any) -> str:
    import hashlib

    array = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _task_file(path: Path, task: int) -> Path:
    """Return Sauce's ``<stem>_<task><ext>`` sibling of an exact output path."""

    return path.with_name(f"{path.stem}_{int(task)}{path.suffix}")


def _weights(view: Any, count: int) -> np.ndarray:
    table = getattr(view, "weights", None)
    if table is None:
        return np.ones(count, dtype=np.float64)
    array = np.asarray(table, dtype=np.float64).reshape(-1)
    if array.size != count:
        raise ValueError(f"expected {count} frequency weights, received {array.size}")
    return array


def _packed_covector(
    job: FWIOperatorJob,
    manifests: Sequence[ExtensionManifest],
    *,
    registries: Optional[Sequence[str]] = None,
) -> Path:
    """Check the frequency-to-state bindings before exposing the aggregate."""
    path = job.extension_stack_file()
    assert job.extension is not None
    with h5py.File(path, "r") as h:
        band = json.loads(np.asarray(h["band"][()]).item())
        frequencies = np.asarray(band["frequency"]) + 1j * np.asarray(band["laplace"])
        if (
            band["schema"] != "fs-extension-stack-1"
            or band["action"] != job.action
            or not np.array_equal(frequencies, job.f_list)
            or not np.array_equal(band["weights"], job.extension["stack_weights"])
            or [entry["baseline"] for entry in band["tasks"]]
            != [m.baseline for m in manifests]
        ):
            raise ValueError(
                "Packed extension does not match the requested action, frequencies, weights or saved states"
            )
        if registries is not None and [
            task["registry"] for task in band["tasks"]
        ] != list(registries):
            raise ValueError("Packed extension has different control registries")
        identity = h["control_identity"].asstr()[()]
        if any(
            m.control_identity is not None and m.control_identity != identity
            for m in manifests
        ):
            raise ValueError("Packed extension has a different control identity")
        if job.action != "solve":
            fp = h["fingerprint"].asstr()[()]
            if any(m.fingerprint != fp for m in manifests):
                raise ValueError("Packed extension has different controls or shifts")
    return path


def _control_vector_from_file(
    file: ControlVectorFile, space: ControlSpace
) -> ControlVector:
    from frequensolve.imaging.problem import _vector_from_file

    return _vector_from_file(file, space)


# ---------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HalfLags:
    """Uniform symmetric half time-lag axis on one material control.

    A half lag ``tau`` correlates the incident field at ``t - tau`` with the
    adjoint field at ``t + tau`` (the time-shift imaging condition), so each tap
    delays the scattering source by ``2 * tau``. This mirrors
    :class:`HalfOffsets`, which samples the incident and adjoint fields at
    ``x - h`` and ``x + h``. Lag taps are summed without a lag-spacing weight.

    Args:
        control: User block key of the problem's control space or the
            unqualified material control id.
        count: Number of half lags (``>= 1``).
        origin: First half lag (number in ``units`` or a time quantity).
        spacing: Half-lag spacing (``> 0``; number in ``units`` or a quantity).
        units: Time unit of ``origin`` and ``spacing`` (``"ms"`` by default).
    """

    control: str
    count: int
    origin: Any
    spacing: Any
    units: str = "ms"

    # Axis name in fs-extension-vector-1 files (``/fields/p/lag/k``).
    axis: str = dataclasses.field(default="lag", init=False, repr=False)

    def __post_init__(self) -> None:
        control = str(self.control).strip()
        if not control:
            raise ValueError("HalfLags requires a control")
        units = str(self.units).strip()
        if not units:
            raise ValueError("HalfLags requires non-empty time units")
        count = int(self.count)
        if count < 1:
            raise ValueError("HalfLags count must be >= 1")
        origin = _magnitude(self.origin, units, "HalfLags origin")
        spacing = _magnitude(self.spacing, units, "HalfLags spacing")
        if spacing <= 0.0:
            raise ValueError("HalfLags spacing must be positive")
        object.__setattr__(self, "control", control)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "spacing", spacing)

    @property
    def n_axis(self) -> int:
        return self.count

    def coordinates(self) -> np.ndarray:
        """Return the half lags ``tau`` in seconds."""

        taus = self.origin + self.spacing * np.arange(self.count, dtype=np.float64)
        return _convert(taus, self.units, "s")

    def to_fs(
        self, control_id: Optional[str] = None, *, legacy_lags: bool = False
    ) -> Dict[str, Any]:
        """Return the ``fwi_operator.extension.fields[]`` entry.

        ``legacy_lags`` writes the full-delay ``lags`` axis (``2 * tau``) read by
        solvers without the ``imaging.extension.half_lags`` capability.
        """

        axis = {
            "count": self.count,
            "origin": self.origin,
            "spacing": self.spacing,
            "units": self.units,
        }
        if legacy_lags:
            # Temporary (2026-12): FS_v0.9.0 and older read full source delays.
            axis.update(origin=2.0 * self.origin, spacing=2.0 * self.spacing)
            return {
                "control": self.control if control_id is None else control_id,
                "lags": axis,
            }
        return {
            "control": self.control if control_id is None else control_id,
            "half_lags": axis,
        }


def Lags(*args: Any, **kwargs: Any) -> NoReturn:  # noqa: N802 - removed class name
    """Removed: use :class:`HalfLags`.

    ``Lags`` delayed the source by its full value ``lag``; :class:`HalfLags`
    uses the symmetric half lag ``tau = lag / 2``.
    """

    raise TypeError(
        "Lags (full source delay) was replaced by HalfLags (symmetric half lag "
        "tau = lag / 2). For the same taps use HalfLags(control, count, "
        "origin=origin / 2, spacing=spacing / 2); with lag_penalty, also halve "
        "lag_scale. Gradients and taps are unchanged tap for tap."
    )


@dataclasses.dataclass(frozen=True)
class HalfOffsets(UnitInputs):
    """Spatial half-offset axis on one material control.

    Args:
        control: User block key or unqualified material control id.
        half_offsets: ``(n, dim)`` half-offset vectors (``dim`` 2 or 3), as
            numbers in ``units`` or one length quantity array.
        units: Length unit of bare ``half_offsets``; ``None`` (default) means
            the simulation's default length (``m`` unless
            ``Project(units=...)`` says otherwise), fixed when the extension
            is bound to a problem.
        packet_mb: Optional native donor-exchange packet bound (``> 0``).
        artifact: Optional mesh-control halo artifact path override.
    """

    control: str
    half_offsets: Any
    units: Optional[str] = None
    packet_mb: Optional[float] = None
    artifact: Optional[Union[str, Path]] = None

    axis: str = dataclasses.field(default="offset", init=False, repr=False)

    # Reported while ``units`` is unset (bare numbers in the default length).
    _unit_inputs = {"half_offsets": "length"}

    def __post_init__(self) -> None:
        control = str(self.control).strip()
        if not control:
            raise ValueError("HalfOffsets requires a control")
        raw = _physical_input(self.half_offsets)
        units = None if self.units is None else unit_expression(self.units).strip()
        if units is None and is_quantity(raw):
            units = unit_expression(raw.units)
        if units is not None:
            if not units:
                raise ValueError("HalfOffsets requires non-empty length units")
            _convert(np.ones(1), units, "m")
        if is_quantity(raw):
            try:
                raw = raw.to(units).magnitude
            except Exception as exc:
                raise ValueError(
                    f"half_offsets {raw!r} are not a {units} quantity"
                ) from exc
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] not in (2, 3):
            raise ValueError("half_offsets must be an (n, 2) or (n, 3) array")
        if not np.all(np.isfinite(array)):
            raise ValueError("half_offsets must be finite")
        packet = self.packet_mb
        if packet is not None:
            packet = float(packet)
            if not math.isfinite(packet) or packet <= 0.0:
                raise ValueError("packet_mb must be positive")
        object.__setattr__(self, "control", control)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "half_offsets", array)
        object.__setattr__(self, "packet_mb", packet)
        object.__setattr__(
            self, "artifact", None if self.artifact is None else Path(self.artifact)
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HalfOffsets):
            return NotImplemented
        return (
            self.control == other.control
            and self.units == other.units
            and self.packet_mb == other.packet_mb
            and self.artifact == other.artifact
            and np.array_equal(self.half_offsets, other.half_offsets)
        )

    def __hash__(self) -> int:
        return hash((self.control, self.units, self.half_offsets.tobytes()))

    @property
    def n_axis(self) -> int:
        return int(self.half_offsets.shape[0])

    @property
    def length_units(self) -> str:
        """Return the units of :attr:`half_offsets`, the default length if unset."""

        return self.units or default_units("length")

    def with_default_length(self, units: str) -> "HalfOffsets":
        """Return this axis with bare half-offsets read in ``units``."""

        if self.units is not None:
            return self
        return dataclasses.replace(self, units=unit_expression(units))

    def coordinates(self) -> np.ndarray:
        """Return the half-offset vectors in meters, shape ``(n, dim)``."""

        return _convert(self.half_offsets, self.length_units, "m")

    def to_fs(self, control_id: Optional[str] = None) -> Dict[str, Any]:
        """Return the ``fwi_operator.extension.fields[]`` entry."""

        offsets: Dict[str, Any] = {
            "half_offsets": self.half_offsets.tolist(),
            "units": self.length_units,
        }
        if self.packet_mb is not None:
            offsets["packet_mb"] = self.packet_mb
        if self.artifact is not None:
            offsets["artifact"] = str(self.artifact)
        return {
            "control": self.control if control_id is None else control_id,
            "offsets": offsets,
        }


ExtensionField = Union[HalfLags, HalfOffsets]


def _field_fs(
    field_: ExtensionField, control_id: Optional[str], legacy_lags: bool
) -> Dict[str, Any]:
    if isinstance(field_, HalfLags):
        return field_.to_fs(control_id, legacy_lags=legacy_lags)
    return field_.to_fs(control_id)


def _unconverged_detail(report: Any, extension: "Extension") -> str:
    """Explain an unconverged inner CG with its residual and the usual remedies."""
    if not report.rhs_norm or report.residual_norm is None:
        return ""
    relative = report.residual_norm / report.rhs_norm
    target = max(extension.tolerance, extension.absolute_tolerance / report.rhs_norm)
    return (
        f": relative residual {relative:.3g} > {target:.3g}. A damping far below "
        "the normal's scale makes the fit ill conditioned; use damping='auto' or "
        "raise relative_damping, damping or max_iterations. The single-precision "
        "normal is consistent to only about 1e-4 relative, so tolerances near or "
        "below that may not be met"
    )


# ---------------------------------------------------------------------------
# extension
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Extension(UnitInputs):
    """Auxiliary model extension: fields plus the inner-solve settings.

    The inner fit solves ``(BᴴWB + lambda I + P) t = BᴴW r`` for the taps
    ``t`` (``P``: the lag/offset penalties), i.e. it adds ``lambda / 2 *
    ||t||²`` to the objective.

    Args:
        fields: One :class:`HalfLags` or :class:`HalfOffsets` per material control.
        damping: ``"auto"`` (default) sets ``lambda = relative_damping * rho``,
            with ``rho`` the largest eigenvalue of the inner normal ``BᴴWB``
            (frequency weights included), estimated by a short Lanczos run in
            the first solve of each stage and then frozen for the stage
            (:attr:`ExtendedProblem.inner_damping`). A positive number is
            ``lambda`` itself. Before 2026-12 a number was an amplitude whose
            square entered the normal; pass ``old**2`` for the same fit.
        relative_damping: ``epsilon`` of ``damping="auto"`` (default 1e-3).
        lag_penalty, lag_scale: Squared lag penalty ``lag_penalty * tau /
            lag_scale`` with half lag ``tau``; a nonzero penalty needs a positive time scale
            (quantity, ``(value, units)`` or seconds).
        offset_penalty, offset_scale: The same for spatial half-offsets
            (``offset_penalty * |h| / offset_scale``; a length scale: quantity,
            ``(value, units)`` or a number in the simulation's default length).
        field_scales: Optional physical amplitude per field (Krylov
            coordinates ``z`` with ``taps = scale * z``).
        tolerance, absolute_tolerance, max_iterations: Inner CG controls
            (relative tolerance 1e-3 and 200 iterations by default; with auto
            damping the condition number is about 1/relative_damping).
        require_convergence: Fail an unconverged inner solve.
        gradient_checkpoints: Optional output prefix for a fixed-tap model
            gradient at selected L2 CG iterations. This adds three propagation
            solves per source batch and frequency per checkpoint; intermediate
            gradients are not stationary reduced gradients.
        gradient_checkpoint_interval: Positive CG interval between checkpoints
            (default 1). Skipped iterations do not compute a model gradient.
        cache_mb: Per-rank incident-checkpoint budget.
        workspace_mb: Deprecated and ignored; the retained source-batch
            workspace is indivisible.
        max_outer_iterations, max_line_search, gradient_tolerance
        (relative), gradient_absolute_tolerance: Robust (Huber, Student-t)
            observed-data inner iteration controls.
        reduced_normal: Optional overrides ``{relative_tolerance,
            absolute_tolerance, max_iterations}`` for the Schur response
            solve (defaults inherit the inner solver settings).
        frequency_coupling: ``"shared"`` (default) fits common taps to the
            frequency band; ``"independent"`` fits each frequency separately.
    """

    fields: Sequence[ExtensionField]
    damping: Any = AUTO
    lag_penalty: float = 0.0
    lag_scale: Any = None
    offset_penalty: float = 0.0
    offset_scale: Any = None
    field_scales: Optional[Sequence[float]] = None
    tolerance: float = 1.0e-3
    absolute_tolerance: float = 0.0
    max_iterations: int = 200
    require_convergence: bool = True
    gradient_checkpoints: Optional[str] = None
    gradient_checkpoint_interval: int = 1
    cache_mb: Optional[float] = None
    workspace_mb: Optional[float] = None
    max_outer_iterations: Optional[int] = None
    max_line_search: Optional[int] = None
    gradient_tolerance: Optional[float] = None
    gradient_absolute_tolerance: Optional[float] = None
    reduced_normal: Optional[Mapping[str, Any]] = None
    frequency_coupling: str = "shared"
    relative_damping: Optional[float] = None

    def __post_init__(self) -> None:
        interval = self.gradient_checkpoint_interval
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, np.integer))
            or interval < 1
        ):
            raise ValueError("gradient_checkpoint_interval must be a positive integer")
        if self.gradient_checkpoints is not None:
            prefix = str(self.gradient_checkpoints).strip()
            if not prefix:
                raise ValueError(
                    "gradient_checkpoints must be a nonempty output prefix"
                )
            object.__setattr__(self, "gradient_checkpoints", prefix)
        if self.frequency_coupling not in {"shared", "independent"}:
            raise ValueError("frequency_coupling must be 'shared' or 'independent'")
        fields = (
            [self.fields]
            if isinstance(self.fields, (HalfLags, HalfOffsets))
            else list(self.fields)
        )
        if not fields:
            raise ValueError("Extension requires at least one field")
        seen = set()
        for field_ in fields:
            if not isinstance(field_, (HalfLags, HalfOffsets)):
                raise TypeError("Extension fields must be HalfLags or HalfOffsets")
            if field_.control in seen:
                raise ValueError(f"duplicate extension control {field_.control!r}")
            seen.add(field_.control)
        object.__setattr__(self, "fields", tuple(fields))

        damping, epsilon = resolve_damping(
            self.damping, self.relative_damping, label="Extension"
        )
        object.__setattr__(self, "damping", damping)
        object.__setattr__(self, "relative_damping", epsilon)

        for key in ("lag_penalty", "offset_penalty"):
            penalty = float(getattr(self, key))
            if not math.isfinite(penalty) or penalty < 0.0:
                raise ValueError(f"{key} must be finite and nonnegative")
            object.__setattr__(self, key, penalty)
        lag_scale = _scale_payload(self.lag_scale, "s", "lag_scale")
        offset_scale = _scale_payload(self.offset_scale, None, "offset_scale")
        for label, scale in (("lag_scale", lag_scale), ("offset_scale", offset_scale)):
            if scale is not None and (
                not math.isfinite(scale["value"]) or scale["value"] <= 0.0
            ):
                raise ValueError(f"{label} must be positive")
        if self.lag_penalty > 0.0 and lag_scale is None:
            raise ValueError("lag_penalty > 0 requires lag_scale")
        if self.offset_penalty > 0.0 and offset_scale is None:
            raise ValueError("offset_penalty > 0 requires offset_scale")
        if lag_scale is not None:
            _convert(np.ones(1), lag_scale["units"], "s")
        if offset_scale is not None and offset_scale["units"] is not None:
            _convert(np.ones(1), offset_scale["units"], "m")
        object.__setattr__(self, "lag_scale", lag_scale)
        object.__setattr__(self, "offset_scale", offset_scale)

        if self.field_scales is not None:
            scales = tuple(float(v) for v in np.asarray(self.field_scales).reshape(-1))
            if len(scales) != len(fields):
                raise ValueError(
                    f"field_scales needs one entry per field ({len(fields)})"
                )
            if any(not math.isfinite(s) or s <= 0.0 for s in scales):
                raise ValueError("field_scales must be positive")
            object.__setattr__(self, "field_scales", scales)

        tolerance = float(self.tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        object.__setattr__(self, "tolerance", tolerance)
        absolute = float(self.absolute_tolerance)
        if not math.isfinite(absolute) or absolute < 0.0:
            raise ValueError("absolute_tolerance must be nonnegative")
        object.__setattr__(self, "absolute_tolerance", absolute)
        iterations = int(self.max_iterations)
        if iterations < 0:
            raise ValueError("max_iterations must be nonnegative")
        object.__setattr__(self, "max_iterations", iterations)
        object.__setattr__(self, "require_convergence", bool(self.require_convergence))
        if self.workspace_mb is not None:
            warnings.warn(WORKSPACE_DEPRECATION, DeprecationWarning, stacklevel=3)
        for key in (
            "cache_mb",
            "gradient_tolerance",
            "gradient_absolute_tolerance",
        ):
            value = getattr(self, key)
            if value is not None:
                number = float(value)
                if not math.isfinite(number) or number < 0.0:
                    raise ValueError(f"{key} must be finite and nonnegative")
                object.__setattr__(self, key, number)
        for key in ("max_outer_iterations", "max_line_search"):
            value = getattr(self, key)
            if value is not None:
                count = int(value)
                if count < 1:
                    raise ValueError(f"{key} must be positive")
                object.__setattr__(self, key, count)
        if self.reduced_normal is not None:
            if not isinstance(self.reduced_normal, Mapping):
                raise TypeError("reduced_normal must be a mapping")
            unknown = sorted(set(self.reduced_normal).difference(_REDUCED_NORMAL_KEYS))
            if unknown:
                raise ValueError(
                    f"unsupported reduced_normal option(s): {', '.join(unknown)}"
                )
            options: Dict[str, Any] = {}
            for key in ("relative_tolerance", "absolute_tolerance"):
                if key in self.reduced_normal:
                    number = float(self.reduced_normal[key])
                    if not math.isfinite(number) or number < 0.0:
                        raise ValueError(f"reduced_normal {key} must be nonnegative")
                    options[key] = number
            if "max_iterations" in self.reduced_normal:
                count = int(self.reduced_normal["max_iterations"])
                if count < 0:
                    raise ValueError(
                        "reduced_normal max_iterations must be nonnegative"
                    )
                options["max_iterations"] = count
            object.__setattr__(self, "reduced_normal", options)

    @property
    def controls(self) -> Tuple[str, ...]:
        """Return the field controls in order."""

        return tuple(field_.control for field_ in self.fields)

    def solver_fs(
        self, *, legacy_lags: bool = False, damping: Any = None
    ) -> Dict[str, Any]:
        """Return ``extension.solver`` without the ``solution``/``report`` paths.

        ``legacy_lags`` doubles ``lag_scale`` for solvers that penalize the full
        source delay ``2 * tau`` (see :meth:`HalfLags.to_fs`). ``damping`` is a
        resolved weight ``lambda`` (or one per frequency task) for an auto
        extension; without it an auto extension requests ``relative_damping``.
        Sauce's ``damping`` is the amplitude ``sqrt(lambda)``.
        """

        weight = self.damping if damping is None else damping
        solver: Dict[str, Any] = {}
        if isinstance(weight, str):
            solver["relative_damping"] = self.relative_damping
        elif np.ndim(weight) == 0:
            solver["damping"] = math.sqrt(float(weight))
        else:
            solver["damping"] = [math.sqrt(float(w)) for w in weight]
        solver.update(
            {
                "relative_tolerance": self.tolerance,
                "absolute_tolerance": self.absolute_tolerance,
                "max_iterations": self.max_iterations,
                "require_convergence": self.require_convergence,
            }
        )
        if self.lag_penalty > 0.0 or self.lag_scale is not None:
            solver["lag_penalty"] = self.lag_penalty
        if self.lag_scale is not None:
            solver["lag_scale"] = dict(self.lag_scale)
            if legacy_lags:
                solver["lag_scale"]["value"] = 2.0 * float(self.lag_scale["value"])
        if self.offset_penalty > 0.0 or self.offset_scale is not None:
            solver["offset_penalty"] = self.offset_penalty
        if self.offset_scale is not None:
            solver["offset_scale"] = {
                "value": self.offset_scale["value"],
                "units": self.offset_scale["units"] or default_units("length"),
            }
        if self.field_scales is not None:
            solver["field_scales"] = list(self.field_scales)
        if self.gradient_checkpoints is not None:
            solver["gradient_checkpoints"] = self.gradient_checkpoints
            solver["gradient_checkpoint_interval"] = int(
                self.gradient_checkpoint_interval
            )
        for key, name in (
            ("cache_mb", "cache_mb"),
            ("max_outer_iterations", "max_outer_iterations"),
            ("max_line_search", "max_line_search"),
            ("gradient_tolerance", "gradient_relative_tolerance"),
            ("gradient_absolute_tolerance", "gradient_absolute_tolerance"),
        ):
            value = getattr(self, key)
            if value is not None:
                solver[name] = value
        return solver

    def fields_fs(
        self, ids: Optional[Mapping[str, str]] = None, *, legacy_lags: bool = False
    ) -> List[Dict[str, Any]]:
        """Return ``extension.fields`` (``ids`` maps controls to Sauce ids)."""

        table = dict(ids or {})
        return [_field_fs(f, table.get(f.control), legacy_lags) for f in self.fields]

    def to_fs(
        self, ids: Optional[Mapping[str, str]] = None, *, legacy_lags: bool = False
    ) -> Dict[str, Any]:
        """Return the ``fields`` and ``solver`` parts of ``fwi_operator.extension``."""

        payload: Dict[str, Any] = {
            "fields": self.fields_fs(ids, legacy_lags=legacy_lags),
            "solver": self.solver_fs(legacy_lags=legacy_lags),
        }
        if self.reduced_normal is not None:
            payload["reduced_normal"] = dict(self.reduced_normal)
        return payload

    def lag_scale_seconds(self) -> Optional[float]:
        if self.lag_scale is None:
            return None
        return float(
            _convert(np.array([self.lag_scale["value"]]), self.lag_scale["units"], "s")[
                0
            ]
        )

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        """Yield a bare ``offset_scale`` (read in the default length)."""

        yield from super()._unitless_inputs(defaults)
        for name, units, value in self._bare_lengths():
            yield name, _as_unit_defaults(defaults).unit_for(units), value

    def _bare_lengths(self) -> Tuple[Tuple[str, str, Any], ...]:
        """Return the ``(path, "length", value)`` inputs without units.

        Paths are relative to this extension; half-offset fields report
        their own when walked.
        """

        scale = self.offset_scale
        if scale is None or scale.get("units") is not None:
            return ()
        return _assumed_inputs(("offset_scale", "length", scale["value"]))

    def offset_scale_meters(self) -> Optional[float]:
        if self.offset_scale is None:
            return None
        units = self.offset_scale["units"] or default_units("length")
        return float(_convert(np.array([self.offset_scale["value"]]), units, "m")[0])

    def with_default_length(self, units: str) -> "Extension":
        """Return this extension with bare lengths read in ``units``.

        :class:`ExtendedProblem` binds an extension with its simulation's
        default length (``m`` unless ``Project(units=...)`` says otherwise).
        """

        units = unit_expression(units)
        fields = tuple(
            f.with_default_length(units) if isinstance(f, HalfOffsets) else f
            for f in self.fields
        )
        scale = self.offset_scale
        if scale is not None and scale["units"] is None:
            scale = {"value": scale["value"], "units": units}
        if fields == tuple(self.fields) and scale is self.offset_scale:
            return self
        return dataclasses.replace(self, fields=fields, offset_scale=scale)

    def axis_penalties(self, space: "ExtensionSpace") -> np.ndarray:
        """Return the squared axis penalty per packed tap of ``space``.

        ``(lag_penalty * tau / lag_scale)**2`` for lag fields and
        ``(offset_penalty * |h| / offset_scale)**2`` for offset fields, zero
        when the penalty is off; the damping weight is not included.
        """

        out = np.zeros(space.size, dtype=np.float64)
        for control, sl in space.slices.items():
            field_ = space.field(control)
            count = space.spatial_counts[control]
            coordinates = space.axis_coordinates(control)
            if isinstance(field_, HalfLags):
                scale = self.lag_scale_seconds()
                weights = (
                    np.zeros(field_.n_axis)
                    if self.lag_penalty == 0.0 or scale is None
                    else (self.lag_penalty * np.abs(coordinates) / scale) ** 2
                )
            else:
                scale = self.offset_scale_meters()
                weights = (
                    np.zeros(field_.n_axis)
                    if self.offset_penalty == 0.0 or scale is None
                    else (
                        self.offset_penalty
                        * np.linalg.norm(coordinates, axis=1)
                        / scale
                    )
                    ** 2
                )
            out[sl] = np.repeat(weights, count)
        return out


# ---------------------------------------------------------------------------
# tap space and vectors
# ---------------------------------------------------------------------------


def _align_offsets(data: xr.DataArray, offsets: np.ndarray) -> xr.DataArray:
    """Match whole physical rows, including repeated horizontal components."""
    names = ("x", "y", "z") if offsets.shape[1] == 3 else ("x", "z")
    columns = []
    for name in names:
        key = f"half_offset_{name}"
        if key not in data.coords or data.coords[key].dims != ("offset",):
            raise ValueError(f"Expected {key} along offset")
        coord = data.coords[key]
        columns.append(_block_magnitudes(coord.data, coord.attrs.get("units"), "m"))
    actual = np.column_stack(columns)
    # The exported integer index breaks ties if a physical row is repeated.
    indices = np.arange(len(actual))
    labels = data.coords["offset"].values if "offset" in data.coords else indices
    if np.array_equal(labels, indices) and np.array_equal(actual, offsets):
        return data
    src = np.lexsort((labels, *actual.T))
    dst = np.lexsort(offsets.T)
    if actual.shape != offsets.shape or not np.allclose(
        actual[src], offsets[dst], rtol=2 * float(np.finfo(np.float32).eps), atol=1e-10
    ):
        raise ValueError("Physical half offsets do not match the extension")
    order = np.empty_like(src)
    order[dst] = src
    return data.isel(offset=order)


class ExtensionSpace:
    """Tap space of an :class:`Extension` over the material blocks of a space.

    Each field contributes ``spatial_count x n_axis`` real taps in Sauce's
    ``fs-extension-vector-1`` order: spatial index fastest, then axis, then
    field.  The spatial count is the full Sauce-layout size of the borrowed
    material block (taps are never masked by support).

    Args:
        space: Control space whose material blocks the fields borrow.
        fields: :class:`Extension` or the field sequence.
    """

    def __init__(self, space: ControlSpace, fields: Any) -> None:
        if isinstance(fields, Extension):
            fields = fields.fields
        elif isinstance(fields, (HalfLags, HalfOffsets)):
            fields = [fields]
        self.space = space
        self.fields: Tuple[ExtensionField, ...] = tuple(fields)
        if not self.fields:
            raise ValueError("ExtensionSpace requires at least one field")
        self.blocks: Dict[str, ResolvedBlock] = {}
        self.control_ids: Dict[str, str] = {}
        self.spatial_counts: Dict[str, int] = {}
        self._slices: Dict[str, slice] = {}
        offset = 0
        for field_ in self.fields:
            try:
                matches = space._select(field_.control)
            except KeyError as exc:
                raise ValueError(
                    f"extension control {field_.control!r} is not a block of the "
                    f"control space {list(space.blocks)}"
                ) from exc
            if len(matches) != 1:
                raise ValueError(
                    f"extension control {field_.control!r} addresses "
                    f"{len(matches)} blocks; extension fields borrow one material "
                    "control map each"
                )
            block = matches[0]
            if block.kind not in MATERIAL_KINDS:
                raise ValueError(
                    f"extension control {field_.control!r} is a {block.kind} block; "
                    "extension fields borrow material control maps only"
                )
            if field_.control in self.blocks:
                raise ValueError(f"duplicate extension control {field_.control!r}")
            self.blocks[field_.control] = block
            self.control_ids[field_.control] = unqualified_block_name(block.name)
            count = int(block.size)
            self.spatial_counts[field_.control] = count
            self._slices[field_.control] = slice(offset, offset + count * field_.n_axis)
            offset += count * field_.n_axis
        self._size = offset

    # -- descriptors ----------------------------------------------------------

    @property
    def controls(self) -> Tuple[str, ...]:
        return tuple(self.blocks)

    def field(self, control: str) -> ExtensionField:
        for field_ in self.fields:
            if field_.control == control:
                return field_
        raise KeyError(f"extension space has no field {control!r}")

    @property
    def size(self) -> int:
        return self._size

    @property
    def shape(self) -> Tuple[int]:
        return (self._size,)

    @property
    def slices(self) -> Dict[str, slice]:
        """Return ``control -> slice`` into the packed tap vector."""

        return dict(self._slices)

    def shapes(self) -> Dict[str, Tuple[int, int]]:
        """Return ``control -> (spatial_count, n_axis)``."""

        return {
            field_.control: (self.spatial_counts[field_.control], field_.n_axis)
            for field_ in self.fields
        }

    def axis_coordinates(self, control: str) -> np.ndarray:
        """Return the half lags in seconds ``(n,)`` or half-offsets in meters ``(n, dim)``."""

        return self.field(control).coordinates()

    def descriptor(self) -> List[Dict[str, Any]]:
        """Return a JSON-compatible description of the fields (fingerprinting)."""

        out = []
        for field_ in self.fields:
            entry = field_.to_fs(self.control_ids[field_.control])
            entry["spatial_count"] = self.spatial_counts[field_.control]
            out.append(entry)
        return out

    def fields_fs(self, *, legacy_lags: bool = False) -> List[Dict[str, Any]]:
        """Return ``fwi_operator.extension.fields`` with Sauce control ids."""

        return [
            _field_fs(field_, self.control_ids[field_.control], legacy_lags)
            for field_ in self.fields
        ]

    def equivalent(self, other: "ExtensionSpace") -> bool:
        return self is other or (
            self.size == other.size and self.descriptor() == other.descriptor()
        )

    def __repr__(self) -> str:
        parts = ", ".join(f"{c}[{n}x{k}]" for c, (n, k) in self.shapes().items())
        return f"ExtensionSpace({parts})"

    # -- vectors --------------------------------------------------------------

    def zeros(self) -> "ExtensionVector":
        return ExtensionVector(np.zeros(self.size), self)

    def ones(self) -> "ExtensionVector":
        return ExtensionVector(np.ones(self.size), self)

    def random(self, seed: Optional[int] = None) -> "ExtensionVector":
        rng = np.random.default_rng(seed)
        return ExtensionVector(rng.standard_normal(self.size), self)

    def vector(self, values: Any) -> "ExtensionVector":
        return ExtensionVector(values, self)

    def _spatial_axes(self, control: str) -> Dict[str, np.ndarray]:
        block = self.blocks[control]
        count = self.spatial_counts[control]
        if block.dims and block.coords and all(d in block.coords for d in block.dims):
            axes = {d: np.asarray(block.coords[d]) for d in block.dims}
            if np.prod([len(axis) for axis in axes.values()]) == count:
                return axes
        return {"coefficient": np.arange(count)}

    def _labelled_field(self, control: str, data: xr.DataArray) -> np.ndarray:
        block = self.blocks[control]
        axes = self._spatial_axes(control)
        units = self.space._axis_units(block)
        field = self.field(control)
        lag = isinstance(field, HalfLags)
        shift = "tau" if lag else "offset"
        rename = {
            str(k): v.attrs["control_axis"]
            for k, v in data.coords.items()
            if "control_axis" in v.attrs
        }
        if rename:
            data = data.rename(rename)
        if not data.coords and all(str(d).startswith("dim_") for d in data.dims):
            return _block_magnitudes(
                data.data, data.attrs.get("units"), block.value_units
            )
        if (
            not lag
            and shift not in data.dims
            and shift in data.coords
            and data.coords[shift].ndim == 1
        ):
            data = data.swap_dims({data.coords[shift].dims[0]: shift})
        if field.n_axis == 1 and shift not in data.dims:
            data = data.expand_dims(shift)
        if set(data.dims) != {*axes, shift}:
            raise ValueError(f"Field {control!r} expects dimensions {(*axes, shift)}")
        data = data.transpose(*axes, shift)
        if data.shape != (*map(len, axes.values()), field.n_axis):
            raise ValueError(
                f"Field {control!r} has incompatible grid shape {data.shape}"
            )
        if lag:
            axes[shift] = field.coordinates()
            units[shift] = "s"
        elif any(str(k).startswith("half_offset_") for k in data.coords):
            data = _align_offsets(data, field.coordinates())
        else:
            axes[shift] = np.arange(field.n_axis)
        for dim, expected in axes.items():
            if dim in data.coords:
                coord = data.coords[dim]
                axis = _block_magnitudes(
                    coord.data, coord.attrs.get("units"), units.get(dim)
                )
                order = _coordinate_order(axis, expected, dim)
                if order is not None:
                    data = data.isel({dim: order})
        values = _block_magnitudes(
            data.data, data.attrs.get("units"), block.value_units
        )
        return values.reshape(-1, field.n_axis, order="F")

    def pack(self, fields: Mapping[str, Any]) -> "ExtensionVector":
        """Pack positional arrays or align labelled fields by spatial and tap coordinates."""
        values = np.zeros(self.size, dtype=np.float64)
        aliases = {name: key for key, name in self.control_ids.items()}
        supplied = {}
        for name, value in fields.items():
            control = name if name in self.blocks else aliases.get(name, name)
            if control not in self.blocks:
                raise KeyError(f"unknown extension field(s): {name}")
            if control in supplied:
                raise ValueError(f"duplicate extension field {control!r}")
            supplied[control] = value
        for control, shape in self.shapes().items():
            if control not in supplied:
                continue
            value = supplied[control]
            if isinstance(value, xr.DataArray):
                value = self._labelled_field(control, value)
            elif is_quantity(value):
                value = _block_magnitudes(value, None, self.blocks[control].value_units)
            array = np.asarray(value, dtype=np.float64)
            if array.ndim == 1:
                array = array.reshape(-1, 1)
            if array.shape != shape:
                raise ValueError(
                    f"field {control!r} has shape {array.shape}; expected {shape}"
                )
            values[self._slices[control]] = array.reshape(-1, order="F")
        return ExtensionVector(values, self)

    def unpack(self, vector: Any) -> Dict[str, np.ndarray]:
        """Return ``control -> (spatial_count, n_axis)`` arrays of a vector."""

        values = (
            vector.values if isinstance(vector, ExtensionVector) else np.asarray(vector)
        )
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size != self.size:
            raise ValueError(
                f"vector has {values.size} entries; the space has {self.size}"
            )
        return {
            control: np.array(values[self._slices[control]].reshape(shape, order="F"))
            for control, shape in self.shapes().items()
        }


class ExtensionVector:
    """Real tap vector on an :class:`ExtensionSpace` (tangent or covector)."""

    __array_priority__ = 20.0

    def __init__(self, values: Any, space: ExtensionSpace) -> None:
        if not isinstance(space, ExtensionSpace):
            raise TypeError("ExtensionVector requires an ExtensionSpace")
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("extension vectors are real")
        array = np.array(array, dtype=np.float64).reshape(-1)
        if array.size != space.size:
            raise ValueError(
                f"vector has {array.size} entries; the extension space has {space.size}"
            )
        self._values = array
        self.space = space

    @property
    def values(self) -> np.ndarray:
        return self._values

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._values, dtype=dtype)

    @property
    def shape(self) -> Tuple[int]:
        return (int(self._values.size),)

    @property
    def size(self) -> int:
        return int(self._values.size)

    def __len__(self) -> int:
        return int(self._values.size)

    def __iter__(self) -> Iterator[float]:
        return iter(self._values.tolist())

    def copy(self) -> "ExtensionVector":
        return ExtensionVector(self._values, self.space)

    def _other(self, other: Any) -> Any:
        if isinstance(other, ExtensionVector):
            if other.space is not self.space and not other.space.equivalent(self.space):
                raise ValueError("extension vectors belong to different spaces")
            return other._values
        array = np.asarray(other)
        if array.ndim == 0:
            return array
        if array.shape != self._values.shape:
            raise ValueError(f"operand shape {array.shape} does not match {self.shape}")
        return array

    def __add__(self, other: Any) -> "ExtensionVector":
        return ExtensionVector(self._values + self._other(other), self.space)

    __radd__ = __add__

    def __sub__(self, other: Any) -> "ExtensionVector":
        return ExtensionVector(self._values - self._other(other), self.space)

    def __rsub__(self, other: Any) -> "ExtensionVector":
        return ExtensionVector(self._other(other) - self._values, self.space)

    def __mul__(self, other: Any) -> "ExtensionVector":
        return ExtensionVector(self._values * self._other(other), self.space)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "ExtensionVector":
        return ExtensionVector(self._values / self._other(other), self.space)

    def __neg__(self) -> "ExtensionVector":
        return ExtensionVector(-self._values, self.space)

    def __pos__(self) -> "ExtensionVector":
        return self.copy()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtensionVector):
            return NotImplemented
        return self.space.equivalent(other.space) and np.array_equal(
            self._values, other._values
        )

    __hash__ = None  # type: ignore[assignment]  # noqa: PLW1641

    def dot(self, other: Any) -> float:
        return float(np.dot(self._values, self._other(other)))

    def norm(self, order: Any = None) -> float:
        return float(np.linalg.norm(self._values, ord=order))

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return self.space.unpack(self._values)[key]
        return self._values[key]

    def fields(self) -> Dict[str, np.ndarray]:
        """Return ``control -> (spatial_count, n_axis)`` arrays."""

        return self.space.unpack(self._values)

    def __repr__(self) -> str:
        return f"ExtensionVector(size={self.size}, norm={self.norm():.6g})"

    # -- conversions ----------------------------------------------------------

    def to_xarray(self) -> Any:
        """Return an ``xarray.Dataset`` with one array per control.

        Dimensions are the block's coordinate dimensions (or ``coefficient``)
        times ``tau`` (half lags in seconds) or ``offset`` (index). Half-offset
        vector components in meters are ``half_offset_x`` and ``half_offset_z``
        (and ``half_offset_y`` in 3D) coordinates along ``offset``; for example
        ``image.swap_dims(offset="half_offset_x")`` indexes a horizontal gather.
        """

        arrays: Dict[str, xr.DataArray] = {}
        for control, values in self.fields().items():
            block = self.space.blocks[control]
            field_ = self.space.field(control)
            spatial = self.space._spatial_axes(control)
            dims = list(spatial)
            shape = [len(v) for v in spatial.values()]
            coords: Dict[str, Any] = dict(spatial)
            axis = field_.axis
            if isinstance(field_, HalfLags):
                axis = "tau"
                coords[axis] = (
                    axis,
                    field_.coordinates(),
                    {"units": "s", "long_name": "half time lag"},
                )
            else:
                offsets = field_.coordinates()
                coords[axis] = np.arange(field_.n_axis)
                names = ("x", "y", "z") if offsets.shape[1] == 3 else ("x", "z")
                for name, component in zip(names, offsets.T):
                    coords[f"half_offset_{name}"] = (
                        axis,
                        component,
                        {"units": "m", "long_name": f"half offset {name}"},
                    )
            data = values.reshape(shape + [field_.n_axis], order="F")
            array = xr.DataArray(
                data,
                dims=dims + [axis],
                coords=coords,
                name=self.space.control_ids[control],
            )
            for dim, unit in self.space.space._axis_units(block).items():
                if dim in spatial:
                    array.coords[dim].attrs["units"] = unit
            if block.value_units:
                array.attrs["coefficient_units"] = block.value_units
            arrays[self.space.control_ids[control]] = array
        return _control_dataset(arrays)

    def to_file(
        self,
        *,
        fingerprint: str,
        baseline: Optional[str] = None,
        role: str = "tangent",
        control_identity: Optional[str] = None,
    ) -> ExtensionVectorFile:
        """Return the ``fs-extension-vector-1`` representation.

        A vector for every frequency task carries ``control_identity`` instead of
        one task's ``baseline``.
        """

        fields = [
            ExtensionVectorField(
                values,
                axis=self.space.field(control).axis,
                control=self.space.control_ids[control],
            )
            for control, values in self.fields().items()
        ]
        return ExtensionVectorFile(
            fields,
            fingerprint=fingerprint,
            baseline=baseline,
            role=role,
            control_identity=control_identity,
        )

    @classmethod
    def from_file(
        cls, file: Union[ExtensionVectorFile, str, Path], space: ExtensionSpace
    ) -> "ExtensionVector":
        """Read a vector file onto ``space`` (fields matched by position)."""

        if not isinstance(file, ExtensionVectorFile):
            file = ExtensionVectorFile.read(file)
        if len(file.fields) != len(space.fields):
            raise ValueError(
                f"extension vector has {len(file.fields)} fields; the space has "
                f"{len(space.fields)}"
            )
        packed: Dict[str, np.ndarray] = {}
        for stored, field_ in zip(file.fields, space.fields):
            expected = (space.spatial_counts[field_.control], field_.n_axis)
            if stored.axis != field_.axis:
                raise ValueError(
                    f"field {field_.control!r} is a {field_.axis} field; the file "
                    f"carries a {stored.axis} axis"
                )
            if stored.values.shape != expected:
                raise ValueError(
                    f"field {field_.control!r} has shape {stored.values.shape} in the "
                    f"file; the space expects {expected}"
                )
            if (
                stored.control is not None
                and stored.control != space.control_ids[field_.control]
            ):
                raise ValueError(
                    f"field {field_.control!r} is bound to control "
                    f"{stored.control!r} in the file"
                )
            packed[field_.control] = stored.values
        return space.pack(packed)


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ExtensionManifest:
    """Reader for the ``fs-model-extension-1`` descriptor of one task."""

    fingerprint: str
    baseline: str
    fields: Tuple[Dict[str, Any], ...]
    raw: Dict[str, Any] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )
    # The frequency-independent identity of the task's linearization (newer Sauce).
    control_identity: Optional[str] = None

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExtensionManifest":
        data = json.loads(Path(path).read_text())
        schema = data.get("schema")
        if schema != EXTENSION_MANIFEST_SCHEMA:
            raise ValueError(
                f"{path} has schema {schema!r}; expected {EXTENSION_MANIFEST_SCHEMA!r}"
            )
        return cls(
            fingerprint=str(data["fingerprint"]),
            baseline=str(data["baseline"]),
            fields=tuple(dict(f) for f in data.get("fields", [])),
            raw=dict(data),
            control_identity=data.get("control_identity"),
        )

    def check(self, space: ExtensionSpace, path: Path) -> None:
        """Fail when the descriptor's spatial counts differ from ``space``."""

        if not self.fields:
            return
        if len(self.fields) != len(space.fields):
            raise ValueError(
                f"{path} describes {len(self.fields)} fields; the extension has "
                f"{len(space.fields)}"
            )
        for entry, field_ in zip(self.fields, space.fields):
            count = entry.get("spatial_count")
            expected = space.spatial_counts[field_.control]
            if count is not None and int(count) != expected:
                raise ValueError(
                    f"{path}: field {field_.control!r} has {count} spatial taps in "
                    f"Sauce; the control block has {expected} DOFs"
                )


# ---------------------------------------------------------------------------
# linearization
# ---------------------------------------------------------------------------


def _reduced_value(report: ExtensionSolveReport) -> float:
    """Return the reduced objective of one task from its solve report."""

    if report.reduced_objective is not None:
        return float(report.reduced_objective)
    if report.objective is not None:
        return float(report.objective)
    if report.data_objective is not None and report.regularization is not None:
        return float(report.data_objective) + float(report.regularization)
    if report.quadratic_objective is not None:
        return float(report.quadratic_objective)
    raise ValueError("extension solve report carries no objective value")


class ExtensionLinearization:
    """One saved extension ``linearize`` state (one task per frequency).

    Attributes:
        problem: The :class:`ExtendedProblem` that produced it.
        space: Control space of the active material blocks (support applied).
        extension_space: The tap space.
        point / state: The linearization point (active slice / full state).
        job: The extension ``linearize`` job.
        reports: Per-task objective reports of the fixed background.
        baseline_value: Weighted misfit at zero taps.
        covector: Extension covector of the residual (``Re B^H W r`` at
            zero taps), summed with the frequency weights.
        manifests: Per-task ``fs-model-extension-1`` descriptors.
    """

    def __init__(
        self,
        problem: "ExtendedProblem",
        *,
        space: ControlSpace,
        state: ControlState,
        entry: LinearizationEntry,
        reports: Sequence[ObjectiveReport],
        manifests: Sequence[ExtensionManifest],
        covector: ExtensionVector,
        support_masks: Mapping[str, np.ndarray],
    ) -> None:
        self.problem = problem
        self.space = space
        self.extension_space = problem.extension_space
        self.extension = problem.extension
        self.state = state
        self.point = state.vector(space)
        self.entry = entry
        self.job: FWIOperatorJob = entry.job
        self.frequencies: List[Any] = list(self.job.f_list)
        self.fingerprint = entry.fingerprint
        assert entry.control_registry_fingerprint is not None
        self.registry_fingerprint: str = entry.control_registry_fingerprint
        self.reports = list(reports)
        self.manifests = list(manifests)
        self.frequency_weights: np.ndarray = _weights(problem, len(self.reports))
        self.baseline_value: float = total_value(
            self.reports, self.frequency_weights.tolist()
        )
        self.task_fingerprints: List[Tuple[str, str]] = [
            (
                report.state_fingerprint
                or entry.state_fingerprint
                or manifest.baseline,
                read_manifest(self.job, task=task).fingerprint,
            )
            for task, (report, manifest) in enumerate(
                zip(self.reports, self.manifests), start=1
            )
        ]
        self.extension_fingerprints: List[Tuple[str, str]] = [
            (manifest.fingerprint, manifest.baseline) for manifest in self.manifests
        ]
        # Every task of one linearization reports the same frequency-independent identity and extension
        # fingerprint when the solver supports single-copy inputs; otherwise inputs stay per task.
        identities = {manifest.control_identity for manifest in self.manifests}
        fingerprints = {manifest.fingerprint for manifest in self.manifests}
        self.control_identity: Optional[str] = (
            identities.pop()
            if len(identities) == 1 and len(fingerprints) == 1
            else None
        )
        self.support_masks = {
            name: np.array(mask, dtype=bool) for name, mask in support_masks.items()
        }
        self.covector = covector
        self._objective_states: Optional[List[ObjectiveState]] = None
        self._data_space: Optional[DataSpace] = None
        self._solution_vectors: Dict[int, ExtensionVector] = {}
        self._solution_job: Optional[FWIOperatorJob] = None
        self._solve_reports: Optional[List[ExtensionSolveReport]] = None
        self._gradient: Optional[ControlVector] = None
        self._jacobian: Optional[ExtensionJacobian] = None
        self._tap_normal: Optional[ExtensionNormal] = None
        self._normal: Optional[ReducedNormal] = None
        self._ops: Dict[str, OrderedDict[str, Any]] = {}
        self._counter = itertools.count(1)

    def __repr__(self) -> str:
        return (
            f"ExtensionLinearization(blocks={list(self.space.blocks)}, "
            f"taps={self.extension_space.size}, frequencies={self.frequencies})"
        )

    # -- descriptors ----------------------------------------------------------

    @property
    def view(self) -> "ImagingProblem":
        return self.problem.problem

    @property
    def objective_states(self) -> List[ObjectiveState]:
        if self._objective_states is None:
            self._objective_states = [
                ObjectiveState(self.job.state_file(task))
                for task in range(1, len(self.frequencies) + 1)
            ]
        return self._objective_states

    def objective_residual(self) -> DataVector:
        """Return the frozen, weighted comparison residual used by the Jacobian."""
        return objective_residual(self.data_space, self.objective_states)

    @property
    def data_space(self) -> DataSpace:
        if self._data_space is None:
            self._data_space = objective_space(
                self.view.simulation, self.frequencies, self.objective_states
            )
        return self._data_space

    @property
    def state_fingerprint(self) -> str:
        return self.task_fingerprints[0][0]

    # -- inner solve ----------------------------------------------------------

    def _solve(self, *, model_gradient: bool = False, **options: Any) -> FWIOperatorJob:
        """Run the shared-band fit, or explicitly requested independent fits."""

        record = self.problem._damping_record(self.state)
        if self.extension.damping == AUTO and record is None:
            if not self.view._solver_supports(INNER_FIT_RELATIVE_DAMPING):
                raise ValueError(
                    "Extension(damping='auto') needs a solver with "
                    f"{INNER_FIT_RELATIVE_DAMPING!r}; pass an explicit damping"
                )
        extension: dict[str, Any] = {
            "fields": self.extension_space.fields_fs(
                legacy_lags=self.problem._uses_legacy_lags()
            ),
            "cache_solution": True,
            "solver": {
                **self.extension.solver_fs(
                    legacy_lags=self.problem._uses_legacy_lags(),
                    damping=None if record is None else record["lambda"],
                ),
                "solution": "taps.h5",
                "report": "inner_solve.json",
            },
        }
        if self.shared_frequency_fit:
            extension["solver"]["frequency_weights"] = self.frequency_weights.tolist()
        job = self._action_job(
            "solve", extension=extension, model_gradient=model_gradient, **options
        )
        self.view._run_job(job)
        if self.extension.damping == AUTO and record is None:
            self._freeze_damping(job)
        return job

    def _freeze_damping(self, job: FWIOperatorJob) -> None:
        """Freeze the stage's auto damping from the first solve's reports."""

        raw = [
            json.loads(job.extension_report_file(task).read_text())
            for task in range(1, job.n_tasks + 1)
        ]
        weights = [float(r["damping_weight"]) for r in raw]
        scales = [float(r["normal_scale"]) for r in raw]
        actions = [int(r.get("normal_scale_actions", 0)) for r in raw]
        common = self.shared_frequency_fit or len(raw) == 1
        self.problem._damping_store.freeze(
            self.problem._stage_key(),
            self.state,
            {
                "lambda": weights[0] if common else weights,
                "relative_damping": self.extension.relative_damping,
                "normal_scale": scales[0] if common else scales,
                "normal_actions": actions[0] if common else sum(actions),
                "source": "estimated",
            },
        )

    def _remember_fit(self, job: FWIOperatorJob) -> None:
        """Keep reports available without downloading the fitted models."""
        reports = []
        for task in range(1, job.n_tasks + 1):
            report = ExtensionSolveReport.load(job.extension_report_file(task))
            if (report.fingerprint, report.baseline) != self.extension_fingerprints[
                task - 1
            ]:
                raise ValueError(
                    f"Extension solve report for task {task} has different shifts or saved state"
                )
            if (
                self.shared_frequency_fit
                and report.raw.get("scope") != "frequency_band"
            ):
                raise RuntimeError(
                    "Solver did not produce the requested shared-frequency fit"
                )
            if not report.converged:
                message = (
                    f"extension inner solve of task {task} "
                    f"({self.frequencies[task - 1]} Hz) did not converge after "
                    f"{report.iterations} iterations"
                    + _unconverged_detail(report, self.extension)
                )
                if self.extension.require_convergence:
                    raise RuntimeError(message)
                warnings.warn(
                    message + "; continuing because require_convergence=False "
                    "(a background gradient is then the fixed-tap gradient)",
                    RuntimeWarning,
                    stacklevel=4,
                )
            reports.append(report)
        self._solution_job = job
        self._solve_reports = reports
        self._solution_vectors.clear()

    def _ensure_solved(self, *, gradient: bool) -> None:
        if gradient:
            if self._gradient is None:
                job = self._solve(model_gradient=True, covector="gradient.h5")
                self._remember_fit(job)
                self._gradient = self._model_result(job)._as_gradient()
        elif self._solve_reports is None:
            self._remember_fit(self._solve())

    @property
    def shared_frequency_fit(self) -> bool:
        """Whether this point fits one tap vector across its frequency band."""
        return self.extension.frequency_coupling == "shared" and bool(
            len(self.frequencies) > 1 or np.any(self.frequency_weights != 1.0)
        )

    def _fitted_taps(self, task: int) -> ExtensionVector:
        """Read a requested fit once. Shared solves only need one copy."""
        from frequensolve.simulation.artifact_contract import ArtifactRequest

        job = self._solution_job
        assert job is not None
        common = self.shared_frequency_fit and len(self.frequencies) > 1
        if common:
            task = 1
        if task in self._solution_vectors:
            return self._solution_vectors[task]
        site = self.view.site
        if not self._solution_vectors and hasattr(site, "fetch_artifacts"):
            site.fetch_artifacts(
                job,
                requests=(
                    ArtifactRequest(role="model_extension_solution", retention="cache"),
                ),
                include_defaults=False,
            )
        stored = ExtensionVectorFile.read(job.extension_solution_file(task))
        if (
            stored.role != "tangent"
            or (stored.fingerprint, stored.baseline)
            != self.extension_fingerprints[task - 1]
        ):
            raise ValueError(
                f"Fitted extension for task {task} has a different role, shifts or saved state"
            )
        vector = ExtensionVector.from_file(stored, self.extension_space)
        if common:
            # All task reports reference this one fit. Use copy() for writable taps.
            vector.values.setflags(write=False)
        self._solution_vectors[task] = vector
        return vector

    @property
    def solutions(self) -> List[Tuple[ExtensionVector, ExtensionSolveReport]]:
        """Return each task's report with its fit. Shared fits use one read-only vector."""
        return [
            (self._fitted_taps(task), report)
            for task, report in enumerate(self.solve_reports, 1)
        ]

    @property
    def taps(self) -> List[ExtensionVector]:
        return [taps for taps, _ in self.solutions]

    @property
    def solve_reports(self) -> List[ExtensionSolveReport]:
        self._ensure_solved(gradient=False)
        assert self._solve_reports is not None
        return list(self._solve_reports)

    @property
    def converged(self) -> bool:
        return all(report.converged for report in self.solve_reports)

    @property
    def value(self) -> float:
        """Return the reduced objective (weighted sum of the task reports)."""

        if self.shared_frequency_fit:
            reports = self.solve_reports
            if all(r.data_objective is not None for r in reports):
                return float(
                    np.dot(
                        self.frequency_weights,
                        [
                            float(r.data_objective)
                            for r in reports
                            if r.data_objective is not None
                        ],
                    )
                    + reports[0].regularization
                )
            if reports[0].quadratic_objective is None:
                raise RuntimeError(
                    "Shared frequency solve did not report its objective"
                )
            return float(reports[0].quadratic_objective)
        return float(
            np.dot(
                self.frequency_weights,
                [_reduced_value(report) for report in self.solve_reports],
            )
        )

    @property
    def gradient(self) -> ControlVector:
        """Return the reduced background gradient on ``space``."""

        self._ensure_solved(gradient=True)
        assert self._gradient is not None
        return self._gradient

    @property
    def report(self) -> Dict[str, float]:
        """Return ``label -> weighted value`` of the reduced objective parts."""

        merged: Dict[str, float] = {}
        for weight, report in zip(self.frequency_weights, self.solve_reports):
            for label in ("data_objective", "regularization", "reduced_objective"):
                value = getattr(report, label)
                if value is not None:
                    merged[label] = merged.get(label, 0.0) + float(weight) * float(
                        value
                    )
        if self.shared_frequency_fit:
            regularization = self.solve_reports[0].regularization
            if regularization is None:
                raise RuntimeError(
                    "Shared frequency solve did not report its regularization"
                )
            merged["regularization"] = float(regularization)
            merged["reduced_objective"] = self.value
        return merged

    # -- operators ------------------------------------------------------------

    @property
    def jacobian(self) -> ExtensionJacobian:
        """Return the tap-space Jacobian ``B`` (extension ``jvp`` / ``vjp``)."""

        if self._jacobian is None:
            self._jacobian = ExtensionJacobian(self)
        return self._jacobian

    @property
    def tap_normal(self) -> ExtensionNormal:
        """Return the unregularized ``Re(B^H W B)`` on taps (extension ``normal``)."""

        if self._tap_normal is None:
            self._tap_normal = ExtensionNormal(self)
        return self._tap_normal

    @property
    def normal(self) -> ReducedNormal:
        """Return the reduced GN Schur normal on the control space."""

        if self.shared_frequency_fit:
            raise NotImplementedError(
                "Shared-frequency Schur actions are not yet available; the shared fit currently supports L2 values and gradients"
            )
        if self._normal is None:
            self._normal = ReducedNormal(self.problem, self.point, linearization=self)
        return self._normal

    # -- actions --------------------------------------------------------------

    def _tap_vector(self, t: Any) -> ExtensionVector:
        if isinstance(t, ExtensionVector):
            if t.space is not self.extension_space and not t.space.equivalent(
                self.extension_space
            ):
                raise ValueError("tap vector belongs to a different extension space")
            return t
        return ExtensionVector(t, self.extension_space)

    def _control_vector(self, dv: Any) -> ControlVector:
        if isinstance(dv, ControlVector):
            if dv.space is not self.space and not dv.space.equivalent(self.space):
                raise ValueError("direction belongs to a different control space")
            return dv
        return ControlVector(dv, self.space)

    def _data_vector(self, r: Any) -> DataVector:
        if isinstance(r, DataVector):
            if r.space != self.data_space:
                raise ValueError("objective vector belongs to a different data space")
            return r
        return DataVector(np.asarray(r, dtype=self.data_space.dtype), self.data_space)

    def _ops_dir(self) -> Path:
        assert self.entry.directory is not None
        path = Path(self.entry.directory) / "xops" / f"{next(self._counter):04d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _memo(self, action: str, digest: str, compute: Callable[[], Any]) -> Any:
        # A Krylov solve may use many distinct directions at a fixed model.
        # Bound each action separately so adjoints do not evict forward work.
        recent = self._ops.setdefault(action, OrderedDict())
        if digest in recent:
            recent.move_to_end(digest)
        else:
            recent[digest] = compute()
            if len(recent) > self.view.cache.capacity:
                recent.popitem(last=False)
        return recent[digest]

    def _action_job(self, action: str, **options: Any) -> FWIOperatorJob:
        """Build the one ``action`` job over every saved task of this point.

        A multi-task job names the saved-state stem (Sauce resolves each
        task's ``<stem>_<task><ext>``); a single-task job names task 1's file.
        """

        view = self.view
        view._sync_simulation(self.state)
        if action in {"vjp", "normal"} or options.get("covector") is not None:
            weights = (
                np.ones(len(self.frequencies))
                if action == "vjp"
                else self.frequency_weights
            )
            options["extension"]["stack_weights"] = weights.tolist()
        state = (
            self.job.state_file(1)
            if len(self.frequencies) == 1
            else self.job.state_file()
        )
        return view._operator_job(
            self.space,
            action,
            frequencies=self.frequencies,
            state=state,
            control_state=self.job.control_state,
            **options,
        )

    def _tap_stem(self, taps: ExtensionVector, directory: Path) -> Path:
        """Write ``taps`` once for every task, or once per task for older solvers; return the input."""

        stem = directory / "taps.h5"
        if self.control_identity is not None:
            taps.to_file(
                fingerprint=self.extension_fingerprints[0][0],
                control_identity=self.control_identity,
                role="tangent",
            ).write(stem)
            return stem
        for task, path in task_inputs(stem, len(self.frequencies)):
            fp, baseline = self.extension_fingerprints[task - 1]
            taps.to_file(fingerprint=fp, baseline=baseline, role="tangent").write(path)
        return stem

    def _direction_input(self, dv: ControlVector, directory: Path) -> Dict[str, Any]:
        """Return the job input of a physical direction: one direction set every task reads, or per-task copies.

        Extensions hold sources fixed, so no mechanism block needs rescaling.
        """

        if self.control_identity is None:
            return {"direction": self._direction_stem(dv, directory)}
        path = ControlVectorSetFile.from_vectors(
            [dv.to_file()], control_identity=self.control_identity
        ).write(directory / "directions.h5")
        return {"direction_set": path}

    def _direction_stem(self, dv: ControlVector, directory: Path) -> Path:
        """Write ``dv`` once per task (its state/registry fingerprints); return the input."""

        stem = directory / "direction.h5"
        for task, path in task_inputs(stem, len(self.frequencies)):
            state_fp, registry_fp = self.task_fingerprints[task - 1]
            dv.to_file(
                state_fingerprint=state_fp, registry_fingerprint=registry_fp
            ).write(path)
        return stem

    def _model_result(self, job: FWIOperatorJob) -> ControlVector:
        path = _packed_covector(
            job,
            self.manifests,
            registries=[registry for _, registry in self.task_fingerprints],
        )
        return _control_vector_from_file(
            ControlVectorFile.read(path, native=True), self.space
        )

    def _tap_result(self, job: FWIOperatorJob) -> ExtensionVector:
        return ExtensionVector.from_file(
            _packed_covector(job, self.manifests), self.extension_space
        )

    def weight_data(self, r: Any) -> DataVector:
        """Return ``W r`` (the per-frequency objective weights applied)."""

        dual = self._data_vector(r)
        values = np.array(dual.values, copy=True)
        for weight, frequency in zip(self.frequency_weights, self.frequencies):
            if weight == 1.0:
                continue
            for layout in self.data_space.term_layouts(frequency=frequency):
                values[layout.indices] *= float(weight)
        return DataVector(values, self.data_space)

    def jvp(self, t: Any) -> DataVector:
        """Return ``B @ t`` (extension ``jvp``, memoized per tap vector)."""

        taps = self._tap_vector(t)

        def compute() -> DataVector:
            directory = self._ops_dir()
            job = self._action_job(
                "jvp",
                extension={
                    "fields": self.extension_space.fields_fs(
                        legacy_lags=self.problem._uses_legacy_lags()
                    ),
                    "direction": self._tap_stem(taps, directory),
                },
                objective_vector="jvp.json",
            )
            self.view._run_job(job)
            return read_task_objective_vectors(
                job,
                self.data_space,
                state_fingerprint=[fp for fp, _ in self.task_fingerprints],
            )

        return self._memo("jvp", _digest(taps.values), compute)

    def vjp(self, r: Any) -> ExtensionVector:
        """Return ``Re(B^H r)`` on taps (extension ``vjp``, memoized)."""

        dual = self._data_vector(r)

        def compute() -> ExtensionVector:
            directory = self._ops_dir()
            stem = directory / "dual.json"
            for task, path in task_inputs(stem, len(self.frequencies)):
                dual.write_objective_vector(
                    path,
                    state_fingerprint=self.task_fingerprints[task - 1][0],
                    term_layout=self.data_space.term_layouts(
                        frequency=self.frequencies[task - 1]
                    ),
                    **self.objective_states[task - 1].vector_options(),
                )
            job = self._action_job(
                "vjp",
                extension={
                    "fields": self.extension_space.fields_fs(
                        legacy_lags=self.problem._uses_legacy_lags()
                    ),
                    "covector": "vjp.h5",
                },
                objective_vector=stem,
            )
            self.view._run_job(job)
            return self._tap_result(job)

        return self._memo("vjp", _digest(dual.values), compute)

    def apply_tap_normal(self, t: Any) -> ExtensionVector:
        """Return ``Re(B^H W B) t`` (extension ``normal``, memoized)."""

        taps = self._tap_vector(t)

        def compute() -> ExtensionVector:
            directory = self._ops_dir()
            job = self._action_job(
                "normal",
                extension={
                    "fields": self.extension_space.fields_fs(
                        legacy_lags=self.problem._uses_legacy_lags()
                    ),
                    "direction": self._tap_stem(taps, directory),
                    "covector": "normal.h5",
                },
            )
            self.view._run_job(job)
            return self._tap_result(job)

        return self._memo("normal", _digest(taps.values), compute)

    def apply_reduced_normal(self, dv: Any) -> ControlVector:
        """Return the reduced GN Schur action on ``dv`` (memoized per direction)."""

        if self.shared_frequency_fit:
            raise NotImplementedError(
                "Shared-frequency Schur actions are not yet available; "
                "the shared fit currently supports L2 values and gradients"
            )
        direction = self._control_vector(dv)

        def compute() -> ControlVector:
            directory = self._ops_dir()
            job = self._solve(
                **self._direction_input(direction, directory),
                covector="reduced_normal.h5",
                reduced_normal=dict(self.extension.reduced_normal or {}),
            )
            for task in range(1, job.n_tasks + 1):
                report = ExtensionSolveReport.load(job.extension_report_file(task))
                response = report.reduced_normal
                if not report.converged or response is None or not response.converged:
                    raise RuntimeError(
                        f"reduced normal action of task {task} "
                        f"({self.frequencies[task - 1]} Hz) did not converge"
                    )
            if self._solution_job is None:
                self._remember_fit(job)
            return self._model_result(job)

        return self._memo("reduced_normal", _digest(direction.values), compute)


# ---------------------------------------------------------------------------
# extended problem
# ---------------------------------------------------------------------------


class ExtendedProblem:
    """An :class:`ImagingProblem` view with an auxiliary model extension.

    Built by :meth:`ImagingProblem.extend`; shares the problem's state,
    cache, backend and simulation and satisfies the objective protocol of
    :class:`~frequensolve.imaging.workflows.FWI` (``restrict``, ``linearize``,
    ``value``, ``gradient``, ``normal``, ``state``, ``space``, ``vector``).
    """

    def __init__(
        self,
        problem: "ImagingProblem",
        extension: Extension,
        *,
        _cache: Optional[Dict[str, ExtensionLinearization]] = None,
        _damping_store: Optional[DampingStore] = None,
    ) -> None:
        if not isinstance(extension, Extension):
            raise TypeError("extension must be an Extension")
        self._problem = problem
        # The authored extension keeps its bare lengths for check_units; the
        # bound one reads them in the simulation's default length.
        self._authored_extension = extension
        self.extension = extension.with_default_length(
            simulation_default_units(problem.simulation, "length")
        )
        self._assumed_units = _assumed_inputs(
            *(
                (f"extension.fields[{i}].half_offsets", "length", f.half_offsets)
                for i, f in enumerate(extension.fields)
                if isinstance(f, HalfOffsets) and f.units is None
            ),
            *(
                (f"extension.{name}", dimension, value)
                for name, dimension, value in extension._bare_lengths()
            ),
        )
        self._damping_store = (
            DampingStore(Path(problem.workdir) / "extension")
            if _damping_store is None
            else _damping_store
        )
        self._extension_space: Optional[ExtensionSpace] = None
        self._cache: Dict[str, ExtensionLinearization] = (
            {} if _cache is None else _cache
        )
        self._legacy_lags: Optional[bool] = None
        report = self.capabilities()
        if report["errors"]:
            raise ValueError(
                "extended imaging problem is not supported by Sauce: "
                + "; ".join(report["errors"])
            )

    # -- identity -------------------------------------------------------------

    @property
    def problem(self) -> "ImagingProblem":
        """Return the underlying problem view."""

        return self._problem

    @property
    def name(self) -> str:
        return self._problem.name

    @property
    def simulation(self) -> Any:
        return self._problem.simulation

    @property
    def site(self) -> Any:
        return self._problem.site

    @property
    def backend(self) -> Any:
        return self._problem.backend

    @property
    def workdir(self) -> Path:
        return self._problem.workdir

    @property
    def cache(self) -> Any:
        return self._problem.cache

    @property
    def misfit(self) -> Any:
        return self._problem.misfit

    @property
    def smoothing(self) -> None:
        """Extension actions carry no Sauce smoothing; always ``None``."""

        return None

    @property
    def min_support(self) -> Optional[float]:
        return self._problem.min_support

    @property
    def weights(self) -> Optional[Tuple[float, ...]]:
        return self._problem.weights

    @property
    def frequencies(self) -> List[Any]:
        return self._problem.frequencies

    @property
    def observed_data(self) -> Any:
        return self._problem.observed_data

    @property
    def observed_groups(self) -> List[Any]:
        return self._problem.observed_groups

    @property
    def full_space(self) -> Any:
        return self._problem.full_space

    @property
    def space(self) -> ControlSpace:
        """Return the active control space (material blocks, adopted support)."""

        return self._problem.space

    @property
    def data_space(self) -> DataSpace:
        return self._problem.data_space

    @property
    def extension_space(self) -> ExtensionSpace:
        """Return the tap space (fields resolved on the full control space)."""

        # Registry discovery replaces provisional mesh blocks with their actual
        # constrained bases. Never retain the placeholder one-DOF tap layout.
        if (
            self._extension_space is None
            or self._extension_space.space is not self._problem.full_space
        ):
            self._extension_space = ExtensionSpace(
                self._problem.full_space, self.extension
            )
        return self._extension_space

    @property
    def state(self) -> Optional[ControlState]:
        return self._problem.state

    @state.setter
    def state(self, value: ControlState) -> None:
        self._problem.state = value

    def identity(self) -> Dict[str, Any]:
        """Return the state-independent identity (problem view plus extension)."""

        return {
            **self._problem.identity(),
            "extension": self.extension.to_fs(),
            "frequency_coupling": self.extension.frequency_coupling,
        }

    def __repr__(self) -> str:
        return (
            f"ExtendedProblem(name={self.name!r}, blocks={list(self.space.blocks)}, "
            f"fields={list(self.extension.controls)}, frequencies={self.frequencies})"
        )

    # -- views ----------------------------------------------------------------

    def restrict(self, *args: Any, **kwargs: Any) -> "ExtendedProblem":
        """Return a stage view (see :meth:`ImagingProblem.restrict`) with the extension."""

        return ExtendedProblem(
            self._problem.restrict(*args, **kwargs),
            self._authored_extension,
            _cache=self._cache,
            _damping_store=self._damping_store,
        )

    def check_units(self) -> Any:
        """Find inputs of this problem given as bare numbers, the extension's included."""

        from .problem import _check_authored

        return _check_authored(
            (
                ("extension", self._authored_extension),
                *self._problem._authored_inputs(),
            ),
            self.simulation,
        )

    # -- damping ----------------------------------------------------------------

    def _stage_key(self) -> str:
        """Identity of the inner normal: data, frequencies, weights and taps."""

        identity = {
            key: value
            for key, value in self._problem.identity().items()
            if key not in OUTER_IDENTITY
        }
        extension = self.extension
        return fingerprint(
            **identity,
            fields=extension.fields_fs(),
            field_scales=extension.field_scales,
            frequency_coupling=extension.frequency_coupling,
            relative_damping=extension.relative_damping,
            rule="extension_lanczos_largest",
        )

    def _damping_record(self, state: Optional[ControlState]) -> Any:
        """Return this stage's frozen auto record (``None`` before its first solve)."""

        if self.extension.damping != AUTO:
            return None
        return self._damping_store.lookup(self._stage_key(), state)

    @property
    def inner_damping(self) -> Optional[Dict[str, Any]]:
        """Return the inner fit's damping weight ``lambda`` and how it was obtained.

        ``{"lambda", "source": "explicit"}`` for a number. For ``damping="auto"``:
        ``lambda`` (one value, or one per frequency for independent fits),
        ``relative_damping``, ``normal_scale`` (Sauce's Lanczos estimate of the
        largest eigenvalue of the inner normal), the estimate's
        ``normal_actions`` and ``source`` ``"estimated"``, ``"stored"`` (reused
        from ``<workdir>/extension/damping.json``) or ``"checkpoint"``; ``None``
        until the stage's first solve.
        """

        if self.extension.damping != AUTO:
            return {"lambda": self.extension.damping, "source": "explicit"}
        record = self._damping_store.frozen.get(self._stage_key())
        return None if record is None else dict(record)

    def _checkpoint_record(self) -> Dict[str, Any]:
        """Return the stage's frozen damping, recorded in FWI checkpoints."""

        return checkpoint_record(
            "extension",
            self.extension.damping,
            self.extension.relative_damping,
            self._damping_store.frozen.get(self._stage_key()),
        )

    def _restore_checkpoint_record(self, recorded: Any) -> None:
        """Reuse the checkpoint's frozen damping instead of estimating it again."""

        record = restore_record("extension", self.extension.relative_damping, recorded)
        if record is not None:
            self._damping_store.pin(self._stage_key(), record)
            self._cache.clear()

    def with_misfit(self, misfit: Any = None, *, loss: Any = None) -> "ExtendedProblem":
        return self.restrict(misfit=misfit, loss=loss)

    # -- states and vectors ---------------------------------------------------

    def vector(self, state: Optional[ControlState] = None) -> ControlVector:
        return self._problem.vector(state)

    def state_from(self, vector: Any) -> ControlState:
        return self._problem.state_from(vector)

    def is_authored(self, state: Optional[ControlState] = None) -> bool:
        return self._problem.is_authored(state)

    def _uses_legacy_lags(self) -> bool:
        """Whether the solver predates symmetric ``half_lags`` requests.

        Temporary (2026-12): FS_v0.9.0 and older read full-delay ``lags``; the
        request then carries ``2 * tau`` (see :meth:`HalfLags.to_fs`). Remove
        once those solvers are retired.
        """

        if self._legacy_lags is None:
            self._legacy_lags = not self._problem._solver_supports(EXTENSION_HALF_LAGS)
        return self._legacy_lags

    # -- capabilities ---------------------------------------------------------

    def capabilities(self) -> Dict[str, Any]:
        """Statically validate the extension against Sauce's restrictions.

        Real and complex physical frequencies are accepted.
        Errors: non-waveform comparisons,
        losses other than L2/Huber/Student-t, source/geometry/reflectivity
        blocks in the active space, reflectivity anywhere in the registry,
        and fields that do not borrow a material block. Relaxed assembly is an
        accepted approximation. Warnings: gradient smoothing (not carried by
        extension jobs) and frozen non-material blocks.
        """

        problem = self._problem
        errors: List[str] = []
        warnings: List[str] = []
        base = problem.capabilities()
        errors.extend(base["errors"])
        warnings.extend(base["warnings"])

        comparisons = set(base["comparisons"])
        if comparisons - {"waveform"}:
            errors.append(
                "the extension requires waveform comparisons "
                f"(misfit uses {sorted(comparisons)})"
            )
        losses = {
            Loss.from_value(term.loss).kind
            for term in problem.misfit.objective_terms(
                [group.name for group in problem.observed_groups]
            )
        }
        if losses - REDUCED_LOSSES:
            errors.append(
                "reduced background actions require L2, Huber or Student-t losses "
                f"(misfit uses {sorted(losses)})"
            )
        if self.extension.frequency_coupling == "shared" and (
            len(problem.frequencies) > 1
            or np.any(_weights(problem, len(problem.frequencies)) != 1.0)
        ):
            if losses - {"l2"}:
                errors.append(
                    "shared-frequency extension fits currently require L2 losses"
                )
            if self.extension.reduced_normal is not None:
                errors.append(
                    "shared-frequency reduced-Schur actions are not yet supported"
                )
        active = list(problem.space.resolved_blocks)
        bad = [b.name for b in active if b.kind not in MATERIAL_KINDS]
        if bad:
            errors.append(
                "the extension requires material control blocks; active space has "
                + ", ".join(bad)
            )
        full = list(problem.full_space.resolved_blocks)
        if any(b.kind == "reflectivity" for b in full):
            errors.append("extension and reflectivity are mutually exclusive")
        frozen = [
            b.name
            for b in full
            if b.kind not in MATERIAL_KINDS and b.kind != "reflectivity"
        ]
        if frozen and not bad:
            warnings.append(
                "non-material blocks stay frozen under the extension: "
                + ", ".join(frozen)
            )
        try:
            space = self.extension_space
        except ValueError as exc:
            errors.append(str(exc))
            space = None
        if problem.smoothing is not None:
            warnings.append("gradient smoothing is not applied by extension jobs")
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "blocks": list(problem.space.blocks),
            "fields": list(self.extension.controls),
            "taps": None if space is None else space.size,
            "comparisons": sorted(comparisons),
            "losses": sorted(losses),
            "frequencies": problem.frequencies,
        }

    # -- linearization --------------------------------------------------------

    def _fingerprint(self, state: Optional[ControlState]) -> str:
        return fingerprint(
            **self.identity(), state=None if state is None else state.values
        )

    def _linearize_job(
        self, control_state: Optional[Path], *, discover: bool = False
    ) -> FWIOperatorJob:
        problem = self._problem
        shared = problem._shared
        job = FWIOperatorJob(
            shared.backend.job_name("xlinearize"),
            shared.simulation,
            list(problem.frequencies),
            action="linearize",
            active=list(problem.space.blocks),
            state="state.json",
            objective="report.json",
            control_state=control_state,
            state_output="baseline.h5" if discover else None,
            # Frequency-dependent catalog identities are required by model tangents.
            manifest="registry.json",
            min_support=problem.min_support,
            misfit=problem._misfit_payload,
            extension={
                "fields": self.extension_space.fields_fs(
                    legacy_lags=self._uses_legacy_lags()
                ),
                "manifest": "extension.json",
                "covector": "residual.h5",
                "stack_weights": _weights(self, len(problem.frequencies)).tolist(),
            },
        )
        # The request carries the bound lengths; report the authored bare ones.
        job._assumed_units = (*job._assumed_units, *self._assumed_units)
        return job

    def _linearize_state(self, state: Optional[ControlState]) -> ExtensionLinearization:
        problem = self._problem
        shared = problem._shared
        key = self._fingerprint(state)
        cached = self._cache.get(key)
        if cached is not None:
            shared.cache.get(key)
            problem._adopt_masks(cached.support_masks)
            if problem.space.equivalent(cached.space):
                return cached
        discover = shared.baseline is None
        if discover and not problem._is_authored(state):
            # A non-authored point needs the complete registry baseline for
            # its ``controls.state``; discover it at the authored point first.
            problem._discover_registry()
            discover = False
            if state is None:
                state = shared.state
                key = self._fingerprint(state)
                cached = self._cache.get(key)
                if cached is not None:
                    problem._adopt_masks(cached.support_masks)
                    if problem.space.equivalent(cached.space):
                        return cached
        problem._sync_simulation(state)
        stage, control_state = problem._stage_state(key, state)
        job = self._linearize_job(control_state, discover=discover)
        problem._run_job(job)
        if discover:
            # The job ran at Sauce's own baseline: adopt it (see
            # ImagingProblem.linearize) and key the state by the adopted point.
            shared.adopt_baseline(read_state_output(job), read_manifest(job))
            state = shared.authored
            key = self._fingerprint(state)
        assert state is not None

        masks = problem._read_masks(job, problem.space)
        if masks is None:
            masks = problem._fallback_masks(problem.space)
        problem._adopt_masks(masks)
        space = problem.space

        reports = read_report(job)
        manifest_stem = job.extension_manifest_file()
        manifests: List[ExtensionManifest] = []
        for task in range(1, len(reports) + 1):
            path = _task_file(manifest_stem, task)
            if len(reports) == 1 and not path.is_file():
                path = manifest_stem  # single-task jobs may keep the exact name
            if not path.is_file():
                raise FileNotFoundError(
                    f"task {task} extension manifest is missing: {path}"
                )
            manifest = ExtensionManifest.load(path)
            manifest.check(self.extension_space, path)
            manifests.append(manifest)
        covector = ExtensionVector.from_file(
            _packed_covector(job, manifests), self.extension_space
        )
        assert shared.manifest is not None
        state_fp = next(
            (r.state_fingerprint for r in reports if r.state_fingerprint), None
        )
        if state_fp is None:
            state_fp = manifests[0].baseline
        entry = LinearizationEntry(
            fingerprint=key,
            job=job,
            directory=stage,
            state_fingerprint=state_fp,
            control_registry_fingerprint=shared.manifest.fingerprint,
            extra={
                "active": list(space.blocks),
                "frequencies": list(job.f_list),
                "extension": self.extension_space.descriptor(),
            },
        )
        linearization = ExtensionLinearization(
            self,
            space=space,
            state=state,
            entry=entry,
            reports=reports,
            manifests=manifests,
            covector=covector,
            support_masks=masks,
        )
        evicted = shared.cache.put(entry)
        shared.forget(evicted)
        for old in evicted:
            self._cache.pop(old.fingerprint, None)
        self._cache[key] = linearization
        return linearization

    def linearize(
        self, v: Any = None, *, gradient: bool = False
    ) -> ExtensionLinearization:
        """Save (or reuse) the extension state at ``v``.

        Args:
            v: Point on the active space, a full state, or ``None``.
            gradient: Also run the inner solve with ``model_gradient`` so
                ``.value`` and ``.gradient`` are available without a further
                job (what :class:`~frequensolve.imaging.workflows.FWI` asks).
        """

        linearization = self._linearize_state(self._problem._linearization_point(v))
        if gradient:
            linearization._ensure_solved(gradient=True)
        return linearization

    # -- actions --------------------------------------------------------------

    def solve_all(
        self, v: Any = None
    ) -> List[Tuple[ExtensionVector, ExtensionSolveReport]]:
        """Return ``(taps, report)`` of the inner solve per frequency task.

        One ``solve`` job carries every frequency of the view; Sauce solves
        one common tap vector by default. Each frequency has its own report
        and references the same read-only taps. Use ``taps.copy()`` to edit.
        Explicit ``frequency_coupling="independent"`` fits each task separately.
        """

        return self.linearize(v).solutions

    def solve(self, v: Any = None) -> Tuple[ExtensionVector, ExtensionSolveReport]:
        """Return the common taps and band report, or a single-frequency fit.

        Shared multi-frequency taps are read-only. Use ``taps.copy()`` to edit.
        Independent multi-frequency fits have no single answer: use
        :meth:`solve_all` or restrict the view to one frequency.
        """

        if (
            self.extension.frequency_coupling == "independent"
            and len(self.frequencies) != 1
        ):
            raise ValueError(
                f"solve() needs a single-frequency view ({len(self.frequencies)} tasks); "
                "use solve_all() or restrict(frequencies=[...])"
            )
        linearization = self.linearize(v)
        report = linearization.solve_reports[0]
        if self.extension.frequency_coupling == "shared":
            report = dataclasses.replace(
                report,
                reduced_objective=linearization.value,
                data_objective=linearization.report.get("data_objective"),
            )
        return linearization._fitted_taps(1), report

    def value(self, v: Any = None) -> float:
        """Return the reduced objective at ``v``."""

        return self.linearize(v).value

    def gradient(self, v: Any = None) -> ControlVector:
        """Return the reduced background gradient at ``v``."""

        return self.linearize(v).gradient

    def normal(self, v: Any = None) -> ReducedNormal:
        """Return the reduced Gauss-Newton Schur operator at ``v``."""

        return self.linearize(v).normal

    def jacobian(self, v: Any = None) -> ExtensionJacobian:
        """Return the tap-space Jacobian at ``v``."""

        return self.linearize(v).jacobian

    # -- diagnostics ----------------------------------------------------------

    def dry_run(self, v: Any = None) -> Dict[str, Any]:
        """Describe the extension linearize job at ``v`` without submitting it."""

        problem = self._problem
        shared = problem._shared
        state = (
            None
            if (v is None and shared.state is None)
            else problem._state_at(v, discover=False)
        )
        key = self._fingerprint(state)
        _stage, control_state = problem._stage_state(key, state)
        discover = shared.baseline is None
        payload = self.backend.dry_run(
            self._linearize_job(
                control_state, discover=discover and problem._is_authored(state)
            )
        )
        payload["fingerprint"] = key
        payload["registry_discovery"] = discover and not problem._is_authored(state)
        payload["extension"] = self.extension.to_fs(self.extension_space.control_ids)
        payload["taps"] = self.extension_space.size
        return payload

    def clear_cache(self) -> None:
        self._cache.clear()
        self._problem.clear_cache()

    def check(
        self,
        v: Any = None,
        *,
        seed: int = 0,
        steps: Sequence[float] = (1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3),
        tolerance: Optional[float] = None,
        taylor: bool = True,
    ) -> Dict[str, Any]:
        """Run adjoint, normal and reduced-normal symmetry tests at ``v``.

        Returns ``adjoint`` (``<B t, r>_Re`` versus ``<t, B^H r>``), ``normal``
        (``tap_normal @ t`` versus ``B^H W B t``), ``reduced_normal``
        (symmetry ``<H a, b>`` versus ``<a, H b>``), optionally ``taylor``
        on ``value`` / ``gradient``, ``passed`` and the ``tolerance`` used.
        ``tolerance`` (relative) defaults to :func:`~frequensolve.imaging.operators.adjoint_test_tolerance`
        of the simulation's solver.
        """

        if tolerance is None:
            tolerance = adjoint_test_tolerance(self._problem.simulation)
        lin = self.linearize(v, gradient=taylor)
        B = lin.jacobian
        t = lin.extension_space.random(seed)
        r = lin.data_space.random(seed + 1)
        adjoint = real_adjoint_test(
            lambda p: np.asarray(B @ p),
            lambda y: np.asarray(B.H @ y),
            t.values,
            r.values,
            relative_tolerance=tolerance,
        )
        n_t = np.asarray(lin.tap_normal @ t)
        bhb_t = np.asarray(B.H @ lin.weight_data(B @ t))
        scale = max(float(np.linalg.norm(bhb_t)), float(np.finfo(np.float64).tiny))
        normal_error = float(np.linalg.norm(n_t - bhb_t) / scale)
        normal = {"relative_error": normal_error, "passed": normal_error <= tolerance}
        a = lin.space.random(seed + 2)
        b = lin.space.random(seed + 3)
        H = lin.normal
        left = float(np.dot(np.asarray(H @ a), b.values))
        right = float(np.dot(a.values, np.asarray(H @ b)))
        denominator = max(abs(left), abs(right), float(np.finfo(np.float64).tiny))
        symmetry_error = abs(left - right) / denominator
        reduced = {
            "relative_error": symmetry_error,
            "passed": symmetry_error <= max(tolerance, 1.0e-6),
        }
        report: Dict[str, Any] = {
            "fingerprint": lin.fingerprint,
            "tolerance": tolerance,
            "adjoint": adjoint,
            "normal": normal,
            "reduced_normal": reduced,
        }
        passed = bool(adjoint["passed"] and normal["passed"] and reduced["passed"])
        if taylor:
            base = lin.state
            space = lin.space

            def objective(m: np.ndarray) -> float:
                state = self._problem._state_at(ControlVector(m, space), base=base)
                return self._linearize_state(state).value

            def gradient(m: np.ndarray) -> np.ndarray:
                state = self._problem._state_at(ControlVector(m, space), base=base)
                return self._linearize_state(state).gradient.values

            report["taylor"] = gradient_taylor_test(
                objective, gradient, lin.point.values, a.values, steps=steps
            )
            passed = passed and bool(report["taylor"]["passed"])
        report["passed"] = passed
        return report
