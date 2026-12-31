"""Mesh manager and mesh adaptivity configuration objects."""

import copy
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from shutil import copy2
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union

from frequensolve.units import (
    UnitInputs,
    _as_unit_defaults,
    _is_unitless,
    _known,
    _reading_solver_input,
    _scalar_in_units,
    _with_units,
    contract_quantity,
    contract_value,
    is_quantity,
    value_and_units_to_fs,
)
from frequensolve.util.mixins import (
    ExportContext,
    ExtraFieldsMixin,
    fs_serialize,
    merge_extra,
)

from ._root_patch import RootPatchDescriptor
from .mesh_generators import BaseMeshGenerator

__all__ = [
    "MeshParallelism",
    "DistanceGrading",
    "SurfaceGrading",
    "MeshAdaptor",
    "MeshManager",
]


@dataclass
class MeshParallelism:
    """Parallel mesh distribution settings.

    Args:
        distribute: Whether the solver should distribute mesh parts across MPI
            ranks.
        ranks_per_part: Optional number of MPI ranks assigned to each mesh
            partition.
        partitioner: Optional solver partitioner name.
    """

    distribute: Optional[bool] = True
    ranks_per_part: Optional[int] = None
    partitioner: Optional[str] = None

    def to_fs(self, ctx=None) -> Dict:
        """Serialize mesh parallelism settings.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible parallelism payload.
        """

        return {
            "distribute": self.distribute,
            **({"ranks_per_part": self.ranks_per_part} if self.ranks_per_part else {}),
            **({"partitioner": self.partitioner} if self.partitioner else {}),
        }

    @classmethod
    def from_fs(cls, data: Dict) -> "MeshParallelism":
        """Deserialize mesh parallelism settings.

        Args:
            data: Serialized parallelism mapping.

        Returns:
            ``MeshParallelism`` instance.
        """

        return cls(
            distribute=data["distribute"],
            ranks_per_part=data.get("ranks_per_part"),
            partitioner=data.get("partitioner"),
        )


_GRADE_MODES = {"none", "inside", "outside", "band", "abs_band"}
GradingValue = Union[float, Mapping[str, float]]
_HP_AXIS_KEYS = {"order_x", "order_y", "order_z"}


def _pop_alias(
    payload: Dict[str, Any],
    primary: str,
    alias: str,
    default: Any = None,
) -> Any:
    if primary in payload:
        return payload.pop(primary)
    return payload.pop(alias, default)


def _resolve_elems_per_wave(
    elems_per_wave: Any = None,
    *,
    epw: Any = None,
    min_epw: Any = None,
) -> Any:
    values = [
        (name, value)
        for name, value in (
            ("elems_per_wave", elems_per_wave),
            ("epw", epw),
            ("min_epw", min_epw),
        )
        if value is not None
    ]
    if not values:
        raise TypeError("elems_per_wave is required")
    if len(values) > 1:
        names = ", ".join(name for name, _ in values)
        raise ValueError(f"Specify only one of {names}")
    return values[0][1]


def _pop_elems_per_wave(payload: Dict[str, Any]) -> Any:
    return _resolve_elems_per_wave(
        payload.pop("elems_per_wave", None),
        epw=payload.pop("epw", None),
        min_epw=payload.pop("min_epw", None),
    )


def _serialize_adapt_value(value: Any, ctx=None) -> Any:
    if type(value).__module__.startswith("sympy."):
        from frequensolve.model.property import PropertyExpression

        return PropertyExpression.from_value(value, default_symbol="var").to_fs(ctx)
    if isinstance(value, Mapping):
        return {key: _serialize_adapt_value(item, ctx) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_adapt_value(item, ctx) for item in value]
    return fs_serialize(value, ctx)


def _serialize_adapt_extra(extra: Mapping[str, Any], ctx=None) -> Dict[str, Any]:
    payload = {}
    for key, value in extra.items():
        if key == "hp":
            payload[key] = _serialize_hp_payload(value, ctx)
        else:
            value = _adapt_lengths(key, _guided_lower_bound(key, value))
            payload[key] = _serialize_adapt_value(value, ctx)
    return payload


# Element-size bounds Sauce reads under Mesh/adapt with read_length_arg, which
# accepts {value, units}; a bare number there would be read in km.
_ADAPT_LENGTH_KEYS = ("hmin", "hmax")
_GEOMETRY_ERROR_LENGTH_KEYS = ("absolute_tolerance",)


def _adapt_length_inputs(extra: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Yield ``(path, value)`` for the lengths among :meth:`set_adapt` extras."""

    for key in _ADAPT_LENGTH_KEYS:
        if extra.get(key) is not None:
            yield f"extra[{key!r}]", extra[key]
    block = extra.get("geometry_error")
    if isinstance(block, Mapping):
        for key in _GEOMETRY_ERROR_LENGTH_KEYS:
            if block.get(key) is not None:
                yield f"extra['geometry_error'][{key!r}]", block[key]


def _adapt_lengths(key: str, value: Any) -> Any:
    """Return an adapt extra with its lengths written with their units."""

    if key in _ADAPT_LENGTH_KEYS and value is not None:
        return _with_units(value, "length")
    if key == "geometry_error" and isinstance(value, Mapping):
        value = dict(value)
        for name in _GEOMETRY_ERROR_LENGTH_KEYS:
            if value.get(name) is not None:
                value[name] = _with_units(value[name], "length")
    return value


# Guided-wave sizing blocks Sauce reads under Mesh/adapt/<name>: the keys of
# each block and of its normal/tangential grading sub-blocks.
_GUIDED_WAVE_ADAPT = {
    "scholte": {"enabled", "lower_bound", "normal", "tangential"},
    "gravity_surface": {"enabled", "normal", "tangential"},
    "krauklis": {"normal", "tangential"},
    "stoneley": {"normal", "tangential"},
}
_GUIDED_NORMAL_KEYS = {"h0", "thickness", "grading", "factor"}
_GUIDED_TANGENTIAL_KEYS = {"thickness", "grading", "factor"}


def _guided_wave_adapt(name: str, value: Any) -> Dict[str, Any]:
    """Return the ``Mesh/adapt/<name>`` block for a guided-wave option.

    ``True``/``False`` switch Scholte and gravity-surface sizing on or off; a
    mapping is checked against the keys Sauce reads and passed through.
    """

    allowed = _GUIDED_WAVE_ADAPT[name]
    if isinstance(value, bool):
        if "enabled" not in allowed:
            raise TypeError(
                f"set_adapt {name} takes a mapping of normal/tangential gradings; "
                f"{name} sizing is always on where it applies"
            )
        return {"enabled": bool(value)}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"set_adapt {name} must be "
            + ("a bool or " if "enabled" in allowed else "")
            + f"a mapping, got {type(value).__name__}"
        )
    block = copy.deepcopy(dict(value))
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown set_adapt {name} keys {unknown}; accepted: {sorted(allowed)}"
        )
    for part, keys in (
        (
            "normal",
            (
                _GUIDED_NORMAL_KEYS
                if name == "scholte"
                else _GUIDED_NORMAL_KEYS - {"factor"}
            ),
        ),
        ("tangential", _GUIDED_TANGENTIAL_KEYS),
    ):
        if part not in block:
            continue
        if not isinstance(block[part], Mapping):
            raise TypeError(f"set_adapt {name}['{part}'] must be a mapping")
        unknown = sorted(set(block[part]) - keys)
        if unknown:
            raise ValueError(
                f"Unknown set_adapt {name}['{part}'] keys {unknown}; "
                f"accepted: {sorted(keys)}"
            )
    if "enabled" in block and not isinstance(block["enabled"], bool):
        raise TypeError(f"set_adapt {name}['enabled'] must be a bool")
    if is_quantity(block.get("lower_bound")):
        # Sauce reads {value, units}; a bare number takes the default velocity
        # when the simulation is exported.
        _scalar_in_units(block["lower_bound"], "km/s", f"set_adapt {name} lower_bound")
        block["lower_bound"] = value_and_units_to_fs(block["lower_bound"])
    return block


def _guided_lower_bound(key: str, value: Any) -> Any:
    """Return a guided-wave block with its ``lower_bound`` speed given units."""

    if (
        key in _GUIDED_WAVE_ADAPT
        and isinstance(value, Mapping)
        and value.get("lower_bound") is not None
    ):
        value = dict(value)
        value["lower_bound"] = _with_units(value["lower_bound"], "velocity")
    return value


def _with_guided_wave_adapt(extra: Mapping[str, Any], **options: Any) -> Dict[str, Any]:
    """Return ``extra`` with the named guided-wave blocks of :meth:`set_adapt`."""

    merged = dict(extra)
    for name, value in options.items():
        if value is None:
            continue
        if name in merged:
            raise ValueError(f"Specify set_adapt {name} once")
        merged[name] = _guided_wave_adapt(name, value)
    return merged


def _serialize_hp_payload(value: Any, ctx=None) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"hp adaptivity settings must be a mapping, got {type(value).__name__}"
        )
    payload = copy.deepcopy(dict(value))
    if "order" in payload and "p_order" in payload:
        raise ValueError("Specify only one of hp.order or hp.p_order")
    if "p_order" in payload:
        warnings.warn(
            "hp.p_order is deprecated; use hp.order instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        payload["order"] = payload.pop("p_order")

    out = {}
    for key, item in payload.items():
        if key == "order":
            out[key] = _serialize_hp_policy(item, ctx)
        elif key == "overrides":
            out[key] = _serialize_hp_overrides(item, ctx)
        elif key in _HP_AXIS_KEYS:
            out[key] = _serialize_hp_axis_policy(item, ctx)
        else:
            out[key] = _serialize_adapt_value(item, ctx)
    return out


def _serialize_hp_overrides(value: Any, ctx=None) -> List[Dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(
            f"hp.overrides must be a list of mappings, got {type(value).__name__}"
        )

    out = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(
                "hp.overrides entries must be mappings, "
                f"got {type(item).__name__} at index {index}"
            )
        override = copy.deepcopy(dict(item))
        classifier = override.pop("classifier", None)
        if classifier != "physics":
            raise ValueError(
                "Only hp.overrides classifier 'physics' is supported "
                f"(got {classifier!r} at index {index})"
            )
        if "value" not in override:
            raise ValueError(f"hp.overrides[{index}] requires value")
        if "order" not in override:
            raise ValueError(f"hp.overrides[{index}] requires order")

        payload = {
            "classifier": "physics",
            "value": _serialize_adapt_value(override.pop("value"), ctx),
            "order": _serialize_hp_policy(override.pop("order"), ctx),
        }
        for key, extra_value in override.items():
            payload[key] = _serialize_adapt_value(extra_value, ctx)
        out.append(payload)
    return out


def _serialize_hp_axis_policy(value: Any, ctx=None) -> Any:
    if not isinstance(value, Mapping):
        return _serialize_hp_policy(value, ctx)
    out = {}
    for key, item in value.items():
        out[key] = (
            _serialize_hp_policy(item, ctx)
            if key == "policy"
            else _serialize_adapt_value(item, ctx)
        )
    return out


def _serialize_hp_policy(value: Any, ctx=None) -> Any:
    return _unwrap_hp_policy_literals(_serialize_adapt_value(value, ctx))


def _unwrap_hp_policy_literals(value: Any) -> Any:
    if isinstance(value, Mapping) and value.get("op") == "case":
        payload = copy.deepcopy(dict(value))
        payload["branches"] = [
            {
                **copy.deepcopy(dict(branch)),
                "then": _unwrap_hp_policy_literal(branch["then"]),
            }
            for branch in payload.get("branches", [])
        ]
        if "else" in payload:
            payload["else"] = _unwrap_hp_policy_literal(payload["else"])
        return payload
    return _unwrap_hp_policy_literal(value)


def _unwrap_hp_policy_literal(value: Any) -> Any:
    if isinstance(value, Mapping) and set(value) == {"value"}:
        return value["value"]
    return value


def _normalize_grade_mode(mode: str) -> str:
    mode = str(mode).strip().lower()
    if mode not in _GRADE_MODES:
        choices = ", ".join(sorted(_GRADE_MODES))
        raise ValueError(
            f"Unknown surface grading mode '{mode}'. Expected one of: {choices}"
        )
    return mode


def _validate_grading_power(power: GradingValue) -> GradingValue:
    if isinstance(power, Mapping):
        out = {}
        for axis, value in power.items():
            value = float(value)
            if value <= 0.0:
                raise ValueError("Grading power must be positive")
            out[str(axis)] = value
        return out

    power = float(power)
    if power <= 0.0:
        raise ValueError("Grading power must be positive")
    return power


def _normalize_optional_grading_value(
    value: Optional[GradingValue],
) -> Optional[GradingValue]:
    if isinstance(value, Mapping):
        return {str(axis): float(axis_value) for axis, axis_value in value.items()}
    return value


def _is_default_grading_power(power: GradingValue) -> bool:
    if isinstance(power, Mapping):
        return all(float(value) == 1.0 for value in power.values())
    return float(power) == 1.0


# The solver reads the strongest factor from these keys in this order, so a
# later key overrides an earlier one; the weakest factor comes from the second
# group. It clamps every factor to at least one and only grades the mesh when
# one of them exceeds one (grading_fields_m).
_GRADING_FACTOR_MAX_KEYS = ("mult", "factor", "mult_max", "factor_max")
_GRADING_FACTOR_MIN_KEYS = ("mult_min", "factor_min")


def _grading_factor_values(value: Any) -> Optional[List[float]]:
    """Return a scalar or axis-keyed factor's values, or ``None`` if unreadable."""

    if isinstance(value, Mapping):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    try:
        return [float(item) for item in items]
    except (TypeError, ValueError):
        return None


def _grading_refines(factors: Mapping[str, Any]) -> bool:
    """Return whether the solver would refine with these grading factors.

    Factors the SDK cannot read as numbers count as refining, so only gradings
    that are certainly inactive are reported.
    """

    for keys in (_GRADING_FACTOR_MAX_KEYS, _GRADING_FACTOR_MIN_KEYS):
        value = None
        for key in keys:
            if factors.get(key) is not None:
                value = factors[key]
        if value is None:
            continue
        values = _grading_factor_values(value)
        if values is None or any(item > 1.0 for item in values):
            return True
    return False


def _grading_factor_fields(
    extra: Mapping[str, Any], **typed: Optional[GradingValue]
) -> Dict[str, Any]:
    factors = dict(extra)
    factors.update({key: value for key, value in typed.items() if value is not None})
    return factors


def _grading_keywords(cls: type, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Pass a grading class's own fields through; route other keywords to extra."""

    names = {item.name for item in fields(cls)}
    typed = {key: value for key, value in kwargs.items() if key in names}
    extra = dict(typed.pop("extra", None) or {})
    extra.update({key: value for key, value in kwargs.items() if key not in names})
    return {**typed, "extra": extra}


def _length_magnitude(value: Any) -> Optional[float]:
    """Return a length's magnitude in its own units, or ``None`` if unreadable."""

    if is_quantity(value):
        value = value.magnitude
    elif isinstance(value, Mapping):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class DistanceGrading(UnitInputs, ExtraFieldsMixin):
    """Distance-based source/receiver mesh grading.

    This maps to the fast solver's ``kd_grade_t`` JSON contract. ``d0`` is the
    distance where the full factor is applied and ``d1`` is the distance where
    the factor returns to one. ``power`` curves the transition between those
    distances; ``1`` is linear. ``factor`` and ``power`` may be scalars or
    dictionaries keyed by the global coordinate-system axis names.

    The solver treats factors below one as one and ignores a grading whose
    factors are all one, so a new grading must have a factor above one on at
    least one axis (``factor`` or a ``factor_max``/``factor_min`` extra field)
    and a positive ``d1``. Saved simulations load without this check.

    Args:
        d1: Outer distance where the grading factor returns to one. Must be
            positive. Bare distances (``d0``, ``d1``) are read in the
            simulation's default length (metres unless the project or
            simulation sets another).
        factor: Grading factor at distances up to ``d0``, either scalar or keyed
            by axis. Required unless ``extra`` holds ``factor_max`` or
            ``factor_min``; it must exceed one on at least one axis.
        power: Transition power, either scalar or keyed by axis. Values must be
            positive.
        d0: Inner distance where the full grading factor is applied.
        extra: Additional solver-facing grading fields.

    Raises:
        ValueError: If ``power`` is non-positive, ``d1`` is not positive, or no
            factor exceeds one, since the solver would leave the mesh unchanged.
    """

    _unit_inputs = {"d0": "length", "d1": "length"}

    d1: float
    factor: Optional[GradingValue] = None
    power: GradingValue = 1.0
    d0: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.factor = _normalize_optional_grading_value(self.factor)
        self.power = _validate_grading_power(self.power)
        if _reading_solver_input():
            return
        d1 = _length_magnitude(self.d1)
        if d1 is not None and d1 <= 0.0:
            raise ValueError(
                f"Distance grading d1 must be positive, got {self.d1!r}; the "
                "solver ignores a grading that ends at zero distance."
            )
        if not _grading_refines(_grading_factor_fields(self.extra, factor=self.factor)):
            raise ValueError(
                "Distance grading has no effect: the solver refines only where "
                f"factor exceeds 1, got factor={self.factor!r}. Pass a factor "
                "above 1, for example factor=2.0."
            )

    def to_fs(self, ctx=None) -> Dict[str, Any]:
        """Serialize the source/receiver grading rule.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible distance grading payload.
        """

        payload = {
            "d0": _with_units(self.d0, "length"),
            "d1": _with_units(self.d1, "length"),
            **({"factor": self.factor} if self.factor is not None else {}),
            **(
                {"power": self.power}
                if not _is_default_grading_power(self.power)
                else {}
            ),
        }
        return merge_extra(payload, self.extra, "DistanceGrading")

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "DistanceGrading":
        """Deserialize a distance grading rule.

        Args:
            data: Serialized distance grading mapping.

        Returns:
            ``DistanceGrading`` instance.
        """

        payload = copy.deepcopy(dict(data))
        return cls(
            d0=payload.pop("d0", 0.0),
            d1=payload.pop("d1"),
            factor=payload.pop("factor", None),
            power=payload.pop("power", 1.0),
            extra=payload,
        )


def _coerce_distance_grading(
    value: Optional[Union[DistanceGrading, Mapping[str, Any]]],
) -> Optional[DistanceGrading]:
    if value is None:
        return None
    if isinstance(value, DistanceGrading):
        return value
    if isinstance(value, Mapping):
        return DistanceGrading.from_fs(value)
    raise TypeError(f"Expected DistanceGrading or mapping, got {type(value).__name__}")


@dataclass
class SurfaceGrading(UnitInputs, ExtraFieldsMixin):
    """Geometric mesh grading around a named implicit surface.

    The exported JSON follows the fast solver's ``grading_fields_m`` contract.
    ``d0`` is the inner distance where the strongest factor is applied and
    ``d1`` is the outer distance where the factor returns to ``factor_min``.
    ``power`` curves the transition between those distances; ``1`` is linear.
    ``factor``, ``factor_max``, ``factor_min``, and ``power`` may be scalars or
    dictionaries keyed by the global coordinate-system axis names.

    The solver treats factors below one as one, so a new grading other than
    ``mode="none"`` must have ``factor``, ``factor_max``, or ``factor_min``
    above one on at least one axis. Saved simulations load without this check.

    Args:
        surface: Name of the implicit model surface to grade around. A
            borehole surface may be named as authored; see
            ``MeshManager.add_surface_grading``.
        d1: Outer distance where the grading returns to ``factor_min``. Bare
            distances use the simulation's default length (metres unless set).
        factor: Grading factor near the surface; an alias of ``factor_max``.
        power: Transition power, either scalar or keyed by axis. Values must be
            positive.
        d0: Inner distance where strongest grading is applied.
        mode: Grading mode. Supported values are ``"none"``, ``"inside"``,
            ``"outside"``, ``"band"``, and ``"abs_band"``.
        factor_max: Optional maximum grading factor.
        factor_min: Optional minimum grading factor.
        phi_scale: Optional scaling applied to the implicit surface field.
        extra: Additional solver-facing grading fields.

    Raises:
        ValueError: If ``surface`` is empty, ``mode`` is unsupported,
            ``power`` is non-positive, or no factor exceeds one, since the solver
            would leave the mesh unchanged.
    """

    _unit_inputs = {"d0": "length", "d1": "length"}

    surface: str
    d1: float
    factor: Optional[GradingValue] = None
    power: GradingValue = 1.0
    d0: float = 0.0
    mode: str = "abs_band"
    factor_max: Optional[GradingValue] = None
    factor_min: Optional[GradingValue] = None
    phi_scale: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.mode = _normalize_grade_mode(self.mode)
        self.factor = _normalize_optional_grading_value(self.factor)
        self.factor_max = _normalize_optional_grading_value(self.factor_max)
        self.factor_min = _normalize_optional_grading_value(self.factor_min)
        self.power = _validate_grading_power(self.power)
        if not self.surface:
            raise ValueError("SurfaceGrading requires a non-empty surface name")
        if _reading_solver_input() or self.mode == "none":
            return
        factors = _grading_factor_fields(
            self.extra,
            factor=self.factor,
            factor_max=self.factor_max,
            factor_min=self.factor_min,
        )
        if not _grading_refines(factors):
            raise ValueError(
                f"Surface grading {self.surface!r} has no effect: the solver "
                "refines only where factor, factor_max, or factor_min exceeds 1. "
                "Pass a factor above 1, for example factor=2.0, or "
                'mode="none" to keep the rule disabled.'
            )

    def to_fs(self, ctx=None) -> Dict[str, Any]:
        """Serialize the surface grading rule.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible surface grading payload.
        """

        payload = {
            "surface": self.surface,
            "mode": self.mode,
            "d0": _with_units(self.d0, "length"),
            "d1": _with_units(self.d1, "length"),
            **({"factor": self.factor} if self.factor is not None else {}),
            **({"factor_max": self.factor_max} if self.factor_max is not None else {}),
            **({"factor_min": self.factor_min} if self.factor_min is not None else {}),
            **(
                {"power": self.power}
                if not _is_default_grading_power(self.power)
                else {}
            ),
            **({"phi_scale": self.phi_scale} if self.phi_scale is not None else {}),
        }
        return merge_extra(payload, self.extra, "SurfaceGrading")

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SurfaceGrading":
        """Deserialize a surface grading rule.

        Args:
            data: Serialized surface grading mapping.

        Returns:
            ``SurfaceGrading`` instance.
        """

        payload = copy.deepcopy(dict(data))
        return cls(
            surface=payload.pop("surface"),
            mode=payload.pop("mode", "abs_band"),
            d0=payload.pop("d0", 0.0),
            d1=payload.pop("d1"),
            factor=payload.pop("factor", None),
            power=payload.pop("power", 1.0),
            factor_max=payload.pop("factor_max", None),
            factor_min=payload.pop("factor_min", None),
            phi_scale=payload.pop("phi_scale", None),
            extra=payload,
        )


def _coerce_surface_grading(
    value: Union[SurfaceGrading, Mapping[str, Any]],
) -> SurfaceGrading:
    if isinstance(value, SurfaceGrading):
        return value
    if isinstance(value, Mapping):
        return SurfaceGrading.from_fs(value)
    raise TypeError(f"Expected SurfaceGrading or mapping, got {type(value).__name__}")


def _coerce_surface_gradings(
    gradings: Optional[
        Union[
            Mapping[str, Union[SurfaceGrading, Mapping[str, Any]]],
            Iterable[Union[SurfaceGrading, Mapping[str, Any]]],
        ]
    ],
) -> List[SurfaceGrading]:
    if gradings is None:
        return []
    if isinstance(gradings, Mapping):
        out = []
        for surface, grading in gradings.items():
            if isinstance(grading, SurfaceGrading):
                item = copy.deepcopy(grading)
                if item.surface != surface:
                    raise ValueError(
                        "Surface grading mapping key does not match grading.surface "
                        f"({surface!r} != {item.surface!r})"
                    )
            else:
                payload = copy.deepcopy(dict(grading))
                payload.setdefault("surface", surface)
                item = SurfaceGrading.from_fs(payload)
            out.append(item)
        return out
    return [_coerce_surface_grading(item) for item in gradings]


@dataclass(init=False)
class MeshAdaptor(UnitInputs, ExtraFieldsMixin):
    """Mesh adaptivity and grading options.

    Args:
        elems_per_wave: Target minimum elements per wavelength. May be a scalar
            or axis-keyed mapping.
        epw: Alias for ``elems_per_wave``.
        min_epw: Alias for ``elems_per_wave``.
        order: Element order used during mesh adaptivity. May be a scalar,
            axis-keyed mapping, or branch expression.
        jump_tolerance: Relative material-property jump threshold used for
            interface refinement.
        jump_factor: Multiplicative adaptation factor on jump elements.
        smooth_refs: Whether to add smoothing refinements around constrained
            degrees of freedom.
        triangle_quad_refinement: Prefer a corner triangle plus a quad in 2D;
            subsequent sizing passes refine children only as needed. Closure may
            expand the split. Disabled by default.
        aspect_limit: Baseline physical element aspect limit (native default 3).
        guided_anisotropy: Use local guided-wave spacing anisotropy to relax
            aspect closure (native default True); False restores physical closure.
        f_low: Low frequency used for adaptation.
        f_high: High frequency used for adaptation.
        f_adapt: Fixed adaptation frequency in hertz or a Pint quantity.
            Transient jobs use ``TimeIntegration.f_max`` when omitted.
        adapt_order: Kept for compatibility; the solver ignores it. Element
            orders follow ``order`` and the ``hp`` rules.
        source_grading: Optional distance grading around sources.
        receiver_grading: Optional distance grading around receivers.
        surface_gradings: Optional surface grading rules.
        extra: Additional solver-facing adaptivity fields. ``hmin``,
            ``hmax`` and ``geometry_error["absolute_tolerance"]`` are lengths:
            Pint quantities, or bare numbers in the default length.
        **kwargs: Additional solver-facing adaptivity fields.

    Raises:
        TypeError: If no elements-per-wave argument is supplied.
        ValueError: If multiple elements-per-wave aliases are supplied.
    """

    _unit_inputs = {
        "f_low": "frequency",
        "f_high": "frequency",
        "f_adapt": "frequency",
    }

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Also report bare ``lower_bound`` speeds and adapt lengths in ``extra``."""

        defaults = _as_unit_defaults(defaults)
        yield from super()._unitless_inputs(defaults)
        for key, block in self.extra.items():
            if key in _GUIDED_WAVE_ADAPT and isinstance(block, Mapping):
                value = block.get("lower_bound")
                if _is_unitless(value):
                    name = f"extra[{key!r}]['lower_bound']"
                    yield name, defaults.unit_for("velocity"), value
        for name, value in _adapt_length_inputs(self.extra):
            if _is_unitless(value):
                yield name, defaults.unit_for("length"), value

    elems_per_wave: Union[float, Dict[str, float]]
    order: Any = 3
    jump_tolerance: Optional[float] = None  # 0.2
    jump_factor: Optional[float] = None  # 1.0
    smooth_refs: Optional[bool] = None  # False
    triangle_quad_refinement: Optional[bool] = None
    aspect_limit: Optional[float] = None
    guided_anisotropy: Optional[bool] = None
    f_low: Optional[float] = None
    f_high: Optional[float] = None
    f_adapt: Optional[float] = None
    adapt_order: bool = False
    source_grading: Optional[DistanceGrading] = None
    receiver_grading: Optional[DistanceGrading] = None
    surface_gradings: List[SurfaceGrading] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)

    def __init__(
        self,
        elems_per_wave: Optional[Union[float, Dict[str, float]]] = None,
        *,
        epw: Optional[Union[float, Dict[str, float]]] = None,
        min_epw: Optional[Union[float, Dict[str, float]]] = None,
        order: Any = 3,
        jump_tolerance: Optional[float] = None,
        jump_factor: Optional[float] = None,
        smooth_refs: Optional[bool] = None,
        triangle_quad_refinement: Optional[bool] = None,
        aspect_limit: Optional[float] = None,
        guided_anisotropy: Optional[bool] = None,
        f_low: Optional[float] = None,
        f_high: Optional[float] = None,
        f_adapt: Optional[float] = None,
        adapt_order: bool = False,
        source_grading: Optional[Union[DistanceGrading, Mapping[str, Any]]] = None,
        receiver_grading: Optional[Union[DistanceGrading, Mapping[str, Any]]] = None,
        surface_gradings: Optional[
            Union[
                Mapping[str, Union[SurfaceGrading, Mapping[str, Any]]],
                Iterable[Union[SurfaceGrading, Mapping[str, Any]]],
            ]
        ] = None,
        extra: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self.elems_per_wave = _resolve_elems_per_wave(
            elems_per_wave,
            epw=epw,
            min_epw=min_epw,
        )
        self.order = order
        self.jump_tolerance = jump_tolerance
        self.jump_factor = jump_factor
        self.smooth_refs = smooth_refs
        self.triangle_quad_refinement = triangle_quad_refinement
        self.aspect_limit = aspect_limit
        self.guided_anisotropy = guided_anisotropy
        self.f_low = f_low
        self.f_high = f_high
        self.f_adapt = f_adapt
        self.adapt_order = adapt_order
        self.source_grading = source_grading
        self.receiver_grading = receiver_grading
        self.surface_gradings = surface_gradings or []
        self.extra = dict(extra or {})
        self.extra.update(kwargs)
        self.__post_init__()

    def __post_init__(self):
        if self.triangle_quad_refinement is not None and not isinstance(
            self.triangle_quad_refinement, bool
        ):
            raise TypeError("triangle_quad_refinement must be a boolean")
        if self.aspect_limit is not None:
            import math

            if isinstance(self.aspect_limit, bool):
                raise ValueError("aspect_limit must be finite and at least one")
            self.aspect_limit = float(self.aspect_limit)
            if not math.isfinite(self.aspect_limit) or self.aspect_limit < 1:
                raise ValueError("aspect_limit must be finite and at least one")
        if self.guided_anisotropy is not None and not isinstance(
            self.guided_anisotropy, bool
        ):
            raise TypeError("guided_anisotropy must be a boolean")
        self.source_grading = _coerce_distance_grading(self.source_grading)
        self.receiver_grading = _coerce_distance_grading(self.receiver_grading)
        self.surface_gradings = _coerce_surface_gradings(self.surface_gradings)

    @property
    def epw(self) -> Union[float, Dict[str, float]]:
        """Alias for ``elems_per_wave``."""

        return self.elems_per_wave

    @epw.setter
    def epw(self, value: Union[float, Dict[str, float]]) -> None:
        """Set ``elems_per_wave`` through the ``epw`` alias."""

        self.elems_per_wave = value

    @property
    def min_epw(self) -> Union[float, Dict[str, float]]:
        """Alias for ``elems_per_wave`` used by older examples."""

        return self.elems_per_wave

    @min_epw.setter
    def min_epw(self, value: Union[float, Dict[str, float]]) -> None:
        """Set ``elems_per_wave`` through the ``min_epw`` alias."""

        self.elems_per_wave = value

    def to_fs(self, ctx=None) -> Dict:
        """Serialize mesh adaptivity settings for solver input.

        Args:
            ctx: Optional export context forwarded to nested grading objects.

        Returns:
            JSON-compatible adaptivity payload.
        """

        payload = {
            "elems_per_wave": _serialize_adapt_value(self.elems_per_wave, ctx),
            "order": _serialize_adapt_value(self.order, ctx),
            **({"jump_tolerance": self.jump_tolerance} if self.jump_tolerance else {}),
            **({"jump_factor": self.jump_factor} if self.jump_factor else {}),
            **({"smooth_refs": self.smooth_refs} if self.smooth_refs else {}),
            **(
                {"triangle_quad_refinement": self.triangle_quad_refinement}
                if self.triangle_quad_refinement is not None
                else {}
            ),
            **(
                {"aspect_limit": self.aspect_limit}
                if self.aspect_limit is not None
                else {}
            ),
            **(
                {"guided_anisotropy": self.guided_anisotropy}
                if self.guided_anisotropy is not None
                else {}
            ),
            **{
                name: contract_quantity(
                    (
                        _scalar_in_units(value, "Hz", name)
                        if is_quantity(value)
                        else value
                    ),
                    "Hz",
                )
                for name in ("f_low", "f_high", "f_adapt")
                if (value := getattr(self, name)) is not None
            },
            **({"adapt_order": self.adapt_order} if self.adapt_order else {}),
            **(
                {"src_grading": self.source_grading.to_fs(ctx)}
                if self.source_grading is not None
                else {}
            ),
            **(
                {"rcv_grading": self.receiver_grading.to_fs(ctx)}
                if self.receiver_grading is not None
                else {}
            ),
            **(
                {
                    "surface_gradings": [
                        grading.to_fs(ctx) for grading in self.surface_gradings
                    ]
                }
                if self.surface_gradings
                else {}
            ),
        }
        return merge_extra(
            payload,
            _serialize_adapt_extra(self.extra, ctx),
            "MeshAdaptor",
        )

    @classmethod
    def from_fs(cls, data: Dict) -> "MeshAdaptor":
        """Deserialize mesh adaptivity settings.

        Args:
            data: Serialized adaptivity mapping.

        Returns:
            ``MeshAdaptor`` instance.
        """

        data = copy.deepcopy(data)
        return cls(
            elems_per_wave=_pop_elems_per_wave(data),
            order=data.pop("order", 3),
            jump_tolerance=data.pop("jump_tolerance", None),
            jump_factor=data.pop("jump_factor", None),
            smooth_refs=data.pop("smooth_refs", None),
            triangle_quad_refinement=data.pop("triangle_quad_refinement", None),
            aspect_limit=data.pop("aspect_limit", None),
            guided_anisotropy=data.pop("guided_anisotropy", None),
            # Saved payloads hold these in Hz.
            f_low=_known(contract_value(data.pop("f_low", None), "Hz", "f_low")),
            f_high=_known(contract_value(data.pop("f_high", None), "Hz", "f_high")),
            f_adapt=_known(contract_value(data.pop("f_adapt", None), "Hz", "f_adapt")),
            adapt_order=data.pop("adapt_order", False),
            source_grading=_pop_alias(data, "source_grading", "src_grading"),
            receiver_grading=_pop_alias(data, "receiver_grading", "rcv_grading"),
            surface_gradings=data.pop("surface_gradings", None),
            extra=data,
        )

    def set_source_grading(
        self,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        **kwargs,
    ) -> DistanceGrading:
        """Configure distance grading around sources.

        Args:
            d1: Outer grading distance, where the factor returns to one. Must be
                positive.
            factor: Grading factor within ``d0``, scalar or keyed by axis. It
                must exceed one on at least one axis; the solver ignores
                factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            The stored ``DistanceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one or ``d1`` is not positive,
                since the solver would leave the mesh unchanged.
        """

        self.source_grading = DistanceGrading(
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            **_grading_keywords(DistanceGrading, kwargs),
        )
        return self.source_grading

    def set_receiver_grading(
        self,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        **kwargs,
    ) -> DistanceGrading:
        """Configure distance grading around receivers.

        Args:
            d1: Outer grading distance, where the factor returns to one. Must be
                positive.
            factor: Grading factor within ``d0``, scalar or keyed by axis. It
                must exceed one on at least one axis; the solver ignores
                factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            The stored ``DistanceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one or ``d1`` is not positive,
                since the solver would leave the mesh unchanged.
        """

        self.receiver_grading = DistanceGrading(
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            **_grading_keywords(DistanceGrading, kwargs),
        )
        return self.receiver_grading

    def add_surface_grading(
        self,
        surface: str,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        mode: str = "abs_band",
        **kwargs,
    ) -> SurfaceGrading:
        """Add a surface-based grading rule.

        Args:
            surface: Name of the implicit surface. A borehole surface may be
                named as authored; the simulation exports it as the solver's
                ``<borehole>_<surface>`` name when one borehole owns it.
            d1: Outer grading distance.
            factor: Grading factor near the surface, scalar or keyed by axis.
                Unless ``mode="none"``, this or a ``factor_max``/``factor_min``
                keyword must exceed one on at least one axis; the solver
                ignores factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            mode: Surface grading mode.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            Newly added ``SurfaceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one, since the solver would leave
                the mesh unchanged.
        """

        grading = SurfaceGrading(
            surface=surface,
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            mode=mode,
            **_grading_keywords(SurfaceGrading, kwargs),
        )
        self.surface_gradings.append(grading)
        return grading


@dataclass
class MeshManager:
    """Mesh source, parallelism, and adaptivity for a simulation.

    Args:
        mesh: Mesh generator configuration. If omitted, ``file`` and ``format``
            may identify an existing mesh file, otherwise the solver may infer
            default mesh generation from the model.
        file: Mesh file path, relative to the project when possible.
        format: Mesh file format understood by the solver.
        parallel: Optional mesh distribution settings.
        adapt: Optional mesh adaptivity settings.
        blending_rate: Opt-in modal extension of curved element edges and
            faces, in ``[0, 1]``. ``None`` leaves the setting out, so the
            solver keeps its linear blend (the same as ``0``). A positive
            rate lets each wave of an edge's or face's relief die out inside
            the element over a distance set by its own wavelength; ``1`` is
            one wavelength.
    """

    mesh: Optional[BaseMeshGenerator] = None
    file: Optional[Union[str, Path]] = None
    format: Optional[str] = None
    parallel: Optional[MeshParallelism] = None
    adapt: Optional[MeshAdaptor] = None
    root_patch: Optional["RootPatchDescriptor"] = None
    blending_rate: Optional[float] = None

    def _blending_rate_to_fs(self) -> Optional[float]:
        """Return the validated blending rate, or ``None`` when it is unset."""

        rate = self.blending_rate
        if rate is None:
            return None
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise TypeError("blending_rate must be a number in [0, 1]")
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"blending_rate must be in [0, 1], got {rate}")
        return float(rate)

    def set_adapt(
        self,
        elems_per_wave: Optional[Union[float, Dict[str, float]]] = None,
        *,
        epw: Optional[Union[float, Dict[str, float]]] = None,
        min_epw: Optional[Union[float, Dict[str, float]]] = None,
        order: Any = 3,
        jump_tolerance: Optional[float] = None,
        jump_factor: Optional[float] = None,
        smooth_refs: Optional[bool] = None,
        triangle_quad_refinement: Optional[bool] = None,
        aspect_limit: Optional[float] = None,
        guided_anisotropy: Optional[bool] = None,
        scholte: Optional[Union[bool, Mapping[str, Any]]] = None,
        gravity_surface: Optional[Union[bool, Mapping[str, Any]]] = None,
        krauklis: Optional[Mapping[str, Any]] = None,
        stoneley: Optional[Mapping[str, Any]] = None,
        f_low: Optional[float] = None,
        f_high: Optional[float] = None,
        f_adapt: Optional[float] = None,
        adapt_order: Optional[bool] = False,
        source_grading: Optional[Union[DistanceGrading, Mapping[str, Any]]] = None,
        receiver_grading: Optional[Union[DistanceGrading, Mapping[str, Any]]] = None,
        surface_gradings: Optional[
            Union[
                Mapping[str, Union[SurfaceGrading, Mapping[str, Any]]],
                Iterable[Union[SurfaceGrading, Mapping[str, Any]]],
            ]
        ] = None,
        **kwargs,
    ) -> None:
        """Replace mesh adaptivity settings, keeping configured gradings.

        Gradings configured earlier, through :meth:`set_source_grading`,
        :meth:`set_receiver_grading`, :meth:`add_surface_grading`, or a previous
        ``set_adapt`` call, are kept, so gradings and adaptivity can be set in
        any order. A ``source_grading`` or ``receiver_grading`` passed here
        replaces the earlier one; ``surface_gradings`` passed here are added to
        the earlier ones. To drop gradings, edit ``mesh.adapt`` afterwards, for
        example ``mesh.adapt.surface_gradings.clear()``.

        Args:
            elems_per_wave: Target minimum elements per wavelength.
            epw: Alias for ``elems_per_wave``.
            min_epw: Alias for ``elems_per_wave``.
            order: Element order used during mesh adaptivity. May be a scalar,
                axis-keyed mapping, or branch expression.
            jump_tolerance: Relative material-property jump threshold used for
                interface refinement.
            jump_factor: Multiplicative adaptation factor on jump elements.
            smooth_refs: Whether to add smoothing refinements around constrained
                degrees of freedom.
            triangle_quad_refinement: Prefer a corner triangle plus a quad in 2D;
                subsequent sizing passes refine children only as needed. Closure may
                expand the split. Disabled by default.
            aspect_limit: Baseline physical element aspect limit (native default 3).
            guided_anisotropy: Relax aspect closure using the local guided-wave
                sizing ratio (native default True). False restores physical closure.
            scholte: Resolve the fluid-solid interface wave (off by default).
                For reduced water sheets, ``True`` uses the fundamental phase
                speed at ``f_adapt`` and local water depth, and grades the
                adjacent isotropic solid using the mode's decay length.
                The water sound speed still limits spacing along wet faces.
                A mapping sets ``enabled``, ``lower_bound`` (a
                minimum sizing speed, Pint or the default velocity),
                ``normal`` (``h0``,
                ``thickness``, ``grading``, ``factor``) and ``tangential``
                (``thickness``, ``grading``, ``factor``). Sent as
                ``Mesh/adapt/scholte``. A surface's own ``adapt/scholte``
                overrides it. Set ``normal={"h0": 0}`` within the mapping
                for tangential sizing alone.
            gravity_surface: Size the top surface for surface gravity waves
                under a :class:`GravitySurfaceBC` (off by default). ``True``
                enables it; a mapping sets ``enabled``, ``normal`` and
                ``tangential`` as for ``scholte``. Sent as
                ``Mesh/adapt/gravity_surface``.
            krauklis: Normal and tangential gradings of the Krauklis-wave
                sizing around reduced fractures, which is always on:
                ``{"normal": {"h0", "thickness", "grading"}, "tangential":
                {"thickness", "grading", "factor"}}``. Sent as
                ``Mesh/adapt/krauklis``; a fracture's own ``adapt/krauklis``
                overrides it.
            stoneley: Global borehole Stoneley-wave gradings, with the keys of
                ``krauklis``. Sent as ``Mesh/adapt/stoneley``; borehole and
                layer settings override it.
            f_low: Low frequency used for adaptation.
            f_high: High frequency used for adaptation.
            f_adapt: Fixed adaptation frequency in hertz or a Pint quantity.
                Transient jobs use ``TimeIntegration.f_max`` when omitted.
            adapt_order: Kept for compatibility; the solver ignores it.
                Element orders follow ``order`` and the ``hp`` rules.
            source_grading: Optional distance grading around sources; replaces
                an earlier source grading.
            receiver_grading: Optional distance grading around receivers;
                replaces an earlier receiver grading.
            surface_gradings: Optional surface grading rules, added to earlier
                surface gradings.
            **kwargs: Additional solver-facing adaptivity fields. ``hmin``,
                ``hmax`` and ``geometry_error["absolute_tolerance"]`` are
                lengths: Pint quantities, or bare numbers in the default
                length.

        Raises:
            TypeError: If no elements-per-wave value or alias is supplied.
            ValueError: If conflicting aliases are supplied.
        """
        previous = self.adapt
        adapt = MeshAdaptor(
            elems_per_wave=elems_per_wave,
            epw=epw,
            min_epw=min_epw,
            order=order,
            jump_tolerance=jump_tolerance,
            jump_factor=jump_factor,
            smooth_refs=smooth_refs,
            triangle_quad_refinement=triangle_quad_refinement,
            aspect_limit=aspect_limit,
            guided_anisotropy=guided_anisotropy,
            f_low=f_low,
            f_high=f_high,
            f_adapt=f_adapt,
            adapt_order=adapt_order,
            source_grading=source_grading,
            receiver_grading=receiver_grading,
            surface_gradings=surface_gradings,
            extra=_with_guided_wave_adapt(
                kwargs,
                scholte=scholte,
                gravity_surface=gravity_surface,
                krauklis=krauklis,
                stoneley=stoneley,
            ),
        )
        if previous is not None:
            if adapt.source_grading is None:
                adapt.source_grading = previous.source_grading
            if adapt.receiver_grading is None:
                adapt.receiver_grading = previous.receiver_grading
            adapt.surface_gradings = [
                grading
                for grading in previous.surface_gradings
                if grading not in adapt.surface_gradings
            ] + adapt.surface_gradings
        self.adapt = adapt

    def set_source_grading(
        self,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        **kwargs,
    ) -> DistanceGrading:
        """Configure distance grading around sources.

        Args:
            d1: Outer grading distance, where the factor returns to one. Must be
                positive.
            factor: Grading factor within ``d0``, scalar or keyed by axis. It
                must exceed one on at least one axis; the solver ignores
                factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            The stored ``DistanceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one or ``d1`` is not positive,
                since the solver would leave the mesh unchanged.
        """

        grading = DistanceGrading(
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            **_grading_keywords(DistanceGrading, kwargs),
        )
        self._adaptor().source_grading = grading
        return grading

    def set_receiver_grading(
        self,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        **kwargs,
    ) -> DistanceGrading:
        """Configure distance grading around receivers.

        Args:
            d1: Outer grading distance, where the factor returns to one. Must be
                positive.
            factor: Grading factor within ``d0``, scalar or keyed by axis. It
                must exceed one on at least one axis; the solver ignores
                factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            The stored ``DistanceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one or ``d1`` is not positive,
                since the solver would leave the mesh unchanged.
        """

        grading = DistanceGrading(
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            **_grading_keywords(DistanceGrading, kwargs),
        )
        self._adaptor().receiver_grading = grading
        return grading

    def add_surface_grading(
        self,
        surface: str,
        d1: float,
        factor: Optional[GradingValue] = None,
        power: GradingValue = 1.0,
        d0: float = 0.0,
        mode: str = "abs_band",
        **kwargs,
    ) -> SurfaceGrading:
        """Add a surface-based grading rule to the mesh adaptor.

        Args:
            surface: Name of the implicit surface. A borehole surface may be
                named as authored; the simulation exports it as the solver's
                ``<borehole>_<surface>`` name when one borehole owns it.
            d1: Outer grading distance.
            factor: Grading factor near the surface, scalar or keyed by axis.
                Unless ``mode="none"``, this or a ``factor_max``/``factor_min``
                keyword must exceed one on at least one axis; the solver
                ignores factors of one or less.
            power: Transition power.
            d0: Inner grading distance.
            mode: Surface grading mode.
            **kwargs: Additional solver-facing grading fields.

        Returns:
            Newly added ``SurfaceGrading`` instance.

        Raises:
            ValueError: If no factor exceeds one, since the solver would leave
                the mesh unchanged.
        """

        grading = SurfaceGrading(
            surface=surface,
            d1=d1,
            factor=factor,
            power=power,
            d0=d0,
            mode=mode,
            **_grading_keywords(SurfaceGrading, kwargs),
        )
        self._adaptor().surface_gradings.append(grading)
        return grading

    @staticmethod
    def _default_adaptor() -> MeshAdaptor:
        return MeshAdaptor(elems_per_wave=2.0, adapt_sources=1)

    def _adaptor(self) -> MeshAdaptor:
        """Return the mesh adaptor, creating the default one on first use."""

        if self.adapt is None:
            self.adapt = self._default_adaptor()
        return self.adapt

    def set_parallel(
        self,
        distribute: bool,
        ranks_per_part: Optional[int] = None,
        partitioner: Optional[str] = None,
    ) -> None:
        """Set mesh parallel distribution options.

        Args:
            distribute: Whether the solver should distribute mesh parts.
            ranks_per_part: Optional MPI rank count per mesh part.
            partitioner: Optional partitioner name.
        """
        self.parallel = MeshParallelism(
            distribute=distribute,
            ranks_per_part=ranks_per_part,
            partitioner=partitioner,
        )

    @classmethod
    def from_fs(cls, data: Dict) -> "MeshManager":
        """Deserialize mesh configuration from solver JSON.

        Args:
            data: Serialized mesh block.

        Returns:
            ``MeshManager`` instance.
        """

        data = copy.deepcopy(data)
        manager = cls()
        if "root_patch" in data:
            from frequensolve.mesh._root_patch import RootPatchDescriptor

            manager.root_patch = RootPatchDescriptor.from_fs(data["root_patch"])

        # From file
        file = data.get("file")
        format = data.get("format")
        if file is not None and format is not None:
            manager.file = file
            manager.format = format

        # From generator
        if "generator" in data:
            manager.mesh = BaseMeshGenerator.from_fs(data["generator"])

        # Parallel
        if "parallel" in data:
            p = data["parallel"]
            manager.set_parallel(
                distribute=p["distribute"],
                ranks_per_part=p.get("ranks_per_part"),
                partitioner=p.get("partitioner"),
            )

        if "adapt" in data:
            manager.adapt = MeshAdaptor.from_fs(data["adapt"])

        manager.blending_rate = data.get("blending_rate")

        return manager

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        """Serialize mesh configuration for solver input.

        Existing mesh files are copied into the export path when necessary so
        the solver JSON can reference a project-relative path.

        Args:
            ctx: Optional export context containing project and output paths.

        Returns:
            JSON-compatible mesh block.

        Raises:
            ValueError: If only one of ``file`` and ``format`` is configured.
        """

        ctx = ctx or ExportContext()
        project_path = ctx.project_path
        export_path = ctx.path
        if project_path is not None:
            project_path = Path(project_path).expanduser().resolve()
        # Reading a job or saving the mesh must not modify the authoring state.
        adapt = self.adapt if self.adapt is not None else self._default_adaptor()
        mesh_dict: Dict[str, Any] = {"adapt": adapt.to_fs(ctx)}
        if self.root_patch is not None:
            if self.mesh is not None or self.file is None:
                raise ValueError("A root patch requires its immutable parent mesh file")
            mesh_dict["root_patch"] = self.root_patch.to_fs()

        if self.parallel:
            mesh_dict["parallel"] = self.parallel.to_fs(ctx)

        blending_rate = self._blending_rate_to_fs()
        if blending_rate is not None:
            mesh_dict["blending_rate"] = blending_rate

        # Mesh determined by file
        if self.mesh is None:
            if self.file is None and self.format is None:
                return mesh_dict
            if self.file is None or self.format is None:
                raise ValueError("Mesh file input requires both 'file' and 'format'.")
            mesh_file = Path(self.file)
            if mesh_file.is_absolute():
                source = mesh_file
            else:
                project_source = (
                    project_path / mesh_file if project_path is not None else None
                )
                source = (
                    project_source
                    if project_source is not None and project_source.exists()
                    else mesh_file
                )

            if (
                project_path is not None
                and source.is_absolute()
                and source.is_relative_to(project_path)
            ):
                stored_file = source.relative_to(project_path)
            elif export_path is not None and project_path is not None:
                dest = (export_path / mesh_file.name).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                copy2(source, dest)
                stored_file = dest.relative_to(project_path)
            else:
                stored_file = mesh_file

            self.file = stored_file
            mesh_dict["file"] = stored_file

            mesh_dict["format"] = self.format

        # Mesh determined by generator (defined in backend)
        elif isinstance(self.mesh, BaseMeshGenerator):
            mesh_dict["generator"] = self.mesh.to_fs(ctx)

        return mesh_dict
