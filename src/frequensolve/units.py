"""Unit helpers for FrequenSolve authoring objects.

Pint quantities are accepted at API boundaries and serialized into the solver's
contract form: {"value": ..., "units": "..."}.

Dimensional inputs given as bare numbers are read in an assumed unit.
:func:`check_units` finds them, and ``Project(missing_units=...)`` decides
whether submitting a job with such inputs raises, warns, or accepts the
assumed units.
"""

from __future__ import annotations

import re
import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import chain
from numbers import Complex, Real
from os import PathLike
from types import FrameType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
)

import numpy as np

from frequensolve.util.mixins import merge_extra
from frequensolve.util.named_list import NamedList

if TYPE_CHECKING:
    import pint

__all__ = [
    "MissingUnit",
    "MissingUnits",
    "MissingUnitsError",
    "MissingUnitsWarning",
    "Q_",
    "UnitConfig",
    "UnitReport",
    "check_units",
    "is_quantity",
    "quantity_to_fs",
    "unit_expression",
    "ureg",
    "value_and_units_to_fs",
]


def _load_pint() -> Any:
    try:
        import pint
    except ModuleNotFoundError as exc:
        raise ImportError(
            "FrequenSolve unit support requires `pint`. Reinstall FrequenSolve "
            "with its core dependencies or install `pint`."
        ) from exc
    return pint


class UnitRegistryProxy:
    """Lazy proxy for the shared Pint unit registry.

    The proxy keeps importing FrequenSolve cheap while still exposing the same
    attribute and call surface as ``pint.UnitRegistry`` once unit functionality
    is used.
    """

    _registry: Optional["pint.UnitRegistry"] = None

    def _load(self) -> "pint.UnitRegistry":
        if self._registry is None:
            self._registry = _load_pint().UnitRegistry()
        return self._registry

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Forward calls to the lazily created Pint unit registry.

        Args:
            *args: Positional arguments forwarded to ``pint.UnitRegistry``.
            **kwargs: Keyword arguments forwarded to ``pint.UnitRegistry``.

        Returns:
            Pint unit or quantity object returned by the registry.
        """

        return self._load()(*args, **kwargs)

    def __repr__(self) -> str:
        if self._registry is None:
            return "<lazy Pint UnitRegistry>"
        return repr(self._registry)


ureg = UnitRegistryProxy()


def Q_(*args: Any, **kwargs: Any) -> Any:
    """Construct a Pint quantity using FrequenSolve's shared unit registry.

    Args:
        *args: Positional arguments forwarded to ``ureg.Quantity``.
        **kwargs: Keyword arguments forwarded to ``ureg.Quantity``.

    Returns:
        Pint quantity.
    """

    return ureg.Quantity(*args, **kwargs)


def unit_expression(units: Any) -> str:
    """Return a compact solver-friendly unit expression.

    Args:
        units: Unit string, Pint unit, or ``None``.

    Returns:
        Unit expression string. ``None`` becomes an empty string.
    """
    if units is None:
        return ""
    if isinstance(units, str):
        return units
    expr = f"{units:~}"
    expr = expr.replace(" ** ", "^").replace("**", "^")
    expr = expr.replace(" / ", "/").replace(" * ", "*")
    expr = expr.replace(" ", "")
    return expr


def is_quantity(value: Any) -> bool:
    """Return whether ``value`` is a Pint quantity.

    Args:
        value: Object to inspect.

    Returns:
        ``True`` for Pint quantities, otherwise ``False``.
    """

    if value is None:
        return False
    pint = _load_pint()
    return isinstance(value, pint.Quantity)


def _scalar_in_units(value: Any, units: str, name: str) -> float:
    """Normalize a finite scalar at an authoring boundary; plain numbers use units.

    The result is a float. One converted from a value with units remembers
    that, so :func:`check_units` can tell it apart from a bare number.
    """
    known = _units_known(value)
    if isinstance(value, Mapping):
        if set(value) != {"value", "units"}:
            raise ValueError(f"{name} requires a value/units mapping")
        value = Q_(value["value"], value["units"])
    if is_quantity(value):
        try:
            value = value.to(units).magnitude
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must have units compatible with {units}") from exc
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite real scalar in {units}")
    return _KnownReal(value) if known else float(value)


def _magnitude_in(value: Any, units: str, name: str) -> Any:
    """Return a quantity's magnitude in ``units``; other values pass unchanged.

    For analysis and plotting options, where a bare number already means
    ``units``. Lists and tuples may mix quantities and bare numbers.
    """

    if is_quantity(value):
        try:
            return value.to(units).magnitude
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must have units compatible with {units}") from exc
    if isinstance(value, (list, tuple)) and any(is_quantity(item) for item in value):
        return type(value)(_magnitude_in(item, units, name) for item in value)
    return value


def _frequencies_in_hz(values: Any) -> list:
    """Convert frequencies to Hz, preserving complex Laplace samples.

    Frequencies converted from quantities remember that they had units.
    """
    if is_quantity(values):
        return [_known(v) for v in np.atleast_1d(values.to("Hz").magnitude).tolist()]
    return [
        _known(v.to("Hz").magnitude) if is_quantity(v) else _carry_units(v, _python(v))
        for v in values
    ]


def _solver_frequencies_in_hz(values: Any) -> list:
    """Convert frequencies to Hz in the solver's Laplace convention.

    Real samples become floats. When any sample is complex, every sample
    becomes complex with a nonpositive imaginary (Laplace) part. Values
    converted from quantities remember that they had units.
    """
    frequencies = _frequencies_in_hz(values)
    if any(isinstance(value, complex) for value in frequencies):
        return [
            _carry_units(value, complex(value.real, -abs(value.imag)))
            for value in frequencies
        ]
    return [_carry_units(value, float(value)) for value in frequencies]


def _python(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return value.tolist()
    return value


def quantity_to_fs(value: Any) -> Dict[str, Any]:
    """Serialize a Pint quantity as ``{"value": ..., "units": ...}``.

    Args:
        value: Pint quantity to serialize.

    Returns:
        JSON-compatible value/unit mapping.

    Raises:
        TypeError: If ``value`` is not a Pint quantity.
    """

    if not is_quantity(value):
        raise TypeError(f"Expected Pint quantity, got {type(value)}")
    return {
        "value": _plain_value(value.magnitude),
        "units": unit_expression(value.units),
    }


def value_and_units_to_fs(value: Any, units: Optional[Any] = None) -> Any:
    """Serialize a value with optional unit metadata.

    Args:
        value: Scalar, array-like, mapping, xarray data array, or Pint
            quantity.
        units: Optional units to attach when ``value`` does not already carry
            units.

    Returns:
        Raw JSON-compatible value or ``{"value": ..., "units": ...}`` mapping.
    """
    if is_quantity(value):
        return quantity_to_fs(value)

    if isinstance(value, Mapping):
        payload = _plain_value(value)
        if units is not None and "units" not in payload:
            payload["units"] = unit_expression(units)
        return payload

    detected_units = units
    if detected_units is None and hasattr(value, "attrs"):
        detected_units = value.attrs.get("units")

    plain = value.values if _has_dataarray_values(value) else value
    plain = _plain_value(plain)
    if detected_units:
        return {"value": plain, "units": unit_expression(detected_units)}
    return plain


def _has_dataarray_values(value: Any) -> bool:
    try:
        import xarray as xr
    except ImportError:
        return False
    return isinstance(value, xr.DataArray)


@dataclass
class UnitConfig:
    """Simulation-level unit scaling and output-unit defaults.

    Args:
        disable_scaling: Optional flag that disables solver unit scaling.
        f0: Optional numerical frequency target for solver scaling. Leave unset
            for automatic scaling. A frequency quantity supplies its magnitude
            in Hz as the target. Set the pulse frequency on the source.
        length_scale: Optional length scale.
        time_scale: Optional time scale.
        mass_scale: Optional mass scale.
        defaults: Default units by physical quantity or output name.
        scales: Unit scales by solver scale name.
        units_extra: Additional fields nested inside the serialized ``Units``
            block.
        extra: Additional top-level serialized fields.
    """

    disable_scaling: Optional[bool] = None
    f0: Optional[Any] = None
    length_scale: Optional[Any] = None
    time_scale: Optional[Any] = None
    mass_scale: Optional[Any] = None
    defaults: Dict[str, Any] = field(default_factory=dict)
    scales: Dict[str, Any] = field(default_factory=dict)
    units_extra: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "UnitConfig":
        """Deserialize unit configuration from a solver payload.

        Args:
            data: Serialized simulation or unit configuration mapping.

        Returns:
            ``UnitConfig`` with unit defaults, scales, and extra fields
            restored.
        """

        payload = dict(data)
        units = dict(payload.pop("Units", payload.pop("units", {})) or {})
        defaults = dict(units.pop("defaults", {}))
        scales = dict(units.pop("scales", {}))
        known = {
            key: payload.pop(key, None)
            for key in [
                "disable_scaling",
                "f0",
                "length_scale",
                "time_scale",
                "mass_scale",
            ]
        }
        return cls(
            defaults=defaults, scales=scales, units_extra=units, extra=payload, **known
        )

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize unit configuration for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible unit configuration payload.
        """

        payload: Dict[str, Any] = {}
        units_payload = dict(self.units_extra)
        if self.scales:
            units_payload["scales"] = {
                key: unit_expression(value) for key, value in self.scales.items()
            }
        for key in [
            "disable_scaling",
            "f0",
            "length_scale",
            "time_scale",
            "mass_scale",
        ]:
            value = getattr(self, key)
            if value is not None:
                if is_quantity(value):
                    q = quantity_to_fs(value)
                    payload[key] = q["value"]
                    units_payload.setdefault("scales", {})[key] = q["units"]
                else:
                    payload[key] = _plain_value(value)
        if self.defaults:
            units_payload["defaults"] = {
                key: unit_expression(value) for key, value in self.defaults.items()
            }
        if units_payload:
            payload["Units"] = units_payload
        return merge_extra(payload, self.extra, "UnitConfig")


# --- Missing units ----------------------------------------------------------

MissingUnits = Literal["error", "warn", "assume"]
"""What submitting a job does with dimensional inputs given as bare numbers.

``"error"`` raises :class:`MissingUnitsError`, ``"warn"`` emits a
:class:`MissingUnitsWarning`, and ``"assume"`` accepts the assumed units.
"""

MISSING_UNITS_DEFAULT: MissingUnits = "warn"
_MISSING_UNITS_CHOICES = ("error", "warn", "assume")


class MissingUnitsWarning(UserWarning):
    """Dimensional inputs were given as bare numbers; their units are assumed."""


class MissingUnitsError(ValueError):
    """Dimensional inputs were given as bare numbers under ``missing_units="error"``.

    Attributes:
        report: The :class:`UnitReport` listing the inputs.
    """

    def __init__(self, report: "UnitReport") -> None:
        super().__init__(report.table("error"))
        self.report = report


def missing_units_policy(value: Any) -> MissingUnits:
    """Validate a ``missing_units`` setting.

    Args:
        value: ``"error"``, ``"warn"``, or ``"assume"``.

    Returns:
        The validated setting.

    Raises:
        ValueError: If ``value`` is not one of the three settings.
    """

    if value not in _MISSING_UNITS_CHOICES:
        choices = ", ".join(repr(choice) for choice in _MISSING_UNITS_CHOICES)
        raise ValueError(f"missing_units must be one of {choices}, not {value!r}")
    return value


class _Known:
    """Marks a number whose units were known when it was converted."""

    __slots__ = ()


class _KnownReal(_Known, float):
    __slots__ = ()


class _KnownComplex(_Known, complex):
    __slots__ = ()


_SOLVER_INPUT: ContextVar[bool] = ContextVar("frequensolve_solver_input", default=False)


@contextmanager
def reading_solver_input() -> Iterator[None]:
    """Treat bare numbers as having known units while loading saved inputs.

    Saved jobs and simulations store converted values as bare numbers in the
    solver contract's units, so loading them must not count those as missing.
    """

    token = _SOLVER_INPUT.set(True)
    try:
        yield
    finally:
        _SOLVER_INPUT.reset(token)


def _reading_solver_input() -> bool:
    """Return whether saved solver input is being loaded."""

    return _SOLVER_INPUT.get()


def _units_known(value: Any) -> bool:
    return (
        isinstance(value, _Known)
        or is_quantity(value)
        or (isinstance(value, Mapping) and "units" in value)
        or _SOLVER_INPUT.get()
    )


def _known(value: Any) -> Any:
    """Return ``value`` marked as a number whose units were known."""

    if isinstance(value, _Known) or isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, Real):
        return _KnownReal(value)
    if isinstance(value, Complex):
        return _KnownComplex(value)
    return value


def _carry_units(source: Any, value: Any) -> Any:
    """Return ``value``, marked as known when ``source`` had known units."""

    return _known(value) if _units_known(source) else value


class UnitInputs:
    """Mixin for authoring objects that take dimensional inputs.

    ``_unit_inputs`` maps attribute names to the units a bare number in that
    attribute is read in. :func:`check_units` reports each such attribute that
    holds a bare number. When the object has a ``units`` attribute that is set,
    it gives all of them units. Classes whose bare numbers follow the
    simulation's ``default_units`` set ``_honors_default_units``. Classes that
    convert their inputs on construction record the bare ones with
    :func:`_assumed_inputs` in ``_assumed_units``.
    """

    _unit_inputs: ClassVar[Mapping[str, str]] = {}
    _honors_default_units: ClassVar[bool] = False
    _assumed_units: Tuple[Tuple[str, str, Any], ...] = ()

    def _unitless_inputs(
        self, defaults: Mapping[str, Any]
    ) -> Iterator[Tuple[str, str, Any]]:
        """Yield ``(attribute, assumed units, value)`` for bare-number inputs.

        Args:
            defaults: The enclosing simulation's ``default_units``.
        """

        if getattr(self, "units", None) is not None:
            return
        for name, units in self._unit_inputs.items():
            if self._honors_default_units and _dimension_name(units) in defaults:
                continue
            value = getattr(self, name, None)
            if _is_unitless(value):
                yield name, units, value
        yield from self._assumed_units

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        """Yield ``(attribute, object)`` for inputs held outside public fields."""

        return iter(())


def _assumed_inputs(*inputs: Tuple[str, str, Any]) -> Tuple[Tuple[str, str, Any], ...]:
    """Return the ``(name, assumed units, value)`` inputs given as bare numbers.

    Call this on the raw arguments before converting them, so the result
    records which inputs had no units.
    """

    return tuple(item for item in inputs if _is_unitless(item[2]))


def _is_unitless(value: Any) -> bool:
    """Return whether ``value`` holds nonzero numbers without units.

    Zero reads the same in every unit, so all-zero values never count.
    """

    if value is None or isinstance(value, (bool, np.bool_, str, bytes, PathLike)):
        return False
    if _units_known(value):
        return False
    if hasattr(value, "value") and hasattr(value, "units"):
        return value.units is None and _is_unitless(value.value)
    if isinstance(value, Mapping):
        return any(_is_unitless(item) for item in value.values())
    if _has_dataarray_values(value):
        return not value.attrs.get("units") and _is_unitless(value.values)
    if isinstance(value, (list, tuple)):
        return any(_is_unitless(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return any(_is_unitless(item) for item in value.flat)
        return value.dtype.kind in "iufc" and bool(np.any(value != 0))
    return isinstance(value, Complex) and value != 0


@dataclass(frozen=True)
class MissingUnit:
    """One dimensional input given as a bare number.

    Args:
        path: Where the input sits, relative to the checked object.
        assumed: Units the bare number is read in.
        value: The bare value.
    """

    path: str
    assumed: str
    value: Any = field(default=None, repr=False, compare=False)

    @property
    def dimension(self) -> str:
        """Physical dimension of the input, such as ``"density"``."""

        return _dimension_name(self.assumed)


@dataclass(frozen=True)
class UnitReport:
    """Dimensional inputs given as bare numbers.

    Printing a report shows a table of the inputs, their dimensions, and the
    units assumed for them.

    Args:
        missing: The inputs without units.
    """

    missing: Tuple[MissingUnit, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.missing)

    def __len__(self) -> int:
        return len(self.missing)

    def __iter__(self) -> Iterator[MissingUnit]:
        return iter(self.missing)

    def __str__(self) -> str:
        return self.table()

    def __repr__(self) -> str:
        return self.table()

    def table(self, policy: Optional[MissingUnits] = None) -> str:
        """Return the report as a table.

        Args:
            policy: Optional ``missing_units`` setting named in the heading.

        Returns:
            Multi-line table, or a one-line note when every input has units.
        """

        if not self.missing:
            return "Every dimensional input has units."
        # One row per input; list items that differ only by index share a row.
        groups: Dict[Tuple[str, str], List[Any]] = {}
        for item in self.missing:
            key = (_LIST_INDEX.sub("[*]", item.path), item.assumed)
            groups.setdefault(key, []).append(item.value)
        rows = [("path", "expected", "assumed", "values")] + [
            (path, _dimension_name(assumed), assumed, _value_summary(values))
            for (path, assumed), values in groups.items()
        ]
        count = len(rows) - 1
        noun = "input has" if count == 1 else "inputs have"
        setting = f' (missing_units="{policy}")' if policy else ""
        widths = [max(len(row[column]) for row in rows) for column in range(3)]
        lines = [f"{count} {noun} no units{setting}:"]
        for row in rows:
            cells = [cell.ljust(width) for cell, width in zip(row, widths)]
            lines.append("  " + "  ".join(cells + [row[3]]).rstrip())
        lines.append(
            "Give them units, e.g. 1500 * u.m / u.s with "
            "`from frequensolve.units import ureg as u`, or attrs['units'] on a DataArray."
        )
        if policy != "assume":
            lines.append('Project(missing_units="assume") accepts the assumed units.')
        return "\n".join(lines)

    def enforce(self, policy: MissingUnits) -> None:
        """Raise, warn, or do nothing about the listed inputs.

        Args:
            policy: ``"error"``, ``"warn"``, or ``"assume"``.

        Raises:
            MissingUnitsError: If ``policy`` is ``"error"`` and inputs lack units.
        """

        policy = missing_units_policy(policy)
        if not self.missing or policy == "assume":
            return
        if policy == "error":
            raise MissingUnitsError(self)
        warnings.warn(
            self.table(policy), MissingUnitsWarning, stacklevel=_caller_stacklevel()
        )


def check_units(obj: Any) -> UnitReport:
    """Find dimensional inputs given as bare numbers.

    Args:
        obj: Authoring object to check, such as a simulation or a job,
            including everything it contains.

    Returns:
        Report listing each input without units and the units assumed for it.
    """

    return UnitReport(tuple(_walk_unitless(obj, "", {}, set())))


def _walk_unitless(
    obj: Any, path: str, defaults: Mapping[str, Any], seen: set
) -> Iterator[MissingUnit]:
    if id(obj) in seen:
        return
    seen.add(id(obj))
    config = getattr(obj, "units", None)
    if isinstance(config, UnitConfig):
        defaults = config.defaults
    children = _child_nodes(obj)
    if isinstance(obj, UnitInputs):
        for name, units, value in obj._unitless_inputs(defaults):
            yield MissingUnit(_join_path(path, name), units, value)
        children = chain(children, obj._unit_children())
    for name, child in children:
        yield from _walk_unitless(child, _join_path(path, name), defaults, seen)


def _child_nodes(obj: Any) -> Iterator[Tuple[str, Any]]:
    if isinstance(obj, Mapping):
        items = ((f"[{key!r}]", value) for key, value in obj.items())
    elif isinstance(obj, NamedList):
        items = (
            (f"[{_item_key(obj, index)!r}]", value) for index, value in enumerate(obj)
        )
    elif isinstance(obj, (list, tuple)):
        items = ((f"[{index}]", value) for index, value in enumerate(obj))
    elif _is_dataclass_instance(obj):
        items = (
            (item.name, getattr(obj, item.name, None))
            for item in fields(obj)
            if not item.name.startswith("_")
        )
    else:
        return
    for name, value in items:
        if isinstance(
            value, (Mapping, list, tuple, UnitInputs)
        ) or _is_dataclass_instance(value):
            yield name, value


def _item_key(items: NamedList, index: int) -> Any:
    """Return the item's name when it selects that item, else its index."""

    name = getattr(items[index], "name", None)
    if isinstance(name, str) and name and items[name] is items[index]:
        return name
    return index


def _is_dataclass_instance(value: Any) -> bool:
    return is_dataclass(value) and not isinstance(value, type)


def _join_path(path: str, name: str) -> str:
    if not path or name.startswith("["):
        return f"{path}{name}"
    return f"{path}.{name}"


_DIMENSION_REFERENCES = (
    ("length", "m"),
    ("time", "s"),
    ("frequency", "Hz"),
    ("velocity", "m/s"),
    ("slowness", "s/m"),
    ("density", "kg/m^3"),
    ("pressure", "Pa"),
    ("viscosity", "Pa*s"),
    ("force", "N"),
    ("moment", "N*m"),
    ("acceleration", "m/s^2"),
    ("temperature", "K"),
    ("compressibility", "1/Pa"),
    ("area", "m^2"),
    ("number density", "1/m^3"),
    ("conductivity", "S/m"),
    ("resistivity", "ohm*m"),
    ("permittivity", "F/m"),
    ("magnetic permeability", "H/m"),
    ("magnetic field", "T"),
    ("thermal conductivity", "W/m/K"),
)


def _dimension_name(units: str) -> str:
    """Name the physical dimension of ``units``, such as ``"velocity"``."""

    try:
        unit = ureg.Unit(units)
    except Exception:
        return "unknown"
    if unit.dimensionless:
        return "angle" if str(unit) in ("radian", "degree") else "dimensionless"
    for name, reference in _DIMENSION_REFERENCES:
        if unit.dimensionality == ureg.Unit(reference).dimensionality:
            return name
    text = str(unit.dimensionality)
    return text.replace(" ** ", "^").replace(" / ", "/").replace(" * ", "*")


_LIST_INDEX = re.compile(r"\[\d+\]")


def _value_summary(values: List[Any]) -> str:
    """Summarize values as one number, a ``min .. max`` range, or a count."""

    arrays: List[np.ndarray] = []
    for value in values:
        numbers = _numbers(value)
        if numbers is None:
            return ""
        arrays.append(numbers)
    if not arrays:
        return ""
    array: np.ndarray = np.concatenate(arrays)
    if array.size == 0:
        return ""
    if not np.any(array.imag):
        array = array.real
    if array.size == 1:
        return f"{array.item():.6g}"
    finite = array[np.isfinite(array)]
    if finite.size == 0 or np.iscomplexobj(finite):
        return f"{array.size} values"
    low, high = finite.min(), finite.max()
    return f"{low:.6g}" if low == high else f"{low:.6g} .. {high:.6g}"


def _numbers(value: Any) -> Optional[np.ndarray]:
    if isinstance(value, Mapping):
        value = value.get("value", list(value.values()))
    if _has_dataarray_values(value):
        value = value.values
    try:
        return np.ravel(np.asarray(value, dtype=complex))
    except (TypeError, ValueError):
        return None


def _caller_stacklevel() -> int:
    """Return the stack level of the first caller outside FrequenSolve."""

    level = 2
    frame: Optional[FrameType] = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__", "").startswith(
        "frequensolve"
    ):
        frame = frame.f_back
        level += 1
    return level
