"""Unit helpers for FrequenSolve authoring objects.

Pint quantities are accepted at API boundaries and serialized into the solver's
contract form: {"value": ..., "units": "..."}.

Dimensional inputs given as bare numbers are read in a default unit for their
dimension. One table, :data:`BUILTIN_DEFAULT_UNITS` (SI), gives the defaults;
``Project(units=...)`` replaces entries for every simulation of a project and
``simulation.units.defaults`` replaces them for one simulation. The SDK writes
each resolved value into the solver input with its units, so the solver never
guesses. :func:`check_units` finds bare numbers and names the unit each is read
in and where that unit came from; ``Project(missing_units=...)`` decides
whether submitting a job raises, warns, or accepts bare numbers whose units
nothing declared, which are read in the built-in table.
"""

from __future__ import annotations

import copy
import re
import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import chain
from numbers import Complex, Integral, Real
from os import PathLike
from types import FrameType, MappingProxyType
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
    "BUILTIN_DEFAULT_UNITS",
    "UnitDefaults",
    "default_units",
    "MissingUnit",
    "MissingUnits",
    "MissingUnitsError",
    "MissingUnitsWarning",
    "Q_",
    "UnitConfig",
    "UnitReport",
    "check_units",
    "contract_quantity",
    "contract_value",
    "is_quantity",
    "quantity_to_fs",
    "simulation_default_units",
    "simulation_unit_defaults",
    "unit_expression",
    "ureg",
    "using_unit_defaults",
    "value_and_units_to_fs",
    "writing_tagged_quantities",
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
            pint = _load_pint()
            # Quantities on the left must defer to symbolic field arithmetic.
            for name in ("property.PropertyExpression", "material_field.MaterialField"):
                pint.compat.upcast_type_map.setdefault(
                    "frequensolve.model." + name, None
                )
            self._registry = pint.UnitRegistry()
            self._registry.define("Eotvos = 1e-9 / second ** 2 = Eötvös")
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


# --- Default units ------------------------------------------------------------

BUILTIN_DEFAULT_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "length": "m",
        "time": "s",
        "frequency": "Hz",
        "mass": "kg",
        "velocity": "m/s",
        "slowness": "s/m",
        "density": "kg/m^3",
        "pressure": "Pa",
        "viscosity": "Pa*s",
        "force": "N",
        "moment": "N*m",
        "acceleration": "m/s^2",
        "temperature": "K",
        "compressibility": "1/Pa",
        "area": "m^2",
        "volume": "m^3",
        "wavenumber": "1/m",
        "number density": "1/m^3",
        "specific stiffness": "Pa/m",
        "conductivity": "S/m",
        "resistivity": "ohm*m",
        "permittivity": "F/m",
        "magnetic permeability": "H/m",
        "magnetic field": "T",
        "thermal conductivity": "W/m/K",
        "angle": "deg",
    }
)
"""Units a bare number is read in, by dimension, when nothing else is set.

The table is SI except for angles, which are degrees. ``Project(units=...)``
replaces entries for every simulation of a project and
``simulation.units.defaults`` replaces them for one simulation. Time and
frequency stay fixed (see :data:`FIXED_DIMENSIONS`).
"""

FIXED_DIMENSIONS = frozenset({"time", "frequency"})
"""Dimensions whose default unit cannot be changed.

Inputs in these dimensions are used as soon as they are given (time steps,
wavelets, sweeps), before the object knows its simulation, so a project or
simulation default could not reach them consistently. Give such inputs as
quantities, e.g. ``2 * u.ms``, to use other units.
"""

_DIMENSION_ALIASES = {
    "distance": "length",
    "speed": "velocity",
    "mass density": "density",
    "modulus": "pressure",
    "stress": "pressure",
    "permeability": "magnetic permeability",
}


def _canonical_dimension(key: Any) -> str:
    name = " ".join(str(key).strip().lower().replace("_", " ").split())
    return _DIMENSION_ALIASES.get(name, name)


def _unit_text(units: Any, name: str) -> str:
    """Return ``units`` (a string, Pint unit or unit quantity) as a unit expression."""

    if is_quantity(units):
        if units.magnitude != 1:
            raise ValueError(f"{name} must be a unit such as u.km, not {units!r}")
        units = units.units
    text = unit_expression(units)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name} must be a unit such as 'km' or u.km")
    try:
        ureg.Unit(text)
    except Exception as exc:
        raise ValueError(f"{name}: unknown unit {text!r}") from exc
    return text


def _checked_default(dimension: str, units: Any, name: str) -> str:
    """Validate a default unit for a named dimension and return its expression."""

    text = _unit_text(units, name)
    builtin = BUILTIN_DEFAULT_UNITS[dimension]
    unit, reference = ureg.Unit(text), ureg.Unit(builtin)
    if unit.dimensionality != reference.dimensionality:
        raise ValueError(
            f"{name}: {text!r} is not a {dimension} unit (like {builtin!r})"
        )
    if dimension in FIXED_DIMENSIONS and unit != reference:
        raise ValueError(
            f"{name}: the {dimension} default is fixed at {builtin!r}; give "
            f"{dimension} inputs as quantities to use {text!r}"
        )
    return text


def default_units_mapping(values: Any, name: str = "units") -> Dict[str, str]:
    """Validate a ``{dimension: units}`` mapping of default units.

    Args:
        values: Mapping of dimension names (see :data:`BUILTIN_DEFAULT_UNITS`;
            ``"modulus"`` and ``"stress"`` mean ``"pressure"``) to unit strings,
            Pint units or unit quantities, or ``None``.
        name: Name used in error messages.

    Returns:
        Mapping of canonical dimension names to unit expressions.

    Raises:
        TypeError: If ``values`` is not a mapping.
        ValueError: If a dimension is unknown, a unit does not match its
            dimension, or a fixed dimension is given another unit.
    """

    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError(
            f"{name} must map dimension names to units, e.g. "
            "{'length': 'km', 'velocity': 'km/s'}"
        )
    out: Dict[str, str] = {}
    for key, units in values.items():
        dimension = _canonical_dimension(key)
        if dimension not in BUILTIN_DEFAULT_UNITS:
            known = ", ".join(sorted(BUILTIN_DEFAULT_UNITS))
            raise ValueError(f"{name}: unknown dimension {key!r}; use one of {known}")
        out[dimension] = _checked_default(dimension, units, f"{name}[{key!r}]")
    return out


def _dimension_key(dimension: Any) -> Optional[str]:
    """Return the table name for a dimension name or a unit of that dimension."""

    name = _canonical_dimension(dimension)
    if name in BUILTIN_DEFAULT_UNITS:
        return name
    named = _dimension_name(str(dimension))
    return named if named in BUILTIN_DEFAULT_UNITS else None


def _si_units(units: str) -> str:
    """Return the SI base-unit expression of a unit outside the table."""

    try:
        return unit_expression(ureg.Quantity(1, units).to_base_units().units)
    except Exception:
        return units


@dataclass(frozen=True)
class UnitDefaults:
    """The default units in effect for one simulation.

    A bare number of a dimension is read in the simulation's default
    (``simulation.units.defaults``), else the project's (``Project(units=)``),
    else :data:`BUILTIN_DEFAULT_UNITS`. A simulation loaded from a file saved
    before this table existed reads its bare numbers in
    :data:`LEGACY_DEFAULT_UNITS` first, as the SDK and solver did then.

    Args:
        simulation: Defaults set on the simulation.
        project: Defaults set on the project.
        legacy: Units of a file saved before default units; they take
            precedence.
    """

    simulation: Mapping[str, Any] = field(default_factory=dict)
    project: Mapping[str, Any] = field(default_factory=dict)
    legacy: Mapping[str, Any] = field(default_factory=dict)

    def resolve(self, dimension: Any) -> Tuple[str, str]:
        """Return ``(units, source)`` for a dimension name or unit.

        ``source`` is ``"legacy"``, ``"simulation"``, ``"project"`` or
        ``"built-in"``.
        """

        name = _dimension_key(dimension)
        if name is None:
            return _si_units(str(dimension)), "built-in"
        for source, table in (
            ("legacy", self.legacy),
            ("simulation", self.simulation),
            ("project", self.project),
        ):
            for key, units in (table or {}).items():
                if units is not None and _canonical_dimension(key) == name:
                    where = f"{source} units[{key!r}]"
                    return _checked_default(name, units, where), source
        return BUILTIN_DEFAULT_UNITS[name], "built-in"

    def unit_for(self, dimension: Any) -> str:
        """Return the units a bare number of ``dimension`` is read in."""

        return self.resolve(dimension)[0]

    def source_for(self, dimension: Any) -> str:
        """Return where the default for ``dimension`` comes from."""

        return self.resolve(dimension)[1]

    def table(self) -> Dict[str, Tuple[str, str]]:
        """Return ``{dimension: (units, source)}`` for every dimension."""

        return {name: self.resolve(name) for name in BUILTIN_DEFAULT_UNITS}


_BUILTIN_DEFAULTS = UnitDefaults()

# How files saved before the default-units table read their bare numbers.
# The SDK and the solver then read bare lengths in km (model limits, depths,
# surfaces, mesh bounds and gradings, source and receiver coordinates, fiber
# lengths, receiver-array offsets, control and blend lengths), bare material
# properties in the solver's registered units, and bare authored angles in
# degrees. Fields that read bare numbers otherwise are rewritten with their
# units when such a file is loaded.
LEGACY_DEFAULT_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "length": "km",
        "velocity": "km/s",
        "slowness": "s/km",
        "density": "g/cm^3",
        "pressure": "GPa",
        "angle": "deg",
    }
)
_ACTIVE_DEFAULTS: ContextVar[Optional[UnitDefaults]] = ContextVar(
    "frequensolve_unit_defaults", default=None
)


def _as_unit_defaults(defaults: Any) -> UnitDefaults:
    if isinstance(defaults, UnitDefaults):
        return defaults
    if defaults is None:
        return active_unit_defaults()
    if callable(getattr(defaults, "unit_defaults", None)):
        return defaults.unit_defaults()
    return UnitDefaults(simulation=dict(defaults))


def active_unit_defaults() -> UnitDefaults:
    """Return the default units in effect, built-in outside any simulation."""

    return _ACTIVE_DEFAULTS.get() or _BUILTIN_DEFAULTS


@contextmanager
def using_unit_defaults(defaults: Any) -> Iterator[UnitDefaults]:
    """Read bare numbers with ``defaults`` inside the ``with`` block.

    Exports and unit checks put their simulation's defaults in scope. Helpers
    that consume a bare angle when called, such as
    :func:`~frequensolve.model.layered.surfaces.dipping_plane_2d` and
    :meth:`~frequensolve.seismic.transducers.CircularTransducerArray.acquisition`,
    read it in the defaults in scope then; wrap the call to use a project's::

        with fs.using_unit_defaults(project):
            depth = fs.dipping_plane_2d((0, 100), dip=0.1, x=x)

    Args:
        defaults: A :class:`Project`, simulation, :class:`UnitDefaults` or a
            mapping of dimension to units; ``None`` keeps the defaults already
            in effect.
    """

    resolved = _as_unit_defaults(defaults) if defaults is not None else None
    token = _ACTIVE_DEFAULTS.set(resolved or _ACTIVE_DEFAULTS.get())
    try:
        yield active_unit_defaults()
    finally:
        _ACTIVE_DEFAULTS.reset(token)


def default_units(dimension: Any) -> str:
    """Return the units a bare number of ``dimension`` is read in right now.

    Args:
        dimension: Dimension name such as ``"length"``, or a unit of it.

    Returns:
        Unit expression from the active simulation, its project, or
        :data:`BUILTIN_DEFAULT_UNITS`.
    """

    return active_unit_defaults().unit_for(dimension)


def simulation_unit_defaults(simulation: Any) -> UnitDefaults:
    """Return the default units bare numbers of ``simulation`` are read in.

    Args:
        simulation: A simulation (anything with ``unit_defaults()``), or
            ``None``.

    Returns:
        ``simulation.unit_defaults()`` (its ``units.defaults``, then its
        project's ``Project(units=...)``, then the built-in table), else the
        defaults in effect (:func:`active_unit_defaults`).
    """

    unit_defaults = getattr(simulation, "unit_defaults", None)
    if callable(unit_defaults):
        defaults = unit_defaults()
        if isinstance(defaults, UnitDefaults):
            return defaults
    return active_unit_defaults()


def simulation_default_units(simulation: Any, dimension: Any) -> str:
    """Return the units a bare number of ``dimension`` means in ``simulation``.

    Args:
        simulation: A simulation, or ``None`` for the defaults in effect.
        dimension: Dimension name such as ``"length"``, or a unit of it.

    Returns:
        Unit expression, e.g. ``"m"``, or ``"km"`` under
        ``Project(units={"length": "km"})``.
    """

    return simulation_unit_defaults(simulation).unit_for(dimension)


def _units_or_default(units: Any, dimension: str) -> str:
    """Return ``units`` as an expression, or the default for ``dimension``."""

    if units is None or (isinstance(units, str) and not units.strip()):
        return default_units(dimension)
    return unit_expression(units)


def _angle_in(value: Any, units: str, name: str) -> float:
    """Return a scalar angle in ``units``; a bare number is in the default angle.

    The default is the one in scope: the simulation's or project's while it
    exports or checks inputs, else :data:`BUILTIN_DEFAULT_UNITS` (degrees).
    """

    if isinstance(value, Mapping):
        if set(value) - {"value", "units"} or "value" not in value:
            raise ValueError(f"{name} requires a value/units mapping")
        value = Q_(value["value"], value.get("units") or default_units("angle"))
    if not is_quantity(value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a real angle")
        value = Q_(float(value), default_units("angle"))
    try:
        return float(value.to(units).magnitude)
    except Exception as exc:
        raise ValueError(f"{name} must be an angle") from exc


def _check_bare_units(
    dimension: str, assumed: Optional[str], what: str, fix: str
) -> None:
    """Reject inputs built from bare numbers read in another default unit.

    Helpers that consume a bare number when called (sampling a surface,
    expanding a motion) record the unit they read it in; exporting under a
    simulation whose default for that dimension differs raises.

    Args:
        dimension: Dimension name, such as ``"length"`` or ``"angle"``.
        assumed: Unit the bare numbers were read in, or ``None``.
        what: The object, for the message, such as ``"Surface 'top'"``.
        fix: What to redo, for the message, such as ``"sample the surface"``.
    """

    if not assumed:
        return
    current = default_units(dimension)
    if not np.isclose(float(Q_(1.0, assumed).to(current).magnitude), 1.0):
        noun = f"{dimension}s"
        raise ValueError(
            f"{what} was built from bare {noun} read in {assumed}, but this "
            f"simulation reads bare {noun} in {current}. Give the {noun} "
            f"units, or {fix} inside fs.using_unit_defaults(project)."
        )


def _check_bare_angle_units(assumed: Optional[str], what: str, fix: str) -> None:
    """Reject geometry built from bare angles read in another angle unit."""

    _check_bare_units("angle", assumed, what, fix)


def _with_units(value: Any, dimension: str, units: Any = None) -> Any:
    """Return a dimensional value in payload form, ``{"value", "units"}``.

    Quantities keep their units, mappings and DataArrays that carry units keep
    them, and bare numbers take ``units`` or the default for ``dimension``.
    ``None`` stays ``None``.
    """

    if value is None:
        return None
    if is_quantity(value):
        return quantity_to_fs(value)
    if isinstance(value, Mapping) and "value" in value:
        payload = _plain_value(value)
        if not payload.get("units"):
            payload["units"] = _units_or_default(units, dimension)
        return payload
    if _has_dataarray_values(value) and value.attrs.get("units"):
        return {"value": _plain_value(value.values), "units": value.attrs["units"]}
    if isinstance(value, (list, tuple)) and any(is_quantity(v) for v in value):
        target = _units_or_default(units, dimension)
        return {
            "value": [_plain_value(_magnitude_in(v, target, dimension)) for v in value],
            "units": target,
        }
    plain = value.values if _has_dataarray_values(value) else value
    return {"value": _plain_value(plain), "units": _units_or_default(units, dimension)}


# --- Contract-unit quantities -------------------------------------------------
#
# Some solver keys have a unit fixed by their contract: times in s, frequencies
# in Hz, fracture constants in SI. The SDK holds such values in that unit.
# Solvers advertising ``units.tagged_quantities`` read them as
# ``{"value", "units"}``; older solvers read only the bare number, so the tag is
# written only while :func:`writing_tagged_quantities` is active.

_TAGGED_QUANTITIES: ContextVar[Optional[bool]] = ContextVar(
    "frequensolve_tagged_quantities", default=None
)


@contextmanager
def writing_tagged_quantities(enabled: bool = True) -> Iterator[bool]:
    """Write contract-unit values as ``{"value", "units"}`` while active.

    Args:
        enabled: Whether the target solver reads the tagged form.
    """

    token = _TAGGED_QUANTITIES.set(bool(enabled))
    try:
        yield bool(enabled)
    finally:
        _TAGGED_QUANTITIES.reset(token)


@contextmanager
def _keeping_tagged_quantities(saved: bool) -> Iterator[bool]:
    """Write the form a file was last saved in, unless a caller chose one.

    Results are tied to the bytes of the inputs that produced them, so saving
    an unchanged document again must not switch its form.
    """

    chosen = _TAGGED_QUANTITIES.get()
    with writing_tagged_quantities(saved if chosen is None else chosen) as enabled:
        yield enabled


@contextmanager
def _each_in_saved_form() -> Iterator[None]:
    """Let every saved file keep its own form, whatever a running save chose."""

    token = _TAGGED_QUANTITIES.set(None)
    try:
        yield
    finally:
        _TAGGED_QUANTITIES.reset(token)


def tagged_quantities_enabled() -> bool:
    """Whether contract-unit values are written with their units right now."""

    return bool(_TAGGED_QUANTITIES.get())


def contract_quantity(value: Any, units: str) -> Any:
    """Return a value held in its contract unit as written for the solver.

    Args:
        value: Number, array or nested list already in ``units``; ``None``
            stays ``None``.
        units: The key's contract unit, such as ``"s"`` or ``"Hz"``.

    Returns:
        ``{"value": ..., "units": units}`` while tagged quantities are written,
        otherwise the plain value.
    """

    if value is None:
        return None
    plain = _plain_value(value)
    if not _TAGGED_QUANTITIES.get():
        return plain
    return {"value": plain, "units": units}


def _same_unit(left: Any, right: Any) -> bool:
    try:
        return bool(ureg.Unit(str(left)) == ureg.Unit(str(right)))
    except Exception:
        return False


def contract_value(value: Any, units: str, name: str = "value") -> Any:
    """Read a contract-unit payload value, bare or ``{"value", "units"}``.

    Args:
        value: Bare number or list (already in ``units``), a value/units
            mapping, or a Pint quantity.
        units: The key's contract unit.
        name: Name used in error messages.

    Returns:
        The plain number or (nested) list in ``units``.
    """

    if isinstance(value, Mapping) and "value" in value:
        extra = set(value) - {"value", "units"}
        if extra:
            raise ValueError(f"{name} has unexpected keys {sorted(extra)}")
        if not value.get("units"):
            return _plain_value(value["value"])
        if _same_unit(value["units"], units):
            # Already in the contract unit: keep the stored number as written,
            # so a saved, reloaded and resaved document is byte-identical.
            return _plain_value(value["value"])
        value = Q_(np.asarray(value["value"], dtype=float), value["units"])
    if is_quantity(value):
        try:
            return _plain_value(value.to(units).magnitude)
        except Exception as exc:
            raise ValueError(f"{name} must have units compatible with {units}") from exc
    return value


def contract_values(
    data: Mapping[str, Any], units: Mapping[str, str]
) -> Dict[str, Any]:
    """Return a copy of ``data`` with the listed keys read by :func:`contract_value`."""

    out = dict(data)
    for key, unit in units.items():
        if out.get(key) is not None:
            out[key] = contract_value(out[key], unit, key)
    return out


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
"""What submitting a job does with bare numbers whose units nothing declared.

The setting applies to :attr:`UnitReport.undeclared`: dimensional inputs given
as bare numbers in a dimension for which neither the simulation nor its
project sets a default, so they are read in :data:`BUILTIN_DEFAULT_UNITS`.
``"error"`` raises :class:`MissingUnitsError`, ``"warn"`` emits a
:class:`MissingUnitsWarning`, and ``"assume"`` accepts the built-in units.
Bare numbers read in a declared default pass, as do times and frequencies,
which are always seconds and hertz.
"""

MISSING_UNITS_DEFAULT: MissingUnits = "warn"
_MISSING_UNITS_CHOICES = ("error", "warn", "assume")


class MissingUnitsWarning(UserWarning):
    """Bare numbers are read in built-in units that nothing declared."""


class MissingUnitsError(ValueError):
    """Bare numbers would be read in undeclared built-in units under ``missing_units="error"``.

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


class _KnownInt(_Known, int):
    # Keeps an integer an integer, so a reloaded input is written as saved.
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
    if isinstance(value, Integral):
        return _KnownInt(value)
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

    ``_unit_inputs`` maps attribute names to the dimension of that input, a
    key of :data:`BUILTIN_DEFAULT_UNITS` such as ``"length"``. A bare number
    there is read in the default unit for that dimension, and
    :func:`check_units` reports it. When the object has a ``units`` attribute
    that is set, it gives all of them units. Objects that hold inputs outside
    their attributes record the bare ones with :func:`_assumed_inputs` in
    ``_assumed_units``.
    """

    _unit_inputs: ClassVar[Mapping[str, str]] = {}
    _honors_default_units: ClassVar[bool] = True
    _assumed_units: Tuple[Tuple[str, str, Any], ...] = ()

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        """Yield ``(attribute, assumed units, value)`` for bare-number inputs.

        Inputs recorded with :func:`_derived_inputs` are copies of inputs
        reported where they were authored, and are skipped while unchanged.

        Args:
            defaults: The enclosing simulation's :class:`UnitDefaults` (or a
                mapping of simulation defaults).
        """

        defaults = _as_unit_defaults(defaults)
        if getattr(self, "units", None) is not None:
            return
        derived = self.__dict__.get("_derived_unit_inputs", {})
        for name, dimension in self._unit_inputs.items():
            value = getattr(self, name, None)
            if name in derived and _same_numbers(value, derived[name]):
                continue
            if _is_unitless(value):
                yield name, defaults.unit_for(dimension), value
        for name, dimension, value in self._assumed_units:
            yield name, defaults.unit_for(dimension), value

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        """Yield ``(attribute, object)`` for inputs held outside public fields."""

        return iter(())


def _derived_inputs(obj: UnitInputs, *names: str) -> UnitInputs:
    """Mark ``obj``'s current ``names`` values as copies of reported inputs.

    A mesh generator built from a model's limits copies them; while the copy
    is unchanged, :func:`check_units` reports the limits on the model only.

    Returns:
        ``obj``, for chaining.
    """

    obj.__dict__["_derived_unit_inputs"] = {
        name: copy.deepcopy(getattr(obj, name, None)) for name in names
    }
    return obj


def _same_numbers(value: Any, reference: Any) -> bool:
    if is_quantity(value) or is_quantity(reference):
        return False  # derived copies are bare; a quantity is the user's
    try:
        return bool(
            np.array_equal(
                np.asarray(value, dtype=float), np.asarray(reference, dtype=float)
            )
        )
    except (TypeError, ValueError):
        return False


def _assumed_inputs(*inputs: Tuple[str, str, Any]) -> Tuple[Tuple[str, str, Any], ...]:
    """Return the ``(name, dimension, value)`` inputs given as bare numbers.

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
        source: Where ``assumed`` comes from: ``"simulation"``
            (``simulation.units.defaults``), ``"project"``
            (``Project(units=)``) or ``"built-in"`` (SI).
    """

    path: str
    assumed: str
    value: Any = field(default=None, repr=False, compare=False)
    source: str = field(default="built-in", compare=False)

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

    @property
    def undeclared(self) -> "UnitReport":
        """The inputs read in built-in units that nothing declared.

        These are bare numbers of a dimension for which neither the simulation
        nor its project sets a default, so they are read in
        :data:`BUILTIN_DEFAULT_UNITS`. Bare numbers read in a declared default
        or in a saved file's units are read as written, and times and
        frequencies are always seconds and hertz, so none of those are
        listed. The project's ``missing_units`` setting applies to these
        inputs only.
        """

        return UnitReport(
            tuple(
                item
                for item in self.missing
                if item.source == "built-in" and item.dimension not in FIXED_DIMENSIONS
            )
        )

    def likely_units(self) -> Dict[str, str]:
        """Return the older units the undeclared inputs look written in.

        Before FrequenSolve 0.10.0 bare numbers meant km, km/s, s/km, g/cm^3
        and GPa (:data:`LEGACY_DEFAULT_UNITS`). Read in SI instead, material
        properties written that way give wave speeds below 20 m/s,
        slownesses above 0.05 s/m, densities below 25 kg/m^3 and moduli
        below 1 kPa, which no rock or fluid has. A length alone cannot be
        judged, so lengths are listed only with speeds or slownesses that
        look like km/s or s/km.

        Returns:
            ``{dimension: units}``, such as ``{"length": "km", "velocity": "km/s"}``; empty when nothing looks out of place.
        """

        magnitudes: Dict[str, List[np.ndarray]] = {}
        for item in self.undeclared:
            dimension = item.dimension
            if dimension != "length" and not _MATERIAL_PATH.search(item.path):
                continue
            numbers = _numbers(item.value)
            if numbers is None:
                continue
            values = np.abs(numbers[np.isfinite(numbers)])
            if np.any(values > 0):
                magnitudes.setdefault(dimension, []).append(values[values > 0])
        likely: Dict[str, str] = {}
        for dimension, looks_older in _OLDER_UNIT_MAGNITUDES.items():
            if dimension in magnitudes and looks_older(
                np.concatenate(magnitudes[dimension])
            ):
                likely[dimension] = LEGACY_DEFAULT_UNITS[dimension]
        if "length" in magnitudes and {"velocity", "slowness"} & set(likely):
            likely = {"length": LEGACY_DEFAULT_UNITS["length"], **likely}
        return likely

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
        groups: Dict[Tuple[str, str, str], List[Any]] = {}
        for item in self.missing:
            key = (_LIST_INDEX.sub("[*]", item.path), item.assumed, item.source)
            groups.setdefault(key, []).append(item.value)
        rows = [("path", "expected", "assumed", "from", "values")] + [
            (path, _dimension_name(assumed), assumed, source, _value_summary(values))
            for (path, assumed, source), values in groups.items()
        ]
        count = len(rows) - 1
        noun = "input has" if count == 1 else "inputs have"
        setting = f' (missing_units="{policy}")' if policy else ""
        widths = [max(len(row[column]) for row in rows) for column in range(4)]
        lines = [f"{count} {noun} no units{setting}:"]
        for row in rows:
            cells = [cell.ljust(width) for cell, width in zip(row, widths)]
            lines.append("  " + "  ".join(cells + [row[4]]).rstrip())
        likely = self.likely_units()
        if likely:
            names = ", ".join(likely.values())
            declared = ", ".join(f"{key!r}: {units!r}" for key, units in likely.items())
            lines.append(
                f"These values look like {names}, the units bare numbers had "
                "before FrequenSolve 0.10.0. If they are, declare them: "
                f"fs.Project(..., units={{{declared}}})."
            )
        lines.append(
            "Give them units, e.g. 1500 * u.m / u.s with "
            "`from frequensolve.units import ureg as u`, or attrs['units'] on a DataArray."
        )
        lines.append(
            "Bare numbers are read in the simulation's units.defaults, else the "
            "project's Project(units={...}), else SI (built-in)."
        )
        if policy != "assume":
            lines.append('Project(missing_units="assume") accepts the built-in units.')
        return "\n".join(lines)

    def enforce(self, policy: MissingUnits) -> None:
        """Raise, warn, or do nothing about the :attr:`undeclared` inputs.

        Args:
            policy: ``"error"``, ``"warn"``, or ``"assume"``.

        Raises:
            MissingUnitsError: If ``policy`` is ``"error"`` and inputs are
                read in built-in units that nothing declared.
        """

        policy = missing_units_policy(policy)
        undeclared = self.undeclared
        if not undeclared or policy == "assume":
            return
        if policy == "error":
            raise MissingUnitsError(undeclared)
        warnings.warn(
            undeclared.table(policy),
            MissingUnitsWarning,
            stacklevel=_caller_stacklevel(),
        )


def check_units(obj: Any) -> UnitReport:
    """Find dimensional inputs given as bare numbers.

    Args:
        obj: Authoring object to check, such as a simulation or a job,
            including everything it contains.

    Returns:
        Report listing each input without units and the units assumed for it.
    """

    return UnitReport(tuple(_walk_unitless(obj, "", active_unit_defaults(), set())))


def _walk_unitless(
    obj: Any, path: str, defaults: UnitDefaults, seen: set
) -> Iterator[MissingUnit]:
    if id(obj) in seen:
        return
    seen.add(id(obj))
    config = getattr(obj, "units", None)
    if isinstance(config, UnitConfig):
        own = getattr(obj, "unit_defaults", None)
        defaults = (
            own()
            if callable(own)
            else UnitDefaults(
                simulation=config.defaults,
                project=defaults.project,
                legacy=defaults.legacy,
            )
        )
    with using_unit_defaults(defaults):
        children = _child_nodes(obj)
        if isinstance(obj, UnitInputs):
            for name, units, value in obj._unitless_inputs(defaults):
                source = defaults.source_for(units)
                yield MissingUnit(_join_path(path, name), units, value, source)
            children = chain(children, obj._unit_children())
        for name, child in list(children):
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


_DIMENSION_REFERENCES = tuple(
    item for item in BUILTIN_DEFAULT_UNITS.items() if item[0] != "angle"
)


def _dimension_name(units: str) -> str:
    """Name the physical dimension of ``units``, such as ``"velocity"``."""

    try:
        unit = ureg.Unit(units)
    except Exception:
        return "unknown"
    if unit.dimensionless:
        angles = ("radian", "degree", "arcminute", "arcsecond", "turn")
        return "angle" if str(unit) in angles else "dimensionless"
    for name, reference in _DIMENSION_REFERENCES:
        if unit.dimensionality == ureg.Unit(reference).dimensionality:
            return name
    text = str(unit.dimensionality)
    return text.replace(" ** ", "^").replace(" / ", "/").replace(" * ", "*")


_LIST_INDEX = re.compile(r"\[\d+\]")

# Material inputs: model and region properties and raw subdomain fields.
_MATERIAL_PATH = re.compile(r"(^|\.)(properties|fields)\[")

# Magnitudes, in SI, that no rock or fluid has but that values written in
# LEGACY_DEFAULT_UNITS take when read in SI (see UnitReport.likely_units).
_OLDER_UNIT_MAGNITUDES = {
    "velocity": lambda values: values.max() < 20.0,
    "slowness": lambda values: values.min() > 0.05,
    "density": lambda values: values.max() < 25.0,
    "pressure": lambda values: values.max() < 1.0e3,
}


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
