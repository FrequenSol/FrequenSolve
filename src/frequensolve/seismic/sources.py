"""Source geometry and source-encoding authoring helpers."""

from __future__ import annotations

import copy
import hashlib
import warnings
from dataclasses import dataclass, field
from numbers import Number
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    SupportsFloat,
    Tuple,
    Union,
    cast,
)

import h5py
import numpy as np
import xarray as xr

from frequensolve.geometry.frame import (
    CoordinateValue,
    Direction,
    _bare_coordinate_inputs,
    _coordinate_frame,
    _frame_of,
    _split_coordinate_quantities,
    _unit_dimension,
    coordinate_value_to_fs,
    direction_to_fs,
)
from frequensolve.seismic.convolution import ConvolutionFilters
from frequensolve.seismic.receivers import _first_quantity_units
from frequensolve.units import (
    UnitInputs,
    _as_unit_defaults,
    _scalar_in_units,
    contract_quantity,
    contract_value,
    default_units,
    is_quantity,
    unit_expression,
    ureg,
    value_and_units_to_fs,
)
from frequensolve.util.mixins import (
    ExportContext,
    ExtraFieldsMixin,
    merge_extra,
)

if TYPE_CHECKING:
    from frequensolve.seismic.receivers import ReceiverComponent

__all__ = [
    "Source",
    "SourceGroup",
    "RuptureSource",
    "CompoundSource",
    "PointSource",
    "GaussianSupport",
    "SourceGeometry",
    "SourceEncoding",
    "EncodedSource",
    "DistributedSource",
]


_EM_SOURCE_KINDS = {"electric_current", "magnetic_current", "magnetic_dipole"}
_SOURCE_KINDS = {
    *_EM_SOURCE_KINDS,
    "gradient",
    "scalar",
    "force",
    "vector",
    "tensor",
    "monopole",
    "dipole",
    "volume_injection",
    "pressure_monopole",
    "isotropic_moment",
}


def _canonical_source_kind(kind: str) -> str:
    """Compare source kinds without rewriting legacy catalogs on export."""
    return "force" if kind == "vector" else kind


def _effective_source_kind(basis: Mapping[str, Any], default: str) -> str:
    """Resolve a native mechanism's load kind without converting its basis or units."""
    kind = {
        "force": "force",
        "isotropic": "isotropic_moment",
        "moment_tensor": "tensor",
        "double_couple": "tensor",
        "clvd": "tensor",
        "microseismic": "tensor",
    }.get((basis.get("mechanism") or {}).get("type", ""))
    return _canonical_source_kind(basis.get("kind", default)) if kind is None else kind


def _path_to_fs(path: Optional[Union[str, Path]], ctx: Optional[ExportContext]) -> str:
    if path is None:
        raise ValueError("File-backed sources require a path before export")
    if ctx is None:
        return str(path)
    return str(ctx.relative_to_project(Path(path)))


_MECHANISM_ANGLE_KEYS = ("strike", "dip", "rake", "azimuth", "plunge")


def _mechanism_angle_levels(
    mechanism: Mapping[str, Any], path: str = ""
) -> Iterator[Tuple[str, Mapping[str, Any], Tuple[str, ...]]]:
    """Yield ``(path, mapping, unit keys)`` for each place that holds angles.

    The solver reads fault and axis angles from the mechanism itself, its
    ``axis`` mapping, and the ``dc``/``clvd`` parts of a microseismic mixture
    (and their ``axis``). A level's ``angle_units`` (inside ``axis`` also
    ``units``, which takes precedence) gives the units of its bare angles.
    """

    yield path, mechanism, ("angle_units",)
    axis = mechanism.get("axis")
    if isinstance(axis, Mapping):
        yield f"{path}axis.", axis, ("units", "angle_units")
    if path:
        return
    for part in ("dc", "clvd"):
        value = mechanism.get(part)
        if isinstance(value, Mapping):
            yield from _mechanism_angle_levels(value, f"{part}.")


def _is_bare_number(value: Any) -> bool:
    return isinstance(value, Number) and not isinstance(value, (bool, np.bool_))


def _level_angle_units(level: Mapping[str, Any], keys: Tuple[str, ...]) -> Any:
    return next((level[key] for key in keys if level.get(key) not in (None, "")), None)


def _solver_angle_unit(units: Any) -> Optional[str]:
    """Return ``"deg"``/``"rad"`` for units equal to them, else ``None``.

    Raises:
        ValueError: ``units`` is not an angle unit.
    """

    try:
        degrees = ureg.Quantity(1.0, unit_expression(units)).m_as("degree")
    except Exception as exc:
        raise ValueError(
            f"Mechanism angle units {unit_expression(units)!r} are not angle units"
        ) from exc
    if abs(degrees - 1.0) <= 1e-12:
        return "deg"
    if abs(degrees - 180.0 / np.pi) <= 1e-12 * 180.0 / np.pi:
        return "rad"
    return None


def _mechanism_angle_to_fs(value: Any, units: Any) -> Any:
    """Return one mechanism angle as ``{value, units}`` in degrees or radians."""

    quantity = ureg.Quantity(float(value), unit_expression(units))
    name = _solver_angle_unit(units)
    if name is None:
        return {"value": float(quantity.m_as("degree")), "units": "deg"}
    return {"value": float(quantity.magnitude), "units": name}


def _mechanism_to_fs(value: Any) -> Any:
    """Serialize a source mechanism with the units of its angles written.

    Pint angles become ``{value, units}``. Where bare strike, dip, rake,
    azimuth or plunge values sit without ``angle_units``, the default angle
    (degrees unless the project or simulation sets another) is written as
    ``angle_units``. Units the solver does not spell are converted to degrees.
    """

    if value is None:
        return None
    if isinstance(value, str):
        return {"type": value}
    if not isinstance(value, Mapping):
        return copy.deepcopy(value)
    payload = copy.deepcopy(dict(value))
    for _, level, keys in list(_mechanism_angle_levels(payload)):
        level = cast(Dict[str, Any], level)
        for key in _MECHANISM_ANGLE_KEYS:
            angle = level.get(key)
            if is_quantity(angle):
                angle = cast(Any, angle)
                level[key] = _mechanism_angle_to_fs(angle.magnitude, angle.units)
            elif isinstance(angle, Mapping) and "value" in angle:
                if angle.get("units"):
                    level[key] = _mechanism_angle_to_fs(angle["value"], angle["units"])
                else:
                    level[key] = angle["value"]  # bare: read in the level's units
        bare = [key for key in _MECHANISM_ANGLE_KEYS if _is_bare_number(level.get(key))]
        own = _level_angle_units(level, keys)
        if own is None and not bare:
            continue
        units = own if own is not None else default_units("angle")
        name = _solver_angle_unit(units)
        if name is None:
            for key in bare:
                level[key] = float(
                    ureg.Quantity(float(level[key]), unit_expression(units)).m_as(
                        "degree"
                    )
                )
            name = "deg"
        if own is None:
            level["angle_units"] = name
        else:
            for key in keys:
                if level.get(key) not in (None, ""):
                    level[key] = name
    return payload


def _bare_mechanism_angles(
    name: str, mechanism: Any, defaults: Any
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``check_units`` entries for mechanism angles given as bare numbers."""

    if not isinstance(mechanism, Mapping):
        return
    unit = _as_unit_defaults(defaults).unit_for("angle")
    for path, level, keys in _mechanism_angle_levels(mechanism):
        if _level_angle_units(level, keys) is not None:
            continue
        for key in _MECHANISM_ANGLE_KEYS:
            angle = level.get(key)
            if isinstance(angle, Mapping) and not angle.get("units"):
                angle = angle.get("value")
            if _is_bare_number(angle) and angle != 0:
                yield f"{name}.{path}{key}", unit, angle


def _source_direction_to_fs(value: Any) -> Any:
    """Serialize a direction against the acquisition source-basis schema."""

    if isinstance(value, Mapping) and "type" in value:
        value = Direction.from_fs(value)

    if isinstance(value, Direction):
        if value.system is not None:
            raise ValueError(
                "Source Direction values cannot include a coordinate system; "
                "express the direction in physical coordinates before export"
            )
        if value.extra:
            fields = ", ".join(sorted(value.extra))
            raise ValueError(
                "Source Direction values cannot include extension fields "
                f"({fields}); use a numeric vector or axis direction"
            )
        if value.type == "vector":
            if value.value is None:
                raise ValueError("Source Direction.vector requires a vector value")
            if value.axis is not None or value.components is not None:
                raise ValueError(
                    "Source Direction.vector cannot include axis or components"
                )
            return _source_direction_to_fs(
                value_and_units_to_fs(value.value, value.units)
            )
        if value.type == "coordinate_axis":
            if not value.axis:
                raise ValueError("Source Direction.axis_direction requires an axis")
            if (
                value.value is not None
                or value.units is not None
                or value.components is not None
            ):
                raise ValueError(
                    "Source axis directions cannot include value, units, or components"
                )
            return {"direction": value.axis}
        raise ValueError(
            f"Source Direction type {value.type!r} is not supported by "
            "fs-acquisition-2; use Direction.vector(...) or "
            "Direction.axis_direction(...)"
        )

    direction_payload = direction_to_fs(value)
    if isinstance(direction_payload, Mapping):
        payload = copy.deepcopy(dict(direction_payload))
        unknown = set(payload).difference({"direction", "value", "units"})
        if unknown:
            fields = ", ".join(sorted(unknown))
            raise ValueError(
                "Source direction mappings contain unsupported fields "
                f"({fields}); use {{'direction': <axis>}} or "
                "{'value': <vector>, 'units': <optional units>}"
            )
        has_axis = "direction" in payload
        has_value = "value" in payload
        if has_axis == has_value:
            raise ValueError(
                "Source direction mappings require exactly one of "
                "'direction' or 'value'"
            )
        if has_axis:
            if not isinstance(payload["direction"], str) or not payload["direction"]:
                raise ValueError("Source direction axis must be a non-empty string")
            if "units" in payload:
                payload["units"] = unit_expression(payload["units"])
            return payload

        normalized = value_and_units_to_fs(
            payload["value"],
            payload.get("units"),
        )
        if isinstance(normalized, Mapping):
            return copy.deepcopy(dict(normalized))
        payload = {"value": normalized}
        if "units" in direction_payload:
            payload["units"] = unit_expression(direction_payload["units"])
        return payload

    normalized = value_and_units_to_fs(direction_payload)
    if isinstance(normalized, Mapping):
        return copy.deepcopy(dict(normalized))
    try:
        numeric = np.asarray(normalized, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Source direction must be a numeric vector, Direction.vector(...), "
            "or Direction.axis_direction(...)"
        ) from exc
    if numeric.ndim != 1 or numeric.size == 0:
        raise ValueError("Source direction must be a non-empty numeric vector")
    return numeric.tolist()


def _source_direction_from_fs(value: Any) -> Any:
    """Load a source-schema direction without applying the generic shape."""

    if not isinstance(value, Mapping) or "type" in value:
        return Direction.from_fs(value)
    payload = copy.deepcopy(dict(value))
    allowed = {"direction", "value", "units"}
    has_axis = "direction" in payload
    has_value = "value" in payload
    if set(payload).issubset(allowed) and has_axis != has_value:
        return payload
    return Direction.from_fs(payload)


# Per-point basis fields the solver inherits from geometry defaults, as two groups.
_SHAPE_KEYS = ("kind", "mechanism", "direction", "units")
_SHAPE_TRIGGER_KEYS = ("kind", "mechanism", "direction")
_STRENGTH_KEYS = ("amplitude", "moment_magnitude")


def _source_basis_to_fs(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Serialize the source-basis fields defined by fs-acquisition-2."""

    payload = copy.deepcopy(dict(value))
    if "direction" in payload:
        payload["direction"] = _source_direction_to_fs(payload["direction"])
    if "amplitude" in payload:
        payload["amplitude"] = value_and_units_to_fs(payload["amplitude"])
    if "mechanism" in payload:
        payload["mechanism"] = _mechanism_to_fs(payload["mechanism"])
    return payload


def _basis_fields(
    *,
    kind: Optional[str] = None,
    direction: Any = None,
    amplitude: Any = None,
    mechanism: Any = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the source-basis fields as authored, not yet serialized.

    Bare mechanism angles stay bare here: they are read in the default angle
    of the simulation that exports them.
    """

    payload: Dict[str, Any] = {}
    if kind is not None:
        payload["kind"] = kind
    if direction is not None:
        payload["direction"] = copy.deepcopy(direction)
    if amplitude is not None:
        payload["amplitude"] = copy.deepcopy(amplitude)
    if mechanism is not None:
        payload["mechanism"] = copy.deepcopy(mechanism)
    if extra:
        payload.update(copy.deepcopy(dict(extra)))
    return payload


def _basis_to_fs(**fields: Any) -> Dict[str, Any]:
    return _source_basis_to_fs(_basis_fields(**fields))


def _source_kind(kind: str) -> str:
    value = str(kind).strip().lower()
    if value not in _SOURCE_KINDS:
        choices = ", ".join(sorted(_SOURCE_KINDS))
        raise ValueError(f"Unsupported source kind {kind!r}. Use one of: {choices}.")
    return value


def _coordinate_rows(
    coords: Any,
    *,
    units: Optional[Any] = None,
    system: Optional[str] = None,
) -> List[Any]:
    extra: Dict[str, Any] = {}
    frame = None
    if isinstance(coords, CoordinateValue):
        if units is None:
            units = coords.units
        if system is None:
            system = coords.system
        extra = copy.deepcopy(coords.extra)
        frame = coords.__dict__.get("_frame")
        coords = coords.value
    system, frame = _coordinate_frame(system, frame)
    values, units = _coordinate_matrix(coords, units, _frame_of(system, frame))

    rows: List[Any] = []
    for row in values:
        value = row.tolist()
        if units is not None or system is not None or extra:
            rows.append(
                _framed(
                    CoordinateValue(
                        value,
                        units=copy.copy(units),
                        system=system,
                        extra=copy.deepcopy(extra),
                    ),
                    frame,
                )
            )
        else:
            rows.append(value)
    return rows


def _coordinate_matrix(
    coords: Any, units: Any = None, frame: Any = None
) -> Tuple[np.ndarray, Any]:
    """Return source coordinates as an ``(n, dim)`` matrix and their units.

    Pint quantities keep one unit per component where they differ in
    dimension or the system has angle axes (see
    :func:`frequensolve.seismic.receivers._split_coordinate_quantities`).
    """

    try:
        values, units = _split_coordinate_quantities(coords, units, frame)
    except (TypeError, ValueError) as exc:
        if _first_quantity_units(coords) is not None:
            raise
        raise ValueError("source coordinates must have shape (n, dim)") from exc
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError("source coordinates must have shape (n, dim)")
    return values, units


def _framed(value: CoordinateValue, frame: Any) -> CoordinateValue:
    """Keep the coordinate system ``value`` was made in for its export."""

    if frame is not None:
        value.__dict__["_frame"] = frame
    return value


def _convert_coordinate_units(
    values: np.ndarray, units: Any, target: Any
) -> np.ndarray:
    """Convert coordinate components from ``units`` to ``target`` units.

    Both are one unit or one entry per component; ``None`` entries (bare
    components) must meet ``None``.
    """

    count = values.shape[-1]

    def entries(spec: Any) -> List[Any]:
        if isinstance(spec, (list, tuple)):
            if len(spec) != count:
                raise ValueError("coordinate units must be one per component")
            return list(spec)
        return [spec] * count

    out = np.array(values, dtype=float)
    for k, (have, want) in enumerate(zip(entries(units), entries(target))):
        if (have is None) != (want is None):
            raise ValueError("bare and unit-tagged coordinates cannot be combined")
        if have is not None:
            out[..., k] = ureg.Quantity(out[..., k], unit_expression(have)).m_as(
                unit_expression(want)
            )
    return out


def _one_coordinate_unit(
    units: Any, system: Any, frame: Any = None, *, what: str
) -> str:
    """Return the single coordinate unit a solver reader takes.

    Some readers take one unit, which the solver applies to the length axes;
    angles are read in the coordinate system's ``angle_units``. A list must
    give one length unit and, on angle axes, the system's angle units.

    Raises:
        ValueError: The units cannot be written as one unit.
    """

    resolved = _frame_of(system, frame)
    if not isinstance(units, (list, tuple)):
        text = unit_expression(units)
        if resolved is not None and resolved.has_angles():
            if _unit_dimension(text) != "length":
                raise ValueError(
                    f"{what} units {text!r} must be a length unit; angles in "
                    f"coordinate system {resolved.name!r} are read in its "
                    f"angle_units ({resolved.bare_angle_units()!r})"
                )
        return text
    dims = None if resolved is None else resolved.component_dims(len(units))
    lengths = set()
    for k, entry in enumerate(units):
        if entry is None:
            continue
        text = unit_expression(entry)
        if resolved is not None and dims is not None and dims[k] == "angle":
            angle = resolved.bare_angle_units()
            if (
                _unit_dimension(text) != "angle"
                or abs(ureg.Quantity(1.0, text).m_as(angle) - 1.0) > 1e-12
            ):
                raise ValueError(
                    f"{what} reads one coordinate unit; angles in coordinate "
                    f"system {resolved.name!r} must be in its angle_units "
                    f"({angle!r}), got {text!r}"
                )
            continue
        lengths.add(text)
    if len(lengths) > 1:
        raise ValueError(f"{what} reads one coordinate unit; got {sorted(lengths)}")
    return lengths.pop() if lengths else default_units("length")


def _in_one_length_unit(
    values: np.ndarray, units: Any, system: Any, frame: Any = None
) -> Tuple[np.ndarray, str]:
    """Express coordinates in one length unit and the system's angle units.

    Returns the converted values and the length unit, the form of readers
    that take one unit (angles are read in the system's ``angle_units``).
    """

    resolved = _frame_of(system, frame)
    count = values.shape[-1]
    dims = None if resolved is None else resolved.component_dims(count)
    if resolved is None or dims is None or "angle" not in dims:
        if isinstance(units, (list, tuple)):
            present = [entry for entry in units if entry is not None]
            one = unit_expression(present[0]) if present else default_units("length")
            filled = [one if entry is None else entry for entry in units]
            return _convert_coordinate_units(values, filled, one), one
        return values, (
            unit_expression(units) if units is not None else default_units("length")
        )
    listed = isinstance(units, (list, tuple))
    given = (
        list(units)
        if listed
        else [
            units if units is not None and _unit_dimension(units) == dim else None
            for dim in dims
        ]
    )
    angle = resolved.bare_angle_units()
    lengths = [entry for entry, dim in zip(given, dims) if dim == "length" and entry]
    length = unit_expression(lengths[0]) if lengths else default_units("length")
    source = [
        entry if entry is not None else (angle if dim == "angle" else length)
        for entry, dim in zip(given, dims)
    ]
    target = [angle if dim == "angle" else length for dim in dims]
    return _convert_coordinate_units(values, source, target), length


def _reference_rows(values: Any, n_fields: int) -> List[Any]:
    if values is None:
        return [None] * n_fields
    rows = _coordinate_rows(values)
    if len(rows) == 1 and n_fields == 1:
        return rows
    if len(rows) != n_fields:
        raise ValueError("reference_coordinates must have one row per encoded field")
    return rows


def _as_source_point(value: Union["PointSource", Mapping[str, Any]]) -> "PointSource":
    if isinstance(value, PointSource):
        return value
    if isinstance(value, Mapping):
        return PointSource.from_fs(value)
    raise TypeError(f"Cannot convert {type(value).__name__} to PointSource")


def _source_names(names: Optional[Iterable[str]], n_sources: int) -> List[str]:
    if names is None:
        return [f"source_{index:06d}" for index in range(1, n_sources + 1)]
    values = [str(name) for name in names]
    if len(values) != n_sources:
        raise ValueError(f"names must have exactly {n_sources} entries")
    if len(set(values)) != len(values):
        raise ValueError("source names must be unique")
    if any(not name for name in values):
        raise ValueError("source names must be non-empty")
    return values


def _complex_to_fs(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        real = float(value.real)
        imag = float(value.imag)
    elif isinstance(value, Number) and not isinstance(value, (bool, np.bool_)):
        real = float(cast(SupportsFloat, value))
        imag = 0.0
    else:
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if not (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(
                isinstance(item, Number) and not isinstance(item, (bool, np.bool_))
                for item in value
            )
        ):
            raise TypeError(f"Invalid source-encoding coefficient {value!r}")
        real = float(value[0])
        imag = float(value[1])
    if not np.isfinite(real) or not np.isfinite(imag):
        raise ValueError("source-encoding coefficients must be finite")
    return real if imag == 0.0 else [real, imag]


def _source_coefficient_array(values: Any, *, ndim: int, label: str) -> np.ndarray:
    """Normalize dense source coefficients with vectorized validation."""

    if isinstance(values, xr.DataArray):
        values = values.data
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a numeric array")
    try:
        authored = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a numeric array") from exc
    if authored.dtype.kind not in {"i", "u", "f", "c"}:
        raise TypeError(f"{label} must be a numeric array")

    if authored.ndim == ndim + 1 and authored.shape[-1] == 2:
        result = np.asarray(authored[..., 0], dtype=np.complex64)
        result.imag = np.asarray(authored[..., 1], dtype=np.float32)
    elif authored.ndim == ndim:
        result = np.asarray(authored, dtype=np.complex64)
    else:
        shape = "vector" if ndim == 1 else "matrix"
        raise ValueError(f"{label} must be a {shape}")

    if result.size == 0:
        raise ValueError(f"{label} must not be empty")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must be finite")
    return result


def _complex_value(value: Any) -> complex:
    """Return one source-encoding coefficient as a complex scalar."""

    serialized = _complex_to_fs(value)
    if isinstance(serialized, list):
        return complex(serialized[0], serialized[1])
    return complex(serialized)


def _coefficient_abs(value: Any) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return abs(value)
    if isinstance(value, Number):
        return abs(float(cast(SupportsFloat, value)))
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return abs(complex(value[0], value[1]))
    return abs(complex(value))


def _coordinate_array(value: Any) -> np.ndarray:
    """Return one numeric coordinate vector without its metadata."""

    if isinstance(value, CoordinateValue):
        value = value.value
    if is_quantity(value):
        value = value.magnitude
    result = np.asarray(value, dtype=float)
    if result.ndim == 2 and len(result) == 1:
        result = result[0]
    if result.ndim != 1 or result.size == 0:
        raise ValueError("Source reference coordinates must be a single vector")
    return result


def _replace_leading_coordinates(value: Any, values: np.ndarray) -> Any:
    """Return ``value`` with its leading components replaced by ``values``.

    Units (a Pint quantity) and :class:`CoordinateValue` metadata are kept;
    ``values`` are magnitudes in those units.
    """

    if isinstance(value, CoordinateValue):
        return CoordinateValue(
            _replace_leading_coordinates(value.value, values),
            units=value.units,
            system=value.system,
            extra=copy.deepcopy(value.extra),
        )
    units = value.units if is_quantity(value) else None
    magnitude = value.magnitude if units is not None else value
    array = np.array(magnitude, dtype=np.float64).reshape(-1)
    if values.size > array.size:
        raise ValueError(
            f"source point has {array.size} coordinates; got {values.size}"
        )
    array[: values.size] = values
    if units is not None:
        return ureg.Quantity(array, units)
    return array.tolist()


def _coordinate_array_with_metadata(
    value: Any,
) -> tuple[np.ndarray, Optional[Any], Optional[str]]:
    """Return one coordinate vector in its declared units and system."""

    units = None
    system = None
    frame = None
    if isinstance(value, CoordinateValue):
        units = value.units
        system = value.system
        frame = value.__dict__.get("_frame")
        value = value.value
    system, frame = _coordinate_frame(system, frame)
    coordinates, units = _split_coordinate_quantities(
        value, units, _frame_of(system, frame)
    )
    if coordinates.ndim == 2 and len(coordinates) == 1:
        coordinates = coordinates[0]
    if coordinates.ndim != 1 or coordinates.size == 0:
        raise ValueError("Source reference coordinates must be a single vector")
    return coordinates, units, system


def _coordinates_with_units(value: Any) -> Any:
    """Serialize point coordinates with units; bare values use the default length."""

    payload = coordinate_value_to_fs(value)
    if isinstance(payload, Mapping) and "value" in payload:
        payload = dict(payload)
        if not payload.get("units"):
            payload["units"] = default_units("length")
        return payload
    return {"value": payload, "units": default_units("length")}


def _hdf5_dataset_has_units(file: Any, dataset: Optional[str]) -> Optional[bool]:
    """Return whether a local coordinate dataset has a units attribute.

    ``None`` means the file cannot be read here.
    """

    try:
        path = Path(file)
        if not path.is_file() or not dataset:
            return None
        with h5py.File(path, "r") as h5:
            if dataset not in h5:
                return None
            return "units" in h5[dataset].attrs
    except (OSError, TypeError, ValueError):
        return None


def _source_coordinate_matrix(
    values: Sequence[Any],
) -> tuple[np.ndarray, Optional[Any], Optional[str]]:
    """Normalize source points to one compatible unit and coordinate system."""

    if not values:
        return np.empty((0, 0), dtype=float), None, None
    first, target_units, target_system = _coordinate_array_with_metadata(values[0])
    rows = [first]
    target_system_key = target_system or "global"
    for value in values[1:]:
        coordinates, units, system = _coordinate_array_with_metadata(value)
        if (system or "global") != target_system_key:
            raise ValueError(
                "Source points must use one coordinate system before an "
                "encoded-field reference can be computed"
            )
        if (units is None) != (target_units is None):
            raise ValueError(
                "Source points must all declare compatible coordinate units "
                "before an encoded-field reference can be computed"
            )
        if target_units is not None:
            try:
                coordinates = _convert_coordinate_units(
                    coordinates, units, target_units
                )
            except Exception as exc:
                raise ValueError(
                    "Source points must use compatible coordinate units before "
                    "an encoded-field reference can be computed"
                ) from exc
        if coordinates.shape != first.shape:
            raise ValueError("Source points must use one coordinate dimension")
        rows.append(np.asarray(coordinates, dtype=float))
    return np.asarray(rows, dtype=float), target_units, target_system


def _acoustic_reciprocal_receiver(
    kinds: Iterable[str | None], *, physics: str, name: str, units: str
) -> ReceiverComponent:
    """Define the ideal measurement paired with acoustic volume-rate monopoles."""
    from frequensolve.seismic.receivers import ReceiverComponent
    from frequensolve.units import ureg

    if str(physics).strip().lower() != "acoustic":
        raise ValueError(
            "Reciprocal receiver definitions currently support acoustic volume_injection only"
        )
    if any(kind != "volume_injection" for kind in kinds):
        raise ValueError(
            "A pressure reciprocal receiver requires explicit volume_injection sources"
        )
    if not ureg.Unit(units).is_compatible_with(ureg.Pa):
        raise ValueError("An acoustic reciprocal receiver requires pressure units")
    return ReceiverComponent(name=name, field="pressure", units=units)


@dataclass(frozen=True)
class GaussianSupport:
    """Compact isotropic Gaussian support, integrated and normalized by Sauce.

    ``sigma`` is a physical length. The radial Gaussian tapers smoothly to zero
    at one sigma; ``cutoff`` is fixed at 1. ``surface`` selects
    a named exterior mesh surface; otherwise this is a volume source. The
    authored amplitude is the total integrated strength, including when clipped.
    Sampling resolves the source width by default; set ``tolerance`` explicitly
    to request adaptive quadrature.
    """

    sigma: Any
    cutoff: float = 1.0
    boundary: str = "truncate_renormalize"
    surface: Optional[str] = None
    tolerance: Optional[float] = None

    def __post_init__(self) -> None:
        sigma = value_and_units_to_fs(self.sigma)
        if not isinstance(sigma, Mapping) or not sigma.get("units"):
            raise ValueError("GaussianSupport.sigma requires a length with units")
        value = np.asarray(
            ureg.Quantity(sigma["value"], sigma["units"]).to("m").magnitude
        )
        if value.ndim != 0 or not np.isfinite(value) or value <= 0:
            raise ValueError(
                "GaussianSupport.sigma must be a finite positive scalar length"
            )
        if not np.isfinite(self.cutoff) or self.cutoff != 1:
            raise ValueError("GaussianSupport.cutoff must be 1 (one-sigma support)")
        if self.boundary not in {"truncate_renormalize", "reject"}:
            raise ValueError(
                "GaussianSupport.boundary must be truncate_renormalize or reject"
            )
        if self.tolerance is not None and (
            not np.isfinite(self.tolerance) or not 1e-7 < self.tolerance <= 1e-2
        ):
            raise ValueError("GaussianSupport.tolerance must be > 1e-7 and <= 1e-2")
        if self.surface is not None and (
            not isinstance(self.surface, str) or not self.surface.strip()
        ):
            raise ValueError(
                "GaussianSupport.surface must be a nonempty mesh surface name"
            )

        if self.surface is not None and self.boundary == "reject":
            raise ValueError("Gaussian surface supports require truncate_renormalize")

    def to_fs(self) -> Dict[str, Any]:
        return {
            "type": "gaussian",
            "sigma": value_and_units_to_fs(self.sigma),
            "cutoff": float(self.cutoff),
            "boundary": self.boundary,
            **(
                {"tolerance": float(self.tolerance)}
                if self.tolerance is not None
                else {}
            ),
            **({"surface": self.surface} if self.surface is not None else {}),
        }

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "GaussianSupport":
        payload = dict(data)
        if payload.pop("type", None) != "gaussian":
            raise ValueError("Unsupported spatial source support")
        return cls(**payload)


@dataclass(init=False)
class PointSource(UnitInputs, ExtraFieldsMixin):
    """One physical emitter, with optional acquisition-owned motion and waveform.

    ``motion`` is a Cartesian metre/second ``Motion``. ``time_function`` sets this
    emitter's waveform; authored source programs sum into one coherent RHS.
    For stationary frequency emission, set ``emission_window=(start, end)``
    and ``quadrature_dt`` in seconds or as Pint quantities. Sampled waveforms
    can use their recording interval for quadrature.
    Bare coordinates are read in the simulation's default length (metres
    unless the project or simulation sets another).
    """

    _unit_inputs = {
        "coordinates": "length",
        "emission_window": "time",
        "quadrature_dt": "time",
    }

    coordinates: Any
    name: Optional[str] = None
    kind: Optional[str] = None
    direction: Optional[Any] = None
    domain: Optional[int] = None
    amplitude: Optional[Any] = None
    mechanism: Optional[Any] = None
    support: Optional[GaussianSupport] = None
    motion: Any = None
    time_function: Any = None
    emission_window: tuple[float, float] | None = None
    quadrature_dt: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name_or_coordinates: Any = None,
        coordinates: Any = None,
        *,
        name: Optional[str] = None,
        coords: Any = None,
        kind: Optional[str] = None,
        direction: Optional[Any] = None,
        domain: Optional[int] = None,
        amplitude: Optional[Any] = None,
        mechanism: Optional[Any] = None,
        support: Optional[GaussianSupport] = None,
        motion: Any = None,
        time_function: Any = None,
        emission_window: Optional[Sequence[Any]] = None,
        quadrature_dt: Any = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        extra_fields = copy.deepcopy(dict(extra or {}))
        if domain is None and "domain" in extra_fields:
            domain = extra_fields.pop("domain")
        if coords is not None:
            if coordinates is not None:
                raise TypeError("Use either coords or coordinates, not both")
            coordinates = coords
        legacy_kind_positional = (
            coordinates is not None
            and kind is None
            and isinstance(name_or_coordinates, str)
            and name_or_coordinates.strip().lower() in _SOURCE_KINDS
        )
        if legacy_kind_positional:
            kind = name_or_coordinates
            name_or_coordinates = None
            if name is None:
                name = "point"

        if coordinates is None:
            if name_or_coordinates is None:
                raise TypeError("PointSource requires coordinates")
            coordinates = name_or_coordinates
        elif name_or_coordinates is not None:
            if name is not None:
                raise TypeError("PointSource name was supplied twice")
            name = str(name_or_coordinates)

        self.coordinates = coordinates
        self.name = name
        self.kind = _source_kind(kind) if kind is not None else None
        self.direction = direction
        self.domain = None if domain is None else int(domain)
        self.amplitude = amplitude
        self.mechanism = mechanism
        self.support = (
            GaussianSupport.from_fs(support)
            if isinstance(support, Mapping)
            else support
        )
        if self.support is not None and not isinstance(self.support, GaussianSupport):
            raise TypeError("support must be GaussianSupport")
        from frequensolve.simulation.source_motion import Motion
        from frequensolve.simulation.time import TimeFunction

        motion = extra_fields.pop("motion", motion)
        time_function = extra_fields.pop("time_function", time_function)
        emission_window = extra_fields.pop("emission_window", emission_window)
        quadrature_dt = extra_fields.pop("quadrature_dt", quadrature_dt)
        self.motion = Motion.from_fs(motion) if isinstance(motion, Mapping) else motion
        self.time_function = (
            TimeFunction.from_fs(time_function)
            if isinstance(time_function, Mapping)
            else time_function
        )
        if self.motion is not None and not isinstance(self.motion, Motion):
            raise TypeError("PointSource.motion must be Motion")
        if self.time_function is not None and not isinstance(
            self.time_function, TimeFunction
        ):
            raise TypeError("PointSource.time_function must be TimeFunction")
        self.emission_window = None
        self.quadrature_dt = None
        if emission_window is not None or quadrature_dt is not None:
            if self.motion is not None or self.time_function is None:
                raise ValueError(
                    "emission_window and quadrature_dt on PointSource require "
                    "a stationary source with a time_function"
                )
        if emission_window is not None:
            if len(emission_window) != 2:
                raise ValueError("emission_window requires an increasing pair")
            start, end = (
                _scalar_in_units(value, "s", "emission_window")
                for value in emission_window
            )
            if start >= end:
                raise ValueError("emission_window requires an increasing pair")
            self.emission_window = (start, end)
        if quadrature_dt is not None:
            self.quadrature_dt = _scalar_in_units(quadrature_dt, "s", "quadrature_dt")
            if self.quadrature_dt <= 0:
                raise ValueError("quadrature_dt must be positive")
        self._init_extra(extra_fields, **kwargs)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "PointSource":
        payload = copy.deepcopy(dict(data))
        coordinates = CoordinateValue.from_fs(payload.pop("coordinates"))
        direction = (
            _source_direction_from_fs(payload.pop("direction"))
            if "direction" in payload
            else None
        )
        payload.pop("frame", None)
        return cls(
            coordinates=coordinates,
            name=payload.pop("name", None),
            kind=payload.pop("kind", None),
            direction=direction,
            domain=payload.pop("domain", None),
            amplitude=payload.pop("amplitude", None),
            mechanism=payload.pop("mechanism", None),
            support=payload.pop("support", None),
            extra=payload,
        )

    def reciprocal_receiver(
        self, *, physics: str, name: str = "p", units: str = "Pa"
    ) -> ReceiverComponent:
        """Return the ideal pressure component paired with explicit volume injection.

        This defines the per-unit-source measurement, without copying source
        strength, signatures, or instrument transfer functions. It does not
        construct or execute a reciprocal survey.
        """
        if self.mechanism is not None:
            raise ValueError(
                "A volume_injection reciprocal receiver cannot use a moment/force mechanism"
            )
        return _acoustic_reciprocal_receiver(
            [self.kind], physics=physics, name=name, units=units
        )

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        for name, units, value in super()._unitless_inputs(defaults):
            # A CoordinateValue reports its components itself.
            if name != "coordinates" or not isinstance(
                self.coordinates, CoordinateValue
            ):
                yield name, units, value
        yield from _bare_mechanism_angles("mechanism", self.mechanism, defaults)

    def to_fs(
        self,
        ctx: Optional[ExportContext] = None,
        *,
        include_domain: bool = True,
    ) -> Dict[str, Any]:
        payload = {
            **({"name": self.name} if self.name is not None else {}),
            **({"motion": self.motion.to_fs()} if self.motion is not None else {}),
            **(
                {"emission_window": list(self.emission_window)}
                if self.emission_window is not None
                else {}
            ),
            **(
                {"quadrature_dt": self.quadrature_dt}
                if self.quadrature_dt is not None
                else {}
            ),
            **(
                {"time_function": self.time_function.to_fs()}
                if self.time_function is not None
                else {}
            ),
            "coordinates": _coordinates_with_units(self.coordinates),
            **_basis_to_fs(
                kind=_source_kind(self.kind) if self.kind is not None else None,
                direction=self.direction,
                amplitude=self.amplitude,
                mechanism=self.mechanism,
            ),
            **(
                {"domain": self.domain}
                if include_domain and self.domain is not None
                else {}
            ),
        }
        if self.support is not None:
            if "footprint" in self.extra:
                raise ValueError("Use support or footprint, not both")
            payload["support"] = self.support.to_fs()
        return merge_extra(payload, self.extra, "PointSource")


_POINT_BASIS_ATTRIBUTES = ("kind", "direction", "amplitude", "mechanism")


def _point_basis(point: PointSource, key: str) -> Any:
    """Return a point's own source-basis field, or ``None``."""

    if key in _POINT_BASIS_ATTRIBUTES and getattr(point, key) is not None:
        return getattr(point, key)
    return point.extra.get(key)


def _set_point_basis(point: PointSource, key: str, value: Any) -> None:
    """Set (or, for ``None``, clear) a point's own source-basis field."""

    point.extra.pop(key, None)
    if key in _POINT_BASIS_ATTRIBUTES:
        if key == "kind" and value is not None:
            value = _source_kind(value)
        setattr(point, key, value)
    elif value is not None:
        point.extra[key] = value


@dataclass
class _InlineSourceGeometry:
    sources: List[PointSource]


@dataclass
class _BulkSourceGeometry:
    coordinates: np.ndarray
    names: Optional[List[str]] = None
    directions: Optional[np.ndarray] = None
    units: Optional[Any] = None
    system: Optional[str] = None
    coordinate_extra: Dict[str, Any] = field(default_factory=dict)
    # The coordinate system the points were made in, when it was given.
    frame: Any = field(default=None, repr=False, compare=False)

    def coordinate_value(self, row: np.ndarray) -> Any:
        """Return one stored point with its units, system and extra fields."""

        coordinates: Any = row.tolist()
        if self.units is None and self.system is None and not self.coordinate_extra:
            return coordinates
        return _framed(
            CoordinateValue(
                coordinates,
                units=copy.copy(self.units),
                system=self.system,
                extra=copy.deepcopy(self.coordinate_extra),
            ),
            self.frame,
        )


@dataclass
class _HDF5SourceGeometry:
    file: Union[str, Path]
    dataset: str
    names_dataset: Optional[str] = None
    system: Optional[str] = None
    units: Optional[Any] = None
    count: Optional[int] = None


@dataclass
class _SPSSourceGeometry:
    source_file: Union[str, Path]
    system: Optional[str] = None
    units: Optional[Any] = None
    count: Optional[int] = None


SourceGeometryStorage = Union[
    _InlineSourceGeometry,
    _BulkSourceGeometry,
    _HDF5SourceGeometry,
    _SPSSourceGeometry,
]


@dataclass(init=False)
class SourceGeometry(UnitInputs, ExtraFieldsMixin):
    """Physical source catalog with one concrete storage representation.

    Use ``kind="force"`` for a point force along ``direction``. The compatibility
    alias ``"vector"`` has the same units and loading. Export keeps the supplied
    spelling so existing catalogs can still target older solvers.
    """

    kind: str
    name: Optional[str]
    domain: Optional[int]
    defaults: Dict[str, Any]
    extra: Dict[str, Any]
    _storage: SourceGeometryStorage

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        defaults = _as_unit_defaults(defaults)
        storage = self._storage
        if isinstance(storage, _BulkSourceGeometry):
            yield from _bare_coordinate_inputs(
                "coordinates",
                storage.coordinates,
                storage.units,
                storage.system,
                defaults,
                storage.frame,
            )
        elif self._file_coordinates_unitless():
            # File coordinates without units are written in the default length.
            name = "file" if isinstance(storage, _HDF5SourceGeometry) else "source_file"
            yield name, defaults.unit_for("length"), None
        yield from _bare_mechanism_angles(
            "defaults.mechanism", self.defaults.get("mechanism"), defaults
        )

    def _file_coordinates_unitless(self) -> bool:
        """Whether file coordinates are read in the default length at export.

        HDF5 coordinates are unless ``units`` or the dataset's ``units``
        attribute gives theirs (a file that cannot be read here counts as
        without); SPS coordinates are unless ``units`` is set.
        """

        storage = self._storage
        if isinstance(storage, _HDF5SourceGeometry):
            return (
                storage.units is None
                and _hdf5_dataset_has_units(storage.file, storage.dataset) is not True
            )
        if isinstance(storage, _SPSSourceGeometry):
            return storage.units is None
        return False

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        if isinstance(self._storage, _InlineSourceGeometry):
            yield "sources", self._storage.sources

    def __init__(
        self,
        *,
        kind: str,
        geometry_type: str = "Inline",
        name: Optional[str] = None,
        domain: Optional[int] = None,
        sources: Optional[Iterable[Union[PointSource, Mapping[str, Any]]]] = None,
        file: Optional[Union[str, Path]] = None,
        dataset: Optional[str] = None,
        names_dataset: Optional[str] = None,
        source_file: Optional[Union[str, Path]] = None,
        system: Optional[str] = None,
        units: Optional[Any] = None,
        count: Optional[int] = None,
        defaults: Optional[Mapping[str, Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.kind = _source_kind(kind)
        self.name = name
        self.domain = None if domain is None else int(domain)
        self.defaults = copy.deepcopy(dict(defaults or {}))
        self._init_extra(extra, **kwargs)
        normalized_type = str(geometry_type).strip().lower()
        source_points = [_as_source_point(source) for source in (sources or [])]
        normalized_count = None if count is None else int(count)
        if normalized_count is not None and normalized_count < 1:
            raise ValueError("source geometry count must be >= 1")

        if normalized_type == "inline":
            if not source_points:
                raise ValueError("Inline source geometry requires at least one source")
            if any(
                value is not None
                for value in (
                    file,
                    dataset,
                    names_dataset,
                    source_file,
                    normalized_count,
                    system,
                    units,
                )
            ):
                raise ValueError(
                    "Inline source geometry cannot include external storage"
                )
            names = [source.name for source in source_points if source.name is not None]
            if len(names) != len(set(names)):
                raise ValueError("source names must be unique")
            self._storage = _InlineSourceGeometry(source_points)
        elif normalized_type == "hdf5":
            if file is None or not dataset:
                raise ValueError("HDF5 source geometry requires file and dataset")
            if names_dataset is not None and not str(names_dataset).strip():
                raise ValueError("HDF5 source names_dataset must not be empty")
            if source_points or source_file is not None:
                raise ValueError(
                    "HDF5 source geometry cannot include inline or SPS storage"
                )
            self._storage = _HDF5SourceGeometry(
                file=file,
                dataset=str(dataset),
                names_dataset=names_dataset,
                system=system,
                units=units,
                count=normalized_count,
            )
        elif normalized_type == "spsfiles":
            if not source_file:
                raise ValueError("SPS source geometry requires source_file")
            if (
                source_points
                or file is not None
                or dataset is not None
                or names_dataset is not None
            ):
                raise ValueError(
                    "SPS source geometry cannot include inline or HDF5 storage"
                )
            self._storage = _SPSSourceGeometry(
                source_file=source_file,
                system=system,
                units=units,
                count=normalized_count,
            )
        else:
            raise ValueError("source geometry type must be Inline, HDF5, or SPSFiles")

    @classmethod
    def points(
        cls,
        *,
        kind: str,
        coords: Any,
        names: Optional[Iterable[str]] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        domain: Optional[int] = None,
        name: Optional[str] = None,
        direction: Optional[Any] = None,
        amplitude: Optional[Any] = None,
        mechanism: Optional[Any] = None,
        support: Optional[GaussianSupport] = None,
        defaults: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "SourceGeometry":
        """Create inline point-source geometry from coordinate rows."""

        coordinate_extra: Dict[str, Any] = {}
        frame = None
        if isinstance(coords, CoordinateValue):
            units = coords.units if units is None else units
            system = coords.system if system is None else system
            coordinate_extra = copy.deepcopy(coords.extra)
            frame = coords.__dict__.get("_frame")
            coords = coords.value
        system, frame = _coordinate_frame(system, frame)
        matrix, units = _coordinate_matrix(coords, units, _frame_of(system, frame))
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("source coordinates must have shape (n, dim)")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("source coordinates must be finite")
        source_names = None if names is None else _source_names(names, len(matrix))
        direction_rows = None
        if direction is not None and not isinstance(direction, Mapping):
            try:
                direction_array = np.asarray(direction, dtype=float)
            except (TypeError, ValueError):
                direction_array = None
            if direction_array is not None and direction_array.ndim == 2:
                if len(direction_array) != len(matrix):
                    raise ValueError("direction must have one row per coordinate")
                if not np.all(np.isfinite(direction_array)):
                    raise ValueError("direction must be finite")
                direction_rows = np.asarray(direction_array, dtype=np.float64)
        default_payload = _basis_fields(
            direction=None if direction_rows is not None else direction,
            amplitude=amplitude,
            mechanism=mechanism,
            extra=defaults,
        )
        # Check the fields now; they are serialized when the simulation is
        # exported, so bare angles take its default angle.
        _source_basis_to_fs(default_payload)
        geometry = cls.__new__(cls)
        geometry.kind = _source_kind(kind)
        geometry.name = name
        geometry.domain = None if domain is None else int(domain)
        geometry.defaults = default_payload
        geometry._init_extra(kwargs.pop("extra", None), **kwargs)
        geometry._storage = _BulkSourceGeometry(
            coordinates=np.ascontiguousarray(matrix),
            names=source_names,
            directions=direction_rows,
            units=units,
            system=system,
            coordinate_extra=coordinate_extra,
            frame=frame,
        )
        if support is not None:
            if not isinstance(support, GaussianSupport):
                raise TypeError("support must be GaussianSupport")
            points = [geometry.point(i) for i in range(len(matrix))]
            for point in points:
                point.support = support
            geometry._storage = _InlineSourceGeometry(sources=points)
        return geometry

    @classmethod
    def pressure_monopole(cls, coords: Any, **kwargs: Any) -> "SourceGeometry":
        """Create acoustic monopoles whose wavelet directly forces the pressure equation.

        Physical amplitudes use m^3/s^2 (default 1); a transient signature is
        neither differentiated nor integrated. Acoustic scalar uses the same convention; isotropic_moment
        and legacy monopole retain physical moment histories. Sources must lie in the fluid.
        """
        return cls.points(coords=coords, kind="pressure_monopole", **kwargs)

    @classmethod
    def inline(
        cls,
        *,
        kind: str,
        sources: Iterable[Union[PointSource, Mapping[str, Any]]],
        name: Optional[str] = None,
        domain: Optional[int] = None,
        defaults: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "SourceGeometry":
        """Create inline source geometry from explicit source points."""

        return cls(
            geometry_type="Inline",
            name=name,
            kind=kind,
            domain=domain,
            sources=sources,
            defaults=defaults,
            **kwargs,
        )

    @classmethod
    def hdf5(
        cls,
        file: Union[str, Path],
        *,
        dataset: str,
        kind: str,
        name: Optional[str] = None,
        domain: Optional[int] = None,
        system: Optional[str] = None,
        units: Optional[Any] = None,
        count: Optional[int] = None,
        names_dataset: Optional[str] = None,
        defaults: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "SourceGeometry":
        """Create file-backed source geometry from an HDF5 dataset."""

        return cls(
            geometry_type="HDF5",
            name=name,
            kind=kind,
            domain=domain,
            file=file,
            dataset=dataset,
            names_dataset=names_dataset,
            system=system,
            units=units,
            count=count,
            defaults=defaults,
            **kwargs,
        )

    @classmethod
    def sps(
        cls,
        source_file: Union[str, Path],
        *,
        kind: str,
        name: Optional[str] = None,
        domain: Optional[int] = None,
        system: Optional[str] = None,
        units: Optional[Any] = None,
        count: Optional[int] = None,
        defaults: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "SourceGeometry":
        """Create source geometry from an SPS source file."""

        return cls(
            geometry_type="SPSFiles",
            name=name,
            kind=kind,
            domain=domain,
            source_file=source_file,
            system=system,
            units=units,
            count=count,
            defaults=defaults,
            **kwargs,
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SourceGeometry":
        payload = copy.deepcopy(dict(data))
        geometry_type = payload.pop("_type", payload.pop("geometry_type", "Inline"))
        sources = payload.pop("sources", None)
        return cls(
            geometry_type=geometry_type,
            kind=payload.pop("kind"),
            name=payload.pop("name", None),
            domain=payload.pop("domain", None),
            sources=sources,
            file=payload.pop("file", None),
            dataset=payload.pop("dataset", None),
            names_dataset=payload.pop("names_dataset", None),
            source_file=payload.pop("source_file", None),
            system=payload.pop("system", None),
            units=payload.pop("units", None),
            count=payload.pop("count", payload.pop("source_count", None)),
            defaults=payload.pop("defaults", None),
            extra=payload,
        )

    @property
    def geometry_type(self) -> str:
        if isinstance(self._storage, (_InlineSourceGeometry, _BulkSourceGeometry)):
            return "Inline"
        if isinstance(self._storage, _HDF5SourceGeometry):
            return "HDF5"
        return "SPSFiles"

    def reciprocal_receiver(
        self, *, physics: str, name: str = "p", units: str = "Pa"
    ) -> ReceiverComponent:
        """Return the ideal pressure component for a volume-injection catalog.

        Every inline kind override must also be volume_injection. External
        catalogs use their declared kind. Geometry and source strengths are not
        copied into this receiver component.
        """
        if self.defaults.get("mechanism") is not None:
            raise ValueError(
                "A volume_injection reciprocal receiver cannot use a moment/force mechanism"
            )
        kinds = [self.kind, self.defaults.get("kind", self.kind)]
        if isinstance(self._storage, _InlineSourceGeometry):
            for point in self._storage.sources:
                if point.mechanism is not None:
                    raise ValueError(
                        "A volume_injection reciprocal receiver cannot use a moment/force mechanism"
                    )
                kinds.append(point.kind or self.kind)
        return _acoustic_reciprocal_receiver(
            kinds, physics=physics, name=name, units=units
        )

    @property
    def sources(self) -> List[PointSource]:
        """Return the legacy mutable point list, materializing bulk storage lazily."""

        if isinstance(self._storage, _InlineSourceGeometry):
            return self._storage.sources
        if not isinstance(self._storage, _BulkSourceGeometry):
            return []
        storage = self._storage
        names = storage.names
        sources = []
        for index, row in enumerate(storage.coordinates):
            sources.append(
                PointSource(
                    name=(names[index] if names is not None else None),
                    coordinates=storage.coordinate_value(row),
                    direction=(
                        storage.directions[index].tolist()
                        if storage.directions is not None
                        else None
                    ),
                )
            )
        self._storage = _InlineSourceGeometry(sources)
        return sources

    @property
    def file(self) -> Optional[Union[str, Path]]:
        return (
            self._storage.file
            if isinstance(self._storage, _HDF5SourceGeometry)
            else None
        )

    @property
    def dataset(self) -> Optional[str]:
        return (
            self._storage.dataset
            if isinstance(self._storage, _HDF5SourceGeometry)
            else None
        )

    @property
    def names_dataset(self) -> Optional[str]:
        return (
            self._storage.names_dataset
            if isinstance(self._storage, _HDF5SourceGeometry)
            else None
        )

    @property
    def source_file(self) -> Optional[Union[str, Path]]:
        return (
            self._storage.source_file
            if isinstance(self._storage, _SPSSourceGeometry)
            else None
        )

    @property
    def system(self) -> Optional[str]:
        return getattr(self._storage, "system", None)

    @property
    def units(self) -> Optional[Any]:
        return getattr(self._storage, "units", None)

    @property
    def count(self) -> Optional[int]:
        return getattr(self._storage, "count", None)

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "_type": self.geometry_type,
            **({"name": self.name} if self.name is not None else {}),
            **({"domain": self.domain} if self.domain is not None else {}),
            "kind": self.kind,
        }
        if self.defaults:
            payload["defaults"] = _source_basis_to_fs(self.defaults)
        if self.geometry_type == "Inline":
            materialized = self._materialize_inline(ctx, payload)
            if materialized is not None:
                return merge_extra(materialized, self.extra, "SourceGeometry")
            payload["sources"] = self._inline_rows(ctx)
        elif self.geometry_type == "HDF5":
            assert self.file is not None
            payload["file"] = _path_to_fs(self.file, ctx)
            payload["dataset"] = self.dataset
            if self.names_dataset is not None:
                payload["names_dataset"] = self.names_dataset
            if self.system is not None:
                payload["system"] = self.system
            if self.units is not None:
                payload["units"] = _one_coordinate_unit(
                    self.units, self.system, what="HDF5 source geometry"
                )
            elif self._file_coordinates_unitless():
                # Bare file coordinates are read in the default length; angles
                # in the coordinate system's angle_units. A dataset that cannot
                # be read here gets it too: the solver checks it against the
                # dataset's units attribute.
                payload["units"] = default_units("length")
            if self.count is not None:
                payload["count"] = self.count
        else:
            payload["source_file"] = _path_to_fs(self.source_file, ctx)
            if self.system is not None:
                payload["system"] = self.system
            payload["units"] = _one_coordinate_unit(
                self.units if self.units is not None else default_units("length"),
                self.system,
                what="SPS source geometry",
            )
            if self.count is not None:
                payload["count"] = self.count
        return merge_extra(payload, self.extra, "SourceGeometry")

    def _materialize_inline(
        self,
        ctx: Optional[ExportContext],
        base_payload: Mapping[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Materialize a large homogeneous source catalog in the input store."""

        store = getattr(ctx, "store", None) if ctx is not None else None
        if (self.point_count or 0) <= 200 or store is None:
            return None
        if isinstance(self._storage, _BulkSourceGeometry):
            storage = self._storage
            if storage.directions is not None or storage.coordinate_extra:
                return None
            matrix = storage.coordinates
            units = storage.units
            system = storage.system
            frame = storage.frame
            names = storage.names
        else:
            for source in self.sources:
                coordinates = source.coordinates
                if (
                    source.direction is not None
                    or source.amplitude is not None
                    or source.mechanism is not None
                    or source.motion is not None
                    or source.time_function is not None
                    or source.domain is not None
                    or source.extra
                    or (
                        source.kind is not None
                        and _canonical_source_kind(_source_kind(source.kind))
                        != _canonical_source_kind(self.kind)
                    )
                    or (isinstance(coordinates, CoordinateValue) and coordinates.extra)
                ):
                    return None
            values = self.coordinate_values()
            matrix, units, system = _source_coordinate_matrix(values)
            frame = next(
                (
                    value.__dict__["_frame"]
                    for value in values
                    if isinstance(value, CoordinateValue) and "_frame" in value.__dict__
                ),
                None,
            )
            explicit_names = [source.name for source in self.sources]
            names = (
                self.point_names()
                if any(name is not None for name in explicit_names)
                else None
            )
        coordinate = (
            ["x", "z"]
            if matrix.shape[1] == 2
            else (
                ["x", "y", "z"]
                if matrix.shape[1] == 3
                else list(range(matrix.shape[1]))
            )
        )
        # The HDF5 geometry reader takes one unit: write lengths in one unit
        # and angles in the coordinate system's angle_units.
        matrix, units = _in_one_length_unit(matrix, units, system, frame)
        attrs = {"fs_kind": "source_geometry_coordinates", "units": units}
        if system is not None:
            attrs["system"] = system
        ref = store.put_dataarray(
            "inputs/acquisition/source_geometry/coordinates",
            xr.DataArray(
                matrix,
                dims=("source", "coordinate"),
                coords={"coordinate": coordinate},
            ),
            attrs=attrs,
            coordinate_dims=("coordinate",),
            dtype=np.float64,
        )
        payload = {
            **dict(base_payload),
            "_type": "HDF5",
            "count": len(matrix),
            **ref.to_fs(),
            "units": units,
            **({"system": system} if system is not None else {}),
        }
        default_names = [f"source_{index:06d}" for index in range(1, len(matrix) + 1)]
        if names is not None and list(names) != default_names:
            names_ref = store.put_string_array(
                "inputs/acquisition/source_geometry/names",
                names,
                dimension="source",
                attrs={"fs_kind": "source_geometry_names"},
            )
            payload["names_dataset"] = names_ref.clean_dataset
        return payload

    @property
    def point_count(self) -> Optional[int]:
        if isinstance(self._storage, _InlineSourceGeometry):
            return len(self._storage.sources)
        if isinstance(self._storage, _BulkSourceGeometry):
            return len(self._storage.coordinates)
        return self.count

    @property
    def is_bulk(self) -> bool:
        """Return whether inline points are still held as one NumPy matrix."""

        return isinstance(self._storage, _BulkSourceGeometry)

    def point_names(self) -> List[str]:
        if isinstance(self._storage, _BulkSourceGeometry):
            if self._storage.names is not None:
                return list(self._storage.names)
            return [
                f"source_{index:06d}"
                for index in range(1, len(self._storage.coordinates) + 1)
            ]
        if isinstance(self._storage, _InlineSourceGeometry):
            return [
                source.name if source.name is not None else f"source_{index:06d}"
                for index, source in enumerate(self._storage.sources, start=1)
            ]
        if (
            isinstance(self._storage, _HDF5SourceGeometry)
            and self.names_dataset is not None
            and Path(self._storage.file).is_file()
        ):
            with h5py.File(self._storage.file, "r") as h5:
                dataset = h5[self.names_dataset]
                if dataset.ndim != 1:
                    raise ValueError(
                        "Source point names must be a one-dimensional dataset"
                    )
                names = dataset.asstr()[:].tolist()
                count = self.point_count
                if count is None:
                    count = h5[self._storage.dataset].shape[0]
            return _source_names(names, count)
        return []

    def _resolve_project_reference(self, project_path: Path) -> None:
        """Resolve loaded local geometry metadata without reading coordinates."""

        if not isinstance(self._storage, _HDF5SourceGeometry):
            return
        text = str(self._storage.file)
        if text.startswith("remote:") or "://" in text:
            return
        path = Path(text).expanduser()
        if not path.is_absolute():
            self._storage.file = project_path / path

    def has_explicit_names(self) -> bool:
        """Return whether every inline source has an authored name."""

        if isinstance(self._storage, _BulkSourceGeometry):
            return True
        if isinstance(self._storage, _InlineSourceGeometry):
            return all(source.name is not None for source in self._storage.sources)
        return False

    def validate_unique_names(self) -> None:
        """Validate authored inline names without generating default-name lists."""

        if isinstance(self._storage, _BulkSourceGeometry):
            names = self._storage.names
        elif isinstance(self._storage, _InlineSourceGeometry):
            names = [
                source.name if source.name is not None else f"source_{index:06d}"
                for index, source in enumerate(self._storage.sources, start=1)
            ]
        else:
            return
        if names is not None and len(names) != len(set(names)):
            raise ValueError("Inline source names must be unique")

    def set_point_names(self, names: Iterable[str]) -> None:
        """Set stable names without materializing bulk source points."""

        values = _source_names(names, int(self.point_count or 0))
        if isinstance(self._storage, _BulkSourceGeometry):
            self._storage.names = values
            return
        if isinstance(self._storage, _InlineSourceGeometry):
            for source, name in zip(self._storage.sources, values):
                source.name = name
            return
        raise ValueError("Cannot set names on external source geometry")

    def point(self, index: int) -> PointSource:
        """Return one inline point without expanding the rest of a bulk catalog."""

        count = int(self.point_count or 0)
        if index < 0 or index >= count:
            raise IndexError("source point index is out of range")
        if isinstance(self._storage, _InlineSourceGeometry):
            return self._storage.sources[index]
        if not isinstance(self._storage, _BulkSourceGeometry):
            raise ValueError("Source-point metadata is stored externally")
        storage = self._storage
        return PointSource(
            name=(storage.names[index] if storage.names is not None else None),
            coordinates=storage.coordinate_value(storage.coordinates[index]),
            direction=(
                storage.directions[index].tolist()
                if storage.directions is not None
                else None
            ),
        )

    def set_point_coordinates(self, index: int, coordinates: Any) -> None:
        """Replace the leading coordinate components of one inline point.

        ``coordinates`` are magnitudes in the point's authored units and
        coordinate system (the layout :meth:`coordinates` returns).  Trailing
        components that are not given, the units, the coordinate system and
        every other point attribute are kept.

        Raises:
            ValueError: For external (HDF5/SPS) geometry, non-finite values or
                more components than the point has.
            IndexError: If ``index`` is out of range.
        """

        if self.geometry_type != "Inline":
            raise ValueError(
                "Source coordinates can only be set on inline geometry; this "
                f"geometry is stored as {self.geometry_type}"
            )
        count = int(self.point_count or 0)
        if index < 0 or index >= count:
            raise IndexError("source point index is out of range")
        values = np.asarray(coordinates, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError("source coordinates must be finite")
        if isinstance(self._storage, _BulkSourceGeometry):
            row = self._storage.coordinates[index]
            if values.size > row.size:
                raise ValueError(
                    f"source point has {row.size} coordinates; got {values.size}"
                )
            self._storage.coordinates[index, : values.size] = values
            return
        source = self._storage.sources[index]  # type: ignore[union-attr]
        source.coordinates = _replace_leading_coordinates(source.coordinates, values)

    def fold_defaults_into_points(self) -> bool:
        """Move geometry defaults onto each inline point and clear them.

        Follows the solver's merge: a point keeps its own shape if it sets
        ``kind``, ``mechanism`` or ``direction``, and its own strength if it
        sets ``amplitude`` or ``moment_magnitude``; otherwise it inherits the
        default. Returns ``False`` without changes when the defaults hold fields
        outside the source basis.
        """

        if self.geometry_type != "Inline":
            return False
        if not self.defaults:
            return True
        if set(self.defaults) - set(_SHAPE_KEYS) - set(_STRENGTH_KEYS):
            return False
        defaults = self.defaults
        points = []
        for source in self.sources:
            # The values move as authored, so bare coordinates and angles are
            # still read in the defaults of the simulation that exports them.
            point = copy.copy(source)
            point.extra = dict(source.extra)
            if not any(
                _point_basis(point, key) is not None for key in _SHAPE_TRIGGER_KEYS
            ):
                for key in _SHAPE_KEYS:
                    _set_point_basis(point, key, copy.deepcopy(defaults.get(key)))
            if not any(_point_basis(point, key) is not None for key in _STRENGTH_KEYS):
                for key in _STRENGTH_KEYS:
                    if key in defaults:
                        _set_point_basis(point, key, copy.deepcopy(defaults[key]))
            points.append(point)
        self._storage = _InlineSourceGeometry(points)
        self.defaults = {}
        return True

    def extend_inline(self, other: "SourceGeometry") -> None:
        """Append compatible inline geometry while preserving bulk arrays."""

        if self.geometry_type != "Inline" or other.geometry_type != "Inline":
            raise ValueError("Cannot append inline sources to file-backed geometry")
        if isinstance(self._storage, _BulkSourceGeometry) and isinstance(
            other._storage, _BulkSourceGeometry
        ):
            left, right = self._storage, other._storage
            if (
                (unit_expression(left.units) if left.units is not None else None)
                == (unit_expression(right.units) if right.units is not None else None)
                and left.system == right.system
                and left.coordinate_extra == right.coordinate_extra
                and ((left.directions is None) == (right.directions is None))
            ):
                if left.coordinates.shape[1] != right.coordinates.shape[1]:
                    raise ValueError("Source points must use one coordinate dimension")
                left.coordinates = np.concatenate((left.coordinates, right.coordinates))
                if left.directions is not None:
                    assert right.directions is not None
                    if left.directions.shape[1] != right.directions.shape[1]:
                        raise ValueError("Source directions must use one dimension")
                    left.directions = np.concatenate(
                        (left.directions, right.directions)
                    )
                if left.names is not None or right.names is not None:
                    left_names = left.names or [
                        f"source_{index:06d}"
                        for index in range(
                            1, len(left.coordinates) - len(right.coordinates) + 1
                        )
                    ]
                    right_names = right.names or [
                        f"source_{index:06d}"
                        for index in range(1, len(right.coordinates) + 1)
                    ]
                    left.names = [*left_names, *right_names]
                return
        self.sources.extend(other.sources)

    def _inline_rows(self, ctx: Optional[ExportContext]) -> List[Dict[str, Any]]:
        """Serialize inline storage, expanding rows only for small JSON payloads."""

        if isinstance(self._storage, _InlineSourceGeometry):
            return [
                source.to_fs(ctx, include_domain=False)
                for source in self._storage.sources
            ]
        storage = self._storage
        if not isinstance(storage, _BulkSourceGeometry):
            return []
        rows = []
        for index, coordinates in enumerate(storage.coordinates):
            source = PointSource(
                name=(storage.names[index] if storage.names is not None else None),
                coordinates=storage.coordinate_value(coordinates),
                direction=(
                    storage.directions[index].tolist()
                    if storage.directions is not None
                    else None
                ),
            )
            rows.append(source.to_fs(ctx, include_domain=False))
        return rows

    def coordinates(self) -> np.ndarray:
        """Return inline source-point coordinates as a numeric array."""

        if self.geometry_type != "Inline":
            raise ValueError(
                "Source coordinates are only available for inline geometry"
            )
        if isinstance(self._storage, _BulkSourceGeometry):
            return self._storage.coordinates.copy()
        values = []
        for source in self.sources:
            coords = source.coordinates
            if isinstance(coords, CoordinateValue):
                coords = coords.value
            if is_quantity(coords):
                coords = coords.magnitude
            values.append(np.asarray(coords, dtype=float))
        return np.asarray(values, dtype=float)

    def coordinate_values(self) -> List[Any]:
        """Return inline source-point coordinates with authored metadata."""

        if self.geometry_type != "Inline":
            raise ValueError(
                "Source coordinates are only available for inline geometry"
            )
        if isinstance(self._storage, _BulkSourceGeometry):
            storage = self._storage
            if (
                storage.units is None
                and storage.system is None
                and not storage.coordinate_extra
            ):
                return [row.copy() for row in storage.coordinates]
            return [storage.coordinate_value(row) for row in storage.coordinates]
        return [copy.deepcopy(source.coordinates) for source in self.sources]


@dataclass
class EncodedSource(UnitInputs):
    """One encoded solver source field over physical source points.

    Bare ``reference_coordinates`` are read in the simulation's default length.
    """

    _unit_inputs = {"reference_coordinates": "length"}

    name: Optional[str] = None
    terms: Dict[str, Any] = field(default_factory=dict)
    coefficients: Optional[Union[Sequence[Any], np.ndarray]] = None
    reference_coordinates: Optional[Any] = None

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        # A CoordinateValue reports its components itself.
        if not isinstance(self.reference_coordinates, CoordinateValue):
            yield from super()._unitless_inputs(defaults)

    @classmethod
    def named(cls, name: str, terms: Mapping[str, Any]) -> "EncodedSource":
        return cls(name=name, terms=dict(terms))

    @classmethod
    def dense(
        cls,
        coefficients: Sequence[Any],
        *,
        name: Optional[str] = None,
        reference_coordinates: Optional[Any] = None,
    ) -> "EncodedSource":
        if reference_coordinates is not None:
            warnings.warn(
                "EncodedSource reference_coordinates is deprecated; use the "
                "simulation coordinate system and physical source geometry",
                DeprecationWarning,
                stacklevel=2,
            )
        return cls(
            name=name,
            coefficients=_source_coefficient_array(
                coefficients,
                ndim=1,
                label="EncodedSource coefficients",
            ),
            reference_coordinates=reference_coordinates,
        )

    @classmethod
    def from_named_fs(cls, data: Mapping[str, Any]) -> "EncodedSource":
        payload = copy.deepcopy(dict(data))
        terms = {
            str(term["source"]): term["coefficient"]
            for term in payload.pop("terms", [])
        }
        return cls(name=payload.pop("name", None), terms=terms)

    @classmethod
    def from_dense_fs(cls, data: Mapping[str, Any]) -> "EncodedSource":
        payload = copy.deepcopy(dict(data))
        return cls(
            name=payload.pop("name", None),
            coefficients=_source_coefficient_array(
                payload.pop("coefficients"),
                ndim=1,
                label="EncodedSource coefficients",
            ),
            reference_coordinates=(
                CoordinateValue.from_fs(payload.pop("reference_coordinates"))
                if "reference_coordinates" in payload
                else None
            ),
        )

    def to_named_fs(self) -> Dict[str, Any]:
        if not self.terms:
            raise ValueError("EncodedSource requires at least one term")
        payload: Dict[str, Any] = {
            **({"name": self.name} if self.name is not None else {}),
            "terms": [
                {"source": str(source), "coefficient": _complex_to_fs(coefficient)}
                for source, coefficient in self.terms.items()
                if _coefficient_abs(coefficient) != 0.0
            ],
        }
        if not payload["terms"]:
            raise ValueError("EncodedSource needs a nonzero coefficient")
        return payload

    def to_dense_fs(self) -> Dict[str, Any]:
        if self.coefficients is None:
            raise ValueError("Dense EncodedSource requires coefficients")
        coefficients = [_complex_to_fs(value) for value in self.coefficients]
        if not any(_coefficient_abs(value) != 0.0 for value in self.coefficients):
            raise ValueError("Dense EncodedSource needs a nonzero coefficient")
        payload: Dict[str, Any] = {
            **({"name": self.name} if self.name is not None else {}),
            "coefficients": coefficients,
        }
        if self.reference_coordinates is not None:
            payload["reference_coordinates"] = _coordinates_with_units(
                self.reference_coordinates
            )
        return payload

    def conjugated(self) -> "EncodedSource":
        """Return a copy with all source-encoding coefficients conjugated."""

        source = copy.deepcopy(self)
        source.terms = {
            name: _complex_value(value).conjugate()
            for name, value in source.terms.items()
        }
        if source.coefficients is not None:
            source.coefficients = np.conjugate(source.coefficients)
        return source

    time_reversed = conjugated


class DistributedSource(EncodedSource):
    """Deprecated name for :class:`EncodedSource`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warnings.warn(
            "DistributedSource is deprecated; use EncodedSource.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


@dataclass
class _NamedSourceEncoding:
    fields: List[EncodedSource]


@dataclass
class _DenseSourceEncoding:
    fields: List[EncodedSource]
    coefficients: np.ndarray


@dataclass
class _FrequencyDenseSourceEncoding:
    fields: List[EncodedSource]
    coefficients: np.ndarray
    frequencies: np.ndarray


@dataclass
class _TimeQuadratureSourceEncoding:
    fields: List[EncodedSource]
    times: np.ndarray
    amplitudes: np.ndarray
    source_ids: np.ndarray


@dataclass
class _HDF5SourceEncoding:
    file: Union[str, Path]
    dataset: str
    field_names_dataset: Optional[str] = None
    frequencies_dataset: Optional[str] = None
    count: Optional[int] = None


SourceEncodingStorage = Union[
    _NamedSourceEncoding,
    _DenseSourceEncoding,
    _FrequencyDenseSourceEncoding,
    _HDF5SourceEncoding,
    _TimeQuadratureSourceEncoding,
]


def _frequency_axis_in_hz(frequencies: Any) -> np.ndarray:
    """Return encoding frequencies in Hz; bare numbers are already Hz."""

    def in_hz(value: Any) -> Any:
        if not is_quantity(value):
            return value
        try:
            return value.to("Hz").magnitude
        except Exception as exc:
            raise ValueError(
                "SourceEncoding frequencies must have frequency units"
            ) from exc

    if is_quantity(frequencies):
        return np.asarray(in_hz(frequencies), dtype=np.float64)
    if isinstance(frequencies, (list, tuple)):
        frequencies = [in_hz(value) for value in frequencies]
    return np.asarray(frequencies, dtype=np.float64)


@dataclass(init=False)
class SourceEncoding(UnitInputs, ExtraFieldsMixin):
    """Optional source encoding with one concrete storage representation."""

    name: Optional[str]
    conjugate_coefficients: bool
    reciprocal_pairs: bool
    extra: Dict[str, Any]
    _storage: SourceEncodingStorage
    filters: Optional[ConvolutionFilters]

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        if self.fields:
            yield "fields", self.fields

    def __init__(
        self,
        *,
        encoding_type: str,
        filters: Optional[ConvolutionFilters] = None,
        name: Optional[str] = None,
        fields: Optional[Iterable[EncodedSource]] = None,
        weights: Optional[Any] = None,
        coefficients: Optional[Any] = None,
        frequencies: Optional[Any] = None,
        file: Optional[Union[str, Path]] = None,
        dataset: Optional[str] = None,
        field_names_dataset: Optional[str] = None,
        frequencies_dataset: Optional[str] = None,
        count: Optional[int] = None,
        conjugate_coefficients: bool = False,
        reciprocal_pairs: bool = False,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.filters = filters
        if isinstance(filters, Mapping):
            self.filters = ConvolutionFilters.from_fs(filters)
        if self.filters is not None and len(self.filters.shape) != 3:
            raise ValueError("Source filters require (encoding, source, tap)")
        self.name = name
        normalized_type = str(encoding_type).strip().lower()
        field_objects = list(fields or [])
        if weights is not None and coefficients is not None:
            raise TypeError("Use either weights or coefficients, not both")
        if coefficients is not None:
            warnings.warn(
                "SourceEncoding(coefficients=...) is deprecated; use "
                "weights= with encoding-major axes instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            matrix_values: Optional[Any] = np.swapaxes(np.asarray(coefficients), -1, -2)
        else:
            matrix_values = weights
        matrix = (
            None
            if matrix_values is None
            else _source_coefficient_array(
                matrix_values,
                ndim=3 if normalized_type == "frequencydense" else 2,
                label="SourceEncoding weights",
            )
        )
        frequency_axis = None
        if frequencies is not None:
            frequency_axis = _frequency_axis_in_hz(frequencies)
            if frequency_axis.ndim != 1 or frequency_axis.size < 1:
                raise ValueError("SourceEncoding frequencies must be one-dimensional")
            if not np.all(np.isfinite(frequency_axis)):
                raise ValueError("SourceEncoding frequencies must be finite")
            if np.any(frequency_axis < 0.0):
                raise ValueError("SourceEncoding frequencies must be nonnegative")
            if np.unique(frequency_axis).size != frequency_axis.size:
                raise ValueError("SourceEncoding frequencies must be unique")
            frequency_axis = np.ascontiguousarray(frequency_axis)
        legacy_reference_dataset = kwargs.pop("reference_coordinates_dataset", None)
        if legacy_reference_dataset is not None:
            warnings.warn(
                "reference_coordinates_dataset is deprecated and ignored; Sauce "
                "computes encoded-source reference coordinates from source geometry",
                DeprecationWarning,
                stacklevel=2,
            )
        normalized_count = None if count is None else int(count)
        if not isinstance(conjugate_coefficients, (bool, np.bool_)):
            raise TypeError("conjugate_coefficients must be boolean")
        self.conjugate_coefficients = bool(conjugate_coefficients)
        self.reciprocal_pairs = reciprocal_pairs
        if reciprocal_pairs and (
            normalized_type not in ("frequencydense", "hdf5dense")
            or self.filters is not None
        ):
            raise ValueError("Reciprocal pairs require frequency-dependent weights")

        self._init_extra(extra, **kwargs)
        if normalized_type == "timequadrature":
            if (
                matrix is not None
                or file is not None
                or frequency_axis is not None
                or self.filters is not None
                or field_objects
                or dataset is not None
                or normalized_count is not None
                or field_names_dataset is not None
                or frequencies_dataset is not None
            ):
                raise ValueError(
                    "TimeQuadrature cannot include dense storage, frequency axes or filters"
                )
            times = np.array(
                contract_value(self.extra.pop("times", []), "s", "times"), dtype=float
            )
            amplitudes = np.array(self.extra.pop("amplitudes", []), dtype=float)
            ids = np.asarray(self.extra.pop("source_ids", []))
            if self.extra:
                raise ValueError(
                    "Unsupported TimeQuadrature fields: " + ", ".join(self.extra)
                )
            if (
                times.ndim != 1
                or not times.size
                or amplitudes.shape != times.shape
                or ids.shape != times.shape
                or not np.isfinite(times).all()
                or not np.isfinite(amplitudes).all()
                or not np.any(amplitudes)
                or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 1)
                or np.any(ids > np.iinfo(np.int32).max)
            ):
                raise ValueError(
                    "TimeQuadrature requires matching finite times/amplitudes and positive int32 source_ids"
                )
            for a in (times, amplitudes):
                a.flags.writeable = False
            ids = np.array(ids, dtype=np.int32, copy=True)
            ids.flags.writeable = False
            self._storage = _TimeQuadratureSourceEncoding(
                [EncodedSource(name=self.name or "moving_source")],
                times,
                amplitudes,
                ids,
            )
        elif normalized_type == "named":
            if not field_objects:
                raise ValueError("Named source encoding requires fields")
            if matrix is not None or file is not None or dataset:
                raise ValueError(
                    "Named source encoding cannot include dense or HDF5 storage"
                )
            if (
                field_names_dataset is not None
                or frequencies_dataset is not None
                or normalized_count is not None
                or frequency_axis is not None
            ):
                raise ValueError("Named source encoding cannot include HDF5 metadata")
            self._storage = _NamedSourceEncoding(field_objects)
        elif normalized_type == "jsondense":
            if matrix is None:
                if not field_objects:
                    raise ValueError("JsonDense source encoding requires fields")
                columns = [
                    _source_coefficient_array(
                        field_obj.coefficients,
                        ndim=1,
                        label="EncodedSource coefficients",
                    )
                    for field_obj in field_objects
                ]
                lengths = {len(column) for column in columns}
                if len(lengths) != 1:
                    raise ValueError(
                        "JsonDense fields must have the same source coefficient count"
                    )
                matrix = np.stack(columns).astype(np.complex64, copy=False)
            if not field_objects:
                raise ValueError("JsonDense source encoding requires fields")
            if file is not None or dataset:
                raise ValueError(
                    "JsonDense source encoding cannot include HDF5 storage"
                )
            if (
                field_names_dataset is not None
                or frequencies_dataset is not None
                or normalized_count is not None
                or frequency_axis is not None
            ):
                raise ValueError(
                    "JsonDense source encoding cannot include HDF5 metadata"
                )
            if matrix.shape[0] != len(field_objects):
                raise ValueError(
                    "JsonDense weight rows must match the encoded field count"
                )
            self._storage = _DenseSourceEncoding(field_objects, matrix)
            for index, field_obj in enumerate(field_objects):
                field_obj.coefficients = matrix[index, :]
        elif normalized_type == "frequencydense":
            if matrix is None or frequency_axis is None or not field_objects:
                raise ValueError(
                    "FrequencyDense source encoding requires weights, "
                    "frequencies, and fields"
                )
            if file is not None or dataset:
                raise ValueError(
                    "FrequencyDense source encoding cannot include HDF5 storage"
                )
            if field_names_dataset is not None or frequencies_dataset is not None:
                raise ValueError(
                    "FrequencyDense source encoding cannot include HDF5 metadata"
                )
            if normalized_count is not None:
                raise ValueError("FrequencyDense source encoding infers its count")
            if matrix.shape[0] != frequency_axis.size:
                raise ValueError("FrequencyDense weight slices must match frequencies")
            if reciprocal_pairs and matrix.shape[2] < 2:
                raise ValueError(
                    "Reciprocal pairs need a shot and at least one receiver"
                )
            if matrix.shape[1] * (2 if reciprocal_pairs else 1) != len(field_objects):
                raise ValueError("FrequencyDense weight rows must match encoded names")
            self._storage = _FrequencyDenseSourceEncoding(
                field_objects,
                matrix,
                frequency_axis,
            )
        elif normalized_type == "hdf5dense":
            if file is None or not dataset:
                raise ValueError("HDF5Dense source encoding requires file and dataset")
            if field_names_dataset is not None and not str(field_names_dataset).strip():
                raise ValueError(
                    "HDF5Dense source field_names_dataset must not be empty"
                )
            if frequencies_dataset is not None and not str(frequencies_dataset).strip():
                raise ValueError(
                    "HDF5Dense source frequencies_dataset must not be empty"
                )
            if field_objects or matrix is not None:
                raise ValueError(
                    "HDF5Dense source encoding cannot include inline fields"
                )
            self._storage = _HDF5SourceEncoding(
                file=file,
                dataset=str(dataset),
                field_names_dataset=field_names_dataset,
                frequencies_dataset=frequencies_dataset,
                count=normalized_count,
            )
        else:
            raise ValueError(
                "source encoding type must be Named, JsonDense, FrequencyDense, "
                "HDF5Dense, or TimeQuadrature"
            )
        if normalized_count is not None and normalized_count < 1:
            raise ValueError("source encoding count must be >= 1")
        self._validate_fields()

    @property
    def encoding_type(self) -> str:
        if isinstance(self._storage, _TimeQuadratureSourceEncoding):
            return "TimeQuadrature"
        if isinstance(self._storage, _NamedSourceEncoding):
            return "Named"
        if isinstance(self._storage, _DenseSourceEncoding):
            return "JsonDense"
        if isinstance(self._storage, _FrequencyDenseSourceEncoding):
            return "FrequencyDense"
        return "HDF5Dense"

    @property
    def fields(self) -> List[EncodedSource]:
        return getattr(self._storage, "fields", [])

    @property
    def coefficients(self) -> Optional[np.ndarray]:
        """Compatibility alias for :attr:`weights`."""

        return self.weights

    @property
    def weights(self) -> Optional[np.ndarray]:
        """Encoding-major complex weights.

        Static weights have shape ``(encoded_source, physical_source)``;
        frequency-dependent weights have shape
        ``(frequency, encoded_source, physical_source)``.
        """

        if isinstance(
            self._storage,
            (_DenseSourceEncoding, _FrequencyDenseSourceEncoding),
        ):
            return self._storage.coefficients
        return None

    @property
    def frequencies(self) -> Optional[np.ndarray]:
        if isinstance(self._storage, _FrequencyDenseSourceEncoding):
            return self._storage.frequencies
        return None

    @property
    def file(self) -> Optional[Union[str, Path]]:
        return (
            self._storage.file
            if isinstance(self._storage, _HDF5SourceEncoding)
            else None
        )

    @property
    def dataset(self) -> Optional[str]:
        return (
            self._storage.dataset
            if isinstance(self._storage, _HDF5SourceEncoding)
            else None
        )

    @property
    def field_names_dataset(self) -> Optional[str]:
        if isinstance(self._storage, _HDF5SourceEncoding):
            return self._storage.field_names_dataset
        return None

    @property
    def frequencies_dataset(self) -> Optional[str]:
        if isinstance(self._storage, _HDF5SourceEncoding):
            return self._storage.frequencies_dataset
        return None

    @property
    def count(self) -> Optional[int]:
        return (
            self._storage.count
            if isinstance(self._storage, _HDF5SourceEncoding)
            else None
        )

    def _validate_fields(self) -> None:
        """Validate fields after the concrete storage variant is selected."""

        if self.encoding_type == "Named":
            if any(
                field.coefficients is not None
                or field.reference_coordinates is not None
                for field in self.fields
            ):
                raise ValueError(
                    "Named source fields cannot include dense coefficients or "
                    "reference coordinates"
                )
            for field_obj in self.fields:
                if not field_obj.terms:
                    raise ValueError("Named source fields require at least one term")
                values = np.asarray(
                    [_complex_value(value) for value in field_obj.terms.values()],
                    dtype=np.complex64,
                )
                if not np.any(values != 0.0):
                    raise ValueError("Named source fields require a nonzero term")
        elif self.encoding_type == "JsonDense":
            if any(field.terms for field in self.fields):
                raise ValueError("JsonDense source fields cannot include named terms")
            self.validate_dense_shape()
            if not np.all(np.any(self.weights != 0.0, axis=1)):
                raise ValueError(
                    "Every JsonDense source field requires a nonzero coefficient"
                )
        elif isinstance(self._storage, _FrequencyDenseSourceEncoding):
            if any(
                field.terms
                or field.coefficients is not None
                or field.reference_coordinates is not None
                for field in self.fields
            ):
                raise ValueError(
                    "FrequencyDense fields contain names only; coefficients and "
                    "coordinates live in bulk storage"
                )
            self.validate_dense_shape()
            if self.reciprocal_pairs:
                coeff = self._storage.coefficients
                if not np.all(coeff[..., 0] != 0) or not np.all(
                    np.any(coeff[..., 1:] != 0, axis=2)
                ):
                    raise ValueError(
                        "Each reciprocal pair needs a nonzero shot and receiver load"
                    )
            elif not np.all(np.any(self.weights != 0.0, axis=2)):
                raise ValueError(
                    "Every FrequencyDense field requires a nonzero coefficient "
                    "at every frequency"
                )

    def validate_dense_shape(self, source_count: Optional[int] = None) -> None:
        """Validate dense rows and absorb compatible field assignment."""

        if isinstance(self._storage, _TimeQuadratureSourceEncoding):
            if (
                source_count is not None
                and np.max(self._storage.source_ids) > source_count
            ):
                raise ValueError(
                    "TimeQuadrature source_ids exceed the physical source count"
                )
            return
        if isinstance(self._storage, _FrequencyDenseSourceEncoding):
            _, rows, columns = self._storage.coefficients.shape
            count = rows + columns - 1 if self.reciprocal_pairs else columns
            if source_count is not None and count != int(source_count):
                raise ValueError(
                    "FrequencyDense source dimension must match physical "
                    "source-point count"
                )
            return
        if not isinstance(self._storage, _DenseSourceEncoding):
            return
        matrix = self._storage.coefficients
        for index, field_obj in enumerate(self._storage.fields):
            values = _source_coefficient_array(
                field_obj.coefficients,
                ndim=1,
                label="EncodedSource coefficients",
            )
            if len(values) != matrix.shape[1]:
                raise ValueError(
                    "JsonDense coefficient count must match physical source-point count"
                )
            if not np.shares_memory(values, matrix):
                matrix[index, :] = values
                field_obj.coefficients = matrix[index, :]
        if source_count is not None and matrix.shape[1] != int(source_count):
            raise ValueError(
                "JsonDense coefficient count must match physical source-point count"
            )

    @classmethod
    def named(
        cls,
        fields: Union[
            Mapping[str, Mapping[str, Any]],
            Iterable[Union[EncodedSource, Mapping[str, Any]]],
        ],
        *,
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> "SourceEncoding":
        """Create sparse named source encoding."""

        if isinstance(fields, Mapping):
            field_objects = [
                EncodedSource.named(field_name, terms)
                for field_name, terms in fields.items()
            ]
        else:
            field_objects = [
                (
                    field
                    if isinstance(field, EncodedSource)
                    else EncodedSource.from_named_fs(field)
                )
                for field in fields
            ]
        return cls(
            encoding_type="Named",
            name=name,
            fields=field_objects,
            **kwargs,
        )

    @classmethod
    def dense(
        cls,
        weights: Optional[Any] = None,
        *,
        coefficients: Optional[Any] = None,
        names: Optional[Iterable[str]] = None,
        reference_coordinates: Optional[Any] = None,
        name: Optional[str] = None,
        conjugate: bool = False,
        **kwargs: Any,
    ) -> "SourceEncoding":
        """Create dense encoding from an ``n_encoded x n_source`` matrix.

        Each row defines one encoded field and each column follows physical
        source-geometry order. Positional input and ``weights=`` use the same
        field-major convention as the solver's JSON and HDF5 contracts. The
        deprecated ``coefficients=`` keyword accepts source-major input and
        transposes it; positional input is never transposed implicitly.

        Saved simulations materialize the coefficients in HDF5. Calling
        :meth:`to_fs` without a store retains a compact JSON representation for
        interactive examples and compatibility.

        Args:
            weights: Real or complex encoding-major weight matrix.
            names: Optional encoded-source labels.
            reference_coordinates: Optional reference coordinate per field.
            name: Optional encoding name.
            conjugate: Conjugate the authored coefficients, which implements
                frequency-domain time reversal for forward responses.
        """

        if weights is not None and coefficients is not None:
            raise TypeError("Use either weights or coefficients, not both")
        if coefficients is not None:
            warnings.warn(
                "SourceEncoding.dense(coefficients=...) is deprecated; use "
                "weights= with encoding-major axes instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            matrix = np.asarray(coefficients)
            matrix = (
                matrix.reshape(1, -1)
                if matrix.ndim == 1
                else np.swapaxes(matrix, -1, -2)
            )
        elif weights is not None:
            matrix = np.asarray(weights)
        else:
            raise TypeError("SourceEncoding.dense() requires weights")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        matrix = _source_coefficient_array(
            matrix,
            ndim=2,
            label="dense weights",
        )
        n_fields = int(matrix.shape[0])
        field_names = (
            _source_names(names, n_fields)
            if names is not None
            else [f"field_{index:06d}" for index in range(1, n_fields + 1)]
        )
        if reference_coordinates is not None:
            warnings.warn(
                "SourceEncoding reference_coordinates is deprecated; use the "
                "simulation coordinate system and physical source geometry",
                DeprecationWarning,
                stacklevel=2,
            )
        refs = _reference_rows(reference_coordinates, n_fields)
        fields = [
            EncodedSource(
                name=field_names[index],
                reference_coordinates=refs[index],
            )
            for index in range(n_fields)
        ]
        return cls(
            encoding_type="JsonDense",
            name=name,
            fields=fields,
            weights=matrix,
            conjugate_coefficients=conjugate,
            **kwargs,
        )

    @classmethod
    def filtered(
        cls, taps: Any, *, dt: float, names: Optional[Iterable[str]] = None
    ) -> "SourceEncoding":
        """Encode sources with causal real FIRs (encoding, source, tap)."""
        filters = ConvolutionFilters(taps, dt=dt)
        if len(filters.shape) != 3:
            raise ValueError("Source filters require (encoding, source, tap)")
        return cls.dense(
            np.any(filters.taps != 0, axis=-1).astype(float),
            names=names,
            filters=filters,
        )

    @classmethod
    def frequency_dense(
        cls,
        weights: Optional[Any] = None,
        frequencies: Optional[Any] = None,
        *,
        coefficients: Optional[Any] = None,
        names: Optional[Iterable[str]] = None,
        name: Optional[str] = None,
        conjugate: bool = False,
        reciprocal_pairs: bool = False,
        **kwargs: Any,
    ) -> "SourceEncoding":
        """Create frequency-dependent dense source encoding.

        Args:
            weights: Complex tensor with shape
                ``(n_frequency, n_encoded, n_source)``.
            reciprocal_pairs: Store alternating shot and reciprocal fields as
                (frequency, shot, 1 + receivers). Column zero drives that shot.
                Remaining columns drive the receivers for its paired field.
            frequencies: Physical frequency for every tensor slice, in Hz or
                as a frequency quantity (``[5.0, 7.0] * u.Hz``).
            names: Optional encoded-field names.
            name: Optional encoding name.
            conjugate: Conjugate coefficients lazily in Sauce.

        Saved simulations materialize the tensor and its small frequency axis
        in HDF5. Inline JSON serialization is intentionally unsupported.
        """

        if weights is not None and coefficients is not None:
            raise TypeError("Use either weights or coefficients, not both")
        if coefficients is not None:
            warnings.warn(
                "SourceEncoding.frequency_dense(coefficients=...) is "
                "deprecated; use weights= with encoding-major axes instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            weights = np.swapaxes(np.asarray(coefficients), -1, -2)
        if weights is None:
            raise TypeError("SourceEncoding.frequency_dense() requires weights")
        if frequencies is None:
            raise TypeError("SourceEncoding.frequency_dense() requires frequencies")
        tensor = _source_coefficient_array(
            weights,
            ndim=3,
            label="frequency-dependent dense weights",
        )
        n_fields = int(tensor.shape[1]) * (2 if reciprocal_pairs else 1)
        field_names = (
            _source_names(names, n_fields)
            if names is not None
            else [f"field_{index:06d}" for index in range(1, n_fields + 1)]
        )
        fields = [EncodedSource(name=field_name) for field_name in field_names]
        return cls(
            encoding_type="FrequencyDense",
            name=name,
            fields=fields,
            weights=tensor,
            reciprocal_pairs=reciprocal_pairs,
            frequencies=frequencies,
            conjugate_coefficients=conjugate,
            **kwargs,
        )

    @classmethod
    def hdf5(
        cls,
        file: Union[str, Path],
        *,
        dataset: str,
        name: Optional[str] = None,
        field_names_dataset: Optional[str] = None,
        frequencies_dataset: Optional[str] = None,
        count: Optional[int] = None,
        conjugate: bool = False,
        **kwargs: Any,
    ) -> "SourceEncoding":
        """Create HDF5 dense source encoding.

        Static weights use h5py shape ``(field, source, complex=2)``.
        Frequency-dependent weights use shape
        ``(frequency, field, source, complex=2)`` and require
        ``frequencies_dataset``.
        """

        legacy_reference_dataset = kwargs.pop("reference_coordinates_dataset", None)
        if legacy_reference_dataset is not None:
            warnings.warn(
                "reference_coordinates_dataset is deprecated and ignored; Sauce "
                "computes encoded-source reference coordinates from source geometry",
                DeprecationWarning,
                stacklevel=2,
            )
        return cls(
            encoding_type="HDF5Dense",
            name=name,
            file=file,
            dataset=dataset,
            field_names_dataset=field_names_dataset,
            frequencies_dataset=frequencies_dataset,
            count=count,
            conjugate_coefficients=conjugate,
            **kwargs,
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SourceEncoding":
        payload = copy.deepcopy(dict(data))
        encoding_type = payload.pop("_type", payload.pop("encoding_type", None))
        if encoding_type is None:
            raise ValueError("SourceEncoding payload requires _type or encoding_type")
        if encoding_type == "Named":
            fields = [
                EncodedSource.from_named_fs(field)
                for field in payload.pop("fields", [])
            ]
        elif encoding_type == "JsonDense":
            fields = [
                EncodedSource.from_dense_fs(field)
                for field in payload.pop("fields", [])
            ]
        else:
            fields = []
        legacy_reference_dataset = payload.pop(
            "reference_coordinates_dataset",
            None,
        )
        return cls(
            encoding_type=encoding_type,
            filters=payload.pop("convolution", None),
            name=payload.pop("name", None),
            fields=fields,
            file=payload.pop("file", None),
            dataset=payload.pop("dataset", None),
            field_names_dataset=payload.pop("field_names_dataset", None),
            frequencies_dataset=payload.pop("frequencies_dataset", None),
            count=payload.pop("count", payload.pop("field_count", None)),
            conjugate_coefficients=payload.pop("conjugate_coefficients", False),
            reciprocal_pairs=payload.pop("reciprocal_pairs", False),
            extra=payload,
            **(
                {"reference_coordinates_dataset": legacy_reference_dataset}
                if legacy_reference_dataset is not None
                else {}
            ),
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        payload = self._to_fs_weights(ctx)
        if self.reciprocal_pairs:
            payload["reciprocal_pairs"] = True
        if self.filters is not None:
            if self.filters.shape[:2] != (
                self.field_count,
                (
                    self.weights.shape[-1]
                    if self.weights is not None
                    else self.filters.shape[1]
                ),
            ):
                raise ValueError("Source filter dimensions differ from source encoding")
            payload["convolution"] = self.filters.to_fs(
                ctx, path="inputs/acquisition/source_encoding/convolution"
            )
        return payload

    def _to_fs_weights(self, ctx: Any = None) -> Any:
        self.validate_dense_shape()
        if isinstance(self._storage, _TimeQuadratureSourceEncoding):
            return {
                "_type": "TimeQuadrature",
                "name": self.field_names()[0],
                "times": contract_quantity(self._storage.times, "s"),
                "amplitudes": self._storage.amplitudes.tolist(),
                "source_ids": self._storage.source_ids.tolist(),
                **(
                    {"conjugate_coefficients": True}
                    if self.conjugate_coefficients
                    else {}
                ),
            }
        store = getattr(ctx, "store", None) if ctx is not None else None
        if self.encoding_type == "FrequencyDense":
            if store is None:
                raise ValueError(
                    "FrequencyDense source encoding requires a simulation/project "
                    "store so coefficients can be materialized in HDF5"
                )
            tensor = self.weights
            assert tensor is not None and self.frequencies is not None
            n_frequency, n_field, n_source = tensor.shape

            def coefficient_chunks() -> Iterator[np.ndarray]:
                target_bytes = 32 * 1024 * 1024
                slice_bytes = max(
                    1,
                    n_field * n_source * 2 * np.dtype(np.float32).itemsize,
                )
                slices_per_chunk = max(1, target_bytes // slice_bytes)
                for start in range(0, n_frequency, slices_per_chunk):
                    stop = min(n_frequency, start + slices_per_chunk)
                    values = tensor[start:stop]
                    split = np.empty((*values.shape, 2), dtype=np.float32)
                    split[..., 0] = values.real
                    split[..., 1] = values.imag
                    yield split

            ref = store.put_array_chunks(
                "inputs/acquisition/source_encoding/coefficients",
                (n_frequency, n_field, n_source, 2),
                coefficient_chunks,
                attrs={
                    "fs_kind": "source_encoding_coefficients",
                    "frequency_axis_hash": hashlib.sha256(
                        memoryview(self.frequencies.data).cast("B")
                    ).hexdigest(),
                },
                dims=(
                    ("frequency", "shot", "load", "complex")
                    if self.reciprocal_pairs
                    else ("frequency", "field", "source", "complex")
                ),
                dtype=np.float32,
            )
            frequency_ref = store.put_array_chunks(
                "inputs/acquisition/source_encoding/frequencies",
                (n_frequency,),
                lambda: (self.frequencies,),
                attrs={
                    "fs_kind": "source_encoding_frequencies",
                    "units": "Hz",
                },
                dims=("frequency",),
                dtype=np.float64,
            )
            payload = {
                "_type": "HDF5Dense",
                **({"name": self.name} if self.name is not None else {}),
                **ref.to_fs(),
                "frequencies_dataset": frequency_ref.clean_dataset,
                **(
                    {"conjugate_coefficients": True}
                    if self.conjugate_coefficients
                    else {}
                ),
            }
            field_names = self.field_names()
            default_names = [
                f"field_{index:06d}" for index in range(1, len(field_names) + 1)
            ]
            if field_names != default_names:
                names_ref = store.put_string_array(
                    "inputs/acquisition/source_encoding/field_names",
                    field_names,
                    dimension="field",
                    attrs={"fs_kind": "source_encoding_field_names"},
                )
                payload["field_names_dataset"] = names_ref.clean_dataset
            return payload

        if self.encoding_type == "JsonDense" and store is not None:
            matrix = self.weights
            assert matrix is not None
            n_field, n_source = matrix.shape

            def coefficient_chunks() -> Iterator[np.ndarray]:
                target_bytes = 32 * 1024 * 1024
                row_bytes = max(1, n_source * 2 * np.dtype(np.float32).itemsize)
                rows_per_chunk = max(1, target_bytes // row_bytes)
                for start in range(0, n_field, rows_per_chunk):
                    stop = min(n_field, start + rows_per_chunk)
                    values = matrix[start:stop, :]
                    split = np.empty((*values.shape, 2), dtype=np.float32)
                    split[..., 0] = values.real
                    split[..., 1] = values.imag
                    yield split

            ref = store.put_array_chunks(
                "inputs/acquisition/source_encoding/coefficients",
                (n_field, n_source, 2),
                coefficient_chunks,
                attrs={"fs_kind": "source_encoding_coefficients"},
                dims=("field", "source", "complex"),
                dtype=np.float32,
            )
            payload = {
                "_type": "HDF5Dense",
                **({"name": self.name} if self.name is not None else {}),
                **ref.to_fs(),
                **(
                    {"conjugate_coefficients": True}
                    if self.conjugate_coefficients
                    else {}
                ),
            }
            field_names = self.field_names()
            default_names = [f"field_{index:06d}" for index in range(1, n_field + 1)]
            if field_names != default_names:
                names_ref = store.put_string_array(
                    "inputs/acquisition/source_encoding/field_names",
                    field_names,
                    dimension="field",
                    attrs={"fs_kind": "source_encoding_field_names"},
                )
                payload["field_names_dataset"] = names_ref.clean_dataset
            return payload

        payload = {
            "_type": self.encoding_type,
            **({"name": self.name} if self.name is not None else {}),
        }
        if self.encoding_type == "Named":
            payload["fields"] = [field.to_named_fs() for field in self.fields]
        elif self.encoding_type == "JsonDense":
            assert self.weights is not None
            if self.weights.size > 256:
                raise ValueError(
                    "JsonDense source encoding is limited to 256 coefficients; "
                    "save through a simulation/project context to materialize HDF5"
                )
            payload["fields"] = [field.to_dense_fs() for field in self.fields]
        else:
            assert self.file is not None
            payload["file"] = _path_to_fs(self.file, ctx)
            payload["dataset"] = self.dataset
            if self.field_names_dataset is not None:
                payload["field_names_dataset"] = self.field_names_dataset
            if self.frequencies_dataset is not None:
                payload["frequencies_dataset"] = self.frequencies_dataset
        if self.conjugate_coefficients:
            payload["conjugate_coefficients"] = True
        return merge_extra(payload, self.extra, "SourceEncoding")

    def _resolve_project_reference(self, project_path: Path) -> None:
        """Resolve a loaded local coefficient reference without reading weights."""

        if self.filters is not None:
            self.filters.resolve(project_path)
        if not isinstance(self._storage, _HDF5SourceEncoding):
            return
        text = str(self._storage.file)
        if text.startswith("remote:") or "://" in text:
            return
        path = Path(text).expanduser()
        if not path.is_absolute():
            self._storage.file = project_path / path

    @property
    def field_count(self) -> Optional[int]:
        if self.encoding_type == "HDF5Dense":
            if (
                self.count is None
                and self.file is not None
                and Path(self.file).is_file()
            ):
                with h5py.File(self.file, "r") as h5:
                    shape = h5[self.dataset].shape
                if len(shape) not in {3, 4} or shape[-1] != 2:
                    raise ValueError(
                        "Source encoding requires a split-complex rank-3 or rank-4 tensor"
                    )
                assert isinstance(self._storage, _HDF5SourceEncoding)
                self._storage.count = shape[-3] * (2 if self.reciprocal_pairs else 1)
            return self.count
        return len(self.fields)

    def field_names(self) -> List[str]:
        if self.encoding_type == "HDF5Dense":
            if self.file is None or not Path(self.file).is_file():
                return []
            if self.field_names_dataset is None:
                return []
            with h5py.File(self.file, "r") as h5:
                dataset = h5[self.field_names_dataset]
                if dataset.ndim != 1:
                    raise ValueError(
                        "Source field names must be a one-dimensional dataset"
                    )
                names = dataset.asstr()[:].tolist()
            return _source_names(names, self.field_count or len(names))
        return [
            field.name if field.name is not None else f"field_{index:06d}"
            for index, field in enumerate(self.fields, start=1)
        ]

    def reference_coordinate_values(self, geometry: SourceGeometry) -> List[Any]:
        """Return encoded field references while preserving coordinate metadata."""

        if self.encoding_type == "HDF5Dense":
            raise ValueError("HDF5 source-encoding reference coordinates are external")

        needs_computed_reference = any(
            field.reference_coordinates is None for field in self.fields
        )
        bulk_storage = (
            geometry._storage
            if isinstance(geometry._storage, _BulkSourceGeometry)
            else None
        )
        source_values: List[Any] = []
        index_by_name: Dict[str, int] = {}
        frame = bulk_storage.frame if bulk_storage is not None else None
        if needs_computed_reference and bulk_storage is None:
            source_values = geometry.coordinate_values()
            frame = next(
                (
                    value.__dict__["_frame"]
                    for value in source_values
                    if isinstance(value, CoordinateValue) and "_frame" in value.__dict__
                ),
                None,
            )
            source_names = geometry.point_names()
            index_by_name = {name: index for index, name in enumerate(source_names)}
        elif needs_computed_reference and self.encoding_type == "Named":
            source_names = geometry.point_names()
            index_by_name = {name: index for index, name in enumerate(source_names)}
        refs = []

        for field_index, field_obj in enumerate(self.fields):
            explicit_ref = field_obj.reference_coordinates
            if explicit_ref is not None:
                refs.append(copy.deepcopy(explicit_ref))
                continue

            if bulk_storage is not None and self.encoding_type == "Named":
                indices = np.fromiter(
                    (index_by_name[str(source)] for source in field_obj.terms),
                    dtype=np.int64,
                    count=len(field_obj.terms),
                )
                weights = np.fromiter(
                    (
                        _coefficient_abs(coefficient)
                        for coefficient in field_obj.terms.values()
                    ),
                    dtype=np.float64,
                    count=len(field_obj.terms),
                )
                active = weights != 0.0
                source_coords = bulk_storage.coordinates[indices[active]]
                weights = weights[active]
                source_units = bulk_storage.units
                source_system = bulk_storage.system
            elif self.encoding_type == "Named":
                weights = np.zeros(len(source_values), dtype=float)
                for source, coefficient in field_obj.terms.items():
                    weights[index_by_name[str(source)]] += _coefficient_abs(coefficient)
                active_indices = np.flatnonzero(weights != 0.0)
                source_coords, source_units, source_system = _source_coordinate_matrix(
                    [source_values[index] for index in active_indices]
                )
                weights = weights[active_indices]
            elif isinstance(self._storage, _FrequencyDenseSourceEncoding):
                tensor = self._storage.coefficients
                if self.reciprocal_pairs:
                    shot, leg = divmod(field_index, 2)
                    selected = tensor[:, shot, 1:] if leg else tensor[:, shot, :1]
                    points = (
                        slice(tensor.shape[1], None) if leg else slice(shot, shot + 1)
                    )
                else:
                    selected = tensor[:, field_index, :]
                    points = slice(None)
                weights = np.sqrt(np.mean(np.abs(selected) ** 2, axis=0))
                if bulk_storage is not None:
                    source_coords = bulk_storage.coordinates[points]
                    source_units = bulk_storage.units
                    source_system = bulk_storage.system
                else:
                    source_coords, source_units, source_system = (
                        _source_coordinate_matrix(source_values[points])
                    )
                active = weights != 0.0
                source_coords = source_coords[active]
                weights = weights[active]
            elif bulk_storage is not None:
                weights = np.abs(np.asarray(field_obj.coefficients))
                if len(weights) != len(bulk_storage.coordinates):
                    raise ValueError(
                        "JsonDense coefficient count must match physical "
                        "source-point count"
                    )
                active = weights != 0.0
                source_coords = bulk_storage.coordinates[active]
                weights = weights[active]
                source_units = bulk_storage.units
                source_system = bulk_storage.system
            else:
                if field_obj.coefficients is None:
                    raise ValueError("Dense DistributedSource requires coefficients")
                weights = np.asarray(
                    [_coefficient_abs(value) for value in field_obj.coefficients],
                    dtype=float,
                )
                if len(weights) != len(source_values):
                    raise ValueError(
                        "JsonDense coefficient count must match physical "
                        "source-point count"
                    )
                active_indices = np.flatnonzero(weights != 0.0)
                source_coords, source_units, source_system = _source_coordinate_matrix(
                    [source_values[index] for index in active_indices]
                )
                weights = weights[active_indices]
            total = float(np.sum(weights))
            if total <= 0.0:
                raise ValueError("Cannot compute reference coordinates for zero field")
            reference = np.average(
                source_coords,
                axis=0,
                weights=weights,
            )
            if source_units is not None or source_system is not None:
                refs.append(
                    _framed(
                        CoordinateValue(
                            reference.tolist(),
                            units=copy.copy(source_units),
                            system=source_system,
                        ),
                        frame,
                    )
                )
            else:
                refs.append(reference)
        return refs

    def reference_coordinates(self, geometry: SourceGeometry) -> np.ndarray:
        """Return encoded field reference coordinates when computable."""

        refs = self.reference_coordinate_values(geometry)
        return np.asarray(
            [_coordinate_array(reference) for reference in refs],
            dtype=float,
        )

    def scaled_source(
        self,
        index: int,
        factor: Any,
        *,
        source_name: Optional[str] = None,
    ) -> "SourceEncoding":
        """Return a copy whose weights on one physical source are scaled.

        Implements the solver's per-source multiplier ``C = E diag(q)``
        (``Acquisition/source_signature``) for one frequency-independent
        complex ``factor``: every encoded field's coefficient on physical
        source ``index`` (zero-based, source-geometry order) is multiplied by
        ``factor``.  A conjugated encoding stores ``conj(factor)`` so the
        effective coefficient is still multiplied by ``factor``.  Named
        encodings address sources by name, so ``source_name`` is required
        for them; a source no field references is left alone.

        Raises:
            ValueError: For HDF5-backed weights (stored externally) or a
                Named encoding without ``source_name``.
            IndexError: If ``index`` is outside the dense source axis.
        """

        value = complex(factor)
        if not np.isfinite(value.real) or not np.isfinite(value.imag):
            raise ValueError("source scale factor must be finite")
        stored = value.conjugate() if self.conjugate_coefficients else value
        encoding = copy.deepcopy(self)
        storage = encoding._storage
        if isinstance(storage, (_DenseSourceEncoding, _FrequencyDenseSourceEncoding)):
            weights = np.array(storage.coefficients, dtype=np.complex128, copy=True)
            shots = weights.shape[1] if self.reciprocal_pairs else 0
            count = weights.shape[-1] + (shots - 1 if shots else 0)
            if index < 0 or index >= count:
                raise IndexError("source index is outside the encoding weights")
            if index < shots:
                weights[:, index, 0] *= stored
            else:
                weights[..., index - shots + 1 if shots else index] *= stored
            storage.coefficients = weights
            return encoding
        if isinstance(storage, _NamedSourceEncoding):
            if source_name is None:
                raise ValueError("Named source encodings need the source name")
            for encoded in storage.fields:
                if source_name in encoded.terms:
                    encoded.terms[source_name] = (
                        _complex_value(encoded.terms[source_name]) * stored
                    )
            return encoding
        raise ValueError(
            "HDF5 source-encoding weights are stored externally and cannot be "
            "scaled in place"
        )

    def conjugated(self) -> "SourceEncoding":
        """Return a lazy conjugated view without copying weight arrays."""

        encoding = copy.copy(self)
        encoding._storage = copy.copy(self._storage)
        if isinstance(
            encoding._storage,
            (
                _NamedSourceEncoding,
                _DenseSourceEncoding,
                _FrequencyDenseSourceEncoding,
            ),
        ):
            encoding._storage.fields = [copy.copy(field) for field in self.fields]
        encoding.conjugate_coefficients = not self.conjugate_coefficients
        return encoding

    def time_reversed(self) -> "SourceEncoding":
        """Return harmonic time reversal; causal FIR reversal needs an explicit time origin."""
        if self.filters is not None:
            raise ValueError(
                "Time reversal of causal convolution filters requires explicitly reversed taps and a time origin"
            )
        return self.conjugated()


from frequensolve.seismic._legacy_source_types import (  # noqa: E402
    CompoundSource,
    RuptureSource,
    Source,
    SourceGroup,
)
