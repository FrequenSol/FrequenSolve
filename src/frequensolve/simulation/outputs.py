"""Output request objects for traces, ParaView files, wavefields, and units."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
    cast,
    overload,
)

import numpy as np
import xarray as xr

from frequensolve.geometry.frame import (
    _axis_default_units,
    _axis_dimension,
    _axis_units,
)
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.seismic.receivers import (
    ReceiverComponent,
    ReceiverDevice,
)
from frequensolve.units import (
    UnitDefaults,
    UnitInputs,
    _as_unit_defaults,
    _frequencies_in_hz,
    _is_unitless,
    _with_units,
    is_quantity,
    unit_expression,
)
from frequensolve.util.fields import canonical_fields
from frequensolve.util.mixins import (
    ExtraFieldsMixin,
    TypeTaggedMixin,
    fs_serialize,
    merge_extra,
)

if TYPE_CHECKING:
    from frequensolve.physics import ReceiverExpression
    from frequensolve.simulation.time import TimeOutput

__all__ = [
    "AxisAlignedPlane",
    "Output",
    "OutputUnits",
    "JobOutputs",
    "ParaViewOutput",
    "ParaViewItem",
    "ParaviewOutput",
    "TraceOutput",
    "VtkItem",
    "VtkOutput",
    "WavefieldOutput",
    "field",
    "info",
    "output_property",
    "outputs",
    "paraview",
    "vtk",
    "wavefield",
]

_OUTPUT_DIMENSIONS = {
    "length",
    "time",
    "mass",
    "frequency",
    "velocity",
    "density",
    "pressure",
    "stress",
    "strain",
    "force",
    "moment",
    "attenuation",
    "wavenumber",
    "conductivity",
    "permittivity",
    "permeability",
    "efield",
    "bfield",
}


def _time_output(schedule: Any) -> TimeOutput | None:
    from frequensolve.simulation.time import TimeOutput

    if isinstance(schedule, Mapping):
        schedule = TimeOutput.from_fs(schedule)
    if schedule is not None and not isinstance(schedule, TimeOutput):
        raise TypeError("schedule must be a TimeOutput")
    if schedule is not None and schedule._legacy.write_initial is not None:
        raise ValueError(
            "write_initial belongs to legacy job-level schedules. "
            "Use times to select specific samples."
        )
    return schedule


def _relative_output_path(path: Union[str, Path], field: str = "path") -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"{field} must be a string or path-like value")
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError(f"{field} must be a string or path-like value")
    value = Path(raw)
    if (
        not raw
        or value.is_absolute()
        or value == Path()
        or ".." in value.parts
        or any(character in raw for character in ("\\", "\x00", "\n", "\r"))
    ):
        raise ValueError(
            f"{field} must be a safe relative path below the job result directory"
        )
    return str(value)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _drop_none(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


@overload
def _choice(value: str, choices: set[str], field: str) -> str: ...


@overload
def _choice(value: None, choices: set[str], field: str) -> None: ...


def _choice(value: Optional[str], choices: set[str], field: str) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).lower()
    if normalized not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"{field} must be one of: {allowed}")
    return normalized


def _normalize_parts(parts: Optional[Union[str, Iterable[str]]]) -> Optional[List[str]]:
    if parts is None:
        return None
    aliases = {
        "re": "real",
        "real": "real",
        "im": "imag",
        "imag": "imag",
        "imaginary": "imag",
        "abs": "abs",
        "mag": "abs",
        "magnitude": "abs",
    }
    raw_values = [str(part).lower() for part in _as_list(parts)]
    invalid = [part for part in raw_values if part not in aliases]
    if invalid:
        allowed = ", ".join(sorted(aliases))
        raise ValueError(f"VtkOutput.parts must use only: {allowed}")
    return [aliases[part] for part in raw_values]


def _as_output_sequence(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (Output, Mapping)):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def _canonical_field_list(fields: Iterable[str]) -> List[str]:
    return canonical_fields(_as_list(fields))


def _paraview_sources(
    sources: Optional[Union[int, str, Iterable[int]]],
) -> Optional[List[int]]:
    if sources is None:
        return None
    if isinstance(sources, str):
        if sources.strip().lower() == "all":
            return None
        raise ValueError("VtkOutput.sources must be an int, iterable of ints, or 'all'")
    if isinstance(sources, (int, np.integer)):
        return [int(sources)]
    return [int(source_id) for source_id in sources]


def _paraview_upscale(value: Any) -> int:
    """Validate and normalize target mesh upscaling."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("ParaView target mesh upscale must be an integer from 0 to 2")
    upscale = int(value)
    if not 0 <= upscale <= 2:
        raise ValueError("ParaView target mesh upscale must be an integer from 0 to 2")
    return upscale


def _plane_payload(
    system: Any,
    axis: Any,
    value: Any,
    units: Any = None,
    tolerance: Any = None,
    tolerance_units: Any = None,
) -> Dict[str, Any]:
    """Return a plane selection with its value and tolerance given units.

    The axis of ``system`` decides the dimension: angle axes of a
    cylindrical, spherical or geographic system take angles.
    """

    dimension = _axis_dimension(system, axis)
    what = f"Plane {axis!r}"
    payload = {
        "kind": "plane",
        "system": system,
        "axis": axis,
        "value": _with_units(
            _checked_plane_value(value, system, axis, what),
            dimension,
            _axis_units(system, axis, units, what=what),
        ),
    }
    if tolerance is not None:
        payload["tolerance"] = _with_units(
            _checked_plane_value(tolerance, system, axis, what),
            dimension,
            _axis_units(system, axis, tolerance_units, what=what),
        )
    return payload


def _checked_plane_value(value: Any, system: Any, axis: Any, what: str) -> Any:
    """Return ``value``, after checking a quantity fits the plane axis."""

    if is_quantity(value):
        _axis_units(system, axis, value.units, what=what)
    elif isinstance(value, Mapping) and value.get("units"):
        _axis_units(system, axis, value["units"], what=what)
    return value


@dataclass(frozen=True, init=False)
class AxisAlignedPlane(UnitInputs):
    """Axis-aligned ParaView surface-selection plane.

    Pass exactly one coordinate keyword, such as ``AxisAlignedPlane(x=0.5*u.km)``,
    or pass an explicit axis name with a value, such as
    ``AxisAlignedPlane("offset", 0.5*u.km)``. A bare value or tolerance is in
    ``units`` / ``tolerance_units``, else in the simulation's default length
    (metres unless the project or simulation sets another); on angular axes
    such as ``theta`` it is in the default angle (degrees unless set there).
    """

    axis: str
    value: Any
    system: str = "global"
    units: Optional[Any] = None
    tolerance: Optional[Any] = None
    tolerance_units: Optional[Any] = None

    def __init__(
        self,
        axis: Optional[str] = None,
        value: Any = None,
        *,
        system: str = "global",
        units: Optional[Any] = None,
        tolerance: Optional[Any] = None,
        tolerance_units: Optional[Any] = None,
        **coordinates,
    ):
        if axis is None and value is None:
            if len(coordinates) != 1:
                raise ValueError("AxisAlignedPlane requires exactly one axis value")
            axis, value = next(iter(coordinates.items()))
        elif axis is None or value is None or coordinates:
            raise ValueError(
                "Pass either AxisAlignedPlane(x=value) or "
                "AxisAlignedPlane(axis, value)"
            )

        object.__setattr__(self, "axis", str(axis))
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "system", str(system))
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "tolerance_units", tolerance_units)

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report a bare value or tolerance without their units."""

        dimension = _axis_dimension(self.system, self.axis)
        units = _as_unit_defaults(defaults).unit_for(dimension)
        if dimension == "angle":
            units = _axis_default_units(self.system, self.axis)
        if self.units is None and _is_unitless(self.value):
            yield "value", units, self.value
        if self.tolerance_units is None and _is_unitless(self.tolerance):
            yield "tolerance", units, self.tolerance

    def to_fs(self, ctx=None) -> Dict[str, Any]:
        """Serialize to the solver surface-selection payload."""

        return _plane_payload(
            self.system,
            self.axis,
            self.value,
            self.units,
            self.tolerance,
            self.tolerance_units,
        )


@dataclass(kw_only=True)
class Output(TypeTaggedMixin, ExtraFieldsMixin):
    """Base class for job output requests.

    Paths are relative to the job result directory.

    Args:
        name: Output name.
        path: Output path relative to the job result directory.
        schedule: Per-output sample cadence for direct transient jobs.
        extra: Additional solver-facing output fields.
    """

    name: str = ""
    path: Optional[Union[str, Path]] = None
    extra: Dict = field(default_factory=dict)
    schedule: TimeOutput | None = None

    def _schedule_payload(self) -> Dict[str, Any]:
        return {"schedule": self.schedule.to_fs()} if self.schedule is not None else {}

    def to_fs(self, ctx=None) -> Dict:
        """Serialize the output request.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible output payload.
        """

        payload = {
            "_type": self.__class__.__name__,
            "name": self.name,
            "path": self.path,
            **self._schedule_payload(),
        }
        return merge_extra(payload, self.extra, self.__class__.__name__)

    @classmethod
    def from_fs(cls, data: Dict) -> "Output":
        """Deserialize a type-tagged output payload.

        Args:
            data: Serialized output mapping containing ``_type``.

        Returns:
            Concrete output request.
        """

        output_types: Dict[str, Type[Output]] = {
            "TraceOutput": TraceOutput,
            "VtkOutput": VtkOutput,
            "ParaViewOutput": VtkOutput,
            "ParaviewOutput": VtkOutput,
            "WavefieldOutput": WavefieldOutput,
        }
        return cls.dispatch_from_fs(data, output_types)


@dataclass(kw_only=True)
class TraceOutput(Output):
    """Receiver trace output request.

    Released Sauce producers publish ``<path>/traces.h5``. Development
    producers may publish immutable generation segments instead. Resolve
    both layouts through the job's trace manifest.

    Args:
        path: Trace output directory relative to the job result directory.
        keep_history: Keep each superseded pack under
            ``<path>/history/<generation>/`` instead of discarding it, e.g. to
            retain the traces of every FWI iteration run in one job directory.
            Immutable generation producers retain superseded manifests and
            segments in their original generation directories when enabled.
        **kwargs: Additional solver-facing trace output fields.
            For a transient job, set ``frequencies_hz`` for a spectral comb.
            ``spectra_only`` defaults to true when a comb is given. Set
            ``frequency_derivative_order`` and ``laplace_derivative_order``
            to save derivatives through that order in the same spectra file.

    Raises:
        ValueError: If ``path`` is absolute.
    """

    path: Optional[Union[str, Path]] = None
    keep_history: bool = False
    shard_samples: int | None = None
    rate_operator: bool | None = None

    def __init__(
        self,
        path: Union[str, Path] = "traces",
        keep_history: bool = False,
        *,
        schedule: TimeOutput | None = None,
        shard_samples: int | None = None,
        rate_operator: bool | None = None,
        **kwargs,
    ):
        """Create a trace output request with a job-relative path."""

        self.path = _relative_output_path(path)
        if not isinstance(keep_history, bool):
            raise TypeError("keep_history must be a boolean")
        self.keep_history = keep_history
        self.schedule = _time_output(schedule)
        if self.schedule is not None:
            legacy = self.schedule._legacy
            if shard_samples is None:
                shard_samples = legacy.shard_samples
            if rate_operator is None:
                rate_operator = legacy.rate_operator
            if legacy.shard_samples is not None or legacy.rate_operator is not None:
                self.schedule = replace(self.schedule)
        if shard_samples is not None:
            from frequensolve.simulation.time import _count

            _count(shard_samples, "shard_samples", 1)
        if rate_operator is not None and not isinstance(rate_operator, bool):
            raise TypeError("rate_operator must be boolean")
        self.shard_samples = shard_samples
        self.rate_operator = rate_operator
        if kwargs.get("frequencies_hz") is not None:
            # The solver reads this comb in Hz; quantities are converted here.
            kwargs["frequencies_hz"] = _frequencies_in_hz(
                _as_list(kwargs["frequencies_hz"])
                if not is_quantity(kwargs["frequencies_hz"])
                else kwargs["frequencies_hz"]
            )
        self._init_extra(None, **kwargs)

    def to_fs(self, ctx=None) -> Dict:
        """Serialize receiver trace output configuration.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible trace output payload.
        """

        payload: Dict[str, Any] = {"_type": self.__class__.__name__, "path": self.path}
        # Omitted when false so existing job fingerprints are unchanged.
        if self.keep_history:
            payload["keep_history"] = True
        payload.update(self._schedule_payload())
        if self.shard_samples is not None:
            payload["shard_samples"] = int(self.shard_samples)
        if self.rate_operator is not None:
            payload["rate_operator"] = self.rate_operator
        return merge_extra(payload, self.extra, self.__class__.__name__)

    @classmethod
    def from_fs(cls, data: Dict) -> "TraceOutput":
        """Deserialize receiver trace output configuration.

        Args:
            data: Serialized trace output payload.

        Returns:
            ``TraceOutput`` instance.
        """

        data = copy.deepcopy(data)
        data.pop("_type", None)
        return cls(
            path=data.pop("path", "traces"),
            keep_history=data.pop("keep_history", False),
            **data,
        )


@dataclass(kw_only=True)
class OutputUnits(ExtraFieldsMixin):
    """Default units for solver-produced output products.

    Args:
        geometry: Optional default units for geometric coordinates.
        dimensions: Units keyed by physical dimension name.
        defaults: Legacy/default dimension-unit mapping merged with
            ``dimensions``.
        fields: Units keyed by output field name.
        properties: Units keyed by material property name.
        extra: Additional solver-facing unit fields.
        **dimension_defaults: Convenience dimension-unit keywords such as
            ``length="m"`` or ``velocity="m/s"``.
    """

    geometry: Optional[str] = None
    dimensions: Dict[str, str] = field(default_factory=dict)
    fields: Dict[str, str] = field(default_factory=dict)
    properties: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        geometry: Optional[str] = None,
        *,
        dimensions: Optional[Mapping[str, str]] = None,
        defaults: Optional[Mapping[str, str]] = None,
        fields: Optional[Mapping[str, str]] = None,
        properties: Optional[Mapping[str, str]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **dimension_defaults,
    ):
        """Create output-unit defaults.

        Args:
            geometry: Default coordinate/geometry units.
            dimensions: Units keyed by physical dimension, such as ``length``.
            defaults: Legacy alias for ``dimensions``.
            fields: Units keyed by output field name.
            properties: Units keyed by material-property name.
        """

        self.geometry = unit_expression(geometry) if geometry is not None else None
        merged_dimensions: Dict[str, str] = {}
        for source in (defaults, dimensions, dimension_defaults):
            for key, value in dict(source or {}).items():
                if value is not None:
                    merged_dimensions[str(key)] = unit_expression(value)
        self.dimensions = merged_dimensions
        self.fields = {
            str(key): unit_expression(value)
            for key, value in dict(fields or {}).items()
            if value is not None
        }
        self.properties = {
            str(key): unit_expression(value)
            for key, value in dict(properties or {}).items()
            if value is not None
        }
        self._init_extra(extra)

    def to_fs(self, ctx=None) -> Dict[str, Any]:
        """Serialize output units for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible output-unit payload.
        """

        payload = _drop_none({"geometry": self.geometry})
        if self.dimensions:
            payload["dimensions"] = dict(self.dimensions)
        if self.fields:
            payload["fields"] = dict(self.fields)
        if self.properties:
            payload["properties"] = dict(self.properties)
        return merge_extra(payload, self.extra, "OutputUnits")

    @classmethod
    def from_fs(cls, data: Optional[Mapping[str, Any]]) -> "OutputUnits":
        """Deserialize output-unit configuration.

        Args:
            data: Serialized output-unit mapping, or ``None``.

        Returns:
            ``OutputUnits`` instance.
        """

        data = copy.deepcopy(dict(data or {}))
        dimension_defaults = {
            key: data.pop(key) for key in list(data) if key in _OUTPUT_DIMENSIONS
        }
        return cls(
            geometry=data.pop("geometry", None),
            dimensions=data.pop("dimensions", None),
            defaults=data.pop("defaults", None),
            fields=data.pop("fields", None),
            properties=data.pop("properties", None),
            extra=data,
            **dimension_defaults,
        )


@dataclass(kw_only=True)
class VtkItem(ExtraFieldsMixin):
    """Structured VTK/visualization output item.

    Args:
        kind: Item kind: ``"field"``, ``"property"``, or ``"info"``.
        value: Field, property, or metadata selector.
        name: Optional output name override.
        units: Optional output units. A sequence may be used for vector
            components.
        parts: Optional complex parts for field output, such as ``"real"`` or
            ``"abs"``.
        basis: Optional coordinate-basis projection specification.
        direction: Optional direction or coordinate-axis projection.
        components: Optional source component names for derived field output.
        system: Coordinate-system name used by basis/direction shortcuts.
        **kwargs: Additional solver-facing item fields.

    Raises:
        ValueError: If ``kind`` or ``parts`` are invalid.
    """

    kind: str
    value: str
    name: Optional[str] = None
    units: Optional[Union[str, Sequence[str]]] = None
    parts: Optional[List[str]] = None
    basis: Optional[Union[Sequence[str], Mapping[str, Any]]] = None
    direction: Optional[Union[str, Mapping[str, Any]]] = None
    source_components: Optional[List[str]] = None
    system: str = "global"
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        kind: str,
        value: str,
        *,
        name: Optional[str] = None,
        units: Optional[Union[str, Sequence[str]]] = None,
        parts: Optional[Union[str, Iterable[str]]] = None,
        basis: Optional[Union[Sequence[str], Mapping[str, Any]]] = None,
        direction: Optional[Union[str, Mapping[str, Any]]] = None,
        components: Optional[Iterable[str]] = None,
        system: str = "global",
        **kwargs,
    ):
        """Create a structured visualization output selector."""

        normalized = str(kind).lower()
        if normalized not in {"field", "property", "info"}:
            raise ValueError("VtkItem kind must be field, property, or info")
        self.kind = normalized
        self.value = str(value)
        self.name = name
        self.units = self._units(units)
        self.parts = _normalize_parts(parts)
        self.basis = copy.deepcopy(basis)
        self.direction = copy.deepcopy(direction)
        self.source_components = (
            [str(component) for component in components]
            if components is not None
            else None
        )
        self.system = str(system)
        self._init_extra(None, **kwargs)

    @staticmethod
    def _units(units: Optional[Union[str, Sequence[str]]]):
        if units is None:
            return None
        if isinstance(units, str):
            return unit_expression(units)
        return [unit_expression(unit) for unit in units]

    @property
    def _selector_key(self) -> str:
        if self.kind == "property":
            return "property"
        return self.kind

    def to_fs(self, ctx=None) -> Dict[str, Any]:
        """Serialize this ParaView item.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible ParaView item payload.
        """

        payload: Dict[str, Any] = {
            "kind": self.kind,
            self._selector_key: self.value,
        }
        if self.name is not None:
            payload["name"] = self.name
        if self.units is not None:
            payload["units"] = self.units
        if self.parts is not None and self.kind == "field":
            payload["parts"] = self.parts
        if self.source_components is not None:
            payload["components"] = self.source_components
        if self.basis is not None:
            payload["basis"] = self._basis_payload()
        if self.direction is not None:
            payload["direction"] = self._direction_payload()
        return merge_extra(payload, self.extra, "VtkItem")

    def _basis_payload(self) -> Dict[str, Any]:
        if isinstance(self.basis, Mapping):
            payload = copy.deepcopy(dict(self.basis))
            payload.setdefault("system", self.system)
            payload.setdefault("type", "coordinate_basis")
            return payload
        return {
            "type": "coordinate_basis",
            "system": self.system,
            "components": [str(component) for component in self.basis],
        }

    def _direction_payload(self) -> Dict[str, Any]:
        if isinstance(self.direction, Mapping):
            payload = copy.deepcopy(dict(self.direction))
            payload.setdefault("system", self.system)
            return payload
        return {"system": self.system, "axis": str(self.direction)}

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "VtkItem":
        """Deserialize a ParaView item payload.

        Args:
            data: Serialized item mapping.

        Returns:
            ``VtkItem`` instance.

        Raises:
            ValueError: If the payload does not identify an item selector.
        """

        payload = copy.deepcopy(dict(data))
        kind = payload.pop("kind", None)
        if kind is None:
            if "field" in payload:
                kind = "field"
            elif "property" in payload:
                kind = "property"
            elif "info" in payload:
                kind = "info"
            else:
                raise ValueError(
                    "ParaView item must define kind, field, property, or info"
                )
        key = "property" if kind == "property" else kind
        value = payload.pop(key)
        return cls(
            kind,
            value,
            name=payload.pop("name", None),
            units=payload.pop("units", None),
            parts=payload.pop("parts", None),
            basis=payload.pop("basis", payload.pop("frame", None)),
            direction=payload.pop("direction", None),
            components=payload.pop("components", None),
            **payload,
        )


ParaViewItem = VtkItem


# Stages at which Sauce writes a ParaView output (IO/ParaView/output_manager).
_VTK_EXECUTE_ON = {"solve", "final", "initial", "special", "none"}


def _validate_vtk_stage(options: dict) -> None:
    if "execute_on" in options:
        stage = str(options["execute_on"]).lower()
        if stage not in _VTK_EXECUTE_ON:
            raise ValueError(
                f"execute_on must be one of {sorted(_VTK_EXECUTE_ON)}, "
                f"got {options['execute_on']!r}"
            )
        options["execute_on"] = stage


@dataclass(kw_only=True)
class VtkOutput(UnitInputs, Output):
    """VTK/ParaView visualization output request.

    The public API intentionally exposes the common cases only: solution fields
    and material properties on the full domain, selected surfaces, or a sampling
    grid. Advanced fast solver fields can still be passed through ``extra`` or
    loaded from existing solver JSON.

    Args:
        name: Output name.
        path: Output directory relative to the job result directory.
        fields: Solution fields to output.
        properties: Material properties to output. Omit to let the solver
            choose: frequency-domain outputs then write whichever of ``vp``,
            ``vs`` and ``rho`` the model supplies (an acoustic model has no
            ``vs``; a poroelastic model given by ``k_dry``/``mu_dry`` has none)
            with ``Domain`` and ``Order``; transient outputs write none. Pass ``[]``
            to write no properties. A requested property the physics does not
            define is skipped with a solver warning. Material arrays take the
            lowercase property name (``"Vp"`` writes ``vp``).
        items: Explicit ``VtkItem`` objects or serialized item mappings.
        sources: Source ids to output. Omit or pass ``"all"`` to let the
            solver output every source.
        upscale: Legacy constructor-level mesh upscaling from 0 through 2.
            This is translated to ``target.mesh.upscale`` for volume and
            surface targets.
        show_pml: Whether to include PML regions.
        format: Writer format, one of ``"vtu"``, ``"xdmf"``, ``"xmf"``, or
            ``"vtr"``.
        encoding: Optional writer encoding.
        order: Linear (1) or quadratic (2) VTU cells. Use high_order=True for local mesh degrees.
        high_order: Use one VTU Lagrange cell per mesh element or selected
            side. Uses local solution mesh degrees and disables both the
            visualization order override and upscaling. Fields are nodal samples.
        parts: Optional complex parts for field output.
        target: Output target: ``"volume"``, ``"surface"``, ``"grid"``, or a
            target mapping.
        grid: Grid specification for grid-target output.
        surfaces: Optional model-surface selections or surface-selection objects.
        boundaries: Optional boundary-label selections.
        shell: Whether to output the model shell surface.
        plane: Optional plane selection.
        planes: Optional collection of plane selections.
        coordinates: Optional coordinate-system name for output coordinates.
        target_coordinates: Optional coordinate-system name for target
            selection coordinates.
        writer: Optional explicit writer payload.
        source: Optional source-selection payload.
        **kwargs: Additional solver-facing output fields. The default
            ``execute_on="solve"`` writes the result of each solve.
            Other supported stages are ``"final"`` (an alias for ``"solve"``),
            ``"initial"``, ``"special"`` and ``"none"``.

    VTU point coordinates are always in metres, whatever length unit the model
    was authored in; 2D meshes and grids lie in the x-y plane, with the model's
    vertical axis along y. Frequency-domain field arrays are named
    ``<field>_<source>_re``, ``_im`` and ``_abs``; transient samples are real
    and are named ``<field>_<source>``. Property arrays include ``Domain``, the
    model domain
    (layer or material region) id of each element, and on request ``Rank``,
    the MPI rank that owns each element (all zeros on one rank; outputs
    written before the rename call it ``Subdomain``, and ``plot_vtu`` reads
    either name).

    Raises:
        ValueError: If mutually exclusive item/field options conflict or any
            option is outside its supported set.
    """

    name: str = "ParaView"
    path: Union[str, Path] = "ParaView"
    fields: Optional[List[str]] = None
    properties: Optional[List[str]] = None
    items: Optional[List[Any]] = None
    sources: Optional[List[int]] = None
    show_pml: bool = True
    format: str = "vtu"
    encoding: Optional[str] = None
    order: Optional[int] = None
    high_order: bool = False
    parts: Optional[List[str]] = None
    target: Optional[Union[str, Mapping[str, Any]]] = None
    grid_spec: Optional[Any] = None
    surfaces: Optional[List[Union[str, int, AxisAlignedPlane, Mapping[str, Any]]]] = (
        None
    )
    boundaries: Optional[List[str]] = None
    shell: bool = False
    plane: Optional[Union[AxisAlignedPlane, Mapping[str, Any]]] = None
    coordinates: Optional[str] = None
    target_coordinates: Optional[str] = None
    writer: Optional[Mapping[str, Any]] = None
    source: Optional[Mapping[str, Any]] = None
    _target_mesh: Dict[str, Any] = field(default_factory=dict, repr=False)

    _FORMATS = {"vtu", "xdmf", "xmf", "vtr"}
    _TARGETS = {"volume", "surface", "grid", "property_mesh"}
    _PARTS = {"re", "real", "im", "imag", "imaginary", "abs", "mag", "magnitude"}

    def __init__(
        self,
        name: str = "ParaView",
        path: Union[str, Path] = "ParaView",
        fields: Optional[Iterable[str]] = None,
        properties: Optional[Iterable[str]] = None,
        items: Optional[Iterable[Union[VtkItem, Mapping[str, Any]]]] = None,
        sources: Optional[Union[int, str, Iterable[int]]] = None,
        upscale: Optional[int] = None,
        show_pml: bool = True,
        format: str = "vtu",
        encoding: Optional[str] = None,
        order: Optional[int] = None,
        parts: Optional[Union[str, Iterable[str]]] = None,
        target: Optional[Union[str, Mapping[str, Any]]] = None,
        grid: Optional[Any] = None,
        surfaces: Optional[
            Union[
                str,
                int,
                AxisAlignedPlane,
                Mapping[str, Any],
                Iterable[Union[str, int, AxisAlignedPlane, Mapping[str, Any]]],
            ]
        ] = None,
        boundaries: Optional[Union[str, Iterable[str]]] = None,
        shell: bool = False,
        plane: Optional[Union[AxisAlignedPlane, Mapping[str, Any]]] = None,
        planes: Optional[Iterable[Union[AxisAlignedPlane, Mapping[str, Any]]]] = None,
        coordinates: Optional[str] = None,
        target_coordinates: Optional[str] = None,
        writer: Optional[Mapping[str, Any]] = None,
        source: Optional[Mapping[str, Any]] = None,
        schedule: TimeOutput | None = None,
        high_order: Optional[bool] = None,
        **kwargs,
    ):
        """Create a VTK/ParaView visualization output request.

        Use ``fields`` and ``properties`` for common domain output, ``items``
        when you need per-item units/parts/basis metadata, and class helpers
        such as :meth:`surface` or :meth:`grid` for non-volume targets.
        """
        self.schedule = _time_output(schedule)
        writer_payload = copy.deepcopy(dict(writer or {}))
        if writer_payload:
            requested_format = str(format).lower()
            if requested_format == "xmf":
                requested_format = "xdmf"
            writer_format = _format_from_writer(writer_payload)
            if requested_format != "vtu" and writer_format != requested_format:
                raise ValueError("VtkOutput format conflicts with writer format")
            format = writer_format
            if (
                encoding is not None
                and writer_payload.get("encoding") is not None
                and writer_payload.get("encoding") != encoding
            ):
                raise ValueError("VtkOutput encoding conflicts with writer encoding")
            encoding = writer_payload.get("encoding", encoding)
        if items is not None and (
            fields is not None or properties is not None or parts is not None
        ):
            raise ValueError("Pass either items or fields/properties/parts, not both")

        self.name = name
        self.path = _relative_output_path(path)
        self.fields = _canonical_field_list(fields) if fields is not None else None
        self.properties = (
            None if properties is None else [str(prop) for prop in _as_list(properties)]
        )
        self.items = _paraview_items(items)
        self.sources = _paraview_sources(sources)
        self.show_pml = bool(show_pml)
        self.format = _choice(format, self._FORMATS, "VtkOutput.format")
        if self.format == "xmf":
            self.format = "xdmf"
        self.encoding = str(encoding).lower() if encoding is not None else None
        self.order = order
        self.parts = _normalize_parts(parts)
        self.target = self._normalize_target(target)
        self._target_mesh = {}
        self.grid_spec = copy.deepcopy(grid)
        self.surfaces = copy.deepcopy(_as_list(surfaces)) or None
        self.boundaries = [str(label) for label in _as_list(boundaries)] or None
        self.shell = bool(shell)
        plane_list = [copy.deepcopy(p) for p in _as_list(planes)]
        if plane is not None:
            plane_list.insert(0, copy.deepcopy(plane))
        self.plane = plane_list[0] if len(plane_list) == 1 else None
        self._planes = plane_list
        self.coordinates = coordinates
        self.target_coordinates = target_coordinates
        self.writer = writer_payload or None
        self.source = copy.deepcopy(dict(source)) if source is not None else None
        self._writer_extra = {
            key: value
            for key, value in writer_payload.items()
            if key not in {"format", "encoding"}
        }
        if upscale is not None:
            self._set_target_upscale(upscale)
        mesh = self.target.get("mesh") if isinstance(self.target, Mapping) else None
        if mesh is not None and not isinstance(mesh, Mapping):
            raise ValueError("target.mesh must be a mapping")
        if mesh and "high_order" in mesh:
            requested = mesh["high_order"]
            if not isinstance(requested, bool):
                raise ValueError("target.mesh.high_order must be a boolean")
            if high_order is not None and high_order is not requested:
                raise ValueError(
                    "VtkOutput high_order conflicts with target.mesh.high_order"
                )
            high_order = requested
        self.high_order = False if high_order is None else high_order
        self._validate_high_order()
        if self.order is not None:
            self.order = int(self.order)
        _validate_vtk_stage(kwargs)
        self._init_extra(None, **kwargs)

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report grid coordinates and plane mappings given without units."""

        defaults = _as_unit_defaults(defaults)
        if isinstance(self.grid_spec, Mapping):
            yield from _bare_grid_inputs("grid_spec", self.grid_spec, defaults)
        if isinstance(self.target, Mapping):
            if isinstance(self.target.get("grid"), Mapping):
                yield from _bare_grid_inputs(
                    "target['grid']", self.target["grid"], defaults
                )
            for index, item in enumerate(self.target.get("selection") or []):
                if isinstance(item, Mapping) and item.get("kind") == "plane":
                    yield from _bare_plane_inputs(
                        f"target['selection'][{index}]", item, defaults
                    )
        for index, plane in enumerate(self._planes):
            if isinstance(plane, Mapping):
                yield from _bare_plane_inputs(f"planes[{index}]", plane, defaults)
        for index, surface in enumerate(self.surfaces or []):
            if isinstance(surface, Mapping) and (
                surface.get("kind") == "plane" or {"axis", "value"} <= set(surface)
            ):
                yield from _bare_plane_inputs(f"surfaces[{index}]", surface, defaults)

    def _unit_children(self) -> Any:
        planes = [plane for plane in self._planes if isinstance(plane, UnitInputs)]
        if planes:
            yield "planes", planes

    @classmethod
    def property_mesh(
        cls, space: str, *, subdomain: Optional[str] = None, **kwargs
    ) -> "VtkOutput":
        """Export current physical properties on a named mesh control space.

        Uses the property's adapted leaf topology, independent of the solution
        mesh. Cells use linear vertex geometry; vertices are evaluated with
        live model geometry and material transforms. Requires a Sauce build
        supporting the ``property_mesh`` target. Only property items and VTU
        are supported.

        For an assembled imaging covector, pass
        ``source={"kind": "control_gradient", "control": "vp"}`` without
        property items. Native export writes binary VTU rank pieces and a PVTU
        index, with physical coordinates in metres and constrained control
        coefficients interpolated to leaf vertices. It adds no wave solves.
        The default gradient divides the assembled covector by constrained
        lumped mass before interpolation; the raw covector is a separate array.
        These are per-frequency gradient densities, not physical model updates.
        """
        if not str(space).strip():
            raise ValueError("property_mesh requires a named space")
        target = {"kind": "property_mesh", "space": str(space)}
        if subdomain is not None:
            target["subdomain"] = str(subdomain)
        return cls(target=target, **kwargs)

    @classmethod
    def domain(
        cls,
        *,
        high_order: bool = False,
        upscale: Optional[int] = None,
        **kwargs,
    ) -> "VtkOutput":
        """Create a visualization request for the full simulation domain.

        Args:
            high_order: Write VTU Lagrange cells at local mesh degrees and disable upscaling.
            upscale: Optional target mesh upscaling from 0 through 2. Omission
                uses the solver default of 0.
            **kwargs: Arguments forwarded to ``VtkOutput``.

        Returns:
            Output request targeting the full 2D or 3D simulation domain.
        """

        return cls(target="volume", high_order=high_order, upscale=upscale, **kwargs)

    @classmethod
    def volume(cls, **kwargs) -> "VtkOutput":
        """Create a full-domain output using the legacy helper name."""

        return cls.domain(**kwargs)

    @classmethod
    def surface(
        cls,
        surfaces: Optional[
            Union[
                str,
                int,
                AxisAlignedPlane,
                Mapping[str, Any],
                Iterable[Union[str, int, AxisAlignedPlane, Mapping[str, Any]]],
            ]
        ] = None,
        *,
        high_order: bool = False,
        upscale: Optional[int] = None,
        boundaries: Optional[Union[str, Iterable[str]]] = None,
        shell: bool = False,
        plane: Optional[Union[AxisAlignedPlane, Mapping[str, Any]]] = None,
        planes: Optional[Iterable[Union[AxisAlignedPlane, Mapping[str, Any]]]] = None,
        **kwargs,
    ) -> "VtkOutput":
        """Create a ParaView surface output request.

        Args:
            surfaces: Optional model surface names, indices, or selections to output.
            high_order: Write VTU Lagrange cells at local mesh degrees and disable upscaling.
            upscale: Optional target mesh upscaling from 0 through 2. Omission
                uses the solver default of 0.
            boundaries: Optional mesh boundary labels to output.
            shell: Whether to output the model shell.
            plane: Optional plane selection.
            planes: Optional collection of plane selections.
            **kwargs: Arguments forwarded to ``VtkOutput``.

        Returns:
            Output request targeting selected surfaces.
        """

        return cls(
            target="surface",
            high_order=high_order,
            upscale=upscale,
            surfaces=surfaces,
            boundaries=boundaries,
            shell=shell,
            plane=plane,
            planes=planes,
            **kwargs,
        )

    @classmethod
    def grid(cls, grid: Any, **kwargs) -> "VtkOutput":
        """Create a ParaView grid-sampling output request.

        Args:
            grid: Grid specification for sampled output.
            **kwargs: Arguments forwarded to ``VtkOutput``.

        Returns:
            Output request targeting the supplied grid.
        """

        if "upscale" in kwargs:
            raise ValueError("ParaView grid targets do not support upscale")
        kwargs.setdefault("format", "vtr")
        return cls(target="grid", grid=grid, **kwargs)

    def to_fs(self, ctx=None) -> Dict:
        """Serialize this ParaView output request.

        Args:
            ctx: Optional export context used to serialize nested grid/items.

        Returns:
            JSON-compatible ParaView output payload.

        Raises:
            ValueError: If grid-target output is missing a grid.
        """

        self._validate_high_order()
        if self._inferred_target() == "grid" and self.format != "vtr":
            raise ValueError("ParaView grid targets require format='vtr'")
        if self._inferred_target() == "property_mesh":
            if not isinstance(self.target, Mapping) or not self.target.get("space"):
                raise ValueError("property_mesh requires a named space")
            if (
                self.format != "vtu"
                or self.fields
                or any(item.get("kind") != "property" for item in self._items_payload())
            ):
                raise ValueError("property_mesh supports property items and VTU only")
        if self.source and self.source.get("kind") == "control_gradient":
            if self._inferred_target() != "property_mesh" or not self.source.get(
                "control"
            ):
                raise ValueError(
                    "control_gradient requires a property_mesh target and a control id"
                )
            if self.fields or self.properties or self.items:
                raise ValueError(
                    "control_gradient exports its covector; do not specify physical fields or properties"
                )

        payload: Dict[str, Any] = {
            "_type": "ParaviewOutput",
            "name": self.name,
            "path": self.path,
            **self._schedule_payload(),
        }
        # The output-config schema requires an array when present; omit unset properties.
        if self.properties is not None:
            payload["properties"] = self.properties
        payload["show_pml"] = self.show_pml
        payload["writer"] = self._writer_payload()
        extra = copy.deepcopy(self.extra)
        _validate_vtk_stage(extra)
        if self.fields is not None:
            payload["fields"] = _canonical_field_list(self.fields)
        if self.sources is not None:
            payload["sources"] = self.sources
        if self.source is not None:
            payload["source"] = copy.deepcopy(self.source)

        if self.order is not None and not self.high_order:
            payload["order"] = self.order

        if self.coordinates is not None:
            payload["coordinates"] = {"system": self.coordinates}

        target_payload = self._target_payload(ctx)
        if target_payload is not None:
            if self.high_order:
                mesh = target_payload.get("mesh") or {}
                mesh.pop("order", None)
                target_payload["mesh"] = {**mesh, "high_order": True, "upscale": 0}
            elif target_payload.get("mesh"):
                target_payload["mesh"].pop("high_order", None)
            payload["target"] = target_payload

        if self.items is not None:
            payload["items"] = [fs_serialize(item, ctx) for item in self.items]
            payload.pop("fields", None)
            payload.pop("properties", None)
        elif self.parts is not None:
            payload["items"] = self._items_payload()
            payload.pop("fields", None)
            payload.pop("properties", None)
        elif "items" in extra:
            payload["items"] = [
                fs_serialize(item, ctx) for item in _as_list(extra.pop("items"))
            ]
            payload.pop("fields", None)
            payload.pop("properties", None)

        return merge_extra(payload, extra, "VtkOutput")

    def _writer_payload(self) -> Dict[str, Any]:
        if self.format in {"xdmf", "xmf"}:
            payload = {"format": "xdmf", "encoding": self.encoding or "hdf5"}
        elif self.format == "vtr":
            payload = {"format": "vtr", "encoding": self.encoding or "appended"}
        else:
            payload = {"format": "vtu", "encoding": self.encoding or "appended"}
        payload.update(copy.deepcopy(self._writer_extra))
        return payload

    def _items_payload(self) -> List[Dict[str, Any]]:
        items = []
        if self.fields is not None:
            items.extend(
                {"kind": "field", "field": field, "parts": self.parts}
                for field in _canonical_field_list(self.fields)
            )
        items.extend(
            {"kind": "property", "property": prop} for prop in (self.properties or [])
        )
        return items

    def _target_payload(self, ctx=None) -> Optional[Dict[str, Any]]:
        if isinstance(self.target, Mapping):
            # Grids and plane selections in a mapping get units like the
            # keyword forms.
            mapped = copy.deepcopy(dict(self.target))
            if isinstance(mapped.get("grid"), Mapping):
                mapped["grid"] = _vtk_grid_payload(mapped["grid"], ctx)
            if isinstance(mapped.get("selection"), list):
                mapped["selection"] = [
                    (
                        self._plane_selection(item)
                        if isinstance(item, Mapping) and item.get("kind") == "plane"
                        else item
                    )
                    for item in mapped["selection"]
                ]
            return mapped

        target = self._inferred_target()
        payload: Dict[str, Any] = {"kind": target}

        if self.target_coordinates is not None:
            payload["coordinates"] = {"system": self.target_coordinates}
        mesh = copy.deepcopy(self._target_mesh)
        if target == "surface":
            mesh = {
                **_drop_none(
                    {
                        "order": self.order,
                        "show_pml": self.show_pml,
                    }
                ),
                **mesh,
            }
        if target in {"volume", "surface"} and mesh:
            payload["mesh"] = mesh
        if target == "grid":
            if self.grid_spec is None:
                raise ValueError("grid is required for ParaView grid output")
            payload["grid"] = fs_serialize(self.grid_spec, ctx)
            if isinstance(payload["grid"], Mapping):
                payload["grid"] = _vtk_grid_payload(payload["grid"], ctx)
        if target == "surface":
            selections = self._surface_selections()
            if selections:
                payload["selection"] = selections
        return payload

    def _normalize_target(
        self,
        target: Optional[Union[str, Mapping[str, Any]]],
    ) -> Optional[Union[str, Dict[str, Any]]]:
        if not isinstance(target, Mapping):
            return copy.deepcopy(target)

        payload = copy.deepcopy(dict(target))
        if "kind" not in payload:
            raise ValueError("ParaView target mappings must explicitly define kind")
        kind = _choice(str(payload["kind"]), self._TARGETS, "VtkOutput.target")
        payload["kind"] = kind
        mesh = payload.get("mesh")
        if mesh is None:
            return payload
        if not isinstance(mesh, Mapping):
            raise ValueError("ParaView target.mesh must be a mapping")
        mesh_payload = copy.deepcopy(dict(mesh))
        if "upscale" in mesh_payload:
            if kind == "grid":
                raise ValueError("ParaView grid targets do not support upscale")
            mesh_payload["upscale"] = _paraview_upscale(mesh_payload["upscale"])
        payload["mesh"] = mesh_payload
        return payload

    def _validate_high_order(self) -> None:
        if not isinstance(self.high_order, bool):
            raise ValueError("VtkOutput high_order must be a boolean")
        if self.high_order and (
            self.format != "vtu" or self._inferred_target() not in {"volume", "surface"}
        ):
            raise ValueError("high_order requires a VTU volume or surface target")
        if (
            self.high_order
            or self.format != "vtu"
            or self._inferred_target() not in {"volume", "surface"}
        ):
            return
        target = self.target if isinstance(self.target, Mapping) else {}
        mesh = target.get("mesh") or {}
        for order in (self.order, mesh.get("order")):
            if order is not None and (
                isinstance(order, bool)
                or not isinstance(order, (int, np.integer))
                or order not in (1, 2)
            ):
                raise ValueError(
                    "VTU order must be 1 or 2. Use high_order=True for local mesh degrees."
                )

    def _set_target_upscale(self, upscale: int) -> None:
        value = _paraview_upscale(upscale)
        if isinstance(self.target, Mapping):
            kind = str(self.target["kind"])
            if kind == "grid":
                raise ValueError("ParaView grid targets do not support upscale")
            target_mesh = self.target.get("mesh")
            mesh = copy.deepcopy(dict(target_mesh)) if target_mesh is not None else {}
            if "upscale" in mesh and mesh["upscale"] != value:
                raise ValueError("VtkOutput upscale conflicts with target.mesh.upscale")
            mesh["upscale"] = value
            self.target["mesh"] = mesh
            return
        if self._inferred_target() == "grid":
            raise ValueError("ParaView grid targets do not support upscale")
        self._target_mesh["upscale"] = value

    def _inferred_target(self) -> str:
        if self.target is not None:
            target = (
                self.target["kind"] if isinstance(self.target, Mapping) else self.target
            )
            return _choice(str(target), self._TARGETS, "VtkOutput.target")
        if self.grid_spec is not None:
            return "grid"
        if self.shell or self.surfaces or self.boundaries or self._planes:
            return "surface"
        return "volume"

    def _surface_selections(self) -> List[Dict[str, Any]]:
        selections: List[Dict[str, Any]] = []
        if self.shell:
            selections.append({"kind": "shell"})
        if self.boundaries:
            selections.append({"kind": "boundary", "labels": self.boundaries})
        for surface in self.surfaces or []:
            selections.append(self._surface_selection(surface))
        for plane in self._planes:
            selections.append(self._plane_selection(plane))
        return selections

    def _surface_selection(self, surface: Any) -> Dict[str, Any]:
        if isinstance(surface, AxisAlignedPlane):
            return surface.to_fs()
        if isinstance(surface, Mapping):
            payload = copy.deepcopy(dict(surface))
            if payload.get("kind") == "plane" or (
                "axis" in payload and "value" in payload
            ):
                return self._plane_selection(payload)
            if "kind" in payload:
                return payload
            if "index" in payload:
                return {"kind": "model_surface", "index": int(payload["index"])}
            if "name" in payload:
                return {"kind": "model_surface", "name": str(payload["name"])}
            raise ValueError(
                "surface selection mappings must include kind, axis/value, "
                "index, or name"
            )
        if isinstance(surface, int):
            return {"kind": "model_surface", "index": surface}
        return {"kind": "model_surface", "name": str(surface)}

    def _plane_selection(self, plane: Any) -> Dict[str, Any]:
        if isinstance(plane, AxisAlignedPlane):
            return plane.to_fs()
        return _plane_payload(
            plane.get("system", "global"),
            plane["axis"],
            plane["value"],
            plane.get("units"),
            plane.get("tolerance"),
            plane.get("tolerance_units"),
        )

    @classmethod
    def from_fs(cls, data: Dict) -> "VtkOutput":
        """Deserialize a ParaView output payload.

        Args:
            data: Serialized ParaView output mapping.

        Returns:
            ``VtkOutput`` instance.
        """

        data = copy.deepcopy(data)
        data.pop("_type", None)
        writer = data.pop("writer", None)
        target = data.pop("target", None)
        source = data.pop("source", None)
        items = data.pop("items", None)
        coordinates = data.pop("coordinates", None)
        if isinstance(coordinates, Mapping):
            coordinates = coordinates.get("system")
        if data.get("path") is not None:
            data["path"] = Path(data["path"])
        return cls(
            name=data.pop("name", "ParaView"),
            path=data.pop("path", "ParaView"),
            fields=data.pop("fields", None),
            properties=data.pop("properties", None),
            items=items,
            sources=data.pop("sources", None),
            show_pml=data.pop("show_pml", True),
            format=_format_from_writer(writer),
            encoding=(writer or {}).get("encoding") if writer is not None else None,
            order=data.pop("order", None),
            target=target,
            coordinates=coordinates,
            writer=writer,
            source=source,
            **data,
        )


# The solver contract and historical Python releases use these spellings.
ParaViewOutput = VtkOutput
ParaviewOutput = VtkOutput


def _format_from_writer(writer: Optional[Mapping[str, Any]]) -> str:
    if not writer:
        return "vtu"
    format_name = str(writer.get("format", "vtu")).lower()
    if format_name in {"xdmf", "xmf"}:
        return "xdmf"
    if format_name == "vtr":
        return "vtr"
    return "vtu"


def _paraview_items(
    items: Optional[Iterable[Union[VtkItem, Mapping[str, Any]]]],
) -> Optional[List[Union[VtkItem, Mapping[str, Any]]]]:
    if items is None:
        return None
    return [
        item if isinstance(item, VtkItem) else VtkItem.from_fs(item)
        for item in _as_list(items)
    ]


@dataclass(kw_only=True)
class WavefieldOutput(UnitInputs, Output):
    """Grid-backed wavefield output request.

    The grid is described with xarray-style dimensions and coordinates. Pass an
    ``xarray.DataArray``/``Dataset`` directly, or pass ``dims`` and ``coords``.
    Coordinate arrays may be nonuniform, but each coordinate must be 1D and
    strictly monotonic. Coordinates without units are written in the
    simulation's default length (metres unless the project or simulation sets
    another), except angular axes and axes of cylindrical, spherical or
    geographic systems.

    Args:
        name: Logical output name written into job metadata.
        path: Output directory relative to the job result directory.
        fields: One or more solver fields to sample on the grid.
        field: Convenience spelling for a single sampled field.
        properties: Realized material properties sampled on the wavefield grid
            and stored once as static arrays in the packed wavefield product.
        device: Receiver device that defines named wavefield components.
        grid: Grid object, xarray object, or serialized grid mapping.
        dims: xarray-style dimension names when ``coords`` is provided directly.
        coords: Coordinate arrays keyed by dimension name, or ordered to match
            ``dims``.
        units: Units of grid coordinates that carry none: one unit, applied
            to the coordinates of its dimension, or one per dim. Angle axes
            of a cylindrical, spherical or geographic ``system`` (``theta``,
            ``lon``, ...) take angle units and bare angles are in the
            system's ``angle_units`` or the default angle (degrees); other
            bare coordinates are in the default length.
        system: Coordinate-system name for the grid coordinates.
        sources: Optional one-based source ids to sample.
        **kwargs: Additional solver-facing wavefield output fields.
            For a transient job, set ``frequencies_hz`` for a spectral comb.
            ``spectra_only`` defaults to true when a comb is given. Set
            ``frequency_derivative_order`` and ``laplace_derivative_order``
            to save derivatives through that order in the same spectra file.

    Raises:
        ValueError: If mutually exclusive field/device options are combined, if
            the path is absolute, or if the grid coordinates are invalid.
        TypeError: If ``device`` or ``grid`` use unsupported object types.
    """

    name: str = "wavefield"
    path: Union[str, Path] = "wavefields"
    fields: Optional[List[Union[str, ReceiverExpression]]] = None
    properties: Optional[List[str]] = None
    device: Optional[ReceiverDevice] = None
    grid: Optional[Dict[str, Any]] = None
    sources: Optional[List[int]] = None

    def __init__(
        self,
        name: str = "wavefield",
        path: Union[str, Path] = "wavefields",
        fields: Optional[Union[str, Iterable[str]]] = None,
        field: Optional[str] = None,
        properties: Optional[Iterable[str]] = None,
        device: Optional[Union[ReceiverDevice, Mapping[str, Any]]] = None,
        grid: Optional[
            Union[CartesianGrid, xr.DataArray, xr.Dataset, Mapping[str, Any]]
        ] = None,
        dims: Optional[Iterable[str]] = None,
        coords: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
        units: Optional[Union[str, Sequence[Optional[str]]]] = None,
        system: Optional[str] = None,
        sources: Optional[Iterable[int]] = None,
        schedule: TimeOutput | None = None,
        **kwargs,
    ):
        """Create a grid-backed wavefield output request.

        Provide either a receiver-like ``device`` or one or more field names,
        plus grid coordinates through ``grid`` or ``dims``/``coords``.
        """

        if field is not None and fields is not None:
            raise ValueError("Pass only one of field or fields")
        if device is not None and (field is not None or fields is not None):
            raise ValueError("Pass either device or field/fields, not both")
        self.name = name
        self.schedule = _time_output(schedule)
        self.path = _relative_output_path(path)
        self._single_field_key = field is not None
        self.device = _wavefield_device(device)
        if self.device is not None:
            self.fields = [component.field for component in self.device.components]
        else:
            field_value = field if field is not None else fields
            self.fields = (
                canonical_fields(_as_list(field_value)) if field_value else None
            )
        self.properties = [str(prop) for prop in _as_list(properties)] or None
        self.grid = _wavefield_grid_payload(
            grid=grid,
            dims=dims,
            coords=coords,
            units=units,
            system=system,
        )
        self.sources = (
            [int(source) for source in sources] if sources is not None else None
        )
        self._init_extra(None, **kwargs)

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report grid coordinates given without units."""

        if self.grid is None:
            return
        yield from _bare_grid_inputs("grid", self.grid, _as_unit_defaults(defaults))

    @property
    def component_names(self) -> List[str]:
        """Return the output component names in solver write order."""

        return [component.name for component in self.components]

    @property
    def components(self) -> List[ReceiverComponent]:
        """Return receiver components represented by this wavefield request.

        Device-backed requests use the device's components directly. Field-only
        requests synthesize one component per requested field so downstream trace
        handling can treat both forms uniformly.
        """

        if self.device is not None:
            return list(self.device.components)
        fields = self.fields if self.fields is not None else ["primary"]
        return [
            ReceiverComponent(name=str(field), field=str(field))
            for field in canonical_fields(cast(Iterable[str], fields))
        ]

    def component_payloads(self, ctx=None) -> List[Dict[str, Any]]:
        """Serialize the wavefield components.

        Args:
            ctx: Optional export context used by nested component serializers.

        Returns:
            List of solver-compatible receiver component payloads.
        """

        return [component.to_fs(ctx) for component in self.components]

    def to_fs(self, ctx=None) -> Dict:
        """Serialize this wavefield output request for the solver.

        Args:
            ctx: Optional export context accepted for nested serialization.

        Returns:
            JSON-compatible wavefield output payload.

        Raises:
            ValueError: If no grid has been supplied.
        """

        if self.grid is None:
            raise ValueError("WavefieldOutput requires a grid")

        payload = {
            "_type": self.__class__.__name__,
            "name": self.name,
            "path": self.path,
            "grid": _grid_with_default_units(self.grid),
            **self._schedule_payload(),
        }
        if self.device is not None:
            payload["device"] = self.device.to_fs(ctx)
        else:
            fields = (
                canonical_fields(cast(Iterable[str], self.fields))
                if self.fields is not None
                else ["primary"]
            )
            if self._single_field_key and len(fields) == 1:
                payload["field"] = fields[0]
            else:
                payload["fields"] = fields
        if self.sources is not None:
            payload["sources"] = self.sources
        if self.properties is not None:
            payload["properties"] = list(self.properties)
        return merge_extra(payload, self.extra, "WavefieldOutput")

    @classmethod
    def from_fs(cls, data: Dict) -> "WavefieldOutput":
        """Deserialize a wavefield output request.

        Args:
            data: Serialized wavefield output mapping.

        Returns:
            ``WavefieldOutput`` instance.
        """

        data = copy.deepcopy(data)
        data.pop("_type", None)
        grid = data.pop("grid", None)
        device = data.pop("device", None)
        field = data.pop("field", None)
        fields = data.pop("fields", None)
        return cls(
            name=data.pop("name", "wavefield"),
            path=data.pop("path", "wavefields"),
            field=field,
            fields=None if device is not None else fields,
            properties=data.pop("properties", None),
            device=device,
            grid=grid,
            sources=data.pop("sources", None),
            **data,
        )


def _vtk_grid_payload(grid: Mapping[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """Return a ParaView grid payload with the units of every axis written."""

    if "dims" in grid and "coords" in grid:
        return _grid_with_default_units(grid)
    if grid.get("_type") == "CartesianGrid" or {"n", "x0", "x1"} <= set(grid):
        payload = CartesianGrid.from_fs(dict(grid)).to_fs(ctx)
        return {**dict(grid), **payload}
    return copy.deepcopy(dict(grid))


def _bare_grid_inputs(
    name: str, grid: Mapping[str, Any], defaults: UnitDefaults
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``check_units`` entries for a grid mapping's coordinates without units.

    ``dims``/``coords`` grids report their bare axes; ``n``/``x0``/``x1``
    (CartesianGrid) mappings report as that grid does.
    """

    if "dims" in grid and "coords" in grid:
        system = grid.get("system")
        for dim in _bare_grid_axes(grid):
            dimension = _axis_dimension(system, dim)
            yield (
                f"{name}.coords[{dim!r}]",
                (
                    _axis_default_units(system, dim)
                    if dimension == "angle"
                    else defaults.unit_for(dimension)
                ),
                grid["coords"][dim].get("data"),
            )
    elif grid.get("_type") == "CartesianGrid" or {"n", "x0", "x1"} <= set(grid):
        cartesian = CartesianGrid.from_fs(dict(grid))
        for item, units, value in cartesian._unitless_inputs(defaults):
            yield f"{name}[{item!r}]", units, value


def _bare_plane_inputs(
    name: str, plane: Mapping[str, Any], defaults: UnitDefaults
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``check_units`` entries for a plane mapping's bare value and tolerance.

    As :class:`AxisAlignedPlane` reports them.
    """

    system = plane.get("system", "global")
    axis = plane.get("axis")
    dimension = _axis_dimension(system, axis)
    units = (
        _axis_default_units(system, axis)
        if dimension == "angle"
        else defaults.unit_for(dimension)
    )
    for key, units_key in (("value", "units"), ("tolerance", "tolerance_units")):
        if plane.get(units_key) is None and _is_unitless(plane.get(key)):
            yield f"{name}[{key!r}]", units, plane.get(key)


def _bare_grid_axes(grid: Mapping[str, Any]) -> List[str]:
    """Return the axes of a grid payload whose coordinates carry no units.

    A grid-wide ``units`` gives units to the axes of its dimension (angle or
    length, from the grid's system).
    """

    system = grid.get("system")
    shared = grid.get("units")
    bare = []
    for dim, coord in (grid.get("coords") or {}).items():
        if not isinstance(coord, Mapping) or coord.get("units"):
            continue
        if shared and _axis_units(
            system, dim, shared, shared=True, what="WavefieldOutput grid"
        ):
            continue
        bare.append(dim)
    return bare


def _grid_with_default_units(grid: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a grid payload, giving every coordinate the units of its axis.

    Coordinate units must fit their axis; a grid-wide ``units`` applies to
    the axes of its dimension and the rest take their default (the system's
    ``angle_units`` or the default angle on angle axes, the default length
    elsewhere). ``units`` stays only when every coordinate shares it.
    """

    payload = copy.deepcopy(dict(grid))
    system = payload.get("system")
    shared = payload.pop("units", None)
    what = "WavefieldOutput grid"
    written = []
    for dim, coord in (payload.get("coords") or {}).items():
        if not isinstance(coord, dict):
            continue
        units = None
        if coord.get("units"):
            units = _axis_units(system, dim, coord["units"], what=what)
        elif shared:
            units = _axis_units(system, dim, shared, shared=True, what=what)
        coord["units"] = units or _axis_default_units(system, dim)
        written.append(coord["units"])
    if written and len(set(written)) == 1:
        payload["units"] = written[0]
    return payload


def _wavefield_device(
    device: Optional[Union[ReceiverDevice, Mapping[str, Any]]],
) -> Optional[ReceiverDevice]:
    if device is None:
        return None
    if isinstance(device, ReceiverDevice):
        resolved = copy.deepcopy(device)
    elif isinstance(device, Mapping):
        payload = copy.deepcopy(dict(device))
        if "_type" not in payload:
            payload["_type"] = "ReceiverNode"
        resolved = ReceiverDevice.from_fs(payload)
    else:
        raise TypeError("device must be a ReceiverDevice or mapping")
    if not resolved.components:
        raise ValueError("WavefieldOutput device requires at least one component")
    return resolved


def _wavefield_grid_payload(
    *,
    grid: Optional[Union[CartesianGrid, xr.DataArray, xr.Dataset, Mapping[str, Any]]],
    dims: Optional[Iterable[str]],
    coords: Optional[Union[Mapping[str, Any], Sequence[Any]]],
    units: Optional[Union[str, Sequence[Optional[str]]]],
    system: Optional[str],
) -> Optional[Dict[str, Any]]:
    if grid is not None and (coords is not None or dims is not None):
        raise ValueError("Pass either grid or xarray-style dims/coords, not both")
    if grid is None and coords is None:
        return None

    if isinstance(grid, CartesianGrid):
        # The grid's units and system label its coordinates.
        return _xarray_grid_payload_from_dataarray(
            grid.as_xarray(), units=units, system=system or grid.system
        )
    if isinstance(grid, (xr.DataArray, xr.Dataset)):
        return _xarray_grid_payload_from_dataarray(grid, units=units, system=system)
    if isinstance(grid, Mapping):
        payload = dict(grid)
        if "dims" in payload and "coords" in payload:
            return _normalize_xarray_grid_payload(payload, units=units, system=system)
        if payload.get("_type") == "CartesianGrid" or {"n", "x0", "x1"} <= set(payload):
            cart = CartesianGrid.from_fs(payload)
            return _xarray_grid_payload_from_dataarray(
                cart.as_xarray(), units=units, system=system or cart.system
            )
        raise ValueError("WavefieldOutput grid mapping requires dims/coords")

    if grid is not None:
        raise TypeError(
            "grid must be an xarray DataArray/Dataset, CartesianGrid, or mapping"
        )

    dims_list = _xarray_grid_dims(dims=dims, coords=coords)
    return _xarray_grid_payload_from_coords(
        dims=dims_list,
        coords=coords,
        units=units,
        system=system,
    )


def _xarray_grid_dims(
    *,
    dims: Optional[Iterable[str]],
    coords: Optional[Union[Mapping[str, Any], Sequence[Any]]],
) -> List[str]:
    if dims is not None:
        return [str(dim) for dim in dims]
    if isinstance(coords, Mapping):
        return [str(dim) for dim in coords]
    raise ValueError("WavefieldOutput dims are required when coords is not a mapping")


def _xarray_grid_payload_from_coords(
    *,
    dims: Sequence[str],
    coords: Union[Mapping[str, Any], Sequence[Any]],
    units: Optional[Union[str, Sequence[Optional[str]]]],
    system: Optional[str],
) -> Dict[str, Any]:
    if isinstance(coords, Mapping):
        coord_map = {str(dim): coords[str(dim)] for dim in dims}
    else:
        coord_values = list(coords)
        if len(coord_values) != len(dims):
            raise ValueError("coords length must match dims length")
        coord_map = dict(zip(dims, coord_values))

    payload: Dict[str, Any] = {
        "_type": "XArrayGrid",
        "dims": list(dims),
        "coords": {},
    }
    for dim in dims:
        # The grid-wide units stay grid-wide: they apply to the coordinates of
        # their dimension when the grid is written.
        payload["coords"][dim] = _coord_payload(dim, coord_map[dim])
    if isinstance(units, (list, tuple)):
        if len(units) != len(dims):
            raise ValueError("WavefieldOutput units list must give one unit per dim")
        for dim, entry in zip(dims, units):
            if entry is not None and not payload["coords"][dim].get("units"):
                payload["coords"][dim]["units"] = unit_expression(entry)
    elif units is not None:
        payload["units"] = unit_expression(units)
    if system is not None:
        payload["system"] = system
    return payload


def _xarray_grid_payload_from_dataarray(
    grid: Union[xr.DataArray, xr.Dataset],
    *,
    units: Optional[Union[str, Sequence[Optional[str]]]],
    system: Optional[str],
) -> Dict[str, Any]:
    dims = list(grid.sizes)
    coords = {
        dim: grid.coords[dim] if dim in grid.coords else np.arange(grid.sizes[dim])
        for dim in dims
    }
    resolved_units = units or grid.attrs.get("units")
    resolved_system = (
        system or grid.attrs.get("system") or grid.attrs.get("coordinate_system")
    )
    return _xarray_grid_payload_from_coords(
        dims=dims,
        coords=coords,
        units=resolved_units,
        system=resolved_system,
    )


def _normalize_xarray_grid_payload(
    payload: Mapping[str, Any],
    *,
    units: Optional[Union[str, Sequence[Optional[str]]]],
    system: Optional[str],
) -> Dict[str, Any]:
    dims = [str(dim) for dim in payload["dims"]]
    coord_payloads = dict(payload["coords"])
    coords = {}
    for dim in dims:
        if dim not in coord_payloads:
            raise ValueError(f"WavefieldOutput grid is missing coordinate {dim!r}")
        coords[dim] = coord_payloads[dim]
    normalized = _xarray_grid_payload_from_coords(
        dims=dims,
        coords=coords,
        units=units,
        system=system or payload.get("system"),
    )
    if units is None and payload.get("units") is not None:
        normalized["units"] = payload["units"]
    normalized["_type"] = payload.get("_type", "XArrayGrid")
    return normalized


def _coord_payload(dim: str, coord: Any) -> Dict[str, Any]:
    coord_units = None
    if isinstance(coord, Mapping):
        if coord_units is None and coord.get("units") is not None:
            coord_units = coord["units"]
        coord = _coord_data(coord, field=f"WavefieldOutput coordinate {dim!r}")
    if isinstance(coord, xr.DataArray):
        if coord_units is None:
            coord_units = coord.attrs.get("units")
        coord = coord.values
    if is_quantity(coord):
        if coord_units is None:
            coord_units = coord.units
        coord = coord.magnitude
    values = np.asarray(coord, dtype=float).ravel()
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"WavefieldOutput coordinate {dim!r} must be a 1D array")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"WavefieldOutput coordinate {dim!r} must be finite")
    if values.size > 1:
        diffs = np.diff(values)
        if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            raise ValueError(
                f"WavefieldOutput coordinate {dim!r} must be strictly monotonic"
            )
    payload = {"data": values.tolist()}
    if coord_units is not None:
        payload["units"] = unit_expression(coord_units)
    return payload


def _coord_data(coord: Any, *, field: str) -> Any:
    if isinstance(coord, Mapping):
        if "data" in coord:
            return coord["data"]
        if "values" in coord:
            return coord["values"]
        if "value" in coord:
            return coord["value"]
        raise ValueError(f"{field} requires data")
    return coord


@dataclass
class JobOutputs:
    """Output requests owned by one simulation job.

    Trace output is enabled by default. Adding a ``TraceOutput`` enables it
    and sets its configuration, such as the output directory.

    Args:
        outputs: Existing output object, sequence, or solver-style mapping to
            merge into the configuration.
        traces: Trace output configuration. ``None`` enables the default trace
            output. ``False`` disables it for direct transient jobs.
        vtk: Initial VTK/visualization output requests.
        wavefields: Initial wavefield output requests.
        units: Optional default output-unit configuration.
    """

    traces: TraceOutput = field(default_factory=TraceOutput)
    trace_enabled: bool = field(default=True, init=False)
    vtk: List[VtkOutput] = field(default_factory=list)
    wavefields: List[WavefieldOutput] = field(default_factory=list)
    units: Optional[OutputUnits] = None

    def __init__(
        self,
        outputs: Any = None,
        *,
        traces: TraceOutput | Literal[False] | None = None,
        vtk: Optional[Iterable[VtkOutput]] = None,
        paraview: Optional[Iterable[VtkOutput]] = None,
        wavefields: Optional[Iterable[WavefieldOutput]] = None,
        units: Optional[Union[OutputUnits, Mapping[str, Any]]] = None,
    ):
        """Create a collection of job output requests.

        The collection may include trace, VTK, and wavefield outputs.
        """

        if (
            traces is not None
            and traces is not False
            and not isinstance(traces, TraceOutput)
        ):
            raise TypeError("traces must be TraceOutput, None, or False")
        self.traces = traces if isinstance(traces, TraceOutput) else TraceOutput()
        self.trace_enabled = traces is not False
        self.vtk = []
        self.wavefields = []
        self.units = _output_units(units)
        for item in _as_output_sequence(vtk):
            self.add(item)
        for item in _as_output_sequence(paraview):
            self.add(item)
        for item in _as_output_sequence(wavefields):
            self.add(item)
        if outputs is not None:
            self.add(outputs)

    @property
    def paraview(self) -> List[VtkOutput]:
        """Return visualization outputs using the historical attribute name."""

        return self.vtk

    @paraview.setter
    def paraview(self, value: Iterable[VtkOutput]) -> None:
        self.vtk = list(value)

    def __iadd__(self, output: Any) -> "JobOutputs":
        """Merge an output request into this collection.

        Args:
            output: Output request, sequence, or serialized mapping.

        Returns:
            This ``JobOutputs`` instance.
        """

        return self.add(output)

    def add(self, output: Any) -> "JobOutputs":
        """Merge one or more output requests into this collection.

        Args:
            output: Output request, ``JobOutputs`` instance, sequence of output
                requests, or solver-style output mapping.

        Returns:
            This ``JobOutputs`` instance, enabling fluent updates.

        Raises:
            TypeError: If ``output`` cannot be interpreted as an output request.
        """

        if output is None:
            return self
        if isinstance(output, JobOutputs):
            self.traces = output.traces
            self.trace_enabled = output.trace_enabled
            self.vtk.extend(output.vtk)
            self.wavefields.extend(output.wavefields)
            self.units = output.units
            return self.ensure_unique_names()
        if isinstance(output, OutputUnits):
            self.units = output
            return self
        if isinstance(output, Mapping):
            if any(
                key in output
                for key in ("traces", "receivers", "ParaView", "wavefields", "Units")
            ):
                return self.add(JobOutputs.from_fs(dict(output)))
            return self.add(Output.from_fs(dict(output)))
        if isinstance(output, Iterable) and not isinstance(output, (str, bytes)):
            for item in output:
                self.add(item)
            return self.ensure_unique_names()
        if isinstance(output, TraceOutput):
            self.traces = output
            self.trace_enabled = True
        elif isinstance(output, VtkOutput):
            self.vtk.append(output)
        elif isinstance(output, WavefieldOutput):
            self.wavefields.append(output)
        else:
            raise TypeError(f"Unsupported output type: {type(output).__name__}")
        return self.ensure_unique_names()

    def ensure_unique_names(self) -> "JobOutputs":
        """Ensure all named output requests have solver-unique names.

        VTK and wavefield outputs use their names as solver-side output
        identifiers, artifact keys, and file-name bases. When duplicate names
        are present, this method keeps the first output unchanged and appends a
        numeric suffix such as ``"_1"`` to later duplicates.

        Returns:
            This ``JobOutputs`` instance after any duplicate names have been
            normalized in place.
        """

        used: set[str] = set()
        for output in self._named_outputs():
            output.name = _unique_output_name(output.name, used)
        return self

    def to_fs(self, ctx=None, *, workflow: str | None = None) -> Dict:
        """Serialize output requests, preserving authoring options by default.

        Args:
            ctx: Optional export context used by nested serializers.
            workflow: Solver workflow when building a job payload. Time options
                apply only to direct transient jobs.

        Returns:
            Output configuration with empty sections omitted.
        """

        self.ensure_unique_names()
        if not self.trace_enabled and workflow not in (None, "transient"):
            raise ValueError(
                "Disabling receiver traces is supported only by TransientJob"
            )
        trace_payload = self.traces.to_fs(ctx) if self.trace_enabled else None
        payload: dict[str, Any] = {
            "Units": self.units.to_fs(ctx) if self.units is not None else None,
            "traces": trace_payload,
            "ParaView": [vtk_out.to_fs(ctx) for vtk_out in self.vtk],
            "wavefields": [wf_out.to_fs(ctx) for wf_out in self.wavefields],
        }
        if workflow is not None and workflow != "transient":
            assert trace_payload is not None
            for key in ("shard_samples", "rate_operator"):
                trace_payload.pop(key, None)
            for request in (
                trace_payload,
                *payload["ParaView"],
                *payload["wavefields"],
            ):
                request.pop("schedule", None)
        serialized = {key: value for key, value in payload.items() if value}
        if workflow is None and not self.trace_enabled:
            serialized["traces"] = False
        return serialized

    @classmethod
    def from_fs(cls, data: Optional[Dict]) -> "JobOutputs":
        """Deserialize job output configuration from solver JSON.

        Args:
            data: Serialized ``outputs`` block. ``None`` creates the default
                trace-only configuration.

        Returns:
            ``JobOutputs`` instance.
        """

        data = copy.deepcopy(data or {})
        traces = data.get("traces")
        if traces is not False:
            traces = traces or data.get("receivers")
        if isinstance(traces, Mapping):
            traces = TraceOutput.from_fs(dict(traces))
        paraview_data = data.get("ParaView", [])
        if isinstance(paraview_data, Mapping):
            paraview_data = [paraview_data]
        vtk = [VtkOutput.from_fs(pv_out) for pv_out in paraview_data]
        wavefields = [
            WavefieldOutput.from_fs(wf_out) for wf_out in data.get("wavefields", [])
        ]
        return cls(
            traces=traces,
            vtk=vtk,
            wavefields=wavefields,
            units=OutputUnits.from_fs(data["Units"]) if "Units" in data else None,
        )

    def _named_outputs(self) -> List[Union[VtkOutput, WavefieldOutput]]:
        return [*self.vtk, *self.wavefields]


def _unique_output_name(name: Any, used: set[str]) -> str:
    base = str(name) if name is not None else "output"
    if not base:
        base = "output"
    candidate = base
    suffix = 1
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _output_units(
    units: Optional[Union[OutputUnits, Mapping[str, Any]]],
) -> Optional[OutputUnits]:
    if units is None:
        return None
    if isinstance(units, OutputUnits):
        return units
    if isinstance(units, Mapping):
        return OutputUnits.from_fs(units)
    raise TypeError("units must be an OutputUnits or mapping")


def output_property(
    name: str,
    *,
    output_name: Optional[str] = None,
    units: Optional[Union[str, Sequence[str]]] = None,
    **kwargs,
) -> VtkItem:
    """Select a material property for ParaView output.

    Args:
        name: Material property name to write, such as ``"vp"`` or
            ``"density"``.
        output_name: Optional name to use in the output file.
        units: Units for the written property. A sequence may be used for
            vector-valued properties.
        **kwargs: Additional solver-facing item fields.

    Returns:
        ``VtkItem`` selecting the requested material property.
    """

    return VtkItem("property", name, name=output_name, units=units, **kwargs)


def info(
    name: str,
    *,
    output_name: Optional[str] = None,
    units: Optional[Union[str, Sequence[str]]] = None,
    **kwargs,
) -> VtkItem:
    """Select mesh or domain metadata for ParaView output.

    Args:
        name: Metadata selector understood by the solver.
        output_name: Optional name to use in the output file.
        units: Optional units for metadata with physical dimensions.
        **kwargs: Additional solver-facing item fields.

    Returns:
        ``VtkItem`` selecting the requested metadata.
    """

    return VtkItem("info", name, name=output_name, units=units, **kwargs)


def field(
    name: str,
    *,
    output_name: Optional[str] = None,
    units: Optional[Union[str, Sequence[str]]] = None,
    parts: Optional[Union[str, Iterable[str]]] = None,
    basis: Optional[Union[Sequence[str], Mapping[str, Any]]] = None,
    direction: Optional[Union[str, Mapping[str, Any]]] = None,
    components: Optional[Iterable[str]] = None,
    system: str = "global",
    **kwargs,
) -> VtkItem:
    """Select a solution, xarray, or wavefield field for ParaView output.

    Args:
        name: Field selector, such as ``"pressure"`` or a solver field alias.
        output_name: Optional name to use in the output file.
        units: Units for the written field. A sequence may be used for vector
            components.
        parts: Complex parts to write, such as ``"real"`` or ``"abs"``.
        basis: Coordinate-basis projection specification.
        direction: Direction or axis projection specification.
        components: Source components used to build this output item.
        system: Coordinate-system name used by basis/direction shortcuts.
        **kwargs: Additional solver-facing item fields.

    Returns:
        ``VtkItem`` selecting the requested field.
    """

    return VtkItem(
        "field",
        name,
        name=output_name,
        units=units,
        parts=parts,
        basis=basis,
        direction=direction,
        components=components,
        system=system,
        **kwargs,
    )


# Explicit imports from this module may use `prop`, while the top-level
# `frequensolve.prop` remains the material-property expression helper.
prop = output_property


class _VtkFactory:
    @staticmethod
    def property_mesh(space: str, **kwargs: Any) -> VtkOutput:
        """Create a visualization request on a frozen material-control mesh."""
        return VtkOutput.property_mesh(space, **kwargs)

    field = staticmethod(field)
    prop = staticmethod(output_property)
    property = staticmethod(output_property)
    info = staticmethod(info)

    def __call__(self, name: str = "paraview", **kwargs) -> VtkOutput:
        return VtkOutput.domain(name=name, **kwargs)

    def domain(self, name: str = "paraview", **kwargs) -> VtkOutput:
        return VtkOutput.domain(name=name, **kwargs)

    def volume(self, name: str = "paraview", **kwargs) -> VtkOutput:
        return self.domain(name=name, **kwargs)

    def surface(self, name: str = "paraview", **kwargs) -> VtkOutput:
        return VtkOutput.surface(name=name, **kwargs)

    def grid(self, name: str = "paraview", grid: Any = None, **kwargs) -> VtkOutput:
        if grid is None:
            raise ValueError("vtk.grid requires grid")
        return VtkOutput.grid(grid, name=name, **kwargs)


vtk = _VtkFactory()
paraview = vtk


def wavefield(
    fields: Optional[Union[str, Iterable[str]]] = None,
    *,
    name: Optional[str] = None,
    path: Union[str, Path] = "wavefields",
    field: Optional[str] = None,
    properties: Optional[Iterable[str]] = None,
    device: Optional[Union[ReceiverDevice, Mapping[str, Any]]] = None,
    grid: Optional[
        Union[CartesianGrid, xr.DataArray, xr.Dataset, Mapping[str, Any]]
    ] = None,
    dims: Optional[Iterable[str]] = None,
    coords: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
    units: Optional[str] = None,
    system: Optional[str] = None,
    sources: Optional[Iterable[int]] = None,
    **kwargs,
) -> WavefieldOutput:
    """Create a concise grid-backed wavefield output request.

    Args:
        fields: Field name or field names to sample. A string creates a
            single-field request by default.
        name: Optional output name. When omitted, a stable name is inferred from
            the field or device.
        path: Output directory relative to the job result directory.
        field: Keyword-only spelling for a single field. Mutually exclusive
            with ``fields``.
        properties: Realized material properties sampled on the wavefield grid
            and stored once as static arrays in the packed wavefield product.
        device: Receiver device or serialized device mapping describing named
            wavefield components.
        grid: Grid object, xarray object, or serialized xarray-style grid.
        dims: Dimension names when passing ``coords`` directly.
        coords: Coordinate arrays keyed by dimension name, or ordered to match
            ``dims``.
        units: Default coordinate units.
        system: Coordinate-system name for the grid coordinates.
        sources: Optional one-based source ids to sample.
        **kwargs: Additional solver-facing wavefield output fields.

    Returns:
        ``WavefieldOutput`` configured for the requested sampled fields.

    Raises:
        ValueError: If both ``fields`` and ``field`` are provided.
    """

    if field is not None and fields is not None:
        raise ValueError("Pass only one of the positional field(s) or field")
    requested = field if field is not None else fields
    if name is None:
        name = _wavefield_name(requested, device)
    if isinstance(requested, str):
        return WavefieldOutput(
            name=name,
            path=path,
            field=requested,
            properties=properties,
            device=device,
            grid=grid,
            dims=dims,
            coords=coords,
            units=units,
            system=system,
            sources=sources,
            **kwargs,
        )
    return WavefieldOutput(
        name=name,
        path=path,
        fields=requested,
        properties=properties,
        device=device,
        grid=grid,
        dims=dims,
        coords=coords,
        units=units,
        system=system,
        sources=sources,
        **kwargs,
    )


def _wavefield_name(
    fields: Optional[Union[str, Iterable[str]]],
    device: Optional[Union[ReceiverDevice, Mapping[str, Any]]],
) -> str:
    if isinstance(device, ReceiverDevice) and device.name:
        return str(device.name)
    if isinstance(device, Mapping) and device.get("name"):
        return str(device["name"])
    if isinstance(fields, str):
        return f"{canonical_fields([fields])[0].split(':')[-1]}_wavefield"
    return "wavefield"


def outputs(
    value: Any = None,
    *,
    traces: Optional[Union[str, Path, TraceOutput]] = "traces",
    vtk: Any = None,
    paraview: Any = None,
    wavefields: Any = None,
    units: Optional[Union[OutputUnits, Mapping[str, Any]]] = None,
) -> JobOutputs:
    """Create a complete job output configuration.

    Args:
        value: Existing output configuration, individual output request,
            sequence of requests, or solver-style mapping.
        traces: Trace output path or ``TraceOutput``. ``None`` keeps the
            default trace path.
        vtk: Additional VTK/visualization output request or requests.
        wavefields: Additional wavefield output request or requests.
        units: Optional output-unit defaults.

    Returns:
        ``JobOutputs`` ready to attach to a simulation or job.
    """

    if isinstance(value, JobOutputs):
        config = JobOutputs(value)
    elif value is not None:
        config = JobOutputs(value)
    else:
        trace_path = "traces" if traces is None else traces
        trace_output = (
            trace_path
            if isinstance(trace_path, TraceOutput)
            else TraceOutput(trace_path)
        )
        config = JobOutputs(traces=trace_output, units=units)
    if value is not None and units is not None:
        config.units = _output_units(units)
    if (
        traces is not None
        and traces != "traces"
        and not isinstance(value, JobOutputs)
        and value is not None
    ):
        config.traces = (
            traces if isinstance(traces, TraceOutput) else TraceOutput(traces)
        )
    for item in _as_output_sequence(vtk):
        config.add(item)
    for item in _as_output_sequence(paraview):
        config.add(item)
    for item in _as_output_sequence(wavefields):
        config.add(item)
    return config
