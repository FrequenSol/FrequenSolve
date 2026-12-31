"""Coordinate-system authoring objects for FrequenSolve inputs."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union, cast

import numpy as np

from frequensolve.units import (
    Q_,
    UnitInputs,
    _as_unit_defaults,
    _is_unitless,
    _reading_solver_input,
    _with_units,
    default_units,
    is_quantity,
    quantity_to_fs,
    unit_expression,
    ureg,
    value_and_units_to_fs,
)
from frequensolve.util.mixins import merge_extra

__all__ = [
    "Axis",
    "CoordinateSystem",
    "CoordinateValue",
    "Direction",
    "SurfaceCoordinateSystem",
    "complete_axis_alignment",
    "coordinate_value_to_fs",
    "direction_to_fs",
]


@dataclass
class CoordinateValue(UnitInputs):
    """Coordinate values tagged with units and an optional coordinate system.

    Args:
        value: Scalar, array-like, mapping, or xarray object containing the
            coordinate values.
        units: Optional units for ``value``: one unit, or one per component
            in a system with angle axes. One length unit applies to the
            length components. Pint quantities carry their own. Bare lengths
            are in the simulation's default length (metres unless the project
            or simulation sets another) and bare angles (``theta``, ``lon``,
            ...) in the system's ``angle_units`` or the default angle
            (degrees); the units of every component are written.
        system: Optional coordinate-system name that gives meaning to the
            coordinate values.
        extra: Additional solver-facing fields preserved during serialization.
    """

    _unit_inputs = {"value": "length"}

    value: Any
    units: Optional[Any] = None
    system: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fs(cls, data: Any) -> Union["CoordinateValue", Any]:
        """Deserialize a coordinate value payload.

        Args:
            data: Serialized coordinate mapping or a raw value.

        Returns:
            ``CoordinateValue`` when ``data`` is a mapping; otherwise the raw
            value unchanged.
        """

        if not isinstance(data, Mapping):
            return data
        payload = dict(data)
        return cls(
            value=payload.pop("value"),
            units=payload.pop("units", None),
            system=payload.pop("system", None),
            extra=payload,
        )

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the coordinate value for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible coordinate payload containing ``value`` and
            optional ``units``/``system`` fields.
        """

        frame = self.__dict__.get("_frame")
        if isinstance(self.value, Mapping):
            payload = _coordinate_value_and_units_to_fs(self.value, self.units)
            if "value" in payload and not payload.get("units"):
                payload["units"] = _default_component_units(
                    self.system, payload["value"], frame
                )
        else:
            payload = _coordinate_payload(
                self.value, self.units, self.system, frame=frame
            )
        if self.system is not None:
            payload["system"] = self.system
        return merge_extra(payload, self.extra, "CoordinateValue")

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report bare components with the units their axes give them."""

        if isinstance(self.value, Mapping):
            yield from super()._unitless_inputs(defaults)
            return
        if self.units is not None or not _is_unitless(self.value):
            return
        yield from _bare_component_inputs(
            "value", self.value, self.system, defaults, self.__dict__.get("_frame")
        )


@dataclass
class Direction:
    """Coordinate direction or basis vector used by coordinate-system metadata.

    Args:
        type: Direction representation, such as ``"vector"``,
            ``"coordinate_axis"``, or ``"coordinate_basis"``.
        system: Optional coordinate-system name that owns the direction.
        axis: Optional axis name for coordinate-axis directions.
        value: Optional vector value.
        components: Optional component names for basis directions.
        units: Optional vector units.
        extra: Additional solver-facing fields preserved during serialization.
    """

    type: str = "vector"
    system: Optional[str] = None
    axis: Optional[str] = None
    value: Optional[Any] = None
    components: Optional[List[str]] = None
    units: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def axis_direction(cls, axis: str, system: Optional[str] = None) -> "Direction":
        """Create a direction aligned with a named coordinate-system axis.

        Args:
            axis: Axis name.
            system: Optional coordinate-system name.

        Returns:
            Direction payload of type ``"coordinate_axis"``.
        """

        return cls(type="coordinate_axis", axis=axis, system=system)

    @classmethod
    def vector(
        cls, value: Any, units: Optional[Any] = None, system: Optional[str] = None
    ) -> "Direction":
        """Create an explicit vector direction.

        Args:
            value: Vector components.
            units: Optional component units.
            system: Optional coordinate-system name for the vector components.

        Returns:
            Direction payload of type ``"vector"``.
        """

        return cls(type="vector", value=value, units=units, system=system)

    @classmethod
    def basis(cls, components: List[str], system: Optional[str] = None) -> "Direction":
        """Create a coordinate-basis direction.

        Args:
            components: Component names that define the basis direction.
            system: Optional coordinate-system name.

        Returns:
            Direction payload of type ``"coordinate_basis"``.
        """

        return cls(type="coordinate_basis", components=components, system=system)

    @classmethod
    def from_fs(cls, data: Any) -> Union["Direction", Any]:
        """Deserialize a direction payload.

        Args:
            data: Serialized direction mapping or raw value.

        Returns:
            ``Direction`` when ``data`` is a mapping; otherwise the raw value
            unchanged.
        """

        if not isinstance(data, Mapping):
            return data
        payload = dict(data)
        return cls(
            type=payload.pop("type", "vector"),
            system=payload.pop("system", None),
            axis=payload.pop("axis", None),
            value=payload.pop("value", None),
            components=payload.pop("components", None),
            units=payload.pop("units", None),
            extra=payload,
        )

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the direction for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible direction payload.
        """

        payload: Dict[str, Any] = {"type": self.type}
        if self.system is not None:
            payload["system"] = self.system
        if self.axis is not None:
            payload["axis"] = self.axis
        if self.value is not None:
            value = value_and_units_to_fs(self.value, self.units)
            if isinstance(value, dict):
                payload.update(value)
            else:
                payload["value"] = value
        elif self.units is not None:
            payload["units"] = unit_expression(self.units)
        if self.components is not None:
            payload["components"] = self.components
        return merge_extra(payload, self.extra, "Direction")


@dataclass
class Axis(UnitInputs):
    """Named coordinate axis mapped to a physical direction.

    Args:
        name: Axis name exposed to xarray dimensions or user payloads.
        direction: Physical direction or solver-recognized direction that this
            axis follows, such as ``"x"``, ``"y"``, or ``"z"``.
        positive: Optional positive orientation, primarily used by
            surface-relative axes.
        origin: Optional axis origin. Unit-bearing values are serialized with
            ``value``/``units``; a bare origin is in the simulation's default
            length (metres unless the project or simulation sets another).
        extra: Additional solver-facing fields preserved during serialization.
    """

    _unit_inputs = {"origin": "length"}

    name: str
    direction: str
    positive: Optional[str] = None
    origin: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fs(cls, data: Union["Axis", Mapping[str, Any]]) -> "Axis":
        """Deserialize an axis payload.

        Args:
            data: Existing ``Axis`` or serialized axis mapping.

        Returns:
            ``Axis`` instance.
        """

        if isinstance(data, Axis):
            return data
        payload = dict(data)
        return cls(
            name=payload.pop("name"),
            direction=payload.pop("direction"),
            positive=payload.pop("positive", None),
            origin=payload.pop("origin", None),
            extra=payload,
        )

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize this axis for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible axis payload.
        """

        payload: Dict[str, Any] = {
            "name": self.name,
            "direction": self.direction,
        }
        if self.positive is not None:
            payload["positive"] = self.positive
        if self.origin is not None:
            payload["origin"] = _with_units(self.origin, "length")
        return merge_extra(payload, self.extra, "Axis")


@dataclass
class CoordinateSystem(UnitInputs):
    """Named coordinate system used by solver inputs and xarray-backed data.

    Bare lengths (``origin``, ``earth_radius``, a length ``fixed_value``) are
    written in the simulation's default length (metres unless the project or
    simulation sets another). Cylindrical, spherical and geographic systems
    have angle axes; bare angles on them (in points, grids, arrays and an
    angle ``fixed_value``) are in ``angle_units``, the simulation's default
    angle (degrees unless the project or simulation sets another) when
    omitted, and the system always writes that unit.

    Args:
        type: Coordinate-system family, such as ``"cartesian"`` or
            ``"surface"``.
        name: Optional coordinate-system name used by properties, grids, and
            coordinate values.
        origin: Optional coordinate-system origin.
        axis_alignment: Optional mapping between physical directions and axis
            names.
        axes: Optional explicit axes exposed by this coordinate system.
        inherit_axes: Whether unspecified physical axes should be inherited
            from the global physical coordinates.
        surface_ref: Optional model surface name or index for surface-relative
            coordinate systems.
        normal: Surface-normal direction convention for surface systems.
        earth_radius: Optional Earth radius for geographic-style systems.
        ndim: Optional declared coordinate dimension.
        fixed_axis: Optional axis fixed to ``fixed_value``.
        fixed_value: Optional fixed coordinate value for ``fixed_axis``.
        angle_units: Units of bare angles in this system, such as ``"deg"``
            or ``"rad"``; the default angle when omitted. Only systems with
            angle axes write it.
        extra: Additional solver-facing fields preserved during serialization.
    """

    _unit_inputs = {"origin": "length", "earth_radius": "length"}

    type: str = "cartesian"
    name: Optional[str] = None
    origin: Optional[Union[CoordinateValue, Any]] = None
    axis_alignment: Optional[Dict[str, str]] = None
    axes: Optional[List[Axis]] = None
    inherit_axes: Optional[bool] = None
    surface_ref: Optional[Union[str, int]] = None
    normal: Optional[str] = None
    earth_radius: Optional[Any] = None
    ndim: Optional[int] = None
    fixed_axis: Optional[str] = None
    fixed_value: Optional[Any] = None
    angle_units: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def cartesian(cls, name: str = "global", **kwargs: Any) -> "CoordinateSystem":
        """Create a Cartesian coordinate system.

        Args:
            name: Coordinate-system name.
            **kwargs: Additional ``CoordinateSystem`` fields.

        Returns:
            Cartesian coordinate system.
        """

        return cls(name=name, type="cartesian", **kwargs)

    @classmethod
    def cylindrical(cls, name: str, **kwargs: Any) -> "CoordinateSystem":
        """Create a cylindrical coordinate system.

        Args:
            name: Coordinate-system name.
            **kwargs: Additional ``CoordinateSystem`` fields.

        Returns:
            Cylindrical coordinate system.
        """

        return cls(name=name, type="cylindrical", **kwargs)

    @classmethod
    def spherical(cls, name: str, **kwargs: Any) -> "CoordinateSystem":
        """Create a spherical coordinate system.

        Args:
            name: Coordinate-system name.
            **kwargs: Additional ``CoordinateSystem`` fields.

        Returns:
            Spherical coordinate system.
        """

        return cls(name=name, type="spherical", **kwargs)

    @classmethod
    def geographic(cls, name: str = "geo", **kwargs: Any) -> "CoordinateSystem":
        """Create a geographic coordinate system.

        Args:
            name: Coordinate-system name.
            **kwargs: Additional ``CoordinateSystem`` fields.

        Returns:
            Geographic coordinate system.
        """

        return cls(name=name, type="geographic", **kwargs)

    @classmethod
    def surface(
        cls,
        name: str,
        surface: Union[str, int],
        *,
        normal: str = "up",
        offset: Optional[Any] = None,
        offset_units: Optional[Any] = None,
        **kwargs: Any,
    ) -> "CoordinateSystem":
        """Coordinate system tied to a named model surface.

        ``normal`` is retained for compatibility and creates a surface-relative
        ``z`` axis when no explicit axes are supplied.

        Args:
            name: Coordinate-system name.
            surface: Surface name or one-based surface index.
            normal: Direction considered positive relative to the surface.
            offset: Optional fixed offset along the surface-normal axis.
            offset_units: Optional units for ``offset``.
            **kwargs: Additional coordinate-system fields.

        Returns:
            ``SurfaceCoordinateSystem`` instance.
        """
        return SurfaceCoordinateSystem(
            name=name,
            surface=surface,
            normal=normal,
            offset=offset,
            offset_units=offset_units,
            **kwargs,
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "CoordinateSystem":
        """Deserialize a coordinate-system payload.

        Args:
            data: Serialized coordinate-system mapping.

        Returns:
            ``CoordinateSystem`` or ``SurfaceCoordinateSystem`` depending on
            the payload type.

        Raises:
            ValueError: If the payload names an unknown coordinate-system
                subclass.
        """

        payload = dict(data)
        class_name = payload.pop("_type", None)
        if class_name == "SurfaceCoordinateSystem":
            return SurfaceCoordinateSystem.from_fs(payload)
        if class_name is not None:
            raise ValueError(f"Unknown coordinate system type: {class_name}")
        if payload.get("type") == "surface":
            return SurfaceCoordinateSystem.from_fs(payload)
        origin = CoordinateValue.from_fs(payload.pop("origin", None))
        axes = payload.pop("axes", None)
        kind = str(payload.get("type", "")).strip().lower()
        angle_units = payload.pop("angle_units", None)
        if angle_units is None and kind in _ANGLE_SLOTS and _reading_solver_input():
            # Saved input without angle_units: the solver reads its bare angles
            # in radians.
            angle_units = "rad"
        return cls(
            type=payload.pop("type"),
            name=payload.pop("name", None),
            origin=origin,
            axis_alignment=payload.pop("axis_alignment", None),
            axes=[Axis.from_fs(axis) for axis in axes] if axes is not None else None,
            inherit_axes=payload.pop("inherit_axes", None),
            surface_ref=payload.pop("surface", None),
            normal=payload.pop("normal", payload.pop("normal_direction", None)),
            earth_radius=payload.pop("earth_radius", None),
            ndim=payload.pop("ndim", None),
            fixed_axis=payload.pop("fixed_axis", None),
            fixed_value=payload.pop("fixed_value", None),
            angle_units=angle_units,
            extra=payload,
        )

    def __post_init__(self) -> None:
        if self.angle_units is None:
            return
        if is_quantity(self.angle_units):
            self.angle_units = self.angle_units.units
        text = unit_expression(self.angle_units).strip()
        if _unit_dimension(text) != "angle":
            raise ValueError(
                f"Coordinate system {self.name!r} angle_units {text!r} is not an "
                "angle unit; use 'deg' or 'rad'"
            )
        self.angle_units = text

    def _kind(self) -> str:
        return str(self.type or "").strip().lower()

    def has_angles(self) -> bool:
        """Return whether this system has angle axes (cylindrical, spherical, geographic)."""

        return self._kind() in _ANGLE_SLOTS

    def bare_angle_units(self) -> str:
        """Return the units bare angles in this system are in.

        ``angle_units`` when set, else the default angle in effect (the
        simulation's or project's while it exports, degrees built in).
        """

        return self.angle_units or default_units("angle")

    def _receiver_axis(self, axis: Union[str, int]) -> Direction:
        """Bind a receiver direction to this frame without fixing it at one point."""
        axes = (
            _GEOGRAPHIC_RECEIVER_AXES
            if self._kind() == "geographic"
            else self.storage_axis_names()
        )
        if isinstance(axis, int):
            axis = axes[axis]
        if axis not in axes:
            raise AttributeError(
                f"{self.type} frame {self.name!r} has no {axis!r} axis"
            )
        if not self.name:
            raise ValueError("Receiver directions require a named coordinate system")
        return Direction.axis_direction(axis, system=self.name)

    @property
    def r(self) -> Direction:
        """Outward radial direction of a cylindrical or spherical frame."""
        return self._receiver_axis("r")

    @property
    def theta(self) -> Direction:
        """Tangential direction of increasing azimuth, evaluated at each receiver."""
        return self._receiver_axis("theta")

    @property
    def phi(self) -> Direction:
        """Direction of increasing polar angle in a spherical frame."""
        return self._receiver_axis("phi")

    @property
    def x(self) -> Direction:
        """Local x direction of a Cartesian or surface frame."""
        return self._receiver_axis("x")

    @property
    def y(self) -> Direction:
        """Local y direction of a Cartesian or surface frame."""
        return self._receiver_axis("y")

    @property
    def z(self) -> Direction:
        """Local z direction, including the axis of a cylindrical frame."""
        return self._receiver_axis("z")

    @property
    def east(self) -> Direction:
        """Local east along increasing longitude in a geographic frame."""
        return self._receiver_axis("east")

    @property
    def north(self) -> Direction:
        """Local north along increasing latitude in a geographic frame."""
        return self._receiver_axis("north")

    @property
    def down(self) -> Direction:
        """Local down toward the centre of a geographic frame."""
        return self._receiver_axis("down")

    @property
    def up(self) -> Direction:
        """Local up away from the centre of a geographic frame."""
        return self._receiver_axis("up")

    def storage_axis_slot(self, axis: str) -> Optional[int]:
        """Return the zero-based storage coordinate ``axis`` names, if any.

        Axis names (including renamed ``axes``) and the solver's aliases for
        this frame kind (``radius``, ``azimuth``, ``longitude``, ...) resolve.
        """

        key = str(axis).strip().lower()
        names = [name.lower() for name in self.storage_axis_names()]
        if key in names:
            return names.index(key)
        return _AXIS_ALIASES.get(self._kind(), {}).get(key)

    def axis_dimension(self, axis: str) -> str:
        """Return ``"angle"`` or ``"length"`` for a named axis of this system.

        The frame kind decides by the axis' storage coordinate (``theta`` of a
        cylinder, ``theta``/``phi`` of a sphere, ``lon``/``lat``); names the
        system does not have fall back to the usual angle names.
        """

        slot = self.storage_axis_slot(axis)
        if slot is None:
            return _fixed_value_dimension(axis)
        return "angle" if slot in _ANGLE_SLOTS.get(self._kind(), ()) else "length"

    def _component_slots(self, count: int) -> Optional[List[int]]:
        """Return the storage coordinates of a point's ``count`` components.

        Three components are the full storage coordinates; two are the
        system's solver-plane coordinates (see :meth:`solver_plane`).
        """

        if count == 3:
            return [0, 1, 2]
        if count == 2:
            plane = self.solver_plane()
            if plane is None:
                return [0, 2]
            return [index for index in range(3) if index != plane[0]]
        return None

    def component_dims(self, count: int) -> Optional[List[str]]:
        """Return ``"angle"``/``"length"`` for each of a point's ``count`` components.

        ``None`` when the components cannot be matched to axes.
        """

        slots = self._component_slots(count)
        if slots is None:
            return None
        angles = _ANGLE_SLOTS.get(self._kind(), ())
        return ["angle" if slot in angles else "length" for slot in slots]

    def component_axes(self, count: int) -> List[str]:
        """Return the axis names of a point's ``count`` components."""

        names = self.storage_axis_names()
        slots = self._component_slots(count) or list(range(count))
        return [names[slot] if slot < len(names) else str(slot) for slot in slots]

    def _fixed_dimension(self) -> str:
        return self.axis_dimension(self.fixed_axis) if self.fixed_axis else "length"

    def _payload(self, ctx: Any = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"type": self.type}
        if self.name is not None:
            payload["name"] = self.name
        if self.origin is not None:
            payload["origin"] = coordinate_value_to_fs(self.origin)
        if self.axis_alignment is not None:
            payload["axis_alignment"] = self.axis_alignment
            if len(self.axis_alignment) < 3:
                # Sauce needs all three axes; complete a partial alignment.
                try:
                    payload["axis_alignment"] = complete_axis_alignment(
                        self.axis_alignment
                    )
                except ValueError:
                    pass
        if self.axes is not None:
            payload["axes"] = [axis.to_fs(ctx) for axis in self.axes]
        if self.inherit_axes is not None:
            payload["inherit_axes"] = self.inherit_axes
        if self.surface_ref is not None:
            payload["surface"] = self.surface_ref
        if self.earth_radius is not None:
            payload["earth_radius"] = _with_units(self.earth_radius, "length")
        if self.ndim is not None:
            payload["ndim"] = self.ndim
        if self.fixed_axis is not None:
            payload["fixed_axis"] = self.fixed_axis
        if self.fixed_value is not None:
            dimension = self._fixed_dimension()
            payload["fixed_value"] = _with_units(
                self.fixed_value,
                dimension,
                self.bare_angle_units() if dimension == "angle" else None,
            )
        if self.has_angles():
            payload["angle_units"] = self.bare_angle_units()
        return payload

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Also report a bare ``fixed_value``."""

        yield from super()._unitless_inputs(defaults)
        if _is_unitless(self.fixed_value):
            from frequensolve.units import _as_unit_defaults

            dimension = self._fixed_dimension()
            if dimension == "angle" and self.angle_units:
                return  # the system states the unit of its bare angles
            units = _as_unit_defaults(defaults).unit_for(dimension)
            yield "fixed_value", units, self.fixed_value

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the coordinate system for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible coordinate-system payload.
        """

        payload = self._payload(ctx)
        return merge_extra(payload, self.extra, "CoordinateSystem")

    def basis(self) -> np.ndarray:
        """Return the frame's axis directions as global ``(x, y, z)`` columns.

        Raises:
            ValueError: If ``axis_alignment`` is not a valid alignment; see
                :func:`complete_axis_alignment`.
        """

        alignment = complete_axis_alignment(self.axis_alignment)
        return np.column_stack(
            [_ALIGNMENT_DIRECTIONS[alignment[axis]] for axis in ("x", "y", "z")]
        ).astype(float)

    def local_basis(self, points: Any = None) -> np.ndarray:
        """Return local unit vectors as columns in the solver's Cartesian frame.

        Cartesian frames use their constant axis alignment. Geographic points
        have shape (..., 2) or (..., 3) with longitude, geodetic latitude and
        optional depth. The columns are east, north, down, as in the native
        receiver basis. Depth has no effect on direction. At a pole the
        supplied longitude fixes the horizontal orientation.
        """
        if self.type == "cartesian":
            return self.basis()
        if self.type != "geographic":
            raise ValueError("Local basis requires a Cartesian or geographic frame")
        units = None
        if isinstance(points, CoordinateValue):
            if points.system and points.system != self.name:
                raise ValueError("Station coordinates belong to a different system")
            units = points.units
            points = points.value
        if is_quantity(points):
            if _unit_dimension(points.units) != "angle":
                raise ValueError("Geographic stations require angular coordinates")
            units = str(points.units)
            points = points.magnitude
        # A station pair explicitly means lon/lat even in projects where
        # a two-dimensional simulation would use longitude/depth.
        if _value_count(points) == 3:
            payload = _coordinate_payload(points, units, self, what="Station")
            points, units = payload["value"], payload["units"]
        elif isinstance(units, (tuple, list)):
            if len(units) != 2:
                raise ValueError("Specify one unit per station coordinate")
            units = [*units, None]
        coords = np.asarray(points, dtype=float)
        if (
            coords.ndim < 1
            or coords.shape[-1] not in (2, 3)
            or not np.isfinite(coords).all()
        ):
            raise ValueError(
                "Expected finite geographic stations in longitude, latitude, optional depth order"
            )
        lon_unit, lat_unit, _ = _coordinate_units(self, 3, units, what="Station")
        lon = Q_(coords[..., 0], lon_unit).to("rad").magnitude
        lat = Q_(coords[..., 1], lat_unit).to("rad").magnitude
        if np.any(np.abs(lat) > np.pi / 2):
            raise ValueError("Station latitude must be between -90 and 90 degrees")
        co, so, ca, sa = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
        east = np.stack((-so, co, np.zeros_like(co)), axis=-1)
        north = np.stack((-sa * co, -sa * so, ca), axis=-1)
        down = np.stack((-ca * co, -ca * so, -sa), axis=-1)
        return np.stack((east, north, down), axis=-1)

    def storage_axis_names(self) -> List[str]:
        """Return the solver's names for this frame's three coordinates."""

        names = list(_STORAGE_AXIS_NAMES.get(self.type, ("x", "y", "z")))
        for index, axis in enumerate(self.axes or []):
            axis = Axis.from_fs(axis) if isinstance(axis, Mapping) else axis
            if isinstance(axis, Axis):
                direction = str(axis.direction).lower()
                slot = {"x": 0, "y": 1, "z": 2}.get(direction)
                if slot is None and len(self.axes or []) == 3:
                    slot = index
                if slot is not None:
                    names[slot] = str(axis.name)
        return names

    def solver_plane(self) -> Optional[Tuple[int, float]]:
        """Return how a 2D solver reduces this frame to the x-z plane.

        Mirrors Sauce: without ``ndim``, a planar build fixes the frame
        coordinate normal to the x-z plane (Cartesian: the axis aligned with
        north/south; cylindrical: ``theta``, or ``z`` when the cylinder axis
        is normal to the plane; spherical: ``theta``, or ``phi`` at 90 degrees
        when the polar axis is normal). Surface frames fix their ``y`` axis.
        An explicit ``fixed_axis`` wins, and ``ndim=3`` keeps three
        coordinates.

        Returns:
            ``(storage index, fixed value)`` with the index zero-based and
            angles in radians, or ``None`` when the frame keeps three
            coordinates (2D points then use its first and last coordinates).
        """

        if self.ndim is not None and int(self.ndim) == 3:
            return None
        if self.type == "surface":
            return (1, 0.0) if self.fixed_axis is None else self._explicit_plane()
        if self.fixed_axis is not None:
            return self._explicit_plane()
        if self.type not in _STORAGE_AXIS_NAMES or self.type == "geographic":
            return None
        try:
            basis = self.basis()
        except ValueError:
            return None
        normal = [
            index for index in range(3) if abs(abs(basis[1, index]) - 1.0) <= 1e-12
        ]
        if not normal:
            return None
        normal_axis = normal[0]
        if self.type == "cartesian":
            return normal_axis, 0.0
        if normal_axis == 2:
            return (2, 0.0) if self.type == "cylindrical" else (2, 0.5 * math.pi)
        return 1, (0.0 if normal_axis == 1 else 0.5 * math.pi)

    def _explicit_plane(self) -> Optional[Tuple[int, float]]:
        name = str(self.fixed_axis).lower()
        names = [axis.lower() for axis in self.storage_axis_names()]
        aliases = _AXIS_ALIASES.get(self.type, {})
        index = names.index(name) if name in names else aliases.get(name)
        if index is None:
            return None
        value = self.fixed_value
        if index in _ANGLE_SLOTS.get(self._kind(), ()):
            # Angles in radians, as the solver stores them.
            units = self.bare_angle_units()
            if isinstance(value, Mapping):
                units = value.get("units") or units
                value = value.get("value")
            try:
                if is_quantity(value):
                    return index, float(cast(Any, value).to("rad").magnitude)
                return index, float(Q_(float(value or 0.0), units).to("rad").magnitude)
            except (TypeError, ValueError):
                return index, 0.0
        if isinstance(value, Mapping):
            value = value.get("value")
        if is_quantity(value):
            value = getattr(value, "magnitude")
        try:
            fixed = float(value or 0.0)
        except (TypeError, ValueError):
            fixed = 0.0
        return index, fixed

    def solver_plane_axes(self) -> List[str]:
        """Return the names of the two coordinates a 2D point gives."""

        names = self.storage_axis_names()
        plane = self.solver_plane()
        if plane is None:
            return [names[0], names[2]]
        return [name for index, name in enumerate(names) if index != plane[0]]

    def plane_points_to_global(
        self, points: Any, origin: Optional[Any] = None
    ) -> np.ndarray:
        """Map 2D frame points to global ``(x, z)`` the way Sauce does.

        Args:
            points: ``(n, 2)`` frame coordinates, lengths in one unit and
                angles in radians.
            origin: Frame origin in the same length unit, as ``(x, z)`` or
                global ``(x, y, z)``. Defaults to zero.

        Returns:
            ``(n, 2)`` global ``(x, z)`` coordinates.
        """

        values = np.atleast_2d(np.asarray(points, dtype=float))
        storage = np.zeros((values.shape[0], 3))
        plane = self.solver_plane()
        if plane is None:
            storage[:, [0, 2]] = values
        else:
            active = [index for index in range(3) if index != plane[0]]
            storage[:, active] = values
            storage[:, plane[0]] = plane[1]
        basis = self.basis()
        if self.type == "cylindrical":
            radius, angle, axial = storage.T
            local = np.column_stack(
                [radius * np.cos(angle), radius * np.sin(angle), axial]
            )
        elif self.type == "spherical":
            radius, azimuth, polar = storage.T
            local = np.column_stack(
                [
                    radius * np.sin(polar) * np.cos(azimuth),
                    radius * np.sin(polar) * np.sin(azimuth),
                    radius * np.cos(polar),
                ]
            )
        else:
            local = storage
        shift = np.zeros(3)
        if origin is not None:
            origin_values = np.asarray(origin, dtype=float).reshape(-1)
            shift = (
                np.array([origin_values[0], 0.0, origin_values[1]])
                if origin_values.size == 2
                else origin_values
            )
        global_points = shift + local @ basis.T
        return global_points[:, [0, 2]]

    def leaves_solver_plane(self) -> bool:
        """Return whether this frame's 2D points leave the x-z plane.

        A reduction set by hand, such as ``fixed_axis="z"`` on a cylinder
        whose axis points down, spans a plane other than x-z; the solver
        would project such points onto x-z.
        """

        plane = self.solver_plane()
        if plane is None or self.type in {"surface", "geographic"}:
            return False
        try:
            basis = self.basis()
        except ValueError:
            return False
        samples = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.7], [2.0, 1.3]])
        storage = np.zeros((samples.shape[0], 3))
        active = [index for index in range(3) if index != plane[0]]
        storage[:, active] = samples
        storage[:, plane[0]] = plane[1]
        if self.type == "cylindrical":
            radius, angle, axial = storage.T
            storage = np.column_stack(
                [radius * np.cos(angle), radius * np.sin(angle), axial]
            )
        elif self.type == "spherical":
            radius, azimuth, polar = storage.T
            storage = np.column_stack(
                [
                    radius * np.sin(polar) * np.cos(azimuth),
                    radius * np.sin(polar) * np.sin(azimuth),
                    radius * np.cos(polar),
                ]
            )
        return bool(np.any(np.abs((storage @ basis.T)[:, 1]) > 1e-9))

    def with_offset(
        self,
        name: str,
        offset: Any,
        *,
        units: Optional[Any] = None,
        normal: Optional[str] = None,
    ) -> "CoordinateSystem":
        """Return a copy with a fixed offset along the surface-normal axis.

        Args:
            name: Name for the returned coordinate system.
            offset: Fixed offset value.
            units: Optional units for ``offset``.
            normal: Optional replacement surface-normal convention.

        Returns:
            New coordinate system with ``fixed_axis`` and ``fixed_value`` set.
        """

        payload = self.to_fs()
        payload["name"] = name
        payload.setdefault("ndim", 2)
        if normal is not None:
            payload["normal"] = normal
        payload["fixed_axis"] = "z"
        payload["fixed_value"] = value_and_units_to_fs(offset, units)
        return self.from_fs(payload)

    def above(
        self,
        values: Any,
        distance: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
    ) -> CoordinateValue:
        """Create coordinate-aware points above this surface system.

        Args:
            values: Lateral positions or explicit surface-system point values.
            distance: Optional signed distance from the surface. When omitted,
                the final coordinate column in ``values`` is interpreted as the
                offset magnitude.
            units: Optional units for values and distance.

        Returns:
            ``CoordinateValue`` tagged with this coordinate-system name.
        """

        sign = self._above_sign()
        if distance is None:
            return self._signed_surface_points(values, sign=sign, units=units)
        return self.on_surface(values, units=units, offset=sign * distance)

    def below(
        self,
        values: Any,
        distance: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
    ) -> CoordinateValue:
        """Create coordinate-aware points below this surface system.

        Args:
            values: Lateral positions or explicit surface-system point values.
            distance: Optional signed distance from the surface. When omitted,
                the final coordinate column in ``values`` is interpreted as the
                offset magnitude.
            units: Optional units for values and distance.

        Returns:
            ``CoordinateValue`` tagged with this coordinate-system name.
        """

        sign = self._below_sign()
        if distance is None:
            return self._signed_surface_points(values, sign=sign, units=units)
        return self.on_surface(values, units=units, offset=sign * distance)

    def points_grid(
        self,
        x: Any,
        y: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
        above: Optional[Any] = None,
        below: Optional[Any] = None,
    ) -> CoordinateValue:
        """Create coordinate-aware points on a lateral tensor grid.

        Args:
            x: Lateral x-axis coordinates.
            y: Optional lateral y-axis coordinates for 3D carpets. When omitted,
                the grid is a 2D line of surface points.
            units: Optional coordinate units for the lateral axes.
            above: Optional distance above the surface.
            below: Optional distance below the surface.

        Returns:
            ``CoordinateValue`` tagged with this coordinate-system name.

        Raises:
            ValueError: If both ``above`` and ``below`` are supplied, or if the
                lateral axes cannot define a grid.
        """

        if above is not None and below is not None:
            raise ValueError("Specify only one of above or below")

        lateral, grid_units = _surface_points_grid_lateral(
            x,
            y,
            units=units,
        )
        if above is not None:
            return self.above(lateral, above, units=grid_units)
        if below is not None:
            return self.below(lateral, below, units=grid_units)
        if self.type == "surface":
            return self.on_surface(lateral, units=grid_units, offset=0.0)
        return self.points(lateral, units=grid_units)

    def _above_sign(self) -> int:
        return -1 if str(self.normal or "up").strip().lower() == "down" else 1

    def _below_sign(self) -> int:
        return 1 if str(self.normal or "up").strip().lower() == "down" else -1

    def _signed_surface_points(
        self, values: Any, *, sign: int, units: Optional[Any] = None
    ) -> CoordinateValue:
        coord_values, coord_units = _split_quantity(values, units)
        coords = np.asarray(_surface_coordinate_values(coord_values), dtype=float)
        coords[:, -1] = sign * np.abs(coords[:, -1])
        return CoordinateValue(coords.tolist(), units=coord_units, system=self.name)

    def points(
        self,
        values: Any,
        *,
        units: Optional[Any] = None,
        offset: Optional[Any] = None,
    ) -> CoordinateValue:
        """Create coordinate-aware point values in this system.

        Args:
            values: Point coordinates in this coordinate system.
            units: Optional coordinate units.
            offset: Optional surface-normal offset. Used only for surface
                coordinate systems.

        Returns:
            ``CoordinateValue`` tagged with this coordinate-system name.
        """

        if self.type == "surface":
            return self.on_surface(values, units=units, offset=offset)
        value = CoordinateValue(values, units=units, system=self.name)
        value.__dict__["_frame"] = self
        return value

    def on_surface(
        self,
        lateral: Any,
        *,
        units: Optional[Any] = None,
        offset: Optional[Any] = None,
    ) -> CoordinateValue:
        """Point values on or offset from this surface coordinate system.

        ``lateral`` can be a sequence of x positions, an explicit ``(n, 2)``
        array of ``[x, z]`` coordinates for 2D models, or an explicit
        ``(n, 3)`` array of ``[x, y, z]`` coordinates for 3D models. Passing
        ``offset`` appends a constant or per-point normal offset to one-column
        2D laterals or two-column 3D laterals.

        Args:
            lateral: Lateral coordinates or explicit surface-system points.
            units: Optional coordinate units.
            offset: Optional scalar or per-point normal offset.

        Returns:
            ``CoordinateValue`` tagged with this coordinate-system name.

        Raises:
            ValueError: If lateral coordinates or offsets have unsupported
                shapes.
        """

        lateral_values, lateral_units = _split_quantity(lateral, units)
        offset_values, offset_units = _split_quantity(offset, lateral_units)
        if offset_units is not None and lateral_units is None:
            lateral_units = offset_units
        values = _surface_coordinate_values(lateral_values, offset=offset_values)
        return CoordinateValue(values, units=lateral_units, system=self.name)

    on = on_surface


class SurfaceCoordinateSystem(CoordinateSystem):
    """Coordinate system whose selected axes are re-datumed to a model surface.

    Args:
        name: Coordinate-system name.
        surface: Surface name or one-based surface index.
        axes: Optional axes to expose. Defaults to one surface-relative ``z``
            axis.
        normal: Direction considered positive relative to the surface.
        inherit_axes: Whether missing physical axes should be inherited from
            the global physical coordinate system.
        offset: Optional fixed surface-normal offset.
        offset_units: Optional units for ``offset``.
        **kwargs: Additional coordinate-system fields.
    """

    def __init__(
        self,
        name: str,
        surface: Union[str, int],
        *,
        axes: Optional[List[Union[Axis, Mapping[str, Any]]]] = None,
        normal: str = "up",
        inherit_axes: bool = True,
        offset: Optional[Any] = None,
        offset_units: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Create a coordinate system whose last axis follows a model surface.

        Parameters mirror :meth:`CoordinateSystem.surface`. If ``offset`` is
        supplied, the generated system is fixed at that signed distance from
        the referenced surface.
        """

        if axes is None:
            axes = [Axis("z", direction="z", positive=normal)]
        axis_list = [Axis.from_fs(axis) for axis in axes]
        if offset is not None:
            kwargs.setdefault("ndim", 2)
            kwargs.setdefault("fixed_axis", axis_list[-1].name if axis_list else "z")
            kwargs.setdefault(
                "fixed_value", value_and_units_to_fs(offset, offset_units)
            )
        super().__init__(
            type="surface",
            name=name,
            surface_ref=surface,
            axes=axis_list,
            inherit_axes=inherit_axes,
            normal=normal,
            **kwargs,
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SurfaceCoordinateSystem":
        """Deserialize a surface coordinate-system payload.

        Args:
            data: Serialized surface coordinate-system mapping.

        Returns:
            ``SurfaceCoordinateSystem`` instance.

        Raises:
            ValueError: If the payload does not identify a surface.
        """

        payload = dict(data)
        payload.pop("_type", None)
        payload.pop("type", None)
        axes = payload.pop("axes", None)
        surface = payload.pop("surface", payload.pop("surface_ref", None))
        if surface is None:
            raise ValueError("SurfaceCoordinateSystem requires surface")
        normal = payload.pop("normal", payload.pop("normal_direction", "up"))
        inherit_axes = payload.pop("inherit_axes", True)
        return cls(
            name=payload.pop("name"),
            surface=surface,
            axes=axes,
            normal=normal,
            inherit_axes=inherit_axes,
            origin=CoordinateValue.from_fs(payload.pop("origin", None)),
            axis_alignment=payload.pop("axis_alignment", None),
            earth_radius=payload.pop("earth_radius", None),
            ndim=payload.pop("ndim", None),
            fixed_axis=payload.pop("fixed_axis", None),
            fixed_value=payload.pop("fixed_value", None),
            extra=payload,
        )

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize this surface coordinate system for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible surface coordinate-system payload.
        """

        payload = self._payload(ctx)
        payload.pop("type", None)
        payload["_type"] = "SurfaceCoordinateSystem"
        return merge_extra(payload, self.extra, "SurfaceCoordinateSystem")


_ANGLE_AXES = {
    "theta",
    "phi",
    "azimuth",
    "polar",
    "colatitude",
    "lon",
    "longitude",
    "lat",
    "latitude",
}

# Zero-based storage coordinates that hold angles, per frame kind, as Sauce
# classifies them. Every other coordinate is a length.
_ANGLE_SLOTS: Dict[str, Tuple[int, ...]] = {
    "cylindrical": (1,),
    "spherical": (1, 2),
    "geographic": (0, 1),
}

# Coordinate systems that names resolve to while a simulation exports, checks
# or validates its inputs (see :func:`_frames_in_scope`).
_FRAMES_IN_SCOPE: ContextVar[Optional[Mapping[str, "CoordinateSystem"]]] = ContextVar(
    "frequensolve_coordinate_systems", default=None
)


def _simulation_frames(source: Any) -> Dict[str, "CoordinateSystem"]:
    """Return ``{name: system}`` for a simulation or an iterable of systems."""

    systems: List[Any] = []
    if source is None:
        return {}
    if isinstance(source, Mapping):
        systems = list(source.values())
    elif hasattr(source, "coordinate_systems"):
        systems = [getattr(source, "global_coordinate_system", None)]
        systems += list(getattr(source, "coordinate_systems", None) or [])
    else:
        systems = list(source)
    frames: Dict[str, CoordinateSystem] = {}
    for system in systems:
        if isinstance(system, Mapping):
            system = CoordinateSystem.from_fs(system)
        if isinstance(system, CoordinateSystem) and system.name is not None:
            frames[str(system.name)] = system
    return frames


@contextmanager
def _frames_in_scope(source: Any) -> Iterator[Mapping[str, "CoordinateSystem"]]:
    """Resolve coordinate-system names against ``source`` inside the block.

    Exports, unit checks and validation put their simulation's systems in
    scope, so a point, grid or array naming a system writes the units of that
    system's axes: the default angle (or the system's ``angle_units``) on its
    angle axes, the default length on the others.

    Args:
        source: A simulation, an iterable of :class:`CoordinateSystem`, a
            mapping of name to system, or ``None`` to keep the systems already
            in scope.
    """

    if source is None:
        yield _FRAMES_IN_SCOPE.get() or {}
        return
    token = _FRAMES_IN_SCOPE.set(_simulation_frames(source))
    try:
        yield _FRAMES_IN_SCOPE.get() or {}
    finally:
        _FRAMES_IN_SCOPE.reset(token)


def _resolve_frame(system: Any) -> Optional["CoordinateSystem"]:
    """Return the coordinate system ``system`` names, if it can be found.

    Args:
        system: A :class:`CoordinateSystem`, a serialized system mapping, or
            a system name, resolved against the simulation whose inputs are
            being exported or checked.

    Returns:
        The system, or ``None`` for ``None``, ``"global"`` without a global
        system in scope, and names no system in scope carries.
    """

    if system is None:
        return None
    if isinstance(system, CoordinateSystem):
        return system
    if isinstance(system, Mapping):
        return CoordinateSystem.from_fs(system)
    return (_FRAMES_IN_SCOPE.get() or {}).get(str(system))


def _frame_of(system: Any, fallback: Any = None) -> Optional["CoordinateSystem"]:
    """Resolve ``system``; ``fallback`` is the frame the value was made in."""

    frame = _resolve_frame(system)
    if frame is None and isinstance(fallback, CoordinateSystem):
        if system is None or str(system) == str(fallback.name):
            return fallback
    return frame


def _value_count(value: Any) -> Optional[int]:
    """Return the number of components per point of a coordinate value."""

    try:
        shape = np.shape(value)
    except (TypeError, ValueError):
        return None
    return int(shape[-1]) if shape else None


def _unit_dimension(units: Any) -> Optional[str]:
    """Return ``"angle"``, ``"length"`` or ``None`` for a unit expression."""

    from frequensolve.units import BUILTIN_DEFAULT_UNITS, ureg

    try:
        unit = ureg.Unit(unit_expression(units))
    except Exception:
        return None
    for dimension in ("angle", "length"):
        reference = ureg.Unit(BUILTIN_DEFAULT_UNITS[dimension])
        if unit.dimensionality == reference.dimensionality:
            return dimension
    return None


def _axis_unit_error(
    what: str, units: Any, dimension: str, axis: str, frame: Any
) -> ValueError:
    example = "'deg' or 'rad'" if dimension == "angle" else "'m' or 'km'"
    where = f" of coordinate system {frame.name!r}" if frame is not None else ""
    return ValueError(
        f"{what} units {unit_expression(units)!r} do not fit {dimension} axis "
        f"{axis!r}{where}: use {dimension} units such as {example}"
    )


def _coordinate_units(
    system: Any,
    count: Optional[int],
    units: Any = None,
    *,
    what: str = "Coordinate",
    frame: Any = None,
) -> Any:
    """Return the units written for ``count`` coordinate components in ``system``.

    In a frame with angles (cylindrical, spherical, geographic) every
    component gets its own unit: given per-component units are checked
    against their axis, one given unit applies to the components of its
    dimension, and the others take their default (the system's
    ``angle_units``, else the default angle, on angle axes; the default
    length elsewhere). Without angles, or when the system or the component
    count cannot be resolved, one unit is written: ``units`` or the default
    length; the solver applies it to the length axes and reads angles in the
    system's ``angle_units``.

    Args:
        system: Coordinate-system name, object or ``None`` (global).
        count: Components per point, ``None`` when unknown.
        units: ``None``, one unit, or one entry (unit or ``None``) per
            component.
        what: Name of the value for error messages.
        frame: The system the value was made in, used when ``system`` is not
            in scope.

    Returns:
        One unit expression, or a list of one per component.

    Raises:
        ValueError: A unit does not fit its axis, or a list has the wrong
            length.
    """

    resolved = _frame_of(system, frame)
    listed = isinstance(units, (list, tuple))
    dims = None if resolved is None or count is None else resolved.component_dims(count)
    if (
        resolved is None
        or count is None
        or dims is None
        or ("angle" not in dims and not listed)
    ):
        if listed:
            return [_units_or_length(entry) for entry in units]
        return _units_or_length(units)
    names = resolved.component_axes(count)
    defaults = [
        resolved.bare_angle_units() if dim == "angle" else default_units("length")
        for dim in dims
    ]
    if units is None or (isinstance(units, str) and not units.strip()):
        return defaults
    if not listed:
        shared = unit_expression(units)
        dimension = _unit_dimension(shared)
        if dimension is None:
            raise _axis_unit_error(what, shared, dims[0], names[0], resolved)
        return [
            shared if dim == dimension else default
            for dim, default in zip(dims, defaults)
        ]
    if len(units) != len(dims):
        raise ValueError(
            f"{what} units must be one unit or one per component ({len(dims)}), "
            f"got {len(units)}"
        )
    out = []
    for entry, dim, name, default in zip(units, dims, names, defaults):
        if entry is None or (isinstance(entry, str) and not entry.strip()):
            out.append(default)
            continue
        text = unit_expression(entry)
        if _unit_dimension(text) != dim:
            raise _axis_unit_error(what, text, dim, name, resolved)
        out.append(text)
    return out


def _units_or_length(units: Any) -> str:
    if units is None or (isinstance(units, str) and not units.strip()):
        return default_units("length")
    return unit_expression(units)


def _nested_items(value: Any) -> Any:
    """Return ``value`` as nested lists of scalars, keeping Pint quantities."""

    if is_quantity(value):
        magnitude = value.magnitude
        if np.ndim(magnitude) == 0:
            return value
        return [_nested_items(item * value.units) for item in magnitude]
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else [_nested_items(v) for v in value]
    if isinstance(value, (list, tuple)):
        return [_nested_items(item) for item in value]
    return value


def _point_rows(value: Any) -> Tuple[List[List[Any]], List[int]]:
    """Return the points of ``value`` as rows of scalars, keeping quantities."""

    nested = _nested_items(value)
    shape: List[int] = []
    probe = nested
    while isinstance(probe, list):
        shape.append(len(probe))
        probe = probe[0] if probe else None
    if not shape:
        return [[nested]], [1]
    count = shape[-1]
    rows: List[List[Any]] = []

    def collect(item: Any, depth: int) -> None:
        if depth == len(shape) - 1:
            if not isinstance(item, list) or len(item) != count:
                raise ValueError(f"coordinate points must have {count} components")
            rows.append(item)
            return
        for entry in item:
            collect(entry, depth + 1)

    collect(nested, 0)
    return rows, shape


def _split_coordinate_quantities(
    value: Any, units: Any = None, frame: Any = None
) -> Tuple[np.ndarray, Any]:
    """Return ``(values, units)`` with Pint quantities stripped to numbers.

    Given ``units`` (one unit, or one entry per component) convert the
    quantities they fit; other quantities keep their own units. Points whose
    quantities all share one dimension outside a frame with angles keep one
    unit, the given one or the first quantity's, which plain values beside
    them share (a Cartesian point). Otherwise every component keeps its own
    units, and components without quantities take the given units, or
    ``None`` to be read in their axis default.

    Args:
        value: Coordinate values, possibly holding Pint quantities.
        units: ``None``, one unit, or one entry per component.
        frame: The coordinate system, when known.

    Returns:
        ``(float64 values, units)``; ``units`` is ``None``, one unit, or a list.
    """

    if _first_quantity_units(value) is None:
        return np.asarray(value, dtype=np.float64), units
    listed = isinstance(units, (list, tuple))
    if is_quantity(value) and np.ndim(value.magnitude) == 0:
        target = unit_expression(value.units)
        if not listed and units is not None:
            if _unit_dimension(unit_expression(units)) == _unit_dimension(target):
                target = unit_expression(units)
        return np.asarray(value.to(target).magnitude, dtype=np.float64), target
    rows, shape = _point_rows(value)
    count = shape[-1]
    if listed and len(units) != count:
        raise ValueError(
            f"Coordinate units must be one unit or one per component ({count}), "
            f"got {len(units)}"
        )
    given = (
        [None if entry is None else unit_expression(entry) for entry in units]
        if listed
        else [None if units is None else unit_expression(units)] * count
    )
    found = [_first_quantity_units([row[k] for row in rows]) for k in range(count)]
    kinds = {_unit_dimension(entry) for entry in found if entry is not None}
    dims = None if frame is None else frame.component_dims(count)
    shared = None if listed else given[0]
    one_unit = (
        not listed
        and (dims is None or "angle" not in dims)
        and len(kinds) == 1
        and (shared is None or _unit_dimension(shared) in kinds)
    )
    if one_unit:
        target = shared or unit_expression(next(e for e in found if e is not None))
        targets: List[Optional[str]] = [target] * count
    else:
        targets = []
        for k in range(count):
            entry = given[k]
            if found[k] is not None:
                # Quantities keep their units unless the given ones fit them;
                # a quantity that is neither an angle nor a length must convert.
                found_dim = _unit_dimension(found[k])
                if entry is None or (
                    found_dim is not None and _unit_dimension(entry) != found_dim
                ):
                    entry = unit_expression(found[k])
            elif not listed and entry is not None:
                # One given unit applies to the bare components it fits.
                if dims is not None and _unit_dimension(entry) != dims[k]:
                    entry = None
            targets.append(entry)
    out = np.empty((len(rows), count), dtype=np.float64)
    for k in range(count):
        for index, row in enumerate(rows):
            item = row[k]
            if is_quantity(item):
                out[index, k] = float(item.to(targets[k]).magnitude)
            else:
                out[index, k] = float(item)
    return out.reshape(shape), (targets[0] if one_unit else targets)


def _coordinate_payload(
    value: Any,
    units: Any = None,
    system: Any = None,
    *,
    what: str = "Coordinate",
    frame: Any = None,
) -> Dict[str, Any]:
    """Return ``{"value", "units"}`` for coordinates in ``system``.

    Pint quantities set the units of their components, ``units`` the rest,
    and bare components take their axis' default (see
    :func:`_coordinate_units`).
    """

    resolved = _frame_of(system, frame)
    if units is None and hasattr(value, "attrs") and not is_quantity(value):
        units = value.attrs.get("units") or None
    plain = value
    if _first_quantity_units(value) is not None:
        plain, units = _split_coordinate_quantities(value, units, resolved)
    return {
        "value": _coordinate_plain_value(plain),
        "units": _coordinate_units(
            system, _value_count(plain), units, what=what, frame=resolved
        ),
    }


def _default_component_units(system: Any, value: Any, frame: Any = None) -> Any:
    """Return the units a bare coordinate value in ``system`` is written with."""

    return _coordinate_units(system, _value_count(value), None, frame=frame)


def _bare_component_inputs(
    name: str, value: Any, system: Any, defaults: Any, frame: Any = None
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``(name, units, values)`` for bare coordinates in ``system``.

    Components on angle axes are reported apart, in the units they are read
    in (the system's ``angle_units`` or the default angle).
    """

    defaults = _as_unit_defaults(defaults)
    length = defaults.unit_for("length")
    resolved = _frame_of(system, frame)
    count = _value_count(value)
    dims = None if resolved is None or count is None else resolved.component_dims(count)
    if resolved is None or count is None or dims is None or "angle" not in dims:
        yield name, length, value
        return
    try:
        columns = np.asarray(value, dtype=float).reshape(-1, count)
    except (TypeError, ValueError):
        yield name, length, value
        return
    names = resolved.component_axes(count)
    lengths = [k for k, dim in enumerate(dims) if dim == "length"]
    if lengths and np.any(columns[:, lengths] != 0):
        yield name, length, columns[:, lengths]
    if resolved.angle_units:
        return  # the system states the unit of its bare angles
    angle = defaults.unit_for("angle")
    for k, dim in enumerate(dims):
        if dim == "angle" and np.any(columns[:, k] != 0):
            yield f"{name}[{names[k]}]", angle, columns[:, k]


def _bare_coordinate_inputs(
    name: str,
    values: Any,
    units: Any,
    system: Any,
    defaults: Any,
    frame: Any = None,
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``check_units`` entries for coordinate components without units.

    A unit given for every component applies only to the components of its
    dimension; the others are bare (see :func:`_bare_component_inputs`).
    """

    if units is None:
        if _is_unitless(values):
            yield from _bare_component_inputs(name, values, system, defaults, frame)
        return
    defaults = _as_unit_defaults(defaults)
    resolved = _frame_of(system, frame)
    try:
        columns = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return
    count = columns.shape[-1] if columns.ndim else 0
    if not count:
        return
    rows = columns.reshape(-1, count)
    listed = isinstance(units, (list, tuple))
    dims = None if resolved is None else resolved.component_dims(count)
    if resolved is None or dims is None:
        bare = [k for k, entry in enumerate(units) if entry is None] if listed else []
        if bare and np.any(rows[:, bare] != 0):
            yield name, defaults.unit_for("length"), rows[:, bare]
        return
    if listed:
        given = list(units)
    else:
        fits = _unit_dimension(units)
        given = [units if dim == fits else None for dim in dims]
    lengths = [k for k, dim in enumerate(dims) if dim == "length" and given[k] is None]
    if lengths and np.any(rows[:, lengths] != 0):
        yield name, defaults.unit_for("length"), rows[:, lengths]
    if resolved.angle_units:
        return  # the system states the unit of its bare angles
    names = resolved.component_axes(count)
    for k, dim in enumerate(dims):
        if dim == "angle" and given[k] is None and np.any(rows[:, k] != 0):
            yield f"{name}[{names[k]}]", defaults.unit_for("angle"), rows[:, k]


def _same_units(left: Any, right: Any) -> bool:
    """Return whether two coordinate unit specs name the same units."""

    lefts = list(left) if isinstance(left, (list, tuple)) else [left]
    rights = list(right) if isinstance(right, (list, tuple)) else [right]
    if len(lefts) == 1:
        lefts = lefts * len(rights)
    if len(rights) == 1:
        rights = rights * len(lefts)
    if len(lefts) != len(rights):
        return False
    for a, b in zip(lefts, rights):
        try:
            if (
                abs(
                    ureg.Quantity(1.0, unit_expression(a)).m_as(unit_expression(b))
                    - 1.0
                )
                > 1e-12
            ):
                return False
        except Exception:
            return False
    return True


def _coordinate_frame(system: Any, stashed: Any = None) -> Tuple[Any, Any]:
    """Return ``(system name, frame)`` for a coordinate system or its name."""

    if isinstance(system, CoordinateSystem):
        return system.name, system
    return system, stashed


def _is_angle_axis(name: Optional[str]) -> bool:
    """Return whether an axis name is an angle in the frame kinds that use it.

    Prefer :meth:`CoordinateSystem.axis_dimension` when the frame is known.
    """

    return str(name or "").strip().lower() in _ANGLE_AXES


def _fixed_value_dimension(axis: Optional[str]) -> str:
    return "angle" if _is_angle_axis(axis) else "length"


def _axis_default_units(system: Any, axis: Optional[str]) -> str:
    """Return the units bare values on ``axis`` of ``system`` are in."""

    if _axis_dimension(system, axis) == "length":
        return default_units("length")
    frame = _resolve_frame(system)
    return frame.bare_angle_units() if frame is not None else default_units("angle")


def _axis_units(
    system: Any, axis: str, units: Any = None, *, shared: bool = False, what: str
) -> Optional[str]:
    """Return the units written for values on ``axis`` of ``system``.

    ``units`` must fit the axis dimension (angle units on angle axes, length
    units elsewhere). A ``shared`` unit, one given for every axis, applies
    only to the axes of its dimension; ``None`` is returned for the others.
    Without units the axis default is returned.

    Raises:
        ValueError: A unit does not fit the axis.
    """

    dimension = _axis_dimension(system, axis)
    if units is None or (isinstance(units, str) and not units.strip()):
        return _axis_default_units(system, axis)
    text = unit_expression(units.units if is_quantity(units) else units)
    fits = _unit_dimension(text)
    if fits == dimension:
        return text
    if shared and fits in ("angle", "length"):
        return None
    raise _axis_unit_error(what, text, dimension, axis, _resolve_frame(system))


def _axis_dimension(system: Any, axis: Optional[str]) -> str:
    """Return ``"angle"`` or ``"length"`` for ``axis`` of ``system``.

    The frame decides when it can be resolved; otherwise the axis name does.
    """

    frame = _resolve_frame(system)
    if frame is not None and axis is not None:
        return frame.axis_dimension(axis)
    return _fixed_value_dimension(axis)


def _split_quantity(
    value: Any, units: Optional[Any] = None
) -> tuple[Any, Optional[Any]]:
    if is_quantity(value):
        target_units = units or value.units
        return value.to(target_units).magnitude, target_units
    quantity_units = _first_quantity_units(value)
    if quantity_units is not None:
        target_units = units or quantity_units
        return _strip_coordinate_quantities(value, target_units), target_units
    return value, units


def _first_quantity_units(value: Any) -> Optional[Any]:
    if is_quantity(value):
        return value.units
    if isinstance(value, np.ndarray) and value.dtype == object:
        for item in value.flat:
            units = _first_quantity_units(item)
            if units is not None:
                return units
    if isinstance(value, (list, tuple)):
        for item in value:
            units = _first_quantity_units(item)
            if units is not None:
                return units
    return None


def _strip_coordinate_quantities(value: Any, units: Any) -> Any:
    if is_quantity(value):
        return value.to(units).magnitude
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            values = [_strip_coordinate_quantities(item, units) for item in value.flat]
            return np.asarray(values, dtype=float).reshape(value.shape)
        return value
    if isinstance(value, (list, tuple)):
        return [_strip_coordinate_quantities(item, units) for item in value]
    return value


def _surface_points_grid_lateral(
    x: Any,
    y: Optional[Any],
    *,
    units: Optional[Any] = None,
) -> tuple[np.ndarray, Optional[Any]]:
    grid_units = units or _first_quantity_units(x)
    if grid_units is None and y is not None:
        grid_units = _first_quantity_units(y)

    x_values, _ = _split_quantity(x, grid_units)
    x_axis = _grid_coordinate_axis("x", x_values)

    if y is None:
        return x_axis.reshape(-1, 1), grid_units

    y_values, _ = _split_quantity(y, grid_units)
    y_axis = _grid_coordinate_axis("y", y_values)
    xx, yy = np.meshgrid(x_axis, y_axis, indexing="xy")
    return np.column_stack([xx.ravel(), yy.ravel()]), grid_units


def _grid_coordinate_axis(name: str, values: Any) -> np.ndarray:
    axis = np.asarray(values, dtype=float).reshape(-1)
    if axis.size == 0:
        raise ValueError(f"{name} must contain at least one coordinate")
    if not np.isfinite(axis).all():
        raise ValueError(f"{name} coordinates must be finite")
    return axis


def _coordinate_plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _coordinate_plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coordinate_plain_value(item) for item in value]
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        return float(value)
    if hasattr(value, "values") and not isinstance(value, (str, bytes)):
        value = value.values
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"f", "i", "u"}:
            return value.astype(np.float64, copy=False).tolist()
        if value.dtype.kind == "O":
            return [_coordinate_plain_value(item) for item in value.tolist()]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            array = np.asarray(value)
            if array.dtype.kind in {"f", "i", "u"}:
                return array.astype(np.float64, copy=False).tolist()
        except (TypeError, ValueError):
            pass
        return value.tolist()
    return value


def _coordinate_value_and_units_to_fs(value: Any, units: Optional[Any] = None) -> Any:
    if is_quantity(value):
        target_units = units or value.units
        return {
            "value": _coordinate_plain_value(value.to(target_units).magnitude),
            "units": unit_expression(target_units),
        }
    if isinstance(value, Mapping):
        payload = _coordinate_plain_value(value)
        if units is not None and "units" not in payload:
            payload["units"] = unit_expression(units)
        return payload

    detected_units = units
    if detected_units is None and hasattr(value, "attrs"):
        detected_units = value.attrs.get("units")

    plain = _coordinate_plain_value(value)
    if detected_units:
        return {"value": plain, "units": unit_expression(detected_units)}
    return plain


def _surface_coordinate_values(lateral: Any, offset: Optional[Any] = None) -> Any:
    values = np.asarray(lateral, dtype=float)
    if values.ndim == 0:
        values = values.reshape(1, 1)
    elif values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[1] not in (1, 2, 3):
        raise ValueError(
            "surface coordinates must have shape (n,), (n, 1), (n, 2), or (n, 3)"
        )

    n = values.shape[0]
    if offset is None:
        if values.shape[1] > 1:
            return values.tolist()
        return np.column_stack([values[:, 0], np.zeros(n)]).tolist()

    if values.shape[1] == 3:
        raise ValueError(
            "surface offset cannot be supplied with explicit 3D coordinates"
        )
    offset_values = np.asarray(offset, dtype=float)
    if offset_values.ndim == 0:
        offset_values = np.full(n, float(offset_values))
    if offset_values.shape != (n,):
        raise ValueError("surface offset must be scalar or one value per point")
    return np.column_stack([values, offset_values]).tolist()


_ALIGNMENT_DIRECTIONS: Dict[str, Tuple[float, float, float]] = {
    "east": (1.0, 0.0, 0.0),
    "west": (-1.0, 0.0, 0.0),
    "north": (0.0, 1.0, 0.0),
    "south": (0.0, -1.0, 0.0),
    "down": (0.0, 0.0, 1.0),
    "up": (0.0, 0.0, -1.0),
}
_DEFAULT_ALIGNMENT = {"x": "east", "y": "north", "z": "down"}
# Geographic points use lon/lat/depth. The receiver direction provider
# instead requires the names of the local physical basis vectors.
_GEOGRAPHIC_RECEIVER_AXES = ("east", "north", "down", "up")
_STORAGE_AXIS_NAMES: Dict[str, Tuple[str, str, str]] = {
    "cartesian": ("x", "y", "z"),
    "cylindrical": ("r", "theta", "z"),
    "spherical": ("r", "theta", "phi"),
    "geographic": ("lon", "lat", "depth"),
    "surface": ("x", "y", "z"),
}
# Sauce's kind-specific fixed-axis and receiver-axis aliases (zero-based).
_AXIS_ALIASES: Dict[str, Dict[str, int]] = {
    "cartesian": {"east": 0, "west": 0, "north": 1, "south": 1, "down": 2, "up": 2},
    "cylindrical": {"radius": 0, "azimuth": 1, "axial": 2},
    "spherical": {"radius": 0, "azimuth": 1, "polar": 2},
    "geographic": {"east": 0, "longitude": 0, "north": 1, "latitude": 1},
    "surface": {
        "below": 2,
        "down": 2,
        "depth": 2,
        "above": 2,
        "up": 2,
        "elevation": 2,
        "height": 2,
    },
}


def complete_axis_alignment(alignment: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Return a right-handed ``x``/``y``/``z`` axis alignment.

    ``axis_alignment`` names the global direction (east, west, north, south,
    down or up) of a frame's ``x``, ``y`` and ``z`` axes, and Sauce needs a
    right-handed set. Axes left out are completed from the given ones: two
    given axes fix the third by the right-hand rule, and with one given axis
    the first perpendicular default (``x`` east, then ``z`` down, then ``y``
    north) is kept before the third follows. A 2D frame therefore needs only
    its in-plane axes: ``{"x": "east", "z": "up"}`` completes with ``y``
    south.

    Args:
        alignment: Partial or complete alignment, or ``None`` for the default
            east/north/down frame.

    Returns:
        Complete alignment mapping ``x``, ``y`` and ``z`` to direction names.

    Raises:
        ValueError: For unknown axes or directions, parallel axes, or a
            complete alignment that is left-handed.
    """

    given: Dict[str, np.ndarray] = {}
    for key, value in (alignment or {}).items():
        axis = str(key).strip().lower()
        if axis not in {"x", "y", "z"}:
            raise ValueError(f"axis_alignment keys must be x, y or z; got {key!r}")
        direction = str(value).strip().lower()
        if direction not in _ALIGNMENT_DIRECTIONS:
            choices = ", ".join(_ALIGNMENT_DIRECTIONS)
            raise ValueError(
                f"axis_alignment[{axis!r}] = {value!r} is not one of {choices}"
            )
        given[axis] = np.asarray(_ALIGNMENT_DIRECTIONS[direction])
    for first, second in (("x", "y"), ("x", "z"), ("y", "z")):
        if first in given and second in given and abs(given[first] @ given[second]):
            raise ValueError(
                f"axis_alignment axes {first} and {second} must be perpendicular"
            )
    if not given:
        given = {
            axis: np.asarray(_ALIGNMENT_DIRECTIONS[name])
            for axis, name in _DEFAULT_ALIGNMENT.items()
        }
    if len(given) == 1:
        (only,) = given
        for axis in ("x", "z", "y"):
            default = np.asarray(_ALIGNMENT_DIRECTIONS[_DEFAULT_ALIGNMENT[axis]])
            if axis != only and not abs(default @ given[only]):
                given[axis] = default
                break
    if len(given) == 2:
        if "z" not in given:
            given["z"] = np.cross(given["x"], given["y"])
        elif "x" not in given:
            given["x"] = np.cross(given["y"], given["z"])
        else:
            given["y"] = np.cross(given["z"], given["x"])
    if np.cross(given["x"], given["y"]) @ given["z"] < 0.5:
        expected = _direction_name(np.cross(given["x"], given["y"]))
        raise ValueError(
            "axis_alignment must be right-handed (z = x cross y); with these x "
            f"and y, z is {expected!r}. Give only the axes you need and the "
            "rest are completed."
        )
    return {axis: _direction_name(given[axis]) for axis in ("x", "y", "z")}


def _direction_name(vector: np.ndarray) -> str:
    for name, direction in _ALIGNMENT_DIRECTIONS.items():
        if np.allclose(vector, direction):
            return name
    raise ValueError(f"Not an axis-aligned direction: {vector}")


def coordinate_value_to_fs(value: Any) -> Any:
    """Serialize coordinate-like values for solver input.

    Args:
        value: ``CoordinateValue``, Pint quantity, array-like value, or
            JSON-compatible scalar/mapping.

    Returns:
        JSON-compatible coordinate value.
    """

    if isinstance(value, CoordinateValue):
        return value.to_fs()
    if is_quantity(value):
        return _coordinate_payload(value)
    if isinstance(value, Mapping):
        payload = _coordinate_plain_value(value)
        if "value" in payload:
            payload["units"] = _coordinate_units(
                payload.get("system"),
                _value_count(payload["value"]),
                payload.get("units") or None,
            )
        return payload
    plain = _coordinate_plain_value(value)
    if _is_unitless(plain):
        # Bare coordinates are lengths in the simulation's default length.
        return {"value": plain, "units": default_units("length")}
    return plain


def direction_to_fs(value: Any) -> Any:
    """Serialize direction-like values for solver input.

    Args:
        value: ``Direction``, Pint quantity, or raw solver-compatible value.

    Returns:
        JSON-compatible direction payload or the raw value unchanged.
    """

    if isinstance(value, Direction):
        return value.to_fs()
    if is_quantity(value):
        return quantity_to_fs(value)
    return value
