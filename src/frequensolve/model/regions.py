"""Named material volumes composed from registered implicit surfaces."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Optional, Union

from .implicit_geometry import ImplicitSurface, RBFSurface

__all__ = ["GeometryExpression", "ModelRegion", "inside", "outside"]

Surface = Union[str, ImplicitSurface, RBFSurface]


class GeometryExpression:
    """A volume expression. Use & for intersection, | for union, and - for difference."""

    def __init__(self, node: Mapping[str, Any]):
        self._node = copy.deepcopy(dict(node))

    def to_fs(self) -> dict:
        """Return the native geometry expression."""
        return copy.deepcopy(self._node)

    def _combine(self, operation: str, other: GeometryExpression) -> GeometryExpression:
        if not isinstance(other, GeometryExpression):
            return NotImplemented
        return GeometryExpression(
            {"_type": operation, "a": self._node, "b": other._node}
        )

    def __bool__(self) -> bool:
        raise TypeError("Use &, | and - to combine geometry expressions")

    def __and__(self, other: GeometryExpression) -> GeometryExpression:
        return self._combine("intersection", other)

    def __or__(self, other: GeometryExpression) -> GeometryExpression:
        return self._combine("union", other)

    def __sub__(self, other: GeometryExpression) -> GeometryExpression:
        return self._combine("difference", other)


def _surface_name(surface: Surface) -> str:
    name = (
        surface.name if isinstance(surface, (ImplicitSurface, RBFSurface)) else surface
    )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a named implicit surface or its registry name")
    return name


def inside(surface: Surface) -> GeometryExpression:
    """Select the negative side of a named implicit field."""
    return GeometryExpression({"surface": _surface_name(surface)})


def outside(surface: Surface) -> GeometryExpression:
    """Select the positive side of a named implicit field."""
    return GeometryExpression({"surface": _surface_name(surface), "sign": -1})


@dataclass
class ModelRegion:
    """A volume assigned to a material block. Higher priority wins in an overlap."""

    name: str
    geometry: GeometryExpression
    mesh_block_id: int
    priority: Optional[int] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or any(c.isspace() for c in self.name)
        ):
            raise ValueError("A region requires a nonempty name without whitespace")
        if (
            isinstance(self.mesh_block_id, bool)
            or not isinstance(self.mesh_block_id, Integral)
            or self.mesh_block_id < 1
        ):
            raise ValueError("mesh_block_id must be a positive integer")
        if self.priority is not None and (
            isinstance(self.priority, bool) or not isinstance(self.priority, Integral)
        ):
            raise ValueError("priority must be an integer")
        if not isinstance(self.geometry, GeometryExpression):
            raise TypeError("geometry must be a GeometryExpression")

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> ModelRegion:
        """Read an existing region, preserving its native geometry tree."""
        return cls(**{**data, "geometry": GeometryExpression(data["geometry"])})

    def to_fs(self) -> dict:
        """Serialize a native Model/regions entry."""
        return {
            "name": self.name,
            "mesh_block_id": int(self.mesh_block_id),
            **({"priority": int(self.priority)} if self.priority is not None else {}),
            "geometry": self.geometry.to_fs(),
        }
