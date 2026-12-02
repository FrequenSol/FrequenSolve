"""Material assignment for constructed geometry volumes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from frequensolve.geometry.volumes import Volume
from frequensolve.model.implicit_geometry import ImplicitSurface
from frequensolve.model.model import ModelBase, ModelSubdomain
from frequensolve.model.regions import GeometryExpression, ModelRegion
from frequensolve.util.class_registry import register_class


@dataclass(frozen=True)
class Region:
    """A material occupying a volume. The builder assigns an unused block ID by default."""

    name: str
    volume: Volume
    physics: str
    properties: Mapping[str, Any] | None = field(default_factory=dict)
    priority: Optional[int] = None
    mesh_block_id: Optional[int] = None


@register_class
class ModelBuilder(ModelBase):
    """Build a simulation model by appending named material regions."""

    def add_region(
        self, region: Region | ModelRegion | Mapping[str, Any]
    ) -> ModelRegion:
        """Register a material region and return it with its assigned mesh block ID."""
        if not isinstance(region, Region):
            return super().add_region(region)
        if not isinstance(region.volume, Volume):
            raise TypeError("A Region requires a geometry volume")
        if not isinstance(region.name, str) or not region.name.strip():
            raise ValueError("A region requires a name")
        if any(
            item.name and item.name.casefold() == region.name.casefold()
            for item in (*self.regions, *self.subdomains)
        ):
            raise ValueError(f"Region name {region.name!r} is already used")

        block = region.mesh_block_id
        if block is None:
            block = self._next_available_mesh_block_id()
        elif any(
            item.mesh_block_id == block for item in (*self.regions, *self.subdomains)
        ):
            raise ValueError(f"Mesh block ID {block} is already used")

        surfaces = {s.name.casefold(): s for s in self.implicit_surfaces}
        pending: list[ImplicitSurface] = []

        def register(surface: ImplicitSurface) -> str:
            key = surface.name.casefold()
            existing = surfaces.get(key)
            if existing is None:
                pending.append(surface)
                surfaces[key] = surface
            elif existing is not surface and existing.to_fs() != surface.to_fs():
                raise ValueError(f"Conflicting definitions of surface {surface.name!r}")
            return surfaces[key].name

        expr = GeometryExpression(region.volume._compile(register))
        native = ModelRegion(region.name, expr, block, region.priority)
        material = ModelSubdomain(
            block,
            name=region.name,
            physics=region.physics,
            properties=None if region.properties is None else dict(region.properties),
        )
        self.implicit_surfaces.extend(pending)
        self.regions.append(native)
        self.subdomains.append(material)
        return native

    def append(self, region: Region) -> ModelRegion:
        """Register a material region through the original builder entry point."""
        return self.add_region(region)

    def interface(
        self, a: str | Region | ModelRegion, b: str | Region | ModelRegion
    ) -> str:
        """Name of the Sauce face set between two touching material regions."""
        names = [
            item.name if isinstance(item, (Region, ModelRegion)) else item
            for item in (a, b)
        ]
        if names[0] == names[1]:
            raise ValueError("An interface requires two distinct regions")
        # Sauce orders materials by decreasing priority, then by declaration order.
        ordered = sorted(self.regions, key=lambda r: -(r.priority or 0))
        pair = [r.name for r in ordered if r.name in names]
        if len(pair) != 2:
            raise ValueError(f"Unknown region in {names}")
        return f"interface_{pair[0]}_{pair[1]}"
