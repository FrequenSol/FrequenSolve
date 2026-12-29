"""Nested circular/elliptical pipe sections and particulate material regions."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, cast

import numpy as np
from numpy.typing import NDArray

from frequensolve.model.implicit_geometry import ImplicitSurface
from frequensolve.model.model import ModelBase, ModelSubdomain
from frequensolve.model.property import Property, PropertyExpression, coord, var
from frequensolve.model.stiffness import Orientation
from frequensolve.units import (
    Q_,
    _as_unit_defaults,
    _is_unitless,
    default_units,
    is_quantity,
)
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from frequensolve.mesh.boundary_conditions import BoundaryCondition
    from frequensolve.mesh.mesh_manager import MeshManager

__all__ = ["RadialModel"]


def _length(value: Any, units: Any) -> NDArray[np.float64]:
    if is_quantity(value):
        value = value.to(units).magnitude
    elif isinstance(value, Mapping):
        if value.get("units") is None:
            value = value["value"]
        else:
            value = Q_(value["value"], value["units"]).to(units).magnitude
    result = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Geometry lengths must be finite")
    return result


def _has_units(value: Any) -> bool:
    return is_quantity(value) or (
        isinstance(value, Mapping) and value.get("units") is not None
    )


def _same_units(left: str, right: str) -> bool:
    return bool(np.isclose(float(Q_(1.0, left).to(right).magnitude), 1.0))


@register_class
class RadialModel(ModelBase):
    """A full 2D pipe cross-section or a finite 3D pipe along z.

    Layers are added from the centre out, using cumulative ``radius`` or a
    pair of ellipse semiaxes. ``thickness`` expands both preceding semiaxes.
    Coordinates are (x,z) in 2D and (x,y,z) in 3D; a 2D section is **not** an
    axisymmetric model. Bare lengths are in ``units``; without ``units`` they
    are in the default length where the model is exported (metres unless the
    project or simulation sets another), and
    :func:`~frequensolve.units.check_units` reports them. Without ``units``,
    give every length units or none: lengths with units are then kept in
    metres. :attr:`units` is the unit the model's lengths are in where it is
    read, and the model's payload always states it.

    Material properties and per-layer ``physics`` follow ``LayeredModel``.
    ``add_inclusion`` changes a layer's properties inside disjoint disks (2D)
    or spheres (3D). ``mesh`` writes a coarse curved seed for a 2D model of
    circular layers; native adaptive refinement supplies the resolution.
    """

    dimension: int

    def __init__(
        self,
        *,
        name: str = "pipe",
        dimension: int = 2,
        center: Any = (0, 0),
        z_limits: Any = None,
        units: Any = None,
        attenuation_model: str | None = None,
    ) -> None:
        if dimension not in (2, 3):
            raise ValueError("RadialModel dimension must be 2 or 3")
        if units is not None:
            Q_(1, units).to("m")
            units = str(units)
        # Declared units, or metres once lengths with units fix them; None
        # while lengths are bare and read in the default length.
        self._units: str | None = units
        self._declared_units = units is not None
        self._bare_lengths = False
        self._assumed_units: tuple[tuple[str, str, Any], ...] = ()
        # Default length that call-time products (mesh, PML) of a model with
        # bare lengths were written in.
        self._products_units: str | None = None
        self.center = self._lengths(center, "center")
        if self.center.shape != (2,):
            raise ValueError("center must contain two cross-section coordinates")
        self.z_limits = (
            None if z_limits is None else self._lengths(z_limits, "z_limits")
        )
        if dimension == 3:
            if (
                self.z_limits is None
                or self.z_limits.shape != (2,)
                or self.z_limits[0] >= self.z_limits[1]
            ):
                raise ValueError("3D pipes require increasing z_limits")
        elif z_limits is not None:
            raise ValueError("z_limits is only used by 3D pipes")
        self.layers: list[dict[str, Any]] = []
        self.inclusions: list[dict[str, Any]] = []
        super().__init__(
            name=name, dimension=dimension, attenuation_model=attenuation_model
        )

    @property
    def units(self) -> str:
        """Units of the model's lengths: ``units=``, else the default length."""

        return self._units or default_units("length")

    @units.setter
    def units(self, value: Any) -> None:
        Q_(1, value).to("m")
        self._units = str(value)
        self._declared_units = True

    def _lengths(self, value: Any, what: str) -> NDArray[np.float64]:
        """Return lengths in the model's units, recording bare ones."""

        if self._declared_units:
            return _length(value, self._units)
        if _has_units(value):
            if self._bare_lengths:
                raise ValueError(
                    f"RadialModel {what} has units while other lengths have none; "
                    "give every length units or pass units="
                )
            self._units = self._units or "m"
            return _length(value, self._units)
        bare = value["value"] if isinstance(value, Mapping) else value
        if _is_unitless(bare):
            if self._units is not None:
                raise ValueError(
                    f"RadialModel {what} has no units while other lengths do; "
                    "give every length units or pass units="
                )
            self._bare_lengths = True
            self._assumed_units += ((what, "length", bare),)
        return _length(bare, "m")

    def _product_units(self) -> str:
        """Return the length units of a call-time product such as a mesh."""

        units = self.units
        if self._units is None:
            if self._products_units and not _same_units(self._products_units, units):
                raise ValueError(
                    f"RadialModel products were written with bare lengths in "
                    f"{self._products_units} and in {units}; give the model units="
                )
            self._products_units = units
        return units

    def _unitless_inputs(self, defaults: Any) -> Iterator[tuple[str, str, Any]]:
        defaults = _as_unit_defaults(defaults)
        for name, dimension in self._unit_inputs.items():
            value = getattr(self, name, None)
            if _is_unitless(value):
                yield name, defaults.unit_for(dimension), value
        if self._units is None:
            for name, dimension, value in self._assumed_units:
                yield name, defaults.unit_for(dimension), value

    @contextmanager
    def _length_state(self) -> Iterator[None]:
        """Undo the length bookkeeping of a failed ``add_*`` call."""

        before = (self._units, self._bare_lengths, self._assumed_units)
        try:
            yield
        except BaseException:
            self._units, self._bare_lengths, self._assumed_units = before
            raise

    def _material(
        self,
        name: str,
        properties: Mapping[str, Any] | None,
        physics: str | None,
        orientation: Orientation | str | None = None,
    ) -> ModelSubdomain:
        if not name or name in {s.name for s in self.subdomains}:
            raise ValueError("Material region names must be nonempty and unique")
        domain = ModelSubdomain(
            mesh_block_id=self._next_available_mesh_block_id(),
            name=name,
            properties=None if properties is None else dict(properties),
            orientation=orientation,
            physics=physics,
        )
        return domain

    def add_layer(
        self,
        *,
        name: str,
        properties: Mapping[str, Any] | None,
        radius: Any = None,
        thickness: Any = None,
        physics: str | None = None,
        orientation: Orientation | str | None = None,
    ) -> ModelSubdomain:
        """Append a disk or annular layer; return its material subdomain."""

        if (radius is None) == (thickness is None):
            raise ValueError("Specify exactly one of radius or thickness")
        with self._length_state():
            previous = np.asarray(self.layers[-1]["radii"] if self.layers else [0, 0])
            given = "radius" if radius is not None else "thickness"
            radii = self._lengths(
                radius if radius is not None else thickness, f"layers[{name!r}].{given}"
            )
            if radii.ndim == 0:
                radii = np.repeat(radii, 2)
            if radii.shape != (2,):
                raise ValueError("radius must be a scalar or two ellipse semiaxes")
            if thickness is not None:
                radii = previous + radii
            if np.any(radii <= previous):
                raise ValueError("Each layer must strictly enclose the previous layer")
            material = self._material(name, properties, physics, orientation)
            self.layers.append(
                dict(
                    name=name,
                    radii=radii.tolist(),
                    mesh_block_id=material.mesh_block_id,
                )
            )
            self.add_subdomain(material)
        return material

    def add_inclusion(
        self,
        *,
        name: str,
        center: Any,
        radius: Any,
        host: str,
        properties: Mapping[str, Any] | None,
    ) -> ModelSubdomain:
        """Change a layer's properties inside a disk (2D) or sphere (3D).

        The inclusion keeps the host layer's physics and may set only
        properties the host already has. Its properties are coordinate
        expressions on the host, so it adds no mesh entities and
        ``RadialModel.mesh`` seeds the model unchanged. It must lie strictly
        inside its host and must not touch another inclusion; the containment
        test is conservative for ellipses (the sphere's circumscribed radial
        margin must fit the host ellipse). The inclusion name also identifies
        its implicit circle/sphere surface for
        ``mesh.add_surface_grading(name, ...)``. Returns the host subdomain.
        """
        with self._length_state():
            c = self._lengths(center, f"inclusions[{name!r}].center")
            radius_value = self._lengths(radius, f"inclusions[{name!r}].radius")
            if (
                c.shape != (self.dimension,)
                or radius_value.ndim != 0
                or radius_value <= 0
            ):
                raise ValueError(
                    "Inclusion needs dimension-sized center and positive radius"
                )
            r = float(radius_value)
            index = next(
                (i for i, layer in enumerate(self.layers) if layer["name"] == host),
                None,
            )
            if index is None:
                raise ValueError(f"Unknown host layer {host!r}")
            delta = c[:2] - self.center
            axes = np.array(self.layers[index]["radii"])
            if np.linalg.norm(delta / axes) + r / min(axes) >= 1:
                raise ValueError("Inclusion must lie strictly inside its host boundary")
            if index:
                inner = np.array(self.layers[index - 1]["radii"])
                if np.linalg.norm(delta / inner) - r / min(inner) <= 1:
                    raise ValueError("Inclusion intersects the inner host boundary")
            if self.z_limits is not None and (
                c[2] - r <= self.z_limits[0] or c[2] + r >= self.z_limits[1]
            ):
                raise ValueError("Inclusion intersects a pipe end")
            for other in self.inclusions:
                if np.linalg.norm(c - other["center"]) <= r + other["radius"]:
                    raise ValueError("Inclusions must not touch or overlap")
            if name in self._reserved_surface_names():
                raise ValueError(f"Surface name {name!r} is already used")
            host_material = next(s for s in self.subdomains if s.name == host)
            material = self._material(name, properties, host_material.physics)
            shear = any(key.lower() == "vs" for key in material.properties)
            if host_material.physics == "acoustic" and shear:
                raise ValueError(
                    f"Inclusion {name!r} sets Vs inside acoustic host {host!r}; an "
                    f"inclusion keeps its host's physics"
                )
            for key in material.properties:
                if key not in host_material.properties:
                    raise ValueError(
                        f"Host {host!r} has no background property {key!r} for "
                        f"inclusion {name!r}"
                    )
            units: dict[str, Any] = (
                {} if self._units is None else {"units": self._units}
            )
            surface = ImplicitSurface(name, "sphere", c=c.tolist(), r=r, **units)
            # Its bare lengths are reported as the inclusion's.
            surface._assumed_units = ()
            self.add_implicit_surface(surface)
            self.inclusions.append(
                dict(name=name, center=c.tolist(), radius=r, host=host)
            )
            self._add_material_inclusion(host_material, material, c, r)
        return host_material

    def _add_material_inclusion(
        self,
        host: ModelSubdomain,
        material: ModelSubdomain,
        center: NDArray[np.float64],
        radius: float,
    ) -> None:
        """Overlay a disk/sphere using existing property expressions and named fields."""
        axes = ("x", "z") if self.dimension == 2 else ("x", "y", "z")
        # Without units the coordinates take the default length on export,
        # with the model's bare lengths.
        symbols = {f"radial_{a}": coord("global", a, units=self._units) for a in axes}
        distance2 = sum(
            (var(f"radial_{a}") - float(c)) ** 2 for a, c in zip(axes, center)
        )
        condition = (cast(PropertyExpression, distance2) < radius**2).to_fs()
        for key, value in material.properties.items():
            background = f"radial_background_{key}"
            field = f"radial_inclusion_{material.name}_{key}"
            if background not in host.fields:
                host.fields[background] = copy.deepcopy(host.properties[key])
                expression = {
                    "op": "case",
                    "branches": [],
                    "else": {"field": background},
                }
                host.properties[key] = Property.expr(expression, symbols=symbols)
                # The model reports its bare lengths; the coordinates follow them.
                host.properties[key]._derived_symbols = frozenset(symbols)
            host.fields[field] = copy.deepcopy(value)
            property_expression = host.properties[key].expression
            assert property_expression is not None
            property_expression.node["branches"].append(
                {"if": condition, "then": {"field": field}}
            )

    def to_fs(self, ctx: ExportContext | None = None) -> dict[str, Any]:
        """Export standard material domains plus round-trip authoring geometry.

        Bare lengths are written in the default length in effect here.

        Raises:
            ValueError: ``mesh`` or ``pml`` wrote this model's bare lengths in
                another default length.
        """
        units = self.units
        if self._products_units and not _same_units(self._products_units, units):
            raise ValueError(
                f"RadialModel {self.name!r} wrote its mesh or PML with bare "
                f"lengths in {self._products_units}, but this simulation reads "
                f"bare lengths in {units}. Give the model units=, or build the "
                "mesh and PML inside fs.using_unit_defaults(project)."
            )
        payload = super().to_fs(ctx)
        payload.setdefault("surfaces", [])
        names = {item["name"] for item in self.inclusions}
        for surface in payload["surfaces"]:
            if surface.get("name") in names and surface.get("units") is None:
                surface["units"] = units
        payload["radial_geometry"] = dict(
            units=units,
            center=self.center.tolist(),
            z_limits=None if self.z_limits is None else self.z_limits.tolist(),
            layers=copy.deepcopy(self.layers),
            inclusions=copy.deepcopy(self.inclusions),
        )
        return payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> RadialModel:
        payload = copy.deepcopy(dict(data))
        geometry = payload.pop("radial_geometry")
        payload["_type"] = "ModelBase"
        base = ModelBase.from_fs(payload)
        model = cls(
            name=base.name,
            dimension=cast(int, base.dimension),
            center=geometry["center"],
            z_limits=geometry["z_limits"],
            units=geometry["units"],
        )
        for key, value in vars(base).items():
            setattr(model, key, value)
        model.layers = geometry["layers"]
        model.inclusions = geometry["inclusions"]
        return model

    def mesh(
        self,
        path: str | Path,
        *,
        sectors: int = 4,
        core: str = "triangles",
        core_radius: Any = None,
    ) -> MeshManager:
        """Write a coarse curved seed mesh (GMP) and return its ``MeshManager``.

        The seed has ``sectors`` curved triangles in the central disk and
        ``sectors`` curved quads per annulus; every circular interface is an
        exact arc. Native adaptive refinement supplies the resolution, so the
        seed only captures the topology. ``core_radius`` confines the
        triangles inside a mesh-only circular ring, with same-material quads
        outside it; it creates no layer. ``core="ogrid"`` instead uses a
        central diamond and four surrounding quads (four sectors only).

        The seed needs a 2D model with concentric circular layers; inclusions
        need no mesh entities. For a 3D pipe or elliptical layers, author the
        mesh elsewhere and attach it with ``MeshManager(file=...)``. The outer
        boundary is labelled ``radial_outer``; use ``model.pml()`` to request
        native automatic radial extrusion and stretching for frequency-domain
        and transient jobs.
        """
        from frequensolve.mesh.mesh_manager import MeshManager
        from frequensolve.mesh.radial import build_sector_mesh

        destination = Path(path).expanduser().resolve()
        units = self._product_units()
        radius = None if core_radius is None else _length(core_radius, units)
        build_sector_mesh(self, destination, sectors, core=core, core_radius=radius)
        return MeshManager(file=destination, format="gmp")

    def pml(self, **kwargs: Any) -> BoundaryCondition:
        """Absorb radially outside a circular exterior layer in either job family.

        Inner material layers may be elliptical. The exterior circle supplies
        the radial coordinate and its circumferential stretch; no hand-authored
        absorbing material or mesh cells are required. In 3D add end conditions
        separately on ``z_min`` and ``z_max``.
        """
        from frequensolve.mesh.boundary_conditions import BoundaryCondition

        if not self.layers:
            raise ValueError("Add a circular exterior layer before requesting PML")
        a, b = self.layers[-1]["radii"]
        if a != b:
            raise ValueError(
                "Radial PML requires a circular exterior; add a circular bath around elliptical layers"
            )
        units = self._product_units()
        radial = {
            key: {"value": float(value), "units": units}
            for key, value in zip(("radius", "center_x", "center_y"), (a, *self.center))
        }
        return BoundaryCondition(
            boundaries="radial_outer", conditions="pml", pml_radial=radial, **kwargs
        )

    def plot(
        self, *, ax: Axes | None = None, figsize: tuple[float, float] = (7, 6)
    ) -> Axes:
        """Plot the authored cross-section (central slice for a 3D pipe)."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Ellipse, Patch

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        colors = plt.get_cmap("tab10")
        handles = []
        for i, layer in reversed(list(enumerate(self.layers))):
            a, b = layer["radii"]
            ax.add_patch(
                Ellipse(
                    (float(self.center[0]), float(self.center[1])),
                    2 * a,
                    2 * b,
                    facecolor=colors(i % 10),
                    edgecolor="0.2",
                    lw=0.8,
                )
            )
            handles.append(Patch(facecolor=colors(i % 10), label=layer["name"]))
        for item in self.inclusions:
            r = item["radius"]
            if self.z_limits is not None:
                dz = item["center"][2] - np.mean(self.z_limits)
                if abs(dz) >= r:
                    continue
                r = np.sqrt(r * r - dz * dz)
            ax.add_patch(
                Circle(
                    item["center"][:2], r, facecolor="0.3", edgecolor="white", lw=0.6
                )
            )
        if self.inclusions:
            handles.append(Patch(facecolor="0.3", label="Particles"))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel(f"x ({self.units})")
        ax.set_ylabel(f"{'z' if self.dimension == 2 else 'y'} ({self.units})")
        ax.legend(handles=handles[::-1], loc="upper left", bbox_to_anchor=(1.02, 1))
        return ax
