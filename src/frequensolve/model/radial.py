"""Nested circular/elliptical pipe sections and particulate material regions."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, cast

import numpy as np
from numpy.typing import NDArray

from frequensolve.model.implicit_geometry import ImplicitSurface
from frequensolve.model.model import ModelBase, ModelSubdomain
from frequensolve.model.property import Property, PropertyExpression, coord, var
from frequensolve.units import Q_, default_units, is_quantity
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
        value = Q_(value["value"], value.get("units", units)).to(units).magnitude
    result = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Geometry lengths must be finite")
    return result


@register_class
class RadialModel(ModelBase):
    """A full 2D pipe cross-section or a finite 3D pipe along z.

    Layers are added from the centre out, using cumulative ``radius`` or a
    pair of ellipse semiaxes. ``thickness`` expands both preceding semiaxes.
    Coordinates are (x,z) in 2D and (x,y,z) in 3D; a 2D section is **not** an
    axisymmetric model. Bare lengths use ``units``, by default the default
    length in effect when the model is built (metres unless the project sets
    another); the model's payload always states them.

    Material properties and per-layer ``physics`` follow ``LayeredModel``.
    ``add_inclusion`` places disjoint disks (2D) or spheres (3D) within a named
    layer. ``mesh`` creates a conforming GMP mesh with optional Gmsh, used only
    during authoring; execution and adaptive refinement remain native.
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
        if units is None:
            units = default_units("length")
        Q_(1, units).to("m")
        self.units = str(units)
        self.center = _length(center, units)
        if self.center.shape != (2,):
            raise ValueError("center must contain two cross-section coordinates")
        self.z_limits = None if z_limits is None else _length(z_limits, units)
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

    def _material(
        self, name: str, properties: Mapping[str, Any] | None, physics: str | None
    ) -> ModelSubdomain:
        if not name or name in {s.name for s in self.subdomains}:
            raise ValueError("Material region names must be nonempty and unique")
        domain = ModelSubdomain(
            mesh_block_id=self._next_available_mesh_block_id(),
            name=name,
            properties=None if properties is None else dict(properties),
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
    ) -> ModelSubdomain:
        """Append a disk or annular layer; return its material subdomain."""
        if (radius is None) == (thickness is None):
            raise ValueError("Specify exactly one of radius or thickness")
        previous = np.asarray(self.layers[-1]["radii"] if self.layers else [0, 0])
        radii = _length(radius if radius is not None else thickness, self.units)
        if radii.ndim == 0:
            radii = np.repeat(radii, 2)
        if radii.shape != (2,):
            raise ValueError("radius must be a scalar or two ellipse semiaxes")
        if thickness is not None:
            radii = previous + radii
        if np.any(radii <= previous):
            raise ValueError("Each layer must strictly enclose the previous layer")
        material = self._material(name, properties, physics)
        self.layers.append(
            dict(name=name, radii=radii.tolist(), mesh_block_id=material.mesh_block_id)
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
        physics: str | None = None,
        fitted: bool = True,
    ) -> ModelSubdomain:
        """Add a disk/sphere strictly inside a host, rejecting touching regions.

        The containment test is conservative for ellipses: it requires the
        sphere's circumscribed radial margin to fit the host ellipse. The
        inclusion name also identifies its implicit circle/sphere surface for
        ``mesh.add_surface_grading(name, ...)``. With ``fitted=False``, the
        inclusion changes the host material properties through coordinate
        expressions without adding mesh entities or changing its physics.
        """
        if not isinstance(fitted, bool):
            raise TypeError("fitted must be a boolean")
        c = _length(center, self.units)
        radius_value = _length(radius, self.units)
        if c.shape != (self.dimension,) or radius_value.ndim != 0 or radius_value <= 0:
            raise ValueError(
                "Inclusion needs dimension-sized center and positive radius"
            )
        r = float(radius_value)
        index = next(
            (i for i, layer in enumerate(self.layers) if layer["name"] == host), None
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
        material = self._material(name, properties, physics)
        host_material = next(s for s in self.subdomains if s.name == host)
        if not fitted:
            if physics is not None and physics != host_material.physics:
                raise ValueError("Material-only inclusions must use the host physics")
            if host_material.physics == "acoustic" and "Vs" in material.properties:
                raise ValueError(
                    "Acoustic material-only inclusions cannot have shear stiffness"
                )
            for key in material.properties:
                if key not in host_material.properties:
                    raise ValueError(f"Host has no background property {key!r}")
        self.add_implicit_surface(
            ImplicitSurface(name, "sphere", c=c.tolist(), r=r, units=self.units)
        )
        self.inclusions.append(
            dict(
                name=name,
                center=c.tolist(),
                radius=r,
                host=host,
                mesh_block_id=(
                    material.mesh_block_id if fitted else host_material.mesh_block_id
                ),
                fitted=fitted,
            )
        )
        if fitted:
            self.add_subdomain(material)
            return material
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
        symbols = {f"radial_{a}": coord("global", a, units=self.units) for a in axes}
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
            host.fields[field] = copy.deepcopy(value)
            property_expression = host.properties[key].expression
            assert property_expression is not None
            property_expression.node["branches"].append(
                {"if": condition, "then": {"field": field}}
            )

    def to_fs(self, ctx: ExportContext | None = None) -> dict[str, Any]:
        """Export standard material domains plus round-trip authoring geometry."""
        payload = super().to_fs(ctx)
        payload.setdefault("surfaces", [])
        payload["radial_geometry"] = dict(
            units=self.units,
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
        element_size: Any = None,
        curvature_points: int = 16,
        sectors: int | None = None,
        core: str = "triangles",
        core_radius: Any = None,
    ) -> MeshManager:
        """Write a conforming GMP mesh and return its ``MeshManager``.

        ``sectors=4`` creates four curved triangles in the central disk and
        four curved quads per annulus, independently of material-only inclusions.
        ``core_radius`` optionally confines those triangles inside a mesh-only
        circular ring, with same-material quads outside it; it creates no layer.
        ``core="ogrid"`` instead uses a central diamond and four surrounding
        quads (requires four sectors). This circular 2D seed needs no Gmsh; native adaptivity supplies resolution.
        Otherwise requires ``frequensolve[meshing]``. Circular 2D edges retain exact arcs;
        elliptical edges and 3D surfaces are faceted. Increase curvature_points
        and reduce element_size to converge that geometric approximation.
        Boundary labels are ``radial_outer`` and, in 3D, ``z_min``/``z_max``.
        Use ``model.pml()`` to request native automatic radial extrusion and
        stretching for frequency-domain and transient jobs.
        """
        from frequensolve.mesh.mesh_manager import MeshManager
        from frequensolve.mesh.radial import build_radial_mesh, build_sector_mesh

        if sectors is not None:
            if element_size is not None:
                raise ValueError("Specify sectors or element_size, not both")
            destination = Path(path).expanduser().resolve()
            radius = None if core_radius is None else _length(core_radius, self.units)
            build_sector_mesh(self, destination, sectors, core=core, core_radius=radius)
            return MeshManager(file=destination, format="gmp")
        if core != "triangles" or core_radius is not None:
            raise ValueError("core and core_radius require a sector seed")
        if element_size is None:
            raise ValueError("Specify element_size or sectors")

        size = _length(element_size, self.units)
        if size.ndim != 0 or size <= 0:
            raise ValueError("element_size must be a positive scalar length")
        if (
            isinstance(curvature_points, bool)
            or int(curvature_points) != curvature_points
            or curvature_points < 12
        ):
            raise ValueError("curvature_points must be an integer >= 12")
        if not self.layers:
            raise ValueError("Add at least one layer before meshing")
        destination = Path(path).expanduser().resolve()
        build_radial_mesh(self, destination, float(size), int(curvature_points))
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
        radial = {
            key: {"value": float(value), "units": self.units}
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
