"""Layered seismic model container and serialization logic.

``LayeredModel`` is the main user-facing model builder for stratigraphic
velocity/property models. It owns ordered surfaces, layers, fractures,
boreholes, solver-contract export, and reconstruction
from saved FrequenSolve payloads.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

import xarray as xr

from frequensolve._property_names import property_default_units
from frequensolve.mesh.mesh_generators import (
    HexMeshGenerator,
    TetMeshGenerator,
    _Length,
    _ModelBox,
)
from frequensolve.model.attenuation import AttenuationConfig
from frequensolve.model.implicit_geometry import (
    implicit_surface_from_fs,
    split_surface_payloads,
)
from frequensolve.model.model import ModelBase, ModelSubdomain
from frequensolve.model.property import (
    canonical_property_name,
)
from frequensolve.units import (
    _as_unit_defaults,
    _is_unitless,
    default_units,
    unit_expression,
    value_and_units_to_fs,
)
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext
from frequensolve.util.named_list import NamedList
from frequensolve.util.physics import model_dimension

from ._utils import (
    _coerce_domain_limits,
    _convert_dataarray_units,
    _convert_units,
    _property_units,
)
from .authoring import LayeredAuthoringMixin
from .borehole import (
    Borehole,
)
from .sampling import LayeredSamplingMixin
from .surfaces import (
    Fracture,
    Layer,
    SimpleSurface,
    _is_fracture_surface_payload,
    _model_surface_from_fs,
)

__all__ = ["LayeredModel"]


# A positional mapping can be a legacy depth payload on LayeredModel.
@register_class
@dataclass(kw_only=True)
class LayeredModel(LayeredAuthoringMixin, LayeredSamplingMixin, ModelBase):  # type: ignore[misc]
    """Layered seismic model with ordered surfaces and material intervals.

    Args:
        name: Model name used in project paths and serialized payloads.
        dimension: Model dimension. Layered models support 2D and 3D.
        x_limits: Physical x-domain limits. Values may be bare floats or
            unit-bearing payloads.
        y_limits: Physical y-domain limits for 3D models. Must be omitted for
            2D models.
        surfaces: Optional initial surface collection.
        boreholes: Optional initial borehole collection.
        borehole_reduction: ``"tube"`` replaces 3D cased-borehole fluid volumes
            with axial pressure carriers for transient coupled Galerkin jobs.
            Casing remains resolved; fluid columns must have no plugs. There
            is no fluid exchange with fractures. Omit for volumetric fluid.
        ordering: Whether layers are authored from top to bottom or bottom to
            top.
        attenuation_model: Optional model-wide attenuation model name.
        reference_frequency: Optional positive attenuation reference frequency.
            Bare values are interpreted as hertz; Pint quantities and
            unit-bearing mappings may use compatible frequency units.
        extra: Additional serialized fields preserved on round trip.

    Raises:
        ValueError: If the dimension is unsupported, required 3D limits are
            missing, or 2D models are given ``y_limits``.

    Notes:
        A complete layered model has at least two surfaces and at least one
        layer. Authoring normally alternates ``add_surface(...)`` and
        ``add_layer(...)`` so each layer receives an upper and lower surface.
    """

    x_limits: Any
    y_limits: Optional[Any] = None
    surfaces: NamedList = field(default_factory=NamedList)
    boreholes: NamedList = field(default_factory=NamedList)
    borehole_reduction: Optional[Literal["tube"]] = None
    ordering: Literal["top_down", "bottom_up"] = "top_down"
    extra: Dict[str, Any] = field(default_factory=dict)

    _last_added: str = "none"
    _surface_names: Set[str] = field(default_factory=set)
    _layer_names: Set[str] = field(default_factory=set)
    _borehole_names: Set[str] = field(default_factory=set)
    _fracture_names: Set[str] = field(default_factory=set)
    _x_units: Optional[str] = field(default=None, init=False, repr=False)
    _y_units: Optional[str] = field(default=None, init=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "x_limits" and "_x_units" in self.__dict__:
            object.__setattr__(self, "_x_units", None)
        elif name == "y_limits" and "_y_units" in self.__dict__:
            object.__setattr__(self, "_y_units", None)
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.dimension = model_dimension(self.dimension)
        if self.dimension not in {2, 3}:
            raise ValueError("LayeredModel dimension must be 2 or 3")
        self._validate_borehole_reduction()
        self._normalize_domain_limits()
        if self.dimension == 3:
            if self.y_limits is None:
                raise ValueError("3D LayeredModel requires y_limits=[min, max]")
        elif self.y_limits is not None:
            raise ValueError("2D LayeredModel does not accept y_limits")

    def _validate_borehole_reduction(self) -> None:
        """Validate the public reduction selector independently of model completion."""
        if self.borehole_reduction is None:
            return
        if self.borehole_reduction != "tube":
            raise ValueError('borehole_reduction must be "tube" or None')
        if self.dimension != 3:
            raise ValueError('borehole_reduction="tube" requires a 3D model')

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        yield from super()._unitless_inputs(defaults)
        length = _as_unit_defaults(defaults).unit_for("length")
        for name, units in (("x_limits", self._x_units), ("y_limits", self._y_units)):
            value = getattr(self, name)
            if units is None and _is_unitless(value):
                yield name, length, value

    def _normalize_domain_limits(self) -> None:
        x_units = self._x_units
        x_limits, detected_x_units = _coerce_domain_limits(
            self.x_limits,
            "x_limits",
        )
        object.__setattr__(self, "x_limits", x_limits)
        object.__setattr__(self, "_x_units", detected_x_units or x_units)
        if self.y_limits is None:
            object.__setattr__(self, "_y_units", None)
        else:
            y_units = self._y_units
            y_limits, detected_y_units = _coerce_domain_limits(
                self.y_limits,
                "y_limits",
            )
            object.__setattr__(self, "y_limits", y_limits)
            object.__setattr__(self, "_y_units", detected_y_units or y_units)

    def x_limits_in(self, units: Optional[Any] = None) -> Tuple[float, float]:
        """Return x-domain limits converted to requested units.

        Args:
            units: Optional target units. When omitted, limits are returned in
                their stored units.

        Returns:
            Tuple ``(xmin, xmax)`` as floats.
        """

        self._normalize_domain_limits()
        target_units = unit_expression(units) if units is not None else None
        source = self._x_units or default_units("length")
        return (
            float(_convert_units(self.x_limits[0], source, target_units)),
            float(_convert_units(self.x_limits[1], source, target_units)),
        )

    def y_limits_in(self, units: Optional[Any] = None) -> Tuple[float, float]:
        """Return y-domain limits converted to requested units.

        Args:
            units: Optional target units. When omitted, limits are returned in
                their stored units.

        Returns:
            Tuple ``(ymin, ymax)`` as floats.

        Raises:
            ValueError: If called on a 2D model without ``y_limits``.
        """

        self._normalize_domain_limits()
        if self.y_limits is None:
            raise ValueError("LayeredModel has no y_limits")
        target_units = unit_expression(units) if units is not None else None
        source = self._y_units or default_units("length")
        return (
            float(_convert_units(self.y_limits[0], source, target_units)),
            float(_convert_units(self.y_limits[1], source, target_units)),
        )

    @property
    def surface_names(self) -> List[str]:
        """Return model surface names in their current ordering.

        Returns:
            List of surface names.
        """

        return [surf.name for surf in self.surfaces]

    @property
    def layer_names(self) -> List[str]:
        """Return stratigraphic layer names in their current ordering.

        Returns:
            List of layer names.
        """

        return [layer.name for layer in self.layers]

    @property
    def borehole_names(self) -> List[str]:
        """Return names of boreholes attached to this model.

        Returns:
            List of borehole names.
        """

        return [borehole.name for borehole in self.boreholes]

    @property
    def layers(self) -> NamedList:
        """Return formation layer subdomains.

        Returns:
            ``NamedList`` containing only stratigraphic ``Layer`` objects,
            excluding fracture and borehole material subdomains.
        """

        return NamedList(
            [subdomain for subdomain in self.subdomains if isinstance(subdomain, Layer)]
        )

    @property
    def z_limits(self) -> Tuple[float, float]:
        """Return the depth envelope of the model's stratigraphic surfaces.

        Returns:
            Tuple ``(zmin, zmax)`` as floats.

        Raises:
            ValueError: If fewer than two surfaces are available.
        """

        return self.z_limits_in()

    def z_limits_in(self, units: Optional[Any] = None) -> Tuple[float, float]:
        """Return model depth limits converted to requested units.

        Args:
            units: Optional target units. When omitted, the surfaces' depth
                units, or the default length if a nonzero depth is bare.

        Returns:
            Tuple ``(zmin, zmax)`` as floats.

        Raises:
            ValueError: If fewer than two surfaces are available.
        """

        lower, upper = self._z_limit_lengths()
        units = unit_expression(units) if units is not None else self._default_z_units()
        (z0,), (z1,) = _ModelBox((lower,), (upper,)).resolve(units)
        return z0, z1

    def _z_limit_lengths(self) -> Tuple[Tuple[_Length, ...], Tuple[_Length, ...]]:
        """Return the depths that bound the model, ``(lower, upper)``.

        The model spans from the least of ``lower`` to the greatest of
        ``upper``. Each depth is ``(value, units)``, ``units`` ``None`` if bare.
        """

        if len(self.surfaces) < 2:
            raise ValueError("LayeredModel requires at least two surfaces for z_limits")
        top, bottom = self.upper_surface(), self.lower_surface()

        def extrema(surface: SimpleSurface) -> Tuple[_Length, _Length]:
            units = _property_units(surface.depth)
            low, high = surface.extrema
            return (float(low), units), (float(high), units)

        # Pinching layers can expose an internal horizon beyond the nominal
        # first/last surfaces. Marker surfaces do not extend the domain, and
        # explicit cutting surfaces still bound a truncated model.
        bounds = [
            extrema(surface)
            for surface in self.surfaces
            if surface.interface or surface is top or surface is bottom
        ]
        lower = tuple(low for low, _ in bounds)
        upper = tuple(high for _, high in bounds)
        if top.cutting:
            lower = (extrema(top)[0],)
        if bottom.cutting:
            upper = (extrema(bottom)[1],)
        return lower, upper

    def property_units(self, property: str) -> Optional[str]:
        """Return the units of the first subdomain that defines a property.

        A bare value counts in the default units of the property's dimension
        (``m/s`` for ``vp`` unless the project or simulation sets another).

        Args:
            property: Property name or alias.

        Returns:
            Unit expression string. Without declared units, the default units
            of the property's dimension when bare values are present (they are
            read in them), or ``None`` for expressions and dimensionless and
            unregistered properties.
        """

        property = canonical_property_name(property)
        bare = False
        for subdomain in self.subdomains:
            if property not in subdomain.properties:
                continue
            prop = subdomain.properties[property]
            units = _property_units(prop)
            if units:
                return units
            # Expressions carry the units of their operands when evaluated.
            bare = bare or getattr(prop, "expression", None) is None
        return property_default_units(property) if bare else None

    def convert_property_units(
        self,
        data: xr.DataArray,
        property: str,
        units: Optional[Any],
    ) -> xr.DataArray:
        """Convert sampled property data to requested display units.

        Args:
            data: Sampled property data.
            property: Property name or alias used to infer source units when
                ``data`` has no units attribute.
            units: Optional target units. When omitted, the property's stored
                units are used.

        Returns:
            Data array with values converted and unit metadata updated.
        """

        target_units = unit_expression(units) if units is not None else None
        source_units = data.attrs.get("units") or self.property_units(property)
        if target_units is None:
            target_units = source_units
        return _convert_dataarray_units(data, source_units, target_units)

    def extreme_values(
        self,
        property: str,
        units: Optional[Any] = None,
    ) -> Tuple[float, float]:
        """Return global minimum and maximum for a property across subdomains.

        Args:
            property: Property name or alias.
            units: Optional units for returned extrema.

        Returns:
            Tuple ``(minimum, maximum)`` as floats.

        Raises:
            ValueError: If no subdomain declares the requested property.
        """

        property = canonical_property_name(property)
        target_units = (
            unit_expression(units)
            if units is not None
            else self.property_units(property)
        )
        vmin = 1.0e8
        vmax = -1.0e8
        for subdomain in self.subdomains:
            if property not in subdomain.properties:
                continue
            prop = subdomain.properties[property]
            prop_min, prop_max = prop.extrema
            source_units = _property_units(prop, property)
            prop_min = float(prop_min)
            prop_max = float(prop_max)
            prop_min = float(_convert_units(prop_min, source_units, target_units))
            prop_max = float(_convert_units(prop_max, source_units, target_units))
            vmin = min(prop_min, vmin)
            vmax = max(prop_max, vmax)
        if vmin == 1.0e8:
            raise ValueError(f"Property '{property}' not found in any layer")
        return vmin, vmax

    def hex_mesh_generator(
        self, n: Optional[List[int]] = None, *, core_type: Optional[str] = None
    ) -> HexMeshGenerator:
        """Create a hexahedral mesh generator covering the model bounds.

        Layer surfaces are always element boundaries. ``n_z`` sets a target
        vertical edge size, the model height divided by ``n_z``, and the solver
        splits each layer into the whole number of rows whose mean height is
        closest to it, at least one. Thin layers stay one element thick and
        thick layers get several rows; ``n_z = 1`` keeps one row per layer.
        Mesh adaptation refines from this initial mesh. 3D models and models
        with boreholes keep one row per layer for now; the solver warns when
        ``n_z`` asks for more. The bounds are the model's limits and depths;
        the simulation reads bare ones in its default length.

        Args:
            n: Optional element counts, ``[n_x, n_z]`` in 2D or
                ``[n_x, n_y, n_z]`` in 3D. Defaults to 8 elements along each
                horizontal axis and one row per layer.
            core_type: Optional 3D borehole core cell type ("prism" or "hex").

        Returns:
            Configured hexahedral mesh generator.

        Raises:
            ValueError: If the model does not yet have enough surfaces to
                determine bounds, or ``n`` is not one positive count per axis.
        """

        self._validate_bounds_for_meshing()
        generator = HexMeshGenerator(
            n=self._layered_mesh_counts(n), core_type=core_type
        )
        return generator._with_model_box(self._mesh_box())

    def tet_mesh_generator(self, n: Optional[List[int]] = None) -> TetMeshGenerator:
        """Create a tetrahedral mesh generator covering the model bounds.

        Args:
            n: Optional element counts before tetrahedralization; see
                :meth:`hex_mesh_generator`.

        Returns:
            Configured tetrahedral mesh generator.

        Raises:
            ValueError: If the model does not yet have enough surfaces to
                determine bounds, or ``n`` is not one positive count per axis.
        """

        self._validate_bounds_for_meshing()
        generator = TetMeshGenerator(n=self._layered_mesh_counts(n))
        return generator._with_model_box(self._mesh_box())

    def _layered_mesh_counts(self, n: Optional[List[int]]) -> Optional[List[int]]:
        """Check that ``n`` has one positive count per axis, vertical last."""

        if n is None:
            return None
        counts = [int(value) for value in n]
        dimension = int(self.dimension)
        axes = "[n_x, n_z]" if dimension == 2 else "[n_x, n_y, n_z]"
        if len(counts) != dimension:
            raise ValueError(
                f"Layered mesh n takes {dimension} counts, {axes}; got {counts}. "
                f"Use n_z = 1 for one element row per layer."
            )
        if min(counts) < 1:
            raise ValueError(f"Layered mesh counts must be positive; got {counts}")
        return counts

    def _mesh_bounds(self) -> Tuple[List[float], List[float], Optional[str]]:
        """Return the mesh box in the model's length units and those units.

        Bare limits and depths are in the default length in scope; when any
        is bare, the box is in it and ``units`` is ``None``.
        """

        box = self._mesh_box()
        l_bound, u_bound = box.resolve(box.units)
        return l_bound, u_bound, box.units

    def _mesh_box(self) -> _ModelBox:
        """Return the mesh box as the model's limits and bounding depths."""

        self._normalize_domain_limits()
        limits = [(self.x_limits, self._x_units)]
        if self.dimension == 3:
            limits.append((self.y_limits, self._y_units))
        z_lower, z_upper = self._z_limit_lengths()
        lower = [((float(low), units),) for (low, _), units in limits] + [z_lower]
        upper = [((float(high), units),) for (_, high), units in limits] + [z_upper]
        axes_units = [units for _, units in limits] + [self._default_z_units()]
        # A bare axis puts the whole box in the default length.
        units = None if None in axes_units else axes_units[0]
        return _ModelBox(tuple(lower), tuple(upper), units)

    @classmethod
    def from_fs(cls, data: Dict) -> "LayeredModel":
        """Deserialize a layered model from a solver payload.

        Args:
            data: Serialized layered model payload containing surfaces,
                subdomains, bounds, ordering, and optional boreholes.

        Returns:
            New ``LayeredModel`` instance with surfaces, layers, fractures, and
            boreholes restored.

        Raises:
            ValueError: If the payload is missing required surfaces or layers,
                has too few layer definitions for the surface intervals, or has
                unused layer definitions after reconstruction.
        """
        data = copy.deepcopy(data)
        # Create copy and remove surfaces to pass rest to parent
        implicit_surfaces, surfs = split_surface_payloads(data.pop("surfaces"))
        subdomains = data.pop("subdomains")
        boreholes = data.pop("boreholes", [])
        property_spaces = data.pop("property_spaces", None) or {}
        data.pop("fractures", None)
        if len(surfs) < 2:
            raise ValueError("LayeredModel requires at least two surfaces")
        if len(subdomains) == 0:
            raise ValueError("LayeredModel requires at least one layer")

        fracture_mesh_block_ids = {
            surface.get("mesh_block_id")
            for surface in surfs
            if isinstance(surface, Mapping)
            and _is_fracture_surface_payload(surface)
            and surface.get("mesh_block_id") is not None
        }
        formation_subdomains = [
            subdomain
            for subdomain in subdomains
            if subdomain.get("mesh_block_id") not in fracture_mesh_block_ids
        ]
        reserved_subdomains = [
            subdomain
            for subdomain in subdomains
            if subdomain.get("mesh_block_id") in fracture_mesh_block_ids
        ]
        fracture_subdomains = {
            subdomain.get("mesh_block_id"): subdomain
            for subdomain in reserved_subdomains
        }
        emitted_fracture_subdomains: Set[int] = set()
        layer_count = sum(1 for surface in surfs if surface.get("interface", True)) - 1
        if len(formation_subdomains) < layer_count:
            raise ValueError("LayeredModel has fewer layer definitions than intervals")
        layers = formation_subdomains[:layer_count]
        extra_subdomains = formation_subdomains[layer_count:]

        name = data.pop("name", None)
        data.pop("_type", None)
        data.pop("schema", None)
        dimension = data.pop("dimension", None)
        borehole_reduction: Optional[Literal["tube"]] = None
        if dimension == 3 and data.get("reduced_borehole") == {"reduction": "tube"}:
            data.pop("reduced_borehole")
            borehole_reduction = "tube"
        x_limits = data.pop("x_limits", data.pop("xlimits", None))
        y_limits = data.pop("y_limits", data.pop("ylimits", None))
        ordering = data.pop("ordering", "top_down")
        attenuation_payload = data.pop("attenuation", None)
        attenuation = (
            AttenuationConfig.from_fs(attenuation_payload)
            if attenuation_payload is not None
            else None
        )
        model = LayeredModel(
            name=name,
            dimension=dimension,
            x_limits=x_limits,
            y_limits=y_limits,
            ordering=ordering,
            borehole_reduction=borehole_reduction,
            attenuation_model=attenuation.model if attenuation else None,
            reference_frequency=(
                attenuation.reference_frequency if attenuation else None
            ),
            property_spaces=property_spaces,
        )
        if attenuation is not None:
            model._attenuation_extra = attenuation.fs_extra()
        for region in data.pop("regions", []):
            model.add_region(region)
        model.extra = data

        def add_model_surface(surface_payload: Mapping[str, Any]) -> None:
            nonlocal model
            surface = _model_surface_from_fs(surface_payload)
            model += surface
            if not isinstance(surface, Fracture) or surface.mesh_block_id is None:
                return
            subdomain_payload = fracture_subdomains.get(surface.mesh_block_id)
            if subdomain_payload is None:
                return
            model += ModelSubdomain.from_fs(subdomain_payload)
            emitted_fracture_subdomains.add(surface.mesh_block_id)

        add_model_surface(surfs[0])

        n_surf = len(surfs)
        isurf = 1
        ilayer = 0
        while isurf < n_surf:
            if ilayer >= len(layers):
                raise ValueError("LayeredModel has more surfaces than layer intervals")
            # Add layer
            model += Layer.from_fs(layers[ilayer])
            ilayer += 1

            # Add any non-interface surfaces (surfaces not between layers)
            while surfs[isurf].get("interface", True) is False:
                add_model_surface(surfs[isurf])
                isurf += 1
                if isurf >= n_surf:
                    raise ValueError("LayeredModel ended with a non-interface surface")

            # Add surface
            add_model_surface(surfs[isurf])
            isurf += 1

        if ilayer != len(layers):
            raise ValueError("LayeredModel has unused layer definitions")

        for subdomain in extra_subdomains:
            model += ModelSubdomain.from_fs(subdomain)
        for mesh_block_id, subdomain in fracture_subdomains.items():
            if mesh_block_id not in emitted_fracture_subdomains:
                model += ModelSubdomain.from_fs(subdomain)
        for borehole in boreholes:
            model += Borehole.from_fs(borehole)
        for surface_payload in implicit_surfaces:
            model += implicit_surface_from_fs(surface_payload)

        return model

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize the layered model to the solver model contract.

        Args:
            ctx: Optional export context used for project-relative paths and
                HDF5-backed property storage.

        Returns:
            Solver-ready model payload with bounds, surfaces, subdomains,
            ordering, and boreholes.

        Raises:
            ValueError: If the model is incomplete.
        """

        ctx = ctx or ExportContext()
        self._normalize_domain_limits()
        self._validate_complete()

        base_dict = super().to_fs(ctx)
        surfaces = []
        for i, surface in enumerate(self.surfaces):
            payload = surface.to_fs(ctx)
            if i == len(self.surfaces) - 1:
                payload["interface"] = True
            surfaces.append(payload)
        # Implicit surfaces follow the ordered graph surfaces so layer
        # interval bookkeeping and 1-based graph surface ids are unchanged.
        surfaces.extend(surface.to_fs(ctx) for surface in self.implicit_surfaces)
        layered = {
            # Bare limits are read in Model/units, the default length.
            "x_limits": value_and_units_to_fs(self.x_limits, self._x_units),
            **(
                {"y_limits": value_and_units_to_fs(self.y_limits, self._y_units)}
                if self.y_limits is not None
                else {}
            ),
            **(
                {"reduced_borehole": {"reduction": self.borehole_reduction}}
                if self.borehole_reduction is not None
                else {}
            ),
            "ordering": self.ordering,
            "surfaces": surfaces,
            **(
                {"boreholes": [borehole.to_fs(ctx) for borehole in self.boreholes]}
                if self.boreholes
                else {}
            ),
        }
        # ModelBase has already serialized the extra fields. Only the
        # layered fields added here can still collide with them.
        collisions = sorted(layered.keys() & self.extra.keys())
        if collisions:
            raise ValueError(
                f"LayeredModel extra field(s) collide with typed field(s): {', '.join(collisions)}"
            )
        base_dict.update(layered)
        return base_dict

    def upper_surface(
        self, layer: Optional[Union[str, int, ModelSubdomain]] = None
    ) -> SimpleSurface:
        """Return the upper surface of the model or one layer.

        Args:
            layer: Optional layer selector. May be a layer name, zero-based
                layer index, ``Layer`` object, or subdomain with a matching
                mesh-block id. When omitted, the model's top surface is
                returned according to ``ordering``.

        Returns:
            Matching upper ``SimpleSurface``.

        Raises:
            ValueError: If the model has no surfaces or the selected layer is
                not found.
        """
        if layer is None:
            if not self.surfaces:
                raise ValueError("LayeredModel has no surfaces")
            if self.ordering == "top_down":
                return self.surfaces[0]
            else:
                return self.surfaces[-1]

        if isinstance(layer, int):
            return self._require_layer_surface(self.layers[layer], "upper")
        elif isinstance(layer, str):
            return self._require_layer_surface(self.layers[layer], "upper")
        elif isinstance(layer, Layer):
            return self._require_layer_surface(layer, "upper")
        elif isinstance(layer, ModelSubdomain):
            mesh_block_id = layer.mesh_block_id
            for candidate in self.layers:
                if candidate.mesh_block_id == mesh_block_id:
                    return self._require_layer_surface(candidate, "upper")
        raise ValueError(f"Layer not found: {layer}")

    def lower_surface(
        self, layer: Optional[Union[str, int, ModelSubdomain]] = None
    ) -> SimpleSurface:
        """Return the lower surface of the model or one layer.

        Args:
            layer: Optional layer selector. May be a layer name, zero-based
                layer index, ``Layer`` object, or subdomain with a matching
                mesh-block id. When omitted, the model's bottom surface is
                returned according to ``ordering``.

        Returns:
            Matching lower ``SimpleSurface``.

        Raises:
            ValueError: If the model has no surfaces or the selected layer is
                not found.
        """
        if layer is None:
            if not self.surfaces:
                raise ValueError("LayeredModel has no surfaces")
            if self.ordering == "top_down":
                return self.surfaces[-1]
            else:
                return self.surfaces[0]

        if isinstance(layer, int):
            return self._require_layer_surface(self.layers[layer], "lower")
        elif isinstance(layer, str):
            return self._require_layer_surface(self.layers[layer], "lower")
        elif isinstance(layer, Layer):
            return self._require_layer_surface(layer, "lower")
        elif isinstance(layer, ModelSubdomain):
            mesh_block_id = layer.mesh_block_id
            for candidate in self.layers:
                if candidate.mesh_block_id == mesh_block_id:
                    return self._require_layer_surface(candidate, "lower")
        raise ValueError(f"Layer not found: {layer}")

    @staticmethod
    def _require_layer_surface(
        layer: Layer, bound: Literal["upper", "lower"]
    ) -> SimpleSurface:
        surface = layer.upper if bound == "upper" else layer.lower
        if surface is None:
            raise ValueError(f"Layer '{layer.name}' has no {bound} surface")
        return surface

    def _validate_bounds_for_meshing(self) -> None:
        if len(self.surfaces) < 2:
            raise ValueError("At least two surfaces are required before meshing")

    def _validate_complete(self) -> None:
        self._validate_borehole_reduction()
        if self.borehole_reduction is not None:
            if not self.boreholes:
                raise ValueError('borehole_reduction="tube" requires cased boreholes')
            for borehole in self.boreholes:
                if len(borehole.parts) < 2:
                    raise ValueError(
                        'borehole_reduction="tube" requires resolved casing outside the fluid'
                    )
                if borehole.plugs:
                    raise ValueError(
                        'borehole_reduction="tube" requires continuous fluid columns without plugs'
                    )
        if len(self.surfaces) < 2:
            raise ValueError("LayeredModel requires at least two surfaces")
        if not self.layers:
            raise ValueError("LayeredModel requires at least one layer")
        for layer in self.layers:
            if layer.upper is None or layer.lower is None:
                raise ValueError(
                    f"Layer '{layer.name}' must be bounded by upper and lower surfaces"
                )
