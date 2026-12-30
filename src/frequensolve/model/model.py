"""Model base classes for managing simulation models."""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import xarray as xr

from frequensolve._property_names import PROPERTY_UNITS
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.model.attenuation import AttenuationConfig
from frequensolve.model.implicit_geometry import (
    ImplicitSurface,
    RBFSurface,
    implicit_surface_from_fs,
    split_surface_payloads,
)
from frequensolve.model.material_field import MaterialField, MaterialProperties
from frequensolve.model.parameterization import MeshPropertySpace
from frequensolve.model.property import (
    Property,
    PropertyMap,
    _expression_field_units,
    _write_default_units,
    canonical_property_name,
)
from frequensolve.model.regions import ModelRegion
from frequensolve.model.stiffness import material_properties, pack_stiffness
from frequensolve.units import UnitInputs, _is_unitless, default_units
from frequensolve.util.class_registry import class_registry, register_class
from frequensolve.util.mixins import (
    ExportContext,
    ExtraFieldsMixin,
    merge_extra,
)
from frequensolve.util.named_list import NamedList
from frequensolve.util.physics import model_dimension

__all__ = ["ModelSubdomain", "ModelBase"]


def _saved_property_payload(name: str, value: Any) -> Any:
    """Give a property saved before default units its registered unit.

    Simulations saved before bare numbers used the default-units table wrote
    bare properties in the solver's registered units: ``vp`` km/s, ``rho``
    g/cm^3, anisotropy ``phi`` and ``theta`` radians, ``kappa`` darcy.
    Properties saved since always carry their units.
    """

    from frequensolve.simulation._legacy_units import _reading_legacy_input

    if not _reading_legacy_input() or not isinstance(value, Mapping):
        return value
    try:
        units = PROPERTY_UNITS.get(canonical_property_name(name))
    except Exception:
        units = None
    if units is None or "units" in value:
        return value
    value = copy.deepcopy(dict(value))
    _write_default_units(value, units)
    return value


@dataclass(kw_only=True)
class ModelSubdomain(UnitInputs, ExtraFieldsMixin):
    """Material subdomain associated with one mesh block.

    A field that a property expression takes as the property's value (a
    ``case`` branch, an addend, a scaled operand) is in that property's units:
    a bare field is written in the property's units, else in the default units
    of its dimension, and :func:`~frequensolve.units.check_units` reports it.
    Other bare fields are written as they are.

    Args:
        mesh_block_id: Solver mesh-block identifier. ``-1`` may be used for
            unlabeled subdomains that will be assigned during model export.
        name: Optional user-facing subdomain name.
        physics: Optional physics/material family for this subdomain.
        properties: Mapping of property names to property-like values.
        fields: Mapping of independent named data used by property-expression
            ``field`` nodes.
        grid: Default grid metadata used when coercing subdomain properties.
        units: Default units applied to properties that omit units.
        system: Default coordinate-system name applied to properties that omit
            a system.
        extra: Additional serialized fields preserved on round trip.
        **kwargs: Additional serialized fields preserved on round trip.

    Raises:
        TypeError: If deprecated ``frame`` metadata is provided.
        ValueError: If both ``system`` and ``coordinate_system`` are provided
            with different values.
    """

    mesh_block_id: int = -1
    name: Optional[str] = None
    physics: Optional[str] = None
    properties: MaterialProperties = field(init=False)
    fields: PropertyMap = field(default_factory=PropertyMap)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        mesh_block_id: int,
        name: Optional[str] = None,
        physics: Optional[str] = None,
        properties: Optional[Mapping[str, Any]] = None,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        fields: Optional[Dict[str, Union[float, str, Path, xr.DataArray]]] = None,
        **kwargs: Any,
    ) -> None:
        # Legacy argument naming convention
        if "xarr" in kwargs:
            grid = kwargs.pop("xarr")
        if "frame" in kwargs:
            raise TypeError(
                "ModelSubdomain frame is no longer supported; material coordinates are physical"
            )
        coordinate_system = kwargs.pop("coordinate_system", None)
        if coordinate_system is not None:
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system

        self.mesh_block_id = mesh_block_id
        self.name = name
        self.physics = physics
        self._stiffness_rank = 0
        orientation = kwargs.pop("orientation", None)
        if orientation is not None or (physics or "").lower() in {
            "elastic:anisotropic",
            "elastic:orthorhombic",
        }:
            raw = (properties or {}).get("stiffness")
            if isinstance(raw, Mapping):
                raw = raw.get("value")
            if raw is not None:
                self._stiffness_rank = np.ndim(getattr(raw, "magnitude", raw))
            properties = material_properties(physics, properties, orientation)
        extra = copy.deepcopy(dict(extra or {}))
        serialized_fields = extra.pop("fields", None)
        if fields is not None and serialized_fields is not None:
            raise ValueError("Specify subdomain fields directly or in extra, not both")
        self.fields = PropertyMap(
            fields if fields is not None else serialized_fields or {},
            grid=grid,
            system=system,
            canonicalize_keys=False,
        )
        self.properties = MaterialProperties(
            properties,
            self.fields,
            extra.pop("material_fields", kwargs.pop("material_fields", {})),
            grid=grid,
            units=units,
            system=system,
        )
        if "frame" in extra:
            raise TypeError(
                "ModelSubdomain frame is no longer supported; material coordinates are physical"
            )
        self._init_extra(extra, **kwargs)

    def material_field(self, name: str) -> MaterialField:
        """Retrieve a material input for reuse in expressions or inversion controls."""
        return self.properties.material_field(name)

    def set_property(self, key: str, value: Any) -> None:
        """Set or replace a material property.

        Args:
            key: Property name or alias.
            value: Property-like value accepted by ``PropertyMap``.
        """

        self.properties[key] = value

    def remove_property(self, key: str) -> Property:
        """Remove a material property and return it.

        Args:
            key: Property name or alias.

        Raises:
            KeyError: If the subdomain has no such property.
        """

        if key not in self.properties:
            raise KeyError(
                f"Subdomain {self.name!r} has no property {key!r}; it has "
                f"{sorted(self.properties)}"
            )
        removed = self.properties[key]
        del self.properties[key]
        return removed

    def set_field(self, key: str, value: Union[float, xr.DataArray]) -> None:
        """Set or replace named data used by property expressions.

        Args:
            key: Independent field name referenced by a ``field`` expression node.
            value: Property-like scalar, array, or file value.
        """

        self.fields[key] = value

    def __getitem__(self, key: str) -> Any:
        """Return the materialized value for one subdomain property.

        Args:
            key: Property name or alias.

        Returns:
            The value returned by the underlying :class:`Property`.
        """

        return self.properties[key].get()

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        units = _expression_field_units(self.properties)
        for name, prop in self.fields.items():
            if name not in units:
                continue
            field_units, assumed = units[name]
            if not assumed or prop.units is not None:
                continue
            if prop.expression is None and _is_unitless(prop.darr):
                yield f"fields[{name!r}]", field_units, prop.darr

    def _fields_to_fs(self, ctx: ExportContext, **factories: Any) -> Dict[str, Any]:
        """Serialize the fields, giving bare property-valued fields units."""

        payload = self.fields.to_fs(
            ctx=ctx, preserve_inline_coordinates=True, **factories
        )
        for item in payload.values():
            # Sauce accepts "1" for a dimensionless independent field.
            if isinstance(item, dict) and item.get("units") == "dimensionless":
                item["units"] = "1"
        for name, (units, _) in _expression_field_units(self.properties).items():
            item = payload.get(name)
            if isinstance(item, dict) and "units" not in item:
                _write_default_units(item, units)
        return payload

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        """Serialize the subdomain for solver input.

        Args:
            ctx: Optional export context used for project-relative paths and
                property storage.

        Returns:
            Payload containing the mesh-block id, optional name/physics, and
            serialized property mapping.
        """

        ctx = ctx or ExportContext()

        if isinstance(self.properties, MaterialProperties):
            self.properties.validate_bindings(self.name or str(self.mesh_block_id))

        def property_file(key: str, prop: Property) -> Path:
            if ctx.path is None:
                raise RuntimeError("Property file export requires an output path")
            return ctx.path / f"layer_{self.mesh_block_id}_{key}.bin"

        def property_dataset(key: str, prop: Property) -> str:
            return f"inputs/model/subdomains/{self.mesh_block_id}/properties/{key}"

        def field_file(key: str, prop: Property) -> Path:
            if ctx.path is None:
                raise RuntimeError("Field file export requires an output path")
            return ctx.path / f"layer_{self.mesh_block_id}_field_{key}.bin"

        def field_dataset(key: str, prop: Property) -> str:
            return f"inputs/model/subdomains/{self.mesh_block_id}/fields/{key}"

        payload: Dict[str, Any] = {
            "mesh_block_id": self.mesh_block_id,
            "name": self.name,
            **({"physics": self.physics} if self.physics is not None else {}),
            "properties": self.properties.to_fs(
                ctx=ctx,
                file_factory=property_file if ctx.path is not None else None,
                dataset_factory=property_dataset,
            ),
            **(
                {
                    "fields": self._fields_to_fs(
                        ctx,
                        file_factory=field_file if ctx.path is not None else None,
                        dataset_factory=field_dataset,
                    )
                }
                if self.fields
                else {}
            ),
        }
        if self._stiffness_rank:
            pack_stiffness(
                payload["properties"], self._stiffness_rank, self.physics or ""
            )
        if isinstance(self.properties, MaterialProperties) and self.properties.bindings:
            payload["material_fields"] = copy.deepcopy(self.properties.bindings)
        return merge_extra(payload, self.extra, "Subdomain")

    @classmethod
    def from_fs(cls, data: Dict) -> "ModelSubdomain":
        """Deserialize a model subdomain payload.

        Args:
            data: Serialized subdomain mapping from a model payload.

        Returns:
            A ``ModelSubdomain`` with normalized properties and preserved extra
            fields.
        """

        data = copy.deepcopy(data)
        props = {}
        fields = data.pop("fields", {})
        grid = None
        for prop, value in data.pop("properties").items():
            if isinstance(value, dict) and "file" in value and "grid" in value:
                try:
                    grid = CartesianGrid.from_fs(value["grid"]).as_xarray()
                except Exception:
                    grid = None
            if prop == "stiffness":
                props[prop] = (
                    value
                    if isinstance(value, dict)
                    else {"value": value, "units": "GPa"}
                )
            else:
                props[prop] = _saved_property_payload(prop, value)

        data.pop("frame", None)
        return cls(
            mesh_block_id=data.pop("mesh_block_id"),
            name=data.pop("name", None),
            physics=data.pop("physics", None),
            properties=props,
            fields=fields,
            extra=data,
            grid=grid,
        )

    def like(self, grid: xr.DataArray, **kwargs: Any) -> None:
        """Interpolate all compatible properties onto another grid in place.

        Args:
            grid: Target xarray grid whose dimensions and coordinates define
                the new property layout.
            **kwargs: Legacy keyword aliases. ``grid=...`` is accepted for
                older call sites.

        Raises:
            ValueError: If any property dimensions are incompatible with
                ``grid``.
        """

        # Legacy argument naming convention
        if "grid" in kwargs:
            grid = kwargs.pop("grid")

        for collection_name, collection in (
            ("Property", self.properties),
            ("Field", self.fields),
        ):
            for key, prop in collection.items():
                if prop.data.dims == grid.dims:
                    collection[key]._like(grid)
                else:
                    raise ValueError(
                        f"{collection_name} {key} does not match dimensions of grid"
                    )


@register_class
@dataclass(kw_only=True)
class ModelBase(UnitInputs, ExtraFieldsMixin):
    """Base class for serializable simulation models.

    Args:
        name: Model name used in project paths and serialized payloads.
        dimension: Model dimension. ``0`` is allowed for an uninitialized base
            model; concrete models normalize to 2D or 3D.
        attenuation_model: Optional model-wide attenuation model name.
        reference_frequency: Optional positive attenuation reference frequency.
            Bare values are interpreted as hertz; Pint quantities and
            unit-bearing mappings may use compatible frequency units.
        subdomains: Material subdomains belonging to this model.
        property_spaces: Named :class:`MeshPropertySpace` declarations (or
            their mappings) referenced by ``MeshControl`` parameterizations.
            Serialized as ``Model/property_spaces``.
        implicit_surfaces: Named implicit-geometry surfaces
            (:class:`RBFSurface`, :class:`ImplicitSurface` or their payloads)
            serialized into ``Model/surfaces`` after any graph surfaces.
        regions: Named Boolean volumes assigned to material blocks.
        extra: Additional serialized fields preserved on round trip.

    Notes:
        Concrete model types are registered in ``class_registry`` and are
        dispatched by ``from_fs`` when the payload ``_type`` names a subclass.
    """

    _unit_inputs = {"reference_frequency": "frequency"}

    name: str = "model"
    dimension: Union[Literal[0], int, float, str] = 0  # 0 is used as an invalid value.
    attenuation_model: Optional[str] = None
    reference_frequency: Optional[Any] = None
    subdomains: NamedList = field(default_factory=NamedList)
    property_spaces: Dict[str, MeshPropertySpace] = field(default_factory=dict)
    implicit_surfaces: NamedList = field(default_factory=NamedList)
    regions: NamedList = field(default_factory=NamedList)
    extra: Dict[str, Any] = field(default_factory=dict)
    _attenuation_extra: Dict[str, Any] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if self.dimension != 0:
            self.dimension = model_dimension(self.dimension)
        attenuation = self._attenuation_config()
        if attenuation is not None:
            self.attenuation_model = attenuation.model
            self.reference_frequency = attenuation.reference_frequency
        self.property_spaces = MeshPropertySpace.mapping_from_fs(self.property_spaces)
        surfaces = list(self.implicit_surfaces or [])
        self.implicit_surfaces = NamedList()
        for surface in surfaces:
            self.add_surface(surface)

        regions = list(self.regions)
        self.regions = NamedList()
        for region in regions:
            self.add_region(region)

    def add_region(self, region: Union[ModelRegion, Mapping[str, Any]]) -> ModelRegion:
        """Register a named material volume for geometry-based meshing."""
        if isinstance(region, Mapping):
            region = ModelRegion.from_fs(region)
        if not isinstance(region, ModelRegion):
            raise TypeError("add_region requires a ModelRegion")
        if any(item.name.casefold() == region.name.casefold() for item in self.regions):
            raise ValueError(f"Region name '{region.name}' is already used")
        self.regions.append(region)
        return region

    def add_surface(
        self,
        surface: Union[RBFSurface, ImplicitSurface, Mapping[str, Any]],
    ) -> Union[RBFSurface, ImplicitSurface]:
        """Register a named implicit-geometry surface on the model.

        Args:
            surface: :class:`RBFSurface`, :class:`ImplicitSurface`, or a
                serialized implicit surface payload.

        Returns:
            The registered surface object.

        Raises:
            TypeError: If ``surface`` is not an implicit surface.
            ValueError: If another surface already uses the same name.
        """

        if isinstance(surface, Mapping):
            surface = implicit_surface_from_fs(surface)
        if not isinstance(surface, (RBFSurface, ImplicitSurface)):
            raise TypeError("add_surface requires an implicit surface")
        if surface.name in self._reserved_surface_names():
            raise ValueError(f"Surface name '{surface.name}' is already used")
        self.implicit_surfaces.append(surface)
        return surface

    # Compatibility with the original implicit-surface registration API.
    add_implicit_surface = add_surface

    def _reserved_surface_names(self) -> set:
        return {surface.name for surface in self.implicit_surfaces}

    def _property_spaces_to_fs(self) -> Dict[str, Dict[str, Any]]:
        return {name: space.to_fs() for name, space in self.property_spaces.items()}

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        """Serialize the model and its material subdomains.

        Args:
            ctx: Optional export context passed to subdomain/property export.

        Returns:
            Solver model payload with model type, name, dimension, and
            serialized subdomains. Unlabeled subdomains receive unique positive
            mesh-block identifiers during export.

        Raises:
            ValueError: If two explicit subdomains use the same mesh-block id.
        """

        assert self.dimension in [0, 2, 3], "Dimension must be 0, 2, or 3"

        # Label any unlabeled subdomains
        labels = {}
        for i, subdomain in enumerate(self.subdomains):
            id = subdomain.mesh_block_id
            if id >= 0:
                if id in labels:
                    raise ValueError(
                        f"Mesh block ids must be unique: {id} is was repeated"
                    )
            labels[id] = i

        j = 1
        for i, subdomain in enumerate(self.subdomains):
            if subdomain.mesh_block_id == -1:
                while j in labels:
                    j += 1
                labels[j] = i
                subdomain.mesh_block_id = j

        ctx = ctx or ExportContext()
        attenuation = self._attenuation_config()
        extra = dict(self.extra)
        surfaces = list(extra.pop("surfaces", None) or [])
        surfaces.extend(surface.to_fs(ctx) for surface in self.implicit_surfaces)
        payload = {
            "_type": self.__class__.__name__,
            "name": self.name,
            "dimension": self.dimension,
            **(
                {"attenuation": attenuation.to_fs(ctx)}
                if attenuation is not None
                else {}
            ),
            **(
                {"property_spaces": self._property_spaces_to_fs()}
                if self.property_spaces
                else {}
            ),
            "subdomains": [subdomain.to_fs(ctx) for subdomain in self.subdomains],
            **({"surfaces": surfaces} if surfaces else {}),
            **({"regions": [r.to_fs() for r in self.regions]} if self.regions else {}),
        }
        # Sauce reads implicit-surface and blend lengths without their own
        # units in Model/units; a loaded payload keeps the units it was saved in.
        payload["units"] = extra.pop("units", None) or default_units("length")
        return merge_extra(payload, extra, "Model")

    @classmethod
    def from_fs(cls, data: Dict) -> "ModelBase":
        """Deserialize a model payload.

        Args:
            data: Serialized model mapping.

        Returns:
            A ``ModelBase`` instance or a registered concrete model subclass
            named by the payload ``_type`` field.

        Raises:
            ValueError: If the payload names an unknown model class.
        """

        data = copy.deepcopy(data)
        data.pop("schema", None)
        class_name = data.pop("_type", cls.__name__)
        if class_name == cls.__name__:
            subdomains = data.pop("subdomains", [])
            attenuation_payload = data.pop("attenuation", None)
            attenuation = (
                AttenuationConfig.from_fs(attenuation_payload)
                if attenuation_payload is not None
                else None
            )
            implicit_payloads, graph_payloads = split_surface_payloads(
                data.pop("surfaces", None)
            )
            if graph_payloads:
                data["surfaces"] = graph_payloads
            model = cls(
                name=data.pop("name", "model"),
                dimension=data.pop("dimension", 0),
                attenuation_model=attenuation.model if attenuation else None,
                reference_frequency=(
                    attenuation.reference_frequency if attenuation else None
                ),
                subdomains=NamedList(
                    [ModelSubdomain.from_fs(item) for item in subdomains]
                ),
                property_spaces=data.pop("property_spaces", None) or {},
                regions=data.pop("regions", []),
                implicit_surfaces=NamedList(
                    [implicit_surface_from_fs(item) for item in implicit_payloads]
                ),
            )
            if attenuation is not None:
                model._attenuation_extra = attenuation.fs_extra()
            model.extra = data
            return model
        if class_name in class_registry:
            model_class = class_registry[class_name]
            return model_class.from_fs(data)
        raise ValueError(f"Unknown model class: {class_name}")

    def _next_available_mesh_block_id(self) -> int:
        used = {item.mesh_block_id for item in (*self.subdomains, *self.regions)}
        return next(value for value in range(1, len(used) + 2) if value not in used)

    def add_subdomain(self, subdomain: ModelSubdomain) -> None:
        """Add a material subdomain to the model.

        Args:
            subdomain: Subdomain to append. If it has no name, a stable
                ``unlabeled_N`` name is assigned before insertion.
        """
        if subdomain.name is None:
            subdomain.name = f"unlabeled_{len(self.subdomains)}"
        self.subdomains.append(subdomain)

    def remove_property(self, key: str) -> List[str]:
        """Remove a material property from every subdomain that defines it.

        For one subdomain use ``model.layers[name].remove_property(key)``.

        Args:
            key: Property name or alias.

        Returns:
            Names of the subdomains the property was removed from.

        Raises:
            KeyError: If no subdomain defines the property.
        """

        holders = [item for item in self.subdomains if key in item.properties]
        if not holders:
            raise KeyError(f"No subdomain of the model has property {key!r}")
        for subdomain in holders:
            subdomain.remove_property(key)
        return [str(subdomain.name) for subdomain in holders]

    def __iadd__(
        self, other: Union[ModelSubdomain, RBFSurface, ImplicitSurface, ModelRegion]
    ) -> "ModelBase":
        if isinstance(other, ModelRegion):
            self.add_region(other)
        elif isinstance(other, (RBFSurface, ImplicitSurface)):
            self.add_surface(other)
        else:
            self.add_subdomain(other)
        return self

    @property
    def attenuation(self) -> Optional[AttenuationConfig]:
        """Return a snapshot of the model-wide attenuation law and fit settings."""
        return self._attenuation_config()

    @attenuation.setter
    def attenuation(self, value: Optional[AttenuationConfig]) -> None:
        """Assign a complete attenuation law without editing solver-facing extras."""
        if value is None:
            self.attenuation_model = None
            self.reference_frequency = None
            self._attenuation_extra = {}
            return
        if not isinstance(value, AttenuationConfig):
            raise TypeError("attenuation must be an AttenuationConfig or None")
        value.validate()
        self.attenuation_model = value.model
        self.reference_frequency = copy.deepcopy(value.reference_frequency)
        self._attenuation_extra = copy.deepcopy(value.fs_extra())

    def _attenuation_config(self) -> Optional[AttenuationConfig]:
        if self.attenuation_model is None and self.reference_frequency is None:
            return None
        return AttenuationConfig(
            model=self.attenuation_model or "kjartansson",
            reference_frequency=self.reference_frequency,
            extra=self._attenuation_extra,
        )
