"""Shared Earth models and geographic windows for seismic and Maxwell jobs."""

from __future__ import annotations

import copy
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from frequensolve._property_names import property_default_units
from frequensolve.geometry.frame import CoordinateSystem
from frequensolve.model._prem import (
    gravity_profile,
    prem_gravity,
    prem_layers,
    prem_water,
)
from frequensolve.model.attenuation import AttenuationConfig
from frequensolve.model.blend import BlendProperty
from frequensolve.model.implicit_geometry import ImplicitSurface, RBFSurface
from frequensolve.model.model import ModelBase, ModelSubdomain
from frequensolve.model.property import Property, canonical_property_name, coord, var
from frequensolve.model.stiffness import Orientation
from frequensolve.model.topography import Topography, _values
from frequensolve.units import Q_, _with_units, is_quantity
from frequensolve.util.arrays import DataArray
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext
from frequensolve.util.named_list import NamedList

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from frequensolve.mesh.mesh_generators import EarthMeshGenerator

__all__ = ["EarthModel"]

_Relief = Topography | xr.DataArray | Literal["earth_relief"] | None


def _length(value: Any) -> float:
    array = _values(value, "km")
    if array.ndim:
        raise ValueError("Expected a scalar length")
    return float(array)


def _relief(grid: Any) -> Topography | None:
    if isinstance(grid, str):
        if grid == "earth_relief":
            return Topography.earth_relief()
        raise ValueError(
            f"Unknown topography {grid!r}. Use 'earth_relief' for bundled relief."
        )
    if isinstance(grid, xr.DataArray):
        return Topography.from_dataarray(grid)
    if grid is None or isinstance(grid, Topography):
        return grid
    raise TypeError(
        "Pass 'earth_relief', a Topography or a latitude/longitude DataArray"
    )


def _earth_option(value: Any, standard: float, units: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        return standard if value else 0.0
    number = _values(value, units)
    if number.ndim:
        raise ValueError(f"Expected a scalar in {units}")
    return float(number)


def _unit_vectors(latitude: Any, longitude: Any) -> NDArray[np.float64]:
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _inclusion_values(
    host: ModelSubdomain, key: str, value: Any
) -> tuple[Property, str, float]:
    """Convert scalar overrides to the host property's units."""
    if key not in host.properties:
        raise ValueError(f"Layer {host.name!r} has no {key!r} property")
    old = host.properties[key]
    units = old.units or property_default_units(key) or "1"
    new = Property.from_value(value)
    if not new.is_constant or not (old.is_constant or old.expression is not None):
        raise ValueError("Use scalar overrides on constant or expression properties")
    if (
        old.scale != 1
        or old.dispersion is not None
        or new.scale != 1
        or new.dispersion is not None
    ):
        raise ValueError("Inclusions require unscaled, nondispersive properties")
    replacement = Q_(new.get(), new.units or property_default_units(key) or units).to(
        units
    )
    return old, units, float(replacement.magnitude)


_ELECTRICAL = ("conductivity", "resistivity")
_SEAWATER = Q_(3.2, "S/m")
_SEAFLOOR_WIDTH_KM = 0.1
_GEOGRAPHIC_UNITS = {"longitude": "degree", "latitude": "degree", "depth": "km"}


def _electrical_property(key: str, value: Any) -> Property:
    """Normalize a scalar or geographic grid once, including units for blend branches."""
    if key not in _ELECTRICAL:
        raise ValueError(f"Unknown electrical property {key!r}")
    if isinstance(value, Property):
        if value.darr is None or isinstance(value, BlendProperty):
            raise TypeError(f"Earth {key} requires a scalar or a DataArray")
        value = value.darr.assign_attrs(units=value.units, system=value.system)
    units = property_default_units(key)
    if isinstance(value, xr.DataArray) and value.ndim == 0:
        value = Q_(value.item(), value.attrs.get("units") or units)
    if isinstance(value, xr.DataArray):
        values = _values(Q_(value.values, value.attrs.get("units") or units), units)
        data = value.copy(data=values)
        data.attrs["units"] = units
        data.attrs.setdefault("interpolation", "linear")
        for dim in data.dims:
            if dim not in _GEOGRAPHIC_UNITS or dim not in data.coords:
                raise ValueError(
                    f"Earth {key} needs explicit longitude, latitude or depth coordinates"
                )
            axis_units = _GEOGRAPHIC_UNITS[dim]
            data[dim].attrs.setdefault("units", axis_units)
            Q_(1, data[dim].attrs["units"]).to(axis_units)
        system = (
            data.attrs.get("system") or data.attrs.get("coordinate_system") or "geo"
        )
        prop = Property(data, system=system)
    elif is_quantity(value) or isinstance(value, (int, float, np.number)):
        values = _values(value, units)
        if values.ndim:
            raise TypeError(f"Use a DataArray for gridded {key}")
        prop = Property(float(values), units=units)
    else:
        raise TypeError(f"Earth {key} requires a scalar or a DataArray")
    if not np.all(values > 0):
        raise ValueError(f"Earth {key} must be positive")
    return prop


class _ElectricalProperties:
    """Shared scalar and gridded property syntax on an Earth and its layers."""

    _electrical: MutableMapping[str, Property]

    def _set_electrical(self, key: str, value: Any) -> None:
        if value is None:
            self._electrical.pop(key, None)
            return
        if any(k in self._electrical for k in _ELECTRICAL if k != key):
            raise ValueError("Choose either conductivity or resistivity")
        self._electrical[key] = _electrical_property(key, value)

    def _get_electrical(self, key: str) -> Any:
        prop = self._electrical.get(key)
        if prop is None:
            return None
        if prop.is_constant:
            return Q_(prop.get(), prop.units)
        if isinstance(prop, BlendProperty) or prop.data is None:
            return prop
        return prop.data

    @property
    def conductivity(self) -> Any:
        """Conductivity in S/m, as a quantity or a geographic DataArray."""
        return self._get_electrical("conductivity")

    @conductivity.setter
    def conductivity(self, value: Any) -> None:
        self._set_electrical("conductivity", value)

    @property
    def resistivity(self) -> Any:
        """Resistivity in ohm metres, as a quantity or a geographic DataArray."""
        return self._get_electrical("resistivity")

    @resistivity.setter
    def resistivity(self, value: Any) -> None:
        self._set_electrical("resistivity", value)

    def _electrical_payload(self) -> dict[str, Any]:
        return {
            k: v.to_fs(preserve_inline_coordinates=True)
            for k, v in self._electrical.items()
        }


@dataclass(frozen=True)
class _ElectricalInclusion:
    """One level set clipped to its host layer, independent of background sampling."""

    surface: str
    width: float
    value: float


class _EarthLayer(_ElectricalProperties, ModelSubdomain):
    """Keep layer overrides separate from the seismic material descriptor."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._electrical_inclusion: _ElectricalInclusion | None = None
        self._electrical = {}
        if self.physics and self.physics.startswith("em"):
            self._electrical = self.properties
        else:
            for key in _ELECTRICAL:
                if key in self.properties:
                    self._set_electrical(key, self.properties.pop(key))

    def electrical_value(
        self, key: str, background: Property | None = None
    ) -> Property:
        """Express a scalar layer override in the Earth's electrical units."""
        if key in self._electrical:
            return self._electrical[key]
        if self._electrical:
            other, prop = next(iter(self._electrical.items()))
            # Inverting a grid before interpolation would change the material.
            if not prop.is_constant or self._electrical_inclusion is not None:
                raise ValueError(
                    f"Use {key} for layer {self.name!r} and its inclusions"
                )
            return _electrical_property(key, 1 / self._get_electrical(other))
        if background is None:
            raise ValueError(
                f"Set {key} for layer {self.name!r} or supply an Earth default"
            )
        return background


class _OceanSheet(_EarthLayer):
    """An acoustic layer carried on the seabed, without a volume block."""

    def __init__(self, properties: Mapping[str, Any], modes: int = 4):
        super().__init__(
            mesh_block_id=-1,
            name="ocean",
            physics="acoustic",
            properties=dict(properties),
        )
        self.modes = modes

    def reduced_water(self, surface: str) -> dict[str, Any]:
        if type(self.modes) is not int or not 1 <= self.modes <= 16:
            raise ValueError("Ocean sheet modes must be an integer from 1 to 16")
        if set(self.properties) != {"vp", "rho"} or not all(
            prop.is_constant for prop in self.properties.values()
        ):
            raise ValueError("A reduced ocean requires constant Vp and density")
        props = self.properties.to_fs()
        rho = float(_values(props["rho"], "kg/m^3"))
        vp = float(_values(props["vp"], "m/s"))
        if min(rho, vp) <= 0:
            raise ValueError("Ocean Vp and density must be positive")
        return dict(
            surface=surface,
            support="surface",
            profile="modes",
            modes=self.modes,
            dry="constrain",
            fluid_density=rho,
            fluid_bulk_modulus=rho * vp**2,
        )


class _SeaSurface(Topography):
    """Clip interpolated terrain at sea level, including within a coastal cell."""

    def __init__(self, terrain: Topography, sea_level_m: float):
        self.terrain = terrain
        self.sea_level_m = sea_level_m
        super().__init__(
            latitude=terrain.latitude,
            longitude=terrain.longitude,
            elevation=np.maximum(terrain.elevation, sea_level_m),
        )

    def __call__(self, *, latitude: Any, longitude: Any) -> Any:
        height = self.terrain(latitude=latitude, longitude=longitude)
        return Q_(np.maximum(height.m_as("m"), self.sea_level_m), "m")


@register_class
class EarthModel(_ElectricalProperties, ModelBase):
    """A 3D globe, shell or geographic window, built from the top down.

    Use ``EarthModel.prem()`` for a populated model. For a custom model call
    ``add_layer`` with successive bottom depths. Stopping above the centre
    gives a shell. Lengths are in km and angles in degrees unless supplied
    as Pint quantities. Depth increases inward from the reference surface.
    Elevations in a ``Topography`` grid are positive outward.

    Args:
        name: Model name in saved simulations.
        conductivity: Electrical background in S/m. Pass a scalar, a quantity,
            or a DataArray on depth, latitude and/or longitude.
        resistivity: Alternative electrical background in ohm metres.
        radius: Volume-equivalent reference radius in km.
        ellipticity: Enable WGS84 flattening with True, or give a fraction.
            Concentric interfaces share the same flattening.
        rotation: Enable the Coriolis force with True, or supply the signed
            angular speed about +z. Bare speeds are radians per second.
        gravity: Use "cowling" for a fixed hydrostatic background. A custom
            model requires constant density per layer. The deepest density
            continues to the centre for a shell.
        latitude: Regional (south, north) bounds strictly between the poles.
        longitude: Regional (west, east) bounds going eastward. For example,
            (170, -170) spans 20 degrees. Omit both bounds for the globe.
        topography: "earth_relief" for the bundled one-degree grid, a
            custom Topography, an elevation DataArray, or None
            for a level surface.
    """

    dimension: int

    def __init__(
        self,
        *,
        name: str = "earth",
        radius: Any = 6371,
        ellipticity: bool | float = False,
        rotation: Any = False,
        gravity: str | None = None,
        latitude: Any = None,
        longitude: Any = None,
        topography: _Relief = None,
        conductivity: Any = None,
        resistivity: Any = None,
    ) -> None:
        super().__init__(name=name, dimension=3)
        self.radius = _length(radius)
        self.flattening = _earth_option(ellipticity, 1 / 298.257223563, "dimensionless")
        if not 0 <= self.flattening < 1:
            raise ValueError("Ellipticity must be a flattening in [0, 1)")
        self.rotation = _earth_option(rotation, 7.292115e-5, "rad/s")
        if gravity not in (None, "cowling"):
            raise ValueError("Use gravity='cowling' or omit gravity")
        self.gravity = gravity
        self._gravity_profile: dict[str, list[float]] | None = None
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        self.regional = latitude is not None or longitude is not None
        self.latitude = (-90.0, 90.0)
        self.longitude = (-180.0, 180.0)
        if self.regional:
            if latitude is None or longitude is None:
                raise ValueError("Specify both latitude and longitude bounds")
            lat, lon = _values(latitude, "degree"), _values(longitude, "degree")
            if lat.shape != (2,) or not -90 < lat[0] < lat[1] < 90:
                raise ValueError("Regional latitude needs -90 < south < north < 90")
            if lon.shape != (2,) or not 0 < abs(lon[1] - lon[0]) < 360:
                raise ValueError(
                    "Regional longitude needs distinct bounds less than 360° apart"
                )
            self.latitude = (float(lat[0]), float(lat[1]))
            self.longitude = (
                float(lon[0]),
                float(lon[1] + (360 if lon[1] < lon[0] else 0)),
            )
        self._topography = _relief(topography)
        self._bottoms: list[float] = []
        self._interfaces: list[Topography | None] = []
        self.inclusions: list[dict[str, Any]] = []
        self._electrical = {}
        self.conductivity = conductivity
        self.resistivity = resistivity
        self._ocean: dict[str, float] | None = None
        self._sheet: _OceanSheet | None = None
        self._ocean_floor: Topography | None = None
        self._atmosphere: float | None = None

    @classmethod
    def prem(
        cls,
        *,
        name: str = "earth",
        latitude: Any = None,
        longitude: Any = None,
        max_depth: Any = None,
        topography: _Relief = None,
        ocean: bool = False,
        conductivity: Any = None,
        resistivity: Any = None,
        anisotropy: bool = False,
        attenuation: bool = False,
        ellipticity: bool | float = False,
        rotation: Any = False,
        gravity: str | None = None,
    ) -> EarthModel:
        """Build PREM at a 1 Hz reference frequency (Dziewonski & Anderson, Table I).

        Enable ``anisotropy`` for radial TI at 24.4–220 km, ``attenuation``
        for Kjartansson Q, or both. Vp and Vs are vertical speeds in TI.
        Earth flattening and rotation default off. Use True for WGS84
        values, or give flattening and angular speed (bare rad/s).
        Gravity "cowling" fixes the background field of the full profile.
        The outer core is acoustic. By default
        upper crust replaces the 3 km ocean up to the relief surface. Use
        ``ocean=True`` for the original uniform ocean on a level globe.
        With relief, water fills negative elevations up to sea level. MT
        samples electrical properties and implicit seismic jobs use a radial
        acoustic sheet on the solid surface. Neither adds ocean mesh roots.
        The water defaults to 3.2 S/m. Edit it via ``layers["ocean"]``.
        Supply ``max_depth`` for a shell or a regional window. Set
        ``conductivity`` or ``resistivity`` to a scalar or a geographic
        DataArray. Its coordinates sample material within the existing layers.
        Register ``earth.geographic()`` on simulations using geographic grids.
        """
        model = cls(
            name=name,
            latitude=latitude,
            longitude=longitude,
            topography=topography,
            conductivity=conductivity,
            resistivity=resistivity,
            ellipticity=ellipticity,
            rotation=rotation,
            gravity=gravity,
        )
        limit = model.radius if max_depth is None else _length(max_depth)
        if not 0 < limit <= model.radius or (model.regional and limit == model.radius):
            raise ValueError(
                "Use a positive max_depth up to 6371 km, strictly less for a region"
            )
        sheet = ocean and model.topography is not None
        model.attenuation = AttenuationConfig(
            "kjartansson" if attenuation else "none", f_ref=Q_(1, "Hz")
        )
        if gravity:
            model._gravity_profile = prem_gravity(ocean)
        for layer in prem_layers(
            limit,
            ocean and not sheet,
            anisotropy=anisotropy,
            attenuation=attenuation,
            flattening=model.flattening,
        ):
            model.add_layer(**layer)
        if ocean:
            if sheet:
                model._sheet = _OceanSheet(prem_water())
            layer = model.layers["ocean"]
            if resistivity is not None:
                layer.resistivity = 1 / _SEAWATER
            else:
                layer.conductivity = _SEAWATER
        return model

    @property
    def topography(self) -> Topography | None:
        """Surface relief. Assign 'earth_relief', a grid or a DataArray. None resets it."""
        return self._topography

    @topography.setter
    def topography(self, value: _Relief) -> None:
        if self._sheet is not None and value is None:
            raise ValueError("A reduced ocean requires seafloor topography")
        self._topography = _relief(value)

    @property
    def layers(self) -> NamedList:
        """Physical layers in depth order. Only volume layers appear in subdomains."""
        if self._sheet is not None:
            return NamedList([self._sheet, *self.subdomains])
        return self.subdomains

    @property
    def has_reduced_water(self) -> bool:
        """Whether the ocean is represented by pressure modes at the seabed."""
        return self._sheet is not None

    @property
    def max_depth(self) -> float:
        """Nominal depth of the last interface in km."""
        return self._bottoms[-1] if self._bottoms else 0.0

    @property
    def physics(self) -> str:
        """Simulation physics required by the authored layers."""
        kinds = {layer.physics.split(":")[0] for layer in self.subdomains}
        if not kinds:
            raise ValueError("Add a layer first")
        return kinds.pop() if len(kinds) == 1 else "coupled"

    def add_ocean(
        self,
        *,
        sea_level: Any = 0,
        conductivity: Any = 3.2,
        width: Any = _SEAFLOOR_WIDTH_KM,
    ) -> None:
        """Fill bathymetry electrically up to sea level, retaining the seismic surface.

        Sea level is positive upward. Bare lengths are km and conductivity
        is S/m. The transition extends from the seafloor upward by width.
        The electrical view follows the higher of interpolated land and sea.
        Use prem(ocean=True, topography=...) to include seismic water too.
        """
        if self._sheet is not None:
            raise ValueError(
                'Ocean already present. Edit earth.layers["ocean"] instead.'
            )
        if self.topography is None or not any(
            "conductivity" in source._electrical for source in (self, *self.layers)
        ):
            raise ValueError("An electrical ocean needs bathymetry and conductivity")
        sigma = float(_values(conductivity, "S/m"))
        w = _length(width)
        if sigma <= 0 or w <= 0:
            raise ValueError("Ocean conductivity and width must be positive")
        self._ocean = dict(sea_level=_length(sea_level), conductivity=sigma, width=w)

    def add_atmosphere(self, *, height: Any) -> None:
        """Enclose the electrical model in vacuum to a height above the datum.

        Height is in km unless unit-bearing. The inner boundary follows the
        land or sea surface. The geographic frame stays fixed to the datum.
        """
        value = _length(height)
        if value <= 0 or not any(source._electrical for source in (self, *self.layers)):
            raise ValueError(
                "Specify a positive height and set conductivity or resistivity first"
            )
        self._atmosphere = value

    def for_physics(self, physics: str) -> EarthModel:
        """Select the material view a simulation will export, without modifying this model."""
        from frequensolve.util.physics import canonical_physics

        if canonical_physics(physics) != "em":
            return self
        if not self.layers:
            raise ValueError(
                "Define the depth of the Earth model with add_layer or prem"
            )
        if self.physics == "em":
            return self
        keys = set(self._electrical) or {
            key for layer in self.subdomains for key in layer._electrical
        }
        if not keys:
            raise ValueError(
                "Set conductivity or resistivity before exporting an EM Earth"
            )
        if len(keys) > 1:
            raise ValueError(
                "Choose either conductivity or resistivity across the Earth"
            )
        key = keys.pop()
        background = self._electrical.get(key)
        model = EarthModel(
            name=self.name,
            radius=self.radius,
            ellipticity=self.flattening,
            latitude=self.latitude if self.regional else None,
            longitude=self.longitude if self.regional else None,
            topography=self.topography,
        )
        model.implicit_surfaces = copy.deepcopy(self.implicit_surfaces)
        ocean = self._ocean
        water = None
        if self._sheet is not None:
            ocean = dict(sea_level=0.0, width=_SEAFLOOR_WIDTH_KM)
            water = self._sheet.electrical_value(key)
        elif ocean is not None:
            sigma = Q_(ocean["conductivity"], "S/m")
            water = sigma if key == "conductivity" else 1 / sigma
        if ocean is not None:
            grid = self.topography
            if grid is None:
                raise ValueError("An electrical ocean needs topography")
            model.topography = _SeaSurface(grid, 1000 * ocean["sea_level"])
            model._ocean_floor = grid
            model._ocean = ocean.copy()
            if "earth_seafloor" in model._reserved_surface_names():
                raise ValueError("Reserved electrical ocean surface 'earth_seafloor'")
        if self._atmosphere is not None:
            ground = model.topography
            model.topography = Topography(
                latitude=[-90, 90],
                longitude=[-180, 180],
                elevation=1000 * self._atmosphere,
            )
            model.add_layer(
                name="atmosphere",
                bottom=0,
                physics="em:vacuum",
                properties={},
                topography=ground,
            )
        wet_depth = None
        if ocean is not None and self.topography is not None:
            deepest = -float(self.topography.elevation.min()) / 1000
            if deepest > -ocean["sea_level"]:
                wet_depth = deepest
        units = property_default_units(key)
        # Only authored interfaces define mesh blocks. Resolve the background,
        # layer override and local inclusion in that order within each block.
        for index, (layer, bottom, interface) in enumerate(
            zip(self.subdomains, self._bottoms, self._interfaces)
        ):
            top = model.max_depth
            value = layer.electrical_value(key, background)
            if (
                ocean is not None
                and wet_depth is not None
                and (index == 0 or top < wet_depth)
            ):
                value = BlendProperty(
                    "earth_seafloor",
                    upper_surface=f"earth_interface_{int(self._atmosphere is not None)}",
                    width=Q_(ocean["width"], "km"),
                    inside=value,
                    outside=water,
                    units=units,
                )
            inclusion = layer._electrical_inclusion
            if inclusion is not None:
                if isinstance(value, BlendProperty):
                    raise ValueError(
                        "A layer cannot contain both seafloor and RBF conductivity blends"
                    )
                value = BlendProperty(
                    inclusion.surface,
                    width=Q_(inclusion.width, "km"),
                    inside=inclusion.value,
                    outside=value,
                    units=units,
                )
            model.add_layer(
                name=layer.name,
                bottom=bottom,
                physics="em:geophysics",
                properties={key: value},
                topography=interface,
            )
        model._validate_geometry()
        return model

    def add_layer(
        self,
        *,
        name: str,
        bottom: Any,
        properties: Mapping[str, Any],
        physics: str = "elastic",
        topography: _Relief = None,
        orientation: Orientation | str | None = None,
    ) -> ModelSubdomain:
        """Append a shell down to ``bottom`` km, optionally lifting its base by a relief grid.

        The same interface bounds the next layer from above. Properties use
        the usual SDK units and accept quantities or property expressions.
        For anisotropic elasticity give named stiffnesses or a matrix or
        rank-four array in ``properties["stiffness"]``. Set ``orientation``
        to an Orientation or use "radial" to follow the reference normal.
        """

        depth = _length(bottom)
        if not name or any(layer.name == name for layer in self.layers):
            raise ValueError("Layer names must be nonempty and unique")
        # The atmosphere ends at zero nominal depth. Its actual thickness
        # is checked against both relief surfaces in _validate_geometry.
        datum = not self.layers and physics == "em:vacuum" and depth == 0
        if not datum and not self.max_depth < depth <= self.radius:
            raise ValueError("Bottom depths must increase and cannot exceed the radius")
        if depth == self.radius and (self.regional or topography is not None):
            raise ValueError(
                "Only a globe with a level innermost boundary can reach the centre"
            )
        grid = _relief(topography)
        layer = _EarthLayer(
            mesh_block_id=self._next_available_mesh_block_id(),
            name=name,
            physics=physics,
            properties=dict(properties),
            orientation=orientation,
        )
        self.add_subdomain(layer)
        self._bottoms.append(depth)
        self._interfaces.append(grid)
        return layer

    def _points(self, latitude: Any, longitude: Any) -> tuple[np.ndarray, np.ndarray]:
        lat, lon = np.broadcast_arrays(
            _values(latitude, "degree"), _values(longitude, "degree")
        )
        west, east = self.longitude
        lon = west + (lon - west) % 360
        lon = np.where(lon > west + 360 - 1e-10, west, lon)
        south, north = self.latitude
        if np.any((lat < south - 1e-10) | (lat > north + 1e-10) | (lon > east + 1e-10)):
            raise ValueError("Point outside model latitude/longitude bounds")
        return lat, lon

    def _depths(self, lat: Any, lon: Any) -> np.ndarray:
        if not self._bottoms or len(self.subdomains) != len(self._bottoms):
            raise ValueError("Use add_layer to define one bottom per material")
        depths = np.empty((len(self.subdomains) + 1, *np.shape(lat)))
        for i, (depth, grid) in enumerate(
            zip([0.0, *self._bottoms], [self.topography, *self._interfaces])
        ):
            depths[i] = depth
            if grid is not None:
                depths[i] -= grid(latitude=lat, longitude=lon).to("km").magnitude
        if np.any(np.diff(depths, axis=0) <= 0) or (
            self.max_depth != self.radius and np.any(depths[-1] >= self.radius)
        ):
            raise ValueError(
                "Topography crosses a layer boundary or reaches the centre"
            )
        if self._sheet is not None:
            return np.concatenate([np.minimum(depths[:1], 0.0), depths])
        return depths

    def elevation(self, *, latitude: Any, longitude: Any) -> Any:
        """Return land or ocean surface elevation. Use topography for the seabed."""
        lat, lon = self._points(latitude, longitude)
        grid = (
            self._interfaces[0]
            if self._bottoms and self._bottoms[0] == 0
            else self.topography
        )
        if grid is None:
            return Q_(np.zeros_like(lat), "m")
        height = grid(latitude=lat, longitude=lon)
        if self._sheet is not None:
            return Q_(np.maximum(height.m_as("m"), 0.0), "m")
        return height

    def cartesian(self, *, latitude: Any, longitude: Any, depth: Any = None) -> Any:
        """Return Earth-centred (x, y, z) in km, on the surface if depth is omitted.

        Greenwich at the equator points along +x and the North Pole along +z.
        Latitude is geodetic. Depth decreases the volume-equivalent radius
        of a family of concentric ellipsoids of constant flattening.
        """
        lat, lon = self._points(latitude, longitude)
        if depth is None:
            depth = -self.elevation(latitude=lat, longitude=lon)
        r = self.radius - _values(depth, "km")
        if np.any(r < 0):
            raise ValueError("Depth exceeds the reference radius")
        if self.flattening:
            ratio = 1 - self.flattening
            lat = self._geocentric(lat)
            r = (
                r
                / ratio ** (1 / 3)
                / np.sqrt(1 + (ratio**-2 - 1) * np.sin(np.deg2rad(lat)) ** 2)
            )
        return Q_(r[..., None] * _unit_vectors(lat, lon), "km")

    def _geocentric(self, latitude: Any) -> np.ndarray:
        angle = np.deg2rad(latitude)
        return np.rad2deg(
            np.arctan2((1 - self.flattening) ** 2 * np.sin(angle), np.cos(angle))
        )

    def _background(self) -> dict[str, list[float]]:
        if self._gravity_profile is not None:
            return self._gravity_profile
        shells: list[tuple[float, tuple[float, ...]]] = []
        for bottom, layer in zip(self._bottoms, self.subdomains):
            rho = layer.properties.to_fs()["rho"]
            if "value" not in rho or np.ndim(rho["value"]):
                raise ValueError(
                    "Custom Cowling Earth requires constant density per shell"
                )
            density = float(_values(rho, "g/cm^3"))
            if density <= 0:
                raise ValueError("Gravity requires positive density")
            shells.append((self.radius - bottom, (density,)))
        # Continue the deepest custom density to the origin for shells.
        shells[-1] = (0.0, shells[-1][1])
        return gravity_profile(self.radius, shells)

    def geographic(self, name: str = "geo") -> CoordinateSystem:
        """Create a frame for (longitude, latitude, depth) points.

        Use ``sim += earth.geographic()`` to register "geo" when an input
        or output uses that name. Cartesian coordinates need no registration.
        """
        return CoordinateSystem.geographic(
            name=name,
            earth_radius=Q_(self.radius, "km"),
            angle_units="deg",
            extra={"flattening": self.flattening} if self.flattening else {},
        )

    def add_inclusion(
        self,
        *,
        name: str,
        latitude: Any,
        longitude: Any,
        depth: Any,
        radius: Any,
        properties: Mapping[str, Any],
    ) -> ModelSubdomain:
        """Override properties in a sphere in the layer containing its centre.

        The sphere preserves its host physics and creates no extra roots. Its
        name is available to ``mesh.add_surface_grading``. Use scalar quantities
        for the overrides. The radius must fit between the two interfaces at
        the centre. Relief and the window sides clip the inclusion elsewhere.
        """
        lat, lon = self._points(latitude, longitude)
        d, r = _length(depth), _length(radius)
        if lat.ndim or r <= 0 or not properties:
            raise ValueError(
                "An inclusion needs a scalar location, positive radius and properties"
            )
        limits = self._depths(lat, lon)
        i = int(np.searchsorted(limits, d)) - 1
        if (
            i < 0
            or i >= len(self.layers)
            or d - r <= limits[i]
            or d + r >= limits[i + 1]
        ):
            raise ValueError("The inclusion must fit inside one layer at its centre")
        center = self.cartesian(latitude=lat, longitude=lon, depth=d).magnitude
        for other in self.inclusions:
            if np.linalg.norm(center - other["center"]) <= r + other["radius"]:
                raise ValueError("Inclusions must not overlap or touch")
        host = self.layers[i]
        if host is self._sheet:
            raise ValueError("A reduced ocean cannot contain a volume inclusion")
        keys = ("earth_x", "earth_y", "earth_z")
        xyz = {key: coord("global", a, units="km") for key, a in zip(keys, "xyz")}
        dx, dy, dz = (var(key) - float(c) for key, c in zip(keys, center))
        distance2 = dx**2 + dy**2 + dz**2
        condition = (distance2 < r**2).to_fs()
        updates = {}
        for key, value in properties.items():
            key = canonical_property_name(key)
            old, units, replacement = _inclusion_values(host, key, value)
            background = (
                old.expression.to_fs()
                if old.expression is not None
                else {"value": float(old.get())}
            )
            updates[key] = Property.expr(
                {
                    "op": "case",
                    "branches": [
                        {
                            "if": condition,
                            "then": {"value": replacement},
                        }
                    ],
                    "else": background,
                },
                symbols={**old.expression_symbols, **xyz},
                units=units,
            )
        self.add_surface(
            ImplicitSurface(name, "sphere", c=center.tolist(), r=r, units="km")
        )
        host.properties.update(updates)
        self.inclusions.append(
            dict(name=name, host=host.name, center=center.tolist(), radius=r)
        )
        return host

    def add_rbf_inclusion(
        self,
        surface: RBFSurface,
        *,
        layer: str,
        properties: Mapping[str, Any],
        width: Any,
    ) -> ModelSubdomain:
        """Blend scalar properties into one layer using a 3D RBF level set.

        Use ``earth.cartesian(...)`` for the kernel centres. Bare surface
        lengths and ``width`` are in km. Negative field values select the
        interior. The blend spans [-width/2, width/2] in field values, so its
        physical thickness depends on the field gradient. Outside all kernels
        the bias must recover the host. The layer clips the body.

        Select constant seismic host properties. Combine multiple lobes or conduits
        in one surface to modify the same property within a layer. The
        surface name is available for mesh grading without adding roots to
        the seismic model. A conductivity or resistivity override follows
        its host across electrical discontinuities. Each layer
        can have only one electrical blend, including the seafloor blend.
        """
        if (
            not isinstance(surface, RBFSurface)
            or surface.ndim != 3
            or not surface.level_set
        ):
            raise ValueError("An Earth inclusion requires a 3D RBF level set")
        if not properties:
            raise ValueError("Specify at least one inclusion property")
        if surface.units is None:
            surface = replace(surface, units="km")
        transition = Q_(_length(width), "km")
        if transition.magnitude <= 0:
            raise ValueError("Inclusion width must be positive")
        if transition.to(surface.units).magnitude > 2 * surface.bias:
            raise ValueError("Use an RBF bias of at least half the blend width")
        host = self.layers[layer]
        if host is self._sheet:
            raise ValueError("A reduced ocean cannot contain a volume inclusion")
        updates = {}
        electrical = None
        for key, value in properties.items():
            key = canonical_property_name(key)
            if key in _ELECTRICAL and (
                key in self._electrical or key in host._electrical
            ):
                if electrical is not None or host._electrical_inclusion is not None:
                    raise ValueError(
                        "Combine electrical lobes in a single RBF per layer"
                    )
                number = float(_values(value, property_default_units(key)))
                if number <= 0:
                    raise ValueError("Electrical inclusion properties must be positive")
                electrical = _ElectricalInclusion(
                    surface.name, float(transition.magnitude), number
                )
                continue
            old, units, replacement = _inclusion_values(host, key, value)
            if not old.is_constant:
                raise ValueError(
                    f"RBF inclusions require a constant host property for {key!r}"
                )
            updates[key] = BlendProperty(
                surface.name,
                width=transition,
                inside=replacement,
                outside=old,
                units=units,
            )
        self.add_surface(surface)
        if electrical is not None:
            host._electrical_inclusion = electrical
        host.properties.update(updates)
        return host

    def _sample_blend(
        self, prop: BlendProperty, coords: np.ndarray, points: xr.DataArray
    ) -> np.ndarray:
        width = _length(_with_units(prop.width, "length"))
        if prop.surface == "earth_seafloor" and self._ocean_floor is not None:
            x, y, z = coords.T
            ratio = 1 - self.flattening
            lat = np.rad2deg(np.arctan2(z, ratio**2 * np.hypot(x, y)))
            lon = np.rad2deg(np.arctan2(y, x))
            h = self._ocean_floor(latitude=lat, longitude=lon).to("km").magnitude
            r = np.linalg.norm(coords, axis=-1)
            radius = np.hypot(np.hypot(x, y), z / ratio) * ratio ** (1 / 3)
            scale = np.divide(r, radius, out=np.ones_like(r), where=radius > 0)
            phi = r - scale * (self.radius + h + width / 2)
        else:
            surface = self.implicit_surfaces[prop.surface]
            if not isinstance(surface, RBFSurface):
                raise ValueError("Earth sampling supports RBF and seafloor blends")
            phi = surface.evaluate(Q_(coords, "km")).to("km").magnitude
        # Same cubic smoothstep as the solver's blend material.
        t = np.clip(0.5 - phi / width, 0.0, 1.0)
        weight = t * t * (3 - 2 * t)
        outside = np.asarray(prop.outside.get(points))
        inside = np.asarray(prop.inside.get(points))
        return outside + weight * (inside - outside)

    def sample(
        self, property: str, *, latitude: Any, longitude: Any, depth: Any = None
    ) -> Any:
        """Evaluate a property at broadcast geographic points, returning a Pint quantity.

        Interfaces take the deeper material. The last base belongs to the last
        layer. Above or below the model and for missing properties (e.g. Vs in
        an acoustic fluid) the result is NaN. Omit depth to sample the surface.
        """
        from frequensolve.model.layered import LayeredModel

        key = canonical_property_name(property)
        if key in _ELECTRICAL and self.physics != "em":
            return self.for_physics("em").sample(
                property, latitude=latitude, longitude=longitude, depth=depth
            )
        lat, lon = self._points(latitude, longitude)
        levels = self._depths(lat, lon)
        z = (
            levels[int(self._bottoms[0] == 0)]
            if depth is None
            else _values(depth, "km")
        )
        lat, lon, z = np.broadcast_arrays(lat, lon, z)
        if not any(key in layer.properties for layer in self.layers):
            raise ValueError(f"No layer defines {property!r}")
        units = property_default_units(key)
        out = np.full(z.shape, np.nan)
        # Use the SDK material evaluator for the same named fields, expressions
        # and Cartesian property grids as ordinary layered models.
        extent = self.radius / (1 - self.flattening) ** (1 / 3)
        bounds = Q_([-extent, extent], "km")
        sampler = LayeredModel(dimension=3, x_limits=bounds, y_limits=bounds)
        for i, layer in enumerate(self.layers):
            if key not in layer.properties:
                continue
            inside = (z >= levels[i]) & (
                (z <= levels[i + 1])
                if i + 1 == len(self.layers)
                else (z < levels[i + 1])
            )
            if not np.any(inside):
                continue
            coords = self.cartesian(
                latitude=lat[inside], longitude=lon[inside], depth=z[inside]
            ).magnitude
            prop = layer.properties[key]
            points = xr.DataArray(
                z[inside],
                dims="point",
                coords={
                    **{
                        a: ("point", v, {"units": "km"})
                        for a, v in zip("xyz", coords.T)
                    },
                    "latitude": ("point", lat[inside], {"units": "degree"}),
                    "longitude": ("point", lon[inside], {"units": "degree"}),
                    "depth": ("point", z[inside], {"units": "km"}),
                },
            )
            if isinstance(prop, BlendProperty):
                source = prop.units or units or "dimensionless"
                units = units or source
                out[inside] = (
                    Q_(self._sample_blend(prop, coords, points), source)
                    .to(units)
                    .magnitude
                )
                continue
            if key in _ELECTRICAL:
                values = prop.get(points)
            else:
                values = sampler._materialize_subdomain_property(layer, key, points)
            source = values.attrs.get("units") or units or "dimensionless"
            units = units or source
            out[inside] = Q_(values.values, source).to(units).magnitude
        return Q_(out, units or "dimensionless")

    def mesh_generator(self, n: Any = 1) -> EarthMeshGenerator:
        """Override the automatic Earth mesh with ``sim += model.mesh_generator(n=...)``.

        Defaults to one root per layer per cube face plus a central cube
        for a solid globe. Windows use one per layer per 45° or smaller
        patch. Optionally increase the minimum horizontal counts with a
        single integer or a regional (latitude, longitude) pair. Configure
        wave resolution separately through ``sim.mesh.set_adapt``.
        """
        from frequensolve.mesh.mesh_generators import EarthMeshGenerator

        self._validate_geometry()
        generator = EarthMeshGenerator(n=n)
        if not self.regional and generator.n[0] != generator.n[1]:
            raise ValueError("Cubed sphere needs equal face counts")
        return generator

    def root_count(self, n: Any = 1) -> int:
        """Count the coarse hexahedra before adaptive refinement, without running a solver.

        Pass the same minimum horizontal counts as to :meth:`mesh_generator`.
        """
        from math import ceil

        ny, nx = self.mesh_generator(n).n
        if self.regional:
            ny = max(ny, ceil((self.latitude[1] - self.latitude[0]) / 45))
            nx = max(nx, ceil((self.longitude[1] - self.longitude[0]) / 45))
            return int(nx * ny * len(self.subdomains))
        core = nx**3 if self.max_depth == self.radius else 0
        return int(6 * nx**2 * len(self.subdomains) + core)

    def _validate_geometry(self) -> None:
        # A bilinear layer thickness attains its minimum on the union of
        # both grids' knots. Check those points, even inside a single root.
        if not self._bottoms or len(self.subdomains) != len(self._bottoms):
            raise ValueError("Use add_layer to define one bottom per material")
        lat, lon = self.latitude, self.longitude
        grids = [self.topography, *self._interfaces]
        for i, (top, bottom) in enumerate(zip(grids, grids[1:])):
            if top is None and bottom is None:
                continue
            ys, xs = list(lat), list(lon)
            for grid in (top, bottom):
                if grid is None:
                    continue
                ys.extend(y for y in grid.latitude if lat[0] < y < lat[1])
                unwrapped = lon[0] + (grid.longitude - lon[0]) % 360
                xs.extend(x for x in unwrapped if lon[0] < x < lon[1])
                if np.ptp(grid.longitude) < 360:
                    west = grid.longitude[0] + (lon[0] - grid.longitude[0]) % 360
                    if west + lon[1] - lon[0] > grid.longitude[-1] + 1e-10:
                        raise ValueError(
                            "Topography grid does not cover the model longitude range"
                        )
            x = np.unique(xs)
            for chunk in np.array_split(np.unique(ys), 1 + len(ys) // 128):
                y = chunk[:, None]
                heights = [
                    0.0 if g is None else g(latitude=y, longitude=x).to("km").magnitude
                    for g in (top, bottom)
                ]
                upper = (self._bottoms[i - 1] if i else 0.0) - heights[0]
                lower = self._bottoms[i] - heights[1]
                if np.any(upper >= lower) or (
                    bottom is not None and np.any(lower >= self.radius)
                ):
                    raise ValueError(
                        "Topography crosses a layer boundary or reaches the centre"
                    )

    def to_fs(self, ctx: ExportContext | None = None) -> dict[str, Any]:
        """Export standard materials and named radial interfaces for the native generator."""
        if ctx is not None and ctx.physics == "em" and self.physics != "em":
            return self.for_physics("em").to_fs(ctx)
        self._validate_geometry()
        payload = super().to_fs(ctx)
        surfaces = payload.setdefault("surfaces", [])
        names = []
        for i, (d, grid) in enumerate(
            zip([0.0, *self._bottoms], [self.topography, *self._interfaces])
        ):
            if d == self.radius:
                break
            name = f"earth_interface_{i}"
            if name in self._reserved_surface_names():
                raise ValueError(f"Reserved Earth interface name {name!r}")
            names.append(name)
            if grid is None and not self.flattening:
                surface = dict(
                    _type="sphere",
                    name=name,
                    c=[0.0, 0.0, 0.0],
                    r=self.radius - d,
                    units="km",
                )
            else:
                surface = dict(
                    _type="earth_relief",
                    name=name,
                    radius=1000 * (self.radius - d),
                    units="m",
                    latitude=grid.latitude.tolist() if grid else [-90.0, 90.0],
                    longitude=grid.longitude.tolist() if grid else [-180.0, 180.0],
                    height=grid.elevation.ravel().tolist() if grid else [0.0] * 4,
                )
                if isinstance(grid, _SeaSurface):
                    surface["height"] = grid.terrain.elevation.ravel().tolist()
                    surface["min_height"] = grid.sea_level_m
                if self.flattening:
                    surface.update(flattening=self.flattening)
                    if grid is None:
                        surface["level"] = True
            surfaces.append(surface)
        if self._sheet is not None:
            if self.flattening and ctx is not None and ctx.physics is not None:
                raise ValueError("Reduced water sheets require a spherical Earth")
            payload["reduced_water"] = self._sheet.reduced_water(names[0])
        # The native material reader needs a finite Cartesian domain before
        # the mesh exists, including the highest point of the radial graph.
        highest = (
            0.0
            if self.topography is None
            else float(self.topography.elevation.max()) / 1000
        )
        geometry: dict[str, Any] = dict(
            interfaces=names,
            outer_radius_km=(self.radius + max(highest, 0.0))
            / (1 - self.flattening) ** (1 / 3),
            radius_km=self.radius,
            bottoms_km=list(self._bottoms),
            inclusions=copy.deepcopy(self.inclusions),
        )
        if (ctx is None or ctx.physics is None) and self.physics != "em":
            if self._electrical:
                geometry["properties"] = self._electrical_payload()
            overrides = {
                layer.name: layer._electrical_payload()
                for layer in self.layers
                if layer._electrical
            }
            if overrides:
                geometry["layer_properties"] = overrides
            inclusions = {
                layer.name: asdict(layer._electrical_inclusion)
                for layer in self.layers
                if layer._electrical_inclusion is not None
            }
            if inclusions:
                geometry["electrical_inclusions"] = inclusions
            if self._atmosphere is not None:
                geometry["atmosphere_km"] = self._atmosphere
            if self._ocean:
                geometry["ocean"] = self._ocean.copy()
        if self._ocean_floor is not None and self._ocean:
            grid = self._ocean_floor
            geometry["ocean"] = self._ocean.copy()
            surfaces.append(
                dict(
                    _type="earth_relief",
                    name="earth_seafloor",
                    units="m",
                    radius=1000 * (self.radius + self._ocean["width"] / 2),
                    flattening=self.flattening,
                    latitude=grid.latitude.tolist(),
                    longitude=grid.longitude.tolist(),
                    height=grid.elevation.ravel().tolist(),
                )
            )
        if self.flattening:
            geometry["flattening"] = self.flattening
        if self.rotation:
            geometry["rotation_rad_s"] = self.rotation
        if self.gravity:
            geometry["gravity"] = self.gravity
            geometry["background"] = self._background()
        if self.regional:
            # A parallel is the intersection of a radial surface with a
            # cone through the origin, or a plane at the equator.
            parallels = ["earth_south", "earth_north"]
            for name, angle in zip(
                parallels,
                self._geocentric(self.latitude) if self.flattening else self.latitude,
            ):
                if name in self._reserved_surface_names():
                    raise ValueError(f"Reserved Earth boundary name {name!r}")
                origin = [0.0, 0.0, 0.0]
                boundary: dict[str, Any]
                if angle == 0:
                    boundary = dict(_type="plane", p0=origin, n=[0.0, 0.0, 1.0])
                else:
                    boundary = dict(
                        _type="cone",
                        apex=origin,
                        axis=[0.0, 0.0, float(np.sign(angle))],
                        half_angle=float(np.deg2rad(90 - abs(angle))),
                    )
                surfaces.append(dict(name=name, units="km", **boundary))
            geometry.update(
                latitude=list(self.latitude),
                longitude=list(self.longitude),
                latitude_surfaces=parallels,
            )
        payload["earth_geometry"] = geometry
        return payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> EarthModel:
        """Recover an editable Earth model, including any custom relief."""
        payload = dict(data)
        geometry = payload.pop("earth_geometry")
        names = geometry["interfaces"]
        surfaces = {s["name"]: s for s in payload["surfaces"] if s.get("name") in names}
        generated = set(names).union(geometry.get("latitude_surfaces", []))
        floor = None
        if "ocean" in geometry:
            floor = next(
                (s for s in payload["surfaces"] if s.get("name") == "earth_seafloor"),
                None,
            )
            if floor is not None:
                generated.add("earth_seafloor")
        payload["surfaces"] = [
            s for s in payload["surfaces"] if s.get("name") not in generated
        ]
        layers = payload.pop("subdomains")
        sheet = payload.pop("reduced_water", None)
        base = ModelBase.from_fs({**payload, "_type": "ModelBase"})
        base.subdomains = NamedList([_EarthLayer.from_fs(item) for item in layers])
        model = cls(
            name=base.name,
            radius=geometry["radius_km"],
            ellipticity=geometry.get("flattening", False),
            rotation=geometry.get("rotation_rad_s", False),
            gravity=geometry.get("gravity"),
            latitude=geometry.get("latitude"),
            longitude=geometry.get("longitude"),
        )
        vars(model).update(vars(base))
        model._gravity_profile = copy.deepcopy(geometry.get("background"))
        model._bottoms = list(geometry["bottoms_km"])
        grids: list[Topography | None] = []
        for name in names:
            s = surfaces[name]
            grid = None
            if s["_type"] == "earth_relief" and not s.get("level"):
                height = np.asarray(s["height"]).reshape(
                    len(s["latitude"]), len(s["longitude"])
                )
                grid = Topography(
                    latitude=s["latitude"],
                    longitude=s["longitude"],
                    elevation=height,
                    units=s["units"],
                )
                if "min_height" in s:
                    grid = _SeaSurface(
                        grid, float(Q_(s["min_height"], s["units"]).m_as("m"))
                    )
            grids.append(grid)
        if len(names) == len(model.layers):
            grids.append(None)
        model.topography = grids[0]
        model._interfaces = grids[1:]
        if sheet is not None:
            density = sheet["fluid_density"]
            speed = (sheet["fluid_bulk_modulus"] / density) ** 0.5
            model._sheet = _OceanSheet(
                {"rho": Q_(density, "kg/m^3"), "vp": Q_(speed, "m/s")},
                modes=sheet["modes"],
            )
        model.inclusions = copy.deepcopy(geometry["inclusions"])
        for key, value in geometry.get("properties", {}).items():
            model._set_electrical(key, Property.from_value(value))
        for name, overrides in geometry.get("layer_properties", {}).items():
            for key, value in overrides.items():
                model.layers[name]._set_electrical(key, Property.from_value(value))
        # Older saved Earth models stored layer-top samples in a dedicated table.
        for key, profile in geometry.get("profiles", {}).items():
            model._set_electrical(
                key,
                DataArray(
                    Q_(profile["values"], profile["units"]),
                    dims="depth",
                    coords={"depth": Q_(profile["depths"], "km")},
                    attrs={"interpolation": "floor"},
                ),
            )
        for name, inclusion in geometry.get("electrical_inclusions", {}).items():
            model.layers[name]._electrical_inclusion = _ElectricalInclusion(**inclusion)
        for entry in geometry.get("electrical_blends", []):
            layer = model.subdomains[model._bottoms.index(entry["bottom"])]
            layer._electrical_inclusion = _ElectricalInclusion(
                entry["surface"], entry["width"], entry["value"]
            )
        model._atmosphere = geometry.get("atmosphere_km")
        model._ocean = copy.deepcopy(geometry.get("ocean"))
        if floor is not None:
            model._ocean_floor = Topography(
                latitude=floor["latitude"],
                longitude=floor["longitude"],
                elevation=np.asarray(floor["height"]).reshape(
                    len(floor["latitude"]), -1
                ),
            )
        return model

    def plot_globe(
        self,
        *,
        longitude: float = -50,
        cutaway: bool = True,
        ax: Axes | None = None,
        resolution: int = 640,
    ) -> Axes:
        """Draw shaded elevation on the reference sphere with an optional density cutaway.

        The centre longitude is in degrees. Surface colours distinguish seafloor
        and land. Interior colours show sampled density, not temperature.
        """
        from frequensolve.plotting.earth import plot_globe

        return plot_globe(
            self, longitude=longitude, cutaway=cutaway, ax=ax, resolution=resolution
        )

    def plot_section(
        self,
        *,
        latitude: Any,
        property: str = "Vp",
        units: str | None = None,
        ax: Axes | None = None,
        cmap: str = "viridis",
    ) -> Axes:
        """Plot a vertical section at a fixed latitude, following the surface relief."""
        from frequensolve.plotting.earth import plot_section

        return plot_section(
            self, latitude=latitude, property=property, units=units, ax=ax, cmap=cmap
        )
