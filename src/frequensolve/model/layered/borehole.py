"""Borehole geometry and radial material objects for layered models.

These classes describe vertical 2D/3D boreholes, their cumulative-radius surfaces,
radial layers, axial plugs, and the solver subdomains generated from that
authoring model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from numbers import Real
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import xarray as xr

from frequensolve.geometry.frame import CoordinateSystem
from frequensolve.model.model import ModelSubdomain
from frequensolve.model.property import Property, _bare_axis_inputs, _with_axis_units
from frequensolve.units import (
    Q_,
    UnitInputs,
    _angle_in,
    _as_unit_defaults,
    _is_unitless,
    _with_units,
    contract_quantity,
    contract_value,
    default_units,
    is_quantity,
    tagged_quantities_enabled,
    unit_expression,
)
from frequensolve.util.mixins import ExportContext, ExtraFieldsMixin, merge_extra
from frequensolve.util.named_list import NamedList

from ._utils import (
    _convert_units,
    _dataarray_with_property_metadata,
    _inline_dataarray_to_fs,
)
from .surfaces import SimpleSurface, _with_default_length

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .model import LayeredModel

__all__ = [
    "BoreholeLinearSlip",
    "BoreholeFluidInterface",
    "BoreholeGrading",
    "BoreholeAnnularPadding",
    "BoreholeSurface",
    "BoreholeLayer",
    "BoreholePart",
    "BoreholePlug",
    "Borehole",
]


@dataclass(kw_only=True)
class BoreholeGrading:
    """Wall-normal spacing that grows smoothly into the wavelength-sized mesh.

    ``wall_size`` accepts a physical length, e.g. ``0.1 * fs.ureg.m``, or a
    bare number in the simulation's default length.
    At distance ``d`` from the wall the size envelope is
    ``wall_size + (growth - 1) * d``. Omit the size to use Sauce's 0.075 m
    default; zero disables this geometric envelope. Ordinary wave-resolution
    requirements still apply. ``axial_factor`` multiplies the target EPW
    along the borehole: 1.5 requests 50% more axial resolution. Dyadic mesh
    refinement can exceed that minimum. Omit it to preserve native defaults.
    """

    wall_size: Any = None
    growth: float = 2.0
    axial_factor: Optional[float] = None

    def __post_init__(self) -> None:
        self.growth = _scalar_number(self.growth, "borehole grading growth")
        if not np.isfinite(self.growth) or self.growth <= 1:
            raise ValueError(
                "Borehole grading growth must be finite and greater than one"
            )
        if self.axial_factor is not None:
            self.axial_factor = _scalar_number(
                self.axial_factor, "borehole grading axial_factor"
            )
            if not np.isfinite(self.axial_factor) or self.axial_factor < 1:
                raise ValueError(
                    "Borehole grading axial_factor must be finite and at least one"
                )
        if self.wall_size is not None:
            value = self.wall_size
            if is_quantity(value):
                value.to("m")
            elif isinstance(value, Mapping) and value.get("units"):
                Q_(value["value"], value["units"]).to("m")
            value = _scalar_number(value, "borehole grading wall_size")
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    "Borehole grading wall_size must be finite and non-negative"
                )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholeGrading":
        """Read canonical native controls or SDK-friendly field names."""
        payload = dict(data)
        if "nearfield" in payload:
            radial = dict(payload.pop("nearfield"))
            adapt = payload.pop("adapt", {})
            axial = adapt.get("stoneley", {}).get("tangential", {}).get("factor")
            if axial is not None:
                radial["axial_factor"] = axial
            if payload:
                raise ValueError(
                    "Unexpected BoreholeGrading fields: " + ", ".join(payload)
                )
            payload = radial
        if "h0" in payload:
            if "wall_size" in payload:
                raise ValueError("Specify only one of h0 or wall_size")
            payload["wall_size"] = payload.pop("h0")
        return cls(**payload)

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Export physical lengths without leaving Pint objects in JSON."""
        nearfield = {
            **(
                {"h0": _length_to_fs(self.wall_size)}
                if self.wall_size is not None
                else {}
            ),
            "growth": self.growth,
        }
        result = {"nearfield": nearfield}
        if self.axial_factor is not None:
            result["adapt"] = {
                "stoneley": {"tangential": {"factor": self.axial_factor}}
            }
        return result


def _coerce_borehole_grading(
    grading: Any, extra: Dict[str, Any]
) -> Optional[BoreholeGrading]:
    """Normalize canonical and legacy controls, consuming recognized extras."""
    nested = extra.pop("nearfield", None)
    h0 = extra.pop("near_h0", None)
    growth = extra.pop("near_growth", None)
    if grading is not None and (
        nested is not None or h0 is not None or growth is not None
    ):
        raise ValueError("Specify grading or legacy nearfield controls, not both")
    if grading is None:
        grading = nested
        if grading is None and (h0 is not None or growth is not None):
            grading = BoreholeGrading(
                wall_size=h0, growth=2.0 if growth is None else growth
            )
    if grading is None or isinstance(grading, BoreholeGrading):
        return grading
    return BoreholeGrading.from_fs(grading)


def _store_borehole_grading(extra: Dict[str, Any], grading: BoreholeGrading) -> None:
    """Merge typed controls with independent per-borehole wave controls."""
    controls = grading.to_fs()
    extra["nearfield"] = controls["nearfield"]
    if "adapt" in controls:
        adapt = copy.deepcopy(extra.get("adapt", {}))
        tangent = adapt.setdefault("stoneley", {}).setdefault("tangential", {})
        factor = grading.axial_factor
        if "factor" in tangent and tangent["factor"] != factor:
            raise ValueError(
                "Conflicting grading.axial_factor and adapt/stoneley/tangential/factor"
            )
        tangent["factor"] = factor
        extra["adapt"] = adapt


def _borehole_surface_ref(value: Any) -> Union[int, Dict[str, Any]]:
    if isinstance(value, SimpleSurface):
        return {"surface": value.name}
    if isinstance(value, str):
        return {"surface": value}
    if isinstance(value, int):
        return value
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    raise TypeError(
        "Borehole extent values must be surface names, one-based surface indices, "
        "SimpleSurface objects, or mappings"
    )


# The solver reads radius profiles in the borehole's profile chart: ``r``,
# ``theta`` (an angle about the borehole axis) and ``z`` (a length along it).
_PROFILE_CHART = CoordinateSystem(type="cylindrical", name="borehole profile")
_PROFILE_DIMS = {
    "theta": "theta",
    "azimuth": "theta",
    "angle": "theta",
    "z": "z",
    "depth": "z",
}


def _validate_borehole_radius_profile(radius: Property) -> None:
    value = radius.darr
    if value is None or radius.is_constant or radius.file_path is not None:
        return
    dims = [str(dim) for dim in value.dims]
    if value.ndim == 1:
        if dims[0] not in {"z", "depth"}:
            raise ValueError("Borehole radius profile dimension must be 'z' or 'depth'")
    elif value.ndim == 2:
        canonical = sorted(_PROFILE_DIMS.get(dim, dim) for dim in dims)
        if canonical != ["theta", "z"]:
            raise ValueError(
                "2D borehole radius profiles must include theta/azimuth and z/depth dimensions"
            )
    else:
        raise ValueError("Borehole radius profiles must be one- or two-dimensional")
    for dim in dims:
        if dim not in value.coords:
            raise ValueError(
                "Borehole radius profiles require coordinates for every dimension"
            )


def _profile_dataarray(value: xr.DataArray) -> xr.DataArray:
    """Return a radius profile with the chart's ``theta``/``z`` dimension names."""

    rename = {
        dim: _PROFILE_DIMS[str(dim)]
        for dim in value.dims
        if str(dim) in _PROFILE_DIMS and _PROFILE_DIMS[str(dim)] != str(dim)
    }
    return value.rename(rename) if rename else value


def _radius_profile_for_export(radius: Property) -> Property:
    """Return ``radius`` in the profile chart, with units on both coordinates.

    ``azimuth``/``angle`` become ``theta`` and ``depth`` becomes ``z``.
    Bare ``theta`` is in the default angle and bare ``z`` in the default
    length; given units must fit their axis.

    Raises:
        ValueError: A coordinate's units do not fit its axis.
    """

    value = radius.darr
    if value is None or radius.is_constant or radius.file_path is not None:
        return radius
    profile = _profile_dataarray(
        _with_axis_units(
            value, _PROFILE_CHART, what="Borehole radius profile", axes=_PROFILE_DIMS
        )
    )
    if profile is value:
        return radius
    out = copy.copy(radius)
    out.darr = profile
    return out


def _bare_profile_inputs(
    path: str, radius: Any, defaults: Any
) -> Iterator[Tuple[str, str, Any]]:
    """Yield ``check_units`` entries for a radius profile's bare coordinates."""

    if isinstance(radius, Property) and radius.darr is not None:
        yield from _bare_axis_inputs(
            path, radius.darr, _PROFILE_CHART, defaults, axes=_PROFILE_DIMS
        )


def _borehole_radius_to_fs(
    radius: Property,
    ctx: Optional[ExportContext] = None,
    *,
    borehole_name: Optional[str] = None,
    radius_name: Optional[str] = None,
    radius_group: str = "surfaces",
) -> Any:
    _validate_borehole_radius_profile(radius)
    radius = _radius_profile_for_export(radius)
    if (
        ctx is not None
        and getattr(ctx, "store", None) is not None
        and borehole_name is not None
        and radius_name is not None
        and radius.darr is not None
        and not radius.is_constant
    ):
        dataset = (
            f"inputs/model/boreholes/{borehole_name}/" f"{radius_group}/{radius_name}/r"
        )
        return _with_default_length(radius.to_fs(ctx=ctx, dataset=dataset))

    if (
        radius.darr is not None
        and not radius.is_constant
        and radius.file_path is None
        and ctx is not None
        and ctx.path is not None
        and borehole_name is not None
        and radius_name is not None
    ):
        file = (
            ctx.path
            / "boreholes"
            / borehole_name
            / radius_group
            / f"{radius_name}_r.bin"
        )
        return _with_default_length(radius.to_fs(ctx=ctx, file=file))

    if radius.darr is None or radius.is_constant or radius.file_path is not None:
        return _with_default_length(radius.to_fs(ctx=ctx))

    data = _dataarray_with_property_metadata(radius)
    return _with_default_length(_inline_dataarray_to_fs(data))


def _scalar_number(value: Any, field_name: str) -> float:
    if is_quantity(value):
        raw = value.magnitude
    elif isinstance(value, Mapping):
        if "value" not in value:
            raise ValueError(f"{field_name} mappings require a value")
        raw = value["value"]
    else:
        raw = value

    if isinstance(raw, (str, bytes)):
        raise TypeError(f"{field_name} must be a scalar number")
    values = np.asarray(raw, dtype=float)
    if values.size != 1:
        raise TypeError(f"{field_name} must be a scalar number")
    return float(values.item())


def _padding_count(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("annular_padding/n must be an integer")
    if not isinstance(value, (int, np.integer)):
        raise TypeError("annular_padding/n must be an integer")
    count = int(value)
    if count < 0:
        raise ValueError("annular_padding/n must be non-negative")
    return count


def _length_to_fs(value: Any) -> Any:
    """Return a length as ``{value, units}``; bare means the default length."""

    payload = _with_units(copy.deepcopy(value), "length")
    if isinstance(payload, Mapping) and payload.get("units"):
        return {**payload, "units": unit_expression(payload["units"])}
    return payload


# The SI units of Sauce's borehole interface contract. The SDK converts every
# value to these units and tags it when the solver reads tags.
_INTERFACE_UNITS = {
    "normal_stiffness": "Pa/m",
    "tangential_stiffness": "Pa/m",
    "aperture": "m",
    "density": "kg/m^3",
    "bulk_modulus": "Pa",
    "viscosity": "Pa*s",
}


def _interface_si(name: str, value: Any) -> Any:
    """Return an interface constant in Sauce's SI unit; bare means the default."""

    payload = _with_units(value, _INTERFACE_UNITS[name])
    return contract_quantity(
        float(
            Q_(payload["value"], payload["units"]).to(_INTERFACE_UNITS[name]).magnitude
        ),
        _INTERFACE_UNITS[name],
    )


_SECTOR_ANGLES = ("start_angle", "end_angle")
_QUADRANT_CENTERS = np.arange(4) * 90.0


def _authored_angle(value: Any, name: str) -> Any:
    """Return degrees for an angle with units; keep a bare one for export.

    A bare angle is stored as ``{"value": number}`` and read in the default
    angle unit in scope when the borehole is exported, so it follows the
    simulation's and project's ``units`` like bare lengths do.
    """

    if isinstance(value, Mapping) and not value.get("units"):
        if set(value) - {"value", "units"} or "value" not in value:
            raise ValueError(f"{name} requires a value/units mapping")
        value = value["value"]
    if is_quantity(value) or isinstance(value, Mapping):
        return _angle_in(value, "deg", name)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real angle")
    return {"value": float(value)}


def _known_degrees(stored: Any) -> Optional[float]:
    """Return a stored angle in degrees, or ``None`` while it is still bare."""

    return None if isinstance(stored, Mapping) else float(stored)


def _resolved_degrees(stored: Any, name: str) -> float:
    """Return a stored angle in degrees, reading a bare one in the default."""

    return _angle_in(stored, "deg", name) if isinstance(stored, Mapping) else stored


def _checked_crack_angle(theta: float) -> float:
    """Validate a radial crack angle in degrees and return it in [0, 360)."""

    if not np.isfinite(theta) or not np.isclose(
        (theta - 45) / 90, round((theta - 45) / 90), rtol=0, atol=1e-9
    ):
        raise ValueError("Radial crack angles must be at 45 + 90*n degrees")
    return float(theta % 360)


def _crack_overlaps(cracks: Any, layer: str, theta: float) -> bool:
    return any(
        crack["layer"] == layer
        and (angle := _known_degrees(crack["angle"])) is not None
        and np.isclose(angle, theta)
        for crack in cracks
    )


def _sector_quadrants(start: float, end: float) -> np.ndarray:
    """Validate sector angles in degrees and return the quadrants they cover."""

    if not np.isfinite([start, end]).all() or not 0 < end - start <= 360:
        raise ValueError("Sector angles require a positive span of at most 360 degrees")
    boundaries = (np.array([start, end]) - 45) / 90
    if not np.allclose(boundaries, np.rint(boundaries), rtol=0, atol=1e-9):
        raise ValueError("Sector boundaries must be at 45 + 90*n degrees")
    return (_QUADRANT_CENTERS - start) % 360 < end - start


def _check_sectors(sectors: Any) -> None:
    """Validate a layer's sectors with their angles resolved in degrees."""

    covered = np.zeros(4, dtype=bool)
    for sector in sectors:
        occupied = _sector_quadrants(sector["start_angle"], sector["end_angle"])
        if np.any(occupied & covered):
            raise ValueError("Borehole material sectors must not overlap")
        covered |= occupied


def _with_resolved_angles(entries: Any, keys: Tuple[str, ...]) -> Any:
    """Copy entries with bare stored angles read in the default angle unit."""

    if not isinstance(entries, list):
        return entries
    return [
        {
            **entry,
            **{key: _resolved_degrees(entry[key], key) for key in keys if key in entry},
        }
        for entry in entries
    ]


def _part_extra_to_fs(extra: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a part's extra fields with its sectors checked and in degrees."""

    extra = dict(extra)
    if "sectors" in extra:
        sectors = _with_resolved_angles(extra["sectors"], _SECTOR_ANGLES)
        _check_sectors(sectors)
        extra["sectors"] = _angles_in_degrees(
            sectors, _SECTOR_ANGLES, tagged=tagged_quantities_enabled()
        )
    return extra


def _angles_in_degrees(entries: Any, keys: Tuple[str, ...], *, tagged: bool) -> Any:
    """Copy crack or sector entries with their angles in degrees, tagged or bare.

    The entries store plain degrees; the payload holds ``{value, units}`` when
    the solver reads tagged quantities.
    """

    if not isinstance(entries, list):
        return entries
    out = []
    for entry in entries:
        entry = dict(entry)
        for key in keys:
            if key in entry:
                degrees = contract_value(entry[key], "deg", key)
                entry[key] = contract_quantity(degrees, "deg") if tagged else degrees
        if tagged and isinstance(entry.get("interface"), Mapping):
            entry["interface"] = BoreholeFluidInterface.from_fs(
                entry["interface"]
            ).to_fs()
        out.append(entry)
    return out


def _interface_value(name: str, value: Any) -> Any:
    """Validate an interface constant: Pint values become SI, bare stay bare."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a scalar physical quantity")
    if isinstance(value, Mapping):
        value = Q_(value["value"], value["units"])
    if is_quantity(value):
        units = _INTERFACE_UNITS[name]
        return Q_(_scalar_number(value.to(units).magnitude, name), units)
    return _scalar_number(value, name)


def _interface_magnitude(value: Any) -> float:
    return float(value.magnitude if is_quantity(value) else value)


def _si_interface(
    payload: Mapping[str, Any], names: Mapping[str, str]
) -> Dict[str, Any]:
    """Read SI numbers from a saved interface payload as SI quantities."""

    out = dict(payload)
    for key, name in names.items():
        if (
            key in out
            and not isinstance(out[key], Mapping)
            and not is_quantity(out[key])
        ):
            out[key] = Q_(float(out[key]), _INTERFACE_UNITS[name])
    return out


@dataclass(kw_only=True)
class BoreholeAnnularPadding(ExtraFieldsMixin):
    """Formation-domain annular padding around a 3D borehole.

    Args:
        n: Number of annular padding cells. ``0`` disables padding.
        outer_radius: Outer radius of the padded annulus. Required when
            ``n > 0``.
        power: Positive radial spacing exponent. Defaults to uniform spacing.
        extra: Additional solver-facing fields preserved on export.

    Raises:
        TypeError: If ``n`` is not an integer or scalar fields are not scalar.
        ValueError: If ``n`` is negative, ``outer_radius`` is missing or
            non-positive when padding is active, or ``power`` is non-positive.
    """

    n: int = 0
    outer_radius: Optional[Any] = None
    power: float = 1.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        *,
        n: int = 0,
        outer_radius: Optional[Any] = None,
        power: float = 1.0,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.n = _padding_count(n)
        self.outer_radius = (
            copy.deepcopy(dict(outer_radius))
            if isinstance(outer_radius, Mapping)
            else outer_radius
        )
        self.power = _scalar_number(power, "annular_padding/power")
        if self.power <= 0.0:
            raise ValueError("annular_padding/power must be positive")
        if self.n == 0:
            if self.outer_radius is not None:
                raise ValueError(
                    "annular_padding/n must be positive when outer_radius is supplied"
                )
        elif self.outer_radius is None:
            raise ValueError("annular_padding/outer_radius must be positive when n > 0")
        elif (
            _scalar_number(
                self.outer_radius,
                "annular_padding/outer_radius",
            )
            <= 0.0
        ):
            raise ValueError("annular_padding/outer_radius must be positive when n > 0")
        self._init_extra(extra, **kwargs)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholeAnnularPadding":
        """Deserialize annular padding from a borehole payload."""

        if not isinstance(data, Mapping):
            raise TypeError(
                "annular_padding must be a BoreholeAnnularPadding or mapping"
            )
        return cls(**copy.deepcopy(dict(data)))

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize annular padding for the solver borehole contract."""

        payload: Dict[str, Any] = {"n": self.n}
        if self.n > 0:
            payload["outer_radius"] = _length_to_fs(self.outer_radius)
            payload["power"] = self.power
        return merge_extra(payload, self.extra, "BoreholeAnnularPadding")


@dataclass(kw_only=True)
class BoreholeLinearSlip:
    """Massless imperfect solid–solid bond, with stiffnesses in pressure/length.

    Continuous traction equals stiffness times displacement jump. Both normal
    and tangential stiffnesses are required; zero releases that component.
    Omit the interface to retain exact displacement continuity. Accepts Pint
    quantities, e.g. ``1 * fs.ureg.GPa / fs.ureg.m``, or bare numbers in the
    simulation's default units (Pa/m unless the project sets others).
    """

    normal_stiffness: Any
    tangential_stiffness: Any

    def __post_init__(self) -> None:
        for name in ("normal_stiffness", "tangential_stiffness"):
            value = _interface_value(name, getattr(self, name))
            magnitude = _interface_magnitude(value)
            if not np.isfinite(magnitude) or magnitude < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)

    def to_fs(self) -> Dict[str, Any]:
        return {
            "model": "linear_slip",
            "normal_stiffness": _interface_si(
                "normal_stiffness", self.normal_stiffness
            ),
            "tangential_stiffness": _interface_si(
                "tangential_stiffness", self.tangential_stiffness
            ),
        }

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholeLinearSlip":
        payload = dict(data)
        if payload.pop("model", "linear_slip") != "linear_slip":
            raise ValueError("Borehole interfaces support model='linear_slip'")
        names = {"normal_stiffness": "normal_stiffness"}
        names["tangential_stiffness"] = "tangential_stiffness"
        return cls(**_si_interface(payload, names))


@dataclass(kw_only=True)
class BoreholeFluidInterface:
    """Thin fluid layer reduced onto a borehole wall or planar radial crack.

    ``set_interface`` selects a constant-radius solid–solid wall; 3D planar
    cracks use ``add_radial_crack``. ``aperture`` is the physical layer thickness. Water properties are the
    defaults. Set ``viscosity=0`` for inviscid acoustics; positive viscosity
    resolves slit-flow inertia and shear using ``aperture_modes`` sine modes.
    Pint quantities such as ``0.1 * u.mm`` are accepted; bare numbers are
    read in the simulation's default units (SI unless the project sets others).
    The geometric wall is not opened into a volumetric annulus. Both adjacent
    layers must be elastic. Axisymmetric axial PML uses retained rational histories.
    """

    aperture: Any
    # Water defaults carry units so project default units do not rescale them.
    density: Any = field(default_factory=lambda: Q_(1000.0, "kg/m^3"))
    bulk_modulus: Any = field(default_factory=lambda: Q_(2.25e9, "Pa"))
    viscosity: Any = field(default_factory=lambda: Q_(1e-3, "Pa*s"))
    aperture_modes: int = 32

    def __post_init__(self) -> None:
        for name in ("aperture", "density", "bulk_modulus", "viscosity"):
            value = _interface_value(name, getattr(self, name))
            magnitude = _interface_magnitude(value)
            if (
                not np.isfinite(magnitude)
                or magnitude < 0
                or (name != "viscosity" and magnitude == 0)
            ):
                raise ValueError(
                    f"{name} must be finite and {'nonnegative' if name == 'viscosity' else 'positive'}"
                )
            setattr(self, name, value)
        if isinstance(self.aperture_modes, (bool, np.bool_)):
            raise ValueError("aperture_modes must be an integer")
        modes = _scalar_number(self.aperture_modes, "aperture_modes")
        if not np.isfinite(modes) or not 1 <= modes <= 64 or modes != int(modes):
            raise ValueError("aperture_modes must be an integer between 1 and 64")
        self.aperture_modes = int(modes)

    def to_fs(self) -> Dict[str, Any]:
        viscous = _interface_magnitude(self.viscosity) > 0
        constitutive = {
            "fluid_density": _interface_si("density", self.density),
            "fluid_bulk_modulus": _interface_si("bulk_modulus", self.bulk_modulus),
        }
        if viscous:
            constitutive.update(
                dynamic_viscosity=_interface_si("viscosity", self.viscosity),
                aperture_modes=self.aperture_modes,
            )
        return {
            "model": (
                "lower_dimensional_viscous_fluid"
                if viscous
                else "lower_dimensional_fluid"
            ),
            "aperture": _interface_si("aperture", self.aperture),
            "constitutive": constitutive,
        }

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholeFluidInterface":
        payload = _si_interface(dict(data), {"aperture": "aperture"})
        model = payload.pop("model")
        if model not in ("lower_dimensional_fluid", "lower_dimensional_viscous_fluid"):
            raise ValueError(f"Unsupported borehole fluid interface: {model}")
        parameters = _si_interface(
            dict(payload.pop("constitutive", {})),
            {
                "fluid_density": "density",
                "fluid_bulk_modulus": "bulk_modulus",
                "dynamic_viscosity": "viscosity",
            },
        )
        viscosity = parameters.pop("dynamic_viscosity", 1e-3)
        return cls(
            aperture=payload.pop("aperture"),
            density=parameters.pop("fluid_density", 1000.0),
            bulk_modulus=parameters.pop("fluid_bulk_modulus", 2.25e9),
            viscosity=viscosity if model.endswith("viscous_fluid") else 0.0,
            aperture_modes=parameters.pop("aperture_modes", 32),
            **payload,
            **parameters,
        )


BoreholeInterface = Union[BoreholeLinearSlip, BoreholeFluidInterface]


def _coerce_borehole_interface(value: Any) -> Optional[BoreholeInterface]:
    """Normalize an optional physical interface from an SDK object or payload."""
    if value is None or isinstance(value, (BoreholeLinearSlip, BoreholeFluidInterface)):
        return value
    if value.get("model", "linear_slip") == "linear_slip":
        return BoreholeLinearSlip.from_fs(value)
    return BoreholeFluidInterface.from_fs(value)


@dataclass(kw_only=True)
class BoreholeSurface(ExtraFieldsMixin):
    """Cumulative-radius boundary in a layered-model borehole.

    Args:
        name: Optional surface name used by borehole layer references.
        r: Cumulative radius as a scalar, Pint quantity, property payload, file
            reference, or one-/two-dimensional ``xarray.DataArray``.
        interface: Optional solid–solid linear-slip bond on this wall.
        grid: Optional grid metadata for file-backed or ungridded radius
            profiles.
        scale: Multiplicative scale applied to loaded radius values.
        units: Optional radius units.
        system: Optional coordinate-system name for radius-profile
            coordinates.

    Raises:
        ValueError: If ``r`` is missing or a radius profile does not use
            supported borehole coordinates.
    """

    name: Optional[str]
    r: Property = field(default_factory=Property)
    interface: Optional[BoreholeInterface] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: Optional[str] = None,
        r: Any = None,
        *,
        grid: Optional[xr.DataArray] = None,
        scale: float = 1.0,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        interface: Optional[Union[BoreholeInterface, Mapping[str, Any]]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if r is None and name is not None and not isinstance(name, str):
            r = name
            name = None
        if r is None:
            raise ValueError("BoreholeSurface requires r")
        self.interface = _coerce_borehole_interface(interface)
        self.name = name
        self.r = (
            r
            if isinstance(r, Property)
            else Property(
                data=r,
                grid=grid,
                scale=scale,
                units=units,
                system=system,
            )
        )
        _validate_borehole_radius_profile(self.r)
        self._init_extra(extra, **kwargs)

    def is_axis(self) -> bool:
        """Return whether this surface is the implicit borehole axis.

        Returns:
            ``True`` when the radius is a scalar zero value; ``False`` for
            nonzero or depth-varying radii.
        """

        try:
            if self.r.darr is not None and not self.r.is_constant:
                return False
            value = self.r.get()
            if is_quantity(value):
                value = value.magnitude
            return float(np.asarray(value).item()) == 0.0
        except Exception:
            return False

    def to_fs(
        self,
        ctx: Optional[ExportContext] = None,
        *,
        borehole_name: Optional[str] = None,
        radius_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize this borehole wall for the solver contract."""

        name = self.name or radius_name
        if name is None:
            raise ValueError("BoreholeSurface requires a name for serialization")
        payload: Dict[str, Any] = {"name": name}
        payload["r"] = _borehole_radius_to_fs(
            self.r,
            ctx,
            borehole_name=borehole_name,
            radius_name=name,
        )
        if self.interface is not None:
            if self.is_axis():
                raise ValueError("A borehole interface cannot lie on the axis")
            if not self.r.is_constant:
                raise ValueError(
                    "Borehole interfaces currently require a constant radius"
                )
            payload["interface"] = self.interface.to_fs()
        payload.update(self.merged_extra(payload))
        return payload


@dataclass(kw_only=True)
class BoreholeLayer:
    """Pending radial material layer for a 2D borehole builder.

    ``BoreholeLayer`` is a user-friendly authoring object. It becomes a
    concrete ``BoreholePart`` once an outer radius is known.

    Args:
        name: Optional radial layer name.
        width: Optional scalar radial width. When supplied, the builder can
            close the layer immediately by deriving the outer radius.
        interface: Optional linear-slip bond on the outer wall.
        mesh_block_id: Existing or generated solver mesh-block id.
        physics: Optional physics/material family for generated subdomains.
        properties: Optional material properties for generated subdomains.
        grid: Default grid metadata for material properties.
        units: Default units for material properties.
        system: Optional coordinate-system name for property grids. The legacy
            ``coordinate_system`` keyword is accepted as an alias.
        subdomain_name: Optional generated material subdomain name.
        extra: Additional serialized layer fields.
        **kwargs: Extra fields preserved on the pending layer.

    Raises:
        TypeError: If unsupported legacy ``frame`` metadata is supplied.
        ValueError: If coordinate-system aliases conflict.
    """

    name: Optional[str] = None
    interface: Optional[BoreholeInterface] = None
    width: Optional[Any] = None
    mesh_block_id: Optional[int] = None
    physics: Optional[str] = None
    properties: Optional[dict] = None
    grid: Optional[xr.DataArray] = None
    units: Optional[Any] = None
    system: Optional[str] = None
    subdomain_name: Optional[str] = None
    inner_surface: Optional[str] = None
    outer_surface: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        width: Optional[Any] = None,
        interface: Optional[Union[BoreholeInterface, Mapping[str, Any]]] = None,
        mesh_block_id: Optional[int] = None,
        physics: Optional[str] = None,
        properties: Optional[dict] = None,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        subdomain_name: Optional[str] = None,
        inner_surface: Optional[str] = None,
        outer_surface: Optional[str] = None,
        grading: Optional[Union[BoreholeGrading, Mapping[str, Any]]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if "coordinate_system" in kwargs:
            coordinate_system = kwargs.pop("coordinate_system")
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system
        if "frame" in kwargs:
            raise TypeError(
                "BoreholeLayer frame is no longer supported; coordinates are physical"
            )

        self.name = name
        self.width = width
        self.interface = _coerce_borehole_interface(interface)
        self.mesh_block_id = mesh_block_id
        self.physics = physics
        self.properties = properties
        self.grid = grid
        self.units = units
        self.system = system
        self.subdomain_name = subdomain_name
        self.inner_surface = inner_surface
        self.outer_surface = outer_surface
        self.extra = dict(extra or {})
        self.extra.update(kwargs)
        normalized = _coerce_borehole_grading(grading, self.extra)
        if normalized is not None:
            _store_borehole_grading(self.extra, normalized)


@dataclass(kw_only=True)
class BoreholePart:
    """One concentric radial material part of a 2D borehole.

    ``r`` is the cumulative outer radius for this part. The first part starts
    at ``r = 0``; each following part starts at the previous part's ``r``.

    Args:
        name: Optional material part name.
        mesh_block_id: Positive solver mesh-block id for this radial interval.
        r: Cumulative outer radius as a scalar, Pint quantity, property
            payload, file reference, or one-dimensional ``xarray.DataArray``.
        grid: Optional grid metadata for file-backed radius values.
        scale: Multiplicative scale applied to loaded radius values.
        units: Optional radius units.
        system: Optional coordinate-system name for radius-profile
            coordinates.
        extra: Additional serialized part fields.
        **kwargs: Extra fields preserved on export.

    Raises:
        TypeError: If removed radius/role fields are supplied.
        ValueError: If ``mesh_block_id`` or ``r`` is missing, the id is not
            positive, or the radius profile is invalid.
    """

    name: Optional[str]
    mesh_block_id: int
    r: Property = field(default_factory=Property)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: Optional[str] = None,
        mesh_block_id: Optional[int] = None,
        r: Any = None,
        grid: Optional[xr.DataArray] = None,
        scale: float = 1.0,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        unsupported = {
            "role",
            "cells",
            "radius",
            "inner_radius",
            "outer_radius",
        } & set(kwargs)
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise TypeError(f"BoreholePart uses r; unsupported field(s): {names}")
        if mesh_block_id is None:
            raise ValueError("BoreholePart requires mesh_block_id")
        if mesh_block_id < 1:
            raise ValueError("BoreholePart mesh_block_id must be positive")
        if r is None:
            raise ValueError("BoreholePart requires r")
        self.name = name or f"part_{mesh_block_id}"
        self.mesh_block_id = mesh_block_id
        self.r = (
            r
            if isinstance(r, Property)
            else Property(
                data=r,
                grid=grid,
                scale=scale,
                units=units,
                system=system,
            )
        )
        _validate_borehole_radius_profile(self.r)
        self.extra = dict(extra or {})
        self.extra.update(kwargs)
        normalized = _coerce_borehole_grading(
            self.extra.pop("grading", None), self.extra
        )
        if normalized is not None:
            _store_borehole_grading(self.extra, normalized)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholePart":
        """Deserialize one borehole material part from a solver payload.

        Args:
            data: Serialized borehole part mapping.

        Returns:
            A ``BoreholePart`` with radius and extra metadata restored.

        Raises:
            TypeError: If legacy unsupported fields are present.
            ValueError: If the payload is missing ``r``.
        """

        payload = copy.deepcopy(dict(data))
        unsupported = {
            "role",
            "cells",
            "radius",
            "inner_radius",
            "outer_radius",
        } & set(payload)
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise TypeError(f"BoreholePart uses r; unsupported field(s): {names}")
        if "r" not in payload:
            raise ValueError("BoreholePart requires r")
        if "sectors" in payload:
            payload["sectors"] = _angles_in_degrees(
                payload["sectors"], _SECTOR_ANGLES, tagged=False
            )
        return cls(
            mesh_block_id=payload.pop("mesh_block_id"),
            name=payload.pop("name", None),
            r=payload.pop("r"),
            extra=payload,
        )

    def to_fs(
        self,
        ctx: Optional[ExportContext] = None,
        *,
        borehole_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize this radial material part for the solver contract.

        Args:
            ctx: Optional export context used for project-relative paths or
                HDF5-backed storage.
            borehole_name: Optional parent borehole name used to place stored
                radius-profile datasets.

        Returns:
            Solver-ready radial part payload.
        """

        payload = {
            "name": self.name,
            "mesh_block_id": self.mesh_block_id,
            "r": _borehole_radius_to_fs(
                self.r,
                ctx,
                borehole_name=borehole_name,
                radius_name=self.name,
            ),
        }
        return merge_extra(payload, _part_extra_to_fs(self.extra), "BoreholePart")


@dataclass(kw_only=True)
class BoreholePlug:
    """Local axial obstruction inside a borehole fluid interval.

    Args:
        name: Optional plug name.
        top: Top depth or surface reference for the obstruction.
        bottom: Bottom depth or surface reference for the obstruction.
        mesh_block_id: Positive solver mesh-block id for the plug material.
        r: Plug radius. ``radius`` is accepted as an alias.
        radius: Alias for ``r``.
        grid: Optional grid metadata for radius profiles.
        scale: Multiplicative scale applied to loaded radius values.
        units: Optional radius units.
        system: Optional coordinate-system name for radius-profile
            coordinates.
        extra: Additional serialized plug fields.
        **kwargs: Extra fields preserved on export.

    Raises:
        ValueError: If geometry, radius, or mesh-block id fields are missing or
            invalid.
    """

    name: str
    top: Any
    bottom: Any
    mesh_block_id: int
    r: Property = field(default_factory=Property)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        top: Any = None,
        bottom: Any = None,
        mesh_block_id: Optional[int] = None,
        r: Any = None,
        radius: Any = None,
        grid: Optional[xr.DataArray] = None,
        scale: float = 1.0,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if "coordinate_system" in kwargs:
            coordinate_system = kwargs.pop("coordinate_system")
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system
        if "frame" in kwargs:
            raise TypeError(
                "BoreholePlug frame is no longer supported; coordinates are physical"
            )
        if radius is not None:
            if r is not None:
                raise ValueError("Specify only one of r or radius")
            r = radius
        if top is None or bottom is None:
            raise ValueError("BoreholePlug requires top and bottom depths")
        if mesh_block_id is None:
            raise ValueError("BoreholePlug requires mesh_block_id")
        if mesh_block_id < 1:
            raise ValueError("BoreholePlug mesh_block_id must be positive")
        if r is None:
            raise ValueError("BoreholePlug requires radius")

        self.name = name or f"plug_{mesh_block_id}"
        self.top = top
        self.bottom = bottom
        self.mesh_block_id = mesh_block_id
        self.r = (
            r
            if isinstance(r, Property)
            else Property(
                data=r,
                grid=grid,
                scale=scale,
                units=units,
                system=system,
            )
        )
        _validate_borehole_radius_profile(self.r)
        self.extra = dict(extra or {})
        self.extra.update(kwargs)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BoreholePlug":
        """Deserialize one borehole plug from a solver payload.

        Args:
            data: Serialized plug mapping.

        Returns:
            A ``BoreholePlug`` with radius and extra metadata restored.

        Raises:
            ValueError: If both ``r`` and legacy ``radius`` are supplied.
        """

        payload = copy.deepcopy(dict(data))
        if "radius" in payload:
            if "r" in payload:
                raise ValueError("Specify only one of plug r or radius")
            payload["r"] = payload.pop("radius")
        return cls(
            mesh_block_id=payload.pop("mesh_block_id"),
            name=payload.pop("name", None),
            top=payload.pop("top"),
            bottom=payload.pop("bottom"),
            r=payload.pop("r"),
            extra=payload,
        )

    @staticmethod
    def _depth_to_fs(value: Any) -> Any:
        return _length_to_fs(value)

    def to_fs(
        self,
        ctx: Optional[ExportContext] = None,
        *,
        borehole_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize this plug geometry and radius for the solver contract.

        Args:
            ctx: Optional export context used for project-relative paths or
                HDF5-backed storage.
            borehole_name: Optional parent borehole name used to place stored
                radius-profile datasets.

        Returns:
            Solver-ready plug payload.
        """

        payload = {
            "name": self.name,
            "mesh_block_id": self.mesh_block_id,
            "top": self._depth_to_fs(self.top),
            "bottom": self._depth_to_fs(self.bottom),
            "r": _borehole_radius_to_fs(
                self.r,
                ctx,
                borehole_name=borehole_name,
                radius_name=self.name,
                radius_group="plugs",
            ),
        }
        return merge_extra(payload, self.extra, "BoreholePlug")


@dataclass(kw_only=True)
class Borehole(UnitInputs):
    """Vertical borehole geometry for a layered model.

    Args:
        name: Borehole name used for references and serialized paths.
        axis: Axis mapping, such as ``{"x": value}`` for 2D models or
            ``{"x": value, "y": value}`` for 3D models.
        extent: Mapping containing ``top`` and ``bottom`` extent references.
        parts: Optional closed radial material parts.
        layers: Alias for ``parts`` in serialized payloads.
        surfaces: Optional cumulative-radius surfaces.
        plugs: Optional axial plug/tool-body intervals.
        annular_padding: Optional 3D formation-domain annular padding.
        model: Optional parent ``LayeredModel``. When present, layer and plug
            authoring can create material subdomains automatically.
        extra: Additional serialized borehole fields.
        **kwargs: Extra fields preserved on export.

    Raises:
        ValueError: If both ``parts`` and ``layers`` are supplied.
    """

    name: str
    axis: Dict[str, Any]
    extent: Dict[str, Any]
    surfaces: NamedList = field(default_factory=NamedList)
    parts: NamedList = field(default_factory=NamedList)
    plugs: NamedList = field(default_factory=NamedList)
    annular_padding: Optional[BoreholeAnnularPadding] = None
    grading: Optional[BoreholeGrading] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    _model: Optional["LayeredModel"] = field(default=None, repr=False)
    _pending_layer: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _part_outer_surface_indices: List[int] = field(default_factory=list, repr=False)

    def __init__(
        self,
        name: str,
        axis: Mapping[str, Any],
        extent: Mapping[str, Any],
        parts: Optional[Sequence[Union[BoreholePart, Mapping[str, Any]]]] = None,
        layers: Optional[Sequence[Union[BoreholePart, Mapping[str, Any]]]] = None,
        surfaces: Optional[Sequence[Union[BoreholeSurface, Mapping[str, Any]]]] = None,
        plugs: Optional[Sequence[Union[BoreholePlug, Mapping[str, Any]]]] = None,
        annular_padding: Optional[
            Union[BoreholeAnnularPadding, Mapping[str, Any]]
        ] = None,
        grading: Optional[Union[BoreholeGrading, Mapping[str, Any]]] = None,
        model: Optional["LayeredModel"] = None,
        extra: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if parts is not None and layers is not None:
            raise ValueError("Specify only one of borehole parts or layers")
        self.name = name
        self.axis = copy.deepcopy(dict(axis))
        self.extent = copy.deepcopy(dict(extent))
        self.surfaces = NamedList()
        for surface in surfaces or []:
            self.surfaces.append(
                surface
                if isinstance(surface, BoreholeSurface)
                else BoreholeSurface(**surface)
            )
        self.parts = NamedList()
        for part in (layers if layers is not None else parts) or []:
            self.parts.append(
                part if isinstance(part, BoreholePart) else BoreholePart.from_fs(part)
            )
        if not self.surfaces and self.parts:
            self.surfaces.extend(self._surfaces_from_parts(self.parts))
        self.plugs = NamedList()
        for plug in plugs or []:
            self.plugs.append(
                plug if isinstance(plug, BoreholePlug) else BoreholePlug.from_fs(plug)
            )
        self.annular_padding = (
            annular_padding
            if isinstance(annular_padding, BoreholeAnnularPadding)
            else (
                BoreholeAnnularPadding.from_fs(annular_padding)
                if annular_padding is not None
                else None
            )
        )
        self._model = model
        self._pending_layer = None
        self._part_outer_surface_indices = self._resolve_part_outer_surface_indices()
        self.extra = dict(extra or {})
        self.extra.update(kwargs)
        self.grading = _coerce_borehole_grading(grading, self.extra)

    def set_grading(
        self,
        *,
        wall_size: Any = None,
        growth: float = 2.0,
        axial_factor: Optional[float] = None,
    ) -> "Borehole":
        """Set radial grading and an axial EPW multiplier, returning this borehole."""
        grading = BoreholeGrading(
            wall_size=wall_size, growth=growth, axial_factor=axial_factor
        )
        # An explicit setter replaces a factor imported from native input.
        if axial_factor is not None:
            tangent = (
                self.extra.get("adapt", {}).get("stoneley", {}).get("tangential", {})
            )
            tangent.pop("factor", None)
        self.grading = grading
        return self

    @staticmethod
    def _surfaces_from_parts(parts: Sequence[BoreholePart]) -> List[BoreholeSurface]:
        surfaces: List[BoreholeSurface] = []
        if parts:
            inner = parts[0].extra.get("inner_surface")
            if inner:
                surfaces.append(BoreholeSurface(inner, r=0.0))
        for part in parts:
            surfaces.append(BoreholeSurface(part.extra.get("outer_surface"), r=part.r))
        return surfaces

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "Borehole":
        """Deserialize a complete borehole geometry from a solver payload.

        Args:
            data: Serialized borehole mapping containing axis, extent, layers
                or parts, optional surfaces, and optional plugs.

        Returns:
            A ``Borehole`` with closed parts and surfaces restored.

        Raises:
            ValueError: If axis fields are missing or ambiguous, or if layers
                without radii cannot be matched to surfaces.
        """

        payload = copy.deepcopy(dict(data))
        axis = payload.pop("axis", None)
        x = payload.pop("x", None)
        if axis is None:
            if x is None:
                raise ValueError("Borehole requires axis/x")
            axis = {"x": x}
        elif x is not None:
            raise ValueError("Specify either borehole axis or x, not both")
        surfaces = payload.pop("surfaces", [])
        parts = payload.pop("layers", payload.pop("parts", []))
        plugs = payload.pop("plugs", [])
        annular_padding = payload.pop("annular_padding", None)
        surface_specs: List[BoreholeSurface] = []
        if surfaces:
            surface_specs = [
                (
                    surface
                    if isinstance(surface, BoreholeSurface)
                    else BoreholeSurface(**surface)
                )
                for surface in surfaces
            ]
            surface_by_name = {
                (
                    surface.name
                    or f"{payload.get('name', 'borehole')}_surface_{index + 1}"
                ): surface
                for index, surface in enumerate(surface_specs)
            }
            for index, part in enumerate(parts):
                if "r" not in part:
                    outer = part.get("outer_surface")
                    if outer is not None and outer in surface_by_name:
                        part["r"] = surface_by_name[outer].r
                    elif index < len(surface_specs):
                        part["r"] = surface_specs[index].r
                    else:
                        raise ValueError(
                            "Borehole layers without r require matching surfaces"
                        )
        elif parts:
            first_inner = parts[0].get("inner_surface")
            if first_inner:
                surface_specs.append(BoreholeSurface(first_inner, r=0.0))
            for part in parts:
                outer = part.get("outer_surface")
                if outer:
                    surface_specs.append(BoreholeSurface(outer, r=part["r"]))
                elif "r" in part:
                    surface_specs.append(BoreholeSurface(r=part["r"]))

        borehole = cls(
            name=payload.pop("name"),
            axis=axis,
            extent=payload.pop("extent"),
            layers=parts,
            surfaces=surface_specs,
            plugs=plugs,
            annular_padding=annular_padding,
            extra=payload,
        )
        if "radial_cracks" in borehole.extra:
            borehole.extra["radial_cracks"] = _angles_in_degrees(
                borehole.extra["radial_cracks"], ("angle",), tagged=False
            )
        return borehole

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize borehole geometry, layers, surfaces, and plugs.

        Args:
            ctx: Optional export context used for project-relative paths or
                HDF5-backed storage.

        Returns:
            Solver-ready borehole payload.

        Raises:
            ValueError: If a pending layer has not been closed or the borehole
                has no material parts.
        """

        if self._pending_layer is not None:
            raise ValueError(
                f"Borehole '{self.name}' has an unclosed layer; call add_surface() "
                "to set its outer radius"
            )
        if not self.parts:
            raise ValueError(f"Borehole '{self.name}' requires at least one layer/part")
        if any(
            surface.is_axis() and surface.interface is not None
            for surface in self.surfaces
        ):
            raise ValueError("A borehole interface cannot lie on the axis")
        self._validate_fluid_interfaces()
        payload = {
            "name": self.name,
            "axis": {key: _length_to_fs(value) for key, value in self.axis.items()},
            "extent": {
                "top": _borehole_surface_ref(self.extent["top"]),
                "bottom": _borehole_surface_ref(self.extent["bottom"]),
            },
            "layers": [
                self._layer_to_fs(part, index, ctx)
                for index, part in enumerate(self.parts)
            ],
            "surfaces": [
                self._surface_to_fs(index, surface, ctx)
                for index, surface in enumerate(self.surfaces)
                if not surface.is_axis()
            ],
            **(
                {
                    "plugs": [
                        plug.to_fs(ctx, borehole_name=self.name) for plug in self.plugs
                    ]
                }
                if self.plugs
                else {}
            ),
            **(
                {"annular_padding": self.annular_padding.to_fs(ctx)}
                if self.annular_padding is not None
                else {}
            ),
        }
        extra = copy.deepcopy(self.extra)
        if "radial_cracks" in extra:
            cracks: List[Dict[str, Any]] = []
            for crack in _with_resolved_angles(extra["radial_cracks"], ("angle",)):
                theta = _checked_crack_angle(crack["angle"])
                if _crack_overlaps(cracks, crack["layer"], theta):
                    raise ValueError("Radial cracks must not overlap")
                cracks.append({**crack, "angle": theta})
            extra["radial_cracks"] = _angles_in_degrees(
                cracks, ("angle",), tagged=tagged_quantities_enabled()
            )
        if self.grading is not None:
            _store_borehole_grading(extra, self.grading)
        return merge_extra(payload, extra, "Borehole")

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        """Yield the borehole's lengths, angles and interface constants without units."""

        defaults = _as_unit_defaults(defaults)
        length = defaults.unit_for("length")

        def bare(value: Any) -> bool:
            if isinstance(value, Mapping):
                return "units" not in value and _is_unitless(value.get("value"))
            return _is_unitless(value)

        def radius(path: str, prop: Any) -> Iterator[Tuple[str, str, Any]]:
            if isinstance(prop, Property):
                if prop.units is None and _is_unitless(prop.darr):
                    yield path, length, prop.darr
                yield from _bare_profile_inputs(path, prop, defaults)

        for key, value in self.axis.items():
            if bare(value):
                yield f"axis[{key!r}]", length, value
        for index, surface in enumerate(self.surfaces):
            yield from radius(f"surfaces[{index}].r", surface.r)
            interface = surface.interface
            for name in _INTERFACE_UNITS:
                value = getattr(interface, name, None)
                if bare(value):
                    yield (
                        f"surfaces[{index}].interface.{name}",
                        defaults.unit_for(_INTERFACE_UNITS[name]),
                        value,
                    )
        angle = defaults.unit_for("angle")
        for index, part in enumerate(self.parts):
            yield from radius(f"parts[{index}].r", getattr(part, "r", None))
            for sector in part.extra.get("sectors", []):
                for key in _SECTOR_ANGLES:
                    if isinstance(sector[key], Mapping) and bare(sector[key]):
                        name = f"parts[{index}].sectors[{sector['name']!r}].{key}"
                        yield name, angle, sector[key]["value"]
        for crack in self.extra.get("radial_cracks", []):
            if isinstance(crack["angle"], Mapping) and bare(crack["angle"]):
                name = f"radial_cracks[{crack['name']!r}].angle"
                yield name, angle, crack["angle"]["value"]
        for index, plug in enumerate(self.plugs):
            yield from radius(f"plugs[{index}].r", plug.r)
            for name in ("top", "bottom"):
                value = getattr(plug, name)
                if bare(value):
                    yield f"plugs[{index}].{name}", length, value
        if self.grading is not None and bare(self.grading.wall_size):
            yield "grading.wall_size", length, self.grading.wall_size
        padding = self.annular_padding
        if padding is not None and bare(padding.outer_radius):
            yield "annular_padding.outer_radius", length, padding.outer_radius

    def _validate_fluid_interfaces(self) -> None:
        """Check known radial neighbours before exporting a reduced fluid wall."""
        if self._model is None:
            return
        if (
            self.extra.get("radial_cracks")
            or any(part.extra.get("sectors") for part in self.parts)
        ) and any(surface.interface is not None for surface in self.surfaces):
            raise ValueError("Borehole sectors cannot be combined with interface laws")
        domains = {domain.mesh_block_id: domain for domain in self._model.subdomains}
        outer_indices = self._resolve_part_outer_surface_indices()
        for wall_index, wall in enumerate(self.surfaces):
            if not isinstance(wall.interface, BoreholeFluidInterface):
                continue
            for index, part in enumerate(self.parts):
                inner = outer_indices[index - 1] if index else -1
                outer = outer_indices[index]
                if not inner < wall_index <= outer:
                    continue
                neighbours = [part]
                if wall_index == outer and index + 1 < len(self.parts):
                    neighbours.append(self.parts[index + 1])
                for neighbour in neighbours:
                    domain = domains.get(neighbour.mesh_block_id)
                    if (
                        domain
                        and domain.physics
                        and "elastic" not in domain.physics.lower()
                    ):
                        raise ValueError(
                            "Borehole fluid interfaces require elastic layers on both sides; "
                            f"'{neighbour.name}' uses {domain.physics!r}"
                        )
                break

    def set_interface(
        self,
        layer: str,
        interface: Optional[Union[BoreholeInterface, Mapping[str, Any]]],
    ) -> BoreholeSurface:
        """Set a spring bond or reduced fluid layer on a material layer's outer wall.

        For example, ``set_interface("casing", bond)`` selects PVC–cement,
        while ``set_interface("cement", bond)`` selects cement–formation.
        Pass ``None`` to restore exact bonding.
        """
        for index, part in enumerate(self.parts):
            if part.name == layer:
                wall = self.surfaces[self._outer_surface_index(index)]
                wall.interface = _coerce_borehole_interface(interface)
                return wall
        raise ValueError(f"Unknown borehole layer: {layer}")

    @property
    def surface_names(self) -> List[str]:
        """Return names of explicit borehole radial surfaces.

        Returns:
            Surface names in radial order, with generated names for unnamed
            surfaces.
        """

        return [self._surface_name(index) for index, _ in enumerate(self.surfaces)]

    @property
    def layer_names(self) -> List[str]:
        """Return names of closed and pending borehole radial layers.

        Returns:
            Closed part names followed by the pending layer name, if one is
            open.
        """

        return [part.name for part in self.parts] + (
            [self._pending_layer["name"]] if self._pending_layer is not None else []
        )

    @property
    def pending_layer(self) -> Optional[str]:
        """Return the unclosed layer waiting for an outer surface.

        Returns:
            Pending layer name, or ``None`` when all layers are closed.
        """

        return None if self._pending_layer is None else self._pending_layer["name"]

    def _surface_name(self, index: int) -> str:
        if index < len(self.surfaces) and self.surfaces[index].name:
            return str(self.surfaces[index].name)
        return f"{self.name}_surface_{index + 1}"

    def _solver_surface_name(self, index: int) -> str:
        """Return the name the solver registers for surface ``index``.

        The solver prefixes a borehole surface with ``<borehole>_`` unless its
        name already starts with that prefix, compared case-insensitively.
        """

        name = self._surface_name(index)
        prefix = f"{self.name}_"
        if name.lower().startswith(prefix.lower()):
            return name
        return prefix + name

    def _default_outer_surface_index(self, part_index: int) -> int:
        if self.surfaces and self.surfaces[0].is_axis():
            return part_index + 1
        return part_index

    def _surface_index_by_name(self) -> Dict[str, int]:
        return {
            self._surface_name(index): index for index, _ in enumerate(self.surfaces)
        }

    def _resolve_part_outer_surface_indices(self) -> List[int]:
        surface_by_name = self._surface_index_by_name()
        indices: List[int] = []
        for index, part in enumerate(self.parts):
            outer = part.extra.get("outer_surface")
            if outer is not None:
                if outer not in surface_by_name:
                    raise ValueError(
                        f"Borehole layer '{part.name}' references unknown "
                        f"outer_surface '{outer}'"
                    )
                outer_index = surface_by_name[outer]
            else:
                outer_index = self._default_outer_surface_index(index)
            if outer_index >= len(self.surfaces):
                raise ValueError(
                    "Borehole layers require ordered outer surfaces; layer "
                    f"'{part.name}' has no matching surface"
                )
            if indices and outer_index <= indices[-1]:
                raise ValueError(
                    "Borehole layer outer surfaces must increase in radial order"
                )
            indices.append(outer_index)
        return indices

    def _outer_surface_index(self, part_index: int) -> int:
        if part_index < len(self._part_outer_surface_indices):
            return self._part_outer_surface_indices[part_index]
        return self._default_outer_surface_index(part_index)

    def _inner_surface_index(self, part_index: int) -> Optional[int]:
        if part_index == 0:
            return 0 if self.surfaces and self.surfaces[0].is_axis() else None
        return self._outer_surface_index(part_index - 1)

    def _layer_to_fs(
        self,
        part: BoreholePart,
        index: int,
        ctx: Optional[ExportContext] = None,
    ) -> Dict[str, Any]:
        payload = merge_extra(
            {
                "name": part.name,
                "mesh_block_id": part.mesh_block_id,
            },
            _part_extra_to_fs(part.extra),
            "BoreholePart",
        )
        outer_index = self._outer_surface_index(index)
        payload.setdefault("outer_surface", self._surface_name(outer_index))
        inner_index = self._inner_surface_index(index)
        if inner_index is not None:
            payload.setdefault("inner_surface", self._surface_name(inner_index))
        return payload

    def _surface_to_fs(
        self,
        index: int,
        surface: BoreholeSurface,
        ctx: Optional[ExportContext] = None,
    ) -> Dict[str, Any]:
        name = self._surface_name(index)
        return surface.to_fs(
            ctx,
            borehole_name=self.name,
            radius_name=name,
        )

    def _part_to_fs(
        self,
        part: BoreholePart,
        index: int,
        ctx: Optional[ExportContext] = None,
    ) -> Dict[str, Any]:
        payload = self._layer_to_fs(part, index, ctx)
        surface_index = self._outer_surface_index(index)
        payload["r"] = _borehole_radius_to_fs(
            (
                self.surfaces[surface_index].r
                if surface_index < len(self.surfaces)
                else part.r
            ),
            ctx,
            borehole_name=self.name,
            radius_name=payload["outer_surface"],
        )
        return payload

    def _previous_radius(self) -> Optional[Property]:
        if self.surfaces:
            return self.surfaces[-1].r
        if self.parts:
            return self.parts[-1].r
        return None

    @staticmethod
    def _scalar_width_value(width: Any) -> Tuple[float, Optional[str]]:
        if is_quantity(width):
            values = np.asarray(width.magnitude)
            units = unit_expression(width.units)
        elif isinstance(width, (int, float, np.integer, np.floating)):
            values = np.asarray(width)
            units = None
        else:
            raise TypeError(
                "Borehole layer width must be a scalar number or Pint quantity; "
                "use add_surface(...) for variable-radius surfaces"
            )
        if values.size != 1:
            raise TypeError(
                "Borehole layer width must be scalar; use add_surface(...) for "
                "variable-radius surfaces"
            )
        value = float(values.item())
        if value <= 0.0:
            raise ValueError("Borehole layer width must be positive")
        return value, units

    def _radius_from_width(self, width: Any) -> Any:
        width_value, width_units = self._scalar_width_value(width)
        previous = self._previous_radius()
        if previous is None:
            if width_units is not None:
                return {"value": width_value, "units": width_units}
            return width_value
        if not previous.is_constant:
            raise ValueError(
                "Borehole layer width can only follow scalar radii; use "
                "add_surface(...) for variable-radius surfaces"
            )

        previous_value = float(np.asarray(previous.get()).item())
        previous_units = previous.units
        if previous_units is not None:
            if width_units is not None:
                width_value = _convert_units(width_value, width_units, previous_units)
            return {"value": previous_value + width_value, "units": previous_units}
        if width_units is not None:
            if previous_value != 0.0:
                raise ValueError(
                    "Cannot add a unit-bearing width to a unitless previous "
                    "borehole radius"
                )
            return {"value": width_value, "units": width_units}
        return previous_value + width_value

    def add_layer(
        self,
        name: Optional[str] = None,
        *,
        width: Optional[Any] = None,
        interface: Optional[Union[BoreholeInterface, Mapping[str, Any]]] = None,
        mesh_block_id: Optional[int] = None,
        physics: Optional[str] = None,
        properties: Optional[dict] = None,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        subdomain_name: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[BoreholeSurface]:
        """Add a pending radial material layer.

        The layer is closed by the next ``add_surface(...)`` call. The borehole
        axis at ``r = 0`` is implicit, so the first call is normally
        ``add_layer(...)`` followed by ``add_surface(...)``. When ``width`` is
        supplied, it must be scalar and the layer is closed immediately by an
        automatically created surface.

        Args:
            name: Optional layer name.
            width: Optional scalar radial width. If supplied, the layer is
                closed immediately.
            interface: Optional linear-slip or reduced-fluid law on this layer's outer wall.
            mesh_block_id: Existing or generated solver mesh-block id.
            physics: Optional physics/material family for generated
                subdomains.
            properties: Optional material properties for generated subdomains.
            grid: Default grid metadata for generated material properties.
            units: Default units for generated material properties.
            system: Coordinate-system name for generated property grids.
            subdomain_name: Optional generated material subdomain name.
            **kwargs: Additional serialized layer fields. The legacy
                ``coordinate_system`` alias is accepted.

        Returns:
            The automatically created closing surface when ``width`` is
            supplied; otherwise ``None``.

        Raises:
            TypeError: If unsupported legacy ``frame`` metadata is supplied.
            ValueError: If another layer is pending, coordinate-system aliases
                conflict, or a width cannot be converted to a valid radius.
        """

        if self._pending_layer is not None:
            raise ValueError(
                f"Borehole layer '{self._pending_layer['name']}' is missing an "
                "outer surface"
            )
        if "coordinate_system" in kwargs:
            coordinate_system = kwargs.pop("coordinate_system")
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system
        if "frame" in kwargs:
            raise TypeError(
                "Borehole.add_layer frame is no longer supported; coordinates are physical"
            )
        layer_name = name or f"part_{len(self.parts) + 1}"
        auto_radius = self._radius_from_width(width) if width is not None else None
        self._pending_layer = {
            "name": layer_name,
            "mesh_block_id": mesh_block_id,
            "physics": physics,
            "properties": properties,
            "grid": grid,
            "units": units,
            "system": system,
            "subdomain_name": subdomain_name,
            "extra": dict(kwargs),
            "interface": _coerce_borehole_interface(interface),
        }
        if width is None:
            return None
        return self.add_surface(r=auto_radius)

    def _add_layer_object(self, layer: BoreholeLayer) -> Optional[BoreholeSurface]:
        return self.add_layer(
            layer.name,
            width=layer.width,
            interface=layer.interface,
            mesh_block_id=layer.mesh_block_id,
            physics=layer.physics,
            properties=layer.properties,
            grid=layer.grid,
            units=layer.units,
            system=layer.system,
            subdomain_name=layer.subdomain_name,
            **(
                {"inner_surface": layer.inner_surface}
                if layer.inner_surface is not None
                else {}
            ),
            **(
                {"outer_surface": layer.outer_surface}
                if layer.outer_surface is not None
                else {}
            ),
            **layer.extra,
        )

    def add_surface(
        self,
        name: Optional[str] = None,
        r: Any = None,
        *,
        interface: Optional[Union[BoreholeInterface, Mapping[str, Any]]] = None,
        grid: Optional[xr.DataArray] = None,
        scale: float = 1.0,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> BoreholeSurface:
        """Add a cumulative-radius surface and close the pending layer.

        Args:
            name: Optional surface name. If omitted and ``name`` is radius-like,
                it is treated as ``r`` for compact authoring.
            r: Cumulative radius for the surface. ``radius`` is accepted as an
                alias.
            interface: Optional linear-slip or reduced-fluid law between elastic layers.
            grid: Optional grid metadata for file-backed radius values.
            scale: Multiplicative scale applied to loaded radius values.
            units: Optional radius units.
            system: Optional coordinate-system name for radius-profile
                coordinates.
            **kwargs: Extra serialized layer fields. ``coordinate_system`` is
                accepted as an alias for ``system``.

        Returns:
            The created ``BoreholeSurface``.

        Raises:
            TypeError: If unexpected keyword arguments are supplied.
            ValueError: If no radius is provided, the surface name is
                duplicated, or a non-axis surface is added before a layer.
        """

        if r is None and name is not None and not isinstance(name, str):
            r = name
            name = None
        if "radius" in kwargs:
            if r is not None:
                raise ValueError("Specify only one of r or radius")
            r = kwargs.pop("radius")
        if "coordinate_system" in kwargs:
            coordinate_system = kwargs.pop("coordinate_system")
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system
        if "frame" in kwargs:
            raise TypeError(
                "Borehole.add_surface frame is no longer supported; coordinates are physical"
            )
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected Borehole.add_surface arguments: {unexpected}")
        if r is None:
            raise ValueError("Borehole.add_surface requires r")
        if name is not None and any(surface.name == name for surface in self.surfaces):
            raise ValueError(f"Borehole surface name already exists: {name}")

        if self._pending_layer is not None:
            pending_interface = self._pending_layer.get("interface")
            if interface is not None and pending_interface is not None:
                raise ValueError(
                    "Specify the interface on the layer or its closing surface"
                )
            interface = interface if interface is not None else pending_interface

        surface = BoreholeSurface(
            name=name,
            interface=interface,
            r=r,
            grid=grid,
            scale=scale,
            units=units,
            system=system,
        )

        if self._pending_layer is None:
            if not self.parts and surface.is_axis():
                self.surfaces.append(surface)
                return surface
            if self.parts:
                self.surfaces.append(surface)
                self._part_outer_surface_indices[-1] = len(self.surfaces) - 1
                self.parts[-1].r = surface.r
                return surface
            raise ValueError(
                "Borehole.add_surface closes a pending layer; call add_layer() "
                "before adding the first non-axis surface"
            )

        layer = self._pending_layer
        payload = dict(layer["extra"])
        payload.update(
            {
                "name": layer["name"],
                "mesh_block_id": layer["mesh_block_id"],
                "r": surface.r,
            }
        )
        if layer["physics"] is not None:
            payload["physics"] = layer["physics"]
        if layer["properties"] is not None:
            payload["properties"] = layer["properties"]
        if layer["grid"] is not None:
            payload["grid"] = layer["grid"]
        if layer["units"] is not None:
            payload["units"] = layer["units"]
        if layer["system"] is not None:
            payload["system"] = layer["system"]
        if layer["subdomain_name"] is not None:
            payload["subdomain_name"] = layer["subdomain_name"]

        if self._model is None:
            if payload.get("properties") is not None:
                raise ValueError(
                    "Borehole.add_layer with properties requires a parent LayeredModel"
                )
            part = BoreholePart.from_fs(payload)
        else:
            part, subdomain, _ = self._model._coerce_borehole_part(
                self.name,
                payload,
                self._model._next_mesh_block_id(),
            )
            if subdomain is not None:
                self._model._add_unique_subdomain(subdomain)
            elif not any(
                subdomain.mesh_block_id == part.mesh_block_id
                for subdomain in self._model.subdomains
            ):
                raise ValueError(
                    "Borehole layer mesh_block_id must reference a model subdomain; "
                    f"missing: {part.mesh_block_id}"
                )

        self.parts.append(part)
        self.surfaces.append(surface)
        self._part_outer_surface_indices.append(len(self.surfaces) - 1)
        self._pending_layer = None
        return surface

    def add_radial_crack(
        self,
        name: str,
        *,
        layer: str,
        angle: Any,
        fluid: BoreholeFluidInterface,
    ) -> str:
        """Add a planar water-filled crack through an annular layer in 3D.

        The reduced acoustic sheet spans the layer thickness and borehole
        length. Its aperture is physical; the geometric faces remain coincident.
        Angles are counterclockwise from +x, as Pint angles or bare numbers
        read in the simulation's default angle unit (degrees unless the
        project or simulation sets another) when the borehole is exported.
        Current conforming seeds require 45 + 90*n degrees and inviscid fluid.
        Cracks do not hydraulically penetrate adjacent casing or formation.
        """
        if self._model is None or self._model.dimension != 3:
            raise ValueError("Radial cracks require a parent 3D LayeredModel")
        parts = [part for part in self.parts if part.name == layer]
        if not parts or parts[0] is self.parts[0]:
            raise ValueError("Radial cracks require an existing annular layer")
        domains = {d.mesh_block_id: d for d in self._model.subdomains}
        if "elastic" not in (domains[parts[0].mesh_block_id].physics or ""):
            raise ValueError("Radial cracks require an elastic layer")
        if (
            not isinstance(fluid, BoreholeFluidInterface)
            or _interface_magnitude(fluid.viscosity) != 0
        ):
            raise ValueError(
                "3D radial cracks currently require inviscid BoreholeFluidInterface"
            )
        if any(part.extra.get("sectors") for part in self.parts) or any(
            surface.interface is not None for surface in self.surfaces
        ):
            raise ValueError(
                "Radial cracks cannot be combined with material sectors or wall interface laws"
            )
        theta = _authored_angle(angle, "angle")
        if isinstance(theta, Mapping):
            # A bare angle is checked when the borehole is exported, once the
            # simulation's default angle unit is known.
            if not np.isfinite(theta["value"]):
                raise ValueError("Radial crack angles must be at 45 + 90*n degrees")
        else:
            theta = _checked_crack_angle(theta)
        cracks = self.extra.get("radial_cracks", [])
        if not name.strip() or any(crack["name"] == name for crack in cracks):
            raise ValueError("Radial crack names must be nonempty and unique")
        if not isinstance(theta, Mapping) and _crack_overlaps(cracks, layer, theta):
            raise ValueError("Radial cracks must not overlap")
        self.extra.setdefault("radial_cracks", []).append(
            {
                "name": name,
                "layer": layer,
                "angle": theta,
                "interface": fluid.to_fs(),
            }
        )
        return f"{self.name}_crack_{name}"

    def add_sector(
        self,
        name: str,
        *,
        layer: str,
        start_angle: Any,
        end_angle: Any,
        physics: str,
        properties: Mapping[str, Any],
    ) -> ModelSubdomain:
        """Replace an annular sector with a separate material in a 3D borehole.

        Angles run counterclockwise from +x, as Pint angles or bare numbers
        read in the simulation's default angle unit (degrees unless the
        project or simulation sets another) when the borehole is exported;
        bare angles are checked then. Current conforming seeds support boundaries at
        45 + 90*n degrees, i.e. one or more whole quadrants. The central disk
        and borehole interface laws cannot be combined with sector overrides.
        The sector spans the selected layer's full thickness and axial extent.
        """
        if self._model is None or self._model.dimension != 3:
            raise ValueError("Borehole sectors require a parent 3D LayeredModel")
        if not str(name).strip():
            raise ValueError("Borehole sector name must not be empty")
        matches = [i for i, part in enumerate(self.parts) if part.name == layer]
        if not matches:
            raise ValueError(f"Unknown borehole layer: {layer}")
        index = matches[0]
        if index == 0:
            raise ValueError("Borehole sectors require an annular layer")
        if self.extra.get("radial_cracks") or any(
            surface.interface is not None for surface in self.surfaces
        ):
            raise ValueError(
                "Borehole sectors cannot be combined with interface laws or radial cracks"
            )
        start, end = [
            _authored_angle(value, name)
            for name, value in (("start_angle", start_angle), ("end_angle", end_angle))
        ]
        part = self.parts[index]
        sectors = part.extra.get("sectors", [])
        if isinstance(start, Mapping) or isinstance(end, Mapping):
            # Bare angles are checked when the borehole is exported, once the
            # simulation's default angle unit is known.
            values = [v["value"] if isinstance(v, Mapping) else v for v in (start, end)]
            if not np.isfinite(values).all():
                raise ValueError(
                    "Sector angles require a positive span of at most 360 degrees"
                )
        else:
            occupied = _sector_quadrants(start, end)
            for sector in sectors:
                lo, hi = (_known_degrees(sector[key]) for key in _SECTOR_ANGLES)
                if (
                    lo is not None
                    and hi is not None
                    and np.any(occupied & _sector_quadrants(lo, hi))
                ):
                    raise ValueError("Borehole material sectors must not overlap")
        domain = ModelSubdomain(
            name=f"{self.name}_{name}",
            mesh_block_id=self._model._next_mesh_block_id(),
            physics=physics,
            properties=dict(properties),
        )
        self._model._add_unique_subdomain(domain)
        part.extra.setdefault("sectors", []).append(
            {
                "name": name,
                "start_angle": start,
                "end_angle": end,
                "mesh_block_id": domain.mesh_block_id,
            }
        )
        return domain

    def add_plug(
        self,
        name: Optional[str] = None,
        *,
        top: Any,
        bottom: Any,
        radius: Any = None,
        r: Any = None,
        mesh_block_id: Optional[int] = None,
        physics: Optional[str] = None,
        properties: Optional[dict] = None,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        subdomain_name: Optional[str] = None,
        **kwargs: Any,
    ) -> BoreholePlug:
        """Add a local plug or tool body inside the borehole.

        Args:
            name: Optional plug name.
            top: Top depth or surface reference for the plug interval.
            bottom: Bottom depth or surface reference for the plug interval.
            radius: Plug radius; alias for ``r``.
            r: Plug radius as a scalar, Pint quantity, property payload, file
                reference, or one-dimensional ``xarray.DataArray``.
            mesh_block_id: Existing or generated solver mesh-block id.
            physics: Optional physics/material family for generated
                subdomains.
            properties: Optional material properties for generated subdomains.
            grid: Default grid metadata for radius and generated properties.
            units: Optional radius or property units.
            system: Optional coordinate-system name for radius/profile grids.
            subdomain_name: Optional generated material subdomain name.
            **kwargs: Extra serialized plug fields. ``coordinate_system`` is
                accepted as an alias for ``system``.

        Returns:
            The created ``BoreholePlug``.

        Raises:
            ValueError: If radius aliases conflict, geometry is incomplete, or
                plug material domains cannot be resolved.
        """

        if r is not None and radius is not None:
            raise ValueError("Specify only one of r or radius")
        if "coordinate_system" in kwargs:
            coordinate_system = kwargs.pop("coordinate_system")
            if system is not None and system != coordinate_system:
                raise ValueError("Specify only one of system or coordinate_system")
            system = coordinate_system
        payload = dict(kwargs)
        payload.update(
            {
                "name": name,
                "top": top,
                "bottom": bottom,
                "mesh_block_id": mesh_block_id,
                "r": r if r is not None else radius,
            }
        )
        if physics is not None:
            payload["physics"] = physics
        if properties is not None:
            payload["properties"] = properties
        if grid is not None:
            payload["grid"] = grid
        if units is not None:
            payload["units"] = units
        if system is not None:
            payload["system"] = system
        if subdomain_name is not None:
            payload["subdomain_name"] = subdomain_name

        if self._model is None:
            if properties is not None:
                raise ValueError(
                    "Borehole.add_plug with properties requires a parent LayeredModel"
                )
            plug = BoreholePlug.from_fs(payload)
        else:
            plug, subdomain, _ = self._model._coerce_borehole_plug(
                self.name,
                payload,
                self._model._next_mesh_block_id(),
            )
            if subdomain is not None:
                self._model._add_unique_subdomain(subdomain)
            elif not any(
                subdomain.mesh_block_id == plug.mesh_block_id
                for subdomain in self._model.subdomains
            ):
                raise ValueError(
                    "Borehole plug mesh_block_id must reference a model subdomain; "
                    f"missing: {plug.mesh_block_id}"
                )

        self.plugs.append(plug)
        return plug

    def __iadd__(
        self, other: Union[BoreholeLayer, BoreholeSurface, BoreholePlug]
    ) -> "Borehole":
        if isinstance(other, BoreholeLayer):
            self._add_layer_object(other)
        elif isinstance(other, BoreholeSurface):
            self.add_surface(other.name, r=other.r, interface=other.interface)
        elif isinstance(other, BoreholePlug):
            self.plugs.append(other)
        else:
            raise ValueError(f"Cannot add {type(other)} to Borehole")
        return self

    @staticmethod
    def _length_value(value: Any, units: Optional[Any] = None) -> float:
        target_units = unit_expression(units) if units is not None else None
        if isinstance(value, Mapping):
            payload = dict(value)
            raw = payload.get("value")
            if raw is None:
                raise ValueError("Length mappings require a value")
            return float(_convert_units(float(raw), payload.get("units"), target_units))
        if hasattr(value, "to") and hasattr(value, "magnitude"):
            if target_units is not None:
                return float(value.to(target_units).magnitude)
            return float(value.magnitude)
        return float(value)

    def axis_x(self, units: Optional[Any] = None) -> float:
        """Return the borehole axis x-coordinate.

        Args:
            units: Optional target units for the returned coordinate.

        Returns:
            Axis coordinate as a float.

        Raises:
            ValueError: If the borehole has no x-axis coordinate.
        """

        if "x" not in self.axis:
            raise ValueError("Borehole requires axis/x")
        return self._length_value(self.axis["x"], units)

    def axis_y(self, units: Optional[Any] = None) -> float:
        """Return the borehole axis y-coordinate for 3D models.

        Args:
            units: Optional target units for the returned coordinate.

        Returns:
            Axis coordinate as a float.

        Raises:
            ValueError: If the borehole has no y-axis coordinate.
        """

        if "y" not in self.axis:
            raise ValueError("Borehole requires axis/y")
        return self._length_value(self.axis["y"], units)

    def radius_profile(
        self,
        part: BoreholePart,
        z: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
        depth_units: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return depth and cumulative outer-radius arrays for one part.

        Args:
            part: Borehole part whose outer radius should be sampled.
            z: Optional depth used for scalar radii.
            units: Optional target units for radius values.
            depth_units: Optional target units for depth coordinates. Defaults
                to ``units`` when omitted.

        Returns:
            Tuple ``(z_values, r_values)`` as NumPy arrays.

        Raises:
            ValueError: If the part radius profile has invalid dimensions.
        """

        radius = part.r
        target_units = unit_expression(units) if units is not None else None
        target_depth_units = (
            unit_expression(depth_units) if depth_units is not None else target_units
        )
        if radius.darr is None or radius.is_constant or radius.file_path is not None:
            r_value = radius.get()
            source_units = radius.units or default_units("length")
            r_value = float(
                _convert_units(
                    float(np.asarray(r_value).item()), source_units, target_units
                )
            )
            if z is None:
                z_value = 0.0
            else:
                z_value = self._length_value(z, target_depth_units)
            return np.asarray([z_value], dtype=float), np.asarray(
                [r_value], dtype=float
            )

        _validate_borehole_radius_profile(radius)
        values = radius.darr
        if values.ndim != 1:
            raise ValueError(
                "Borehole.radius_profile supports scalar and depth-varying "
                "circular radii only"
            )
        dim = values.dims[0]
        coord = values.coords[dim]
        # Bare depths and radii are in the default length, as exported.
        z_values = _convert_units(
            np.asarray(coord.values, dtype=float),
            coord.attrs.get("units") or default_units("length"),
            target_depth_units,
        )
        r_values = _convert_units(
            np.asarray(values.values, dtype=float),
            radius.units or values.attrs.get("units") or default_units("length"),
            target_units,
        )
        return z_values, r_values

    def radius_at(
        self,
        part: BoreholePart,
        z: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
        depth_units: Optional[Any] = None,
    ) -> float:
        """Evaluate one part's cumulative radius at a depth.

        Args:
            part: Borehole part whose outer radius should be evaluated.
            z: Optional depth. When omitted for a depth-varying profile, the
                midpoint sample is returned.
            units: Optional target units for the radius.
            depth_units: Optional units for ``z``.

        Returns:
            Interpolated cumulative radius as a float.
        """

        z_values, r_values = self.radius_profile(
            part,
            z,
            units=units,
            depth_units=depth_units,
        )
        if len(r_values) == 1:
            return float(r_values[0])
        if z is None:
            return float(r_values[len(r_values) // 2])
        z_value = self._length_value(
            z,
            unit_expression(depth_units) if depth_units is not None else units,
        )
        return float(np.interp(z_value, z_values, r_values))

    def draw(
        self,
        ax: Optional["Axes"] = None,
        *,
        z: Optional[Any] = None,
        units: Optional[Any] = None,
        depth_units: Optional[Any] = None,
        subdomains: Optional[List[ModelSubdomain]] = None,
        annotate: bool = True,
        colors: Optional[List[str]] = None,
        alpha: float = 0.35,
        linewidth: float = 1.4,
        title: Optional[str] = None,
        show: bool = False,
    ) -> "Axes":
        """Draw a borehole radial profile as concentric material circles.

        Args:
            ax: Optional matplotlib axes. A new axes is created when omitted.
            z: Optional depth at which depth-varying radii are evaluated.
            units: Optional radius display units.
            depth_units: Optional units for ``z``.
            subdomains: Optional material subdomains used to label mesh-block
                ids.
            annotate: Whether to draw labels for radial intervals.
            colors: Optional color palette for the radial intervals.
            alpha: Fill alpha for material circles.
            linewidth: Circle outline width.
            title: Optional axes title.
            show: Whether to call ``plt.show()`` before returning.

        Returns:
            Matplotlib axes containing the borehole drawing.

        Raises:
            ModuleNotFoundError: Converted to an optional-dependency error when
                matplotlib is not installed.
        """

        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle
        except ModuleNotFoundError as exc:
            from frequensolve._optional import optional_dependency_error

            raise optional_dependency_error(
                "Borehole drawing",
                extra="visual",
                dependencies=("matplotlib",),
                error=exc,
            ) from exc

        if ax is None:
            _, ax = plt.subplots()

        palette = colors or [
            "#76b7b2",
            "#f28e2b",
            "#59a14f",
            "#e15759",
            "#4e79a7",
            "#b07aa1",
        ]
        subdomain_names = {
            subdomain.mesh_block_id: subdomain.name for subdomain in subdomains or []
        }
        radii = [
            self.radius_at(part, z, units=units, depth_units=depth_units)
            for part in self.parts
        ]
        if any(radius <= 0.0 for radius in radii):
            raise ValueError("Borehole radii must be positive to draw a profile")
        for radius, part, color in reversed(
            list(
                zip(radii, self.parts, palette * (len(self.parts) // len(palette) + 1))
            )
        ):
            label = subdomain_names.get(part.mesh_block_id, part.name)
            patch = Circle(
                (0.0, 0.0),
                radius,
                facecolor=color,
                edgecolor="black",
                linewidth=linewidth,
                alpha=alpha,
                label=label,
            )
            ax.add_patch(patch)

        if annotate:
            for radius, part in zip(radii, self.parts):
                label = subdomain_names.get(part.mesh_block_id, part.name)
                ax.annotate(
                    f"{label}\nr={radius:g}",
                    xy=(radius, 0.0),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=9,
                    ha="left",
                    va="bottom",
                )

        outer = max(radii)
        pad = 0.15 * outer if outer > 0.0 else 1.0
        ax.set_xlim(-outer - pad, outer + pad)
        ax.set_ylim(-outer - pad, outer + pad)
        ax.set_aspect("equal", adjustable="box")
        unit_label = f" ({unit_expression(units)})" if units is not None else ""
        ax.set_xlabel(f"Local x radius{unit_label}")
        ax.set_ylabel(f"Local y radius{unit_label}")
        if title is None:
            title = self.name
            if z is not None:
                title = f"{title} at z={self._length_value(z, depth_units or units):g}"
        ax.set_title(title)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0))
        if show:
            plt.show()
        return ax


def resolve_surface_reference(model: Any, name: str) -> Tuple[str, Tuple[str, ...]]:
    """Return the solver surface name a model-surface reference resolves to.

    The solver matches surface names case-insensitively and registers each
    borehole surface as ``<borehole>_<surface>``. A reference that already
    names a model horizon or a solver-visible borehole surface is kept. A bare
    borehole surface name, such as ``"casing_wall"``, is qualified when
    exactly one borehole has a surface of that name.

    Args:
        model: Model whose horizons and boreholes the reference may name.
        name: Surface reference as the user wrote it.

    Returns:
        ``(resolved, candidates)``. ``candidates`` lists the solver names of
        the borehole surfaces a bare name matches; with more than one the
        reference is ambiguous and ``resolved`` is ``name`` unchanged. Names
        that match nothing are also returned unchanged with no candidates.
    """

    key = str(name).strip().lower()
    direct = {
        str(surface.name).lower()
        for surface in getattr(model, "surfaces", None) or []
        if getattr(surface, "name", None)
    }
    candidates: List[str] = []
    for borehole in getattr(model, "boreholes", None) or []:
        for index, _ in enumerate(borehole.surfaces):
            solver_name = borehole._solver_surface_name(index)
            direct.add(solver_name.lower())
            if borehole._surface_name(index).lower() == key:
                candidates.append(solver_name)
    if key in direct or not candidates:
        return name, ()
    if len(candidates) == 1:
        return candidates[0], tuple(candidates)
    return name, tuple(candidates)
