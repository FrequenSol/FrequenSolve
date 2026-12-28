"""Surface, layer, and fracture objects used by layered models.

These classes are the user-visible building blocks that bound stratigraphic
intervals, attach material properties to those intervals, and represent thin
fracture subdomains in the serialized solver model.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union, cast

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.model.model import ModelSubdomain
from frequensolve.model.property import (
    _BARE_LENGTH_UNITS,
    Property,
    _bare_axis_inputs,
    _check_bare_lengths,
    _record_bare_lengths,
    _with_axis_units,
)
from frequensolve.units import (
    Q_,
    UnitInputs,
    _angle_in,
    _as_unit_defaults,
    _assumed_inputs,
    _check_bare_angle_units,
    _is_unitless,
    _scalar_in_units,
    _with_units,
    contract_quantity,
    default_units,
    is_quantity,
    unit_expression,
)
from frequensolve.util.mixins import ExportContext, merge_extra

from ._utils import (
    _convert_surface_depth,
    _dataarray_with_property_metadata,
    _inline_dataarray_from_fs,
    _inline_dataarray_to_fs,
)

__all__ = [
    "SimpleSurface",
    "Layer",
    "LayerBounds",
    "Fracture",
    "depth_curve",
    "dipping_plane_2d",
    "dipping_plane_3d",
]


def _angle_radians(value: Any, name: str) -> float:
    """Return an angle in radians; a bare number is in the default angle unit.

    The surface is sampled when called, so the default in scope then applies:
    degrees, or a project's inside ``with fs.using_unit_defaults(project):``.
    """

    return _angle_in(value, "rad", name)


# DataArray attribute naming the angle unit a sampled surface read its bare
# angles in; the surface's export checks it against the simulation's.
_BARE_ANGLE_UNITS = "frequensolve_bare_angle_units"


def _record_bare_angles(out: xr.DataArray, *angles: Any) -> None:
    if any(_is_unitless(angle) for angle in angles):
        out.attrs[_BARE_ANGLE_UNITS] = default_units("angle")


def _check_bare_angles(name: str, darr: Optional[xr.DataArray]) -> None:
    """Reject a surface sampled from bare angles in another angle unit."""

    assumed = None if darr is None else darr.attrs.get(_BARE_ANGLE_UNITS)
    _check_bare_angle_units(assumed, f"Surface {name!r}", "sample the surface")


def _sequence_length_units(value: Any) -> Optional[str]:
    if is_quantity(value):
        return unit_expression(value.units)
    if isinstance(value, xr.DataArray):
        units = value.attrs.get("units")
        return unit_expression(units) if units is not None else None
    if isinstance(value, Mapping):
        units = value.get("units")
        if units is not None:
            return unit_expression(units)
        value = value.get("value", value)
    if isinstance(value, (str, bytes)):
        return None
    try:
        iterator = iter(value)
    except TypeError:
        return None
    for item in iterator:
        units = _sequence_length_units(item)
        if units is not None:
            return units
    return None


def _coerce_length_values(value: Any, units: Optional[str]) -> np.ndarray:
    if isinstance(value, Mapping) and "value" in value:
        local_units = value.get("units")
        values = value["value"]
        if local_units is not None:
            values = np.asarray(values, dtype=float)
            source_units = unit_expression(local_units)
            if units is not None and source_units != units:
                from frequensolve.units import ureg

                values = (values * ureg(source_units)).to(units).magnitude
            return np.asarray(values, dtype=float)
        value = values

    if is_quantity(value):
        quantity = value.to(units) if units is not None else value
        return np.asarray(quantity.magnitude, dtype=float)

    if isinstance(value, xr.DataArray):
        array_source_units = value.attrs.get("units")
        values = np.asarray(value.values, dtype=float)
        if array_source_units is not None and units is not None:
            array_source_units = unit_expression(array_source_units)
            if array_source_units != units:
                from frequensolve.units import ureg

                values = (values * ureg(array_source_units)).to(units).magnitude
        return np.asarray(values, dtype=float)

    if (
        isinstance(value, (list, tuple))
        and value
        and any(is_quantity(item) for item in value)
    ):
        target_units = units or _sequence_length_units(value)
        return np.asarray(
            [
                (
                    float(item.to(target_units).magnitude)
                    if is_quantity(item)
                    else float(item)
                )
                for item in value
            ],
            dtype=float,
        )

    return np.asarray(value, dtype=float)


def _coerce_point(
    point: Union[Mapping[str, Any], ArrayLike],
    names: tuple[str, ...],
    units: Optional[str],
) -> np.ndarray:
    if isinstance(point, Mapping):
        values = [point[name] for name in names]
    else:
        converted = _coerce_length_values(point, units).reshape(-1)
        if converted.size != len(names):
            joined = ", ".join(names)
            raise ValueError(f"Plane point must contain ({joined})")
        return converted
    if len(values) != len(names):
        joined = ", ".join(names)
        raise ValueError(f"Plane point must contain ({joined})")
    return _coerce_length_values(values, units).reshape(-1)


def _axis_dataarray(
    values: Any,
    *,
    dim: str,
    units: Optional[str],
) -> xr.DataArray:
    coords = _coerce_length_values(values, units).reshape(-1)
    coord = xr.DataArray(coords, dims=[dim])
    if units is not None:
        coord.attrs["units"] = units
    return coord


def _length_array(values: Any, units: Optional[str], name: str) -> tuple:
    """Return ``(magnitudes, units)`` of lengths given as Pint or bare values."""

    from frequensolve.units import ureg

    target = _sequence_length_units(values) or units
    if target is not None:
        try:
            (1.0 * ureg(target)).to("m")
        except Exception as exc:
            raise ValueError(f"{name} must have length units, not {target!r}") from exc
    data = _coerce_length_values(values, target)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name} must be finite")
    return data, target


def _depth_dataarray(
    depth: Any,
    *,
    x: Any,
    y: Any = None,
    units: Optional[Any] = None,
    name: Optional[str] = None,
) -> xr.DataArray:
    """Tabulate depth values on ``x`` (and ``y``) as a unit-carrying DataArray."""

    default = unit_expression(units) if units is not None else None
    x_values, x_units = _length_array(x, default, "x")
    if x_values.ndim != 1 or x_values.size < 2:
        raise ValueError("x must be one-dimensional with at least two values")
    if np.any(np.diff(x_values) <= 0):
        raise ValueError("x must be strictly increasing")
    axes = [("x", x_values, x_units)]
    if y is not None:
        y_values, y_units = _length_array(y, default, "y")
        if y_values.ndim != 1 or y_values.size < 2:
            raise ValueError("y must be one-dimensional with at least two values")
        if np.any(np.diff(y_values) <= 0):
            raise ValueError("y must be strictly increasing")
        axes.append(("y", y_values, y_units))
    values, depth_units = _length_array(depth, default, "depth")
    shape = tuple(len(axis[1]) for axis in axes)
    if values.ndim == 0:
        values = np.full(shape, float(values))
    if values.shape != shape:
        raise ValueError(
            f"depth has shape {values.shape}; x{' and y' if y is not None else ''} "
            f"need shape {shape}"
        )
    coords = {
        dim: (dim, axis, {"units": axis_units} if axis_units else {})
        for dim, axis, axis_units in axes
    }
    out = xr.DataArray(
        values,
        dims=[dim for dim, _, _ in axes],
        coords=coords,
        name=name or "depth",
    )
    if depth_units is not None:
        out.attrs["units"] = depth_units
    return out


def depth_curve(
    x: Any,
    depth: Any,
    *,
    units: Optional[Any] = None,
    name: Optional[str] = None,
) -> xr.DataArray:
    """Return a 2D depth curve ``z = f(x)`` for surfaces, fractures and gaps.

    ``x`` and ``depth`` are Pint length arrays (each keeps its own units) or
    bare arrays in ``units`` (the simulation's default length when ``units``
    is omitted, as for every bare model length). The result is the ``xarray.DataArray`` that
    :meth:`LayeredModel.add_surface`, ``add_fracture(depth=..., gap=...)``
    and other depth inputs accept, with the units recorded on the values and
    on the ``x`` coordinate.

    Example:
        >>> x = np.linspace(0, 2, 201) * u.km
        >>> dome = 0.5 * u.km - 0.15 * u.km * np.exp(-(((x - 1 * u.km) / (0.35 * u.km)) ** 2))
        >>> model.add_surface(name="anticline", depth=fs.depth_curve(x, dome))

    :meth:`LayeredModel.add_surface` also takes the same pair directly:
    ``model.add_surface(name="anticline", x=x, depth=dome)``.

    Args:
        x: Strictly increasing horizontal positions.
        depth: Depth (or any length, such as a fracture aperture) at each
            ``x``; a scalar gives a flat curve.
        units: Units of bare ``x`` and ``depth`` values. Pint inputs keep
            their own units.
        name: Optional ``DataArray`` name.

    Returns:
        A one-dimensional ``DataArray`` over ``x``.

    Raises:
        ValueError: If the inputs are not finite lengths, ``x`` is not strictly
            increasing, or the shapes differ.
    """

    return _depth_dataarray(depth, x=x, units=units, name=name)


def dipping_plane_2d(
    point: Union[Mapping[str, Any], ArrayLike],
    dip: Any,
    x: Any,
    *,
    units: Optional[Any] = None,
    name: Optional[str] = None,
) -> xr.DataArray:
    """Return a 2D dipping graph surface ``z = f(x)``.

    Args:
        point: Point on the plane as ``(x, z)`` or ``{"x": ..., "z": ...}``.
        dip: Dip angle, positive for increasing depth in ``+x``, as a Pint
            angle or a bare number in the default angle unit in scope when
            called: degrees, or a project's inside
            ``with fs.using_unit_defaults(project):``. The depths are
            computed here, so the angle cannot wait for export as bare
            lengths do; exporting the surface in a simulation that reads
            bare angles in another unit raises ``ValueError``.
        x: One-dimensional x coordinates used to sample the plane.
        units: Optional length units for coordinates and returned depth.
            Bare lengths stay bare and are read in the simulation's default
            length when the surface is exported.
        name: Optional ``xarray.DataArray`` name.

    Returns:
        A one-dimensional ``DataArray`` with dimension ``"x"``.
    """

    target_units = unit_expression(units) if units is not None else None
    target_units = (
        target_units or _sequence_length_units(point) or _sequence_length_units(x)
    )
    point_values = _coerce_point(point, ("x", "z"), target_units)
    x_coord = _axis_dataarray(x, dim="x", units=target_units)
    z = point_values[1] + math.tan(_angle_radians(dip, "dip")) * (
        x_coord.values - point_values[0]
    )
    out = xr.DataArray(
        z,
        dims=["x"],
        coords={"x": x_coord},
        name=name or "dipping_plane",
    )
    if target_units is not None:
        out.attrs["units"] = target_units
    _record_bare_angles(out, dip)
    return out


def dipping_plane_3d(
    point: Union[Mapping[str, Any], ArrayLike],
    dip: Any,
    strike: Any,
    x: Any,
    y: Any,
    *,
    units: Optional[Any] = None,
    name: Optional[str] = None,
) -> xr.DataArray:
    """Return a 3D dipping graph surface ``z = f(x, y)``.

    Strike is measured clockwise from the positive y-axis in the x-y plane.
    The down-dip direction is strike plus 90 degrees; positive dip increases
    depth along that direction.

    Args:
        point: Point on the plane as ``(x, y, z)`` or a mapping.
        dip: Dip angle, as a Pint angle or a bare number in the default
            angle unit in scope when called: degrees, or a project's inside
            ``with fs.using_unit_defaults(project):``.
        strike: Strike azimuth clockwise from positive y, read like ``dip``.
        x: One-dimensional x coordinates used to sample the plane.
        y: One-dimensional y coordinates used to sample the plane.
        units: Optional length units for coordinates and returned depth.
        name: Optional ``xarray.DataArray`` name.

    Returns:
        A two-dimensional ``DataArray`` with dimensions ``("x", "y")``.
    """

    target_units = unit_expression(units) if units is not None else None
    target_units = (
        target_units
        or _sequence_length_units(point)
        or _sequence_length_units(x)
        or _sequence_length_units(y)
    )
    point_values = _coerce_point(point, ("x", "y", "z"), target_units)
    x_coord = _axis_dataarray(x, dim="x", units=target_units)
    y_coord = _axis_dataarray(y, dim="y", units=target_units)
    X, Y = np.meshgrid(x_coord.values, y_coord.values, indexing="ij")

    dip_direction = _angle_radians(strike, "strike") + 0.5 * math.pi
    dip_vector = np.array([math.sin(dip_direction), math.cos(dip_direction)])
    offset = (X - point_values[0]) * dip_vector[0] + (Y - point_values[1]) * dip_vector[
        1
    ]
    z = point_values[2] + math.tan(_angle_radians(dip, "dip")) * offset

    out = xr.DataArray(
        z,
        dims=["x", "y"],
        coords={"x": x_coord, "y": y_coord},
        name=name or "dipping_plane",
    )
    if target_units is not None:
        out.attrs["units"] = target_units
    _record_bare_angles(out, dip, strike)
    return out


# The SI units of Sauce's reduced-fracture constitutive contract. The SDK
# converts every value to these units and tags it when the solver reads tags.
_CONSTITUTIVE_UNITS = {
    "fluid_density": "kg/m^3",
    "fluid_bulk_modulus": "Pa",
    "dynamic_viscosity": "Pa*s",
    "leakoff": "m/(Pa*s)",
    "normal_stiffness": "Pa/m",
    "tangential_stiffness": "Pa/m",
}


def _constitutive_si(key: str, value: Any) -> Any:
    """Return a constitutive value in Sauce's SI unit; bare means the default."""

    payload = _with_units(value, _CONSTITUTIVE_UNITS[key])
    quantity = Q_(payload["value"], payload["units"])
    return contract_quantity(
        float(quantity.to(_CONSTITUTIVE_UNITS[key]).magnitude),
        _CONSTITUTIVE_UNITS[key],
    )


def _grid_length_units(grid: Any) -> str:
    """Return the coordinate units of a grid.

    Bare coordinates are in the length that lengths with units were converted
    to on the grid (see :func:`_record_bare_lengths`), else in the default
    length.
    """

    if isinstance(grid, xr.DataArray):
        for dim in grid.dims:
            if dim in grid.coords and grid.coords[dim].attrs.get("units"):
                return unit_expression(grid.coords[dim].attrs["units"])
        recorded = grid.attrs.get(_BARE_LENGTH_UNITS)
        if recorded:
            return str(recorded)
    return default_units("length")


def _bare_grid(grid: Any) -> bool:
    """Whether ``grid`` is a DataArray whose coordinates carry no units."""

    return isinstance(grid, xr.DataArray) and not any(
        dim in grid.coords and grid.coords[dim].attrs.get("units") for dim in grid.dims
    )


def _any_units(value: Any) -> bool:
    """Whether ``value``, or an item of it, is a length with units."""

    if isinstance(value, (list, tuple)):
        return any(_any_units(item) for item in value)
    if isinstance(value, Mapping):
        return value.get("units") is not None
    return is_quantity(value)


def _grid_records(grid: Any, L0: Any) -> Tuple[Optional[str], ...]:
    """Return the length units a perturbation on bare ``grid`` combined.

    A bare grid's recorded units, and the units a correlation length with
    units was converted to, are recorded on the perturbed values.
    """

    if not _bare_grid(grid):
        return ()
    converted = _grid_length_units(grid) if _any_units(L0) else None
    return (grid.attrs.get(_BARE_LENGTH_UNITS), converted)


def _correlation_wavenumbers(L0: Any, grid: Any) -> List[float]:
    """Return ``1 / L0`` per dimension in the grid's coordinate units."""

    units = _grid_length_units(grid)
    if is_quantity(L0):
        L0 = np.atleast_1d(L0.to(units).magnitude).tolist()
    elif not isinstance(L0, (list, tuple, np.ndarray)):
        L0 = [L0]
    return [1.0 / _scalar_in_units(value, units, "L0") for value in L0]


@dataclass(kw_only=True)
class SimpleSurface(UnitInputs):
    """Depth surface used to bound layered-model intervals.

    Args:
        name: Surface name used in serialized model payloads and references.
        interface: Whether this surface separates adjacent stratigraphic
            layers.
        cutting: Whether this surface truncates the model below it. Cutting is
            a meshing role independent of ``interface``.
        depth: Surface depth as a scalar, Pint quantity, file reference,
            serialized property payload, or ``xarray.DataArray``.
        grid: Optional grid metadata used for file-backed or ungridded depth
            values.
        scale: Multiplicative scale applied to loaded depth values.
        units: Optional depth units.
        system: Optional coordinate-system name for depth coordinates.
        **kwargs: Extra arguments are rejected; legacy ``xarr`` is accepted as
            a grid alias and ``frame`` raises a clear error.

    Raises:
        TypeError: If unsupported keyword arguments are supplied.
        ValueError: If ``depth`` is missing or cannot be coerced to a property.
    """

    name: str = "surface"
    interface: bool = True
    cutting: bool = False
    depth: Property = field(default_factory=Property)

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        defaults = _as_unit_defaults(defaults)
        length = defaults.unit_for("length")
        for name in ("depth", "gap"):
            prop = getattr(self, name, None)
            if isinstance(prop, Property):
                if prop.units is None and _is_unitless(prop.darr):
                    yield name, length, prop.darr
                yield from _bare_axis_inputs(name, prop.darr, prop.system, defaults)
        for name, dimension, value in self._assumed_units:
            yield name, defaults.unit_for(dimension), value

    def __init__(
        self,
        name: str,
        interface: bool,
        depth: Optional[
            Union[float, str, Path, xr.DataArray, Mapping[str, Any]]
        ] = None,
        grid: Optional[xr.DataArray] = None,
        scale: float = 1.0,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        cutting: bool = False,
        **kwargs: Any,
    ) -> None:
        # Legacy argument naming convention
        if "xarr" in kwargs:
            grid = kwargs.pop("xarr")
        if "frame" in kwargs:
            raise TypeError(
                "SimpleSurface frame is no longer supported; surface coordinates are physical"
            )
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected SimpleSurface arguments: {unexpected}")
        if depth is None:
            raise ValueError("SimpleSurface requires depth")

        self.name = name
        self.interface = interface
        self.cutting = bool(cutting)
        self.depth = Property(
            data=cast(Any, depth),
            grid=grid,
            scale=scale,
            units=units,
            system=system,
        )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SimpleSurface":
        """Deserialize a simple surface from a solver payload.

        Args:
            data: Mapping containing ``name``, ``interface``, and ``depth``.

        Returns:
            A ``SimpleSurface`` with depth metadata restored from the payload.
        """

        data = copy.deepcopy(dict(data))
        name = data["name"]
        interface = data["interface"]
        depth = data.get("depth", None)
        grid = None
        if isinstance(depth, dict) and "grid" in depth:
            try:
                grid = CartesianGrid.from_fs(depth["grid"]).as_xarray()
            except Exception:
                grid = None

        return cls(
            name=name,
            interface=interface,
            depth=depth,
            cutting=data.get("cutting", False),
            grid=grid,
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize this surface and its depth property.

        Args:
            ctx: Optional export context used for project-relative paths or
                HDF5-backed storage.

        Returns:
            Solver-ready surface payload.
        """

        _check_bare_angles(self.name, self.depth.darr)
        _check_bare_lengths(f"Surface {self.name!r}", self.depth.darr)
        data: Dict[str, Any] = {
            "name": self.name,
            "interface": self.interface,
            **({"cutting": True} if self.cutting else {}),
        }
        if self.depth.darr is not None and "time" in self.depth.darr.dims:
            # Native temporal surfaces use inline frames in first-dimension-fastest order.
            depth = self.depth.to_fs(preserve_inline_coordinates=True)
            data["depth"] = _with_default_length(depth)
            return data
        ctx = ctx or ExportContext()
        use_store = getattr(ctx, "store", None) is not None
        file = (
            None
            if self.depth.is_constant or use_store or ctx.path is None
            else ctx.path / (self.name + ".bin")
        )
        dataset = f"inputs/model/surfaces/{self.name}/depth"
        data["depth"] = _with_default_length(
            self.depth.to_fs(
                ctx=ctx,
                file=file,
                dataset=dataset,
            )
        )
        return data

    @property
    def data(self) -> Optional[xr.DataArray]:
        """Return the materialized surface depth data, when available.

        Returns:
            The underlying ``xarray.DataArray`` or ``None`` for lazy file
            references.
        """

        return self.depth.data

    @property
    def extrema(self) -> Tuple[Any, Any]:
        """Return minimum and maximum surface depths.

        Returns:
            Tuple ``(minimum, maximum)`` containing scalar depth values.

        Raises:
            ValueError: If the depth property is lazy or otherwise not
                materialized.
        """
        min, max = self.depth.extrema
        min = min.values
        max = max.values
        return min, max

    def perturb(
        self,
        std: float,
        grid: Optional[xr.DataArray] = None,
        L0: Union[float, List[float]] = 1.0,
        nu: float = 1.0,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Apply an additive von Karman perturbation to surface depth.

        Args:
            std: Standard deviation of the perturbation, in the depth units
                (a Pint quantity, or a bare number in the depth's units; bare
                depths and a bare ``std`` share the default length). A
                quantity added to bare depths is converted to the default
                length here, and exporting the surface where bare lengths are
                read in another unit raises.
            grid: Optional grid used to generate the stochastic field.
            L0: Characteristic length scale or one value per dimension, as Pint
                quantities or bare numbers in the grid's coordinate units (the
                default length when its coordinates carry none).
            nu: Smoothness parameter passed to the stochastic-field generator.
            seed: Optional random seed for reproducible perturbations.
            **kwargs: Legacy aliases. ``xarr`` is accepted as a grid alias.

        Raises:
            ValueError: If the depth property is file-backed or otherwise not
                materialized.
        """

        # Legacy argument naming convention
        if "xarr" in kwargs:
            grid = kwargs.pop("xarr")

        field_grid = grid if grid is not None else self.depth.darr
        k0 = _correlation_wavenumbers(L0, field_grid)
        records = list(_grid_records(field_grid, L0))
        length = self.depth.units
        if length is None:
            # Bare depths: a std with units is converted to the length the
            # depths were already combined in, else to the default length.
            recorded = getattr(self.depth.darr, "attrs", {}).get(_BARE_LENGTH_UNITS)
            length = recorded or default_units("length")
            records.append(length if _any_units(std) else None)
        std = _scalar_in_units(std, length, "std")
        self.depth.stochastic_perturbation(
            std=std,
            method="von_karman",
            grid=grid,
            k0=k0,
            nu=nu,
            seed=seed,
            type="additive",
        )
        _record_bare_lengths(self.depth.darr, *records)

    def plot(self, limits: Dict[str, ArrayLike], **kwargs: Any) -> None:
        """Plot the surface over the provided coordinate limits.

        Args:
            limits: Coordinate values or limits used to construct a plotting
                grid for constant surfaces.
            **kwargs: Matplotlib plotting options. ``ax`` may provide existing
                axes and ``units`` may request display units for depth.

        Returns:
            ``None``. The method draws on the supplied or newly-created axes.

        Raises:
            ModuleNotFoundError: Converted to an optional-dependency error when
                matplotlib is not installed.
        """

        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as exc:
            from frequensolve._optional import optional_dependency_error

            raise optional_dependency_error(
                "Surface plotting",
                extra="visual",
                dependencies=("matplotlib",),
                error=exc,
            ) from exc

        if self.depth.is_constant:
            dims = sorted(limits.keys())
            grid = xr.DataArray(dims=dims, coords=limits)
            surf = self.depth.get(grid=grid)
        else:
            surf = self.depth.get()
        units = kwargs.pop("units", None)
        surf = _convert_surface_depth(
            surf,
            self,
            unit_expression(units) if units is not None else None,
        )

        show = True
        if len(surf.dims) == 1:
            if "ax" in kwargs:
                ax = kwargs.pop("ax")
                show = False
            else:
                fig = plt.figure()
                ax = fig.gca()
            ax.plot(surf.coords["x"].values, surf.values, **kwargs)
        elif len(surf.dims) == 2:
            x = surf.coords["x"].values
            y = surf.coords["y"].values
            z = surf.values

            if "ax" in kwargs:
                ax = kwargs.pop("ax")
                show = False
            else:
                fig = plt.figure()
                ax = fig.add_subplot(111, projection="3d")

            surf = ax.plot_surface(x, y, z, **kwargs)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

        if show:
            plt.show()


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class Layer(ModelSubdomain):
    """Material layer subdomain bounded by upper and lower model surfaces.

    Args:
        *args: Positional arguments forwarded to ``ModelSubdomain``.
        **kwargs: Keyword arguments forwarded to ``ModelSubdomain``.

    Attributes:
        upper: Upper bounding ``SimpleSurface`` once the layer is attached to a
            ``LayeredModel``.
        lower: Lower bounding ``SimpleSurface`` once the layer is attached to a
            ``LayeredModel``.
    """

    upper: Optional[SimpleSurface]
    lower: Optional[SimpleSurface]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lower = None
        self.upper = None

    def perturb(
        self,
        property: Union[str, List[str]],
        std: float,
        L0: Union[float, List[float]] = 1.0,
        nu: float = 0.5,
        anisotropy: Optional[List[float]] = None,
        grid: Optional[xr.DataArray] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Apply multiplicative stochastic perturbations to layer properties.

        Args:
            property: Property name or list of property names to perturb.
            std: Standard deviation of the stochastic field.
            L0: Characteristic length scale or one value per dimension, as Pint
                quantities or bare numbers in the grid's coordinate units (the
                default length when its coordinates carry none).
            nu: Smoothness parameter passed to the stochastic-field generator.
            anisotropy: Optional anisotropic stretching factor per dimension.
            grid: Optional grid used to generate the perturbation. Defaults to
                the layer's property grid; a constant property needs one, such
                as ``model.sampling_grid(10 * u.m)``.
            seed: Optional random seed for reproducible perturbations.
            **kwargs: Legacy aliases. ``xarr`` is accepted as a grid alias.

        Raises:
            ValueError: If a named property is missing or cannot be perturbed
                because it is file-backed.
        """

        if "xarr" in kwargs:
            grid = kwargs.pop("xarr")

        if grid is None:
            grid = self.properties.grid

        if isinstance(property, str):
            property_names = [property]
        else:
            property_names = property

        for name in property_names:
            if name not in self.properties:
                raise ValueError(f"Property '{name}' not found in layer")
            field_grid = grid if grid is not None else self.properties[name].darr
            k0 = _correlation_wavenumbers(L0, field_grid)

            if anisotropy is None:
                anisotropy = [1.0] * len(self.properties[name].data.dims)
            self.properties[name].stochastic_perturbation(
                std=std,
                method="von_karman",
                grid=grid,
                k0=k0,
                nu=nu,
                anisotropy=anisotropy,
                seed=seed,
                type="multiplicative",
            )
            _record_bare_lengths(
                self.properties[name].darr, *_grid_records(field_grid, L0)
            )

    def set_property(self, key: str, value: Union[float, xr.DataArray]) -> None:
        """Set or replace one material property on the layer.

        Args:
            key: Property name or alias.
            value: Property-like value accepted by ``Property``.
        """

        self.properties[key] = value


# Helper class for LayeredModel
@dataclass(kw_only=True, slots=True)
class LayerBounds:
    """Bounding-surface summary for one material layer.

    Args:
        upper: Optional upper bounding surface.
        lower: Optional lower bounding surface.
        layer: Layer whose bounds are being described.
    """

    upper: Optional[SimpleSurface] = None
    lower: Optional[SimpleSurface] = None
    layer: Layer

    def __str__(self) -> str:
        out = f"Layer {self.layer.name}\n"

        if self.upper is not None:
            out += f"  upper: {self.upper.name}{self._depth_label(self.upper)}\n"
        else:
            out += "  upper: None\n"

        if self.lower is not None:
            out += f"  lower: {self.lower.name}{self._depth_label(self.lower)}\n"
        else:
            out += "  lower: None\n"
        return out

    def __repr__(self) -> str:
        return str(self)

    @staticmethod
    def _depth_label(surface: SimpleSurface) -> str:
        try:
            if surface.depth.is_constant:
                return f" (depth = {surface.depth.get()})"
        except Exception:
            pass
        return ""


@dataclass
class Fracture(SimpleSurface):
    """Fracture geometry represented as an opened volume or a closed interface.

    A fracture has a center depth and an aperture profile or surface map.
    Volumetric models open it into a material domain. Reduced models use
    positive aperture to define interface support on a closed surface.
    In 3D the closure contour must follow mesh face edges.

    Args:
        name: Fracture surface name.
        depth: Fracture center depth as a scalar, Pint quantity, property
            payload, file reference, or ``xarray.DataArray``.
        gap: Constant aperture, profile or horizontal surface map.
        grid: Optional grid metadata for ``depth`` and ``gap``.
        units: Optional units for geometry values.
        system: Optional coordinate-system name for geometry coordinates.
        interface: Whether the fracture participates in layer ordering.
        physics: Optional physics/material family for a generated fracture
            subdomain.
        properties: Optional material properties for the generated fracture
            subdomain.
        property_grid: Default grid metadata for fracture material properties.
        property_units: Default units for fracture material properties.
        property_system: Coordinate-system name for fracture material
            properties.
        mesh_block_id: Optional positive mesh-block id for the opened fracture
            interval.
        fracture_model: ``volumetric`` (default), ``fluid_filled``,
            ``linear_slip``, ``lower_dimensional_fluid`` (acoustic waves),
            ``lower_dimensional_viscous_fluid`` (viscous acoustic flow).
            Reduced selectors
            support Cartesian 2D/3D and axisymmetric 2D meshes.
        subdomain_name: Optional name for the generated material subdomain.
        constitutive: Reduced-fracture fluid and stiffness parameters:
            ``fluid_density`` (density), ``fluid_bulk_modulus`` (pressure),
            ``dynamic_viscosity`` (viscosity), ``leakoff`` (m/(Pa s)),
            ``normal_stiffness`` and ``tangential_stiffness`` (Pa/m), and the
            integer ``aperture_modes``. Values accept Pint quantities; bare
            numbers are read in the simulation's default units for their
            dimension (SI unless the project or simulation sets others).
        **kwargs: Extra serialized fracture fields.

    Raises:
        ValueError: If ``mesh_block_id`` is not positive or ``gap`` is not
            one-dimensional.
    """

    name: str
    gap: Property = field(default_factory=Property)
    physics: Optional[str] = None
    properties: Optional[dict] = None
    property_grid: Optional[xr.DataArray] = None
    property_units: Optional[Any] = None
    property_system: Optional[str] = None
    subdomain_name: Optional[str] = None
    mesh_block_id: Optional[int] = None
    fracture_model: str = "volumetric"
    constitutive: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: str,
        depth: Any,
        gap: Union[xr.DataArray, Mapping[str, Any], ArrayLike],
        *,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
        interface: bool = True,
        physics: Optional[str] = None,
        properties: Optional[dict] = None,
        property_grid: Optional[xr.DataArray] = None,
        property_units: Optional[Any] = None,
        property_system: Optional[str] = None,
        mesh_block_id: Optional[int] = None,
        subdomain_name: Optional[str] = None,
        fracture_model: str = "volumetric",
        constitutive: Optional[Mapping[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            interface=interface,
            depth=depth,
            grid=grid,
            units=units,
            system=system,
        )
        if fracture_model == "hydraulic":
            raise ValueError(
                "fracture_model='hydraulic' is disabled pending formulation and validation"
            )
        if fracture_model not in {
            "volumetric",
            "fluid_filled",
            "linear_slip",
            "lower_dimensional_fluid",
            "lower_dimensional_viscous_fluid",
        }:
            raise ValueError(f"Unsupported fracture_model: {fracture_model!r}")
        self.fracture_model = fracture_model
        self.constitutive = dict(constitutive or {})
        if self.constitutive and not self.is_reduced:
            raise ValueError("constitutive is only supported for reduced fractures")
        positive = {"fluid_density", "fluid_bulk_modulus", "dynamic_viscosity"}
        nonnegative = {"normal_stiffness", "tangential_stiffness", "leakoff"}
        assumed: Tuple[Tuple[str, str, Any], ...] = ()
        for key, value in self.constitutive.items():
            if key == "aperture_modes":
                if (
                    isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or not 1 <= float(value) <= 64
                    or float(value) != int(float(value))
                ):
                    raise ValueError(
                        "Fracture aperture_modes must be an integer between 1 and 64"
                    )
                self.constitutive[key] = int(float(value))
                continue
            if key not in positive | nonnegative:
                raise ValueError(f"Unknown fracture constitutive parameter: {key}")
            si_units = _CONSTITUTIVE_UNITS[key]
            assumed += _assumed_inputs((f"constitutive[{key!r}]", si_units, value))
            if isinstance(value, Mapping):
                value = Q_(value["value"], value["units"])
            magnitude = (
                _scalar_in_units(value, si_units, f"Fracture {key}")
                if is_quantity(value)
                else _scalar_in_units(value, "dimensionless", f"Fracture {key}")
            )
            if float(magnitude) < 0 or (key in positive and float(magnitude) == 0):
                raise ValueError(f"Invalid fracture {key}: {value}")
            # Pint values are kept in SI; bare values stay bare and are read in
            # the default units on export.
            self.constitutive[key] = (
                Q_(float(magnitude), si_units) if is_quantity(value) else float(value)
            )
        self._assumed_units = assumed
        if self.is_reduced and any(
            value is not None for value in (mesh_block_id, properties, physics)
        ):
            raise ValueError(
                "Reduced fractures use an interface domain, not a volume "
                "mesh_block_id, physics or material properties"
            )
        if self.is_reduced and "p_enrich" in kwargs:
            raise ValueError("Reduced fractures do not support volume p_enrich")
        if fracture_model == "fluid_filled":
            if mesh_block_id is None and properties is None:
                raise ValueError(
                    "fluid_filled fractures require acoustic material properties "
                    "or mesh_block_id"
                )
            if physics not in (None, "acoustic"):
                raise ValueError("fluid_filled fractures require acoustic physics")
            physics = "acoustic"
        self.mesh_block_id = None if mesh_block_id is None else int(mesh_block_id)
        if self.mesh_block_id is not None and self.mesh_block_id <= 0:
            raise ValueError("Fracture mesh_block_id must be positive")
        self.gap = self._coerce_gap(gap, grid=grid, units=units, system=system)
        self.physics = physics
        self.properties = copy.deepcopy(properties)
        self.property_grid = property_grid
        self.property_units = property_units
        self.property_system = property_system
        self.subdomain_name = subdomain_name
        self.extra = dict(kwargs)

    @property
    def is_reduced(self) -> bool:
        """Whether the aperture defines support without opening a volume."""
        return self.fracture_model in {
            "linear_slip",
            "lower_dimensional_fluid",
            "lower_dimensional_viscous_fluid",
        }

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "Fracture":
        """Deserialize a fracture surface from a solver payload.

        Args:
            data: Serialized fracture mapping containing ``depth`` and ``gap``.

        Returns:
            A ``Fracture`` with geometry and optional metadata restored.
        """

        payload = copy.deepcopy(dict(data))
        payload.pop("_type", None)
        payload.pop("type", None)
        constitutive = payload.get("constitutive")
        if isinstance(constitutive, Mapping):
            # The payload holds SI numbers (Sauce's constitutive contract).
            payload["constitutive"] = {
                key: (
                    Q_(value, _CONSTITUTIVE_UNITS[key])
                    if key in _CONSTITUTIVE_UNITS and not isinstance(value, Mapping)
                    else value
                )
                for key, value in constitutive.items()
            }
        return cls(
            name=payload.pop("name"),
            mesh_block_id=payload.pop("mesh_block_id", None),
            depth=payload.pop("depth"),
            gap=payload.pop("gap"),
            interface=payload.pop("interface", True),
            **payload,
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize fracture geometry, aperture, and optional mesh metadata.

        Args:
            ctx: Optional export context used for project-relative paths or
                HDF5-backed storage.

        Returns:
            Solver-ready fracture surface payload.
        """

        payload = {
            "_type": self.__class__.__name__,
            "name": self.name,
            "interface": self.interface,
            "depth": self._property_to_fs(self.depth, field="depth", ctx=ctx),
            "gap": self._property_to_fs(self.gap, field="gap", ctx=ctx),
        }
        if self.fracture_model != "volumetric":
            payload["fracture_model"] = self.fracture_model
        if self.constitutive:
            payload["constitutive"] = {
                key: (
                    value if key == "aperture_modes" else _constitutive_si(key, value)
                )
                for key, value in self.constitutive.items()
            }
        if self.mesh_block_id is not None:
            payload["mesh_block_id"] = self.mesh_block_id
        return merge_extra(payload, self.extra, "Fracture")

    @staticmethod
    def _coerce_gap(
        value: Union[Property, xr.DataArray, Mapping[str, Any], ArrayLike],
        *,
        grid: Optional[xr.DataArray] = None,
        units: Optional[Any] = None,
        system: Optional[str] = None,
    ) -> Property:
        if isinstance(value, Property):
            prop = copy.deepcopy(value)
        elif isinstance(value, Mapping) and {"dims", "data"}.issubset(value):
            prop = Property(_inline_dataarray_from_fs(value))
        else:
            prop = Property(cast(Any, value), grid=grid, units=units, system=system)
        if prop.darr is not None and not prop.is_constant:
            if prop.darr.ndim not in (1, 2):
                raise ValueError("Fracture gap must be a profile or a surface map")
            if prop.darr.ndim == 2 and set(prop.darr.dims) != {"x", "y"}:
                raise ValueError("Fracture gap maps require horizontal x and y axes")
        return prop

    def _property_to_fs(
        self,
        prop: Property,
        *,
        field: str,
        ctx: Optional[ExportContext] = None,
    ) -> Dict[str, Any]:
        ctx = ctx or ExportContext()
        dataset = f"inputs/model/surfaces/{self.name}/{field}"
        use_store = getattr(ctx, "store", None) is not None
        if (
            prop.darr is not None
            and not prop.is_constant
            and prop.file_path is None
            and not use_store
        ):
            data = _with_axis_units(_dataarray_with_property_metadata(prop))
            return _with_default_length(_inline_dataarray_to_fs(data))
        file = None
        if not prop.is_constant and not use_store and ctx.path is not None:
            file = ctx.path / f"{self.name}_{field}.bin"
        return _with_default_length(prop.to_fs(ctx=ctx, file=file, dataset=dataset))


def _with_default_length(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Give a depth or gap payload without units the default length."""

    if "expr" not in payload and not payload.get("units"):
        payload["units"] = default_units("length")
    return payload


def _is_fracture_surface_payload(data: Mapping[str, Any]) -> bool:
    type_name = data.get("_type", data.get("type"))
    return "gap" in data or str(type_name).lower() in {
        "fracture",
        "fracture_surface",
        "fracturesurface",
    }


def _model_surface_from_fs(data: Mapping[str, Any]) -> Union[SimpleSurface, Fracture]:
    return (
        Fracture.from_fs(data)
        if _is_fracture_surface_payload(data)
        else SimpleSurface.from_fs(data)
    )
