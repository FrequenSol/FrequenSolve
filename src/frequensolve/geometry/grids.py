"""Grid definitions for regular coordinate sampling and wavefield outputs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Mapping, Optional, Tuple, Union, cast

import numpy as np
import xarray as xr

from frequensolve.geometry.frame import _axis_dimension, _frame_of, _unit_dimension
from frequensolve.units import UnitInputs, default_units, is_quantity, unit_expression
from frequensolve.util.class_registry import class_registry, register_class
from frequensolve.util.mixins import TypeTaggedMixin

__all__ = ["Grid", "CartesianGrid"]


def _grid_tolerance(x: np.ndarray, spacing: float) -> float:
    """Allow float32 coordinate rounding up to half a percent of a cell."""
    extent = max(abs(float(x[0])), abs(float(x[-1])))
    # Coordinate storage and a subsequent unit conversion can each round.
    rounding = 2 * extent * float(np.finfo(np.float32).eps)
    if not spacing:
        return max(1.0e-12, rounding)
    return max(spacing * 1.0e-5, min(spacing * 0.005, rounding))


def _uniform_step(x: np.ndarray, name: str) -> float:
    """Check deviations from a line, so rounding of adjacent differences cancels."""
    step = float(x[-1] - x[0]) / (len(x) - 1)
    if (
        not step
        or not np.all(np.diff(x) * np.sign(step) > 0)
        or np.max(np.abs(x - np.linspace(x[0], x[-1], len(x))))
        > _grid_tolerance(x, abs(step))
    ):
        raise ValueError(f"{name} must be uniformly sampled")
    return step


@register_class
@dataclass
class Grid(TypeTaggedMixin, ABC):
    """Abstract base class for solver grid descriptions."""

    @abstractmethod
    def get_coords(self, slices: Optional[List[slice]] = None) -> np.ndarray:
        """Return coordinates for all grid points or a sliced subset.

        Args:
            slices: Optional slice per grid dimension.

        Returns:
            Array of coordinate rows.
        """
        pass

    @abstractmethod
    def generate_coords(
        self, slices: Optional[List[slice]] = None
    ) -> Generator[List[np.float64], None, None]:
        """Generates coordinates for all grid points or a subset defined by slices.

        Args:
           slices: Optional list of slice objects defining index ranges for each dimension.
              If None, generates coordinates for all points. Length must match grid dimensions.

        Yields:
           np.ndarray: Coordinates for each grid point.
        """
        pass

    @abstractmethod
    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the grid to a solver payload.

        Args:
            ctx: Optional export context.

        Returns:
            JSON-compatible grid payload.
        """
        pass

    @classmethod
    def from_fs(cls, data: Mapping[Any, Any]) -> "Grid":
        """Deserialize a registered grid payload.

        Args:
            data: Serialized grid mapping containing ``_type``.

        Returns:
            Concrete ``Grid`` subclass.
        """

        return cls.dispatch_from_fs(data, class_registry)


def _default_dims(count: int) -> List[str]:
    return {1: ["x"], 2: ["x", "z"], 3: ["x", "y", "z"]}.get(count, [])


def _quantity_items(values: Any) -> List[Any]:
    """Split one bounds or spacing argument into per-dimension items."""

    if is_quantity(values):
        magnitude = np.asarray(values.magnitude)
        if magnitude.ndim == 0:
            return [values]
        return [values[index] for index in range(magnitude.shape[0])]
    if isinstance(values, (list, tuple, np.ndarray)):
        return list(values)
    return [] if values is None else [values]


# ----------------------------------------------------------------------
# Cartesian Grid
# ----------------------------------------------------------------------
@register_class
@dataclass(init=False)
class CartesianGrid(UnitInputs, Grid):
    """Uniform Cartesian grid for receivers, wavefields, and inversion images.

    Args:
        coords: Named one-dimensional coordinate vectors, e.g.
            ``CartesianGrid(coords={"x": x, "z": z})`` or ``CartesianGrid(x=x, z=z)``.
            Vectors must increase uniformly. Pass xarray coordinates directly
            to reuse their labels and units. Plain values use ``units``.
        n: Number of points along each grid dimension.
        x0: Lower coordinate bound for each dimension.
        x1: Upper coordinate bound for each dimension. If omitted, it is
            derived from ``x0``, ``n``, and ``dx``.
        dx: Grid spacing for each dimension. If omitted, it is derived from
            ``x0``, ``x1``, and ``n``.
        dims: Optional xarray dimension names. Defaults to ``["x"]``,
            ``["x", "z"]``, or ``["x", "y", "z"]``.
        units: Optional coordinate units for plain ``x0``/``x1``/``dx``
            values, either one unit or one per dimension (``None`` entries are
            bare). One unit applies to the dimensions it fits: angle axes of
            a cylindrical, spherical or geographic ``system`` (``theta``,
            ``lon``, ...) take angle units, every other axis length units.
            Pint quantities are converted to these units; without them, each
            dimension keeps the units of its first quantity and they are
            recorded here, and plain values beside a quantity of the same
            dimension share its units. Bare dimensions are written in the
            simulation's default length (metres unless the project or
            simulation sets another), or on angle axes in the system's
            ``angle_units`` or the default angle (degrees).
        system: Optional coordinate-system name.
    """

    _unit_inputs = {"x0": "length", "x1": "length"}

    n: List[int] = field(default_factory=list)
    x0: List[float] = field(default_factory=list)
    x1: List[float] = field(default_factory=list)
    dx: List[float] = field(default_factory=list)
    dims: List[str] = field(default_factory=list)
    units: Optional[Union[str, List[Optional[str]]]] = None
    system: Optional[str] = None

    def __init__(
        self,
        n: Optional[List[int]] = None,
        x0: Optional[List[float]] = None,
        x1: Optional[List[float]] = None,
        dx: Optional[List[float]] = None,
        dims: Optional[List[str]] = None,
        units: Optional[Union[str, List[Optional[str]]]] = None,
        system: Optional[str] = None,
        *,
        coords: Optional[Mapping[str, Any]] = None,
        **axes: Any,
    ) -> None:
        self.system = system
        self.units = units
        self.dims = [] if dims is None else list(dims)
        if coords is not None or axes:
            if coords is not None and axes:
                raise ValueError("Use either coords or named coordinate vectors")
            if any(arg is not None for arg in (n, x0, x1, dx)):
                raise ValueError("Coordinate vectors already define n, x0, x1 and dx")
            self._init_coords(axes if coords is None else coords)
        else:
            self.n = [] if n is None else list(n)
            self.x0 = [] if x0 is None else list(x0)
            self.x1 = [] if x1 is None else list(x1)
            self.dx = [] if dx is None else list(dx)
        self.__post_init__()

    def _init_coords(self, coords: Mapping[str, Any]) -> None:
        """Reduce named vectors to a compact grid without allocating an image."""
        from frequensolve.units import is_quantity, unit_expression, ureg

        if not 1 <= len(coords) <= 3 or any(
            not isinstance(d, str) or not d for d in coords
        ):
            raise ValueError("Supply one to three named grid axes")
        if not self.dims:
            self.dims = list(coords)
            for order in (("x", "z"), ("x", "y", "z"), ("r", "z")):
                if set(order) == set(coords):
                    self.dims = list(order)
        if len(self.dims) != len(coords) or set(self.dims) != set(coords):
            raise ValueError("Grid dimensions must match the coordinate names")
        self.n, self.x0, self.x1, self.dx = [], [], [], []
        # Plain axes inherit the common grid unit, even if the first labeled
        # coordinate follows them in the mapping.
        common: Dict[str, str] = {}
        for d in self.dims:
            a = coords[d]
            if isinstance(a, tuple) and a and isinstance(a[0], str):
                a = xr.DataArray(xr.Variable(*a))
            if isinstance(a, xr.DataArray):
                if a.dims != (d,):
                    raise ValueError(f"Expected a one-dimensional coordinate on {d}")
                unit = a.attrs.get("units")
                a = a.data
                if unit and not is_quantity(a):
                    a = ureg.Quantity(a, unit)
            # Keep angular and length axes separate. Let _absorb_quantities
            # handle explicit per-axis units for both construction paths.
            unit = None
            if is_quantity(a):
                key = _axis_dimension(self.system, d)
                unit = common.setdefault(key, unit_expression(a.units))
                a = a.to(unit).magnitude
            if np.iscomplexobj(a):
                raise ValueError(f"Grid axis {d} must be real")
            x = np.asarray(a, dtype=float)
            if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
                raise ValueError(f"Grid axis {d} requires at least two finite values")
            if x[-1] <= x[0]:
                raise ValueError(
                    f"Grid axis {d} must be increasing and uniformly spaced"
                )
            step = _uniform_step(x, f"Grid axis {d}")
            self.n.append(len(x))
            self.x0.append(
                float(x[0]) if unit is None else ureg.Quantity(float(x[0]), unit)
            )
            self.x1.append(
                float(x[-1]) if unit is None else ureg.Quantity(float(x[-1]), unit)
            )
            self.dx.append(
                float(step) if unit is None else ureg.Quantity(float(step), unit)
            )

    @property
    def coords(self) -> xr.Coordinates:
        """Named one-dimensional coordinates, without a dense data variable."""
        dims = self._axis_names(len(self.n))
        given: List[Optional[str]]
        if isinstance(self.units, (list, tuple)):
            given = list(self.units)
        else:
            fits = _unit_dimension(self.units) if self.units is not None else None
            given = [
                self.units if fits == dimension else None
                for dimension in self._axis_dimensions(len(dims))
            ]
        return xr.Coordinates(
            {
                dim: (
                    dim,
                    np.linspace(self.x0[i], self.x1[i], self.n[i]),
                    {"units": given[i]} if i < len(given) and given[i] else {},
                )
                for i, dim in enumerate(dims)
            }
        )

    def __post_init__(self) -> None:
        """Derive missing spacing, endpoint, count, and default dimension names."""

        self._absorb_quantities()
        if len(self.x1) == 0:
            self.x1 = [x0 + (n - 1) * dx for x0, n, dx in zip(self.x0, self.n, self.dx)]
        elif len(self.dx) == 0:
            self.dx = [
                (x1 - x0) / (n - 1) for x0, x1, n in zip(self.x0, self.x1, self.n)
            ]
        elif len(self.n) == 0:
            self.n = [
                int((x1 - x0) / dx + 1) for x0, x1, dx in zip(self.x0, self.x1, self.dx)
            ]

        if len(self.dims) == 0:
            if len(self.n) == 1:
                self.dims = ["x"]
            elif len(self.n) == 2:
                self.dims = ["x", "z"]
            elif len(self.n) == 3:
                self.dims = ["x", "y", "z"]

    def _axis_names(self, count: int) -> List[str]:
        return list(self.dims) if len(self.dims) == count else _default_dims(count)

    def _axis_dimensions(self, count: int) -> List[str]:
        """Return ``"angle"``/``"length"`` per axis, from the grid's system."""

        names = self._axis_names(count)
        if len(names) != count:
            return ["length"] * count
        return [_axis_dimension(self.system, name) for name in names]

    def _absorb_quantities(self) -> None:
        """Store Pint bounds and spacing as plain values with recorded units."""

        if isinstance(self.units, (list, tuple)):
            self.units = [
                None if units is None else unit_expression(units)
                for units in self.units
            ]
        elif self.units is not None:
            self.units = unit_expression(self.units)
        columns = {
            name: _quantity_items(getattr(self, name)) for name in ("x0", "x1", "dx")
        }
        if not any(is_quantity(item) for items in columns.values() for item in items):
            return
        count = max(len(items) for items in columns.values())
        dimensions = self._axis_dimensions(count)
        names = self._axis_names(count) or [str(k) for k in range(count)]
        if isinstance(self.units, list):
            if len(self.units) != count:
                raise ValueError(
                    f"CartesianGrid units has {len(self.units)} entries for "
                    f"{count} dimensions"
                )
            axis_units: List[Optional[str]] = list(self.units)
        else:
            # One unit applies to the axes of its dimension.
            fits = _unit_dimension(self.units) if self.units is not None else None
            axis_units = [
                self.units if fits == dimension else None for dimension in dimensions
            ]
        for axis in range(count):
            if axis_units[axis] is not None:
                continue
            for items in columns.values():
                if axis < len(items) and is_quantity(items[axis]):
                    axis_units[axis] = unit_expression(items[axis].units)
                    break
        for axis in range(count):
            # Plain values beside a quantity of their dimension share its units.
            if axis_units[axis] is None:
                axis_units[axis] = next(
                    (
                        units
                        for units, dimension in zip(axis_units, dimensions)
                        if units is not None and dimension == dimensions[axis]
                    ),
                    None,
                )
        for axis, units in enumerate(axis_units):
            if units is not None and _unit_dimension(units) != dimensions[axis]:
                raise ValueError(
                    f"CartesianGrid units {units!r} do not fit {dimensions[axis]} "
                    f"axis {names[axis]!r}"
                )
        for name, items in columns.items():
            if items:
                setattr(
                    self,
                    name,
                    [
                        (
                            float(item.to(axis_units[axis]).magnitude)
                            if is_quantity(item)
                            else item
                        )
                        for axis, item in enumerate(items)
                    ],
                )
        self.units = (
            axis_units[0]
            if len(set(axis_units)) == 1 and axis_units[0] is not None
            else axis_units
        )

    def _unitless_inputs(self, defaults: Any) -> Any:
        """Report bare bounds, angle axes apart in the default angle."""

        from frequensolve.units import _as_unit_defaults, _is_unitless

        defaults = _as_unit_defaults(defaults)
        count = len(self.n) or len(self.x0)
        dimensions = self._axis_dimensions(count)
        given = (
            list(self.units) if isinstance(self.units, list) else [self.units] * count
        )
        frame = _frame_of(self.system)
        for name in ("x0", "x1"):
            values = list(getattr(self, name) or [])
            for dimension in ("length", "angle"):
                bare = [
                    value
                    for value, units, dim in zip(values, given, dimensions)
                    if dim == dimension and units is None
                ]
                if not bare or not _is_unitless(bare):
                    continue
                if dimension == "angle" and frame is not None and frame.angle_units:
                    continue
                label = name if dimension == "length" else f"{name} (angles)"
                yield label, defaults.unit_for(dimension), bare

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CartesianGrid):
            return NotImplemented
        g1 = np.array([self.x0, self.x1, self.n])
        g2 = np.array([other.x0, other.x1, other.n])
        return bool(np.allclose(g1, g2))

    def get_coords(self, slices: Optional[List[slice]] = None) -> np.ndarray:
        """Gets coordinates for all grid points or a subset defined by slices.

        Args:
           slices (Optional[List[slice]]): List of slice objects defining index ranges for each dimension.
              If None, returns coordinates for all points. Length must match grid dimensions.

        Returns:
           np.ndarray: Array of coordinate points [x,y] or [x,y,z] for each grid point.
              Returns empty array if grid dimensions are not 2 or 3.
        """
        if len(self.n) == 1:
            return np.array([np.linspace(self.x0[0], self.x1[0], self.n[0])])

        elif len(self.n) == 2:
            x = np.linspace(self.x0[0], self.x1[0], self.n[0])
            y = np.linspace(self.x0[1], self.x1[1], self.n[1])
            if slices is not None:
                x = x[slices[0]]
                y = y[slices[1]]
            return np.array([[y_, x_] for y_ in y for x_ in x])

        elif len(self.n) == 3:
            x = np.linspace(self.x0[0], self.x1[0], self.n[0])
            y = np.linspace(self.x0[1], self.x1[1], self.n[1])
            z = np.linspace(self.x0[2], self.x1[2], self.n[2])
            if slices is not None:
                x = x[slices[0]]
                y = y[slices[1]]
                z = z[slices[2]]
            return np.array([[z_, y_, x_] for z_ in z for y_ in y for x_ in x])
        else:
            raise ValueError("Grid must have 1, 2, or 3 dimensions")

    def as_xarray(self) -> xr.DataArray:
        """Convert the grid to an xarray coordinate template.

        Returns:
            ``xarray.DataArray`` with dimensions and coordinate vectors but no
            data variable.

        Raises:
            ValueError: If the grid dimension is not 1, 2, or 3.
        """
        if not 1 <= len(self.n) <= 3:
            raise ValueError("Grid must have 1, 2, or 3 dimensions")
        return xr.DataArray(
            dims=self._axis_names(len(self.n))[::-1],
            coords=self.coords,
            attrs={"system": self.system} if self.system else None,
        )

    @classmethod
    def from_xarray(cls, xarr: "xr.DataArray") -> "CartesianGrid":
        """Create a Cartesian grid from an xarray coordinate template.

        Args:
            xarr: Data array whose coordinates define a uniform Cartesian grid.

        Returns:
            ``CartesianGrid`` matching the xarray coordinates.

        Raises:
            ValueError: If any xarray coordinate is not uniformly spaced.
        """

        coords = xarr.coords
        dims = cast(List[str], list(reversed(xarr.dims)))

        n = [coords[dim].size for dim in dims]
        x0 = [float(coords[dim].values.min()) for dim in dims]
        x1 = [float(coords[dim].values.max()) for dim in dims]
        # Coordinate units and the system travel with the grid.
        axis_units = [coords[dim].attrs.get("units") or None for dim in dims]
        units: Any = None
        if any(axis_units):
            units = axis_units[0] if len(set(axis_units)) == 1 else list(axis_units)
        system = xarr.attrs.get("system") or xarr.attrs.get("coord_system")

        grid = cls(n=n, x0=x0, x1=x1, dims=dims, units=units, system=system)

        for i, dim in enumerate(dims):
            if len(coords[dim]) > 1:
                coords2 = np.linspace(grid.x0[i], grid.x1[i], grid.n[i])
                if not np.allclose(coords2, coords[dim].values):
                    raise ValueError(
                        f"Grid coordinates do not align with xarray coordinates for {dim}"
                    )
        return grid

    @property
    def dimension(self) -> int:
        """Return the number of grid dimensions."""

        return len(self.n)

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return the xarray-style array shape for this grid."""

        return tuple(self.n[::-1])

    # TODO: indexing below is confusing to align with fortran definition, should be changed
    def generate_coords(
        self, slices: Optional[List[slice]] = None
    ) -> Generator[List[np.float64], None, None]:
        """Generates coordinates for all grid points or a subset defined by slices.

        Args:
           slices (Optional[List[slice]]): List of slice objects defining index ranges for each dimension.
              If None, yields coordinates for all points. Length must match grid dimensions.

        Yields:
           Generator[float]: Coordinate point for each grid point.
        """
        if len(self.n) == 1:
            x = np.linspace(self.x0[0], self.x1[0], self.n[0])
            if slices is not None:
                x = x[slices[0]]
            for x_ in x:
                yield [x_]

        elif len(self.n) == 2:
            x = np.linspace(self.x0[0], self.x1[0], self.n[0])
            y = np.linspace(self.x0[1], self.x1[1], self.n[1])
            if slices is not None:
                x = x[slices[0]]
                y = y[slices[1]]

            for y_ in y:
                for x_ in x:
                    yield [y_, x_]

        elif len(self.n) == 3:
            x = np.linspace(self.x0[0], self.x1[0], self.n[0])
            y = np.linspace(self.x0[1], self.x1[1], self.n[1])
            z = np.linspace(self.x0[2], self.x1[2], self.n[2])
            if slices is not None:
                x = x[slices[0]]
                y = y[slices[1]]
                z = z[slices[2]]
            for z_ in z:
                for y_ in y:
                    for x_ in x:
                        yield [z_, y_, x_]
        else:
            raise ValueError("Grid must have 1, 2, or 3 dimensions")

    def to_fs(self, ctx: Any = None) -> Dict[str, Any]:
        """Serialize the grid to a solver payload.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible grid payload.
        """
        return {
            "_type": self.__class__.__name__,
            "dims": self.dims,
            "n": self.n,
            "x0": self.x0,
            "x1": self.x1,
            "dx": self.dx,
            **({"units": units} if (units := self._export_units()) else {}),
            **({"system": self.system} if self.system is not None else {}),
        }

    def _units_by_axis(self, simulation: Any = None) -> Dict[str, str]:
        """Return each axis unit as it would be exported for this simulation."""
        from frequensolve.units import simulation_unit_defaults, using_unit_defaults

        with using_unit_defaults(simulation_unit_defaults(simulation)):
            units = self._export_units()
        if isinstance(units, str):
            return dict.fromkeys(self.dims, units)
        return dict(zip(self.dims, units))

    def _export_units(self) -> Any:
        """Return the units written for the grid axes.

        Bare axes take their default (the system's ``angle_units`` or the
        default angle on angle axes, the default length elsewhere). A grid
        with angle axes writes one unit per axis.
        """

        count = len(self.dims) or len(self.n)
        dimensions = self._axis_dimensions(count)
        names = self._axis_names(count)
        frame = _frame_of(self.system)
        given: List[Optional[str]]
        if isinstance(self.units, (list, tuple)):
            given = list(self.units)
            if len(given) != count:
                raise ValueError(
                    f"CartesianGrid units has {len(given)} entries for {count} "
                    "dimensions"
                )
        else:
            fits = _unit_dimension(self.units) if self.units is not None else None
            given = [
                self.units if fits == dimension else None for dimension in dimensions
            ]
            if self.units is not None and fits not in dimensions:
                raise ValueError(
                    f"CartesianGrid units {self.units!r} fit no axis of {names}"
                )
        out = []
        for units, dimension, name in zip(given, dimensions, names):
            if units is None:
                if dimension == "angle" and frame is not None:
                    units = frame.bare_angle_units()
                else:
                    units = default_units(dimension)
            elif _unit_dimension(units) != dimension:
                raise ValueError(
                    f"CartesianGrid units {units!r} do not fit {dimension} axis "
                    f"{name!r}"
                )
            out.append(unit_expression(units))
        if isinstance(self.units, (list, tuple)) or "angle" in dimensions:
            return out
        return out[0]

    @classmethod
    def from_fs(cls, data: Mapping[Any, Any]) -> "CartesianGrid":
        """Create a Cartesian grid from a solver payload.

        Args:
            data: Serialized Cartesian grid mapping.

        Returns:
            New ``CartesianGrid`` instance.
        """
        dims: List[str]
        if "dims" in data:
            dims = cast(List[str], data["dims"])
        else:
            if len(data["n"]) == 1:
                dims = ["x"]
            elif len(data["n"]) == 2:
                dims = ["x", "z"]
            elif len(data["n"]) == 3:
                dims = ["x", "y", "z"]
            else:
                raise ValueError("Grid must have 1, 2, or 3 dimensions")
        return cls(
            n=data["n"],
            x0=data["x0"],
            x1=data["x1"],
            dx=data.get("dx", []),
            dims=dims,
            units=data.get("units"),
            system=data.get("system"),
        )
