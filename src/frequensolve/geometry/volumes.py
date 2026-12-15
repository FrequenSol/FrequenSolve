"""Constructive solid geometry in physical Cartesian coordinates.

Bare lengths are in a primitive's ``units``, else in the simulation's default
length (metres unless the project or simulation sets another). They are read
when the geometry is used (exported, sectioned or checked), so a project's
default reaches primitives built before the simulation.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from frequensolve.units import _assumed_inputs, default_units, is_quantity, ureg

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from xarray import DataArray

    from frequensolve.model.implicit_geometry import ImplicitSurface

_FloatArray = NDArray[np.float64]
_Bounds = tuple[_FloatArray, _FloatArray]
_RegisterSurface = Callable[["ImplicitSurface"], str]


def _length(
    value: Any, units: Any, shape: tuple[int, ...] | None = None
) -> _FloatArray:
    """Convert a scalar, coordinate array, or sequence of quantities to metres.

    Bare numbers are in ``units``, or in the default length in effect when
    ``units`` is None.
    """
    units = default_units("length") if units is None else units
    if hasattr(value, "to"):
        data = np.asarray(value.to("m").magnitude, dtype=float)
    elif isinstance(value, (list, tuple)) and any(hasattr(v, "to") for v in value):
        data = np.array([_length(v, units, ()) for v in value])
    else:
        data = (
            np.asarray(value, dtype=float) * ureg.Quantity(1, units).to("m").magnitude
        )
    if (shape is not None and data.shape != shape) or not np.isfinite(data).all():
        raise ValueError(f"Expected finite lengths with shape {shape}")
    return data


def _direction(value: str | ArrayLike) -> _FloatArray:
    if isinstance(value, str):
        if value not in ("x", "y", "z"):
            raise ValueError("Axis must be x, y or z")
        value = np.eye(3)["xyz".index(value)]
    vector = np.asarray(value, dtype=float)
    if (
        vector.shape != (3,)
        or not np.isfinite(vector).all()
        or np.linalg.norm(vector) == 0
    ):
        raise ValueError("Direction must be a finite, nonzero three-vector")
    return vector / np.linalg.norm(vector)


def _bare_lengths(
    units: Any, *inputs: tuple[str, Any]
) -> tuple[tuple[str, str, Any], ...]:
    """Return the inputs given as bare numbers, read in the default length."""
    if units is not None:
        return ()
    return _assumed_inputs(*((name, "length", value) for name, value in inputs))


def _has_quantity(value: Any) -> bool:
    return is_quantity(value) or (
        isinstance(value, (list, tuple)) and any(is_quantity(v) for v in value)
    )


def _native(value: Any, units: Any, shape: tuple[int, ...] | None = None) -> Any:
    """Return lengths in metres when their units are known, else bare as given.

    Used to name surfaces: bare inputs keep their numbers, so primitives that
    coincide under every default length share one surface.
    """
    if units is not None or _has_quantity(value):
        return [_length(value, units or "m", shape).tolist(), "m"]
    data = np.asarray(value, dtype=float)
    if (shape is not None and data.shape != shape) or not np.isfinite(data).all():
        raise ValueError(f"Expected finite lengths with shape {shape}")
    return [data.tolist(), None]


def _geometry_surface_class() -> type:
    from frequensolve.model.implicit_geometry import ImplicitSurface

    class _GeometrySurface(ImplicitSurface):
        """Implicit surface of a primitive, written in metres when exported.

        ``fields`` holds the primitive's lengths as authored (metres, or bare
        numbers in the default length); ``to_fs`` resolves them then.
        """

        def __init__(self, name: str, kind: str, fields: dict, owner: Any) -> None:
            super().__init__(name, kind, fields)
            self._owner = owner

        def to_fs(self, ctx: Any = None) -> dict[str, Any]:
            return {"_type": self.type, "name": self.name, **self._owner._fields()}

        def __reduce__(self) -> Any:
            return (
                _rebuild_geometry_surface,
                (self.name, self.type, self.fields, self._owner, self._assumed_units),
            )

    return _GeometrySurface


_GEOMETRY_SURFACE: list[type] = []


def _geometry_surface(
    name: str, kind: str, fields: dict, owner: Any
) -> ImplicitSurface:
    if not _GEOMETRY_SURFACE:
        _GEOMETRY_SURFACE.append(_geometry_surface_class())
    return _GEOMETRY_SURFACE[0](name, kind, fields, owner)


def _rebuild_geometry_surface(
    name: str, kind: str, fields: dict, owner: Any, assumed: Any
) -> ImplicitSurface:
    surface = _geometry_surface(name, kind, fields, owner)
    surface._assumed_units = assumed
    return surface


def _surface(
    kind: str,
    name: str | None,
    fields: dict[str, Any],
    assumed: tuple[tuple[str, str, Any], ...] = (),
    owner: Any = None,
) -> ImplicitSurface:
    from frequensolve.model.implicit_geometry import ImplicitSurface

    if name is None:
        # Identical implicit boundaries (including shared end planes) get one registry entry.
        digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
        name = f"{kind}_{digest[:16]}"
    if not isinstance(name, str) or not name or any(c.isspace() for c in name):
        raise ValueError("Surface names must be nonempty and contain no spaces")
    if owner is None:
        surface = ImplicitSurface(name, kind, fields)
    else:
        surface = _geometry_surface(name, kind, fields, owner)
    # check_units reports the lengths the user gave without units.
    surface._assumed_units = assumed
    return surface


class Line:
    """An oriented axis through an origin. Distances along it increase in direction.

    Bare lengths are in ``units``, else in the default length (metres unless
    the project or simulation sets another).
    """

    def __init__(
        self,
        origin: Any = (0, 0, 0),
        direction: str | ArrayLike = "x",
        *,
        units: Any = None,
    ) -> None:
        self.units = units
        self._bare = _bare_lengths(units, ("origin", origin))
        self._origin = origin
        self._origin_native = _native(origin, units, (3,))
        self.direction = _direction(direction)

    @property
    def origin(self) -> _FloatArray:
        """Origin in metres, bare inputs read in the default length in effect."""
        return _length(self._origin, self.units, (3,))


class Volume:
    """A volume that can be combined, assigned to a region, or sectioned."""

    def __and__(self, other: Volume) -> Volume:
        return _Boolean("intersection", self, other)

    def __or__(self, other: Volume) -> Volume:
        return _Boolean("union", self, other)

    def __sub__(self, other: Volume) -> Volume:
        return _Boolean("difference", self, other)

    def __bool__(self) -> bool:
        raise TypeError("Combine volumes with &, | and -")

    def section(self, plane: Plane) -> _Section:
        """Intersect with a physical plane for inspection before meshing."""
        if not isinstance(plane, Plane):
            raise TypeError("section requires a geometry.Plane")
        return _Section(self, plane)

    if TYPE_CHECKING:

        def _compile(self, register: _RegisterSurface) -> dict[str, Any]: ...
        def _field(self, points: _FloatArray, tol: float = 0.0) -> _FloatArray: ...
        def _bounds(self) -> _Bounds: ...


class _Boolean(Volume):
    def __init__(self, operation: str, a: Volume, b: Volume) -> None:
        if not isinstance(b, Volume):
            raise TypeError("Boolean operations require volumes on both sides")
        self.operation, self.a, self.b = operation, a, b

    def _compile(self, register: _RegisterSurface) -> dict[str, Any]:
        a, b = self.a._compile(register), self.b._compile(register)
        return {"_type": self.operation, "a": a, "b": b}

    def _field(self, points: _FloatArray, tol: float = 0.0) -> _FloatArray:
        a, b = self.a._field(points, tol), self.b._field(points, tol)
        if self.operation == "union":
            return np.minimum(a, b)
        return np.maximum(a, -b if self.operation == "difference" else b)

    def _bounds(self) -> _Bounds:
        a, b = self.a._bounds(), self.b._bounds()
        if self.operation == "difference":
            return a
        if self.operation == "union":
            return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
        return np.maximum(a[0], b[0]), np.minimum(a[1], b[1])


class _HalfSpace(Volume):
    def __init__(self, surface: _OrientedSurface | Cylinder, sign: int) -> None:
        self.surface, self.sign = surface, sign

    def _compile(self, register: _RegisterSurface) -> dict[str, Any]:
        name = register(self.surface._surface)
        sign = self.sign * self.surface._native_sign
        return {"surface": name} if sign == 1 else {"surface": name, "sign": -1}

    def _bounds(self) -> _Bounds:
        return self.surface._halfspace_bounds(self.sign)

    def _field(self, points: _FloatArray, tol: float = 0.0) -> _FloatArray:
        return self.sign * self.surface._field(points) - tol


class _NamedSurface:
    _surface: ImplicitSurface
    _native_sign: int

    @property
    def boundary(self) -> str:
        """Name of the exposed mesh boundary on this surface."""
        return self._surface.name


class _OrientedSurface(_NamedSurface):
    if TYPE_CHECKING:

        def _halfspace_bounds(self, sign: int) -> _Bounds: ...
        def _field(self, points: _FloatArray) -> _FloatArray: ...

    @property
    def negative(self) -> Volume:
        """Half-space on the negative side of the oriented surface."""
        return _HalfSpace(self, 1)

    @property
    def positive(self) -> Volume:
        """Half-space on the positive side of the oriented surface."""
        return _HalfSpace(self, -1)


class Plane(_OrientedSurface):
    """An oriented plane. Its negative half-space lies opposite the normal.

    Bare lengths are in ``units``, else in the default length (metres unless
    the project or simulation sets another).
    """

    def __init__(
        self,
        point: Any = (0, 0, 0),
        normal: str | ArrayLike = "z",
        *,
        name: str | None = None,
        units: Any = None,
    ) -> None:
        self.units = units
        bare = _bare_lengths(units, ("point", point))
        self._point = point
        native, native_units = _native(point, units, (3,))
        self.normal = _direction(normal)
        # An unnamed plane shared by adjacent solids can have opposite outward normals
        # and different points on it. Give both half-spaces the same native surface.
        dominant = int(np.argmax(abs(self.normal)))
        self._native_sign = 1 if self.normal[dominant] > 0 else -1
        p0, n = self._plane_fields(np.asarray(native))
        self._surface = _surface(
            "plane",
            name,
            dict(p0=p0, n=n, units=native_units),
            bare,
            owner=self,
        )

    @property
    def point(self) -> _FloatArray:
        """A point on the plane in metres (bare inputs in the default length)."""
        return _length(self._point, self.units, (3,))

    def _plane_fields(self, point: _FloatArray) -> tuple[list, list]:
        n = self._native_sign * self.normal
        origin = n * (n @ point)
        n[n == 0] = 0.0
        origin[origin == 0] = 0.0
        return origin.tolist(), n.tolist()

    def _fields(self) -> dict[str, Any]:
        p0, n = self._plane_fields(self.point)
        return dict(p0=p0, n=n, units="m")

    def _halfspace_bounds(self, sign: int) -> _Bounds:
        lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
        axes = np.flatnonzero(self.normal)
        if axes.size == 1:
            axis = axes[0]
            bound = hi if sign * self.normal[axis] > 0 else lo
            bound[axis] = self.point[axis]
        return lo, hi

    def _field(self, points: _FloatArray) -> _FloatArray:
        return (points - self.point) @ self.normal


class Cylinder(_NamedSurface, Volume):
    """A cylindrical wall extending along a line. The cylinder as a volume is its interior."""

    _native_sign = 1

    def __init__(
        self,
        *,
        axis: Line | str | ArrayLike,
        radius: Any,
        name: str | None = None,
        units: Any = None,
    ) -> None:
        self.axis = axis if isinstance(axis, Line) else Line(direction=axis)
        units = units or self.axis.units
        self._units = units
        bare = tuple(("center", u, v) for _, u, v in self.axis._bare)
        bare += _bare_lengths(units, ("radius", radius))
        self._radius = radius
        native_radius = _native(radius, units, ())
        if native_radius[0] <= 0:
            raise ValueError("Cylinder requires a positive radius")
        self._surface = _surface(
            "cylinder",
            name,
            dict(
                center=self.axis._origin_native,
                axis=self.axis.direction.tolist(),
                radius=native_radius,
            ),
            bare,
            owner=self,
        )

    @property
    def radius(self) -> float:
        """Radius in metres (a bare radius in the default length)."""
        return float(_length(self._radius, self._units, ()))

    def _fields(self) -> dict[str, Any]:
        return dict(
            center=self.axis.origin.tolist(),
            axis=self.axis.direction.tolist(),
            radius=self.radius,
            units="m",
        )

    @property
    def inside(self) -> Cylinder:
        """Volume within the given radius of the axis."""
        return self

    @property
    def outside(self) -> Volume:
        """Volume beyond the given radius of the axis."""
        return _HalfSpace(self, -1)

    def _compile(self, register: _RegisterSurface) -> dict[str, Any]:
        return {"surface": register(self._surface)}

    def _field(self, points: _FloatArray, tol: float = 0.0) -> _FloatArray:
        delta = points - self.axis.origin
        axial = delta @ self.axis.direction
        radial = np.linalg.norm(delta - axial[..., None] * self.axis.direction, axis=-1)
        return radial - self.radius - tol

    def _bounds(self) -> _Bounds:
        width = np.where(self.axis.direction == 0, self.radius, np.inf)
        return self.axis.origin - width, self.axis.origin + width

    def _halfspace_bounds(self, sign: int) -> _Bounds:
        if sign > 0:
            return self._bounds()
        return np.full(3, -np.inf), np.full(3, np.inf)


class Sphere(_NamedSurface, Volume):
    """A solid sphere with an addressable curved boundary."""

    def __init__(
        self, center: Any, radius: Any, *, name: str | None = None, units: Any = None
    ) -> None:
        bare = _bare_lengths(units, ("center", center), ("radius", radius))
        self.units = units
        self._center, self._radius = center, radius
        native_center = _native(center, units, (3,))
        native_radius = _native(radius, units, ())
        if native_radius[0] <= 0:
            raise ValueError("Sphere radius must be positive")
        self._surface = _surface(
            "sphere",
            name,
            dict(c=native_center, r=native_radius),
            bare,
            owner=self,
        )

    @property
    def center(self) -> _FloatArray:
        """Centre in metres (bare inputs in the default length)."""
        return _length(self._center, self.units, (3,))

    @property
    def radius(self) -> float:
        """Radius in metres (a bare radius in the default length)."""
        return float(_length(self._radius, self.units, ()))

    def _fields(self) -> dict[str, Any]:
        return dict(c=self.center.tolist(), r=self.radius, units="m")

    def _compile(self, register: _RegisterSurface) -> dict[str, Any]:
        return {"surface": register(self._surface)}

    def _field(self, points: _FloatArray, tol: float = 0.0) -> _FloatArray:
        return np.linalg.norm(points - self.center, axis=-1) - self.radius - tol

    def _bounds(self) -> _Bounds:
        return self.center - self.radius, self.center + self.radius


class GraphSurface(_OrientedSurface):
    """A Cartesian graph. Its positive side has larger axis coordinates than the graph."""

    _native_sign = 1

    def __init__(
        self,
        elevation: DataArray,
        *,
        axis: str = "z",
        name: str | None = None,
        units: str | None = None,
    ) -> None:
        from frequensolve.model.implicit_geometry import ImplicitSurface

        graph = ImplicitSurface.graph(
            name or "graph", elevation, axis=axis, units=units
        )
        self._surface = _surface(graph.type, name, graph.fields)
        self.axis = axis

    def _halfspace_bounds(self, sign: int) -> _Bounds:
        f = self._surface.fields["function"]
        lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
        axis = "xyz".index(self.axis)
        if sign > 0:
            hi[axis] = _length(max(f["data"]), f["units"])
        else:
            lo[axis] = _length(min(f["data"]), f["units"])
        return lo, hi

    def _field(self, points: _FloatArray) -> _FloatArray:
        from scipy.interpolate import RegularGridInterpolator

        f = self._surface.fields["function"]
        axes = [f["coords"][dim] for dim in f["dims"]]
        grid = [_length(a["data"], a["units"]) for a in axes]
        shape = tuple(len(x) for x in grid)
        data = _length(f["data"], f["units"]).reshape(shape, order="F")
        coords = np.stack(
            [
                np.clip(points[..., "xyz".index(d)], g[0], g[-1])
                for d, g in zip(f["dims"], grid)
            ],
            axis=-1,
        )
        return points[..., "xyz".index(self.axis)] - RegularGridInterpolator(
            grid, data
        )(coords)


class _Section:
    def __init__(self, volume: Volume, plane: Plane) -> None:
        self.volume, self.plane = volume, plane

    def plot(
        self,
        ax: Axes | None = None,
        *,
        units: Any = None,
        limits: ArrayLike | None = None,
        resolution: int = 301,
        color: str = "#2887a8",
    ) -> Axes:
        """Plot a filled section. Limits are two increasing pairs in the display units."""
        import matplotlib.pyplot as plt

        units = units or self.plane.units or default_units("length")
        scale = float(_length(1, units))
        n = self.plane.normal
        # Prefer Cartesian axes for coordinate-aligned cuts.
        seed = np.eye(3)[np.argmin(abs(n))]
        u = seed - (seed @ n) * n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        if limits is None:
            lo, hi = self.volume._bounds()
            if np.any(lo >= hi):
                raise ValueError("Supply plot limits for an unbounded or empty volume")
            # An unbounded direction normal to the section has no effect on its plot.
            offsets = np.stack((lo, hi)) - self.plane.point
            inferred_limits = np.empty((2, 2))
            for i, basis in enumerate((u, v)):
                mask = basis != 0
                terms = offsets[:, mask] * basis[mask]
                inferred_limits[i] = [terms.min(axis=0).sum(), terms.max(axis=0).sum()]
            if not np.isfinite(inferred_limits).all():
                raise ValueError(
                    "Supply plot limits when section bounds cannot be inferred"
                )
            inferred_limits /= scale
            inferred_limits += np.diff(inferred_limits, axis=1) * [-0.04, 0.04]
            limits = inferred_limits
        plot_limits = np.asarray(limits, dtype=float)
        if (
            plot_limits.shape != (2, 2)
            or not np.isfinite(plot_limits).all()
            or np.any(plot_limits[:, 0] >= plot_limits[:, 1])
        ):
            raise ValueError("Plot limits require two increasing pairs")
        if resolution < 2:
            raise ValueError("Section resolution must be at least two")
        x, y = np.meshgrid(*(np.linspace(a, b, resolution) for a, b in plot_limits))
        points = self.plane.point + scale * (x[..., None] * u + y[..., None] * v)
        # Include coincident end faces; apply the tolerance to leaves before subtraction.
        tol = 8 * np.finfo(float).eps * np.max(abs(points))
        field = self.volume._field(points, tol)
        if ax is None:
            _, ax = plt.subplots()
        if np.min(field) < 0:
            ax.contourf(x, y, field, levels=[-np.inf, 0], colors=[color])
        ax.set_aspect("equal")
        for setter, basis, fallback in (
            (ax.set_xlabel, u, "u"),
            (ax.set_ylabel, v, "v"),
        ):
            i = int(np.argmax(abs(basis)))
            label = (
                ("−" if basis[i] < 0 else "") + "xyz"[i]
                if np.isclose(abs(basis[i]), 1)
                else fallback
            )
            setter(f"{label} from section origin ({units})")
        ax.set_xlim(*plot_limits[0])
        ax.set_ylim(*plot_limits[1])
        return ax
