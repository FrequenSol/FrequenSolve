"""Mesh generator configuration objects for solver input."""

from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, TypeVar, Union

import numpy as np
from numpy.typing import NDArray

from frequensolve.geometry.frame import _resolve_frame, _unit_dimension
from frequensolve.units import (
    UnitInputs,
    _derived_inputs,
    _same_numbers,
    _units_or_default,
    _with_units,
    default_units,
    is_quantity,
    unit_expression,
    ureg,
)

from ..util.class_registry import class_registry, register_class
from ..util.mixins import ExportContext, TypeTaggedMixin, merge_extra
from ..util.physics import model_dimension

__all__ = [
    "BaseMeshGenerator",
    "BlockMeshGenerator",
    "EarthMeshGenerator",
    "HorizontalSpacing",
    "HorizontalSpacingControl",
    "HexMeshGenerator",
    "LayeredMeshGenerator",
    "TetMeshGenerator",
]


def _first_quantity_units(value: Any) -> Optional[Any]:
    if is_quantity(value):
        return value.units
    if isinstance(value, Mapping):
        return None
    if isinstance(value, (str, bytes)):
        return None
    try:
        iterator = iter(value)
    except TypeError:
        return None
    for item in iterator:
        units = _first_quantity_units(item)
        if units is not None:
            return units
    return None


def _strip_bound_quantities(value: Any, units: Any) -> Any:
    if is_quantity(value):
        return value.to(units).magnitude
    if isinstance(value, Mapping):
        return value
    if isinstance(value, (str, bytes)):
        return value
    try:
        iterator = iter(value)
    except TypeError:
        return value
    return [_strip_bound_quantities(item, units) for item in iterator]


def _mesh_bounds_and_units(
    l_bound: Any,
    u_bound: Any,
    units: Optional[Any],
) -> tuple[Any, Any, Optional[str]]:
    target_units = (
        units
        or _first_quantity_units(l_bound)
        or _first_quantity_units(u_bound)
        or default_units("length")
    )
    units_expr = unit_expression(target_units)
    if _unit_dimension(units_expr) != "length":
        raise ValueError(
            f"Mesh generator bounds units {units_expr!r} are not a length: the "
            "bounds are lengths of a box, such as 'm' or 'km'"
        )
    return (
        _strip_bound_quantities(l_bound, target_units),
        _strip_bound_quantities(u_bound, target_units),
        units_expr,
    )


_Length = Tuple[float, Optional[str]]


@dataclass(frozen=True)
class _ModelBox:
    """A mesh box taken from a model's limits and depths.

    Each axis bound is the least (lower) or greatest (upper) of its candidate
    lengths ``(value, units)``. ``units`` is ``None`` for a bare length, which
    is read in the default length in scope when the box is resolved, so a
    simulation reads its model's bare lengths in its own default length.

    Args:
        lower: Candidate lengths of each axis's lower bound.
        upper: Candidate lengths of each axis's upper bound.
        units: The units of the model's lengths, ``None`` when any is bare.
    """

    lower: Tuple[Tuple[_Length, ...], ...]
    upper: Tuple[Tuple[_Length, ...], ...]
    units: Optional[str] = None

    def resolve(self, units: Optional[str]) -> Tuple[List[float], List[float]]:
        """Return the lower and upper bounds in ``units``, else the default length."""

        default = default_units("length")
        target = unit_expression(units) if units is not None else default

        def value(length: _Length) -> float:
            number, source = length
            source = source or default
            if source == target:
                return float(number)
            return float(ureg.Quantity(number, source).to(target).magnitude)

        lower = [min(value(length) for length in axis) for axis in self.lower]
        upper = [max(value(length) for length in axis) for axis in self.upper]
        return lower, upper


@register_class
@dataclass
class BaseMeshGenerator(UnitInputs, TypeTaggedMixin, ABC):
    """Base class for type-tagged mesh generator configurations."""

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BaseMeshGenerator":
        """Deserialize a registered mesh generator payload.

        Args:
            data: Serialized mesh generator mapping containing ``_type``.

        Returns:
            Concrete mesh generator instance.
        """

        return cls.dispatch_from_fs(data, class_registry)


@register_class
@dataclass(kw_only=True)
class EarthMeshGenerator(BaseMeshGenerator):
    """Native coarse roots for a 3D EarthModel, independent of wave resolution.

    A scalar minimum count is used along both tangents of each cube face.
    On geographic windows a pair specifies (latitude, longitude) counts.
    """

    n: Any = 1
    path: Optional[str] = None

    def __post_init__(self) -> None:
        counts = self.n if isinstance(self.n, (list, tuple)) else (self.n, self.n)
        if len(counts) != 2 or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 1
            for i in counts
        ):
            raise ValueError(
                "n must be a positive integer or a pair of positive integers"
            )
        self.n = tuple(map(int, counts))

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "EarthMeshGenerator":
        """Read the optional minimum counts from a simulation."""
        return cls(**{k: v for k, v in data.items() if k != "_type"})

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize the generator alongside the model-owned radial surfaces."""
        if (
            ctx is not None
            and ctx.dimension is not None
            and model_dimension(ctx.dimension) != 3
        ):
            raise ValueError("EarthMeshGenerator requires a 3D simulation")
        return {
            "_type": type(self).__name__,
            "n": list(self.n),
            "path": str(ctx.rel_path if ctx is not None else self.path or "."),
        }


@register_class
@dataclass(kw_only=True)
class BlockMeshGenerator(BaseMeshGenerator):
    """Generate a 3D curved mesh from the named volumes in Model/regions.

    The box limits are increasing pairs. Bare lengths use ``units``, else
    the simulation's default length (metres unless the project or simulation
    sets another). ``spacing`` and ``far_spacing`` control the native surface
    discretization. Loopy Cuts keeps native hexes, prisms, tetrahedra and
    pyramids by default. Set ``mesher={"kind": "blocks", "all_hex": True}``
    to request hexahedral subdivision. The solver labels exposed faces with
    their surface names.
    """

    _unit_inputs = {
        "x_limits": "length",
        "y_limits": "length",
        "z_limits": "length",
        "spacing": "length",
        "far_spacing": "length",
    }

    x_limits: Any
    y_limits: Any
    z_limits: Any
    units: Optional[str] = None
    spacing: Optional[Any] = None
    far_spacing: Optional[Any] = None
    regions: Optional[List[str]] = None
    mesher: Optional[Dict[str, Any]] = None
    features: Optional[List[Dict[str, Any]]] = None
    path: Optional[str] = None

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "BlockMeshGenerator":
        """Load a native block generator, including its selection and features."""
        return cls(**{k: v for k, v in data.items() if k != "_type"})

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Write the generator into the current simulation's export directory."""
        if (
            ctx is not None
            and ctx.dimension is not None
            and model_dimension(ctx.dimension) != 3
        ):
            raise ValueError("BlockMeshGenerator requires a 3D simulation")
        units = _units_or_default(self.units, "length")
        if not ureg.Quantity(1, units).check("[length]"):
            raise ValueError("BlockMeshGenerator units must be a length")
        payload: Dict[str, Any] = {
            "_type": type(self).__name__,
            "path": str(ctx.rel_path if ctx is not None else self.path or "."),
            "units": units,
        }

        def length(value: Any) -> NDArray[np.float64]:
            if isinstance(value, Mapping):
                value = ureg.Quantity(
                    value["value"], value.get("units") or units
                ) * value.get("scale", 1)
            return np.asarray(_strip_bound_quantities(value, units), dtype=float)

        for key in ("x_limits", "y_limits", "z_limits"):
            pair = length(getattr(self, key))
            if (
                pair.shape != (2,)
                or not np.all(np.isfinite(pair))
                or pair[0] >= pair[1]
            ):
                raise ValueError(f"{key} must be an increasing pair of finite lengths")
            payload[key] = pair.tolist()
        for key in ("spacing", "far_spacing"):
            value = getattr(self, key)
            if value is not None:
                size = length(value)
                if size.ndim != 0 or not np.isfinite(size) or size <= 0:
                    raise ValueError(f"{key} must be a positive finite length")
                payload[key] = float(size)
        if (
            self.spacing is not None
            and self.far_spacing is not None
            and payload["far_spacing"] < payload["spacing"]
        ):
            raise ValueError("far_spacing must be at least spacing")
        for key in ("regions", "features", "mesher"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


@dataclass
class HorizontalSpacingControl(UnitInputs):
    """Local horizontal mesh spacing control around a named borehole.

    Args:
        around_borehole: Borehole name the control applies to.
        padding: Optional physical padding around the borehole before the
            maximum element size is relaxed.
        max_size: Optional maximum horizontal element size near the borehole.
        extra: Additional solver-facing control fields.
    """

    _unit_inputs = {"padding": "length", "max_size": "length"}

    around_borehole: str
    padding: Optional[Any] = None
    max_size: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "HorizontalSpacingControl":
        """Deserialize a local spacing-control payload.

        Args:
            data: Serialized horizontal spacing control mapping.

        Returns:
            ``HorizontalSpacingControl`` instance.
        """

        payload = dict(data)
        return cls(
            around_borehole=payload.pop("around_borehole"),
            padding=payload.pop("padding", None),
            max_size=payload.pop("max_size", None),
            extra=payload,
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize this local spacing control for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible spacing-control payload.
        """

        payload = {
            "around_borehole": self.around_borehole,
            **(
                {"padding": _with_units(self.padding, "length")}
                if self.padding is not None
                else {}
            ),
            **(
                {"max_size": _with_units(self.max_size, "length")}
                if self.max_size is not None
                else {}
            ),
        }
        return merge_extra(payload, self.extra, "HorizontalSpacingControl")


@dataclass
class HorizontalSpacing:
    """Horizontal mesh-spacing policy for layered meshes.

    Args:
        include_borehole_edges: Whether borehole edges should be included in the
            horizontal spacing constraints.
        max_growth: Optional maximum growth factor between adjacent horizontal
            element sizes.
        controls: Local spacing controls, usually around boreholes.
        extra: Additional solver-facing spacing policy fields.
    """

    include_borehole_edges: Optional[bool] = None
    max_growth: Optional[float] = None
    controls: List[HorizontalSpacingControl] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "HorizontalSpacing":
        """Deserialize a horizontal spacing policy.

        Args:
            data: Serialized horizontal spacing mapping.

        Returns:
            ``HorizontalSpacing`` instance.
        """

        payload = dict(data)
        controls = [
            (
                item
                if isinstance(item, HorizontalSpacingControl)
                else HorizontalSpacingControl.from_fs(item)
            )
            for item in payload.pop("controls", [])
        ]
        return cls(
            include_borehole_edges=payload.pop("include_borehole_edges", None),
            max_growth=payload.pop("max_growth", None),
            controls=controls,
            extra=payload,
        )

    def add_around_borehole(
        self,
        name: str,
        *,
        padding: Optional[Any] = None,
        max_size: Optional[Any] = None,
        **kwargs: Any,
    ) -> "HorizontalSpacing":
        """Add a local spacing control around a borehole.

        Args:
            name: Borehole name.
            padding: Optional physical padding around the borehole.
            max_size: Optional maximum horizontal element size near the
                borehole.
            **kwargs: Additional solver-facing control fields.

        Returns:
            This spacing policy, enabling fluent configuration.
        """

        self.controls.append(
            HorizontalSpacingControl(
                around_borehole=name,
                padding=padding,
                max_size=max_size,
                extra=kwargs,
            )
        )
        return self

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize the horizontal spacing policy for solver input.

        Args:
            ctx: Optional export context forwarded to local controls.

        Returns:
            JSON-compatible horizontal spacing payload.
        """

        payload = {
            **(
                {"include_borehole_edges": self.include_borehole_edges}
                if self.include_borehole_edges is not None
                else {}
            ),
            **({"max_growth": self.max_growth} if self.max_growth is not None else {}),
            **(
                {"controls": [control.to_fs(ctx) for control in self.controls]}
                if self.controls
                else {}
            ),
        }
        return merge_extra(payload, self.extra, "HorizontalSpacing")


_HexT = TypeVar("_HexT", bound="HexMeshGenerator")


@register_class
@dataclass
class HexMeshGenerator(BaseMeshGenerator):
    """Structured hexahedral mesh generator.

    Bounds from ``LayeredModel.hex_mesh_generator`` are the model's limits
    and depths. Until a bound is assigned or edited, it is re-read from them
    when the simulation is exported or validated, so bare model lengths take
    the simulation's default length.

    Args:
        l_bound: Lower coordinate bounds of the mesh box.
        u_bound: Upper coordinate bounds of the mesh box.
        n: Element counts in each mesh direction, vertical last. The vertical
            count sets a target row height, the mesh height divided by it, and
            each layer gets the whole number of rows closest to that target
            (see ``LayeredModel.hex_mesh_generator``). When omitted, 8 elements
            per horizontal axis and one row per layer.
        units: Coordinate units for the bounds. Bare bounds without it are in
            the simulation's default length.
        system: Coordinate-system name for the bounds. The solver meshes a box
            in the global frame, so only ``None`` and ``"global"`` are accepted.
        clip_to_envelope: Whether to clip the mesh to the model envelope.
        triangulate_strips: Whether to triangulate strip-like cells.
        horizontal_spacing: Optional layered-mesh horizontal spacing policy.
        core_type: Borehole core cells, "prism" (default) or "hex" in 3D.
    """

    _unit_inputs = {"l_bound": "length", "u_bound": "length"}

    l_bound: Optional[List[float]] = None
    u_bound: Optional[List[float]] = None
    n: Optional[List[int]] = None
    units: Optional[str] = None
    system: Optional[str] = None
    clip_to_envelope: Optional[bool] = None
    triangulate_strips: Optional[bool] = None
    horizontal_spacing: Optional[Union[HorizontalSpacing, Dict[str, Any]]] = None
    core_type: Optional[str] = None

    def __post_init__(self) -> None:
        # A spacing mapping becomes the policy object, so check_units reports
        # its bare control lengths as refine_around_borehole's do.
        if isinstance(self.horizontal_spacing, Mapping):
            self.horizontal_spacing = HorizontalSpacing.from_fs(self.horizontal_spacing)

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        # A mapping assigned after construction reports as its policy object.
        if isinstance(self.horizontal_spacing, Mapping):
            yield "horizontal_spacing", HorizontalSpacing.from_fs(
                self.horizontal_spacing
            )

    def _with_model_box(self: _HexT, box: _ModelBox) -> _HexT:
        """Take the bounds and units from a model's box; see :meth:`_bounds`."""

        self.units = box.units
        self.l_bound, self.u_bound = box.resolve(self.units)
        self.__dict__["_model_box"] = box
        # check_units reports the bounds' bare lengths on the model only.
        _derived_inputs(self, "l_bound", "u_bound")
        return self

    def _bounds(self) -> Tuple[Any, Any, Optional[str]]:
        """Return ``(l_bound, u_bound, units)`` as exported.

        A bound taken from a model and unchanged since is resolved from the
        model's box in the default length in scope, the simulation's while it
        exports or validates.
        """

        box = self.__dict__.get("_model_box")
        if box is None:
            return self.l_bound, self.u_bound, self.units
        lower, upper = box.resolve(self.units)
        derived = self.__dict__.get("_derived_unit_inputs", {})
        if not _same_numbers(self.l_bound, derived.get("l_bound")):
            lower = self.l_bound
        if not _same_numbers(self.u_bound, derived.get("u_bound")):
            upper = self.u_bound
        return lower, upper, self.units

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize the mesh generator for solver input.

        Args:
            ctx: Optional export context. ``ctx.rel_path`` is used as the mesh
                output path when available.

        Returns:
            JSON-compatible mesh generator payload.
        """

        rel_path = ctx.rel_path if ctx is not None else Path()
        if self.l_bound is None or self.u_bound is None:
            raise ValueError("Mesh generator requires l_bound and u_bound")
        if str(self.system) not in {"None", "global"}:
            # The solver reads the bounds as a box in the global frame.
            raise ValueError(
                f"Mesh generator bounds cannot be given in coordinate system "
                f"{self.system!r}: the solver reads l_bound/u_bound as a box in "
                "the global frame. Give them in the global system."
            )
        frame = _resolve_frame(self.system) if self.system is not None else None
        if frame is not None and frame.has_angles():
            raise ValueError(
                f"Mesh generator bounds cannot be given in coordinate system "
                f"{self.system!r}: its {frame.type} axes "
                f"{frame.storage_axis_names()} include angles, and the bounds "
                "are lengths of a box. Give l_bound/u_bound in a Cartesian system."
            )
        l_bound, u_bound, units = _mesh_bounds_and_units(*self._bounds())

        if self.n is None:
            self.n = [8] * (len(self.l_bound) - 1) + [1]

        if self.core_type not in (None, "prism", "hex"):
            raise ValueError("Borehole core_type must be 'prism' or 'hex'")

        horizontal_spacing = self.horizontal_spacing
        if isinstance(horizontal_spacing, Mapping):
            horizontal_spacing = HorizontalSpacing.from_fs(horizontal_spacing)

        return {
            "_type": self.__class__.__name__,
            "path": rel_path,
            "n": self.n,
            **({"core_type": self.core_type} if self.core_type is not None else {}),
            "l_bound": l_bound,
            "u_bound": u_bound,
            **({"units": units} if units is not None else {}),
            **({"system": self.system} if self.system is not None else {}),
            **(
                {"clip_to_envelope": self.clip_to_envelope}
                if self.clip_to_envelope is not None
                else {}
            ),
            **(
                {"triangulate_strips": self.triangulate_strips}
                if self.triangulate_strips is not None
                else {}
            ),
            **(
                {"horizontal_spacing": horizontal_spacing.to_fs(ctx)}
                if horizontal_spacing is not None
                else {}
            ),
        }

    def refine_around_borehole(
        self,
        name: str,
        *,
        padding: Optional[Any] = None,
        max_size: Optional[Any] = None,
        include_edges: Optional[bool] = True,
        max_growth: Optional[float] = None,
        **kwargs: Any,
    ) -> "HexMeshGenerator":
        """Request local horizontal refinement around a borehole.

        Args:
            name: Borehole name referenced by the layered model.
            padding: Optional physical padding around the borehole.
            max_size: Optional maximum horizontal element size near the
                borehole.
            include_edges: Whether borehole edges are included in spacing
                constraints.
            max_growth: Optional maximum horizontal element-size growth.
            **kwargs: Additional solver-facing spacing-control fields.

        Returns:
            This mesh generator, enabling fluent configuration.
        """

        if self.horizontal_spacing is None:
            self.horizontal_spacing = HorizontalSpacing()
        elif isinstance(self.horizontal_spacing, Mapping):
            self.horizontal_spacing = HorizontalSpacing.from_fs(self.horizontal_spacing)
        if include_edges is not None:
            self.horizontal_spacing.include_borehole_edges = include_edges
        if max_growth is not None:
            self.horizontal_spacing.max_growth = max_growth
        self.horizontal_spacing.add_around_borehole(
            name,
            padding=padding,
            max_size=max_size,
            **kwargs,
        )
        return self

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "HexMeshGenerator":
        """Deserialize a structured hexahedral mesh generator.

        Args:
            data: Serialized mesh generator mapping.

        Returns:
            ``HexMeshGenerator`` instance.
        """

        return cls(
            n=data["n"],
            l_bound=data["l_bound"],
            u_bound=data["u_bound"],
            units=data.get("units"),
            system=data.get("system"),
            clip_to_envelope=data.get("clip_to_envelope"),
            triangulate_strips=data.get("triangulate_strips"),
            horizontal_spacing=(
                HorizontalSpacing.from_fs(data["horizontal_spacing"])
                if "horizontal_spacing" in data
                else None
            ),
        )


@register_class
@dataclass
class LayeredMeshGenerator(HexMeshGenerator):
    """Generates the current layered structured mesh contract.

    This is the contract-facing name for the layered box mesh generator. The
    legacy ``HexMeshGenerator`` remains available for existing examples.
    """

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "LayeredMeshGenerator":
        """Deserialize a layered structured mesh generator.

        Args:
            data: Serialized mesh generator mapping.

        Returns:
            ``LayeredMeshGenerator`` instance.
        """

        return cls(
            n=data["n"],
            l_bound=data["l_bound"],
            u_bound=data["u_bound"],
            units=data.get("units"),
            system=data.get("system"),
            clip_to_envelope=data.get("clip_to_envelope"),
            triangulate_strips=data.get("triangulate_strips"),
            horizontal_spacing=(
                HorizontalSpacing.from_fs(data["horizontal_spacing"])
                if "horizontal_spacing" in data
                else None
            ),
        )


@register_class
@dataclass
class TetMeshGenerator(HexMeshGenerator):
    """Tetrahedral mesh generator using the structured box parameters.

    Args:
        l_bound: Lower coordinate bounds of the mesh box.
        u_bound: Upper coordinate bounds of the mesh box.
        n: Element counts in each direction before tetrahedralization.
        units: Coordinate units for the bounds.
        system: Coordinate-system name for the bounds. The solver meshes a box
            in the global frame, so only ``None`` and ``"global"`` are accepted.
        clip_to_envelope: Whether to clip the mesh to the model envelope.
        triangulate_strips: Whether to triangulate strip-like cells.
        horizontal_spacing: Optional layered-mesh horizontal spacing policy.
    """

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "TetMeshGenerator":
        """Deserialize a tetrahedral mesh generator.

        Args:
            data: Serialized mesh generator mapping.

        Returns:
            ``TetMeshGenerator`` instance.
        """

        return cls(
            n=data["n"],
            l_bound=data["l_bound"],
            u_bound=data["u_bound"],
            units=data.get("units"),
            system=data.get("system"),
            clip_to_envelope=data.get("clip_to_envelope"),
            triangulate_strips=data.get("triangulate_strips"),
            horizontal_spacing=(
                HorizontalSpacing.from_fs(data["horizontal_spacing"])
                if "horizontal_spacing" in data
                else None
            ),
        )
