"""Control spaces, states and vectors for the imaging API.

A :class:`ControlSpace` is an ordered collection of *blocks*.  Every block
names one Sauce registry block (or one family of blocks) and is defined by
where it lives (a subdomain or surface), its basis (spacing, count or explicit
nodes) and, optionally, how its values are constrained (``transform`` and
``limits``).  The space fixes the vector ordering (``controls.active``), the
optimizer-coordinate bounds, the frozen-DOF support mask and how a vector is
rendered.

Two vector layouts exist side by side:

- the **Sauce layout** covers every DOF of every block, in block order, with
  complex blocks interleaved as ``[Re, Im, Re, Im, ...]``;
- the **optimizer layout** drops DOFs that the support mask marks frozen.

Blocks are contiguous in both, so :attr:`ControlSpace.slices` and
:attr:`ControlSpace.full_slices` are plain :class:`slice` objects.

Binding a space to a simulation (:meth:`ControlSpace.bind`) resolves every
block against a deep copy of that simulation: material blocks become
:class:`~frequensolve.model.parameterization.ParameterizedProperty`
decorators with zero coefficients, interface blocks install an rbf
``control`` and mesh blocks register ``Model/property_spaces`` entries.  The
caller's simulation is never mutated.
"""

from __future__ import annotations

import copy
import itertools
import math
import warnings
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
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
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from frequensolve._optional import optional_dependency_error
from frequensolve._property_names import PROPERTY_UNITS, property_default_units
from frequensolve.geometry.frame import _axis_dimension
from frequensolve.geometry.grids import _uniform_step
from frequensolve.imaging._artifacts import (
    WORKSPACE_DEPRECATION,
    ControlRegistryManifest,
    ControlStateFile,
    ControlVectorFile,
    qualified_block_name,
    unqualified_block_name,
)
from frequensolve.model.implicit_geometry import ImplicitSurfaceControl, RBFSurface
from frequensolve.model.material_field import MaterialField
from frequensolve.model.parameterization import (
    _TENSOR_BSPLINE_MAX_DEGREE,
    CONTROL_EXTRAPOLATIONS,
    CONTROL_TRANSFORMS,
    BSplineControl,
    HatControl,
    MeshControl,
    MeshPropertySpace,
    ParameterizedProperty,
    TensorBSplineControl,
    TensorHatControl,
)
from frequensolve.model.property import Property, canonical_property_name
from frequensolve.model.representation import (
    ControlRepresentation,
    EvaluationContext,
    TensorControlRepresentation,
)
from frequensolve.units import (
    Q_,
    UnitDefaults,
    UnitInputs,
    _as_unit_defaults,
    _is_unitless,
    is_quantity,
    simulation_unit_defaults,
    unit_expression,
)

__all__ = [
    "BoundControlSpace",
    "ControlSpace",
    "ControlState",
    "ControlVector",
    "DepthProfile",
    "GridParameters",
    "InterfaceParameters",
    "MeshParameters",
    "ScalarParameter",
    "ReflectivityField",
    "ReflectivityParameters",
    "ResolvedBlock",
    "SourceParameters",
    "SupportMask",
    "UnresolvedControlError",
]

_SOURCE_QUANTITIES: Tuple[str, ...] = (
    "position",
    "mechanism",
    "signature",
    "signature_df",
)
_REFLECTIVITY_PARAMETERIZATIONS = ("vp_ip", "vp_vs_ip", "ip_is_rho")
# Coordinates of each reflectivity chart, in Sauce's axis order
# (wave_coordinates_m): ip = vp * rho and is = vs * rho are impedances.
_REFLECTIVITY_AXES = {
    "vp_ip": ("vp", "ip"),
    "vp_vs_ip": ("vp", "vs", "ip"),
    "ip_is_rho": ("ip", "is", "rho"),
}
# Lateral samples per axis (2D, 3D) and depth samples used to evaluate a
# varying reference property along the iso-lines of profile nodes.
_LATERAL_SAMPLES = {2: 33, 3: 9}
_DEPTH_SAMPLES = 33
# Tensor-product material controls behind ``GridParameters`` blocks.
_TENSOR_CONTROLS = (TensorHatControl, TensorBSplineControl)
# ``GridParameters`` fields added for tensor B-splines; left out of the repr at their defaults.
_GRID_SPLINE_FIELDS = frozenset({"nodes", "degree", "coordinate_system", "pin_zero"})


def source_metres_per_unit(simulation: Any) -> Optional[np.ndarray]:
    """Return metres per authored coordinate unit of every inline source point.

    Sauce's ``source.<i>.position`` coordinates are metres; the inline source
    geometry is authored in its declared units: a point's coordinate units,
    else the geometry's, else the simulation's default length
    (:func:`~frequensolve.units.simulation_default_units`: ``m`` unless
    ``Project(units=...)`` or ``units.defaults`` say otherwise).
    Returns ``None`` when the physical sources are not known locally.
    """

    from frequensolve.units import simulation_default_units, ureg

    acquisition = getattr(simulation, "acquisition", None)
    geometry = getattr(acquisition, "source_geometry", None)
    if geometry is None or getattr(geometry, "geometry_type", None) != "Inline":
        return None
    count = int(getattr(geometry, "point_count", 0) or 0)
    fallback = getattr(geometry, "units", None) or simulation_default_units(
        simulation, "length"
    )
    factors = np.ones(count, dtype=np.float64)
    cache: Dict[str, float] = {}
    for index in range(count):
        coordinates = geometry.point(index).coordinates
        units = getattr(coordinates, "units", None)
        if units is None and is_quantity(getattr(coordinates, "value", None)):
            units = coordinates.value.units
        expression = unit_expression(units or fallback)
        if expression not in cache:
            try:
                cache[expression] = float(
                    ureg.Quantity(1.0, expression).to("m").magnitude
                )
            except Exception as exc:
                raise ValueError(
                    f"source point {index + 1} coordinate units {expression!r} are "
                    "not a length"
                ) from exc
        factors[index] = cache[expression]
    return factors


class UnresolvedControlError(RuntimeError):
    """Raised when a space needs a simulation or manifest to know its layout."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _hdf5_safe_id(value: Any, label: str) -> str:
    text = str(value).strip()
    if not text or "/" in text or "." in text or text in {".", ".."}:
        raise ValueError(f"{label} must be a non-empty HDF5-safe name without '.'")
    return text


def _gap_interpolation(shape: Sequence[int], mask: np.ndarray) -> csr_matrix:
    """Map supported coefficients to all coefficients of a lattice block.

    Supported coefficients map to themselves. A frozen coefficient between
    supported ones (see :func:`interior_frozen_coefficients`) is the mean,
    over the axes where it lies in such a gap, of the linear interpolation
    between the nearest supported coefficients of that lattice line. Other
    frozen coefficients get an empty row.
    """

    mask = np.asarray(mask, dtype=bool).reshape(-1)
    n = mask.size
    column = np.full(n, -1)
    column[mask] = np.arange(int(mask.sum()))
    index = np.arange(n).reshape(tuple(shape), order="F")
    supported = mask.reshape(tuple(shape), order="F")
    rows, cols, vals = [np.flatnonzero(mask)], [column[mask]], [np.ones(mask.sum())]
    weights: Dict[Tuple[int, int], float] = {}
    hits = np.zeros(n)
    for axis in range(supported.ndim):
        lines = np.moveaxis(index, axis, -1).reshape(-1, supported.shape[axis])
        for line in lines:
            known = np.flatnonzero(mask[line])
            if known.size < 2:
                continue
            for k in range(known[0] + 1, known[-1]):
                if mask[line[k]]:
                    continue
                right = known[np.searchsorted(known, k)]
                left = known[np.searchsorted(known, k) - 1]
                t = (k - left) / (right - left)
                target = int(line[k])
                hits[target] += 1
                for source, w in ((line[left], 1.0 - t), (line[right], t)):
                    key = (target, int(column[source]))
                    weights[key] = weights.get(key, 0.0) + w
    if weights:
        keys = np.array(list(weights))
        rows.append(keys[:, 0])
        cols.append(keys[:, 1])
        vals.append(np.array(list(weights.values())) / hits[keys[:, 0]])
    return csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, int(mask.sum())),
    )


def _supported_sampling(
    sampling: Any, mask: np.ndarray, shape: Optional[Sequence[int]] = None
) -> Tuple[csr_matrix, np.ndarray]:
    """Return ``(map from supported coefficients to samples, valid samples)``.

    On a lattice (``shape``) frozen coefficients between supported ones are
    interpolated (:func:`_gap_interpolation`); samples touched by any other
    frozen coefficient are invalid.
    """

    sampling = csr_matrix(sampling)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if shape is not None and int(np.prod(shape)) == mask.size:
        fill = _gap_interpolation(shape, mask)
    else:
        fill = csr_matrix(
            (np.ones(mask.sum()), (np.flatnonzero(mask), np.arange(mask.sum()))),
            shape=(mask.size, int(mask.sum())),
        )
    unfilled = np.asarray(fill.sum(axis=1)).reshape(-1) == 0
    valid = np.asarray(abs(sampling[:, unfilled]).sum(axis=1)).reshape(-1) == 0
    return csr_matrix(sampling @ fill), valid


def interior_frozen_coefficients(
    shape: Sequence[int], mask: np.ndarray
) -> Tuple[int, Tuple[int, ...]]:
    """Count frozen coefficients lying between supported ones of a lattice.

    ``mask`` is in the block's storage order (first axis fastest). A frozen
    coefficient counts when some axis has supported coefficients on both of
    its sides; such gaps come from basis functions finer than the solver's
    quadrature, not from the edge of the material. Also returns, per axis,
    the longest run of those frozen coefficients.
    """

    supported = np.asarray(mask, dtype=bool).reshape(tuple(shape), order="F")
    interior = np.zeros_like(supported)
    runs = []
    for axis in range(supported.ndim):
        moved = np.moveaxis(supported, axis, -1)
        before = np.maximum.accumulate(moved, axis=-1)
        after = np.flip(np.maximum.accumulate(np.flip(moved, -1), axis=-1), -1)
        gap = ~moved & before & after
        interior |= np.moveaxis(gap, -1, axis)
        longest = 0
        for line in gap.reshape(-1, gap.shape[-1]):
            run = 0
            for flag in line:
                run = run + 1 if flag else 0
                longest = max(longest, run)
        runs.append(longest)
    return int(interior.sum()), tuple(runs)


def _validate_transform(transform: str) -> str:
    text = str(transform).strip().lower()
    if text not in CONTROL_TRANSFORMS:
        raise ValueError(
            f"transform must be one of {', '.join(CONTROL_TRANSFORMS)}; "
            f"got {transform!r}"
        )
    return text


def _validate_extrapolate(policy: str) -> str:
    text = str(policy).strip().lower()
    if text not in CONTROL_EXTRAPOLATIONS:
        raise ValueError(
            f"extrapolate must be one of {', '.join(CONTROL_EXTRAPOLATIONS)}; "
            f"got {policy!r}"
        )
    return text


def _limit_value(value: Any, units: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    if is_quantity(value):
        if units is not None:
            try:
                value = value.to(units).magnitude
            except Exception as exc:
                raise ValueError(
                    f"limit {value!r} is not compatible with property units {units!r}"
                ) from exc
        else:
            value = value.magnitude
    number = float(value)
    if math.isnan(number):
        raise ValueError("limits cannot be NaN")
    return number


def _validate_limits(limits: Any) -> Optional[Tuple[Any, Any]]:
    if limits is None:
        return None
    if isinstance(limits, (str, bytes)) or not hasattr(limits, "__len__"):
        raise ValueError("limits must be a (lower, upper) pair")
    if len(limits) != 2:
        raise ValueError("limits must be a (lower, upper) pair")
    lower, upper = limits
    if is_quantity(lower) and is_quantity(upper):
        low = _limit_value(lower, None)
        high = _limit_value(upper, unit_expression(lower.units))
    elif is_quantity(lower) or is_quantity(upper):
        # A bare limit is in the property's default units, known at bind.
        return (lower, upper)
    else:
        low = _limit_value(lower, None)
        high = _limit_value(upper, None)
    if low is not None and high is not None and not low < high:
        raise ValueError("limits must satisfy lower < upper")
    return (lower, upper)


def _transform_bounds(
    transform: str,
    low: Optional[float],
    high: Optional[float],
    reference: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map physical limits to coefficient bounds at reference values ``r``.

    ``identity`` evaluates ``r + c``, ``log`` evaluates ``r exp(c)``,
    ``inverse`` evaluates ``1 / (1/r + c)`` and ``logit`` evaluates
    ``sigmoid(logit(r) + c)``; the bounds are the images of the limits under
    the inverse of each map, elementwise in ``r``:

    - identity: ``[lo - r, hi - r]``
    - log: ``[log(lo / r), log(hi / r)]``
    - inverse: ``[1/hi - 1/r, 1/lo - 1/r]`` (the field decreases in ``c``)
    - logit: ``[logit(lo) - logit(r), logit(hi) - logit(r)]``

    A missing limit maps to an infinite bound.
    """

    r = np.asarray(reference, dtype=np.float64)
    lower = np.full(r.shape, -math.inf)
    upper = np.full(r.shape, math.inf)
    if transform == "identity":
        if low is not None:
            lower = low - r
        if high is not None:
            upper = high - r
        return lower, upper
    if transform == "log":
        if np.any(r <= 0.0):
            raise ValueError("log transform bounds require a positive reference")
        if low is not None and low <= 0.0:
            raise ValueError("log transform limits must be positive")
        if low is not None:
            lower = np.log(low / r)
        if high is not None:
            upper = np.log(high / r)
        return lower, upper
    if transform == "inverse":
        if np.any(r <= 0.0):
            raise ValueError("inverse transform bounds require a positive reference")
        if low is not None and low <= 0.0:
            raise ValueError("inverse transform limits must be positive")
        if high is not None:
            lower = 1.0 / high - 1.0 / r
        if low is not None:
            upper = 1.0 / low - 1.0 / r
        return lower, upper
    if transform == "logit":
        if np.any((r <= 0.0) | (r >= 1.0)):
            raise ValueError("logit transform bounds require a reference in (0, 1)")

        def logit(p: float) -> float:
            if not 0.0 < p < 1.0:
                raise ValueError("logit transform limits must lie in (0, 1)")
            return math.log(p / (1.0 - p))

        logit_r = np.log(r / (1.0 - r))
        if low is not None:
            lower = logit(low) - logit_r
        if high is not None:
            upper = logit(high) - logit_r
        return lower, upper
    raise ValueError(f"unsupported transform {transform!r}")


def _optimizer_bounds(
    transform: str,
    limits: Optional[Tuple[Any, Any]],
    reference: Optional[float],
    units: Optional[str],
) -> Tuple[float, float]:
    """Map physical value limits to scalar bounds for a constant reference.

    See :func:`_transform_bounds` for the per-transform formulas;
    :func:`_node_bounds` handles references that vary in space.
    """

    if limits is None:
        return -math.inf, math.inf
    if reference is None:
        raise ValueError(
            "limits require a constant reference property to express scalar "
            "bounds in optimizer coordinates"
        )
    lower, upper = _transform_bounds(
        transform,
        _limit_value(limits[0], units),
        _limit_value(limits[1], units),
        np.array([float(reference)]),
    )
    return float(lower[0]), float(upper[0])


def _node_bounds(
    block: str,
    transform: str,
    limits: Tuple[Any, Any],
    extrema: Tuple[np.ndarray, np.ndarray],
    units: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-coefficient bounds from the reference range at each node.

    ``extrema`` holds, per coefficient, the minimum and maximum of the
    reference over the points the coefficient's node stands for (one point
    for a lattice node; the iso-line of a profile node).  Each bound map is
    monotone in the reference, so the bounds valid on the whole set are the
    tightest of the bounds at the two extremes.
    """

    low = _limit_value(limits[0], units)
    high = _limit_value(limits[1], units)
    r_min, r_max = (np.asarray(v, dtype=np.float64) for v in extrema)
    lo_a, hi_a = _transform_bounds(transform, low, high, r_min)
    lo_b, hi_b = _transform_bounds(transform, low, high, r_max)
    lower = np.maximum(lo_a, lo_b)
    upper = np.minimum(hi_a, hi_b)
    empty = np.flatnonzero(lower > upper)
    if empty.size:
        raise ValueError(
            f"limits of block {block!r} are infeasible at coefficient(s) "
            f"{empty.tolist()}: the reference varies by more than the limits "
            "allow along those control nodes"
        )
    return lower, upper


def _constant_value(prop: Property) -> Optional[float]:
    try:
        if not prop.is_constant:
            return None
        low, high = prop.extrema
        low = float(np.asarray(low))
        high = float(np.asarray(high))
    except Exception:
        return None
    return low if low == high else None


def _fit_uniform(extent: Tuple[float, float], spacing: float) -> Tuple[int, float]:
    """Return ``(count, spacing)`` for uniform nodes ending exactly at the extent.

    ``spacing`` is treated as a maximum: the node count is the smallest one
    whose uniform spacing does not exceed it.
    """

    length = extent[1] - extent[0]
    if spacing <= 0.0 or not math.isfinite(spacing):
        raise ValueError("spacing must be finite and positive")
    count = max(2, int(math.ceil(length / spacing - 1e-9)) + 1)
    return count, length / (count - 1)


def _interleave(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        array = array.reshape(-1)
        out = np.empty(2 * array.size, dtype=np.float64)
        out[0::2] = array.real
        out[1::2] = array.imag
        return out
    return np.asarray(array, dtype=np.float64).reshape(-1)


def _deinterleave(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[0::2] + 1j * array[1::2]


def _open_uniform_knots(
    extent: Tuple[float, float], count: int, degree: int
) -> np.ndarray:
    if count < degree + 1:
        raise ValueError("B-spline profiles need at least degree + 1 coefficients")
    interior = np.linspace(extent[0], extent[1], count - degree + 1)
    return np.concatenate(
        ([extent[0]] * degree, interior, [extent[1]] * degree)
    ).astype(np.float64)


def _mechanism_components(kind: str, dimension: int) -> int:
    from frequensolve.seismic.sources import _canonical_source_kind

    kind = _canonical_source_kind(str(kind).strip().lower())
    if kind in {
        "scalar",
        "monopole",
        "volume_injection",
        "pressure_monopole",
        "isotropic_moment",
    }:
        return 1
    if kind in {"force", "dipole"}:
        return int(dimension)
    if kind == "tensor":
        return int(dimension) * (int(dimension) + 1) // 2
    raise ValueError(f"unsupported source kind {kind!r} for mechanism controls")


def _coordinate_units(control: Any) -> Optional[str]:
    """Return the one coordinate unit of a control's positions, if it has one.

    A lattice mixing angle and length axes has none.
    """

    units = getattr(control, "units", None)
    return units if isinstance(units, str) else None


def _axis_names(dimension: int) -> Tuple[str, ...]:
    return ("x", "z") if int(dimension) == 2 else ("x", "y", "z")


def _sample_grid(coords: Mapping[str, Any]) -> xr.DataArray:
    """Return an empty (NaN) tensor sample grid over physical coordinates."""

    axes = {
        name: np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in coords.items()
    }
    shape = tuple(values.size for values in axes.values())
    return xr.DataArray(
        np.full(shape, np.nan),
        dims=tuple(axes),
        coords={name: (name, values) for name, values in axes.items()},
    )


def _material_bounds(
    ctx: "_BindContext",
    block: str,
    subdomain: str,
    prop: str,
    reference: Property,
    transform: str,
    limits: Optional[Tuple[Any, Any]],
    control: Any,
) -> Tuple[Any, Any]:
    """Return a material block's optimizer bounds from its physical ``limits``.

    A constant reference gives scalar bounds; a varying one gives one bound
    per coefficient from the reference at the coefficient's node
    (:meth:`_BindContext.reference_extrema`, :func:`_node_bounds`).  The
    reference and the limits are converted to the block's property units
    (:func:`_block_property_units`) first; bare limits are in the
    simulation's default units of the property.
    """

    if limits is None:
        return -math.inf, math.inf
    reference_units, units = (None, None)
    if transform != "logit":  # logit properties are fractions
        reference_units, units = _block_property_units(ctx, prop, reference)
    defaults = ctx.unit_defaults
    limits = (
        _limit_in(limits[0], units, prop, defaults),
        _limit_in(limits[1], units, prop, defaults),
    )
    factor = _unit_factor(reference_units, units)
    constant = _constant_value(reference)
    if constant is not None:
        return _optimizer_bounds(transform, limits, constant * factor, units)
    try:
        extrema = ctx.reference_extrema(subdomain, prop, reference, control)
    except Exception as exc:
        raise ValueError(
            f"limits of block {block!r} need the reference {prop!r} of subdomain "
            f"{subdomain!r} at the control nodes, but it cannot be evaluated "
            f"there: {exc}"
        ) from exc
    low, high = extrema
    extrema = (
        np.asarray(low, dtype=np.float64) * factor,
        np.asarray(high, dtype=np.float64) * factor,
    )
    return _node_bounds(block, transform, limits, extrema, units)


def _block_property_units(
    ctx: "_BindContext", prop: str, reference: Any
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(reference units, block units)`` of a material block.

    The reference's values are in its own units, else (bare) the simulation's
    default units of ``prop``. The block, its coefficients and its limits are
    in the units the property is written in: the reference's own units, else
    the solver's registered units (km/s, g/cm^3, GPa), in which a bare
    controlled property is written and Sauce keeps its states and covectors.
    Both are ``None`` for dimensionless and unregistered properties.
    """

    return _property_units(prop, reference, ctx.unit_defaults)


def _property_units(
    prop: str, reference: Any, defaults: UnitDefaults
) -> Tuple[Optional[str], Optional[str]]:
    """:func:`_block_property_units` with explicit default units."""

    own = getattr(reference, "units", None)
    data = getattr(reference, "darr", None)
    if not own and data is not None and hasattr(data, "attrs"):
        own = data.attrs.get("units")
    if own:
        text = unit_expression(own)
        return text, text
    registered = PROPERTY_UNITS.get(canonical_property_name(prop))
    if registered is None:
        return None, None
    return property_default_units(prop, defaults), registered


def _model_coefficient_factor(
    prop: str, reference: Any, transform: str, defaults: UnitDefaults
) -> float:
    """Return the factor taking block coefficients to a model's coefficients.

    A block holds a bare controlled property's coefficients in the registered
    units the property is written in (:func:`_block_property_units`), like
    Sauce's states. The model reads bare coefficients in the property's
    default units (their reciprocal for ``inverse``) and converts them with
    the reference on export
    (:meth:`~frequensolve.model.parameterization.ParameterizedProperty.with_coefficients`).
    So identity coefficients are divided by the default-to-registered factor
    and inverse ones multiplied by it; log and logit coefficients, and those
    of properties with units, are the same in both.

    Args:
        prop: Property name.
        reference: The parameterized property's reference.
        transform: The control transform.
        defaults: The simulation's default units.
    """

    if transform not in ("identity", "inverse"):
        return 1.0
    default, units = _property_units(prop, reference, defaults)
    factor = _unit_factor(default, units)
    return 1.0 / factor if transform == "identity" else factor


def _unit_factor(source: Optional[str], target: Optional[str]) -> float:
    """Return the factor converting values in ``source`` to ``target``."""

    if not source or not target or source == target:
        return 1.0
    return float(Q_(1.0, source).to(target).magnitude)


def _block_magnitudes(
    values: Any, declared: Optional[str], target: Optional[str]
) -> np.ndarray:
    """Preserve unlabelled magnitudes, converting explicit labels before NumPy can strip them."""
    if is_quantity(values):
        if not target:
            raise ValueError("A target unit is required for quantity-valued controls")
        return np.asarray(values.to(target).magnitude)
    array = np.asarray(values)
    if not declared or declared == target:
        return array
    if not target:
        raise ValueError(
            f"Cannot resolve units {declared!r} for a block with unknown units"
        )
    return array * _unit_factor(declared, target)


def _coordinate_order(
    axis: np.ndarray, expected: np.ndarray, dim: str
) -> Optional[np.ndarray]:
    """Match labelled nodes one-to-one, allowing float32 roundoff below a fraction of the local spacing."""
    expected = np.asarray(expected)
    if np.array_equal(axis, expected):
        return None
    if axis.shape != expected.shape:
        raise ValueError(f"Coordinate {dim!r} has the wrong length for this control")
    src = np.argsort(axis, kind="stable")
    dst = np.argsort(expected, kind="stable")
    actual = axis[src]
    target = expected[dst]
    if not np.array_equal(actual, target):
        if not (
            np.issubdtype(actual.dtype, np.number)
            and np.issubdtype(target.dtype, np.number)
        ):
            raise ValueError(f"Coordinate {dim!r} does not match the control nodes")
        target = target.astype(float)
        tolerance = 2 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(target))
        gaps = 0.25 * np.diff(target)
        tolerance[:-1] = np.minimum(tolerance[:-1], gaps)
        tolerance[1:] = np.minimum(tolerance[1:], gaps)
        if not np.all(np.abs(actual - target) <= tolerance):
            raise ValueError(f"Coordinate {dim!r} does not match the control nodes")
    if np.array_equal(src, dst):
        return None
    order = np.empty_like(src)
    order[dst] = src
    return order


def _limit_in(
    value: Any, units: Optional[str], prop: str, defaults: UnitDefaults
) -> Optional[float]:
    """Return one limit in the block's ``units``; bare ones use the default."""

    if value is None or units is None or is_quantity(value):
        return _limit_value(value, units)
    source = property_default_units(prop, defaults)
    limit = _limit_value(value, None)
    return None if limit is None else limit * _unit_factor(source, units)


def _coefficient_units(
    ctx: "_BindContext", prop: str, reference: Property, transform: str
) -> Optional[str]:
    """Return the units of a material block's coefficients.

    Identity coefficients are added to the property in the block's units
    (:func:`_block_property_units`: the reference's own units, else the
    solver's registered units of a bare controlled property), inverse ones to
    its reciprocal; log and logit coefficients are dimensionless. ``None``
    when the property declares no units.
    """

    if transform in ("log", "logit"):
        return "dimensionless"
    units = _block_property_units(ctx, prop, reference)[1]
    if not units:
        return None
    if transform != "inverse":
        return units
    try:
        return unit_expression(Q_(1.0, units).units ** -1)
    except Exception:
        return None


def _pin_bounds(
    lower: Any, upper: Any, pinned: np.ndarray, size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-DOF optimizer bounds with ``lower = upper = 0`` at pinned DOFs.

    A pinned coefficient keeps the reference property at its node, so pins
    replace the limit bounds there.
    """

    low = np.array(np.broadcast_to(np.asarray(lower, dtype=np.float64), (size,)))
    high = np.array(np.broadcast_to(np.asarray(upper, dtype=np.float64), (size,)))
    low[pinned] = 0.0
    high[pinned] = 0.0
    return low, high


# ---------------------------------------------------------------------------
# resolved blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedBlock:
    """One Sauce registry block with a known layout.

    Attributes:
        name: Qualified block name (``model.<id>``, ``source.<i>.<q>``, ...).
        key: User key of the owning block in the :class:`ControlSpace`.
        address: User address of this block (``key`` or ``key.<sub>``).
        size: Real DOF count (complex blocks count two per coefficient).
        complex: Whether the block interleaves complex coefficients.
        kind: ``profile``, ``grid``, ``mesh``, ``interface``, ``source``,
            ``reflectivity`` or ``registry``.
        control: Authoring control object behind the block, when any.
        transform: Sauce transform applied to the coefficients.
        lower: Lower bound in optimizer coordinates: a scalar, or one value
            per DOF (Sauce layout) when the limits' reference property varies.
        upper: Upper bound in optimizer coordinates (scalar or per DOF).
        dims: xarray dimension names for lattice-like blocks.
        coords: xarray coordinates per dimension.
        units: Coordinate units of ``coords`` when known.
        value_units: Units of the coefficient values when known: the
            property's units for ``identity`` material blocks, their
            reciprocal for ``inverse``, ``"dimensionless"`` for ``log`` and
            ``logit``, and the model length units for interface
            displacements.
        coordinate_system: Coordinate system of ``coords``.
        baseline: Authored coefficient values in the Sauce layout, when known.
        source_id: One-based physical source id for source blocks.
        quantity: Source quantity for source blocks.
        components: Component labels for source blocks.
        prop: Material property name for material blocks.
        subdomain: Subdomain name for material blocks.
        axis_label: Plot label of a vertical profile axis.
        downward: Whether a profile's coordinate grows downwards (plots put
            larger values lower).
    """

    name: str
    key: str
    address: str
    size: int
    complex: bool = False
    kind: str = "registry"
    control: Any = None
    transform: str = "identity"
    lower: Any = -math.inf
    upper: Any = math.inf
    dims: Tuple[str, ...] = ()
    coords: Optional[Dict[str, np.ndarray]] = None
    units: Optional[str] = None
    coordinate_system: Optional[str] = None
    baseline: Optional[np.ndarray] = None
    source_id: Optional[int] = None
    quantity: Optional[str] = None
    components: Tuple[str, ...] = ()
    prop: Optional[str] = None
    subdomain: Optional[str] = None
    axis_label: Optional[str] = None
    downward: bool = True
    basis_identity: str = ""
    value_units: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", qualified_block_name(self.name))
        if int(self.size) < 1:
            raise ValueError(f"block {self.name!r} must have at least one DOF")
        object.__setattr__(self, "size", int(self.size))
        if self.complex and self.size % 2:
            raise ValueError(f"complex block {self.name!r} needs an even DOF count")
        if self.baseline is not None:
            baseline = np.asarray(self.baseline, dtype=np.float64).reshape(-1)
            if baseline.size != self.size:
                raise ValueError(f"baseline of {self.name!r} has the wrong size")
            object.__setattr__(self, "baseline", baseline)
        for label in ("lower", "upper"):
            bound = getattr(self, label)
            if np.ndim(bound) == 0:
                object.__setattr__(self, label, float(bound))
                continue
            array = np.asarray(bound, dtype=np.float64).reshape(-1)
            if array.size != self.size:
                raise ValueError(f"{label} bounds of {self.name!r} have the wrong size")
            object.__setattr__(self, label, array)

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return the lattice shape for xarray rendering."""

        if self.coords is None or not self.dims:
            return (self.size // (2 if self.complex else 1),)
        return tuple(int(np.asarray(self.coords[dim]).size) for dim in self.dims)

    @property
    def coefficient_count(self) -> int:
        """Return the number of (possibly complex) coefficients."""

        return self.size // 2 if self.complex else self.size


# ---------------------------------------------------------------------------
# bind context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Datum:
    """A resolved :class:`DepthProfile` datum.

    Attributes:
        axis: Control axis name (Sauce evaluates the map along it).
        system: Coordinate system of ``axis``.
        dim: xarray dimension name (``depth``, or ``z`` for ``global``).
        label: Plot label of the axis.
        downward: Whether the coordinate grows downwards.
        surface: Reference surface of surface-relative datums.
        positive: ``down`` or ``up`` orientation of ``axis``.
    """

    axis: str
    system: str
    dim: str
    label: str
    downward: bool
    surface: Any = None
    positive: str = "down"


class _BindContext:
    """Resolution helpers around a (copied) simulation."""

    def __init__(self, simulation: Any):
        self.simulation = simulation
        self.model = simulation.model
        self.dimension = int(simulation.dimension)
        self.property_spaces: Dict[str, MeshPropertySpace] = {}
        self.reflectivity: List[Dict[str, Any]] = []
        self.source_kinds: set = set()
        # ``user key / address -> unqualified material block id`` of the
        # material blocks resolved so far (reflectivity bases resolve last).
        self.material_ids: Dict[str, str] = {}

    # -- model geometry -----------------------------------------------------

    @property
    def is_layered(self) -> bool:
        from frequensolve.model.layered.model import LayeredModel

        return isinstance(self.model, LayeredModel)

    @property
    def unit_defaults(self) -> UnitDefaults:
        """Return the default units of the simulation being bound."""

        return simulation_unit_defaults(self.simulation)

    @property
    def length_units(self) -> str:
        """Return the model length units: declared ones, else the default length.

        The default is the simulation's (``units.defaults``, then
        ``Project(units=...)``, then ``m``).
        """

        units = getattr(self.model, "_x_units", None)
        if units:
            return unit_expression(units)
        for surface in getattr(self.model, "surfaces", []) or []:
            depth_units = getattr(getattr(surface, "depth", None), "units", None)
            if depth_units:
                return unit_expression(depth_units)
        return self.unit_defaults.unit_for("length")

    def length(self, value: Any) -> Tuple[float, str]:
        """Return ``(magnitude, units)`` of a length in the model length units.

        Quantities are converted; bare numbers are read in the simulation's
        default length (:attr:`unit_defaults`) and converted when the model
        declares other units, so extents, spacings and nodes share one unit.
        """

        units = self.length_units
        if not is_quantity(value):
            default = self.unit_defaults.unit_for("length")
            if default == units:
                return float(value), units
            value = Q_(float(value), default)
        try:
            return float(value.to(units).magnitude), units
        except Exception as exc:
            raise ValueError(f"{value!r} is not a length") from exc

    def default_length(self, value: Any, units: Optional[str] = None) -> float:
        """Return a length in ``units`` (default: the default length).

        For coordinates of objects authored without units (bare control nodes,
        RBF surfaces), which are in the simulation's default length.
        """

        default = self.unit_defaults.unit_for("length")
        target = units or default
        quantity = value if is_quantity(value) else Q_(float(value), default)
        try:
            return float(quantity.to(target).magnitude)
        except Exception as exc:
            raise ValueError(f"{value!r} is not a length") from exc

    def subdomain(self, name: str) -> Any:
        for subdomain in self.model.subdomains:
            if subdomain.name == name:
                return subdomain
        names = [s.name for s in self.model.subdomains]
        raise KeyError(f"model has no subdomain {name!r}; known: {names}")

    def layer(self, name: str) -> Any:
        if not self.is_layered:
            raise UnresolvedControlError(
                "subdomain extents require a LayeredModel; pass explicit nodes"
            )
        for layer in self.model.layers:
            if layer.name == name:
                if layer.upper is None or layer.lower is None:
                    raise ValueError(f"layer {name!r} is not bounded by two surfaces")
                return layer
        raise KeyError(f"layered model has no layer {name!r}")

    def lateral_extent(self, axis: str) -> Tuple[float, float]:
        if axis == "x":
            limits = self.model.x_limits
            return float(limits[0]), float(limits[1])
        if axis == "y":
            if getattr(self.model, "y_limits", None) is None:
                raise ValueError("2D model has no y extent")
            limits = self.model.y_limits
            return float(limits[0]), float(limits[1])
        raise ValueError(f"unknown lateral axis {axis!r}")

    def depth_extent(self, subdomain: Optional[str]) -> Tuple[float, float]:
        """Return the global-z span of a layer (or of the model)."""

        if not self.is_layered:
            raise UnresolvedControlError("depth extents require a LayeredModel")
        if subdomain is None:
            limits = self.model.z_limits
            return float(limits[0]), float(limits[1])
        layer = self.layer(subdomain)
        top = self._surface_extrema(layer.upper)[0]
        bottom = self._surface_extrema(layer.lower)[1]
        return top, bottom

    def _surface_extrema(self, surface: Any) -> Tuple[float, float]:
        """Read local saved horizon data without mutating the authored surface."""
        low, high = self._loaded_reference(surface.depth).extrema
        return float(np.asarray(low)), float(np.asarray(high))

    def is_global(self, name: str) -> bool:
        """Return whether ``name`` is the global Cartesian system."""

        if name == "global":
            return True
        system = getattr(self.simulation, "global_coordinate_system", None)
        return system is not None and getattr(system, "name", None) == name

    def coordinate_system(self, name: str) -> Any:
        for system in self.simulation.coordinate_systems:
            if system.name == name:
                return system
        raise KeyError(f"simulation has no coordinate system {name!r}")

    def ensure_depth_system(self, surface: Any) -> str:
        """Return the internal surface-relative ``depth`` system on ``surface``.

        The system (``<surface>_depth`` with one ``depth`` axis, positive
        down) is created on the bound simulation copy the first time a
        profile measures depth below ``surface``; users never name it.
        """

        from frequensolve.geometry.frame import Axis, SurfaceCoordinateSystem

        name = f"{surface.name}_depth"
        for system in self.simulation.coordinate_systems:
            if system.name == name:
                return name
        self.simulation.coordinate_systems.append(
            SurfaceCoordinateSystem(
                name,
                surface.name,
                axes=[Axis("depth", direction="z", positive="down")],
                normal="down",
            )
        )
        return name

    def _vertical_axis(self, system: Any) -> Any:
        """Return the one axis of ``system`` following the physical ``z``."""

        axes = list(getattr(system, "axes", None) or [])
        vertical = [a for a in axes if str(a.direction).strip().lower() == "z"]
        if not axes and getattr(system, "inherit_axes", False):
            from frequensolve.geometry.frame import Axis

            return Axis("z", direction="z")
        if len(vertical) != 1:
            raise ValueError(
                f"coordinate system {system.name!r} has {len(vertical)} vertical "
                "axes (direction 'z'); a DepthProfile datum needs exactly one"
            )
        return vertical[0]

    def resolve_datum(self, subdomain: str, datum: str) -> "_Datum":
        """Resolve a :class:`DepthProfile` ``datum`` to its axis and system.

        Keywords ``"top"`` and ``"global"`` come first, then coordinate
        systems registered on the simulation, then model surfaces; a name
        that is both a coordinate system and a surface is ambiguous.
        """

        if datum == "top" and self.has_volume_mesh and not self.is_layered:
            return _Datum("z", "global", "z", "z", True)
        if datum == "top":
            layer = self.layer(subdomain)
            return _Datum(
                "depth",
                self.ensure_depth_system(layer.upper),
                "depth",
                f"depth below {layer.upper.name}",
                True,
                surface=layer.upper,
            )
        if datum == "global" or self.is_global(datum):
            return _Datum("z", "global", "z", "z", True)
        systems = [
            s.name for s in self.simulation.coordinate_systems if s.name is not None
        ]
        surfaces = [
            s.name for s in (getattr(self.model, "surfaces", None) or []) if s.name
        ]
        if datum in systems and datum in surfaces:
            raise ValueError(
                f"DepthProfile datum {datum!r} names both a coordinate system and a "
                "model surface; rename one of them to disambiguate"
            )
        if datum in systems:
            system = self.coordinate_system(datum)
            axis = self._vertical_axis(system)
            surface_ref = getattr(system, "surface_ref", None)
            positive = str(axis.positive or system.normal or "up").strip().lower()
            if getattr(system, "type", "") == "surface" and surface_ref is not None:
                surface = self._surface(surface_ref)
                label = f"{axis.name} relative to {surface.name}"
                if positive == "down":
                    label = f"depth below {surface.name}"
                return _Datum(
                    axis.name,
                    datum,
                    "depth",
                    label,
                    positive == "down",
                    surface=surface,
                    positive=positive,
                )
            return _Datum(axis.name, datum, "depth", f"{axis.name} ({datum})", True)
        if datum in surfaces:
            surface = self._surface(datum)
            return _Datum(
                "depth",
                self.ensure_depth_system(surface),
                "depth",
                f"depth below {surface.name}",
                True,
                surface=surface,
            )
        raise ValueError(
            f"unknown DepthProfile datum {datum!r}: use 'top', 'global', a "
            f"coordinate system ({systems}) or a model surface ({surfaces})"
        )

    def profile_extent(self, subdomain: str, datum: "_Datum") -> Tuple[float, float]:
        """Return the subdomain's span in the datum frame."""

        if self.has_volume_mesh and datum.surface is None:
            return self.bounding_box(subdomain)["z"]
        layer = self.layer(subdomain)
        upper = self._surface_extrema(layer.upper)
        lower = self._surface_extrema(layer.lower)
        if datum.surface is None:
            # global (or a Cartesian system sharing the global vertical axis)
            return (upper[0], lower[1])
        if datum.surface is layer.upper or datum.surface.name == layer.upper.name:
            if datum.positive == "down":
                return (0.0, lower[1] - upper[0])
        ref = self._surface_extrema(datum.surface)
        if datum.positive == "down":
            return (upper[0] - ref[1], lower[1] - ref[0])
        return (ref[0] - lower[1], ref[1] - upper[0])

    def _surface(self, ref: Any) -> Any:
        surfaces = list(getattr(self.model, "surfaces", []) or [])
        if isinstance(ref, int) and not isinstance(ref, bool):
            return surfaces[ref - 1]
        for surface in surfaces:
            if surface.name == ref:
                return surface
        raise KeyError(f"model has no surface {ref!r}")

    @property
    def has_volume_mesh(self) -> bool:
        return (
            not self.is_layered
            and getattr(self.simulation.mesh, "file", None) is not None
        )

    def bounding_box(self, subdomain: Optional[str]) -> Dict[str, Tuple[float, float]]:
        if self.has_volume_mesh:
            from frequensolve.mesh._volume import material_bounds

            return material_bounds(self.simulation, subdomain, self.length_units)
        box = {"x": self.lateral_extent("x")}
        if self.dimension == 3:
            box["y"] = self.lateral_extent("y")
        box["z"] = self.depth_extent(subdomain)
        return box

    # -- installation -------------------------------------------------------

    def locate_field(
        self, name: str, identity: str, subdomain: Optional[str]
    ) -> Tuple[str, str, bool]:
        matches = []
        for layer in self.model.subdomains:
            if subdomain and layer.name != subdomain:
                continue
            binding = getattr(layer.properties, "bindings", {}).get(name)
            if binding and binding["id"] == identity:
                matches.append((layer.name, binding["key"], binding["kind"] == "field"))
        if not matches:
            raise KeyError(
                f"Material field {name!r} is not used in the selected simulation or subdomain"
            )
        if len(matches) > 1 or not matches[0][0]:
            raise ValueError(f"Select one named subdomain for material field {name!r}")
        return matches[0]

    def install_property(
        self,
        subdomain: str,
        prop: str,
        block_id: str,
        control: Any,
        transform: str,
        *,
        auxiliary: bool = False,
    ) -> Property:
        target = self.subdomain(subdomain)
        collection = target.fields if auxiliary else target.properties
        key = prop if auxiliary else canonical_property_name(prop)
        if not auxiliary and key not in collection:
            collection = getattr(target, "fields", {})
            key = prop
        if key not in collection:
            raise KeyError(f"subdomain {subdomain!r} has no property {prop!r}")
        existing = collection[key]
        if isinstance(existing, ParameterizedProperty):
            if existing.id != block_id:
                raise ValueError(
                    f"property {prop!r} of {subdomain!r} is already parameterized "
                    f"as {existing.id!r}"
                )
            # Serialized controls carry their unit once, on the wrapper. Preserve
            # it when rebuilding a block from the nested reference.
            reference = copy.copy(existing.reference)
            if reference.units is None:
                reference.units = existing.units
            existing = reference
        for other in self.model.subdomains:
            for data in (other.properties, getattr(other, "fields", {})):
                for name, candidate in data.items():
                    if data is collection and key == name:
                        continue
                    if (
                        isinstance(candidate, ParameterizedProperty)
                        and candidate.id == block_id
                    ):
                        raise ValueError(f"block id {block_id!r} is already used")
        parameterized = ParameterizedProperty(
            copy.deepcopy(existing), id=block_id, control=control, transform=transform
        )
        collection[key] = parameterized
        return existing

    # -- reference evaluation -----------------------------------------------

    def reference_extrema(
        self, subdomain: str, prop: str, reference: Property, control: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return per-coefficient ``(min, max)`` of ``reference`` at the nodes.

        A tensor coefficient stands for its node: the lattice node of a
        tensor hat, the tensor product of the per-axis Greville abscissae of
        a tensor B-spline.  A profile coefficient stands for the iso-line of
        its node coordinate (hat node or B-spline Greville abscissa) through
        the subdomain: the line is sampled laterally (or in depth for a
        lateral axis) and points outside the subdomain are dropped.
        """

        reference = self._loaded_reference(reference)
        if isinstance(control, _TENSOR_CONTROLS):
            values = self._lattice_reference(subdomain, prop, reference, control)
            return values, values
        if isinstance(control, (HatControl, BSplineControl)):
            return self._profile_reference(subdomain, prop, reference, control)
        raise ValueError(f"{type(control).__name__} controls have no node coordinates")

    def _loaded_reference(self, reference: Property) -> Property:
        """Return ``reference`` with its local file (or HDF5 locator) data read.

        Saved simulations reference their properties by project-relative
        paths; those resolve against the simulation's ``project_path``.
        Remote paths and expressions are returned unchanged.
        """

        if (
            reference.darr is not None
            or reference.file_path is None
            or reference.is_remote
            or reference.expression is not None
        ):
            return reference
        text = str(reference.file_path)
        file_part, colon, dataset = text.partition(":")
        if not colon or not file_part.lower().endswith((".h5", ".hdf5")):
            file_part, colon, dataset = text, "", ""
        if not colon and reference.extra.get("dataset"):
            colon, dataset = ":", str(reference.extra["dataset"])
        path = Path(file_part).expanduser()
        project = getattr(self.simulation, "project_path", None)
        if not path.is_absolute() and project is not None:
            candidate = Path(project).expanduser() / path
            if candidate.exists() or not path.exists():
                path = candidate
        grid = (
            reference.file_grid
            if isinstance(reference.file_grid, xr.DataArray)
            else None
        )
        data = Property.read(Path(f"{path.resolve()}{colon}{dataset}"), grid=grid)
        if reference.scale != 1.0:
            data = data * reference.scale
        loaded = copy.copy(reference)
        loaded.darr = data
        if loaded.units is None and "units" in data.attrs:
            loaded.units = data.attrs["units"]
        if loaded.system is None:
            loaded.system = data.attrs.get(
                "system", data.attrs.get("coordinate_system")
            )
        return loaded

    def _lattice_reference(
        self, subdomain: str, prop: str, reference: Property, control: Any
    ) -> np.ndarray:
        """Return the reference at every tensor node, first axis fastest.

        Global lattices sample their node grid directly.  In a named system
        every axis must follow one physical direction: lateral axes depend on
        their own direction only, and a vertical axis is affine in ``z`` at a
        fixed lateral position (a surface-relative depth), so each lateral
        node column is located separately (see :meth:`_axis_positions`).
        """

        name = control.coordinate_system or "global"
        physical = _axis_names(self.dimension)
        axes = tuple(control.axes)
        coords = dict(zip(axes, control.axis_coordinates))
        if self.is_global(name):
            if sorted(axes) != sorted(physical):
                raise ValueError(f"lattice axes {axes} do not span {physical}")
            samples = _sample_grid({axis: coords[axis] for axis in physical})
            values = self._reference_on(samples, subdomain, prop, reference)
            order = [physical.index(axis) for axis in axes]
            return np.transpose(values, order).reshape(-1, order="F")
        try:
            system = self.coordinate_system(name)
        except KeyError as exc:
            raise ValueError(
                f"lattice nodes in coordinate system {name!r} cannot be located: "
                f"{exc}"
            ) from exc
        directions = tuple(self._axis_direction(system, axis) for axis in axes)
        if sorted(directions) != sorted(physical):
            raise ValueError(
                f"lattice axes {axes} of coordinate system {name!r} follow the "
                f"directions {directions}, which do not span {physical}"
            )
        axis_of = dict(zip(directions, axes))
        lateral = [d for d in physical if d != "z"]
        positions: Dict[str, np.ndarray] = {}
        for direction in lateral:
            fixed = {other: 0.0 for other in physical if other != direction}
            locate = self._axis_positions(system, axis_of[direction], direction, fixed)
            positions[direction] = locate(coords[axis_of[direction]])
        values = np.empty(tuple(coords[axis].size for axis in axes))
        for index in itertools.product(*(range(positions[d].size) for d in lateral)):
            fixed = {d: float(positions[d][i]) for d, i in zip(lateral, index)}
            depth = self._axis_positions(system, axis_of["z"], "z", fixed)(
                coords[axis_of["z"]]
            )
            line = _sample_grid(
                {
                    d: depth if d == "z" else np.array([fixed[d]], dtype=np.float64)
                    for d in physical
                }
            )
            slot: List[Any] = [slice(None)] * len(axes)
            for d, i in zip(lateral, index):
                slot[axes.index(axis_of[d])] = i
            values[tuple(slot)] = self._reference_on(
                line, subdomain, prop, reference
            ).reshape(-1)
        return values.reshape(-1, order="F")

    def lattice_box(
        self, subdomain: Optional[str], control: Any
    ) -> Dict[str, Tuple[float, float]]:
        """Return the subdomain's extent along every axis of a tensor control.

        Global lattices use :meth:`bounding_box`.  In a named system a lateral
        axis spans the model's lateral extent mapped into the system, and the
        vertical axis spans the subdomain measured in that system as a
        :class:`DepthProfile` datum would (:meth:`profile_extent`).
        """

        name = control.coordinate_system or "global"
        if self.is_global(name):
            return self.bounding_box(subdomain)
        system = self.coordinate_system(name)
        physical = _axis_names(self.dimension)
        box: Dict[str, Tuple[float, float]] = {}
        for axis in control.axes:
            direction = self._axis_direction(system, axis)
            if direction not in physical:
                raise ValueError(
                    f"lattice axis {axis!r} of {name!r} has no physical direction "
                    f"in {self.dimension}D"
                )
            if direction == "z":
                if subdomain is None:
                    raise ValueError(
                        f"the vertical extent in {name!r} needs a subdomain"
                    )
                datum = self.resolve_datum(subdomain, name)
                if datum.axis != axis:
                    raise ValueError(
                        f"lattice axis {axis!r} is not the vertical axis of {name!r}"
                    )
                box[axis] = self.profile_extent(subdomain, datum)
                continue
            fixed = {other: 0.0 for other in physical if other != direction}
            # ``locate`` maps the (affine) system coordinate to the physical one.
            p0, p1 = self._axis_positions(system, axis, direction, fixed)(
                np.array([0.0, 1.0])
            )
            ends = (np.asarray(self.lateral_extent(direction)) - p0) / (p1 - p0)
            box[axis] = (float(ends.min()), float(ends.max()))
        return box

    def _profile_reference(
        self, subdomain: str, prop: str, reference: Property, control: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        nodes = np.asarray(control.coordinates, dtype=np.float64)
        physical = _axis_names(self.dimension)
        name = control.coordinate_system or "global"
        system: Any = None
        if self.is_global(name):
            direction = control.axis
        else:
            system = self.coordinate_system(name)
            direction = self._axis_direction(system, control.axis)
        if direction not in physical:
            raise ValueError(
                f"profile axis {control.axis!r} has no physical direction in "
                f"{self.dimension}D"
            )
        count = _LATERAL_SAMPLES.get(self.dimension, 9)
        samples: Dict[str, np.ndarray] = {}
        for axis in physical:
            if axis == direction:
                continue
            if axis == "z":
                low, high = self.depth_extent(subdomain)
                samples[axis] = np.linspace(low, high, _DEPTH_SAMPLES)
            else:
                low, high = self.lateral_extent(axis)
                samples[axis] = np.linspace(low, high, count)
        others = [axis for axis in physical if axis != direction]
        values: List[np.ndarray] = []
        masks: List[np.ndarray] = []
        for point in itertools.product(*(samples[axis] for axis in others)):
            fixed = dict(zip(others, point))
            positions = self._axis_positions(system, control.axis, direction, fixed)
            line = _sample_grid(
                {
                    axis: (
                        positions(nodes)
                        if axis == direction
                        else np.array([fixed[axis]], dtype=np.float64)
                    )
                    for axis in physical
                }
            )
            values.append(
                self._reference_on(line, subdomain, prop, reference).reshape(-1)
            )
            masks.append(self._inside(line, subdomain).reshape(-1))
        stack = np.array(values)
        inside = np.array(masks)
        # Nodes whose iso-line misses the subdomain (extent round-off) use
        # every sample of the line.
        inside[:, ~inside.any(axis=0)] = True
        masked = np.where(inside, stack, np.nan)
        return np.nanmin(masked, axis=0), np.nanmax(masked, axis=0)

    def _axis_direction(self, system: Any, axis: str) -> str:
        from frequensolve.geometry.frame import Axis

        for candidate in getattr(system, "axes", None) or []:
            candidate = (
                Axis.from_fs(candidate) if isinstance(candidate, Mapping) else candidate
            )
            if candidate.name == axis:
                return str(candidate.direction).strip().lower()
        if axis in {"x", "y", "z"} and getattr(system, "inherit_axes", False):
            return axis
        raise ValueError(
            f"coordinate system {getattr(system, 'name', system)!r} declares no "
            f"axis {axis!r}"
        )

    def _axis_positions(
        self, system: Any, axis: str, direction: str, fixed: Mapping[str, float]
    ) -> Any:
        """Return ``node coordinate -> physical coordinate`` along ``direction``.

        The system coordinate is affine in the physical coordinate along the
        axis direction at fixed other coordinates (a surface-relative axis is
        ``+/- (z - surface(x))``), so two probes determine the inverse.
        """

        if system is None:
            return lambda nodes: np.asarray(nodes, dtype=np.float64)
        sampler = getattr(self.model, "_coordinate_system_samples", None)
        if sampler is None:
            raise ValueError(
                f"locating nodes in coordinate system {system.name!r} needs a "
                "LayeredModel"
            )
        physical = _axis_names(self.dimension)
        probe = _sample_grid(
            {
                name: (
                    np.array([0.0, 1.0])
                    if name == direction
                    else np.array([fixed[name]], dtype=np.float64)
                )
                for name in physical
            }
        )
        coordinate = sampler(system, probe).coords[axis]
        c0, c1 = (
            float(v)
            for v in np.asarray(
                coordinate.broadcast_like(probe).values, dtype=np.float64
            ).reshape(-1)
        )
        if c1 == c0:
            raise ValueError(
                f"axis {axis!r} of {system.name!r} does not vary along {direction!r}"
            )
        return lambda nodes: (np.asarray(nodes, dtype=np.float64) - c0) / (c1 - c0)

    def _inside(self, samples: xr.DataArray, subdomain: str) -> np.ndarray:
        """Return which samples lie in ``subdomain`` (all when not layered)."""

        mask = getattr(self.model, "_get_layer_mask", None)
        if not self.is_layered or mask is None:
            return np.ones(samples.shape, dtype=bool)
        layer = self.layer(subdomain)
        return np.asarray(mask(layer, samples).transpose(*samples.dims).values, bool)

    def _reference_on(
        self, samples: xr.DataArray, subdomain: str, prop: str, reference: Property
    ) -> np.ndarray:
        """Evaluate ``reference`` (as ``prop`` of ``subdomain``) on ``samples``."""

        target = self.subdomain(subdomain)
        key = canonical_property_name(prop)
        materialize = getattr(self.model, "_materialize_subdomain_property", None)
        if materialize is None:
            if reference.expression is not None or reference.system is not None:
                raise ValueError(
                    "expression or coordinate-system references need a LayeredModel "
                    "to be evaluated"
                )
            data = reference.get(samples)
        else:
            properties = {
                name: (
                    value.reference
                    if isinstance(value, ParameterizedProperty)
                    else value
                )
                for name, value in target.properties.items()
            }
            properties[key] = reference
            proxy = SimpleNamespace(
                name=target.name,
                properties=properties,
                fields=getattr(target, "fields", None),
                extra=getattr(target, "extra", None) or {},
                mesh_block_id=getattr(target, "mesh_block_id", None),
            )
            data = materialize(proxy, key, samples)
        if isinstance(data, xr.DataArray):
            data = data.transpose(*samples.dims).values
        values = np.broadcast_to(np.asarray(data, dtype=np.float64), samples.shape)
        if not np.all(np.isfinite(values)):
            raise ValueError("the reference property is not finite at every node")
        return np.array(values, copy=True)

    def install_surface_control(
        self,
        surface: str,
        block_id: Optional[str],
        maximum_displacement: Optional[float],
        feasibility_band: Optional[float],
    ) -> RBFSurface:
        for candidate in self.model.implicit_surfaces:
            if candidate.name == surface:
                if not isinstance(candidate, RBFSurface):
                    raise TypeError(
                        f"surface {surface!r} is not an rbf surface; only rbf "
                        "surfaces carry coefficient controls"
                    )
                existing = candidate.control
                control_id = block_id or (existing.id if existing else surface)
                candidate.control = ImplicitSurfaceControl(
                    control_id,
                    maximum_displacement=maximum_displacement,
                    feasibility_band=feasibility_band,
                )
                return candidate
        names = [s.name for s in self.model.implicit_surfaces]
        raise KeyError(f"model has no implicit surface {surface!r}; known: {names}")

    def surface_control_id(self, surface: str, default: str) -> str:
        """Return the control id already on ``surface``, else ``default``."""

        for candidate in self.model.implicit_surfaces:
            if candidate.name == surface:
                existing = getattr(candidate, "control", None)
                return existing.id if existing is not None else default
        return default

    def register_property_space(self, name: str, space: MeshPropertySpace) -> None:
        if name in self.model.property_spaces or name in self.property_spaces:
            raise ValueError(f"property space {name!r} is already declared")
        self.model.property_spaces[name] = space
        self.property_spaces[name] = space

    # -- acquisition --------------------------------------------------------

    def source_ids(self) -> List[int]:
        acquisition = self.simulation.acquisition
        count = acquisition.known_source_point_count()
        if count is None:
            raise UnresolvedControlError(
                "the acquisition's physical source count is not known locally"
            )
        if count == 0:
            raise ValueError("the acquisition declares no physical sources")
        return list(range(1, int(count) + 1))

    def source_kind(self) -> str:
        geometry = self.simulation.acquisition.source_geometry
        return str(geometry.kind)

    def source_coordinates(self) -> Optional[np.ndarray]:
        """Return the inline source coordinates in metres (Sauce's frame)."""

        try:
            coords = self.simulation.acquisition.source_point_coords()
            factors = source_metres_per_unit(self.simulation)
        except Exception:
            return None
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or not coords.size:
            return None
        if factors is not None and factors.size == coords.shape[0]:
            coords = coords * factors[:, None]
        return coords

    def material_control(self, basis: str) -> Any:
        for subdomain in self.model.subdomains:
            for prop in (
                *subdomain.properties.values(),
                *getattr(subdomain, "fields", {}).values(),
            ):
                if isinstance(prop, ParameterizedProperty) and prop.id == basis:
                    return prop.control
        raise KeyError(f"no parameterized property has block id {basis!r}")

    def resolve_basis(self, basis: str) -> str:
        """Return the unqualified material block id addressed by ``basis``.

        ``basis`` is a user key or address of a material block in the same
        space (``vp``, ``grid.vp``), or the id of a material control map that
        the simulation already carries (``acoustic_vp``).
        """

        if basis in self.material_ids:
            return self.material_ids[basis]
        try:
            self.material_control(basis)
        except KeyError:
            known = sorted(set(self.material_ids) | set(self.material_ids.values()))
            raise KeyError(
                f"reflectivity basis {basis!r} names no material block of the "
                f"space or parameterized property of the simulation; known: {known}"
            ) from None
        return basis

    def layer_index(self, name: str) -> int:
        """Return the one-based ``Model.subdomains`` index of layer ``name``."""

        for index, subdomain in enumerate(self.model.subdomains, start=1):
            if subdomain.name == name:
                return index
        names = [s.name for s in self.model.subdomains]
        raise KeyError(f"model has no subdomain {name!r}; known: {names}")


# ---------------------------------------------------------------------------
# block specifications
# ---------------------------------------------------------------------------


class _BlockSpec(UnitInputs):
    """Common behaviour of the frozen block dataclasses.

    Bare lengths (``_unit_inputs``) and bare ``limits`` are read in the bound
    simulation's default units, so :func:`~frequensolve.units.check_units`
    reports them here: a bare limit in the default units of its property.
    """

    id: Optional[str]

    def _limit_properties(self) -> Tuple[str, ...]:
        """Return the properties whose values ``limits`` bound."""

        prop = getattr(self, "prop", None)
        return (prop,) if prop else tuple(getattr(self, "props", ()) or ())

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        yield from super()._unitless_inputs(defaults)
        limits = getattr(self, "limits", None)
        if limits is None or getattr(self, "transform", None) == "logit":
            return  # logit limits are fractions
        bare = [v for v in limits if v is not None and not is_quantity(v)]
        if not _is_unitless(bare):
            return
        defaults = _as_unit_defaults(defaults)
        seen = set()
        for prop in self._limit_properties():
            units = property_default_units(prop, defaults)
            if units and units not in seen:
                seen.add(units)
                yield "limits", units, bare

    def default_key(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def block_id(self, key: str) -> str:
        return self.id or key

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        raise NotImplementedError


@dataclass(frozen=True)
class DepthProfile(_BlockSpec):
    """One-dimensional vertical hat or B-spline profile of a property.

    A depth profile is always vertical; ``datum`` says where depth is
    measured from:

    - ``"top"`` (default): depth below the subdomain's upper surface,
      following that surface (an internal surface-relative system
      ``<upper surface>_depth`` with a ``depth`` axis is created on the
      bound simulation copy).
    - ``"global"``: the model's global vertical coordinate ``z``; the
      extent is ``[min(upper surface), max(lower surface)]``.
    - a coordinate-system name registered on the simulation (e.g. a
      user-authored seabed-relative system): its one vertical axis
      (direction ``z``), oriented by the axis' ``positive``.
    - a model-surface name: depth below that surface (the extent is the
      subdomain's span measured from it and need not start at 0).

    Keywords win over names; a name that is both a coordinate system and a
    surface raises.

    Args:
        prop: Material property name (``vp``, ``rho`` ...).
        subdomain: Layer or subdomain the profile lives in.
        datum: Where depth is measured from (see above).
        spacing: Maximum node spacing; nodes end exactly at the extent.
        count: Number of coefficients.
        nodes: Explicit uniform node coordinates (hat) or breakpoints
            (B-spline) in the datum frame (depth below the datum, global
            ``z`` for ``"global"``).  Exactly one of ``spacing``, ``count``
            and ``nodes``.
        transform: Sauce control transform.
        limits: Optional ``(lower, upper)`` physical value limits.  A constant
            reference property gives scalar optimizer bounds; a varying one
            (profile, xarray, readable file, expression) gives one bound per
            coefficient from the reference at the coefficient's node, taken
            as the tightest bound along the node's iso-line through the
            subdomain.  Hat bounds are exact at the nodes; B-spline bounds
            are evaluated at the Greville abscissae and constrain the
            coefficients, so the field between nodes honours them only
            approximately.
        degree: B-spline degree; ``None`` selects the compact ``hat`` map.
        id: Block id (``model.<id>``); defaults to the space key.
        extrapolate: Behaviour outside the profile's node span: ``"zero"``
            (default) leaves the reference property there; ``"hold"``
            continues the first and last values outward, so explicit
            ``nodes`` covering part of the subdomain still update all of it.
    """

    prop: str
    subdomain: str
    datum: str = "top"
    spacing: Any = None
    count: Optional[int] = None
    nodes: Any = None
    transform: str = "identity"
    limits: Any = None
    degree: Optional[int] = None
    id: Optional[str] = None
    extrapolate: str = "zero"

    # Bare nodes are reported on the bound control, which keeps them bare.
    _unit_inputs = {"spacing": "length"}

    def __post_init__(self) -> None:
        object.__setattr__(self, "prop", str(self.prop).strip())
        object.__setattr__(self, "subdomain", str(self.subdomain).strip())
        if not isinstance(self.datum, str) or not self.datum.strip():
            raise ValueError("DepthProfile datum must be a non-empty string")
        object.__setattr__(self, "datum", self.datum.strip())
        if not self.prop or not self.subdomain:
            raise ValueError("DepthProfile requires prop and subdomain")
        given = [
            name
            for name, value in (
                ("spacing", self.spacing),
                ("count", self.count),
                ("nodes", self.nodes),
            )
            if value is not None
        ]
        if len(given) != 1:
            raise ValueError("DepthProfile needs exactly one of spacing, count, nodes")
        if self.count is not None:
            count = int(self.count)
            if count < 2:
                raise ValueError("DepthProfile count must be at least 2")
            object.__setattr__(self, "count", count)
        if self.spacing is not None and not is_quantity(self.spacing):
            spacing = float(self.spacing)
            if not math.isfinite(spacing) or spacing <= 0.0:
                raise ValueError("DepthProfile spacing must be finite and positive")
            object.__setattr__(self, "spacing", spacing)
        if self.nodes is not None:
            nodes = self.nodes
            if is_quantity(nodes):
                pass
            else:
                nodes = np.asarray(nodes, dtype=np.float64)
                if nodes.ndim != 1 or nodes.size < 2:
                    raise ValueError("DepthProfile nodes must be a 1-D array of >= 2")
                if not np.all(np.isfinite(nodes)) or np.any(np.diff(nodes) <= 0.0):
                    raise ValueError("DepthProfile nodes must be finite and increasing")
                object.__setattr__(self, "nodes", tuple(float(v) for v in nodes))
        object.__setattr__(self, "transform", _validate_transform(self.transform))
        object.__setattr__(self, "limits", _validate_limits(self.limits))
        if self.degree is not None:
            degree = int(self.degree)
            if degree < 1:
                raise ValueError("B-spline degree must be at least 1")
            object.__setattr__(self, "degree", degree)
        if self.id is not None:
            object.__setattr__(self, "id", _hdf5_safe_id(self.id, "block id"))
        object.__setattr__(self, "extrapolate", _validate_extrapolate(self.extrapolate))

    @classmethod
    def bspline(
        cls, prop: str, subdomain: str, *, degree: int = 3, **kwargs: Any
    ) -> DepthProfile:
        """Return a B-spline profile with open-uniform knots over the extent."""

        return cls(prop, subdomain, degree=degree, **kwargs)

    def default_key(self) -> str:
        return self.id or self.prop

    def _node_values(
        self, ctx: Optional[_BindContext]
    ) -> Tuple[np.ndarray, Optional[str]]:
        nodes = self.nodes
        if is_quantity(nodes):
            if ctx is None:
                raise UnresolvedControlError("unit-bearing nodes need a simulation")
            magnitudes = [ctx.length(v)[0] for v in nodes]
            return (
                np.asarray(magnitudes, dtype=np.float64),
                ctx.length_units,
            )
        return np.asarray(nodes, dtype=np.float64), None

    def _datum(self, ctx: Optional[_BindContext]) -> _Datum:
        if ctx is not None:
            return ctx.resolve_datum(self.subdomain, self.datum)
        if self.datum == "global":
            return _Datum("z", "global", "z", "z", True)
        raise UnresolvedControlError(
            f"DepthProfile datum {self.datum!r} needs a simulation to anchor its "
            "axis; bind the space first"
        )

    def build_control(
        self, ctx: Optional[_BindContext]
    ) -> Tuple[Union[HatControl, BSplineControl], _Datum, Tuple[float, float]]:
        """Return ``(control, datum, extent)`` with zero coefficients."""

        units: Optional[str] = None
        if self.nodes is not None:
            nodes, units = self._node_values(ctx)
            datum = self._datum(ctx)
            extent = (float(nodes[0]), float(nodes[-1]))
            if self.degree is None:
                try:
                    spacing = _uniform_step(nodes, "hat profile nodes")
                except ValueError as exc:
                    raise ValueError(
                        "hat profiles require uniformly spaced nodes"
                    ) from exc
                control: Union[HatControl, BSplineControl] = HatControl(
                    axis=datum.axis,
                    spacing=spacing,
                    origin=float(nodes[0]),
                    coefficients=np.zeros(nodes.size),
                    coordinate_system=datum.system,
                    units=units,
                    extrapolate=self.extrapolate,
                )
            else:
                degree = self.degree
                knots = np.concatenate(
                    ([nodes[0]] * degree, nodes, [nodes[-1]] * degree)
                )
                control = BSplineControl(
                    axis=datum.axis,
                    knots=knots,
                    degree=degree,
                    coefficients=np.zeros(knots.size - degree - 1),
                    coordinate_system=datum.system,
                    units=units,
                    extrapolate=self.extrapolate,
                )
            return control, datum, extent
        if ctx is None:
            raise UnresolvedControlError(
                f"DepthProfile({self.prop!r}, {self.subdomain!r}) needs a simulation "
                "to derive its extent; bind the space first"
            )
        datum = self._datum(ctx)
        extent = ctx.profile_extent(self.subdomain, datum)
        units = ctx.length_units  # of the extent, and so of the control
        length = extent[1] - extent[0]
        if length <= 0.0:
            raise ValueError(
                f"subdomain {self.subdomain!r} has no extent along {datum.label!r}"
            )
        if self.spacing is not None:
            spacing = ctx.length(self.spacing)[0]
            if self.degree is None:
                count, spacing = _fit_uniform(extent, spacing)
            else:
                spans = max(1, int(math.ceil(length / spacing - 1e-9)))
                count = spans + self.degree
        else:
            count = int(self.count)
            spacing = length / (count - 1)
        if self.degree is None:
            control = HatControl(
                axis=datum.axis,
                spacing=spacing,
                origin=extent[0],
                coefficients=np.zeros(count),
                coordinate_system=datum.system,
                units=units,
                extrapolate=self.extrapolate,
            )
        else:
            control = BSplineControl(
                axis=datum.axis,
                knots=_open_uniform_knots(extent, count, self.degree),
                degree=self.degree,
                coefficients=np.zeros(count),
                coordinate_system=datum.system,
                units=units,
                extrapolate=self.extrapolate,
            )
        return control, datum, extent

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        control, datum, _extent = self.build_control(ctx)
        block_id = self.block_id(key)
        if ctx is None and self.limits is not None:
            raise UnresolvedControlError(
                "limits need the reference property; bind the space to a simulation"
            )
        lower: Any = -math.inf
        upper: Any = math.inf
        value_units = None
        if ctx is not None:
            existing = ctx.install_property(
                self.subdomain, self.prop, block_id, control, self.transform
            )
            lower, upper = _material_bounds(
                ctx,
                f"model.{block_id}",
                self.subdomain,
                self.prop,
                existing,
                self.transform,
                self.limits,
                control,
            )
            value_units = _coefficient_units(ctx, self.prop, existing, self.transform)
        coordinates = np.asarray(control.coordinates, dtype=np.float64)
        return [
            ResolvedBlock(
                name=f"model.{block_id}",
                key=key,
                address=key,
                size=control.size,
                kind="profile",
                control=control,
                transform=self.transform,
                lower=lower,
                upper=upper,
                dims=(datum.dim,),
                coords={datum.dim: coordinates},
                units=control.units,
                coordinate_system=datum.system,
                baseline=np.zeros(control.size),
                prop=self.prop,
                subdomain=self.subdomain,
                axis_label=datum.label,
                downward=datum.downward,
                value_units=value_units,
            )
        ]


def _grid_degree(value: Any) -> int:
    integral = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not integral or not 1 <= int(value) <= _TENSOR_BSPLINE_MAX_DEGREE:
        raise ValueError(
            "GridParameters degree must be an integer between 1 and "
            f"{_TENSOR_BSPLINE_MAX_DEGREE}; got {value!r}"
        )
    return int(value)


def _axis_mapping(value: Any, label: str) -> Dict[str, Any]:
    """Return a ``{axis: value}`` copy with stripped, distinct axis names."""

    if not isinstance(value, Mapping) or not value:
        raise ValueError(
            f"GridParameters {label} must be a non-empty mapping of axis names"
        )
    mapping: Dict[str, Any] = {}
    for axis, item in value.items():
        name = str(axis).strip()
        if not name:
            raise ValueError(f"GridParameters {label} axis names cannot be empty")
        if name in mapping:
            raise ValueError(f"GridParameters {label} repeats axis {name!r}")
        mapping[name] = item
    return mapping


def _axis_coordinates(values: Any, label: str, *, breakpoints: bool) -> Any:
    """Validate per-axis coordinates; plain numbers become a float tuple.

    Pint lengths are kept (as a 1-D quantity) and converted when the space
    binds.  ``breakpoints`` requires at least two strictly increasing values.
    """

    quantity = is_quantity(values)
    magnitude = values.magnitude if quantity else values
    array = np.atleast_1d(np.asarray(magnitude, dtype=np.float64))
    if array.ndim != 1 or array.size < (2 if breakpoints else 1):
        size = "at least two values" if breakpoints else "at least one value"
        raise ValueError(f"GridParameters {label} need a 1-D array of {size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"GridParameters {label} must be finite")
    if breakpoints and np.any(np.diff(array) <= 0.0):
        raise ValueError(f"GridParameters {label} must be strictly increasing")
    if quantity:
        from frequensolve.units import Q_

        return Q_(array, values.units)
    return tuple(float(v) for v in array)


def _lattice_frame(ctx: Optional[_BindContext], system: str) -> Any:
    """Return the simulation's coordinate system ``system`` names, if any.

    ``None`` for the global system, without a simulation, or for a name the
    simulation does not register (reported where the lattice is bound).
    """

    if ctx is None or system == "global" or ctx.is_global(system):
        return None
    try:
        return ctx.coordinate_system(system)
    except KeyError:
        return None


@dataclass(frozen=True)
class GridParameters(_BlockSpec):
    """Tensor-product hat or B-spline control over a subdomain.

    Every axis has its own one-dimensional basis and the control is their
    tensor product, independent of the simulation mesh; coefficients are
    stored with the first axis fastest.  The ``spacing``, ``shape`` and
    ``grid`` layouts place uniform nodes over the subdomain's bounding box
    along the global axes ``x, [y,] z`` (or over the grid); with every
    ``degree`` one that is the compact tensor-hat lattice
    (:class:`~frequensolve.model.parameterization.TensorHatControl`, at most
    two coefficients per axis contribute at a point), and a degree above one
    on any axis turns the same uniform nodes into the breakpoints of a
    :class:`~frequensolve.model.parameterization.TensorBSplineControl`.
    Explicit ``nodes`` name the axes of ``coordinate_system`` in coefficient
    storage order and always give a tensor B-spline with open knots on the
    (possibly nonuniform) breakpoints: degree ``p`` on ``m`` breakpoints has
    ``m + p - 1`` coefficients, and degree one is the hat basis on them.  For
    example ``nodes={"x": anchors, "z": depths}, degree={"z": 3}`` blends a
    smooth cubic depth profile linearly between lateral anchors.

    The node coordinate of a coefficient is its hat node, or along a B-spline
    axis its Greville abscissa (coefficient ``i`` sits at the mean of knots
    ``i + 1 .. i + degree``); with open knots the first and last abscissae are
    the end breakpoints.  Limits
    against a varying reference are evaluated at these tensor nodes (in a
    named system located through it: every axis must follow one physical
    direction, e.g. a lateral ``x`` and a depth below a surface), so for
    degree above one they bound the coefficients and the field between
    nodes only approximately.

    ``pin_zero`` fixes coefficients at zero (lower = upper = 0, replacing the
    limit bounds there): every coefficient whose node coordinate along a
    listed axis matches one of the listed values.  With ``extrapolate="hold"`` a
    pinned edge column makes the update taper to zero at it and stay zero
    beyond it, and a pinned bottom row confines the update to the depths
    above it.

    Args:
        props: One property name or a list of names; one block per property.
        subdomain: Subdomain whose bounding box the lattice covers; ``None``
            covers the whole model.
        spacing: Maximum spacing per axis (``x, [y,] z``) or one scalar.
        shape: Node (breakpoint) count per axis.
        grid: Explicit :class:`~frequensolve.geometry.grids.CartesianGrid`;
            its own coordinate system and units are used.
        transform: Sauce control transform shared by every property.
        limits: Optional ``(lower, upper)`` physical limits (all properties);
            with a varying reference property the bounds are per tensor node
            (see :class:`DepthProfile` and above).
        id: Block id prefix; blocks are ``model.<id>`` for one property and
            ``model.<id>_<prop>`` for several.
        extrapolate: Behaviour outside the knot spans along every axis:
            ``"zero"`` (default) leaves the reference property there;
            ``"hold"`` continues the boundary rows and columns outward, so an
            explicit ``grid`` or ``nodes`` over part of the subdomain (a few
            columns over a receiver stretch, say) still reaches the domain
            edges without extra nodes.
        nodes: Mapping of axis name to strictly increasing breakpoints (at
            least two) in ``coordinate_system``, as numbers in the model's
            coordinate units or Pint lengths; angle axes (``theta``, ``lon``,
            ...) take bare angles in the default angle or Pint angles. The
            mapping order is the coefficient storage order.  Exclusive with
            ``spacing``, ``shape`` and ``grid``.
        degree: B-spline degree of every axis, or a mapping of axis name to
            degree (missing axes default to 1); 1 to 7.
        coordinate_system: Frame of the ``nodes`` axes (default
            ``"global"``), e.g. a surface-relative system with the lateral
            axis ``x`` and the depth ``z`` below a seabed.  Only meaningful
            with ``nodes``; a ``grid`` carries its own system.
        pin_zero: Mapping of axis name to node coordinates (in the control's
            coordinate units, or Pint lengths and angles) whose coefficients
            are fixed at zero.  A value that is not a node coordinate of that
            axis raises.
    """

    props: Any
    subdomain: Optional[str] = None
    spacing: Any = None
    shape: Any = None
    grid: Any = None
    transform: str = "identity"
    limits: Any = None
    id: Optional[str] = None
    extrapolate: str = "zero"
    nodes: Any = None
    degree: Any = 1
    coordinate_system: Optional[str] = None
    pin_zero: Any = None

    # Spacing lattices cover the global (length) axes. Bare nodes are
    # reported on the bound control, which keeps them bare.
    _unit_inputs = {"spacing": "length"}

    def __post_init__(self) -> None:
        props = self.props
        if isinstance(props, str):
            props = (props,)
        props = tuple(str(p).strip() for p in props)
        if not props or any(not p for p in props) or len(set(props)) != len(props):
            raise ValueError(
                "GridParameters requires distinct non-empty property names"
            )
        object.__setattr__(self, "props", props)
        if self.subdomain is not None:
            object.__setattr__(self, "subdomain", str(self.subdomain).strip() or None)
        given = [
            name
            for name, value in (
                ("spacing", self.spacing),
                ("shape", self.shape),
                ("grid", self.grid),
                ("nodes", self.nodes),
            )
            if value is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "GridParameters needs exactly one of spacing, shape, grid, nodes"
            )
        if self.nodes is not None:
            nodes = {
                axis: _axis_coordinates(
                    values, f"nodes of axis {axis!r}", breakpoints=True
                )
                for axis, values in _axis_mapping(self.nodes, "nodes").items()
            }
            if len(nodes) not in (2, 3):
                raise ValueError("GridParameters nodes need two or three axes")
            object.__setattr__(self, "nodes", nodes)
        if isinstance(self.degree, Mapping):
            degree: Any = {
                axis: _grid_degree(value)
                for axis, value in _axis_mapping(self.degree, "degree").items()
            }
        else:
            degree = _grid_degree(self.degree)
        object.__setattr__(self, "degree", degree)
        if self.coordinate_system is not None:
            system = str(self.coordinate_system).strip()
            if not system:
                raise ValueError("GridParameters coordinate_system cannot be empty")
            object.__setattr__(self, "coordinate_system", system)
            if self.grid is not None:
                own = getattr(self.grid, "system", None) or "global"
                if system != own:
                    raise ValueError(
                        f"GridParameters coordinate_system {system!r} conflicts "
                        f"with the grid's own system {own!r}; a grid carries its "
                        "own coordinate system"
                    )
            elif self.nodes is None and system != "global":
                raise ValueError(
                    f"GridParameters coordinate_system {system!r} applies to "
                    "explicit nodes; spacing and shape lattices cover the global "
                    "bounding box"
                )
        if self.pin_zero is not None:
            pins = {
                axis: _axis_coordinates(
                    values, f"pin_zero of axis {axis!r}", breakpoints=False
                )
                for axis, values in _axis_mapping(self.pin_zero, "pin_zero").items()
            }
            object.__setattr__(self, "pin_zero", pins)
        if self.shape is not None:
            shape = tuple(int(n) for n in np.asarray(self.shape).reshape(-1))
            if len(shape) not in (2, 3) or any(n < 2 for n in shape):
                raise ValueError("GridParameters shape needs 2 or 3 counts of >= 2")
            object.__setattr__(self, "shape", shape)
        if self.spacing is not None:
            spacing = self.spacing
            if is_quantity(spacing) or not hasattr(spacing, "__len__"):
                spacing = (spacing,)
            spacing = tuple(spacing)
            for value in spacing:
                magnitude = value.magnitude if is_quantity(value) else float(value)
                if not np.all(np.isfinite(magnitude)) or np.any(
                    np.asarray(magnitude) <= 0.0
                ):
                    raise ValueError("GridParameters spacing must be positive")
            object.__setattr__(self, "spacing", spacing)
        object.__setattr__(self, "transform", _validate_transform(self.transform))
        object.__setattr__(self, "limits", _validate_limits(self.limits))
        if self.id is not None:
            object.__setattr__(self, "id", _hdf5_safe_id(self.id, "block id"))
        object.__setattr__(self, "extrapolate", _validate_extrapolate(self.extrapolate))

    def __repr__(self) -> str:
        # The repr keys layout fingerprints (``ImagingProblem.with_controls``);
        # default spline fields stay out so tensor-hat specs keep their keys.
        parts = [
            f"{item.name}={getattr(self, item.name)!r}"
            for item in fields(self)
            if item.name not in _GRID_SPLINE_FIELDS
            or getattr(self, item.name) != item.default
        ]
        return f"{type(self).__qualname__}({', '.join(parts)})"

    def default_key(self) -> str:
        if self.id:
            return self.id
        return self.props[0] if len(self.props) == 1 else "grid"

    def block_ids(self, key: str) -> Dict[str, str]:
        base = self.block_id(key)
        if len(self.props) == 1:
            return {self.props[0]: base}
        return {prop: f"{base}_{prop}" for prop in self.props}

    def build_control(
        self, ctx: Optional[_BindContext]
    ) -> Union[TensorHatControl, TensorBSplineControl]:
        """Return the shared tensor control with zero coefficients.

        Explicit ``nodes`` give a tensor B-spline; the uniform layouts give a
        tensor-hat lattice when every degree is one and otherwise a tensor
        B-spline whose breakpoints are the lattice nodes.
        """

        if self.nodes is not None:
            return self._node_control(ctx)
        lattice = self._lattice(ctx)
        degrees = self._axis_degrees(lattice.axes)
        if all(degree == 1 for degree in degrees):
            return lattice
        return TensorBSplineControl.from_nodes(
            lattice.axes,
            lattice.axis_coordinates,
            degree=degrees,
            coordinate_system=lattice.coordinate_system,
            units=lattice.units,
            extrapolate=lattice.extrapolate,
        )

    def _axis_degrees(self, axes: Sequence[str]) -> Tuple[int, ...]:
        if not isinstance(self.degree, Mapping):
            return (int(self.degree),) * len(axes)
        unknown = [axis for axis in self.degree if axis not in axes]
        if unknown:
            raise ValueError(
                f"GridParameters degree names axes {unknown} that are not lattice "
                f"axes {list(axes)}"
            )
        return tuple(int(self.degree.get(axis, 1)) for axis in axes)

    def _node_control(self, ctx: Optional[_BindContext]) -> TensorBSplineControl:
        """Return the tensor B-spline with open knots on the explicit nodes."""

        system = self.coordinate_system or "global"
        axes = tuple(self.nodes)
        frame = _lattice_frame(ctx, system)
        angles = [_axis_dimension(frame or system, axis) == "angle" for axis in axes]
        breakpoints: List[Any] = []
        units: List[Optional[str]] = [None] * len(axes)
        for k, axis in enumerate(axes):
            values = self.nodes[axis]
            # Angle nodes keep their own units; lengths share the model's.
            if is_quantity(values) and not angles[k]:
                if ctx is None:
                    raise UnresolvedControlError("unit-bearing nodes need a simulation")
                values = [ctx.length(value)[0] for value in values]
                units = [None if angle else ctx.length_units for angle in angles]
            breakpoints.append(values)
        if ctx is not None:
            if system == "global":
                physical = _axis_names(ctx.dimension)
                unknown = [axis for axis in axes if axis not in physical]
                if unknown:
                    raise ValueError(
                        f"GridParameters nodes axes {unknown} are not global axes "
                        f"{list(physical)}"
                    )
            elif not ctx.is_global(system):
                try:
                    frame = ctx.coordinate_system(system)
                except KeyError:
                    known = [s.name for s in ctx.simulation.coordinate_systems]
                    raise ValueError(
                        f"GridParameters coordinate_system {system!r} is not "
                        f"registered on the simulation; known: {known}"
                    ) from None
                for axis in axes:
                    ctx._axis_direction(frame, axis)
        return TensorBSplineControl.from_nodes(
            axes,
            breakpoints,
            degree=self._axis_degrees(axes),
            coordinate_system=system,
            units=units,
            extrapolate=self.extrapolate,
        )

    def _pinned(self, control: Any, ctx: Optional[_BindContext]) -> np.ndarray:
        """Return the coefficients ``pin_zero`` fixes (first axis fastest)."""

        axes = tuple(control.axes)
        nodes = control.axis_coordinates
        index = np.unravel_index(
            np.arange(control.size), tuple(n.size for n in nodes), order="F"
        )
        pinned = np.zeros(control.size, dtype=bool)
        for axis, values in self.pin_zero.items():
            if axis not in axes:
                raise ValueError(
                    f"GridParameters pin_zero axis {axis!r} is not a lattice axis "
                    f"{list(axes)}"
                )
            k = axes.index(axis)
            if is_quantity(values):
                system = control.coordinate_system or "global"
                frame = _lattice_frame(ctx, system)
                if control.axis_units[k] is not None:
                    values = values.to(control.axis_units[k]).magnitude
                elif _axis_dimension(frame or system, axis) == "angle":
                    # Bare lattice angles are in the system's angle_units,
                    # else the default angle.
                    simulation = None if ctx is None else ctx.simulation
                    angle = (
                        frame.angle_units
                        if frame is not None and frame.angle_units
                        else simulation_unit_defaults(simulation).unit_for("angle")
                    )
                    values = values.to(angle).magnitude
                elif ctx is None:
                    raise UnresolvedControlError(
                        "unit-bearing pin_zero coordinates need a simulation"
                    )
                else:
                    # Bare lattice nodes are in the default length.
                    values = [ctx.default_length(value) for value in values]
            coordinates = np.asarray(nodes[k], dtype=np.float64)
            tolerance = 1e-9 * float(coordinates[-1] - coordinates[0])
            for value in np.atleast_1d(np.asarray(values, dtype=np.float64)):
                hit = np.isclose(coordinates, value, rtol=0.0, atol=tolerance)
                if not hit.any():
                    raise ValueError(
                        f"GridParameters pin_zero {axis}={value:g} is not a node "
                        f"coordinate of lattice axis {axis!r}; available: "
                        f"{np.round(coordinates, 12).tolist()}"
                    )
                pinned |= hit[index[k]]
        return pinned

    def _lattice(self, ctx: Optional[_BindContext]) -> TensorHatControl:
        """Return the uniform tensor-hat lattice of the spacing/shape/grid layout."""

        if self.grid is not None:
            grid = self.grid
            axes = tuple(str(d) for d in grid.dims)
            return TensorHatControl(
                axes=axes,
                shape=[int(n) for n in grid.n],
                origin=[float(v) for v in grid.x0],
                spacing=[float(v) for v in grid.dx],
                coefficients=np.zeros(int(np.prod(grid.n))),
                coordinate_system=grid.system or "global",
                units=grid.units or None,
                extrapolate=self.extrapolate,
            )
        if ctx is None:
            raise UnresolvedControlError(
                "GridParameters needs a simulation to derive its bounding box"
            )
        box = ctx.bounding_box(self.subdomain)
        axes = _axis_names(ctx.dimension)
        units = ctx.length_units  # of the bounding box, and so of the lattice
        shape: List[int] = []
        spacing: List[float] = []
        origin: List[float] = []
        if self.shape is not None:
            if len(self.shape) != len(axes):
                raise ValueError(f"GridParameters shape needs {len(axes)} counts")
            for axis, count in zip(axes, self.shape):
                lo, hi = box[axis]
                shape.append(count)
                spacing.append((hi - lo) / (count - 1))
                origin.append(lo)
        else:
            values = self.spacing
            if len(values) == 1:
                values = values * len(axes)
            if len(values) != len(axes):
                raise ValueError(f"GridParameters spacing needs {len(axes)} values")
            for axis, value in zip(axes, values):
                magnitude = ctx.length(value)[0]
                lo, hi = box[axis]
                count, fitted = _fit_uniform((lo, hi), magnitude)
                shape.append(count)
                spacing.append(fitted)
                origin.append(lo)
        return TensorHatControl(
            axes=axes,
            shape=shape,
            origin=origin,
            spacing=spacing,
            coefficients=np.zeros(int(np.prod(shape))),
            coordinate_system="global",
            units=units,
            extrapolate=self.extrapolate,
        )

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        control = self.build_control(ctx)
        if ctx is None and self.limits is not None:
            raise UnresolvedControlError(
                "limits need the reference property; bind the space to a simulation"
            )
        blocks: List[ResolvedBlock] = []
        ids = self.block_ids(key)
        coords = {
            axis: np.asarray(values, dtype=np.float64)
            for axis, values in zip(control.axes, control.axis_coordinates)
        }
        pinned = None if self.pin_zero is None else self._pinned(control, ctx)
        for prop, block_id in ids.items():
            lower: Any = -math.inf
            upper: Any = math.inf
            value_units = None
            if ctx is not None:
                targets = (
                    [ctx.subdomain(self.subdomain)]
                    if self.subdomain is not None
                    else list(ctx.model.subdomains)
                )
                if not targets:
                    raise ValueError("model has no subdomains")
                if self.subdomain is None and len(targets) > 1:
                    # Whole-model lattice: one block per property shared across
                    # subdomains is not expressible; require one subdomain
                    # owning the property.
                    owners = [
                        s
                        for s in targets
                        if canonical_property_name(prop) in s.properties
                        or prop in getattr(s, "fields", {})
                    ]
                    if len(owners) != 1:
                        raise ValueError(
                            f"GridParameters over the whole model needs exactly one "
                            f"subdomain owning {prop!r}; found {len(owners)}"
                        )
                    targets = owners
                existing = ctx.install_property(
                    targets[0].name,
                    prop,
                    block_id,
                    copy.deepcopy(control),
                    self.transform,
                )
                lower, upper = _material_bounds(
                    ctx,
                    f"model.{block_id}",
                    targets[0].name,
                    prop,
                    existing,
                    self.transform,
                    self.limits,
                    control,
                )
                value_units = _coefficient_units(ctx, prop, existing, self.transform)
            if pinned is not None:
                lower, upper = _pin_bounds(lower, upper, pinned, control.size)
            blocks.append(
                ResolvedBlock(
                    name=f"model.{block_id}",
                    key=key,
                    address=key if len(ids) == 1 else f"{key}.{prop}",
                    size=control.size,
                    kind="grid",
                    control=control,
                    transform=self.transform,
                    lower=lower,
                    upper=upper,
                    dims=tuple(control.axes),
                    coords=coords,
                    units=_coordinate_units(control),
                    coordinate_system=control.coordinate_system,
                    baseline=np.zeros(control.size),
                    prop=prop,
                    subdomain=self.subdomain,
                    value_units=value_units,
                )
            )
        return blocks


@dataclass(frozen=True)
class MeshParameters(_BlockSpec):
    """First-order nodal controls on a frozen mesh property space.

    Gravity uses the initial volume mesh nodes. For waves, supply both
    frequency and epw to size a material hierarchy. In both cases Sauce
    determines the coefficient count and records it in the control registry.

    Args:
        prop: Material property name.
        subdomain: Subdomain owning the property.
        frequency: Sizing frequency (hertz or a Pint frequency).
        epw: Elements per wavelength (scalar or per dimension).
        artifact: ``.h5`` artifact path; defaults to ``<id>.h5``.
        transform: Sauce control transform.
        limits: Optional physical value limits.
        id: Block id; defaults to the space key.
    """

    prop: Any
    subdomain: Optional[str] = None
    frequency: Any = None
    epw: Any = None
    _field_id: Optional[str] = field(default=None, repr=False, kw_only=True)
    artifact: Optional[str] = None
    transform: str = "identity"
    limits: Any = None
    id: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.prop, MaterialField):
            object.__setattr__(self, "_field_id", self.prop.identity)
            object.__setattr__(self, "prop", self.prop.name)
        object.__setattr__(self, "prop", str(self.prop).strip())
        object.__setattr__(self, "subdomain", str(self.subdomain or "").strip() or None)
        if not self.prop or (not self.subdomain and self._field_id is None):
            raise ValueError("MeshParameters requires prop and subdomain")
        # Validate frequency and epw eagerly through the contract class.
        if self.frequency is not None or self.epw is not None:
            MeshPropertySpace("probe.h5", self.frequency, self.epw)
        if self.artifact is not None:
            artifact = str(self.artifact).strip()
            if not artifact.endswith(".h5"):
                raise ValueError("MeshParameters artifact must be an .h5 path")
            object.__setattr__(self, "artifact", artifact)
        object.__setattr__(self, "transform", _validate_transform(self.transform))
        object.__setattr__(self, "limits", _validate_limits(self.limits))
        if self.id is not None:
            object.__setattr__(self, "id", _hdf5_safe_id(self.id, "block id"))

    def default_key(self) -> str:
        return self.id or self.prop

    def property_space(self, key: str) -> MeshPropertySpace:
        """Return the ``Model/property_spaces`` declaration for this block."""

        block_id = self.block_id(key)
        return MeshPropertySpace(
            self.artifact or f"{block_id}.h5", self.frequency, self.epw
        )

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        if ctx is None:
            raise UnresolvedControlError("MeshParameters needs a simulation")
        block_id = self.block_id(key)
        if getattr(ctx.simulation, "physics", None) == "gravity" and (
            self.frequency is not None or self.epw is not None
        ):
            raise ValueError(
                "Gravity uses the initial volume mesh. Omit frequency and epw."
            )
        if (
            self.frequency is None
            and self.epw is None
            and ctx.simulation.physics != "gravity"
        ):
            raise ValueError("Wave mesh controls require frequency and epw")
        ctx.register_property_space(block_id, self.property_space(key))
        control = MeshControl(space=block_id)
        if self._field_id is None:
            assert self.subdomain is not None
            subdomain, prop, auxiliary = self.subdomain, self.prop, False
        else:
            subdomain, prop, auxiliary = ctx.locate_field(
                self.prop, self._field_id, self.subdomain
            )
        existing = ctx.install_property(
            subdomain, prop, block_id, control, self.transform, auxiliary=auxiliary
        )
        lower, upper = (-math.inf, math.inf)
        if self.limits is not None:
            if _constant_value(existing) is None:
                raise ValueError(
                    f"limits of mesh block 'model.{block_id}' need a constant "
                    "reference property: mesh nodes are only known to Sauce"
                )
            # Limits and reference in the block's units, as for every other
            # material block; bare limits use the property's default units.
            lower, upper = _material_bounds(
                ctx,
                f"model.{block_id}",
                subdomain,
                prop,
                existing,
                self.transform,
                self.limits,
                control,
            )
        # Size unknown until Sauce writes the artifact; ``ControlSpace`` keeps
        # the block pending and ``with_manifest`` fills it in.
        return [
            ResolvedBlock(
                name=f"model.{block_id}",
                key=key,
                address=key,
                size=1,
                kind="mesh",
                control=control,
                transform=self.transform,
                lower=lower,
                upper=upper,
                prop=prop,
                subdomain=subdomain,
                value_units=_coefficient_units(ctx, prop, existing, self.transform),
            )
        ]


@dataclass(frozen=True)
class ScalarParameter(_BlockSpec):
    """One scalar update to an independent, spatially constant material input."""

    material: MaterialField = field(compare=False)
    subdomain: Optional[str] = None
    transform: str = "identity"
    limits: Any = None
    id: Optional[str] = None
    _field_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.material, MaterialField):
            raise TypeError("ScalarParameter requires a MaterialField")
        object.__setattr__(self, "_field_id", self.material.identity)
        object.__setattr__(self, "transform", _validate_transform(self.transform))
        object.__setattr__(self, "limits", _validate_limits(self.limits))
        if self.id is not None:
            object.__setattr__(self, "id", _hdf5_safe_id(self.id, "block id"))

    def default_key(self) -> str:
        return self.id or self.material.name

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        if ctx is None:
            raise UnresolvedControlError("ScalarParameter needs a simulation")
        block_id = self.block_id(key)
        domain, prop, auxiliary = ctx.locate_field(
            self.material.name, self._field_id, self.subdomain
        )
        # A held, degree-zero spline has one basis function identically one.
        control = BSplineControl(
            axis="z",
            knots=[0.0, 1.0],
            coefficients=[0.0],
            degree=0,
            units="m",
            extrapolate="hold",
        )
        original = ctx.install_property(
            domain, prop, block_id, control, self.transform, auxiliary=auxiliary
        )
        if _constant_value(original) is None:
            raise ValueError(f"ScalarParameter {key!r} needs a constant reference")
        lower, upper = _material_bounds(
            ctx,
            f"model.{block_id}",
            domain,
            prop,
            original,
            self.transform,
            self.limits,
            control,
        )
        return [
            ResolvedBlock(
                name=f"model.{block_id}",
                key=key,
                address=key,
                size=1,
                kind="scalar",
                control=control,
                transform=self.transform,
                lower=lower,
                upper=upper,
                prop=prop,
                subdomain=domain,
                baseline=np.zeros(1),
                value_units=_coefficient_units(ctx, prop, original, self.transform),
            )
        ]


@dataclass(frozen=True)
class InterfaceParameters(_BlockSpec):
    """Coefficient control of a radial-basis implicit surface.

    Args:
        surface: Name of the rbf surface on the model.
        maximum_displacement: Step limiter, a length quantity or a number in
            the simulation's default length (Sauce defaults to 0.25 x support
            radius).
        feasibility_band: Feasibility band, a length like
            ``maximum_displacement`` (Sauce defaults to the support radius).
        id: Control id (``model.<id>``); defaults to the surface's existing
            control id, else the space key, as for every other block:
            ``ControlSpace(salt=InterfaceParameters("salt_boundary"))`` names
            the block ``model.salt``.
    """

    surface: str
    maximum_displacement: Any = None
    feasibility_band: Any = None
    id: Optional[str] = None

    _unit_inputs = {"maximum_displacement": "length", "feasibility_band": "length"}

    def __post_init__(self) -> None:
        object.__setattr__(self, "surface", str(self.surface).strip())
        if not self.surface:
            raise ValueError("InterfaceParameters requires a surface name")
        for label in ("maximum_displacement", "feasibility_band"):
            value = getattr(self, label)
            if value is not None and not is_quantity(value):
                number = float(value)
                if not math.isfinite(number) or number <= 0.0:
                    raise ValueError(f"InterfaceParameters {label} must be positive")
                object.__setattr__(self, label, number)
        if self.id is not None:
            object.__setattr__(self, "id", _hdf5_safe_id(self.id, "control id"))

    def default_key(self) -> str:
        return self.id or self.surface

    def block_id(self, key: str) -> str:
        return self.id or key

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        if self.id is None and ctx is not None:
            # Name the block, like every other, by its space key.
            spec = replace(self, id=ctx.surface_control_id(self.surface, key))
            return spec.resolve(key, ctx)
        if ctx is None:
            raise UnresolvedControlError("InterfaceParameters needs a simulation")
        # Control lengths are in the surface's units: its own, else (bare
        # centers and coefficients) the simulation's default length.
        surface_units = next(
            (
                getattr(candidate, "units", None)
                for candidate in getattr(ctx.model, "implicit_surfaces", None) or ()
                if candidate.name == self.surface
            ),
            None,
        )

        def surface_length(value: Any) -> Optional[float]:
            if value is None:
                return None
            return ctx.default_length(value, surface_units)

        displacement = surface_length(self.maximum_displacement)
        band = surface_length(self.feasibility_band)
        surface = ctx.install_surface_control(self.surface, self.id, displacement, band)
        control_id = surface.control.id
        centers = np.asarray(surface.centers, dtype=np.float64)
        coords = {"center": np.arange(centers.shape[0])}
        for k, axis in enumerate(_axis_names(centers.shape[1])):
            coords[axis] = centers[:, k]
        # Centres and displacement coefficients share the surface's length.
        units = surface.units or ctx.unit_defaults.unit_for("length")
        return [
            ResolvedBlock(
                name=f"model.{control_id}",
                key=key,
                address=key,
                size=surface.size,
                kind="interface",
                control=surface,
                dims=("center",),
                coords=coords,
                units=units,
                value_units=units,
                coordinate_system="global",
                baseline=np.asarray(surface.coefficients, dtype=np.float64),
            )
        ]


@dataclass(frozen=True)
class SourceParameters(_BlockSpec):
    """Per-source position, mechanism, signature and signature-derivative blocks.

    Blocks are ordered quantity-major (``position`` of every source, then
    ``mechanism`` ...).  Position blocks are real with one entry per spatial
    dimension; the others are complex and interleaved.

    Args:
        sources: ``"all"`` or an iterable of one-based physical source ids.
        position: Whether to control source positions.
        mechanism: Whether to control the mechanism amplitudes.
        signature: Whether to control the complex source signature.
        signature_df: Whether to control the signature frequency derivative.
    """

    sources: Any = "all"
    position: bool = False
    mechanism: bool = False
    signature: bool = True
    signature_df: bool = False
    id: Optional[str] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        sources = self.sources
        if isinstance(sources, str):
            if sources.strip().lower() != "all":
                raise ValueError("sources must be 'all' or a list of source ids")
            object.__setattr__(self, "sources", "all")
        else:
            ids = tuple(int(v) for v in sources)
            if not ids or any(v < 1 for v in ids) or len(set(ids)) != len(ids):
                raise ValueError("source ids must be distinct positive integers")
            object.__setattr__(self, "sources", ids)
        for label in _SOURCE_QUANTITIES:
            object.__setattr__(self, label, bool(getattr(self, label)))
        if not any(getattr(self, label) for label in _SOURCE_QUANTITIES):
            raise ValueError("SourceParameters must enable at least one quantity")

    @property
    def quantities(self) -> Tuple[str, ...]:
        """Return the enabled quantities in block order."""

        return tuple(q for q in _SOURCE_QUANTITIES if getattr(self, q))

    def default_key(self) -> str:
        return "source"

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        if ctx is None:
            raise UnresolvedControlError("SourceParameters needs a simulation")
        available = ctx.source_ids()
        ids = available if self.sources == "all" else list(self.sources)
        unknown = sorted(set(ids) - set(available))
        if unknown:
            raise ValueError(f"acquisition has no source id(s) {unknown}")
        kind = ctx.source_kind()
        ctx.source_kinds.add(kind)
        dimension = ctx.dimension
        axes = _axis_names(dimension)
        coordinates = ctx.source_coordinates()
        blocks: List[ResolvedBlock] = []
        for quantity in self.quantities:
            for source_id in ids:
                if quantity == "position":
                    baseline = None
                    if coordinates is not None and source_id <= coordinates.shape[0]:
                        baseline = coordinates[source_id - 1, :dimension]
                    blocks.append(
                        ResolvedBlock(
                            name=f"source.{source_id}.position",
                            key=key,
                            address=f"{key}.position",
                            size=dimension,
                            kind="source",
                            components=axes,
                            baseline=baseline,
                            source_id=source_id,
                            quantity=quantity,
                        )
                    )
                    continue
                if quantity == "mechanism":
                    components = _mechanism_components(kind, dimension)
                    baseline = np.zeros(2 * components)
                elif quantity == "signature":
                    components = 1
                    baseline = np.array([1.0, 0.0])
                else:
                    components = 1
                    baseline = np.zeros(2)
                blocks.append(
                    ResolvedBlock(
                        name=f"source.{source_id}.{quantity}",
                        key=key,
                        address=f"{key}.{quantity}",
                        size=2 * components,
                        complex=True,
                        kind="source",
                        components=tuple(f"c{i + 1}" for i in range(components)),
                        baseline=baseline,
                        source_id=source_id,
                        quantity=quantity,
                    )
                )
        return blocks


@dataclass(frozen=True)
class ReflectivityField:
    """One ``fwi_operator.reflectivity.fields[]`` entry.

    ``ReflectivityField("ip", layer="sediment", basis="vp")`` is a contrast in
    the ``ip`` coordinate of the chart, in the layer named ``sediment``, on the
    spatial basis of the ``vp`` block.

    Args:
        name: Field name, registered as ``reflectivity.<name>``.
        layer: Material layer (model subdomain) name, or its one-based index.
        axis: Chart coordinate the field perturbs, by name or one-based
            index: ``vp``/``ip`` for ``vp_ip``, ``vp``/``vs``/``ip`` for
            ``vp_vs_ip`` and ``ip``/``is``/``rho`` for ``ip_is_rho`` (``ip``
            and ``is`` are the P and S impedances). Defaults to ``name`` when
            that is a chart coordinate.
        basis: Borrow the spatial basis of this material block id.
        control: Independent hat or B-spline control (or its mapping).
    """

    name: str
    layer: Union[int, str]
    axis: Union[int, str, None] = None
    basis: Optional[str] = None
    control: Any = None

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name or not (name[0].isalpha() and name.replace("_", "").isalnum()):
            raise ValueError("reflectivity field name must match [A-Za-z][A-Za-z0-9_]*")
        object.__setattr__(self, "name", name)
        if isinstance(self.layer, str):
            layer: Union[int, str] = self.layer.strip()
            if not layer:
                raise ValueError("reflectivity layer name must not be empty")
        else:
            layer = int(self.layer)
            if layer < 1:
                raise ValueError("reflectivity layer is one-based and positive")
        axis: Union[int, str, None] = self.axis
        if isinstance(axis, str):
            axis = axis.strip().lower()
            if axis not in {a for axes in _REFLECTIVITY_AXES.values() for a in axes}:
                raise ValueError(
                    f"reflectivity axis {self.axis!r} is not a chart coordinate; "
                    "use vp, vs, ip, is or rho"
                )
        elif axis is not None:
            axis = int(axis)
            if not 1 <= axis <= 3:
                raise ValueError("reflectivity axis must be between 1 and 3")
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "axis", axis)
        if (self.basis is None) == (self.control is None):
            raise ValueError("reflectivity fields need exactly one of basis or control")
        if self.basis is not None:
            # A user key or address of a material block in the same space
            # (``vp``, ``grid.vp``) or an unqualified / ``model.``-qualified
            # material control id; the bind resolves it to the id.
            basis = str(self.basis).strip()
            if basis.startswith("model."):
                basis = unqualified_block_name(basis)
            if not basis or "/" in basis:
                raise ValueError(
                    "reflectivity basis must name a material block (key, address "
                    "or control id)"
                )
            object.__setattr__(self, "basis", basis)
        if self.control is not None:
            control = self.control
            if isinstance(control, Mapping):
                from frequensolve.model.parameterization import control_from_fs

                control = control_from_fs(control)
            if isinstance(control, DepthProfile):
                # An own map authored like a material profile: ``subdomain``
                # fixes the extent and coordinate system, ``spacing`` /
                # ``count`` / ``nodes`` (and ``degree``) the basis.  Sauce
                # applies no transform or limits to reflectivity values.
                if control.transform != "identity":
                    raise ValueError(
                        "reflectivity controls carry no transform; use "
                        "transform='identity' on the DepthProfile"
                    )
                if control.limits is not None:
                    raise ValueError("reflectivity controls carry no limits")
            elif not isinstance(control, (HatControl, BSplineControl)):
                raise TypeError(
                    "reflectivity control must be a hat or B-spline control "
                    "or a DepthProfile"
                )
            object.__setattr__(self, "control", control)

    def layer_index(self, ctx: Optional[_BindContext] = None) -> int:
        """Return the one-based model subdomain index of the field's layer."""

        if isinstance(self.layer, int):
            return self.layer
        if ctx is None:
            raise UnresolvedControlError(
                f"reflectivity field {self.name!r} names layer {self.layer!r}; "
                "bind the space to a simulation to resolve it"
            )
        return ctx.layer_index(self.layer)

    def resolve_control(
        self, ctx: Optional[_BindContext]
    ) -> Union[HatControl, BSplineControl]:
        """Return the own hat/B-spline map with zero coefficients.

        A :class:`DepthProfile` own map derives its extent from its subdomain
        (needs ``ctx``); a concrete control is returned as authored.
        """

        control = self.control
        if control is None:
            raise ValueError(f"reflectivity field {self.name!r} borrows a basis")
        if isinstance(control, DepthProfile):
            if ctx is not None and ctx.is_layered:
                index = ctx.layer_index(control.subdomain)
                if index != self.layer_index(ctx):
                    raise ValueError(
                        f"reflectivity field {self.name!r} applies to layer "
                        f"{self.layer!r} but its DepthProfile lives in "
                        f"{control.subdomain!r} (layer {index})"
                    )
            resolved, _datum, _extent = control.build_control(ctx)
            return resolved
        return control

    def to_fs(self, ctx: Optional[_BindContext] = None) -> Dict[str, Any]:
        """Serialize this field for ``fwi_operator.reflectivity.fields``.

        With ``ctx`` the basis is resolved to the unqualified material block
        id and an own :class:`DepthProfile` map to its hat/B-spline map.
        """

        if not isinstance(self.axis, int):
            raise ValueError(
                f"reflectivity field {self.name!r} resolves its axis "
                f"{self.axis!r} in ReflectivityParameters"
            )
        payload: Dict[str, Any] = {
            "name": self.name,
            "layer": self.layer_index(ctx),
            "axis": self.axis,
        }
        if self.basis is not None:
            payload["basis"] = (
                self.basis if ctx is None else ctx.resolve_basis(self.basis)
            )
        else:
            payload["control"] = self.resolve_control(ctx).to_fs()
        return payload


def _chart_axis(field: ReflectivityField, parameterization: str) -> ReflectivityField:
    """Return ``field`` with its axis as the chart's one-based index."""

    axes = _REFLECTIVITY_AXES[parameterization]
    axis = field.axis
    if axis is None:
        if field.name.lower() not in axes:
            raise ValueError(
                f"reflectivity field {field.name!r} needs axis=, one of "
                f"{', '.join(axes)} for {parameterization}"
            )
        axis = field.name.lower()
    if isinstance(axis, str):
        if axis not in axes:
            raise ValueError(
                f"reflectivity axis {axis!r} is not a coordinate of "
                f"{parameterization}; use one of {', '.join(axes)}"
            )
        axis = axes.index(axis) + 1
    if axis > len(axes):
        raise ValueError(
            f"reflectivity axis must be <= {len(axes)} for {parameterization}"
        )
    return field if axis == field.axis else replace(field, axis=axis)


@dataclass(frozen=True)
class ReflectivityParameters(_BlockSpec):
    """Joint reflectivity fields (``fwi_operator.reflectivity``).

    Args:
        parameterization: ``vp_ip``, ``vp_vs_ip`` or ``ip_is_rho``.
        fields: Non-empty sequence of :class:`ReflectivityField`.
        workspace_mb: Deprecated and ignored; the retained joint source-batch
            workspace is indivisible.
    """

    parameterization: str = "vp_ip"
    fields: Any = ()
    workspace_mb: Optional[float] = None
    id: Optional[str] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        parameterization = str(self.parameterization).strip().lower()
        if parameterization not in _REFLECTIVITY_PARAMETERIZATIONS:
            raise ValueError(
                "reflectivity parameterization must be one of "
                + ", ".join(_REFLECTIVITY_PARAMETERIZATIONS)
            )
        object.__setattr__(self, "parameterization", parameterization)
        fields = tuple(
            f if isinstance(f, ReflectivityField) else ReflectivityField(**f)
            for f in (self.fields or ())
        )
        if not fields:
            raise ValueError("ReflectivityParameters requires at least one field")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError("reflectivity field names must be unique")
        fields = tuple(_chart_axis(f, parameterization) for f in fields)
        object.__setattr__(self, "fields", fields)
        if self.workspace_mb is not None:
            warnings.warn(WORKSPACE_DEPRECATION, DeprecationWarning, stacklevel=3)

    def default_key(self) -> str:
        return "reflectivity"

    def to_fs(self, ctx: Optional[_BindContext] = None) -> Dict[str, Any]:
        """Serialize the ``fwi_operator.reflectivity`` mapping.

        With ``ctx`` (a bind) bases resolve to unqualified material block ids
        and own :class:`DepthProfile` maps to their hat/B-spline maps.
        """

        payload: Dict[str, Any] = {
            "parameterization": self.parameterization,
            "fields": [f.to_fs(ctx) for f in self.fields],
        }
        return payload

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        blocks: List[ResolvedBlock] = []
        subdomains: Dict[str, Optional[str]] = {}
        for f in self.fields:
            if f.control is None:
                if ctx is None:
                    raise UnresolvedControlError(
                        f"reflectivity field {f.name!r} borrows basis {f.basis!r}; "
                        "bind the space to size it"
                    )
                control = ctx.material_control(ctx.resolve_basis(f.basis))
            else:
                control = f.resolve_control(ctx)
                if isinstance(f.control, DepthProfile):
                    subdomains[f.name] = f.control.subdomain
            size = control.size
            if size is None:
                raise UnresolvedControlError(
                    f"reflectivity basis {f.basis!r} is a mesh control whose size is "
                    "unknown until the manifest is read"
                )
            dims: Tuple[str, ...] = ()
            coords: Optional[Dict[str, np.ndarray]] = None
            label: Optional[str] = None
            downward = True
            if isinstance(control, (HatControl, BSplineControl)):
                if isinstance(f.control, (HatControl, BSplineControl)):
                    dim = control.axis  # authored as is
                else:
                    # a DepthProfile map (own or borrowed): same dimension
                    # naming as the material profiles
                    dim = (
                        "z"
                        if control.coordinate_system in (None, "global")
                        else "depth"
                    )
                if isinstance(f.control, DepthProfile) and ctx is not None:
                    datum = f.control._datum(ctx)
                    label, downward = datum.label, datum.downward
                dims = (dim,)
                coords = {dim: np.asarray(control.coordinates, dtype=np.float64)}
            elif isinstance(control, _TENSOR_CONTROLS):
                dims = tuple(control.axes)
                coords = {
                    axis: np.asarray(v, dtype=np.float64)
                    for axis, v in zip(control.axes, control.axis_coordinates)
                }
            blocks.append(
                ResolvedBlock(
                    name=f"reflectivity.{f.name}",
                    key=key,
                    address=f"{key}.{f.name}",
                    size=size,
                    kind="reflectivity",
                    control=control,
                    dims=dims,
                    coords=coords,
                    units=_coordinate_units(control),
                    coordinate_system=getattr(control, "coordinate_system", None),
                    baseline=np.zeros(size),
                    subdomain=subdomains.get(f.name),
                    axis_label=label,
                    downward=downward,
                )
            )
        if ctx is not None:
            ctx.reflectivity.append(self.to_fs(ctx))
        return blocks


@dataclass(frozen=True)
class _ManifestBlocks(_BlockSpec):
    """Blocks read from a ``fs-control-registry-1`` manifest."""

    blocks: Tuple[ResolvedBlock, ...]
    id: Optional[str] = field(default=None, init=False, repr=False)

    def default_key(self) -> str:
        return self.blocks[0].key

    def resolve(self, key: str, ctx: Optional[_BindContext]) -> List[ResolvedBlock]:
        return list(self.blocks)


BlockSpec = Union[
    DepthProfile,
    GridParameters,
    MeshParameters,
    InterfaceParameters,
    SourceParameters,
    ReflectivityParameters,
]
_MATERIAL_KINDS = {"profile", "grid", "mesh", "scalar"}


# ---------------------------------------------------------------------------
# support mask
# ---------------------------------------------------------------------------


class SupportMask(Mapping[str, np.ndarray]):
    """Per-DOF support flags of a space, addressable by block.

    ``mask[key]`` returns the boolean mask of one block (user key, address or
    qualified name) in the Sauce layout; ``np.asarray(mask)`` returns the
    concatenated mask over the whole Sauce layout.
    """

    def __init__(self, space: "ControlSpace"):
        self._space = space

    def __getitem__(self, key: str) -> np.ndarray:
        blocks = self._space._select(key)
        if len(blocks) == 1:
            return np.array(self._space._mask_of(blocks[0]), copy=True)
        return np.concatenate([self._space._mask_of(b) for b in blocks])

    def __iter__(self) -> Iterator[str]:
        return iter(self._space.blocks)

    def __len__(self) -> int:
        return len(self._space.blocks)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self.vector, dtype=dtype)

    @property
    def vector(self) -> np.ndarray:
        """Return the concatenated mask over the Sauce layout."""

        return np.concatenate(
            [self._space._mask_of(b) for b in self._space._resolved()]
        )

    @property
    def frozen_count(self) -> int:
        """Return the number of frozen DOFs."""

        return int(np.count_nonzero(~self.vector))

    def all(self) -> bool:
        """Return whether every DOF is supported."""

        return bool(np.all(self.vector))

    def __repr__(self) -> str:
        return f"SupportMask(frozen={self.frozen_count}, size={self._space.full_size})"


# ---------------------------------------------------------------------------
# control space
# ---------------------------------------------------------------------------


class ControlSpace(UnitInputs):
    """Ordered collection of control blocks defining an optimizer vector space.

    Construct from keyword blocks (``ControlSpace(vp=DepthProfile(...))``),
    a single positional block, or :meth:`from_manifest`.  Layout-dependent
    members (``size``, ``slices``, ``zeros`` ...) require every block to be
    resolved; blocks that depend on a simulation resolve through
    :meth:`bind`. :func:`~frequensolve.units.check_units` reports the bare
    lengths and limits of its blocks under their keys.
    """

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        """Yield ``(key, block spec)``; the bare inputs live on the specs."""

        return iter(dict(getattr(self, "_specs", None) or {}).items())

    def __init__(self, *blocks: Any, **named: Any):
        specs: Dict[str, Any] = {}
        for block in blocks:
            if isinstance(block, ControlSpace):
                for key, spec in block._specs.items():
                    if key in specs:
                        raise ValueError(f"duplicate control key {key!r}")
                    specs[key] = spec
                continue
            if not isinstance(block, _BlockSpec):
                raise TypeError(f"{type(block).__name__} is not a control block")
            key = block.default_key()
            if key in specs:
                raise ValueError(f"duplicate control key {key!r}")
            specs[key] = block
        for key, block in named.items():
            if not isinstance(block, _BlockSpec):
                raise TypeError(f"{key}: {type(block).__name__} is not a control block")
            if key in specs:
                raise ValueError(f"duplicate control key {key!r}")
            if not key.isidentifier():
                raise ValueError(f"control key {key!r} must be an identifier")
            specs[key] = block
        if not specs:
            raise ValueError("ControlSpace requires at least one block")
        self._specs: Dict[str, Any] = specs
        self._blocks: Optional[Tuple[ResolvedBlock, ...]] = None
        self._support: Dict[str, np.ndarray] = {}
        self._min_support: Optional[float] = None
        self._pending_mesh: bool = False
        self._try_resolve()

    # -- construction helpers ---------------------------------------------

    def _try_resolve(self) -> None:
        blocks: List[ResolvedBlock] = []
        try:
            for key, spec in self._specs.items():
                blocks.extend(spec.resolve(key, None))
        except UnresolvedControlError:
            self._blocks = None
            return
        self._set_blocks(blocks)

    def _set_blocks(self, blocks: Sequence[ResolvedBlock]) -> None:
        names = [b.name for b in blocks]
        if len(set(names)) != len(names):
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate qualified block name(s): {duplicates}")
        self._blocks = tuple(blocks)
        # Mesh blocks are sized by Sauce; until ``with_manifest`` supplies the
        # size they carry no baseline and the layout stays pending.
        self._pending_mesh = any(
            b.kind == "mesh" and b.baseline is None for b in blocks
        )

    def _clone(
        self, blocks: Sequence[ResolvedBlock], support: Mapping[str, np.ndarray]
    ) -> "ControlSpace":
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone._specs = {
            key: spec
            for key, spec in self._specs.items()
            if any(b.key == key for b in blocks)
        }
        clone._blocks = tuple(blocks)
        names = {b.name for b in blocks}
        clone._support = {
            n: np.array(m, copy=True) for n, m in support.items() if n in names
        }
        return clone

    @classmethod
    def from_manifest(cls, manifest: ControlRegistryManifest) -> "ControlSpace":
        """Build a fully resolved space from a registry manifest.

        Keys are the qualified block names; the active selection of the
        manifest is ignored (use :meth:`restrict`).  Baselines come from the
        manifest ``values`` when present.
        """

        values = manifest.unpack_state() if manifest.values.size else {}
        blocks: List[ResolvedBlock] = []
        for block in manifest.blocks:
            kind = "registry"
            source_id = None
            quantity = None
            if block.name.startswith("source."):
                kind = "source"
                parts = block.name.split(".")
                source_id = int(parts[1])
                quantity = parts[2]
            elif block.name.startswith("reflectivity."):
                kind = "reflectivity"
            blocks.append(
                ResolvedBlock(
                    name=block.name,
                    key=block.name,
                    address=block.name,
                    size=block.size,
                    complex=block.complex,
                    kind=kind,
                    units=block.units or None,
                    baseline=values.get(block.name),
                    source_id=source_id,
                    quantity=quantity,
                    components=tuple(block.components),
                    basis_identity=block.basis_identity,
                )
            )
        space = object.__new__(cls)
        space._specs = {b.name: _ManifestBlocks((b,)) for b in blocks}
        space._support = {}
        space._min_support = None
        space._pending_mesh = False
        space._set_blocks(blocks)
        return space

    def with_manifest(self, manifest: ControlRegistryManifest) -> "ControlSpace":
        """Return a copy whose block sizes agree with ``manifest``.

        Mesh blocks (sized by Sauce) take their size from the manifest; every
        other block must already match.  Blocks missing from the manifest
        raise.
        """

        layout = {block.name: block for block in manifest.blocks}
        blocks: List[ResolvedBlock] = []
        for block in self._resolved(allow_pending=True):
            registered = layout.get(block.name)
            if registered is None:
                raise ValueError(f"manifest does not register block {block.name!r}")
            if block.kind == "mesh":
                # Native MPI manifests describe rank-local slots, whereas
                # exported states/covectors use global material coefficient IDs.
                size = (
                    registered.global_dofs
                    if registered.distributed
                    else registered.size
                )
                if size is None or size < 1:
                    raise ValueError(
                        f"mesh block {block.name!r} lacks a global DOF count"
                    )
                blocks.append(
                    replace(
                        block,
                        size=size,
                        baseline=np.zeros(size),
                        basis_identity=registered.basis_identity,
                    )
                )
                continue
            if registered.size != block.size:
                raise ValueError(
                    f"block {block.name!r} has {block.size} DOFs locally but "
                    f"{registered.size} in the manifest"
                )
            blocks.append(block)
        clone = self._clone(blocks, self._support)
        clone._pending_mesh = False
        return clone

    # -- resolution ---------------------------------------------------------

    @property
    def resolved(self) -> bool:
        """Return whether every block has a known layout."""

        return self._blocks is not None and not self._pending_mesh

    def _resolved(self, allow_pending: bool = False) -> Tuple[ResolvedBlock, ...]:
        if self._blocks is None:
            raise UnresolvedControlError(
                "control space layout is unknown; bind it to a simulation first"
            )
        if self._pending_mesh and not allow_pending:
            raise UnresolvedControlError(
                "mesh control sizes are unknown until a control registry manifest "
                "is supplied (ControlSpace.with_manifest)"
            )
        return self._blocks

    def bind(self, simulation: Any) -> "BoundControlSpace":
        """Resolve every block against a deep copy of ``simulation``."""

        return BoundControlSpace(self, simulation)

    # -- introspection ------------------------------------------------------

    @property
    def keys(self) -> Tuple[str, ...]:
        """Return the user keys in order."""

        return tuple(self._specs)

    @property
    def specs(self) -> Dict[str, Any]:
        """Return ``key -> block specification``."""

        return dict(self._specs)

    def __getitem__(self, key: str) -> Any:
        return self._specs[key]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self._select(key)
        except KeyError:
            return False
        return True

    @property
    def blocks(self) -> Tuple[str, ...]:
        """Return the ordered qualified block names (``controls.active``)."""

        return tuple(b.name for b in self._resolved(allow_pending=True))

    @property
    def resolved_blocks(self) -> Tuple[ResolvedBlock, ...]:
        """Return the ordered resolved blocks."""

        return self._resolved(allow_pending=True)

    def block(self, name: str) -> ResolvedBlock:
        """Return the single resolved block addressed by ``name``."""

        blocks = self._select(name)
        if len(blocks) != 1:
            raise KeyError(f"{name!r} addresses {len(blocks)} blocks; name one")
        return blocks[0]

    def _select(self, name: str) -> List[ResolvedBlock]:
        text = str(name).strip()
        blocks = self._resolved(allow_pending=True)
        matches = [b for b in blocks if b.name == text]
        if matches:
            return matches
        matches = [b for b in blocks if b.key == text]
        if matches:
            return matches
        matches = [b for b in blocks if b.address == text]
        if matches:
            return matches
        parts = text.split(".")
        if len(parts) == 3:
            key, source_id, quantity = parts
            matches = [
                b
                for b in blocks
                if b.key == key
                and str(b.source_id) == source_id
                and b.quantity == quantity
            ]
            if matches:
                return matches
        try:
            qualified = qualified_block_name(text)
        except ValueError:
            qualified = None
        if qualified is not None:
            matches = [b for b in blocks if b.name == qualified]
            if matches:
                return matches
        raise KeyError(f"control space has no block {name!r}")

    # -- layout -------------------------------------------------------------

    def _mask_of(self, block: ResolvedBlock) -> np.ndarray:
        mask = self._support.get(block.name)
        if mask is None:
            return np.ones(block.size, dtype=bool)
        return mask

    @property
    def support(self) -> SupportMask:
        """Return the per-DOF support mask (frozen DOFs are ``False``)."""

        return SupportMask(self)

    @property
    def min_support(self) -> Optional[float]:
        """Return the relative support threshold recorded by :meth:`with_support`."""

        return self._min_support

    @property
    def full_size(self) -> int:
        """Return the Sauce-layout size (every DOF of every block)."""

        return int(sum(b.size for b in self._resolved()))

    @property
    def size(self) -> int:
        """Return the optimizer-layout size (frozen DOFs excluded)."""

        return int(
            sum(int(np.count_nonzero(self._mask_of(b))) for b in self._resolved())
        )

    @property
    def shape(self) -> Tuple[int]:
        """Return the optimizer vector shape."""

        return (self.size,)

    @property
    def full_slices(self) -> Dict[str, slice]:
        """Return ``qualified name -> slice`` into the Sauce layout."""

        slices: Dict[str, slice] = {}
        offset = 0
        for block in self._resolved():
            slices[block.name] = slice(offset, offset + block.size)
            offset += block.size
        return slices

    @property
    def slices(self) -> Dict[str, slice]:
        """Return ``qualified name -> slice`` into the optimizer layout."""

        slices: Dict[str, slice] = {}
        offset = 0
        for block in self._resolved():
            count = int(np.count_nonzero(self._mask_of(block)))
            slices[block.name] = slice(offset, offset + count)
            offset += count
        return slices

    @property
    def active_indices(self) -> np.ndarray:
        """Return the Sauce-layout indices kept in the optimizer vector."""

        return np.flatnonzero(self.support.vector)

    @property
    def frozen_indices(self) -> np.ndarray:
        """Return the Sauce-layout indices excluded from the optimizer vector."""

        return np.flatnonzero(~self.support.vector)

    @property
    def sizes(self) -> Dict[str, int]:
        """Return ``qualified name -> Sauce-layout size``."""

        return {b.name: b.size for b in self._resolved()}

    # -- vectors --------------------------------------------------------------

    def zeros(self) -> "ControlVector":
        """Return the zero optimizer vector."""

        return ControlVector(np.zeros(self.size), self)

    def ones(self) -> "ControlVector":
        """Return the all-ones optimizer vector."""

        return ControlVector(np.ones(self.size), self)

    def random(self, seed: Optional[int] = None) -> "ControlVector":
        """Return a standard-normal optimizer vector."""

        rng = np.random.default_rng(seed)
        return ControlVector(rng.standard_normal(self.size), self)

    def to_sauce_vector(self, vector: Any) -> np.ndarray:
        """Expand an optimizer vector to the Sauce layout with zeros at frozen DOFs."""

        values = self._optimizer_values(vector)
        full = np.zeros(self.full_size, dtype=np.float64)
        full[self.active_indices] = values
        return full

    def from_sauce_vector(self, values: Any) -> "ControlVector":
        """Drop frozen DOFs from a Sauce-layout vector."""

        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("Sauce vectors are real (complex blocks interleave)")
        array = np.asarray(array, dtype=np.float64).reshape(-1)
        if array.size != self.full_size:
            raise ValueError(
                f"vector has {array.size} entries; the Sauce layout has "
                f"{self.full_size}"
            )
        return ControlVector(array[self.active_indices], self)

    def _optimizer_values(self, vector: Any) -> np.ndarray:
        if isinstance(vector, ControlVector):
            if vector.space is not self and not vector.space.equivalent(self):
                raise ValueError("vector belongs to a different control space")
            array = vector.values
        else:
            array = np.asarray(vector)
            if np.iscomplexobj(array):
                raise ValueError("optimizer vectors are real")
            array = np.asarray(array, dtype=np.float64).reshape(-1)
        if array.size != self.size:
            raise ValueError(f"vector has {array.size} entries; expected {self.size}")
        return array

    def _block_array(
        self,
        block: ResolvedBlock,
        values: Any,
        *,
        units: Optional[str],
        broadcast: bool = False,
    ) -> np.ndarray:
        """Resolve physical labels before a block is flattened or broadcast."""
        if not isinstance(values, xr.DataArray):
            return _block_magnitudes(values, None, units)
        data = values
        # Combined exports qualify dimensions only where blocks use different grids.
        aliases = {
            dim: data.coords[dim].attrs["control_axis"]
            for dim in data.dims
            if dim in data.coords
            and data.coords[dim].attrs.get("control_axis") in block.dims
        }
        if aliases:
            data = data.rename(aliases)
        if block.coords and data.ndim:
            dims = [d for d in block.dims if d in data.dims]
            if len(dims) != data.ndim:
                # Unlabelled positional arrays keep the existing layout convention.
                if not data.coords and not dims:
                    return _block_magnitudes(data.data, data.attrs.get("units"), units)
                raise ValueError(
                    f"block {block.name!r} expects axes {block.dims}, got {data.dims}"
                )
            data = data.transpose(*dims)
            axis_units = self._axis_units(block)
            for dim in dims:
                if dim not in data.coords:
                    if data.sizes[dim] != len(block.coords[dim]) and not (
                        broadcast and data.sizes[dim] == 1
                    ):
                        raise ValueError(
                            f"Axis {dim!r} has the wrong length for block {block.name!r}"
                        )
                    continue
                coord = data.coords[dim]
                axis = _block_magnitudes(
                    coord.data, coord.attrs.get("units"), axis_units.get(dim)
                )
                order = _coordinate_order(axis, block.coords[dim], dim)
                if order is not None:
                    data = data.isel({dim: order})
        array = _block_magnitudes(data.data, data.attrs.get("units"), units)
        if broadcast and block.coords:
            return array.reshape(tuple(data.sizes.get(d, 1) for d in block.dims))
        return array if broadcast else array.ravel(order="F")

    def pack(self, values: Mapping[str, Any]) -> "ControlVector":
        """Pack per-block arrays (Sauce layout, complex allowed) into a vector.

        Labelled xarray blocks are aligned by dimension and coordinate and
        converted to coefficient units. Plain arrays use Sauce layout.
        Keys may be user keys, addresses or qualified names; every block must
        be given exactly once.  Missing blocks default to zero when ``values``
        covers a strict subset only if they are entirely frozen.
        """

        if not isinstance(values, Mapping):
            raise TypeError("pack expects a mapping of block name -> values")
        full = np.zeros(self.full_size, dtype=np.float64)
        seen: set = set()
        slices = self.full_slices
        # A typical round trip supplies one qualified key for every source.
        # Build the index once, retaining the normal selector for aliases.
        by_name = {block.name: block for block in self._resolved()}
        for name, block_values in values.items():
            if name in by_name:
                self._assign_block(full, slices, by_name[name], block_values, seen)
                continue
            blocks = self._select(name)
            if len(blocks) == 1:
                self._assign_block(full, slices, blocks[0], block_values, seen)
                continue
            if not isinstance(block_values, Mapping):
                raise ValueError(
                    f"{name!r} addresses {len(blocks)} blocks; pass a mapping"
                )
            members: Dict[str, Optional[ResolvedBlock]] = {}
            for block in blocks:
                for alias in {
                    block.name,
                    block.address,
                    block.address.split(".", 1)[-1],
                }:
                    members[alias] = None if alias in members else block
            for sub_name, sub_values in block_values.items():
                member = members.get(sub_name)
                if member is None:
                    raise KeyError(f"{name}.{sub_name} does not address one block")
                self._assign_block(full, slices, member, sub_values, seen)
        missing = [name for name in by_name if name not in seen]
        if missing:
            raise ValueError(f"pack is missing block(s) {missing}")
        return self.from_sauce_vector(full)

    def _assign_block(
        self,
        full: np.ndarray,
        slices: Mapping[str, slice],
        block: ResolvedBlock,
        values: Any,
        seen: set,
    ) -> None:
        if block.name in seen:
            raise ValueError(f"block {block.name!r} given twice")
        seen.add(block.name)
        array = self._block_array(block, values, units=block.value_units)
        if np.iscomplexobj(array):
            if not block.complex:
                raise ValueError(f"block {block.name!r} is real; got complex values")
            flat = _interleave(array)
        else:
            flat = np.asarray(array, dtype=np.float64).reshape(-1)
            if block.complex and flat.size == block.size // 2:
                flat = _interleave(flat.astype(np.complex128))
        if flat.size != block.size:
            raise ValueError(
                f"block {block.name!r} expects {block.coefficient_count} "
                f"{'complex ' if block.complex else ''}coefficients; got {array.shape}"
            )
        if not np.all(np.isfinite(flat)):
            raise ValueError(f"block {block.name!r} values must be finite")
        full[slices[block.name]] = flat

    def unpack(self, vector: Any) -> Dict[str, np.ndarray]:
        """Split a vector into ``qualified name -> Sauce-layout block`` arrays.

        Complex blocks come back as complex arrays; frozen DOFs are zero.
        """

        full = self.to_sauce_vector(vector)
        out: Dict[str, np.ndarray] = {}
        for block, sl in zip(self._resolved(), self.full_slices.values()):
            values = np.array(full[sl], copy=True)
            out[block.name] = _deinterleave(values) if block.complex else values
        return out

    # -- bounds ---------------------------------------------------------------

    @property
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` optimizer-layout bound arrays."""

        lower = np.empty(self.size, dtype=np.float64)
        upper = np.empty(self.size, dtype=np.float64)
        for block, sl in zip(self._resolved(), self.slices.values()):
            mask = self._mask_of(block)
            lower[sl] = np.broadcast_to(block.lower, (block.size,))[mask]
            upper[sl] = np.broadcast_to(block.upper, (block.size,))[mask]
        return lower, upper

    # -- restriction and support --------------------------------------------

    def restrict(self, names: Union[str, Sequence[str]]) -> "ControlSpace":
        """Return the ordered subspace addressed by ``names``.

        Each entry is a user key (all of its blocks), an address such as
        ``src.signature`` or ``grid.vp``, or a qualified block name.  The
        resulting block order follows ``names``.
        """

        if isinstance(names, str):
            names = [names]
        blocks: List[ResolvedBlock] = []
        for name in names:
            for block in self._select(name):
                if block in blocks:
                    raise ValueError(f"block {block.name!r} selected twice")
                blocks.append(block)
        if not blocks:
            raise ValueError("restrict requires at least one block")
        return self._clone(blocks, self._support)

    def with_support(
        self,
        masks: Any,
        min_support: Optional[float] = None,
    ) -> "ControlSpace":
        """Return a copy carrying support masks (``False`` freezes a DOF).

        ``masks`` is a mapping ``block -> bool array`` (user keys, addresses
        or qualified names) or a :class:`ControlStateFile` /
        :class:`ControlVectorFile` whose ``support`` is used.  Blocks not
        mentioned keep their current mask.
        """

        if isinstance(masks, (ControlStateFile, ControlVectorFile)):
            masks = masks.support
        if not isinstance(masks, Mapping):
            raise TypeError("with_support expects a mapping or an artifact file")
        support = dict(self._support)
        for name, mask in masks.items():
            block = self.block(name)
            flags = np.asarray(mask).reshape(-1).astype(bool)
            if flags.size != block.size:
                raise ValueError(
                    f"support mask for {block.name!r} needs {block.size} flags; "
                    f"got {flags.size}"
                )
            if block.complex:
                pairs = flags.reshape(-1, 2)
                if np.any(pairs[:, 0] != pairs[:, 1]):
                    raise ValueError(
                        f"complex block {block.name!r} must freeze whole coefficients"
                    )
            if np.all(flags):
                support.pop(block.name, None)
            else:
                support[block.name] = flags
        clone = self._clone(list(self._resolved(allow_pending=True)), support)
        if min_support is not None:
            threshold = float(min_support)
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("min_support must be finite and non-negative")
            clone._min_support = threshold
        return clone

    def without_support(self) -> "ControlSpace":
        """Return a copy with every DOF supported."""

        clone = self._clone(list(self._resolved(allow_pending=True)), {})
        clone._min_support = None
        return clone

    def mesh_nodes(self, key: str, *, units: Optional[str] = None) -> np.ndarray:
        """Coordinates of active material mesh coefficients in optimizer order.

        Columns are x, z in 2D and x, y, z in 3D. Hanging nodes are interpolated
        by the basis and have no independent coefficient. The default length
        unit is the simulation's. Use these coordinates with :meth:`pack` to
        construct a localized perturbation on the current stage mesh.
        """
        from frequensolve.units import ureg

        from .property_mesh import PropertyMesh
        from .statistics import mesh_descriptor

        block = self.block(key)
        if block.kind != "mesh":
            raise ValueError("mesh_nodes requires a mesh material control")
        info = mesh_descriptor(self, block)
        mesh = PropertyMesh.read(info["path"], material=info["material"])
        axes = [0, 2] if mesh.dimension == 2 else [0, 1, 2]
        rows, columns = (mesh.basis == 1).nonzero()
        nodes = np.full((block.size, mesh.dimension), np.nan)
        nodes[columns] = mesh.points[rows][:, axes]
        nodes = nodes[self._mask_of(block)]
        if not np.isfinite(nodes).all():
            raise ValueError(
                "Missing vertex coordinates for an active mesh coefficient"
            )
        if units is None:
            simulation = getattr(self, "simulation", None)
            units = simulation_unit_defaults(simulation).unit_for("length")
        return ureg.Quantity(nodes, "m").to(units).magnitude

    def support_masks(self) -> Dict[str, np.ndarray]:
        """Return ``qualified name -> mask`` for blocks with frozen DOFs."""

        return {name: np.array(mask, copy=True) for name, mask in self._support.items()}

    def equivalent(self, other: "ControlSpace") -> bool:
        """Return whether two spaces share bases, block order and support.

        Authored coefficient values and optimizer bounds do not define a
        basis; coordinates, transforms and physical block identities do.
        """

        if not isinstance(other, ControlSpace):
            return False
        try:
            mine = self._resolved()
            theirs = other._resolved()
        except UnresolvedControlError:
            return False
        if [(b.name, b.size, b.complex) for b in mine] != [
            (b.name, b.size, b.complex) for b in theirs
        ]:
            return False
        return all(
            _same_basis(a, b) and np.array_equal(self._mask_of(a), other._mask_of(b))
            for a, b in zip(mine, theirs)
        )

    # -- transfer -------------------------------------------------------------

    def _axis_units(self, block: ResolvedBlock) -> Dict[str, str]:
        """Resolve the physical unit of each coefficient axis, including bare nodes."""
        control = block.control
        if not isinstance(control, (HatControl, BSplineControl, *_TENSOR_CONTROLS)):
            return {dim: block.units for dim in block.dims if block.units}
        simulation = getattr(self, "simulation", None)
        defaults = simulation_unit_defaults(simulation)
        axes = (
            control.axes if isinstance(control, _TENSOR_CONTROLS) else (control.axis,)
        )
        system = control.coordinate_system or "global"
        frame = None
        if simulation is not None and system != "global" and None in control.axis_units:
            frame = _lattice_frame(_BindContext(simulation), system)
        units = {}
        for dim, axis, unit in zip(block.dims, axes, control.axis_units):
            if unit is None:
                dimension = _axis_dimension(frame or system, axis)
                if dimension == "angle" and frame is not None:
                    unit = frame.angle_units
                unit = unit or defaults.unit_for(dimension)
            units[dim] = unit
        return units

    def transfer_to(self, other: "ControlSpace", vector: Any) -> "ControlVector":
        """Transfer a vector to another resolution of the same blocks.

        Material profile and lattice blocks are transferred by evaluating the
        source field and least-squares projecting into the target basis
        (:mod:`frequensolve.model.representation`).  Blocks matched by key
        with identical layout are copied; anything else raises.
        """

        full = self.to_sauce_vector(vector)
        out = np.zeros(other.full_size, dtype=np.float64)
        my_slices = self.full_slices
        their_slices = other.full_slices
        mine_by_key: Dict[Tuple[str, str], ResolvedBlock] = {}
        mine_by_name = {block.name: block for block in self._resolved()}
        for block in self._resolved():
            mine_by_key[(block.key, block.address)] = block
        for target in other._resolved():
            # A SourceParameters family shares key/address across sources.
            # Qualified names identify the physical source, including when
            # the target reorders or restricts that family.
            source = mine_by_name.get(target.name)
            if source is None and target.kind != "source":
                source = mine_by_key.get((target.key, target.address))
            if source is None:
                raise ValueError(f"source space has no block matching {target.name!r}")
            values = full[my_slices[source.name]]
            src_units = self._axis_units(source)
            dst_units = other._axis_units(target)
            if (source.transform, source.prop, source.subdomain) != (
                target.transform,
                target.prop,
                target.subdomain,
            ):
                raise ValueError(
                    f"cannot transfer block {source.name!r} to {target.name!r} "
                    "with a different transform, property or subdomain"
                )
            if source.kind in {"profile", "reflectivity", "grid"}:
                factor = _unit_factor(source.value_units, target.value_units)
                if factor != 1.0:
                    values = values * factor
            if (
                src_units == dst_units
                and source.size == target.size
                and source.complex == target.complex
                and _same_basis(source, target)
            ):
                out[their_slices[target.name]] = values
                continue
            if (
                src_units != dst_units
                and source.kind in {"profile", "reflectivity", "grid"}
                and source.dims == target.dims
            ):
                source = _in_axis_units(source, src_units, dst_units)
            if source.kind in {"profile", "reflectivity"} and target.kind in {
                "profile",
                "reflectivity",
            }:
                out[their_slices[target.name]] = _transfer_profile(
                    source, target, values
                )
                continue
            if source.kind == "grid" and target.kind == "grid":
                out[their_slices[target.name]] = _transfer_lattice(
                    source, target, values
                )
                continue
            raise ValueError(
                f"cannot transfer block {source.name!r} ({source.kind}) to "
                f"{target.name!r} ({target.kind}) with different layouts"
            )
        return other.from_sauce_vector(out)

    def __len__(self) -> int:
        return len(self._specs)

    def __repr__(self) -> str:
        if self._blocks is None:
            return f"ControlSpace(keys={list(self._specs)}, unresolved)"
        size = "?" if self._pending_mesh else self.size
        return f"ControlSpace(blocks={list(self.blocks)}, size={size})"


def _check_artifact_basis(file: Any, space: ControlSpace) -> None:
    identities = {qualified_block_name(n): v for n, v in file.control_spaces.items()}
    for block in space.resolved_blocks:
        identity = identities.get(block.name)
        if identity and block.basis_identity and identity != block.basis_identity:
            raise ValueError(f"block {block.name!r} has a different control basis")


_BASIS_FIELDS = (
    "kind",
    "transform",
    "dims",
    "units",
    "coordinate_system",
    "source_id",
    "quantity",
    "components",
    "prop",
    "subdomain",
)


def _basis_control(
    block: ResolvedBlock, *, for_digest: bool = False
) -> Optional[Dict[str, Any]]:
    control = block.control
    if control is None:
        return None
    if for_digest and isinstance(
        control, (HatControl, BSplineControl, TensorHatControl, TensorBSplineControl)
    ):
        # The material exporter expands the entire coefficient grid to a
        # Python list. Hash the defining parameters directly at checkpoint time.
        return {
            item.name: getattr(control, item.name)
            for item in fields(control)
            if item.name != "coefficients"
        }
    payload = dict(control.to_fs())
    payload.pop("coefficients", None)
    # RBF displacement limits constrain optimization, not the map.
    payload.pop("control", None)
    return payload


def _model_bases(space: ControlSpace) -> Dict[str, str]:
    """Describe the meaning of saved coefficients independently of the survey."""
    from ._backend import fingerprint

    return {
        block.name: fingerprint(
            **{field: getattr(block, field) for field in _BASIS_FIELDS},
            size=block.size,
            complex=block.complex,
            value_units=block.value_units,
            coords=block.coords or {},
            control=_basis_control(block, for_digest=True),
            basis=block.basis_identity,
        )
        for block in space.resolved_blocks
    }


def _same_basis(a: ResolvedBlock, b: ResolvedBlock) -> bool:
    """Compare coefficient meaning independently of authored values/bounds."""

    if a.basis_identity and b.basis_identity and a.basis_identity != b.basis_identity:
        return False

    if any(getattr(a, field) != getattr(b, field) for field in _BASIS_FIELDS):
        return False
    ac, bc = a.coords or {}, b.coords or {}
    if ac.keys() != bc.keys() or any(
        not np.array_equal(ac[key], bc[key]) for key in ac
    ):
        return False
    if a.control is None or b.control is None:
        return a.control is None and b.control is None
    try:
        return _basis_control(a) == _basis_control(b)
    except Exception:
        return False


def _in_axis_units(
    block: ResolvedBlock, source: Mapping[str, str], target: Mapping[str, str]
) -> ResolvedBlock:
    """Express the sampling basis in target coordinates before intersecting extents."""
    control = block.control
    units = tuple(target[dim] for dim in block.dims)
    scales = np.array([_unit_factor(source[d], target[d]) for d in block.dims])
    converted: Union[HatControl, BSplineControl, TensorHatControl, TensorBSplineControl]
    if isinstance(control, HatControl):
        converted = replace(
            control,
            units=units[0],
            origin=control.origin * scales[0],
            spacing=control.spacing * scales[0],
        )
    elif isinstance(control, BSplineControl):
        converted = replace(
            control, units=units[0], knots=np.asarray(control.knots) * scales[0]
        )
    elif isinstance(control, TensorHatControl):
        converted = replace(
            control,
            units=units,
            origin=np.asarray(control.origin) * scales,
            spacing=np.asarray(control.spacing) * scales,
        )
    elif isinstance(control, TensorBSplineControl):
        converted = replace(
            control,
            units=units,
            knots=tuple(np.asarray(k) * s for k, s in zip(control.knots, scales)),
        )
    else:
        raise ValueError("coordinate conversion requires a profile or lattice")
    return replace(block, control=converted)


def _transfer_profile(
    source: ResolvedBlock, target: ResolvedBlock, values: np.ndarray
) -> np.ndarray:
    if not isinstance(source.control, (HatControl, BSplineControl)) or not isinstance(
        target.control, (HatControl, BSplineControl)
    ):
        raise ValueError("profile transfer requires hat or B-spline controls")
    if source.control.axis != target.control.axis or (
        source.control.coordinate_system != target.control.coordinate_system
    ):
        raise ValueError(
            "profile transfer requires the same axis and coordinate system"
        )
    src = ControlRepresentation(source.control)
    dst = ControlRepresentation(target.control)
    lo = max(src.knots[src.degree], dst.knots[dst.degree])
    hi = min(src.knots[src.size], dst.knots[dst.size])
    if not hi > lo:
        raise ValueError("profile transfer requires overlapping extents")
    samples = np.linspace(lo, hi, 40 * max(src.size, dst.size) + 1)
    context = EvaluationContext(
        {target.control.axis: samples},
        coordinate_system=target.control.coordinate_system,
    )
    return src.transfer_to(dst, values, context, damping=0.0, tolerance=1e-12)


class _LatticeRepresentation:
    """Point sampling of a tensor-hat or tensor B-spline control.

    A thin adapter of
    :class:`~frequensolve.model.representation.TensorControlRepresentation`
    that takes the sample coordinates as a ``{axis: values}`` mapping.
    """

    def __init__(self, control: Union[TensorHatControl, TensorBSplineControl]):
        self.control = control
        self._tensor = TensorControlRepresentation(control)
        self.axes_1d = self._tensor.axes_1d

    @property
    def size(self) -> int:
        return self.control.size

    def sampling_operator(self, points: Mapping[str, np.ndarray]) -> csr_matrix:
        """Return the point-sampling operator (row-wise Khatri-Rao of 1-D maps).

        Coefficients follow the Sauce ordering with the first axis fastest,
        so the flat column index is ``i_0 + n_0 * (i_1 + n_1 * i_2)``.
        """

        context = EvaluationContext(
            {axis: points[axis] for axis in self.control.axes},
            coordinate_system=self.control.coordinate_system,
        )
        return self._tensor.sampling_operator(context)


def _span_samples(rep: ControlRepresentation, lo: float, hi: float) -> np.ndarray:
    """Return ``degree + 1`` interior samples of every knot span in ``[lo, hi]``.

    Uniform samples alone can miss narrow spans of a nonuniform knot vector;
    these keep the least-squares transfer full rank on every basis function.
    """

    breaks = np.unique(rep.knots)
    edges = np.unique(np.concatenate(([lo, hi], breaks[(breaks > lo) & (breaks < hi)])))
    fractions = (np.arange(rep.degree + 1) + 0.5) / (rep.degree + 1)
    return (edges[:-1, None] + np.diff(edges)[:, None] * fractions).reshape(-1)


def _transfer_lattice(
    source: ResolvedBlock, target: ResolvedBlock, values: np.ndarray
) -> np.ndarray:
    """Least-squares transfer between tensor-hat and tensor B-spline blocks.

    The source field is sampled on a tensor grid over the overlap of both
    knot-span boxes (axis by axis) and projected into the target basis.
    """

    if not isinstance(source.control, _TENSOR_CONTROLS) or not isinstance(
        target.control, _TENSOR_CONTROLS
    ):
        raise ValueError(
            "lattice transfer requires tensor-hat or tensor B-spline controls"
        )
    if tuple(source.control.axes) != tuple(target.control.axes):
        raise ValueError("lattice transfer requires the same axes")
    if source.control.coordinate_system != target.control.coordinate_system:
        raise ValueError("lattice transfer requires the same coordinate system")
    src = _LatticeRepresentation(source.control)
    dst = _LatticeRepresentation(target.control)
    splines = isinstance(source.control, TensorBSplineControl) or isinstance(
        target.control, TensorBSplineControl
    )
    axes_points: List[np.ndarray] = []
    for s_rep, t_rep in zip(src.axes_1d, dst.axes_1d):
        lo = max(s_rep.knots[s_rep.degree], t_rep.knots[t_rep.degree])
        hi = min(s_rep.knots[s_rep.size], t_rep.knots[t_rep.size])
        if not hi > lo:
            raise ValueError("lattice transfer requires overlapping extents")
        along = np.linspace(lo, hi, 4 * max(s_rep.size, t_rep.size) + 1)
        if splines:
            along = np.unique(
                np.concatenate(
                    [along] + [_span_samples(rep, lo, hi) for rep in (s_rep, t_rep)]
                )
            )
        axes_points.append(along)
    mesh = np.meshgrid(*axes_points, indexing="ij")
    points = {axis: grid.reshape(-1) for axis, grid in zip(target.control.axes, mesh)}
    samples = src.sampling_operator(points) @ values
    operator = dst.sampling_operator(points)
    return lsqr(operator, samples, atol=1e-10, btol=1e-10)[0]


# ---------------------------------------------------------------------------
# bound control space
# ---------------------------------------------------------------------------


class BoundControlSpace(ControlSpace):
    """A :class:`ControlSpace` resolved against a copy of a simulation.

    Attributes:
        simulation: Deep copy of the caller's simulation with the control
            decorators, rbf controls, property spaces and coordinate systems
            installed.  The original is untouched.
    """

    def __init__(self, space: ControlSpace, simulation: Any):
        simulation = copy.deepcopy(simulation)
        ctx = _BindContext(simulation)
        # Reflectivity fields borrow material maps of the same space, so the
        # material blocks resolve first; block order still follows authoring.
        resolved: Dict[str, List[ResolvedBlock]] = {}
        deferred = [
            key
            for key, spec in space._specs.items()
            if isinstance(spec, ReflectivityParameters)
        ]
        for key, spec in space._specs.items():
            if key in deferred:
                continue
            resolved[key] = spec.resolve(key, ctx)
            material = [b for b in resolved[key] if b.kind in _MATERIAL_KINDS]
            for block in material:
                ctx.material_ids[block.address] = unqualified_block_name(block.name)
            if len(material) == 1:
                ctx.material_ids[key] = unqualified_block_name(material[0].name)
        for key in deferred:
            resolved[key] = space._specs[key].resolve(key, ctx)
        blocks: List[ResolvedBlock] = []
        for key in space._specs:
            blocks.extend(resolved[key])
        self._specs = dict(space._specs)
        self._support = {}
        self._min_support = space._min_support
        self._pending_mesh = False
        self._set_blocks(blocks)
        self.simulation = simulation
        self._reflectivity = list(ctx.reflectivity)
        self._property_spaces = dict(ctx.property_spaces)
        self._source_kinds = set(ctx.source_kinds)
        self._support = {
            name: mask for name, mask in space._support.items() if name in self.blocks
        }

    @property
    def qualified_names(self) -> Tuple[str, ...]:
        """Return the ordered qualified block names."""

        return self.blocks

    @property
    def mesh_property_spaces(self) -> Dict[str, MeshPropertySpace]:
        """Return the ``Model/property_spaces`` entries installed by binding."""

        return dict(self._property_spaces)

    def reflectivity_payload(self) -> Optional[Dict[str, Any]]:
        """Return the merged ``fwi_operator.reflectivity`` mapping, if any."""

        active = {b.name for b in self._resolved(allow_pending=True)}
        payloads = [
            p
            for p in self._reflectivity
            if any(f"reflectivity.{f['name']}" in active for f in p["fields"])
        ]
        if not payloads:
            return None
        parameterizations = {p["parameterization"] for p in payloads}
        if len(parameterizations) != 1:
            raise ValueError("reflectivity blocks must share one parameterization")
        fields = [
            f
            for p in payloads
            for f in p["fields"]
            if f"reflectivity.{f['name']}" in active
        ]
        payload: Dict[str, Any] = {
            "parameterization": parameterizations.pop(),
            "fields": copy.deepcopy(fields),
        }
        return payload

    def source_controls_payload(self) -> Optional[Dict[str, Any]]:
        """Return ``fwi_operator.source_controls`` when source blocks are active."""

        if not any(b.kind == "source" for b in self._resolved(allow_pending=True)):
            return None
        return {"location_method": "analytic"}

    def controls_payload(self) -> Dict[str, Any]:
        """Return the ``fwi_operator.controls`` selection for the job."""

        payload: Dict[str, Any] = {"active": list(self.blocks)}
        if self._min_support is not None:
            payload["min_support"] = self._min_support
        return payload

    def geometric_support(self) -> Dict[str, np.ndarray]:
        """Return geometric fallback masks for layered-model material blocks.

        A profile coefficient is supported when the open support of its basis
        function meets the open extent of its subdomain along the profile
        axis; tensor coefficients are supported when their basis support meets
        the subdomain's bounding box in the control's frame
        (:meth:`_BindContext.lattice_box`) along every axis.  Only blocks with
        at least one frozen DOF are returned.
        """

        ctx = _BindContext(self.simulation)
        masks: Dict[str, np.ndarray] = {}
        for block in self._resolved(allow_pending=True):
            spec = self._specs.get(block.key)
            if block.kind == "profile" and isinstance(spec, DepthProfile):
                try:
                    extent = ctx.profile_extent(
                        spec.subdomain, ctx.resolve_datum(spec.subdomain, spec.datum)
                    )
                except (UnresolvedControlError, KeyError, ValueError):
                    continue
                mask = _profile_support(block.control, extent)
            elif block.kind == "grid" and isinstance(spec, GridParameters):
                try:
                    box = ctx.lattice_box(spec.subdomain, block.control)
                except (UnresolvedControlError, KeyError, ValueError):
                    continue
                mask = _lattice_support(block.control, box)
            else:
                continue
            if not np.all(mask):
                masks[block.name] = mask
        return masks

    def with_geometric_support(
        self, min_support: Optional[float] = None
    ) -> "BoundControlSpace":
        """Return a copy frozen by :meth:`geometric_support`."""

        frozen = self.with_support(self.geometric_support(), min_support=min_support)
        return frozen  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"BoundControlSpace(blocks={list(self.blocks)})"


def _profile_support(
    control: Union[HatControl, BSplineControl], extent: Tuple[float, float]
) -> np.ndarray:
    lo, hi = extent
    if isinstance(control, HatControl):
        nodes = np.asarray(control.coordinates)
        starts = np.concatenate(([nodes[0]], nodes[:-1]))
        ends = np.concatenate((nodes[1:], [nodes[-1]]))
        # A node whose only support is the closed endpoint still counts when it
        # sits on the extent boundary.
        starts = np.where(starts == nodes, nodes - 0.5 * control.spacing, starts)
        ends = np.where(ends == nodes, nodes + 0.5 * control.spacing, ends)
    else:
        knots = np.asarray(control.knots)
        starts = knots[: control.size]
        ends = knots[control.degree + 1 : control.degree + 1 + control.size]
    return (np.minimum(ends, hi) - np.maximum(starts, lo)) > 0.0


def _lattice_support(
    control: Union[TensorHatControl, TensorBSplineControl],
    box: Mapping[str, Tuple[float, float]],
) -> np.ndarray:
    """Return the coefficients whose basis support meets ``box`` on every axis.

    A tensor-hat node is supported on ``node +/- spacing``.  B-spline
    coefficient ``i`` along an axis is supported on
    ``[knots[i], knots[i + degree + 1]]``; with ``extrapolate="hold"`` the
    coefficients that are nonzero at an end of the active interval continue
    outward without bound.
    """

    mask = np.ones(control.size, dtype=bool)
    if isinstance(control, TensorBSplineControl):
        from scipy.interpolate import BSpline

        index = np.unravel_index(np.arange(control.size), control.shape, order="F")
        for k, axis in enumerate(control.axes):
            lo, hi = box[axis]
            knots = np.asarray(control.knots[k], dtype=np.float64)
            degree, count = control.degree[k], control.shape[k]
            starts = np.array(knots[:count], copy=True)
            ends = np.array(knots[degree + 1 : degree + 1 + count], copy=True)
            if control.extrapolate == "hold":
                held = (
                    BSpline.design_matrix(
                        np.array([knots[degree], knots[count]]), knots, degree
                    ).toarray()
                    != 0.0
                )
                starts[held[0]] = -math.inf
                ends[held[1]] = math.inf
            supported = (np.minimum(ends, hi) - np.maximum(starts, lo)) > 0.0
            mask &= supported[index[k]]
        return mask
    coordinates = control.coordinates
    for k, axis in enumerate(control.axes):
        lo, hi = box[axis]
        spacing = float(control.spacing[k])
        values = coordinates[:, k]
        mask &= (
            np.minimum(values + spacing, hi) - np.maximum(values - spacing, lo)
        ) > 0.0
    return mask


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------

_VERTICAL_AXES = {"z", "depth"}


def _matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "ControlVector.plot",
            extra="visual",
            dependencies=("matplotlib",),
            error=exc,
        ) from exc
    return plt


def _pyvista() -> Any:
    try:
        import pyvista as pv
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "ControlVector.to_mesh",
            extra="visual",
            dependencies=("pyvista",),
            error=exc,
        ) from exc
    return pv


def _resolve_mesh_dataset(
    mesh: Any, space: ControlSpace, blocks: Sequence[ResolvedBlock]
) -> Any:
    """Return a PyVista dataset for ``mesh`` (or the simulation's) or raise."""

    if isinstance(mesh, (str, Path)):
        return _pyvista().read(str(mesh))
    if mesh is None:
        mesh = getattr(getattr(space, "simulation", None), "mesh", None)
    if mesh is not None and hasattr(mesh, "n_points") and hasattr(mesh, "point_data"):
        return mesh
    names = ", ".join(b.name for b in blocks)
    artifacts = ", ".join(str(getattr(b.control, "space", b.address)) for b in blocks)
    hint = (
        "the bound simulation's mesh is a MeshManager configuration"
        if mesh is not None
        else "no mesh is available on the space"
    )
    raise ValueError(
        f"mesh block(s) {names} carry nodal coefficients on Sauce's frozen "
        f"property space(s) ({artifacts}); {hint}, not node geometry. Pass "
        "mesh= a PyVista dataset (or a readable mesh path) whose points follow "
        "the property-space node order"
    )


def _plot_sampled_field(sampled: xr.DataArray, ax: Any, **kwargs: Any) -> Any:
    """Draw a sampled control on physical axes, keeping depth positive down."""
    if sampled.ndim != 2:
        raise ValueError("plot(grid=...) requires a 2D grid; slice to_grid() for 3D")
    percentile = kwargs.pop("clip_percentile", None)
    if percentile is not None:
        from frequensolve.plotting.traces import _clip_options, _percentile_limit

        if any(kwargs.get(k) is not None for k in ("norm", "vmin", "vmax")):
            raise ValueError(
                "clip_percentile cannot be combined with norm, vmin or vmax"
            )
        _clip_options(None, percentile)
        limit = _percentile_limit(sampled.values, percentile)
        kwargs.update(vmin=-limit, vmax=limit)

    title = kwargs.pop("title", sampled.name)
    figsize = kwargs.pop("figsize", None)
    if ax is None:
        _, ax = _matplotlib().subplots(figsize=figsize, layout="constrained")
    vertical, horizontal = sampled.dims
    kwargs.setdefault("yincrease", vertical not in _VERTICAL_AXES)
    sampled.plot.pcolormesh(ax=ax, x=horizontal, y=vertical, **kwargs)
    ax.set_title(title)
    return ax


def _plot_mesh_block(
    vector: "ControlVector", block: ResolvedBlock, **kwargs: Any
) -> Any:
    pv = _pyvista()
    grid = vector.to_mesh(
        kwargs.pop("mesh", None),
        block.address,
        material=kwargs.pop("material", None),
        units=kwargs.pop("units", None),
    )
    plotter = kwargs.pop("plotter", None) or pv.Plotter(
        window_size=kwargs.pop("window_size", None),
        notebook=kwargs.pop("notebook", True),
    )
    show = kwargs.pop("show", True)
    plotter.set_background(kwargs.pop("background", "white"))
    kwargs.setdefault("cmap", "RdBu_r")
    scalar = block.prop or block.address
    finite = np.asarray(grid[scalar])[np.isfinite(grid[scalar])]
    if finite.size and finite.min() < 0 < finite.max():
        limit = float(np.max(np.abs(finite)))
        kwargs.setdefault("clim", (-limit, limit))
    display = grid
    resolution = kwargs.pop("resolution", 600)
    if (
        grid.n_cells
        and grid.get_cell(0).dimension == 2
        and np.count_nonzero(np.ptp(grid.points, axis=0)) == 2
    ):
        from frequensolve.plotting.vtu import _rasterize_planar_field

        display = _rasterize_planar_field(grid, scalar, resolution)
        kwargs.setdefault("nan_opacity", 0)
        kwargs.setdefault("lighting", False)
        if kwargs.pop("show_edges", False):
            plotter.add_mesh(
                grid.extract_all_edges(), color=kwargs.pop("edge_color", "black")
            )
    plotter.add_mesh(display, scalars=scalar, **kwargs)
    if np.ptp(grid.points[:, 1]) == 0 and np.ptp(grid.points[:, 2]) > 0:
        plotter.view_vector((0, 1, 0), viewup=(0, 0, -1))
        plotter.enable_parallel_projection()
    if show:
        plotter.show()
    return plotter


def _plot_groups(blocks: Sequence[ResolvedBlock]) -> List[List[ResolvedBlock]]:
    """Group source blocks by quantity; every other block plots alone."""

    groups: List[List[ResolvedBlock]] = []
    sources: Dict[Tuple[str, Optional[str]], List[ResolvedBlock]] = {}
    for block in blocks:
        if block.kind == "source":
            group = sources.setdefault((block.key, block.quantity), [])
            if not group:
                groups.append(group)
            group.append(block)
        else:
            groups.append([block])
    return groups


def _axis_label(name: str, block: ResolvedBlock) -> str:
    return f"{name} [{block.units}]" if block.units else name


def _value_label(block: ResolvedBlock, vector: Optional["ControlVector"] = None) -> str:
    """Label for a block's coefficient values: its address and their units.

    ``block.units`` are the units of the coordinates. The coefficient units
    come from ``value_units`` when the binding records them; log and logit
    coefficients are dimensionless whatever the property.
    """

    units = getattr(block, "value_units", None)
    if not units and block.transform in ("log", "logit"):
        units = "dimensionless"
    if vector is not None and vector._gradient_of is not None:
        units = vector._value_attrs(block).get("units")
    return f"{block.address} [{units}]" if units else block.address


def _draw_block_group(
    vector: "ControlVector",
    ax: Any,
    group: Sequence[ResolvedBlock],
    kwargs: Dict[str, Any],
) -> Any:
    block = group[0]
    if block.kind == "source":
        return _draw_source_bars(vector, ax, group, kwargs)
    values = vector._block_values(block)
    if block.complex:
        values = _deinterleave(values).real
    if block.coords and len(block.dims) >= 2:
        return _draw_lattice(vector, ax, block, values, kwargs)
    if block.coords and len(block.dims) == 1 and block.kind != "interface":
        coords = np.asarray(block.coords[block.dims[0]], dtype=np.float64)
        axis = block.dims[0]
        if block.kind == "profile" or axis in _VERTICAL_AXES:
            # Depth profiles are always vertical: values across, the datum
            # coordinate down (larger depth lower when it grows downwards).
            (line,) = ax.plot(values, coords, **kwargs)
            ax.set_ylabel(_axis_label(block.axis_label or axis, block))
            ax.set_xlabel(_value_label(block, vector))
            if block.downward and not ax.yaxis_inverted():
                ax.invert_yaxis()
        else:
            (line,) = ax.plot(coords, values, **kwargs)
            ax.set_xlabel(_axis_label(axis, block))
            ax.set_ylabel(_value_label(block, vector))
        ax.set_title(block.name)
        return line
    kwargs.setdefault("marker", "o")
    (line,) = ax.plot(np.arange(values.size), values, **kwargs)
    ax.set_xlabel("center" if block.kind == "interface" else "coefficient")
    ax.set_ylabel(_value_label(block, vector))
    ax.set_title(block.name)
    return line


def _draw_lattice(
    vector: "ControlVector",
    ax: Any,
    block: ResolvedBlock,
    values: np.ndarray,
    kwargs: Dict[str, Any],
) -> Any:
    data = values.reshape(block.shape, order="F")
    dims = list(block.dims)
    selection = dict(kwargs.pop("slice", None) or {})
    if len(dims) == 3:
        if not selection:
            selection = {dims[1]: block.shape[1] // 2}
        if len(selection) != 1 or next(iter(selection)) not in dims:
            raise ValueError(f"slice must name one of the lattice axes {dims}")
        axis_name, index = next(iter(selection.items()))
        position = dims.index(axis_name)
        data = np.take(data, int(index), axis=position)
        dims.pop(position)
    elif selection:
        raise ValueError("slice applies to 3-D lattices only")
    horizontal, vertical = dims
    coords = block.coords or {}
    x = np.asarray(coords[horizontal], dtype=np.float64)
    y = np.asarray(coords[vertical], dtype=np.float64)
    finite = data[np.isfinite(data)]
    limit = float(np.max(np.abs(finite))) if finite.size else 1.0
    kwargs.setdefault("cmap", "RdBu_r")
    kwargs.setdefault("vmin", -limit if limit > 0 else -1.0)
    kwargs.setdefault("vmax", limit if limit > 0 else 1.0)
    kwargs.setdefault("shading", "nearest")
    mesh = ax.pcolormesh(x, y, data.T, **kwargs)
    ax.set_xlabel(_axis_label(horizontal, block))
    ax.set_ylabel(_axis_label(vertical, block))
    if vertical in _VERTICAL_AXES and not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_title(block.name)
    ax.figure.colorbar(mesh, ax=ax, label=_value_label(block, vector))
    return mesh


def _draw_source_bars(
    vector: "ControlVector",
    ax: Any,
    group: Sequence[ResolvedBlock],
    kwargs: Dict[str, Any],
) -> Any:
    ids = [int(b.source_id or 0) for b in group]
    series: Dict[str, List[float]] = {}
    for block in group:
        values = vector._block_values(block)
        if block.complex:
            complex_values = _deinterleave(values)
            for label, part in zip(block.components, complex_values):
                series.setdefault(f"{label} Re", []).append(float(part.real))
                series.setdefault(f"{label} Im", []).append(float(part.imag))
        else:
            for label, part in zip(block.components, values):
                series.setdefault(label, []).append(float(part))
    positions = np.arange(len(ids), dtype=np.float64)
    width = 0.8 / max(1, len(series))
    bars = []
    for k, (label, heights) in enumerate(series.items()):
        offset = (k - (len(series) - 1) / 2.0) * width
        bars.append(ax.bar(positions + offset, heights, width, label=label, **kwargs))
    ax.set_xticks(positions)
    ax.set_xticklabels([str(i) for i in ids])
    ax.set_xlabel("source")
    ax.set_ylabel(group[0].address)
    ax.set_title(group[0].address)
    if len(series) > 1:
        ax.legend()
    return bars


# ---------------------------------------------------------------------------
# control vector
# ---------------------------------------------------------------------------


def _control_dataset(arrays: Dict[str, xr.DataArray]) -> xr.Dataset:
    """Share identical grids and keep incompatible dimensions and their labels together."""
    axes: Dict[str, xr.Variable] = {}
    for name, array in arrays.items():
        separate = set()
        for key, coord in array.coords.items():
            previous = axes.get(str(key))
            if previous is not None and not previous.identical(coord.variable):
                # Equal integer indexes may label different physical offset tables.
                separate.update(coord.dims)
                separate.add(key)
        if separate:
            rename = {
                str(key): f"{name}__{key}"
                for key, coord in array.coords.items()
                if key in separate or separate.intersection(coord.dims)
            }
            array = array.rename(rename)
            for original, unique in rename.items():
                array.coords[unique].attrs["control_axis"] = original
            arrays[name] = array
        axes.update({str(k): v.variable for k, v in array.coords.items()})
    return xr.Dataset(arrays)


class ControlVector:
    """Real optimizer-layout vector bound to a :class:`ControlSpace`.

    Arithmetic with other vectors, ndarrays and scalars returns a new
    :class:`ControlVector`; ``np.asarray(v)`` exposes the values.
    """

    __array_priority__ = 20.0

    def __init__(self, values: Any, space: ControlSpace):
        if not isinstance(space, ControlSpace):
            raise TypeError("ControlVector requires a ControlSpace")
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("control vectors are real; complex blocks interleave")
        array = np.array(array, dtype=np.float64).reshape(-1)
        if array.size != space.size:
            raise ValueError(
                f"vector has {array.size} entries; the space has {space.size}"
            )
        self._values = array
        self.space = space
        self._field_factory: Optional[Callable[..., Any]] = None
        self._gradient_of: Optional[str] = None

    def _as_gradient(self, *, dimensionless: bool = False) -> "ControlVector":
        """Mark an objective derivative without copying its potentially large coefficient buffer."""
        result = copy.copy(self)
        result._gradient_of = "dimensionless" if dimensionless else "unknown"
        return result

    def _value_attrs(self, block: ResolvedBlock) -> Dict[str, str]:
        """Separate the optimizer coordinate unit from the unit of an objective derivative."""
        unit = block.value_units
        if self._gradient_of is None:
            return {"units": unit} if unit else {}
        attrs = {"quantity": "gradient"}
        if unit:
            attrs["coefficient_units"] = unit
            if self._gradient_of == "dimensionless":
                attrs["units"] = unit_expression(Q_(1, unit).units ** -1)
        return attrs

    # -- ndarray protocol -----------------------------------------------------

    @property
    def values(self) -> np.ndarray:
        """Return the optimizer-layout values (a view)."""

        return self._values

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._values, dtype=dtype)

    @property
    def shape(self) -> Tuple[int]:
        return (int(self._values.size),)

    @property
    def size(self) -> int:
        return int(self._values.size)

    def __len__(self) -> int:
        return int(self._values.size)

    def __iter__(self) -> Iterator[float]:
        return iter(self._values.tolist())

    def copy(self) -> "ControlVector":
        """Return a deep copy of the values on the same space."""

        result = copy.copy(self)
        result._values = self._values.copy()
        return result

    def _other(self, other: Any) -> Any:
        if isinstance(other, ControlVector):
            if other.space is not self.space and not other.space.equivalent(self.space):
                raise ValueError("control vectors belong to different spaces")
            return other._values
        array = np.asarray(other)
        if array.ndim == 0:
            return array
        if array.shape != self._values.shape:
            raise ValueError(f"operand shape {array.shape} does not match {self.shape}")
        return array

    def __add__(self, other: Any) -> "ControlVector":
        result = ControlVector(self._values + self._other(other), self.space)
        if isinstance(other, ControlVector) and self._gradient_of == other._gradient_of:
            result._gradient_of = self._gradient_of
        if (
            isinstance(other, ControlVector)
            and self._field_factory == other._field_factory
        ):
            result._field_factory = self._field_factory
        return result

    __radd__ = __add__

    def __sub__(self, other: Any) -> "ControlVector":
        result = ControlVector(self._values - self._other(other), self.space)
        if isinstance(other, ControlVector) and self._gradient_of == other._gradient_of:
            result._gradient_of = self._gradient_of
        if (
            isinstance(other, ControlVector)
            and self._field_factory == other._field_factory
        ):
            result._field_factory = self._field_factory
        return result

    def __rsub__(self, other: Any) -> "ControlVector":
        return ControlVector(self._other(other) - self._values, self.space)

    def __mul__(self, other: Any) -> "ControlVector":
        result = ControlVector(self._values * self._other(other), self.space)
        if np.ndim(other) == 0:
            result._gradient_of = self._gradient_of
            result._field_factory = self._field_factory
        return result

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "ControlVector":
        result = ControlVector(self._values / self._other(other), self.space)
        if np.ndim(other) == 0:
            result._gradient_of = self._gradient_of
            result._field_factory = self._field_factory
        return result

    def __neg__(self) -> "ControlVector":
        return self * -1.0

    def __pos__(self) -> "ControlVector":
        return self.copy()

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, ControlVector):
            return NotImplemented
        return self.space.equivalent(other.space) and np.array_equal(
            self._values, other._values
        )

    __hash__ = None  # type: ignore[assignment]

    def dot(self, other: Any) -> float:
        """Return the Euclidean inner product with another vector."""

        return float(np.dot(self._values, self._other(other)))

    def norm(self, order: Any = None) -> float:
        """Return the vector norm (Euclidean by default)."""

        return float(np.linalg.norm(self._values, ord=order))

    def clip(self) -> "ControlVector":
        """Return a copy clipped to the space bounds."""

        lower, upper = self.space.bounds
        return ControlVector(np.clip(self._values, lower, upper), self.space)

    # -- block access -----------------------------------------------------------

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice, np.integer, np.ndarray, list)):
            return self._values[key]
        blocks = self.space._select(key)
        unpacked = self.space.unpack(self)
        if len(blocks) == 1:
            return unpacked[blocks[0].name]
        return {b.name: unpacked[b.name] for b in blocks}

    def blocks(self) -> Dict[str, np.ndarray]:
        """Return ``qualified name -> block array`` (complex for complex blocks)."""

        return self.space.unpack(self)

    def per_source(self) -> Dict[int, Dict[str, np.ndarray]]:
        """Return ``source id -> quantity -> values`` for source blocks."""

        table: Dict[int, Dict[str, np.ndarray]] = {}
        unpacked = self.space.unpack(self)
        for block in self.space.resolved_blocks:
            if block.kind != "source" or block.source_id is None:
                continue
            table.setdefault(block.source_id, {})[block.quantity or block.name] = (
                unpacked[block.name]
            )
        if not table:
            raise ValueError("the space has no source blocks")
        return table

    def to_xarray(self, key: Optional[str] = None, *, frozen: Any = np.nan) -> Any:
        """Render blocks as xarray objects.

        Material blocks carry their lattice or profile coordinates. Source
        blocks of one address (``"src.signature"``: one block per source)
        form one array over ``source`` and ``<quantity>_component``;
        complex quantities stay complex. ``key`` selects as
        :meth:`ControlSpace.block` does; when it addresses one block or one
        source quantity the result is a :class:`xarray.DataArray`, otherwise
        (``None``, or a key such as ``"src"`` holding several quantities) an
        :class:`xarray.Dataset` named by address. Frozen DOFs are filled with
        ``frozen``. Mesh blocks have no lattice (use :meth:`to_mesh`): a key
        naming one raises and ``None`` leaves them out. The ``units`` attribute
        is that of the coefficients (``km/s`` for an identity ``vp`` in km/s,
        ``s/km`` for its inverse, ``dimensionless`` for log and logit; absent
        when unknown) and the coordinates carry the length units. For gradients
        the coefficient unit is in ``coefficient_units``. A dimensionless loss
        has reciprocal gradient units. Unknown loss units leave ``units`` unset.
        """

        if key is None:
            blocks = list(self.space.resolved_blocks)
        else:
            try:
                blocks = self.space._select(key)
            except KeyError:
                names = ", ".join(dict.fromkeys(self._xarray_names()))
                raise KeyError(
                    f"control space has no block {key!r}; blocks: {names}"
                ) from None
        arrays = self._xarray_arrays(blocks, frozen, skip_mesh=key is None)
        if not arrays:
            raise ValueError("the space has no xarray-representable blocks")
        if key is not None and len(arrays) == 1:
            return next(iter(arrays.values()))
        return _control_dataset(arrays)

    def _xarray_names(self) -> List[str]:
        """Return the addresses :meth:`to_xarray` accepts, one per array."""

        names = []
        for block in self.space.resolved_blocks:
            names.append(block.address)
            if block.kind == "source" and block.source_id is not None:
                names.append(f"{block.key}.{block.source_id}.{block.quantity}")
        return names

    def _xarray_arrays(
        self, blocks: Sequence[ResolvedBlock], frozen: Any, *, skip_mesh: bool
    ) -> Dict[str, xr.DataArray]:
        """Return one array per material block and per source quantity."""

        sources: Dict[str, List[ResolvedBlock]] = {}
        materials: List[ResolvedBlock] = []
        order: List[Tuple[str, Any]] = []
        for block in blocks:
            if block.kind == "source":
                if block.address not in sources:
                    sources[block.address] = []
                    order.append(("source", block.address))
                sources[block.address].append(block)
            elif not (skip_mesh and (block.kind == "mesh" or not block.coords)):
                materials.append(block)
                order.append(("material", block))
        addresses = [block.address for block in materials]
        unique = len(set(addresses)) == len(addresses) and not set(addresses) & set(
            sources
        )
        arrays: Dict[str, xr.DataArray] = {}
        slices = self.space.slices
        for kind, item in order:
            if kind == "source":
                arrays[item] = self._sources_to_xarray(sources[item], frozen, slices)
            else:
                name = item.address if unique else item.name
                arrays[name] = self._block_to_xarray(item, frozen, slices)
        return arrays

    def _sources_to_xarray(
        self, blocks: Sequence[ResolvedBlock], frozen: Any, slices: Mapping[str, slice]
    ) -> xr.DataArray:
        """Render one source quantity, one row per source."""

        quantity = blocks[0].quantity or "value"
        rows = []
        for block in blocks:
            values = self._block_values(block, frozen, slices=slices)
            rows.append(_deinterleave(values) if block.complex else values)
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError(f"source blocks of {blocks[0].address!r} differ in size")
        dim = f"{quantity}_component"
        coords: Dict[str, Any] = {"source": [int(b.source_id or 0) for b in blocks]}
        components = tuple(blocks[0].components or ())
        if len(components) == width and all(
            tuple(b.components or ()) == components for b in blocks
        ):
            coords[dim] = list(components)
        return xr.DataArray(
            np.vstack(rows),
            dims=("source", dim),
            coords=coords,
            name=blocks[0].address,
            attrs={"quantity": quantity, "transform": blocks[0].transform},
        )

    def _block_to_xarray(
        self, block: ResolvedBlock, frozen: Any, slices: Mapping[str, slice]
    ) -> xr.DataArray:
        if block.kind == "mesh":
            raise NotImplementedError(
                f"mesh block {block.name!r} has no lattice; use ControlVector.to_mesh"
            )
        if not block.coords:
            raise ValueError(f"block {block.name!r} carries no coordinates")
        values = self._block_values(block, frozen, slices=slices)
        if block.complex:
            values = _deinterleave(values)
        data = values.reshape(block.shape, order="F")
        coords = {dim: np.asarray(block.coords[dim]) for dim in block.dims}
        extra_coords = {
            name: (block.dims[0], np.asarray(v))
            for name, v in block.coords.items()
            if name not in block.dims and len(block.dims) == 1
        }
        attrs: Dict[str, Any] = {"block": block.name, "transform": block.transform}
        attrs.update(self._value_attrs(block))
        if block.coordinate_system:
            attrs["coordinate_system"] = block.coordinate_system
        result = xr.DataArray(
            data,
            dims=block.dims,
            coords={**coords, **extra_coords},
            name=block.address,
            attrs=attrs,
        )
        for dim, unit in self.space._axis_units(block).items():
            if dim in result.coords:
                result.coords[dim].attrs["units"] = unit
        if block.units and block.kind == "interface":
            # Coordinates are positions; an interface's ``center`` is an index.
            for name in result.coords:
                if name != "center":
                    result.coords[name].attrs["units"] = block.units
        return result

    def _block_values(
        self,
        block: ResolvedBlock,
        frozen: Any = np.nan,
        *,
        slices: Optional[Mapping[str, slice]] = None,
    ) -> np.ndarray:
        """Expand just this block, sharing one slice map across a multi-block export."""
        if slices is None:
            slices = self.space.slices
        active = self._values[slices[block.name]]
        if active.size == block.size:
            return active.copy()
        values = np.full(block.size, frozen, dtype=self._values.dtype)
        values[self.space._mask_of(block)] = active
        return values

    def _grid_sampling(
        self,
        grid: Any,
        key: str,
        *,
        context: Optional[EvaluationContext] = None,
    ) -> Tuple[xr.DataArray, csr_matrix, np.ndarray]:
        """Prepare the shared rendering and metric-pullback sampling map.

        This evaluates the basis rather than joining coefficients. Bound
        layered models resolve surface-relative depth and mask other layers.
        Grid units are converted to model units when declared. An explicit
        ``context`` can supply other maps in control units, in grid storage
        order. The returned validity mask excludes points outside the material
        domain but leaves frozen-column handling to the caller.
        """
        from frequensolve.geometry.grids import CartesianGrid
        from frequensolve.units import ureg

        if not isinstance(grid, CartesianGrid):
            raise TypeError("to_grid requires a CartesianGrid")
        block = self.space.block(key)
        control = block.control
        if not isinstance(control, (HatControl, BSplineControl) + _TENSOR_CONTROLS):
            raise NotImplementedError(
                "to_grid supports hat, B-spline, tensor-hat and tensor B-spline blocks"
            )
        dims = tuple(grid.dims[::-1])
        coords = {
            dim: np.linspace(grid.x0[i], grid.x1[i], grid.n[i])
            for i, dim in enumerate(grid.dims)
        }
        result = xr.DataArray(
            np.zeros(grid.shape), dims=dims, coords=coords, name=block.address
        )
        simulation = getattr(self.space, "simulation", None)
        binding = None if simulation is None else _BindContext(simulation)
        # Bare grid and control coordinates are in the default length.
        default = simulation_unit_defaults(simulation).unit_for("length")
        axes = (
            control.axes if isinstance(control, _TENSOR_CONTROLS) else (control.axis,)
        )
        grid_units = grid._units_by_axis(simulation)
        targets = dict(zip(axes, getattr(control, "axis_units", ()) or ()))
        samples = result.copy(deep=False)
        for dim, values in coords.items():
            source = grid_units[dim]
            target = targets.get(dim) or block.units or default
            result.coords[dim].attrs["units"] = source
            if context is None:
                samples = samples.assign_coords(
                    {dim: ureg.Quantity(values, source).to(target).magnitude}
                )
                samples.coords[dim].attrs["units"] = target

        system_name = control.coordinate_system
        if context is None:
            if (grid.system or "global") != "global":
                raise ValueError(
                    "non-global grids require an explicit EvaluationContext"
                )
            if system_name == "global" or (binding and binding.is_global(system_name)):
                coordinate_values = {
                    axis: samples.coords[axis].broadcast_like(samples).values
                    for axis in axes
                }
            elif binding is not None and binding.is_layered:
                system = binding.coordinate_system(system_name)
                coordinate_values = {}
                for name in axes:
                    axis = binding.model._axis_for_dimension(system, name)
                    if axis is None:
                        raise ValueError(
                            f"coordinate system {system_name!r} has no axis {name!r}"
                        )
                    coordinate_values[name] = (
                        binding.model._axis_coordinate(system, axis, samples)
                        .broadcast_like(samples)
                        .values
                    )
            else:
                raise ValueError(
                    "this coordinate system requires an explicit EvaluationContext"
                )
            context = EvaluationContext(
                coordinate_values,
                coordinate_system=system_name,
                shape=grid.shape,
                dims=dims,
            )
        if context.shape != tuple(grid.shape) or (
            context.dims and context.dims != dims
        ):
            raise ValueError(
                "evaluation context must follow the grid's shape and dimension order"
            )
        if isinstance(control, _TENSOR_CONTROLS):
            operator = _LatticeRepresentation(control).sampling_operator(
                {axis: context.coordinate(axis, system_name) for axis in axes}
            )
        else:
            operator = ControlRepresentation(control).sampling_operator(context)
        valid = np.asarray(abs(operator).sum(axis=1)).ravel() > 0
        valid = valid.reshape(grid.shape)
        if (
            binding
            and binding.is_layered
            and block.subdomain
            and (grid.system or "global") == "global"
        ):
            valid &= (
                binding.model._get_layer_mask(
                    binding.subdomain(block.subdomain), samples
                )
                .transpose(*dims)
                .values
            )
            for axis, limits in (
                ("x", binding.model.x_limits),
                ("y", binding.model.y_limits),
            ):
                if limits is not None and axis in samples.coords:
                    coord = samples.coords[axis].broadcast_like(samples).values
                    valid &= (coord >= limits[0]) & (coord <= limits[1])
        return result, operator, valid

    def to_grid(
        self,
        grid: Any,
        key: str,
        *,
        context: Optional[EvaluationContext] = None,
        frozen: Any = np.nan,
    ) -> xr.DataArray:
        """Evaluate a field on a grid.

        Mesh gradients returned by a native linearization are converted by
        Sauce with constrained lumped mass before sampling. Other vectors are
        treated as primal coefficients. Use ``lin.field(v, input_role='dual')``
        to convert an independently loaded mesh covector explicitly.

        Coordinates, units and material masks follow the bound simulation.
        Values precede the material reference/transform. A frozen coefficient
        between supported ones of a lattice is interpolated from them (no
        stripes where the control is finer than the solver's quadrature);
        samples outside the block or touched by other frozen coefficients
        receive ``frozen``.
        """

        if self._field_factory is not None and self.space.block(key).kind == "mesh":
            return self._field_factory(self).to_grid(
                grid, key, context=context, frozen=frozen
            )
        result, operator, valid = self._grid_sampling(grid, key, context=context)
        block = self.space.block(key)
        mask = self.space._mask_of(block)
        values = self._block_values(block, frozen=0.0)
        if not mask.all():
            operator, supported = _supported_sampling(operator, mask, block.shape)
            valid &= supported.reshape(grid.shape)
            values = values[mask]
        sampled = np.asarray(operator @ values).reshape(grid.shape)
        result.data = np.where(valid, sampled, frozen)
        result.attrs.update(
            block=block.name,
            transform=block.transform,
            representation="sampled_control_coefficients",
            **self._value_attrs(block),
        )
        return result

    def to_mesh(
        self,
        mesh: Any = None,
        key: Optional[str] = None,
        *,
        material: Optional[int] = None,
        units: Optional[str] = None,
    ) -> Any:
        """Render mesh blocks as point data on a PyVista dataset.

        Bound native gradients first use Sauce's lumped-mass field conversion;
        ordinary vectors and already-preconditioned updates are interpolated as
        primal coefficients. Numeric vector values are never changed.

        Pass a :class:`~frequensolve.imaging.PropertyMesh` or its ``.h5``
        artifact to reconstruct adapted leaf cells and apply hanging-node
        constraints. ``material`` is a one-based material group; when omitted
        it is inferred from the bound block's subdomain. ``units`` selects the
        displayed geometry units for this artifact path (default: the bound
        simulation's default length, ``m`` unless ``Project(units=...)`` says
        otherwise).

        For an explicitly supplied PyVista dataset, node geometry comes from outside
        the vector: ``mesh`` is a PyVista dataset (or a path PyVista can read)
        whose points follow the property-space node order.  When ``mesh`` is
        omitted the bound simulation's ``mesh`` attribute is used if it is a
        PyVista dataset; a mesh *configuration*
        (:class:`~frequensolve.mesh.mesh_manager.MeshManager`) carries no
        nodes and raises.

        Args:
            mesh: PyVista dataset or readable mesh path with one point per
                mesh-block coefficient.
            key: Restrict to one mesh block; ``None`` renders every mesh block
                as its own point array (named by property, or by address when
                properties repeat).

        Returns:
            A deep copy of ``mesh`` with one point array per block; frozen
            DOFs are ``NaN``.
        """
        if units is None:
            units = simulation_unit_defaults(
                getattr(self.space, "simulation", None)
            ).unit_for("length")

        if self._field_factory is not None:
            return self._field_factory(self).to_mesh(
                mesh, key, material=material, units=units
            )
        blocks = [
            b
            for b in (
                self.space._select(key)
                if key is not None
                else self.space.resolved_blocks
            )
            if b.kind == "mesh"
        ]
        if not blocks:
            raise ValueError(
                "the space has no mesh blocks"
                if key is None
                else f"{key!r} does not address a mesh block"
            )
        from frequensolve.imaging.property_mesh import PropertyMesh

        if isinstance(mesh, (str, Path)) and Path(mesh).suffix.lower() in {
            ".h5",
            ".hdf5",
        }:
            if len(blocks) != 1:
                raise ValueError(
                    "Select one mesh block when reading a property-space artifact"
                )
            if material is None:
                model = getattr(getattr(self.space, "simulation", None), "model", None)
                names = [layer.name for layer in getattr(model, "subdomains", [])]
                if blocks[0].subdomain not in names:
                    raise ValueError(
                        "Pass material= for an unbound property-space artifact"
                    )
                material = names.index(blocks[0].subdomain) + 1
            mesh = PropertyMesh.read(mesh, material=material)
        if isinstance(mesh, PropertyMesh):
            if len(blocks) != 1:
                raise ValueError("Select one mesh block for a PropertyMesh")
            block = blocks[0]
            if block.basis_identity and block.basis_identity != mesh.control_identity(
                block.transform
            ):
                raise ValueError(
                    "PropertyMesh identity does not match the control basis"
                )
            return mesh.to_mesh(
                self._block_values(block), name=block.prop or block.address, units=units
            )
        dataset = _resolve_mesh_dataset(mesh, self.space, blocks)
        grid = dataset.copy(deep=True)
        props = [b.prop or b.address for b in blocks]
        unique = len(set(props)) == len(props)
        for block in blocks:
            if block.size != int(dataset.n_points):
                raise ValueError(
                    f"mesh block {block.name!r} has {block.size} coefficients but the "
                    f"mesh has {int(dataset.n_points)} points"
                )
            name = (block.prop or block.address) if unique else block.address
            grid.point_data[name] = self._block_values(block)
        return grid

    def to_property(self, grid: Any, key: str, *, frozen: Any = np.nan) -> Any:
        """Sample a field for model-property use; bound mesh gradients use native lumped mass."""
        from frequensolve.model.property import Property

        return Property(self.to_grid(grid, key, frozen=frozen))

    def plot(self, key: Optional[str] = None, ax: Any = None, **kwargs: Any) -> Any:
        """Plot blocks with matplotlib (PyVista for mesh blocks).

        Depth profiles are drawn vertically, values against the datum
        coordinate (``depth below <surface>`` or global ``z``, growing
        downwards); lattices as a
        ``pcolormesh`` over the physical extent (``z`` downwards; 3-D lattices
        take a ``slice={axis: index}`` keyword, default the middle ``y``
        plane); interface blocks as coefficients against the center index;
        source blocks as grouped bars per source id (real and imaginary parts
        for complex quantities); mesh blocks through :meth:`to_mesh` on a
        PyVista plotter (``mesh=`` and ``plotter=`` keywords). Axis-aligned
        2D meshes evaluate original cell shape functions at display pixels
        (``resolution=600`` along the longer axis), avoiding diagonal
        interpolation artifacts in quads. Frozen DOFs appear as gaps.

        With ``grid=CartesianGrid(...)``, plot a 2D field using :meth:`to_grid`.
        Native mesh gradients retain their physical density conversion.
        Pass ``clip_percentile=99`` for symmetric limits at the 99th percentile
        of finite absolute values. Use ``title``, ``figsize`` or an existing
        ``ax`` to customize the plot. Clipping affects only the display.

        Args:
            key: Block key, address or qualified name; ``None`` draws every
                non-mesh block on its own axes of a new figure.
            ax: Existing matplotlib axes (single-block plots only).
            **kwargs: Forwarded to the matplotlib artist (``cmap``, ``vmin``,
                ``vmax``, ``color`` ...).

        Returns:
            The matplotlib ``Axes`` (one block or one source quantity), a list
            of axes (several blocks), or the PyVista plotter (mesh blocks).
        """

        grid = kwargs.pop("grid", None)
        if grid is not None:
            if key is None:
                raise ValueError("plot(grid=...) requires one block key")
            sampled = self.to_grid(grid, key, context=kwargs.pop("context", None))
            return _plot_sampled_field(sampled, ax, **kwargs)
        if key is None:
            blocks = [b for b in self.space.resolved_blocks if b.kind != "mesh"]
            if not blocks:
                raise ValueError("the space has only mesh blocks; plot(key=...)")
        else:
            blocks = list(self.space._select(key))
        if any(b.kind == "mesh" for b in blocks):
            if len(blocks) != 1 or ax is not None:
                raise ValueError("mesh blocks are plotted one at a time without ax")
            return _plot_mesh_block(self, blocks[0], **kwargs)
        groups = _plot_groups(blocks)
        plt = _matplotlib()
        if ax is None:
            figure, axes = plt.subplots(
                len(groups),
                1,
                figsize=kwargs.pop("figsize", (6.0, 3.2 * len(groups))),
                squeeze=False,
            )
            axes = list(axes[:, 0])
            figure.tight_layout()
        else:
            if len(groups) != 1:
                raise ValueError(f"{key!r} addresses {len(groups)} plots; ax takes one")
            axes = [ax]
        for axis, group in zip(axes, groups):
            _draw_block_group(self, axis, group, dict(kwargs))
        return axes[0] if len(axes) == 1 else axes

    # -- files --------------------------------------------------------------------

    def to_file(
        self,
        *,
        state_fingerprint: Optional[str] = None,
        registry_fingerprint: Optional[str] = None,
        native: bool = False,
    ) -> ControlVectorFile:
        """Return the ``fs-control-vector-1`` representation.

        Frozen DOFs are written as zeros and the space's support masks travel
        along under ``/support/<block>``.
        """

        full = self.space.to_sauce_vector(self)
        slices = self.space.full_slices
        blocks = {name: full[sl] for name, sl in slices.items()}
        return ControlVectorFile(
            blocks,
            state_fingerprint=state_fingerprint,
            control_registry_fingerprint=registry_fingerprint,
            native=native,
            control_spaces={
                b.name: b.basis_identity
                for b in self.space.resolved_blocks
                if b.basis_identity
            },
            support=self.space.support_masks(),
            support_min_support=self.space.min_support,
        )

    @classmethod
    def from_file(
        cls, file: Union[ControlVectorFile, str, Path], space: ControlSpace
    ) -> "ControlVector":
        """Read a vector file onto ``space``.

        Blocks are matched by qualified name and must all be present with
        the space's sizes.  When the file carries support masks and ``space``
        freezes nothing, the returned vector lives on
        ``space.with_support(file.support)``.
        """

        if not isinstance(file, ControlVectorFile):
            file = ControlVectorFile.read(file)
        _check_artifact_basis(file, space)
        if file.support and not space.support_masks():
            space = space.with_support(
                {n: m for n, m in file.support.items() if n in space.blocks},
                min_support=file.support_min_support,
            )
        full = np.zeros(space.full_size, dtype=np.float64)
        for name, sl in space.full_slices.items():
            try:
                values = file[name]
            except KeyError as exc:
                raise ValueError(f"vector file has no block {name!r}") from exc
            if values.size != sl.stop - sl.start:
                raise ValueError(
                    f"block {name!r} has {values.size} entries in the file; "
                    f"the space has {sl.stop - sl.start}"
                )
            full[sl] = values
        return space.from_sauce_vector(full)

    def save(
        self,
        path: Union[str, Path],
        *,
        state_fingerprint: Optional[str] = None,
        registry_fingerprint: Optional[str] = None,
        native: bool = False,
    ) -> Path:
        """Write the vector as an ``fs-control-vector-1`` file."""

        return self.to_file(
            state_fingerprint=state_fingerprint,
            registry_fingerprint=registry_fingerprint,
            native=native,
        ).write(path)

    @classmethod
    def load(cls, path: Union[str, Path], space: ControlSpace) -> "ControlVector":
        """Read an ``fs-control-vector-1`` file onto ``space``."""

        return cls.from_file(ControlVectorFile.read(path), space)

    def __repr__(self) -> str:
        return f"ControlVector(size={self.size}, blocks={list(self.space.blocks)})"


# ---------------------------------------------------------------------------
# control state
# ---------------------------------------------------------------------------


class ControlState:
    """Complete baseline over every block of a space (``fs-control-state-1``).

    Values live in the Sauce layout (frozen DOFs included, complex blocks
    interleaved).  Use :meth:`vector` to take the active slice on a
    restricted space and :meth:`with_update` to write one back.

    ``scaling`` / ``scaling_units`` carry Sauce's per-block physical scale of
    one stored coordinate (``/scaling/<block>``, written for
    ``source.<i>.mechanism`` blocks of a ``state_output``); they travel with
    :meth:`with_update`, :meth:`from_file` and :meth:`to_file` and let
    :meth:`~frequensolve.imaging.problem.ImagingProblem.simulation_at`
    convert mechanism coordinates to physical source strengths.
    """

    def __init__(
        self,
        space: ControlSpace,
        values: Any,
        *,
        scaling: Optional[Mapping[str, float]] = None,
        scaling_units: Optional[Mapping[str, str]] = None,
    ):
        if not isinstance(space, ControlSpace):
            raise TypeError("ControlState requires a ControlSpace")
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("control states are real; complex blocks interleave")
        array = np.array(array, dtype=np.float64).reshape(-1)
        if array.size != space.full_size:
            raise ValueError(
                f"state has {array.size} entries; the space layout has "
                f"{space.full_size}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("control state values must be finite")
        self.space = space
        self._values = array
        names = set(space.blocks)
        self.scaling: Dict[str, float] = {}
        for name, value in dict(scaling or {}).items():
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(f"scaling of {name!r} must be finite and positive")
            if name in names:
                self.scaling[name] = number
        self.scaling_units: Dict[str, str] = {
            name: str(units)
            for name, units in dict(scaling_units or {}).items()
            if name in self.scaling
        }

    def _scales(self) -> Dict[str, Any]:
        return {"scaling": self.scaling, "scaling_units": self.scaling_units}

    def copy(self) -> "ControlState":
        """Return an independent copy, for example of ``problem.state`` before
        :meth:`FWI.run <frequensolve.imaging.FWI.run>` advances it::

            start = problem.state.copy()
            result = fwi.run()
            problem.state = start  # back to the starting model
        """

        return ControlState(self.space, self._values.copy(), **self._scales())

    @property
    def values(self) -> np.ndarray:
        """Return the Sauce-layout values (a view)."""

        return self._values

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._values, dtype=dtype)

    @property
    def size(self) -> int:
        return int(self._values.size)

    @classmethod
    def from_simulation(cls, space: ControlSpace) -> "ControlState":
        """Return FrequenSolve's authored baseline of a bound space.

        Material blocks start at zero (the bind installs zero coefficients)
        and interface blocks carry the rbf coefficients; those values are
        authoritative.  Every other block is a provisional placeholder:
        source positions carry the acquisition coordinates, mechanism,
        signature-derivative, reflectivity and mesh blocks are zero and
        signatures are ``1 + 0j``.  Sauce's ``controls.state_output`` (see
        :meth:`from_file`) is authoritative for those, and
        :class:`~frequensolve.imaging.ImagingProblem` replaces them (with the
        mechanism ``/scaling``) by registry discovery before exposing
        ``problem.state``.
        """

        values = np.zeros(space.full_size, dtype=np.float64)
        for block, sl in zip(space.resolved_blocks, space.full_slices.values()):
            if block.baseline is not None:
                values[sl] = block.baseline
        return cls(space, values)

    @classmethod
    def from_blocks(
        cls, space: ControlSpace, blocks: Mapping[str, Any]
    ) -> "ControlState":
        """Build a state from per-block arrays (complex allowed)."""

        full = np.zeros(space.full_size, dtype=np.float64)
        slices = space.full_slices
        seen: set = set()
        for name, values in blocks.items():
            block = space.block(name)
            space._assign_block(full, slices, block, values, seen)
        missing = [b.name for b in space.resolved_blocks if b.name not in seen]
        if missing:
            raise ValueError(f"state is missing block(s) {missing}")
        return cls(space, full)

    @classmethod
    def from_file(
        cls, file: Union[ControlStateFile, str, Path], space: ControlSpace
    ) -> "ControlState":
        """Read an ``fs-control-state-1`` file onto ``space``.

        Blocks are matched by qualified name.  Support masks in the file are
        adopted when ``space`` freezes nothing.
        """

        if not isinstance(file, ControlStateFile):
            file = ControlStateFile.read(file)
        _check_artifact_basis(file, space)
        if file.support and not space.support_masks():
            space = space.with_support(
                {n: m for n, m in file.support.items() if n in space.blocks},
                min_support=file.support_min_support,
            )
        full = np.zeros(space.full_size, dtype=np.float64)
        for name, sl in space.full_slices.items():
            if name not in file.blocks:
                raise ValueError(f"state file has no block {name!r}")
            values = file[name]
            if values.size != sl.stop - sl.start:
                raise ValueError(
                    f"block {name!r} has {values.size} entries in the file; "
                    f"the space has {sl.stop - sl.start}"
                )
            full[sl] = values
        return cls(space, full, scaling=file.scaling, scaling_units=file.scaling_units)

    @classmethod
    def from_manifest(
        cls, manifest: ControlRegistryManifest, space: Optional[ControlSpace] = None
    ) -> "ControlState":
        """Return the manifest baseline on ``space`` (default: the manifest space)."""

        if space is None:
            space = ControlSpace.from_manifest(manifest)
        blocks = manifest.unpack_state()
        return cls.from_blocks(space, {name: blocks[name] for name in space.blocks})

    def to_file(self) -> ControlStateFile:
        """Return the ``fs-control-state-1`` representation."""

        blocks = {name: self._values[sl] for name, sl in self.space.full_slices.items()}
        return ControlStateFile(
            blocks,
            support=self.space.support_masks(),
            support_min_support=self.space.min_support,
            scaling=dict(self.scaling),
            scaling_units=dict(self.scaling_units),
            control_spaces={
                b.name: b.basis_identity
                for b in self.space.resolved_blocks
                if b.basis_identity
            },
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Write the state as an ``fs-control-state-1`` file."""

        return self.to_file().write(path)

    @classmethod
    def load(cls, path: Union[str, Path], space: ControlSpace) -> "ControlState":
        """Read an ``fs-control-state-1`` file onto ``space``."""

        return cls.from_file(ControlStateFile.read(path), space)

    def __getitem__(self, key: str) -> Any:
        blocks = self.space._select(key)
        out = {}
        slices = self.space.full_slices
        for block in blocks:
            values = np.array(self._values[slices[block.name]], copy=True)
            out[block.name] = _deinterleave(values) if block.complex else values
        if len(blocks) == 1:
            return out[blocks[0].name]
        return out

    def blocks(self) -> Dict[str, np.ndarray]:
        """Return ``qualified name -> Sauce-layout block`` arrays."""

        return {
            name: np.array(self._values[sl], copy=True)
            for name, sl in self.space.full_slices.items()
        }

    def vector(self, subspace: Optional[ControlSpace] = None) -> ControlVector:
        """Return the active slice of this state on ``subspace``."""

        subspace = self.space if subspace is None else subspace
        full = np.zeros(subspace.full_size, dtype=np.float64)
        mine = self.space.full_slices
        for name, sl in subspace.full_slices.items():
            if name not in mine:
                raise ValueError(f"state has no block {name!r}")
            if mine[name].stop - mine[name].start != sl.stop - sl.start:
                raise ValueError(f"block {name!r} differs in size between spaces")
            if not _same_basis(self.space.block(name), subspace.block(name)):
                raise ValueError(f"block {name!r} differs in basis between spaces")
            full[sl] = self._values[mine[name]]
        return subspace.from_sauce_vector(full)

    def with_update(self, *args: Any) -> "ControlState":
        """Return a new state with the vector's active DOFs written back.

        Accepts ``with_update(vector)`` or ``with_update(space, values)``.
        Frozen DOFs of the vector's space keep their state values.
        """

        if len(args) == 1:
            vector = args[0]
            if not isinstance(vector, ControlVector):
                raise TypeError("with_update(vector) requires a ControlVector")
        elif len(args) == 2:
            space, values = args
            vector = (
                values
                if isinstance(values, ControlVector)
                else ControlVector(values, space)
            )
            if not vector.space.equivalent(space):
                raise ValueError("vector does not live on the given space")
        else:
            raise TypeError("with_update takes a vector or (space, values)")
        values = np.array(self._values, copy=True)
        mine = self.space.full_slices
        sub = vector.space
        full = sub.to_sauce_vector(vector)
        for block, sl in zip(sub.resolved_blocks, sub.full_slices.values()):
            if block.name not in mine:
                raise ValueError(f"state has no block {block.name!r}")
            target = mine[block.name]
            if target.stop - target.start != block.size:
                raise ValueError(f"block {block.name!r} differs in size between spaces")
            if not _same_basis(self.space.block(block.name), block):
                raise ValueError(
                    f"block {block.name!r} differs in basis between spaces"
                )
            mask = sub._mask_of(block)
            segment = values[target]
            segment[mask] = full[sl][mask]
            values[target] = segment
        return ControlState(self.space, values, **self._scales())

    def to_xarray(self, key: Optional[str] = None) -> Any:
        """Render material blocks as xarray (see :meth:`ControlVector.to_xarray`)."""

        return self.vector(self.space.without_support()).to_xarray(key)

    def to_grid(self, grid: Any, key: str, **kwargs: Any) -> xr.DataArray:
        """Evaluate the baseline; see :meth:`ControlVector.to_grid`."""

        return self.vector(self.space.without_support()).to_grid(grid, key, **kwargs)

    def to_mesh(
        self, mesh: Any = None, key: Optional[str] = None, **kwargs: Any
    ) -> Any:
        """Render the baseline on its property mesh, including frozen values."""

        return self.vector(self.space.without_support()).to_mesh(mesh, key, **kwargs)

    def plot(self, key: Optional[str] = None, ax: Any = None, **kwargs: Any) -> Any:
        """Plot the baseline (see :meth:`ControlVector.plot`; nothing is frozen)."""

        return self.vector(self.space.without_support()).plot(key, ax, **kwargs)

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, ControlState):
            return NotImplemented
        return self.space.blocks == other.space.blocks and np.array_equal(
            self._values, other._values
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"ControlState(size={self.size}, blocks={list(self.space.blocks)})"
