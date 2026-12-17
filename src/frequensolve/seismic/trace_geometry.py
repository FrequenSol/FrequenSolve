"""Geometry and coordinate helpers for trace arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, cast

import numpy as np
import xarray as xr

# Register the ``trace.fs`` accessor when available.  The import is intentionally
# direct so this helper does not depend on ``frequensolve.seismic`` package
# exports during initialization.
import frequensolve.seismic.trace_record as _trace_record  # noqa: F401
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.units import LEGACY_DEFAULT_UNITS, _magnitude_in


@dataclass(frozen=True)
class AxisInfo:
    """Display axis extracted from trace coordinates or survey metadata."""

    values: np.ndarray
    label: str
    coordinate_index: int | None = None
    units: str = ""


def as_trace_array(trace: xr.DataArray, *, caller: str = "trace") -> xr.DataArray:
    """Validate and squeeze a trace ``DataArray``.

    Args:
        trace: Trace data array.
        caller: Name used in error messages.

    Returns:
        Squeezed trace array.
    """

    if not isinstance(trace, xr.DataArray):
        raise TypeError(f"{caller} expects an xarray.DataArray")
    return trace.squeeze(drop=True)


def require_dims(trace: xr.DataArray, *dims: str) -> None:
    """Raise a clear error if ``trace`` is missing required dimensions."""

    missing = [dim for dim in dims if dim not in trace.dims]
    if missing:
        names = ", ".join(repr(dim) for dim in missing)
        raise ValueError(f"trace is missing required dimension(s): {names}")


def to_numpy(value: Any) -> np.ndarray:
    """Convert eager or dask-backed array values to ``numpy``.

    Args:
        value: Array-like object, possibly with ``compute``.

    Returns:
        NumPy array.
    """

    if hasattr(value, "compute"):
        value = value.compute()
    return np.asarray(value)


def trace_values(trace: xr.DataArray, *, complex_: bool = False) -> np.ndarray:
    """Return trace values as a real or complex ``numpy`` array.

    Args:
        trace: Trace data array.
        complex_: Whether to preserve/convert to complex values.

    Returns:
        NumPy array of trace values.
    """

    values = to_numpy(trace.data)
    if complex_:
        return np.asarray(values, dtype=np.complex128)
    return np.real(values)


def coordinate_values(
    trace: xr.DataArray,
    dim: str,
    *,
    scale: float = 1.0,
    require_numeric: bool = False,
) -> np.ndarray:
    """Return coordinate values for ``dim`` or a one-based ordinal fallback."""

    if dim in trace.coords:
        raw = to_numpy(trace.coords[dim].data)
    else:
        raw = np.arange(1, trace.sizes[dim] + 1)

    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        if require_numeric:
            raise ValueError(f"{dim!r} coordinates must be numeric") from None
        values = np.arange(1, trace.sizes[dim] + 1, dtype=float)
    return values * scale


def coordinate_label(trace: xr.DataArray, dim: str, default: str) -> str:
    """Build a display label from coordinate metadata.

    Args:
        trace: Trace data array.
        dim: Coordinate dimension name.
        default: Label used when coordinate metadata is unavailable.

    Returns:
        Display label, including units when present.
    """

    if dim not in trace.coords:
        return default
    coord = trace.coords[dim]
    label = coord.attrs.get("long_name") or coord.attrs.get("description") or default
    units = coord.attrs.get("units")
    return f"{label} [{units}]" if units else str(label)


def ensure_monotonic(values: np.ndarray, *, name: str) -> None:
    """Validate a strictly increasing coordinate axis.

    Args:
        values: Coordinate values.
        name: Coordinate name used in error messages.

    Raises:
        ValueError: If fewer than two samples exist or values are not strictly
            increasing.
    """

    if values.size < 2:
        raise ValueError(f"{name} needs at least two samples")
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} coordinates must be strictly increasing")


def select_time(trace: xr.DataArray, t_max: float | None = None) -> xr.DataArray:
    """Slice a time-domain trace by final time.

    Args:
        trace: Time-domain trace array.
        t_max: Optional final time, in the time coordinate's units or as a
            time quantity.

    Returns:
        Trace sliced through ``t_max``.
    """

    if t_max is None:
        return trace
    require_dims(trace, "time")
    units = str(trace.coords["time"].attrs.get("units") or "s")
    return trace.sel(time=slice(None, _magnitude_in(t_max, units, "T_max")))


def select_frequency(
    trace: xr.DataArray,
    *,
    frequency: float | None = None,
    frequency_index: int | None = None,
) -> xr.DataArray:
    """Select one frequency sample from a frequency-domain trace.

    ``frequency`` is matched to the nearest numeric frequency coordinate.
    ``frequency_index`` is a zero-based positional index.  When neither is
    provided, the first positive frequency sample is selected when available;
    otherwise the first sample is selected.
    """

    require_dims(trace, "frequency")
    if frequency is not None and frequency_index is not None:
        raise ValueError("Specify either frequency or frequency_index, not both")
    if frequency_index is not None:
        return trace.isel(frequency=int(frequency_index))
    values = coordinate_values(trace, "frequency", require_numeric=True)
    if frequency is None:
        positive = np.flatnonzero(values > 0.0)
        index = int(positive[0]) if positive.size else 0
        return trace.isel(frequency=index)

    index = int(np.nanargmin(np.abs(values - float(frequency))))
    return trace.isel(frequency=index)


def _selected_frequency_value(trace: xr.DataArray) -> float | None:
    """Return a scalar selected frequency coordinate when present."""

    if "frequency" not in trace.coords:
        return None
    values = np.asarray(trace.coords["frequency"].data, dtype=float).ravel()
    if values.size == 0:
        return None
    return float(values[0])


def sampling_rate(trace: xr.DataArray) -> float:
    """Return samples per second from the ``time`` coordinate.

    Args:
        trace: Time-domain trace array.

    Returns:
        Sampling rate in hertz.
    """

    times = coordinate_values(trace, "time", require_numeric=True)
    ensure_monotonic(times, name="time")
    return 1.0 / float(np.mean(np.diff(times)))


#: Receiver position coordinates attached to gathers along ``receiver``, in
#: lookup order: solver trace stores give ``x``/``y``/``z``; sparse gathers
#: give ``receiver_x``/``receiver_y``/``receiver_z``.
_POSITION_COORDS = (("x", "y", "z"), ("receiver_x", "receiver_y", "receiver_z"))


def _length_quantity(value: Any, default_units: str | None) -> Any:
    """Return a length as a Pint quantity, or ``None`` when its units are unknown."""

    from frequensolve.units import Q_, is_quantity

    if value is None:
        return None
    if isinstance(value, Mapping) and set(value) >= {"value", "units"}:
        return Q_(value["value"], value["units"])
    if is_quantity(value):
        return value
    if default_units is None:
        return None
    return Q_(value, default_units)


def _fiber_device(receiver_group: Any) -> Any:
    from frequensolve.seismic.receivers import ReceiverFiber

    device = getattr(receiver_group, "device", None)
    return device if isinstance(device, ReceiverFiber) else None


def _extend_linear(samples: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Interpolate ``samples`` (rows at indices 0..n-1) at fractional indices.

    Indices past the last row continue along the last segment.
    """

    index = np.arange(len(samples), dtype=float)
    columns = samples.reshape(len(samples), -1)
    out = np.column_stack([np.interp(at, index, column) for column in columns.T])
    beyond = at > index[-1]
    if np.any(beyond) and len(samples) > 1:
        slope = columns[-1] - columns[-2]
        out[beyond] = columns[-1] + (at[beyond] - index[-1])[:, None] * slope
    return out.reshape((len(at), *samples.shape[1:]))


def fiber_channel_centres(
    starts: np.ndarray, units: str, receiver_group: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return DAS gauge centres and their distance along the fiber.

    Solver trace stores locate each DAS channel at the start of its gauge: the
    first integration sample, at arc length ``k * channel_spacing`` along the
    cable path. The centre of channel ``k`` lies half a gauge further along
    the cable. It is interpolated along the stored channel starts (exact for
    straight fibers and whenever half a gauge is a whole number of channel
    spacings), continuing along the last segment for the last channels.

    Args:
        starts: Stored channel positions, ``(n_channel, n_axis)``, in ``units``.
        units: Length units of ``starts``.
        receiver_group: Receiver group that defined the fiber.

    The fiber's bare lengths (path coordinates without units, gauge length,
    channel spacing) are read in the default length in scope: wrap the call
    in :func:`~frequensolve.units.using_unit_defaults` with the simulation
    that defined the group.

    Returns:
        ``(centres, distance)`` in ``units``: centre positions and the arc
        length from the start of the cable to each centre. ``None`` when the
        group is not a plain fiber, or when the stored positions do not start
        at the authored cable path (so the convention cannot be confirmed);
        the stored positions then stand.
    """

    from frequensolve.units import default_units

    device = _fiber_device(receiver_group)
    if device is None or any(
        value is not None for value in (device.radius, device.pitch, device.angle)
    ):
        return None
    starts = np.asarray(starts, dtype=float)
    if starts.ndim != 2 or len(starts) < 2 or not units:
        return None
    length = default_units("length")
    coordinates: Any = getattr(receiver_group, "coordinates", None)
    try:
        path = _length_quantity(
            np.asarray(coordinates.get(None), dtype=float),
            getattr(coordinates, "units", None) or length,
        )
        path = np.asarray(path.to(units).magnitude, dtype=float)
    except Exception:
        return None
    if path.ndim != 2 or path.shape[1] != starts.shape[1]:
        return None
    chords = np.linalg.norm(np.diff(starts, axis=0), axis=1)
    distance_along = np.concatenate([[0.0], np.cumsum(chords)])
    gauge = _length_quantity(device.gauge_length, length)

    if device.coordinate_mode == "gauge_centers":
        # The authored points are the centres; the stored starts sit half a
        # gauge before each of them along the cable.
        if len(path) != len(starts) or gauge is None:
            return None
        half = 0.5 * float(gauge.to(units).magnitude)
        centre_chords = np.linalg.norm(np.diff(path, axis=0), axis=1)
        return path, half + np.concatenate([[0.0], np.cumsum(centre_chords)])

    tolerance = 1e-6 * max(float(np.median(chords)), 1.0)
    if np.linalg.norm(starts[0] - path[0]) > tolerance:
        return None
    # Half a gauge in channel spacings.
    spacing = _length_quantity(device.channel_spacing, length)
    ratio = 0.5
    if spacing is not None:
        if gauge is None:
            return None
        ratio = 0.5 * float((gauge / spacing).to("").magnitude)
    at = np.arange(len(starts), dtype=float) + ratio
    distance = _extend_linear(distance_along, at)
    if gauge is not None:
        # Channel k starts k spacings along the cable: exact arc lengths.
        half = 0.5 * float(gauge.to(units).magnitude)
        distance = at / ratio * half
    return _extend_linear(starts, at), distance


def receiver_position_coords(
    positions: Any,
    *,
    axes: Any,
    units: str | list[str],
    receiver_group: Any = None,
    dim: str = "receiver",
) -> dict[str, Any]:
    """Return receiver position coordinates for a gather's receiver axis.

    Args:
        positions: Positions, ``(n_receiver, n_axis)``.
        axes: Axis names, such as ``("x", "z")`` or ``("x", "y", "z")``.
        units: Shared unit or one unit per position axis.
        receiver_group: Optional receiver group definition. DAS fibers get
            their gauge centres and a ``distance`` coordinate (arc length
            along the fiber to each gauge centre), see
            :func:`fiber_channel_centres`.
        dim: Receiver dimension name.

    Returns:
        Mapping suitable for ``DataArray.assign_coords``. Each coordinate
        carries ``units``, ``long_name`` and a ``description`` saying what the
        position marks.
    """

    positions = np.asarray(positions, dtype=float)
    description = "receiver position"
    distance = None
    if _fiber_device(receiver_group) is not None:
        description = "DAS gauge start"
        if isinstance(units, list):
            positions, units = _common_position_units(positions, units)
        centres = fiber_channel_centres(positions, units, receiver_group)
        if centres is not None:
            positions, distance = centres
            description = "DAS gauge centre"
    axis_units = units if isinstance(units, list) else [units] * len(axes)
    coords: dict[str, Any] = {
        str(axis): (
            dim,
            positions[:, index],
            {
                "long_name": str(axis).upper(),
                **({"units": axis_units[index]} if axis_units[index] else {}),
                "description": description,
            },
        )
        for index, axis in enumerate(axes)
    }
    if distance is not None:
        coords["distance"] = (
            dim,
            distance,
            {
                "long_name": "Distance along fiber",
                "units": units,
                "description": "arc length from the cable start to the gauge centre",
            },
        )
    return coords


def _common_position_units(
    values: np.ndarray, units: list | tuple
) -> tuple[np.ndarray, str]:
    """Normalize Cartesian columns before line selection and DAS distances."""
    from frequensolve.units import Q_

    if len(units) == 1:
        return values, str(units[0])
    if len(units) != values.shape[1] or not all(units):
        return values, ""
    common = str(units[0])
    if any(str(u) != common for u in units):
        converted = values.copy()
        for i, u in enumerate(units):
            converted[:, i] *= float(Q_(1, str(u)).to(common).magnitude)
        values = converted
    return values, common


def _position_axis_names(trace: xr.DataArray) -> list[str]:
    for names in _POSITION_COORDS:
        present = [
            name
            for name in names
            if name in trace.coords and trace.coords[name].dims == ("receiver",)
        ]
        if present:
            return present
    return []


def _axis_from_coordinate(
    trace: xr.DataArray,
    name: str,
    *,
    units: str,
    scale: float,
    coordinate_index: int | None,
) -> AxisInfo:
    coord = trace.coords[name]
    values = np.asarray(to_numpy(coord.data), dtype=float)
    stored_units = str(coord.attrs.get("units") or "")
    label_units = units or stored_units
    if units and stored_units:
        from frequensolve.units import Q_

        try:
            values = np.asarray(Q_(values, stored_units).to(units).magnitude)
        except Exception:
            # Not a convertible unit pair: ``units`` is only a label.
            pass
    label = str(coord.attrs.get("long_name") or name)
    return AxisInfo(
        values=values * scale,
        label=f"{label} [{label_units}]" if label_units else label,
        coordinate_index=coordinate_index,
        units=label_units if scale == 1.0 else "",
    )


def _trace_coordinate_axis(
    trace: xr.DataArray, *, coord: str | None, units: str, scale: float
) -> AxisInfo | None:
    """Return a receiver axis from coordinates carried by the gather."""

    positions = _position_axis_names(trace)
    if coord is not None:
        if coord == "receiver":
            return AxisInfo(
                values=coordinate_values(trace, "receiver", scale=scale),
                label=coordinate_label(trace, "receiver", "Receiver"),
            )
        if coord not in trace.coords or trace.coords[coord].dims != ("receiver",):
            available = sorted(
                str(name)
                for name, value in trace.coords.items()
                if value.dims == ("receiver",)
            )
            raise ValueError(
                f"Receiver coordinate {coord!r} is not on this gather's receiver "
                f"axis; available: {', '.join(available) or 'none'}"
            )
        index = positions.index(coord) if coord in positions else None
        return _axis_from_coordinate(
            trace, coord, units=units, scale=scale, coordinate_index=index
        )
    if not positions:
        return None
    # Compare physical spans, not a kilometre magnitude with a metre
    # magnitude. Keep the original column index for the shot reference.
    common = units or next(
        (
            str(trace[name].attrs["units"])
            for name in positions
            if trace[name].attrs.get("units")
        ),
        "",
    )
    span = []
    for i, name in enumerate(positions):
        column = _axis_from_coordinate(
            trace, name, units=common, scale=1.0, coordinate_index=i
        )
        span.append(np.nanmax(column.values) - np.nanmin(column.values))
    index = int(np.nanargmax(span))
    if not span[index] > 0:
        return None
    return _axis_from_coordinate(
        trace, positions[index], units=units, scale=scale, coordinate_index=index
    )


def _source_coordinate_in(
    trace: xr.DataArray, axis: int | None, units: str
) -> float | None:
    """Return one source reference coordinate converted to ``units``."""

    if axis is None or not units:
        return None
    try:
        from frequensolve.seismic.receivers import coordinate_array_metadata
        from frequensolve.seismic.trace_record import _source_coordinates
        from frequensolve.units import Q_

        values, source_units, _ = coordinate_array_metadata(
            _source_coordinates(trace, preserve_metadata=True)
        )
        values = np.asarray(values, dtype=float).reshape(-1)
        if axis >= values.size:
            return None
        if isinstance(source_units, (list, tuple)):
            source_units = source_units[axis]
        # Trace stores written since default units carry their units; older
        # ones held bare source coordinates in the legacy default length.
        source_units = source_units or LEGACY_DEFAULT_UNITS["length"]
        return float(Q_(values[axis], str(source_units)).to(units).magnitude)
    except Exception:
        return None


def _group_definition_axis(
    trace: xr.DataArray, *, units: str, scale: float
) -> tuple[AxisInfo | None, str]:
    """Return a receiver axis from the receiver-group definition.

    Returns ``(axis, reason)``; ``axis`` is ``None`` when the definition is
    unavailable or does not match the gather, and ``reason`` says why.
    """

    from frequensolve.units import Q_, unit_expression

    if not {"simulation", "receiver_group"} <= set(trace.attrs):
        return None, (
            "it has no 'simulation'/'receiver_group' attributes locating its "
            "receiver-group definition"
        )
    try:
        group = trace.fs.receiver_group
        coordinates = group.coordinates
        values = np.asarray(coordinates.get(None), dtype=float)
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
        return None, f"its receiver-group definition could not be read ({exc})"
    if values.ndim != 2 or values.shape[1] not in (2, 3):
        return None, "its receiver-group definition has no coordinate rows"
    count = trace.sizes["receiver"]
    ids = (
        np.asarray(to_numpy(trace.coords["receiver"].data))
        if ("receiver" in trace.coords)
        else np.arange(1, count + 1)
    )
    if (
        np.issubdtype(ids.dtype, np.integer)
        and ids.size
        and (ids.min() >= 1 and ids.max() <= len(values))
    ):
        values = values[ids - 1]
    elif len(values) != count:
        return None, (
            f"its receiver-group definition has {len(values)} receivers, "
            f"the gather {count}"
        )
    stored = getattr(coordinates, "units", None)
    # Simulation files written since default units give receiver coordinates
    # their units; older ones held bare coordinates in the legacy length.
    if isinstance(stored, (tuple, list)):
        values, stored = _common_position_units(values, stored)
    stored_units = (
        unit_expression(stored)
        if stored is not None
        else LEGACY_DEFAULT_UNITS["length"]
    )
    if units:
        try:
            values = np.asarray(Q_(values, stored_units).to(units).magnitude)
        except Exception as exc:
            raise ValueError(
                f"Receiver coordinates in {stored_units} cannot be shown in {units}"
            ) from exc
    label_units = units or stored_units
    span = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
    axis = int(np.nanargmax(span))
    if not span[axis] > 0:
        return None, "its receivers share one position"
    names = ["X", "Z"] if values.shape[1] == 2 else ["X", "Y", "Z"]
    return (
        AxisInfo(
            values=values[:, axis] * scale,
            label=f"{names[axis]} [{label_units}]",
            coordinate_index=axis,
            units=label_units if scale == 1.0 else "",
        ),
        "",
    )


def receiver_axis(
    trace: xr.DataArray,
    *,
    units: str = "",
    scale: float = 1.0,
    coord: str | None = None,
) -> AxisInfo:
    """Infer the most useful receiver plotting axis.

    Gathers read from trace stores carry receiver positions (``x``, ``z`` and
    ``y`` in 3D) along ``receiver``. Without ``coord``, the position that
    varies most along the gather is used; otherwise the receiver-group
    definition's coordinates, and finally the receiver numbers.

    Args:
        trace: Trace data array with a receiver dimension.
        units: Optional display units. When the chosen coordinate carries
            convertible length units, its values are converted to them;
            otherwise this is only a label.
        scale: Multiplicative coordinate scale.
        coord: Optional coordinate to use, such as ``"x"``, ``"z"``,
            ``"distance"`` (DAS) or any other coordinate along ``receiver``;
            ``"receiver"`` gives the receiver numbers.

    Returns:
        Axis values, label, and optional physical coordinate index.
    """

    return _receiver_axis(trace, units=units, scale=scale, coord=coord)[0]


def _receiver_axis(
    trace: xr.DataArray, *, units: str, scale: float, coord: str | None
) -> tuple[AxisInfo, str]:
    """Return the receiver axis and, for receiver numbers, why no positions."""

    require_dims(trace, "receiver")
    from_trace = _trace_coordinate_axis(trace, coord=coord, units=units, scale=scale)
    if from_trace is not None:
        return from_trace, ""
    from_group, reason = _group_definition_axis(trace, units=units, scale=scale)
    if from_group is not None:
        return from_group, ""
    values = coordinate_values(trace, "receiver", scale=scale)
    return (
        AxisInfo(values=values, label=coordinate_label(trace, "receiver", "Receiver")),
        reason,
    )


def source_coordinate(trace: xr.DataArray, axis: int | None) -> float | None:
    """Return the physical source coordinate for ``axis`` when metadata exists."""

    if axis is None:
        return None
    try:
        coords = np.asarray(trace.fs.source_coordinates.magnitude, dtype=float)
    except Exception:
        return None
    if coords.ndim == 0 or axis >= coords.size:
        return None
    return float(coords[axis])


def _receiver_coordinate_is_position(trace: xr.DataArray) -> bool:
    """Return whether the ``receiver`` coordinate holds positions, not ids.

    Trace stores label receivers with integer ids. A ``receiver`` coordinate
    with length units, or with floating-point values, is a position.
    """

    from frequensolve.units import Q_

    if "receiver" not in trace.coords:
        return False
    coordinate = trace.coords["receiver"]
    units = coordinate.attrs.get("units")
    if units:
        try:
            return bool(Q_(1.0, str(units)).check("[length]"))
        except Exception:
            return False
    return np.issubdtype(coordinate.dtype, np.floating)


def receiver_offsets(
    trace: xr.DataArray,
    *,
    units: str = "",
    scale: float = 1.0,
) -> tuple[np.ndarray, AxisInfo]:
    """Return receiver offsets along the receiver line.

    Offsets are positions along the coordinate that varies most, from the
    gather's ``x``/``y``/``z`` coordinates, else its receiver-group
    definition, else a ``receiver`` coordinate holding positions (length
    units or floating-point values), converted to ``units`` when given. They are measured from
    the source position when the trace metadata locates the source, and from
    the first receiver otherwise.

    Example:
        >>> offsets, axis = receiver_offsets(fd_gather, units="m")

    Raises:
        ValueError: If the gather has no receiver positions (only receiver
            numbers); offsets in receiver numbers are not distances.
    """

    axis, reason = _receiver_axis(trace, units=units, scale=scale, coord=None)
    positions_known = axis.coordinate_index is not None or bool(axis.units)
    if not positions_known and _receiver_coordinate_is_position(trace):
        axis = _axis_from_coordinate(
            trace, "receiver", units=units, scale=scale, coordinate_index=None
        )
        positions_known = True
    if not positions_known:
        raise ValueError(
            "Receiver offsets need receiver positions, but this gather has "
            "only receiver numbers: it carries no x/y/z coordinates along "
            f"'receiver' and {reason or 'has no receiver-group definition'}. "
            "Read gathers from the trace store (traces.fd / traces.td), or "
            "assign positions with gather.assign_coords(x=('receiver', x))."
        )
    source = (
        _source_coordinate_in(trace, axis.coordinate_index, axis.units)
        if axis.units
        else source_coordinate(trace, axis.coordinate_index)
    )
    offsets = (
        axis.values - source if source is not None else axis.values - axis.values[0]
    )
    return offsets, axis


def receiver_grid_shape(
    trace: xr.DataArray,
    grid_shape: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Infer the display array shape for a 2D receiver grid.

    Args:
        trace: Trace data array with a receiver dimension.
        grid_shape: Optional explicit ``(ny, nx)`` shape.

    Returns:
        Two-dimensional display shape.
    """

    require_dims(trace, "receiver")
    if grid_shape is not None:
        shape = tuple(int(n) for n in grid_shape)
        if len(shape) != 2 or shape[0] * shape[1] != trace.sizes["receiver"]:
            raise ValueError("grid_shape must be a 2D shape matching receiver count")
        return shape

    try:
        return _receiver_grid_display_shape(trace)
    except ValueError:
        pass

    grid = receiver_grid(trace)
    if grid is not None:
        shape = tuple(int(n) for n in grid.n)
        if len(shape) >= 2 and int(np.prod(shape[:2])) == trace.sizes["receiver"]:
            return shape[1], shape[0]

    n_receiver = trace.sizes["receiver"]
    root = int(round(np.sqrt(n_receiver)))
    if root * root == n_receiver:
        return root, root

    raise ValueError(
        "grid_shape is required unless receiver coordinates describe a 2D grid"
    )


def receiver_grid(trace: xr.DataArray) -> CartesianGrid | None:
    """Return the ``CartesianGrid`` backing a trace receiver group, if present."""

    for key in ("wavefield_grid", "receiver_grid", "grid"):
        payload = trace.attrs.get(key)
        if isinstance(payload, CartesianGrid):
            return payload
        if isinstance(payload, Mapping):
            if "dims" in payload and "coords" in payload:
                try:
                    return _cartesian_grid_from_xarray_payload(payload)
                except Exception:
                    continue
            try:
                return CartesianGrid.from_fs(dict(payload))
            except Exception:
                pass

    try:
        return cast(CartesianGrid | None, trace.fs.receiver_group.grid)
    except Exception:
        return None


def _wavefield_grid_payload(trace: xr.DataArray) -> Mapping[str, Any] | None:
    for key in ("wavefield_grid", "receiver_grid", "grid"):
        payload = trace.attrs.get(key)
        if isinstance(payload, Mapping) and "dims" in payload and "coords" in payload:
            return payload
    return None


def _coord_payload_values(payload: Mapping[str, Any], dim: str) -> np.ndarray:
    coord = payload.get("coords", {}).get(dim)
    if coord is None:
        raise ValueError(f"wavefield grid is missing coordinate {dim!r}")
    if isinstance(coord, Mapping):
        if "data" in coord:
            coord = coord["data"]
        elif "values" in coord:
            coord = coord["values"]
        elif "value" in coord:
            coord = coord["value"]
        else:
            raise ValueError(f"wavefield grid coordinate {dim!r} requires data")
    values = np.asarray(coord, dtype=float).ravel()
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"wavefield grid coordinate {dim!r} must be 1D")
    return values


def _coord_payload_units(payload: Mapping[str, Any], dim: str) -> str:
    coord = payload.get("coords", {}).get(dim)
    if isinstance(coord, Mapping) and coord.get("units"):
        return str(coord["units"])
    units = payload.get("units")
    if isinstance(units, (list, tuple)):
        dims = list(payload.get("dims") or [])
        index = dims.index(dim) if dim in dims else -1
        return str(units[index]) if 0 <= index < len(units) and units[index] else ""
    if units:
        return str(units)
    return ""


def _coords_uniform(values: np.ndarray) -> bool:
    if values.size < 3:
        return True
    diffs = np.diff(values)
    return bool(np.allclose(diffs, diffs[0]))


def _cartesian_grid_from_xarray_payload(payload: Mapping[str, Any]) -> CartesianGrid:
    dims = list(payload["dims"])
    coords = {}
    for dim in dims:
        units = _coord_payload_units(payload, dim)
        coords[dim] = (
            dim,
            _coord_payload_values(payload, dim),
            {"units": units} if units else {},
        )
    attrs = {"system": str(payload["system"])} if payload.get("system") else {}
    return CartesianGrid.from_xarray(
        xr.DataArray(dims=dims, coords=coords, attrs=attrs)
    )


def wavefield_grid_display(
    trace: xr.DataArray,
    *,
    x: str | None = None,
    y: str | None = None,
    L_scale: float = 1.0,
) -> dict[str, Any] | None:
    """Return display metadata for gridded wavefield traces.

    Args:
        trace: Wavefield trace data array.
        x: Grid dimension to display on the horizontal axis.
        y: Grid dimension to display on the vertical axis.
        L_scale: Coordinate scale factor applied to display extents.

    Returns:
        Mapping with extent, labels, coordinates, and uniform-grid flag, or
        ``None`` when no compatible grid metadata is available.
    """

    payload = _wavefield_grid_payload(trace)
    if payload is not None:
        dims = _wavefield_grid_display_dims(payload)
        if dims is None:
            return None
        y_dim, x_dim, transpose = _resolve_wavefield_display_dims(
            (dims[0], dims[1]), x=x, y=y
        )
        x_values = _coord_payload_values(payload, x_dim) * L_scale
        y_values = _coord_payload_values(payload, y_dim) * L_scale
        x_units = _coord_payload_units(payload, x_dim)
        y_units = _coord_payload_units(payload, y_dim)
        return {
            "dimensions": (dims[0], dims[1]),
            "extent": [
                float(x_values[0]),
                float(x_values[-1]),
                float(y_values[-1]),
                float(y_values[0]),
            ],
            "xlabel": f"{x_dim.upper()}{f' [{x_units}]' if x_units else ''}",
            "ylabel": f"{y_dim.upper()}{f' [{y_units}]' if y_units else ''}",
            "x": x_values,
            "y": y_values,
            "uniform": _coords_uniform(x_values) and _coords_uniform(y_values),
            "transpose": transpose,
        }

    grid = receiver_grid(trace)
    if grid is None or len(grid.n) < 2:
        return None
    units = f" [{grid.units}]" if grid.units else ""
    dims = list(grid.dims) if len(grid.dims) >= 2 else ["x", "z"]
    y_dim, x_dim, transpose = _resolve_wavefield_display_dims(
        (dims[1], dims[0]), x=x, y=y
    )
    axis_index = {dims[0]: 0, dims[1]: 1}
    x_index = axis_index[x_dim]
    y_index = axis_index[y_dim]
    grid_x_values = np.linspace(grid.x0[x_index], grid.x1[x_index], grid.n[x_index])
    grid_y_values = np.linspace(grid.x0[y_index], grid.x1[y_index], grid.n[y_index])
    return {
        "dimensions": (dims[0], dims[1]),
        "extent": [
            float(grid_x_values[0]) * L_scale,
            float(grid_x_values[-1]) * L_scale,
            float(grid_y_values[-1]) * L_scale,
            float(grid_y_values[0]) * L_scale,
        ],
        "xlabel": f"{x_dim.upper()}{units}",
        "ylabel": f"{y_dim.upper()}{units}",
        "x": grid_x_values * L_scale,
        "y": grid_y_values * L_scale,
        "uniform": True,
        "transpose": transpose,
    }


def _resolve_wavefield_display_dims(
    native_dims: tuple[str, str],
    *,
    x: str | None,
    y: str | None,
) -> tuple[str, str, bool]:
    """Resolve xarray-style axis selectors against two display dimensions."""

    native_y, native_x = native_dims
    available = (native_y, native_x)
    for axis_name, dim in (("x", x), ("y", y)):
        if dim is not None and dim not in available:
            expected = ", ".join(repr(name) for name in available)
            raise ValueError(
                f"{axis_name}={dim!r} is not a wavefield grid dimension; "
                f"expected one of {expected}"
            )

    if x is None and y is None:
        y, x = native_y, native_x
    elif x is None:
        x = next(dim for dim in available if dim != y)
    elif y is None:
        y = next(dim for dim in available if dim != x)

    assert x is not None and y is not None
    if x == y:
        raise ValueError("x and y must select different wavefield grid dimensions")
    return y, x, (y, x) == (native_x, native_y)


def _receiver_grid_display_shape(
    trace: xr.DataArray,
    *,
    caller: str = "trace",
) -> tuple[int, int]:
    """Return display shape for a grid-backed wavefield array."""

    require_dims(trace, "receiver")
    payload = _wavefield_grid_payload(trace)
    if payload is not None:
        dims = _wavefield_grid_display_dims(payload, caller=caller)
        if dims is None:
            raise ValueError(f"{caller} requires a 2D wavefield grid")
        y_dim, x_dim = dims
        shape = (
            _coord_payload_values(payload, y_dim).size,
            _coord_payload_values(payload, x_dim).size,
        )
        full_shape = tuple(
            _coord_payload_values(payload, dim).size for dim in payload["dims"]
        )
        if int(np.prod(full_shape)) != trace.sizes["receiver"]:
            raise ValueError(
                f"{caller} receiver grid does not match receiver count "
                f"({full_shape} vs {trace.sizes['receiver']})"
            )
        return shape

    grid = receiver_grid(trace)
    if grid is None or len(grid.n) < 2:
        raise ValueError(f"{caller} requires wavefield grid metadata")
    grid_shape = tuple(int(n) for n in grid.n)
    if int(np.prod(grid_shape[:2])) != trace.sizes["receiver"]:
        raise ValueError(
            f"{caller} receiver grid does not match receiver count "
            f"({grid_shape[:2]} vs {trace.sizes['receiver']})"
        )
    return grid_shape[1], grid_shape[0]


def _wavefield_grid_display_dims(
    payload: Mapping[str, Any],
    *,
    caller: str | None = None,
) -> list[str] | None:
    dims = list(payload["dims"])
    if len(dims) == 2:
        return dims
    sizes = {dim: _coord_payload_values(payload, dim).size for dim in dims}
    display_dims = [dim for dim in dims if sizes[dim] > 1]
    if len(display_dims) == 2:
        return display_dims
    if caller is not None:
        raise ValueError(f"{caller} requires a 2D wavefield grid")
    return None
