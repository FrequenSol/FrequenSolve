"""Trace array helpers.

Trace reads now return plain :class:`xarray.DataArray` objects.  This module is
kept for SEGY export helpers and a light compatibility type alias.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from xarray import DataArray, register_dataarray_accessor

from frequensolve._optional import optional_dependency_error
from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.receivers import ReceiverGroup, coordinate_array_metadata
from frequensolve.seismic.sources import EncodedSource, PointSource, SourceGroup
from frequensolve.units import unit_expression

TraceRecord = DataArray

__all__ = [
    "array_to_segy",
]


def _required_trace_attribute(trace: DataArray, name: str) -> Any:
    try:
        return trace.attrs[name]
    except KeyError:
        raise ValueError(
            "Trace is missing required FrequenSolve metadata attribute "
            f"{name!r}; reconstructing acquisition geometry for SEG-Y export "
            "requires the original trace metadata. Xarray arithmetic can drop "
            "DataArray attributes. Save `trace_attrs = dict(trace.attrs)` before "
            "the operation and restore them with "
            "`result.attrs.update(trace_attrs)` before calling "
            "`result.fs.to_segy(...)`."
        ) from None


def _acquisition(trace: DataArray) -> Acquisition:
    with open(_required_trace_attribute(trace, "simulation"), "r") as f:
        sim = json.load(f)
    return Acquisition.from_fs(sim["Acquisition"])


def _source_index(trace: DataArray) -> int:
    return int(trace.attrs.get("source_id", trace.attrs.get("source_group", 1)))


def _source_field(trace: DataArray) -> PointSource | EncodedSource:
    return _acquisition(trace).source_field(_source_index(trace))


def _source_group(trace: DataArray) -> SourceGroup:
    return _acquisition(trace).source(_source_index(trace))


def _source_coordinates(
    trace: DataArray,
    *,
    preserve_metadata: bool = False,
) -> Any:
    coordinates = _acquisition(trace).source_coords(
        _source_index(trace),
        preserve_metadata=preserve_metadata,
    )
    if preserve_metadata:
        return coordinates
    return np.asarray(coordinates, dtype=float)


def _receiver_group(trace: DataArray) -> ReceiverGroup:
    with open(_required_trace_attribute(trace, "simulation"), "r") as f:
        sim = json.load(f)

    group_name = _required_trace_attribute(trace, "receiver_group")
    for receiver_group in sim["Acquisition"]["receiver_groups"]:
        if receiver_group["name"] == group_name:
            break
    else:
        raise ValueError(f"Receiver group {group_name} not found in simulation.")

    coordinates = receiver_group.get("coordinates")
    if isinstance(coordinates, dict) and coordinates.get("_type") == "CoordsFromFile":
        file = Path(coordinates["file"])
        if not file.is_absolute():
            receiver_group["coordinates"]["file"] = str(
                Path(_required_trace_attribute(trace, "project_path")) / file
            )
    return ReceiverGroup.from_fs(receiver_group)


def _segy_output_unit(units_out: str, ureg: Any) -> tuple[int, Any]:
    units_out = units_out.lower()
    if units_out not in {"m", "ft"}:
        raise ValueError("units_out must be 'm' or 'ft'")
    if units_out == "m":
        return 1, ureg.meter
    return 2, ureg.foot


def _trace_coordinate_units(units: Any) -> Any:
    """Return the one length unit of trace coordinates.

    Trace stores hold Cartesian coordinates in one length unit; per-component
    units are accepted only when they all agree.

    Raises:
        ValueError: The components have different units.
    """

    if isinstance(units, (list, tuple)):
        distinct = {unit_expression(unit) for unit in units if unit is not None}
        if len(distinct) > 1 or (distinct and None in units):
            raise ValueError(
                "Trace coordinates must be Cartesian lengths in one unit; got "
                f"per-component units {list(units)}"
            )
        return distinct.pop() if distinct else None
    return units


def _coordinate_scale(
    units: Any,
    default_units: Optional[str],
    output_unit: Any,
    ureg: Any,
) -> float:
    units = _trace_coordinate_units(units)
    if units is None and default_units is None:
        from frequensolve.units import default_units as _default_units

        default_units = _default_units("length")
    input_units = unit_expression(units) if units is not None else default_units
    return float(ureg(input_units).to(output_unit).magnitude)


def _coordinates_in_output_units(
    values: Any,
    *,
    units: Any = None,
    default_units: Optional[str],
    output_unit: Any,
    ureg: Any,
) -> np.ndarray:
    scale = _coordinate_scale(units, default_units, output_unit, ureg)
    return np.asarray(values, dtype=float) * scale


def _source_coordinates_in_output_units(
    coordinates: Any,
    *,
    default_units: Optional[str],
    output_unit: Any,
    ureg: Any,
) -> np.ndarray:
    values, units, _ = coordinate_array_metadata(coordinates)
    values = _coordinates_in_output_units(
        values,
        units=units,
        default_units=default_units,
        output_unit=output_unit,
        ureg=ureg,
    )
    if values.ndim == 0:
        raise ValueError("source coordinates must contain at least one coordinate")
    if values.ndim == 1:
        return values
    if values.ndim == 2 and len(values) == 1:
        return values[0]
    raise ValueError("source reference coordinates must be a single vector")


def _segy_coordinate_scalar(values: np.ndarray) -> tuple[int, float]:
    """Return the SEG-Y coordinate scalar and the factor applied before rounding.

    The coarsest of 1, 0.1, 0.01 and 0.001 units that represents every value
    is chosen; negative scalars divide, as the SEG-Y standard defines.
    """

    values = np.asarray(values, dtype=float)
    for scalar, factor in ((1, 1.0), (-10, 10.0), (-100, 100.0)):
        scaled = values * factor
        if np.allclose(scaled, np.round(scaled), rtol=0.0, atol=1e-6):
            return scalar, factor
    return -1000, 1000.0


def _gather_receiver_coordinates(
    td: DataArray,
    accessor: "TraceAccessor",
    *,
    units_in: Optional[str],
    output_unit: Any,
    ureg: Any,
) -> np.ndarray:
    """Return ``(n_receiver, n_axis)`` receiver positions in output units."""

    names = [name for name in ("x", "y", "z") if name in td.coords]
    if names and all(td.coords[name].dims == ("receiver",) for name in names):
        units = {td.coords[name].attrs.get("units") for name in names}
        if len(units) == 1:
            return _coordinates_in_output_units(
                np.column_stack([td.coords[name].values for name in names]),
                units=units.pop(),
                default_units=units_in,
                output_unit=output_unit,
                ureg=ureg,
            )
    receiver_group = accessor.receiver_group
    coordinates = _coordinates_in_output_units(
        receiver_group.coordinates.get(None),
        units=getattr(receiver_group.coordinates, "units", None),
        default_units=units_in,
        output_unit=output_unit,
        ureg=ureg,
    )
    ids = np.asarray(td.coords["receiver"].values)
    if (
        np.issubdtype(ids.dtype, np.integer)
        and len(coordinates) >= td.sizes["receiver"]
    ):
        if ids.min() >= 1 and ids.max() <= len(coordinates):
            return coordinates[ids - 1]
    if len(coordinates) != td.sizes["receiver"]:
        raise ValueError(
            "SEG-Y export cannot match the gather's receivers to the receiver "
            f"group coordinates ({td.sizes['receiver']} receivers, "
            f"{len(coordinates)} coordinates)"
        )
    return coordinates


@register_dataarray_accessor("fs")
class TraceAccessor:
    """FrequenSolve helpers for trace ``DataArray`` objects.

    Args:
        trace: Trace data array being accessed through ``trace.fs``.
    """

    def __init__(self, trace: DataArray):
        self._trace = trace

    @property
    def source_group(self) -> SourceGroup:
        """Return source-group metadata reconstructed from trace attributes."""

        return _source_group(self._trace)

    @property
    def source_field(self) -> PointSource | EncodedSource:
        """Return current source-field metadata reconstructed from the trace."""

        return _source_field(self._trace)

    @property
    def source_coordinates(self) -> Any:
        """Return source-field reference coordinates for this trace.

        Returns:
            A Pint quantity in the authored coordinate units, or in the default
            length (metres unless set otherwise) when the trace records none.
            ``.magnitude`` gives the plain array.
        """

        from frequensolve.units import default_units, ureg

        values, units, _ = coordinate_array_metadata(
            _source_coordinates(self._trace, preserve_metadata=True)
        )
        units = _trace_coordinate_units(units)
        return ureg.Quantity(values, str(units) if units else default_units("length"))

    @property
    def receiver_group(self) -> ReceiverGroup:
        """Return receiver-group metadata reconstructed from trace attributes."""

        return _receiver_group(self._trace)

    def to_trace_store(self, file: str | Path, **kwargs: Any) -> Path:
        """Write this time or frequency gather as a Sauce observed-data store."""
        from frequensolve.seismic.trace_conversion import convert_traces

        return convert_traces(self._trace, file, **kwargs)

    def to_segy(
        self,
        file: str | Path,
        units_in: Optional[str] = None,
        units_out: str = "m",
        **kwargs: Any,
    ) -> Path:
        """Write a time-domain trace gather to a SEG-Y file.

        One SEG-Y trace is written per receiver of the gather, in gather order.
        ``FieldRecord`` is the gather's source id (one record per shot), and
        ``TraceNumber`` the receiver id within it. Receiver positions come from
        the gather's ``x``/``y``/``z`` coordinates when it carries them (so a
        receiver subset or DAS gauge centres export as read), otherwise from
        the receiver-group definition. Coordinates are rounded to the
        coarsest of 1, 0.1, 0.01 or 0.001 output units that holds them,
        recorded by ``SourceGroupScalar`` and ``ElevationScalar``. Depths are
        written positive down to ``SourceDepth`` and
        ``ReceiverGroupElevation``. The SEG-Y time scalar preserves fractional
        and long delays when representable. Sample intervals use whole microseconds.

        Args:
            file: Destination SEG-Y file path.
            units_in: Assumed input coordinate units when trace metadata does
                not provide units; the default length (metres) when omitted.
            units_out: Output coordinate units, either ``"m"`` or ``"ft"``.
            **kwargs: Optional export controls: ``T_max``, ``preview`` and
                ``field_record`` (overrides the source id).

        Returns:
            Path to the written SEG-Y file.
        """

        import pint

        trace = self._trace

        t_max = kwargs.get("T_max", None)
        preview = kwargs.get("preview", False)
        td = trace.sel(time=slice(None, t_max)) if t_max is not None else trace
        td = td.transpose("time", "receiver")

        ureg: pint.UnitRegistry = pint.UnitRegistry()
        coordinate_units, output_unit = _segy_output_unit(units_out, ureg)
        receiver_coords = _gather_receiver_coordinates(
            td, self, units_in=units_in, output_unit=output_unit, ureg=ureg
        )
        source_coords = _source_coordinates_in_output_units(
            _source_coordinates(trace, preserve_metadata=True),
            default_units=units_in,
            output_unit=output_unit,
            ureg=ureg,
        )
        n_traces = td.sizes["receiver"]
        receiver_ids = np.asarray(td.coords["receiver"].values)
        if not np.issubdtype(receiver_ids.dtype, np.integer):
            receiver_ids = np.arange(1, n_traces + 1)
        field_record = int(kwargs.get("field_record", _source_index(trace)))

        return _write_segy_traces(
            file,
            td,
            np.broadcast_to(source_coords, (n_traces, len(source_coords))),
            receiver_coords,
            np.full(n_traces, field_record),
            receiver_ids,
            coordinate_units,
            preview=preview,
        )


def _write_segy_traces(
    file: str | Path,
    td: DataArray,
    source_coords: np.ndarray,
    receiver_coords: np.ndarray,
    field_records: np.ndarray,
    channels: np.ndarray,
    coordinate_units: int,
    *,
    preview: bool = False,
) -> Path:
    """Write a time-by-trace array with one row of geometry per trace."""
    import datetime
    import warnings

    try:
        import segyio
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "SEG-Y trace export",
            extra="seismic-io",
            dependencies=("segyio",),
            error=exc,
        ) from exc

    from frequensolve.seismic.trace_conversion import _axis, _segy_delay

    n_samples, n_traces = td.shape
    if n_samples < 2 or n_traces == 0:
        raise ValueError("SEG-Y needs at least one trace with two or more samples")
    time_samples = _axis(td.coords["time"], "time")
    t0 = float(time_samples[0])
    dt = float(np.mean(np.diff(time_samples)))
    if not np.allclose(np.diff(time_samples), dt, rtol=1e-6, atol=0.0):
        raise ValueError("SEG-Y export requires uniformly sampled time")
    sample_interval = int(round(dt * 1e6))
    if not 1 <= sample_interval <= 65535:
        raise ValueError("SEG-Y sample interval must fit 1 to 65535 microseconds")

    delay_ms, delay_scalar = _segy_delay(t0)
    if abs(sample_interval - dt * 1e6) > 1e-6 * max(1.0, dt * 1e6):
        warnings.warn(
            f"SEG-Y stores whole microseconds; the {dt:g} s sample interval "
            f"is written as {sample_interval} us.",
            RuntimeWarning,
            stacklevel=2,
        )

    positions = np.concatenate(
        [np.asarray(source_coords, dtype=float).ravel(), receiver_coords.ravel()]
    )
    scalar, factor = _segy_coordinate_scalar(positions)

    def scaled(value: float) -> int:
        return int(round(float(value) * factor))

    three_d = receiver_coords.shape[1] == 3
    now = datetime.datetime.now()
    spec = segyio.spec()
    spec.format = 5
    spec.samples = time_samples * 1e3
    spec.sample_rate = sample_interval
    spec.tracecount = n_traces

    file = Path(file)
    with segyio.create(str(file), spec) as f:
        f.bin[segyio.BinField.MeasurementSystem] = coordinate_units
        f.bin[segyio.BinField.Interval] = sample_interval

        for itrace in range(n_traces):
            source = source_coords[itrace]
            receiver = receiver_coords[itrace]
            f.header[itrace].update(
                {
                    segyio.TraceField.TRACE_SEQUENCE_LINE: itrace + 1,
                    segyio.TraceField.TRACE_SEQUENCE_FILE: itrace + 1,
                    segyio.TraceField.FieldRecord: int(field_records[itrace]),
                    segyio.TraceField.TraceNumber: int(channels[itrace]),
                    segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: sample_interval,
                    segyio.TraceField.CoordinateUnits: 1,
                    segyio.TraceField.SourceGroupScalar: scalar,
                    segyio.TraceField.ElevationScalar: scalar,
                    segyio.TraceField.DelayRecordingTime: delay_ms,
                    segyio.TraceField.ScalarTraceHeader: delay_scalar,
                    segyio.TraceField.SourceX: scaled(source[0]),
                    segyio.TraceField.SourceY: scaled(source[1]) if three_d else 0,
                    segyio.TraceField.SourceDepth: scaled(source[-1]),
                    segyio.TraceField.GroupX: scaled(receiver[0]),
                    segyio.TraceField.GroupY: (scaled(receiver[1]) if three_d else 0),
                    segyio.TraceField.ReceiverGroupElevation: scaled(receiver[-1]),
                    segyio.TraceField.YearDataRecorded: now.year,
                    segyio.TraceField.DayOfYear: now.timetuple().tm_yday,
                    segyio.TraceField.HourOfDay: now.hour,
                    segyio.TraceField.MinuteOfHour: now.minute,
                    segyio.TraceField.SecondOfMinute: now.second,
                }
            )
            f.trace[itrace] = np.asarray(td[:, itrace].values, dtype=np.float32)

    if preview:
        with segyio.open(str(file), mode="r", strict=False) as sgy:
            print(
                {
                    "file": file,
                    "size_kb": Path(file).stat().st_size / 1024,
                    "tracecount": sgy.tracecount,
                    "samples": sgy.samples,
                    "sample_interval_us": sgy.bin[segyio.BinField.Interval],
                }
            )
    return file


def array_to_segy(
    samples: np.ndarray,
    data: np.ndarray,
    fname: str,
    units_in: Optional[str] = None,
    units_out: str = "m",
    **kwargs: Any,
) -> None:
    """Write a single time-domain array to a minimal SEG-Y file.

    Args:
        samples: Time sample values in seconds.
        data: Trace values with shape ``(n_samples, n_traces)`` or compatible
            one-dimensional input.
        fname: Destination SEG-Y file path.
        units_in: Assumed input coordinate units for metadata; the default
            length (metres) when omitted.
        units_out: Output coordinate units, either ``"m"`` or ``"ft"``.
        **kwargs: Optional SEG-Y header and preview controls.
    """

    import datetime

    import pint

    try:
        import segyio
    except ModuleNotFoundError as exc:
        raise optional_dependency_error(
            "SEG-Y trace export",
            extra="seismic-io",
            dependencies=("segyio",),
            error=exc,
        ) from exc

    ureg: pint.UnitRegistry = pint.UnitRegistry()
    if units_out not in {"m", "ft"}:
        raise ValueError("units_out must be 'm' or 'ft'")
    if units_in is None:
        from frequensolve.units import default_units

        units_in = default_units("length")
    iunit = ureg(units_in)

    if units_out.lower() == "m":
        coordinate_units = 1
    else:
        coordinate_units = 2
    iunit.to(ureg.meter if coordinate_units == 1 else ureg.foot)

    n_samples = samples.shape[0]
    sample_interval = int((samples[1] - samples[0]) * 1e3)
    now = datetime.datetime.now()

    spec = segyio.spec()
    spec.sorting = 1
    spec.format = 5
    spec.samples = samples
    spec.ilines = [0]
    spec.xlines = [0]

    with segyio.create(fname, spec) as f:
        f.bin[segyio.BinField.Interval] = sample_interval
        f.bin[segyio.BinField.Samples] = n_samples
        f.bin[segyio.BinField.MeasurementSystem] = coordinate_units
        f.header[0].update(
            {
                segyio.TraceField.TRACE_SEQUENCE_LINE: 1,
                segyio.TraceField.TRACE_SEQUENCE_FILE: 1,
                segyio.TraceField.FieldRecord: 0,
                segyio.TraceField.TraceNumber: 0,
                segyio.TraceField.CoordinateUnits: 1,
                segyio.TraceField.SourceX: 0,
                segyio.TraceField.SourceY: 0,
                segyio.TraceField.SourceDepth: 0,
                segyio.TraceField.GroupX: 0,
                segyio.TraceField.GroupY: 0,
                segyio.TraceField.ReceiverGroupElevation: 0,
                segyio.TraceField.YearDataRecorded: now.year,
                segyio.TraceField.DayOfYear: now.timetuple().tm_yday,
                segyio.TraceField.HourOfDay: now.hour,
                segyio.TraceField.MinuteOfHour: now.minute,
                segyio.TraceField.SecondOfMinute: now.second,
            }
        )
        f.trace[0] = np.single(data.copy())
