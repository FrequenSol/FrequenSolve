"""Read observed trace stores into a :class:`DataSpace` block, as Sauce does.

A ``fs_seismic_trace_store_v1`` store (``fs.convert_traces``) lists traces by
``(source_id, receiver_id, component)``: the one-based encoded source (RHS),
the receiver within its group and the group's output component number.
Frequency rows are matched on ``(frequency, laplace)`` with zero time power;
otherwise time samples are transformed by Sauce's raw Fourier-Laplace sum
``sum_k d(t_k) exp(-2 pi i (f + i laplace) t_k)``, ``t_k = t0 + k dt``.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Optional

import h5py
import numpy as np

if TYPE_CHECKING:
    from .data import DataSpace, TraceStoreRef, _DataSegment

_STORE_SCHEMA = "fs_seismic_trace_store_v1"


def _strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in np.asarray(values).reshape(-1)
    ]


def is_trace_store(h5: h5py.File) -> bool:
    """Whether an open HDF5 file is a sparse ``convert_traces`` store."""

    schema = h5.get("survey/schema_version")
    return isinstance(schema, h5py.Dataset) and _STORE_SCHEMA in _strings(schema[()])


def _frequency_row(h5: h5py.File, frequency: complex) -> Optional[int]:
    group = h5.get("data/frequency")
    if not isinstance(group, h5py.Group) or "value" not in group:
        return None
    count = group["value"].shape[1]
    axis = np.asarray(group["frequency"][()], dtype=float).reshape(-1)
    laplace = (
        np.asarray(group["laplace"][()], dtype=float).reshape(-1)
        if "laplace" in group
        else np.zeros(count)
    )
    power = (
        np.asarray(group["time_power"][()], dtype=int).reshape(-1)
        if "time_power" in group
        else np.zeros(count, dtype=int)
    )
    error = np.maximum(np.abs(axis - frequency.real), np.abs(laplace - frequency.imag))
    error[power != 0] = np.inf
    scale = max(1.0, abs(frequency.real), abs(frequency.imag))
    best = int(np.argmin(error)) if error.size else -1
    return best if best >= 0 and error[best] <= 1.0e-8 * scale else None


def _time_values(h5: h5py.File, rows: np.ndarray, frequency: complex) -> np.ndarray:
    values = h5["data/time/value"]
    dt = float(np.asarray(h5["data/time/dt"][()]).reshape(-1)[0])
    t0 = float(np.asarray(h5["data/time/t0"][()]).reshape(-1)[0])
    if frequency.imag > 0.0:
        raise ValueError(
            f"trace stores need a non-positive Laplace frequency; got {frequency}"
        )
    if frequency.real > 0.5 / dt * (1.0 + 1.0e-8):
        raise ValueError(
            f"frequency {frequency.real} Hz exceeds the store's Nyquist {0.5 / dt} Hz"
        )
    times = t0 + dt * np.arange(values.shape[1])
    kernel = np.exp(-2j * np.pi * frequency * times)
    order = np.argsort(rows)
    samples = np.asarray(values[np.sort(rows), :], dtype=np.float64)
    result = np.empty(rows.size, dtype=complex)
    result[order] = samples @ kernel
    return result


def _reciprocal_values(h5, rows, frequencies):
    """Return D(conj(f)) for the reciprocal experiment using the original time record.

    A causal pair at f = nu - i a contributes exp(-2 pi a t) at travel
    time t. The conjugate of this transform supplies exp(+2 pi a t)
    on the data. A cached ordinary Fourier-Laplace vector has the wrong sign.
    """
    values = h5.get("data/time/value")
    if not isinstance(values, h5py.Dataset):
        raise ValueError("Damped tomography requires the original time samples")
    dt = float(np.asarray(h5["data/time/dt"][()]).reshape(-1)[0])
    t0 = float(np.asarray(h5["data/time/t0"][()]).reshape(-1)[0])
    if np.max(frequencies.real) > 0.5 / dt * (1.0 + 1.0e-8):
        raise ValueError(
            "Tomography frequency exceeds the time store's Nyquist frequency"
        )
    times = t0 + dt * np.arange(values.shape[1])
    with np.errstate(over="raise", invalid="raise"):
        try:
            kernel = np.exp(-2j * np.pi * times[:, None] * frequencies.conj())
        except FloatingPointError as exc:
            raise ValueError(
                "Laplace compensation overflows for this record length"
            ) from exc
    order = np.argsort(rows)
    result = np.empty((len(frequencies), len(rows)), complex)
    # Read each trace once in bounded groups, irrespective of the stack size.
    width = max(1, (32 * 1024**2) // (16 * len(times)))
    for first in range(0, len(rows), width):
        take = order[first : first + width]
        samples = np.asarray(values[rows[take], :], dtype=np.float64)
        result[:, take] = (samples @ kernel).T
    return result


def read_store_segment(
    ref: "TraceStoreRef",
    space: "DataSpace",
    segment: "_DataSegment",
    *,
    reciprocal: bool = False,
) -> np.ndarray:
    """Return ``segment``'s ``(frequency, source, component, receiver)`` block."""

    if ref.source_basis == "source_geometry":
        raise NotImplementedError(
            "observed_vector reads source-encoded stores only; Sauce encodes "
            "source_geometry stores during misfit reads"
        )
    missing = ref.missing or "error"
    frequencies = np.asarray(space.frequencies, dtype=complex)
    n_src, n_comp, n_rcv = segment.shape
    block = np.zeros((frequencies.size, n_src, n_comp, n_rcv), dtype=space.dtype)
    with h5py.File(ref.file, "r") as h5:
        if not is_trace_store(h5):
            raise ValueError(f"{ref.file} is not a {_STORE_SCHEMA} trace store")
        table = h5["survey/traces"]
        source = np.asarray(table["source_id"][()], dtype=np.int64)
        receiver = np.asarray(table["receiver_id"][()], dtype=np.int64)
        component = np.asarray(table["component"][()], dtype=np.int64)
        if "active" in table:
            active = np.asarray(table["active"][()]) != 0
            source, receiver = source[active], receiver[active]
            component = component[active]
            trace_rows = np.flatnonzero(active)
        else:
            trace_rows = np.arange(source.size)
        wanted = (
            (source >= 1)
            & (source <= n_src)
            & (receiver >= 1)
            & (receiver <= n_rcv)
            & (component >= 1)
            & (component <= n_comp)
        )
        rows = trace_rows[wanted]
        isrc, ircv = source[wanted] - 1, receiver[wanted] - 1
        icomp = component[wanted] - 1
        found = np.zeros((n_src, n_comp, n_rcv), dtype=bool)
        found[isrc, icomp, ircv] = True
        if not found.all():
            message = (
                f"trace store {ref.file} lacks {int((~found).sum())} of "
                f"{found.size} traces of receiver group {segment.group!r}"
            )
            if missing == "error":
                raise ValueError(message + "; set missing='zero' to zero-fill")
            if missing in {"warn", "warning"}:
                warnings.warn(message, stacklevel=3)
        if rows.size == 0:
            return block.reshape(-1)
        if reciprocal:
            block[:, isrc, icomp, ircv] = _reciprocal_values(h5, rows, frequencies)
            return block.reshape(-1)
        has_time = isinstance(h5.get("data/time/value"), h5py.Dataset)
        for index, frequency in enumerate(frequencies):
            row = _frequency_row(h5, frequency)
            if row is not None:
                order = np.argsort(rows)
                packed = np.asarray(
                    h5["data/frequency/value"][np.sort(rows), row, :], dtype=float
                )
                values = np.empty(rows.size, dtype=complex)
                values[order] = packed[:, 0] + 1j * packed[:, 1]
            elif has_time:
                values = _time_values(h5, rows, frequency)
            else:
                raise ValueError(
                    f"trace store {ref.file} has no data at frequency {frequency}"
                )
            block[index, isrc, icomp, ircv] = values
    return block.reshape(-1)


def observed_vector_values(space: "DataSpace", groups: list) -> np.ndarray:
    """Pack resolved :class:`ObservedGroup` references into ``space`` order.

    Sparse trace stores are read here; packed FrequenSolve trace roots (a path
    stem, or a :class:`TraceStoreRef` naming a receiver-group dataset) are
    opened as a :class:`~frequensolve.seismic.traces.TraceDataset`. A group
    without observed data contributes zeros.
    """

    from pathlib import Path

    from frequensolve.seismic.traces import TraceDataset

    from .data import TraceStoreRef

    by_name = {group.name: group.observed for group in groups}
    chunks = []
    for segment in space.segments:
        ref = by_name.get(segment.group)
        if ref is None:
            n = len(space.frequencies) * int(np.prod(segment.shape))
            chunks.append(np.zeros(n, dtype=space.dtype))
            continue
        file = Path(ref.file if isinstance(ref, TraceStoreRef) else ref)
        sparse = False
        if file.is_file():
            with h5py.File(file, "r") as h5:
                sparse = is_trace_store(h5)
        if sparse:
            assert isinstance(ref, TraceStoreRef)
            chunks.append(read_store_segment(ref, space, segment))
            continue
        if file.is_dir():
            file = file / "traces.h5"
        group = segment.group
        if isinstance(ref, TraceStoreRef) and ref.dataset is not None:
            group = ref.dataset
            if group != segment.group:
                raise NotImplementedError(
                    f"observed_vector reads the base dataset {segment.group!r} of a "
                    f"packed trace root, not {ref.dataset!r}"
                )
        traces = TraceDataset.open(file)
        try:
            chunks.append(
                space._segment_from_trace_dataset(traces, segment, group).reshape(-1)
            )
        finally:
            traces.close()
    return np.concatenate(chunks).astype(space.dtype, copy=False)
