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


_TRANSFORM_BYTES = 32 * 1024**2


def _frequency_rows(h5: h5py.File, frequencies: np.ndarray) -> list[Optional[int]]:
    """Resolve the frequency cache once, including damping and zero time power."""
    group = h5.get("data/frequency")
    if not isinstance(group, h5py.Group) or "value" not in group:
        return [None] * len(frequencies)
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
    valid = np.flatnonzero(power == 0)
    order = valid[np.argsort(axis[valid], kind="stable")]
    sorted_axis = axis[order]
    result: list[Optional[int]] = []
    for frequency in frequencies:
        tol = 1.0e-8 * max(1.0, abs(frequency.real), abs(frequency.imag))
        lo = np.searchsorted(sorted_axis, frequency.real - tol)
        hi = np.searchsorted(sorted_axis, frequency.real + tol, side="right")
        candidates = order[lo:hi]
        error = np.maximum(
            np.abs(axis[candidates] - frequency.real),
            np.abs(laplace[candidates] - frequency.imag),
        )
        best = int(np.argmin(error)) if error.size else -1
        result.append(
            int(candidates[best]) if best >= 0 and error[best] <= tol else None
        )
    return result


def _row_selection(rows: np.ndarray) -> slice | np.ndarray:
    """Encode increasing active rows as one hyperslab when evenly spaced."""
    start, stop = int(rows[0]), int(rows[-1]) + 1
    if stop - start == rows.size:
        return slice(start, stop)
    stride = int(rows[1] - rows[0])
    if (stop - start - 1) == stride * (rows.size - 1) and np.all(
        np.diff(rows) == stride
    ):
        return slice(start, stop, stride)
    return rows


def _read_rows(
    dataset: h5py.Dataset,
    selection: slice | np.ndarray,
    frequency: Optional[int] = None,
) -> np.ndarray:
    """Bound irregular HDF5 point lists and avoid scanning large gaps."""
    trailing = (slice(None),) if frequency is None else (frequency, slice(None))
    if isinstance(selection, slice) or selection.size <= 256:
        return dataset[(selection, *trailing)]
    # Long fancy selections have quadratic setup cost in h5py. Dense
    # neighborhoods are cheaper as a small slab with an in-memory gather.
    width = dataset.shape[-1]
    out = np.empty((len(selection), width), dtype=dataset.dtype)
    for first in range(0, len(selection), 256):
        rows = selection[first : first + 256]
        start, stop = int(rows[0]), int(rows[-1]) + 1
        span = stop - start
        if (
            span <= 2 * len(rows)
            and span * width * dataset.dtype.itemsize <= 4 * 1024**2
        ):
            batch = dataset[(slice(start, stop), *trailing)][rows - start]
        else:
            batch = dataset[(_row_selection(rows), *trailing)]
        out[first : first + len(rows)] = batch
    return out


def _transform_rows(
    h5: h5py.File,
    rows: np.ndarray,
    frequencies: np.ndarray,
    bins: np.ndarray,
    target: np.ndarray,
    indices: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Read each selected time trace once and scatter tiles into data-space order."""
    from frequensolve.seismic.trace_conversion import _FrequencyTransform

    values = h5["data/time/value"]
    dt = float(np.asarray(h5["data/time/dt"][()]).reshape(-1)[0])
    t0 = float(np.asarray(h5["data/time/t0"][()]).reshape(-1)[0])
    if np.any(frequencies.imag > 0.0):
        raise ValueError("trace stores need a non-positive Laplace frequency")
    if frequencies.real.max() > 0.5 / dt * (1.0 + 1.0e-8):
        raise ValueError(
            f"frequency {frequencies.real.max()} Hz exceeds the store's Nyquist {0.5 / dt} Hz"
        )
    nt = values.shape[1]
    plan = _FrequencyTransform(
        nt, frequencies, dt, t0, _TRANSFORM_BYTES // 2, exact_bins=True
    )
    # Leave space for double samples, FFT work and the complex product tile.
    width = min(len(bins), plan.width)
    batch = max(1, _TRANSFORM_BYTES // (32 * nt + 64 * width))
    sources, components, receivers = indices
    for start in range(0, len(rows), batch):
        slab = slice(start, start + batch)
        samples = np.asarray(
            _read_rows(values, _row_selection(rows[slab])), dtype=np.float64
        )
        for first, last, transformed in plan.blocks(samples):
            target[
                bins[first:last, None], sources[slab], components[slab], receivers[slab]
            ] = transformed.T


def _resolve_components(
    h5: h5py.File, component: np.ndarray, labels: tuple[str, ...]
) -> np.ndarray:
    """Prefer an unambiguous output name, retaining legacy numeric channels."""
    catalog = h5.get("survey/components")
    if catalog is None or "component" not in catalog or "component_name" not in catalog:
        return component
    ids = catalog["component"][()].reshape(-1)
    names = _strings(catalog["component_name"][()])
    # Select from the original IDs throughout, including for a two-way swap.
    resolved = component
    for number, name in zip(ids, names):
        name = name.rstrip()
        if not name or labels.count(name) != 1:
            continue
        index = labels.index(name) + 1
        if index == number:
            continue
        rows = component == number
        if np.any(rows):
            if resolved is component:
                resolved = component.copy()
                warnings.warn(
                    "Matched channel names over conflicting numeric IDs in "
                    f"trace store {h5.filename}.",
                    stacklevel=3,
                )
            resolved[rows] = index
    return resolved


def read_store_segment(
    ref: "TraceStoreRef", space: "DataSpace", segment: "_DataSegment"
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
        component = _resolve_components(h5, component, segment.components)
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
        # Filtering preserves increasing record order, as required by h5py.
        uncached = []
        selection = _row_selection(rows)
        for index, row in enumerate(_frequency_rows(h5, frequencies)):
            if row is None:
                uncached.append(index)
                continue
            packed = np.asarray(
                _read_rows(h5["data/frequency/value"], selection, row), dtype=float
            )
            block[index, isrc, icomp, ircv] = packed[:, 0] + 1j * packed[:, 1]
        if uncached:
            if not isinstance(h5.get("data/time/value"), h5py.Dataset):
                raise ValueError(
                    f"trace store {ref.file} has no data at frequency {frequencies[uncached[0]]}"
                )
            bins = np.asarray(uncached)
            _transform_rows(
                h5, rows, frequencies[bins], bins, block, (isrc, icomp, ircv)
            )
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
