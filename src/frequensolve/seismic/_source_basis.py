"""Small, ordered source fingerprints for recorded transient observations."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from frequensolve.seismic.sources import _source_coordinate_matrix
from frequensolve.units import ureg
from frequensolve.util.input_hashing import file_identity


def _rows(digest: Any, data: Any, *, pairs: bool = False, scale: Any = None) -> None:
    """Hash numeric rows independent of HDF5 layout, byte order and chunking."""
    shape = tuple(data.shape)
    if pairs and data.dtype.kind != "c":
        if not shape or shape[-1] != 2:
            raise ValueError("Expected real and imaginary coefficient pairs")
        shape = shape[:-1]
    digest.update(str(shape).encode())
    step = max(1, (4 << 20) // (16 * max(1, math.prod(shape[1:]))))
    for start in range(0, shape[0], step):
        block = data[start : start + step]
        if pairs and block.dtype.kind == "c":
            block = np.ascontiguousarray(block, dtype="<c16").view("<f8")
        if scale is not None:
            block = np.asarray(block, dtype=float) * scale
        digest.update(np.ascontiguousarray(block, dtype="<f8"))


def _scale(units: Any) -> Any:
    if units is None:
        return None
    if isinstance(units, (tuple, list, np.ndarray)):
        return [_scale(unit) for unit in units]
    if isinstance(units, bytes):
        units = units.decode()
    return ureg.Quantity(1.0, units).to_base_units().magnitude


def _shots(geometry: Any) -> str:
    """Keep source IDs and positions in shot order, independently of the wavelet."""
    digest = hashlib.sha256()
    if geometry is None:
        return "none"
    if geometry.source_file is not None:
        with Path(geometry.source_file).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    if geometry.file is not None:
        with h5py.File(geometry.file, "r") as h5:
            data = h5[geometry.dataset]
            units = geometry.units or data.attrs.get("units")
            system = geometry.system or data.attrs.get("system")
            _rows(digest, data, scale=_scale(units))
    else:
        if geometry.is_bulk:
            data, units, system = (
                geometry.coordinates(),
                geometry.units,
                geometry.system,
            )
        else:
            data, units, system = _source_coordinate_matrix(
                geometry.coordinate_values()
            )
        _rows(digest, data, scale=_scale(units))
    system = system or "global"
    digest.update(system if isinstance(system, bytes) else system.encode())
    for index, name in enumerate(geometry.point_names(), 1):
        # The geometry exporter omits default names on disk.
        if name != f"source_{index:06d}":
            digest.update(f"\0{index}:{name}".encode())
    return digest.hexdigest()


def _encoding(encoding: Any) -> str:
    """Compare the operator, ignoring filenames and encoded field labels."""
    if encoding is None:
        return "physical"
    digest = hashlib.sha256()
    digest.update(bytes([encoding.conjugate_coefficients]))
    if encoding.file is not None:
        with h5py.File(encoding.file, "r") as h5:
            _rows(digest, h5[encoding.dataset], pairs=True)
            if encoding.frequencies_dataset is not None:
                _rows(digest, h5[encoding.frequencies_dataset])
    elif encoding.weights is not None:
        _rows(digest, encoding.weights, pairs=True)
        if encoding.frequencies is not None:
            _rows(digest, encoding.frequencies)
    elif encoding.encoding_type == "Named":
        for field in encoding.fields:
            terms = field.to_named_fs()["terms"]
            digest.update(
                json.dumps(
                    sorted(terms, key=lambda t: t["source"]), sort_keys=True
                ).encode()
            )
    else:
        payload = encoding.to_fs()
        payload.pop("name", None)
        digest.update(json.dumps(payload, sort_keys=True).encode())
    filters = encoding.filters
    if filters is not None:
        digest.update(str((filters.dt, filters.shape)).encode())
        if filters.file is not None:
            with h5py.File(filters.file, "r") as h5:
                _rows(digest, h5[filters.dataset])
        else:
            _rows(digest, filters.taps.reshape((-1, *filters.shape[-2:])))
    return digest.hexdigest()


def _external_basis(key: str, value: Any) -> tuple[Any, ...] | None:
    """Select external data and the parameters that determine its interpretation."""
    if value is None:
        return None
    if key == "shots":
        path = value.source_file or value.file
        if path is not None:
            return (path, value.dataset, str(value.units), str(value.system))
    elif value.file is not None:
        filters = value.filters
        extra = None
        if filters is not None:
            taps = None
            if filters.file is None:
                digest = hashlib.sha256()
                _rows(digest, filters.taps)
                taps = digest.hexdigest()
            extra = (filters.dt, filters.shape, filters.dataset, taps)
        return (
            value.file,
            value.dataset,
            value.frequencies_dataset,
            value.conjugate_coefficients,
            extra,
        )
    elif value.filters is not None and value.filters.file is not None:
        weights = copy.copy(value)
        weights.filters = None
        return (
            value.filters.file,
            value.filters.dataset,
            value.filters.dt,
            value.filters.shape,
            _encoding(weights),
        )
    return None


def source_basis(
    acquisition: Any,
    *,
    external_only: bool = False,
    fixed_inputs: dict[str, tuple[Any, ...] | None] | None = None,
) -> dict[str, str | None]:
    """Return comparable digests, leaving unavailable inputs unknown.

    A fixed acquisition can retain the dataset selectors and inline part of
    a mixed operator across evaluations. File versions are always refreshed.
    """
    specs = {} if fixed_inputs is None else fixed_inputs
    result: dict[str, str | None] = {}
    for key, compute, value in (
        ("shots", _shots, acquisition.source_geometry),
        ("encoding", _encoding, acquisition.source_encoding),
    ):
        try:
            if key not in specs:
                specs[key] = _external_basis(key, value)
            external = specs[key]
            if external is not None:
                path, *params = external
                filters = getattr(value, "filters", None)
                companion = (
                    filters.file
                    if filters is not None and value.file is not None
                    else None
                )
                result[key] = file_identity(
                    Path(path),
                    lambda _: compute(value),
                    scope=repr((key, params)),
                    companion=Path(companion) if companion is not None else None,
                )
            elif not external_only:
                result[key] = compute(value)
        except (OSError, LookupError, ValueError, TypeError):
            result[key] = None
    return result
