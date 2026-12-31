"""Derived spectral products for a second, fixed physical model."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import h5py
import numpy as np


def _index(handle: Any) -> dict[Any, Any]:
    index = handle["trace_index"]
    keys = dict(
        zip(
            index["dataset_number"][()],
            zip(index["frequency"][()], index["laplace"][()]),
        )
    )
    entries = {}
    for n, group, path in zip(
        index["datasets/dataset_number"][()],
        index["datasets/source_path"].asstr()[()],
        index["datasets/packed_path"].asstr()[()],
    ):
        key = (*keys[n], group)
        if key in entries:
            raise ValueError("Duplicate spectral measurement")
        entries[key] = path
    return entries


def _combine(target: Any, background: Any, sign: float) -> Any:
    # Trace values are already in physical units. The solver scales on the
    # two meshes may differ, so never subtract internal wavefield coefficients.
    def survey(h: Any) -> Any:
        table = {}

        def record(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                table[name] = obj[()]

        h["survey"].visititems(record)
        return table

    a, b = survey(target), survey(background)
    if a.keys() != b.keys() or any(not np.array_equal(a[k], b[k]) for k in a):
        raise ValueError("The reference and target surveys differ")
    primary, other = _index(target), _index(background)
    if primary.keys() != other.keys():
        raise ValueError("The reference frequencies or receiver groups differ")
    for k, path in primary.items():
        x, y = target[path], background[other[k]]
        for d in (x, y):
            if np.asarray(d.attrs.get("value_convention_representation", [])).astype(
                str
            ).tolist() != ["physical"]:
                raise ValueError("Reference modelling requires physical traces")
        if x.shape != y.shape or any(
            not np.array_equal(x.attrs.get(label), y.attrs.get(label))
            for label in (
                "dims",
                "component",
                "receiver",
                "source",
                "units",
                "layout_kind",
            )
        ):
            raise ValueError("Incompatible trace components or units")
        for i in range(len(x)):
            x[i] = np.asarray(x[i], float) + sign * np.asarray(y[i], float)


def combine_traces(primary: Any, background: Any, root: Any, *, sign: float) -> Path:
    """Combine immutable packed products, retaining the indexing of the first."""
    root = Path(root)
    identity = hashlib.sha256(str(sign).encode())
    for inputs in (primary, background):
        identity.update(repr(inputs.manifest.groups).encode())
        for entry in inputs.metadata["packed_entries"]:
            stat = Path(entry["path"]).stat()
            identity.update(repr((entry, stat.st_size, stat.st_mtime_ns)).encode())
    dest = root / (identity.hexdigest() + ".h5")
    if dest.is_file():
        return dest
    pending = dest.with_suffix(f".{uuid4().hex}.tmp")
    other = dest.with_suffix(f".{uuid4().hex}.tmp")
    try:
        primary.export_packed(pending)
        background.export_packed(other)
        with h5py.File(pending, "r+") as out, h5py.File(other, "r") as fixed:
            _combine(out, fixed, sign)
        os.replace(pending, dest)
    finally:
        pending.unlink(missing_ok=True)
        other.unlink(missing_ok=True)
    return dest


def difference_path(job: Any, project_path: Any = None) -> Path:
    from frequensolve.seismic.traces import TraceDataset

    from .artifacts import TraceManifest

    primary = TraceDataset.from_manifest(
        TraceManifest.from_job(job, project_path=project_path)
    )
    fixed = TraceDataset.from_job(job._reference_job(), project_path=project_path)
    return combine_traces(
        primary, fixed, primary.manifest.result_path / "differences", sign=-1
    )


def shifted_observations(job: Any, observed: Any, misfit: Any) -> tuple[Any, ...]:
    """F(m)-F(ref)-d has the same residual and derivative as F(m)-(d+F(ref))."""
    from frequensolve.imaging.data import ObservedData
    from frequensolve.seismic.traces import TraceDataset

    if (
        misfit.explicit_terms is not None
        or misfit.normalization.kind != "explicit"
        or misfit.comparison.kind != "waveform"
        or misfit.preprocess
        or misfit.group_preprocess
        or misfit.include_default_preprocess
    ):
        raise ValueError("Reference inversion requires fixed-scale waveform residuals")
    data = observed if isinstance(observed, ObservedData) else ObservedData(observed)
    source = data._source
    if data._derivatives or data.source_basis or data.missing:
        raise ValueError(
            "Use packed physical observations with the reference survey layout"
        )
    if source.kind == "job":
        measurements = TraceDataset.from_job(source.job)
    elif source.kind == "dataset":
        measurements = TraceDataset.from_manifest(source.manifest)
    elif source.kind == "stem":
        measurements = TraceDataset.open(source.stem)
    else:
        raise ValueError("Provide the differential job or its packed frequency traces")
    try:
        background = TraceDataset.from_job(job._reference_job())
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(
            "Run the forward reference survey before fitting differential traces"
        ) from exc
    path = combine_traces(
        measurements, background, job._result_path / "observations", sign=1
    )
    return ObservedData(path, frequencies=job.f_list), background.manifest
