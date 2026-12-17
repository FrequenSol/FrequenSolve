"""Freeze point-attribute confidence into native, frequency-specific weights."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np

from ._backend import fingerprint
from .misfit import Preprocess


def point_weights(
    keys: Any,
    simulated: Any,
    floor: Any,
    *,
    pool: Any = None,
    relative_floor: Any = None,
    attribute_pool: Any = None,
    sparse: bool = False,
) -> Any:
    """Index dense weights by source/component/receiver and sparse weights by trace ID.

    The second key in a sparse objective cache is the public one-based trace ID.
    It need not equal either the physical receiver ID or the catalogue position.
    """
    keys = np.asarray(keys, dtype=np.int64) - 1
    values = np.asarray(simulated, dtype=np.float64)
    floor = np.asarray(floor, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite confidence prediction")
    if keys.ndim != 2 or keys.shape[1] != 3 or not len(keys):
        raise ValueError("Invalid confidence coordinate keys")
    source, receiver, component = keys.T
    if (
        values.shape != (len(keys), 2)
        or floor.ndim != 2
        or component.max() >= floor.shape[0]
        or source.max() >= floor.shape[1]
    ):
        raise ValueError("Confidence cache shapes disagree")
    unique = np.unique(receiver) if sparse else np.unique(keys, axis=0)
    if np.any(keys < 0) or len(unique) != len(keys):
        raise ValueError("Confidence coordinate keys must be unique and positive")
    power = np.sum(values**2, axis=1)
    shape = (floor.shape[1], floor.shape[0], receiver.max() + 1)
    if pool is not None or attribute_pool is not None:
        if sparse:
            raise ValueError("Array confidence requires a complete receiver layout")
        dense_power = np.zeros(shape)
        dense_power[source, component, receiver] = power
    if attribute_pool is not None:
        if len(keys) != np.prod(shape):
            raise ValueError("Array confidence requires a complete receiver layout")
        dense_power = attribute_pool.apply(
            dense_power.reshape(-1, shape[-1]).T
        ).T.reshape(shape)
        power = dense_power[source, component, receiver]
    if pool is not None:
        if (
            relative_floor is None
            or not np.isfinite(relative_floor)
            or relative_floor <= 0
        ):
            raise ValueError("Local confidence requires a positive relative floor")
        envelope = pool.apply(dense_power.reshape(-1, shape[-1]).T).T.reshape(shape)
        epsilon2 = relative_floor**2 * envelope[source, component, receiver]
    else:
        epsilon2 = floor[component, source] ** 2
    denominator = power + epsilon2
    weight = np.divide(
        power, denominator, out=np.zeros_like(power), where=denominator > 0
    )
    if (
        not np.isfinite(weight).all()
        or not np.isfinite(floor).all()
        or np.any(floor < 0)
    ):
        raise ValueError("Nonfinite or negative confidence cache values")
    if sparse:
        by_trace_id = np.zeros(shape[-1])
        by_trace_id[receiver] = weight
        return by_trace_id
    dense = np.zeros(shape)
    dense[source, component, receiver] = weight
    return dense


def freeze(
    problem: Any, v: Any = None, *, relative_floor: Any = None, window: Any = None
) -> Any:
    if relative_floor is not None and (
        not np.isfinite(relative_floor) or relative_floor <= 0
    ):
        raise ValueError("Confidence relative_floor must be positive and finite")
    if window is not None and relative_floor is None:
        relative_floor = 0.1
    terms = problem.misfit.objective_terms([g.name for g in problem.observed_groups])
    selected = [i for i, t in enumerate(terms) if t.comparison.reliability is not None]
    if not selected:
        return problem
    if problem.patches is not None or problem.kernel_derivative is not None:
        raise ValueError(
            "Frozen confidence currently requires an unwindowed global problem"
        )
    # Keep the same comparison, stabilization, projections and preprocessing;
    # only remove the model-dependent weight while preparing its snapshot.
    raw_misfit = copy.copy(problem.misfit)
    raw_misfit._terms = tuple(
        replace(t, comparison=replace(t.comparison, reliability=None)) for t in terms
    )
    raw = problem.with_misfit(raw_misfit)
    pools, attribute_pools = {}, {}
    if window is not None or any(
        terms[i].comparison.array is not None for i in selected
    ):
        from ._synthetic_comparison import receiver_coordinates

        coordinates = receiver_coordinates(raw)
        if window is not None:
            pools = {i: window.bind(coordinates[terms[i].id]) for i in selected}
        attribute_pools = {
            i: terms[i].comparison.array.bind(coordinates[terms[i].id])
            for i in selected
            if terms[i].comparison.array is not None
        }
    reference = raw.linearize(v, gradient=False)
    # Write each frequency immediately. Retain only its small content digest.
    layouts: dict[int, str] = {}
    digests: dict[int, list[str]] = {i: [] for i in selected}
    directory = problem.workdir / "reliability"
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        temporary = Path(scratch) / "weights.h5"
        with h5py.File(temporary, "w") as h:
            h.attrs["reference_job"] = str(reference.job.job_file)
            h.attrs["policy"] = (
                "predicted power / (predicted power + relative_floor squared * local predicted power); frozen; power uses each term's attribute array"
                if window is not None
                else "predicted power / (predicted power + observed reference floor squared); frozen"
            )
            h.attrs["window"] = json.dumps(None if window is None else window.to_dict())
            h.attrs["attribute_arrays"] = json.dumps(
                {str(i): terms[i].comparison.array.to_dict() for i in attribute_pools}
            )
            h.attrs["relative_floor"] = -1 if relative_floor is None else relative_floor
            h.create_dataset("reference_model", data=reference.point.values)
            for task in range(len(reference.frequencies)):
                manifest = reference.job.state_file(task + 1)
                metadata = json.loads(manifest.read_text())
                by_id = {t["id"]: t for t in metadata["terms"]}
                for i in selected:
                    term = terms[i]
                    entry = by_id[term.id]
                    sparse = entry.get("receiver_layout") == "sparse"
                    layout = (
                        "sparse_trace_id" if sparse else "source_component_receiver"
                    )
                    if layouts.setdefault(i, layout) != layout:
                        raise ValueError("Receiver layout differs between frequencies")
                    descriptor = entry["cache"]
                    cache = manifest.parent / descriptor["file"]
                    with h5py.File(cache) as source:
                        group = source[descriptor["group"]]
                        floor = group["phase_floor"][:].astype(float)
                        if relative_floor is not None and window is None:
                            floor *= (
                                relative_floor
                                / term.comparison.relative_amplitude_floor
                            )
                        weight = point_weights(
                            group["coordinate_keys"][:],
                            group["simulated"][:],
                            floor,
                            pool=pools.get(i),
                            relative_floor=relative_floor,
                            attribute_pool=attribute_pools.get(i),
                            sparse=sparse,
                        )
                    h.create_dataset(f"terms/{i}/frequency_{task}", data=weight)
                    digests[i].append(fingerprint(weights=weight))
                    del weight
        identity = fingerprint(
            frequencies=reference.frequencies, layouts=layouts, digests=digests
        )
        path = directory / (identity.split(":")[-1] + ".h5")
        if not path.exists():
            temporary.replace(path)
    frozen_terms = list(raw_misfit._terms)
    for i in selected:
        rows = [
            {
                "frequency_hz": complex(f).real,
                "laplace_hz": complex(f).imag,
                "weights": {
                    "_type": "HDF5Dense",
                    "file": str(path),
                    "dataset": f"terms/{i}/frequency_{task}",
                },
            }
            for task, f in enumerate(reference.frequencies)
        ]
        hook = Preprocess(
            "trace_weight",
            "residual",
            {
                "layout": layouts[i],
                "frequency_weights": rows,
                "include_in_normalization": False,
            },
            name="frozen_predicted_confidence",
        )
        frozen_terms[i] = replace(
            frozen_terms[i], preprocess=(*terms[i].preprocess, hook)
        )
    frozen_misfit = copy.copy(raw_misfit)
    frozen_misfit._terms = tuple(frozen_terms)
    result = problem.with_misfit(frozen_misfit)
    result.reliability_snapshot = path
    return result
