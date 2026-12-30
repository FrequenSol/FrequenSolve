"""Frequency-independent forward modelling with shared simulation geometry."""

from __future__ import annotations

import hashlib
import os
import tempfile
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, cast

import h5py
import numpy as np
import xarray as xr

from frequensolve.model.model import ModelBase
from frequensolve.simulation.artifact_contract import (
    ArtifactContractError,
    load_operation_result,
    operation_result_path,
)
from frequensolve.simulation.outputs import JobOutputs
from frequensolve.units import using_unit_defaults
from frequensolve.util.class_registry import register_class

from . import _gravity
from ._operation import OperationJob

if TYPE_CHECKING:
    from frequensolve.simulation.simulation import BaseSimulation, SeismicSimulation


def _digest(arrays: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value, dtype="<f8")
        digest.update(f"{name}:{array.shape}".encode())
        digest.update(array.data)
    return digest.hexdigest()


def _write_arrays(path: Any, arrays: Any, digest: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        with h5py.File(path, "r") as h:
            if h.attrs.get("digest") == digest:
                return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with h5py.File(pending, "w") as h:
            for key, v in arrays.items():
                h.create_dataset(key, data=v, dtype="<f8")
            h.attrs["digest"] = digest
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


@register_class
class SteadyJob(OperationJob):
    """Compute stationary fields at the simulation's point probes.

    Gravity accepts a 3D volume mesh with material blocks, a layered model,
    or reservoir frames. A fixed reference model gives the change in
    attraction at the same stations. For a time series use a zero-based
    baseline epoch.

    Args:
        name: Job name within this simulation.
        simulation: Three-dimensional gravity simulation containing the
            physical model and one or more point probe groups.
        reference_model: Static background mass distribution. Omit for
            absolute fields.
        baseline: Index of the frame to subtract from all epochs. Supply
            only for time-indexed density or imported reservoir frames.
    """

    max_ranks_per_task = 1
    config_key = "Gravity"

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        *,
        reference_model: Optional[ModelBase] = None,
        baseline: Optional[int] = None,
    ) -> None:
        if simulation.physics != "gravity" or simulation.dimension != 3:
            raise ValueError("SteadyJob currently supports 3D gravity")
        if reference_model is not None and not isinstance(reference_model, ModelBase):
            raise TypeError("reference_model must be a physical model")
        if baseline is not None:
            if reference_model is not None:
                raise ValueError("Choose reference_model or baseline")
            if (
                isinstance(baseline, bool)
                or not isinstance(baseline, Integral)
                or baseline < 0
            ):
                raise ValueError("baseline must be a nonnegative epoch index")
            baseline = int(baseline)
        super().__init__(name, simulation, "gravity", [], JobOutputs())
        self.reference_model = reference_model
        self.baseline = baseline
        self._objective: dict[str, Any] | None = None
        self._controls: dict[str, Any] | None = None

    def validate_outputs(self) -> None:
        """Validate passive station sampling before staging."""
        _gravity.stations(self.effective_simulation)

    def to_fs(
        self, ctx: Any = None, *, project_relative: bool = False
    ) -> dict[str, Any]:
        data = super().to_fs(ctx, project_relative=project_relative)
        cfg, arrays = _gravity.inputs(self, ctx)
        if self._controls is not None:
            data["control_sensitivities"] = self._controls
        digest = _digest(arrays)
        path = self._local_path / "gravity.h5"
        if ctx is not None:
            _write_arrays(path, arrays, digest)
        cfg["input"] = str(
            path.relative_to(self.project_path) if project_relative else path
        )
        data["Gravity"] = cfg
        data["_gravity_input"] = digest
        data.pop("Outputs", None)
        if self.reference_model is not None:
            data["reference_model"] = self.reference_model.to_fs(
                ctx.child("reference") if ctx else None
            )
        return data

    @classmethod
    def from_fs(
        cls, data: Any, base_path: Any = None, project_path: Any = None
    ) -> SteadyJob:
        sim = cls._load_simulation_for_job(
            data["simulation"],
            base_path=base_path,
            project_path=project_path or data.get("project_path"),
            source_project=data.get("project_path"),
        )
        ref = data.get("reference_model")
        cfg = data["Gravity"]
        job = cls(
            data["name"],
            sim,
            baseline=cfg.get("baseline"),
            reference_model=ModelBase.from_fs(ref) if ref else None,
        )
        if job.reference_model is not None:
            from frequensolve.simulation.simulation import _bind_property_project_root

            _bind_property_project_root(job.reference_model, job.project_path)
        job._restore_simulation_overrides(data)
        job._controls = data.get("control_sensitivities")
        if cfg["action"] == "objective":
            with h5py.File(job.project_path / cfg["input"], "r") as h:
                job._objective = {k: h[k][()] for k in ("observed", "uncertainty")}
        return job

    @property
    def result_manifest_file(self) -> Path:
        return operation_result_path(self._result_path, self.workflow)

    def _artifact(self, name: str) -> Any:
        result = load_operation_result(self._result_path, self.workflow)
        return next(item.path for item in result.artifacts if item.id == name)

    @property
    def result_hdf5_file(self) -> Path:
        if self.result_manifest_file.is_file():
            result = load_operation_result(self._result_path, self.workflow)
            if result.successful:
                for artifact in result.artifacts:
                    if (
                        artifact.role == "gravity"
                        and artifact.schema == "fs-gravity-result-1"
                    ):
                        return artifact.path
        return self._result_path / "gravity" / "gravity.h5"

    def results_exist(self) -> bool:
        try:
            if (
                not self.result_manifest_file.is_file()
                or not self.result_hdf5_file.is_file()
            ):
                return False
            with h5py.File(self.result_hdf5_file, "r") as h:
                return all(k in h for k in ("predicted", "component_ids", "stations"))
        except (OSError, ValueError, ArtifactContractError):
            return False

    def _remove_result_products(self) -> bool:
        # Sauce commits a new generation only after a successful run.
        return False

    @property
    def results(self) -> xr.Dataset:
        """Station-indexed dataset in mGal and Eotvos along the supplied axes."""
        sim = cast("SeismicSimulation", self.effective_simulation)
        with using_unit_defaults(sim.unit_defaults()):
            xyz, fields, labels, groups = _gravity.stations(sim)
        with h5py.File(self.result_hdf5_file, "r") as h:
            components = [_gravity.CHANNELS[int(i) - 1] for i in h["component_ids"][()]]
            if fields != components or not np.array_equal(h["stations"][()], xyz):
                raise ValueError(
                    "Result stations or components differ from the requested survey"
                )
            data = h["predicted"][()].reshape(-1, len(xyz), len(fields))
            coords = {"group": ("station", groups), "station": np.arange(len(xyz))}
            coords.update(
                {k: ("station", x, {"units": "m"}) for k, x in zip("xyz", xyz.T)}
            )
            dims: tuple[str, ...] = ("station",)
            attrs = {}
            if "times" in h:
                coords["time"] = ("time", h["times"][()], {"units": "day"})
                dims = ("time", "station")
                attrs["baseline"] = int(h["baseline"][()].item())
            else:
                data = data[0]
        result = xr.Dataset(coords=coords, attrs=attrs)
        for i, (label, field) in enumerate(zip(labels, fields)):
            scale, units = (1.0e5, "mGal") if len(field) == 2 else (1.0e9, "Eotvos")
            result[label] = (
                dims,
                data[..., i] * scale,
                {"units": units, "field": field},
            )
        return result
