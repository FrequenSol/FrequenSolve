"""Frequency-independent isotropic Eikonal first-arrival jobs.

Sauce exposes the workflow as ``workflow: "eikonal"`` with an
``fs-eikonal-1`` configuration and an authoritative
``fs-eikonal-output-1`` HDF5 result. Version 1 runs one real64 solver task.
Receiver-only jobs support multiple MPI ranks. Field and characteristic
products use one rank. The workflow is frequency-independent.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple, Union

import numpy as np

from frequensolve.seismic.eikonal import EikonalResults
from frequensolve.simulation.jobs._traveltime import (
    TraveltimeJob,
    _choice,
    _integer,
    _mapping,
    _named_points,
    _output_path,
    _point_coordinates,
    _positive,
    _required,
    _string_list,
    _unknown,
    _with_units_tagged,
)
from frequensolve.simulation.jobs.base import BaseJob
from frequensolve.simulation.outputs import JobOutputs
from frequensolve.simulation.simulation import BaseSimulation
from frequensolve.units import (
    UnitInputs,
    _as_unit_defaults,
    _is_unitless,
)
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext

__all__ = [
    "EikonalConfig",
    "EikonalJob",
    "EikonalReceivers",
    "EikonalSources",
]


class EikonalSources:
    """Factories for ``fs-eikonal-1`` source selections."""

    @staticmethod
    def acquisition(
        names: Optional[Iterable[str]] = None,
        *,
        incidence_slot: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Select all or named physical acquisition sources."""

        result: Dict[str, Any] = {"kind": "acquisition"}
        if names is not None:
            result["names"] = [str(name) for name in names]
        if incidence_slot is not None:
            result["incidence_slot"] = _integer(
                incidence_slot, "sources.incidence_slot", minimum=1
            )
        return result

    @staticmethod
    def explicit(
        points: Iterable[Mapping[str, Any]],
        *,
        incidence_slot: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Use explicit named source coordinates."""

        result: Dict[str, Any] = {
            "kind": "explicit",
            "points": [copy.deepcopy(dict(point)) for point in points],
        }
        if incidence_slot is not None:
            result["incidence_slot"] = _integer(
                incidence_slot, "sources.incidence_slot", minimum=1
            )
        return result


class EikonalReceivers:
    """Factories for optional ``fs-eikonal-1`` receiver selections."""

    @staticmethod
    def disabled() -> Dict[str, Any]:
        """Retain only vertex fields and no receiver products."""

        return {"enabled": False}

    @staticmethod
    def acquisition(groups: Iterable[str]) -> Dict[str, Any]:
        """Select receiver groups from the simulation acquisition."""

        return {
            "enabled": True,
            "kind": "acquisition",
            "groups": [str(group) for group in groups],
        }

    @staticmethod
    def explicit(points: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
        """Use explicit named receiver coordinates."""

        return {
            "enabled": True,
            "kind": "explicit",
            "points": [copy.deepcopy(dict(point)) for point in points],
        }


class EikonalConfig(UnitInputs):
    """Validated authoring object for Sauce's ``fs-eikonal-1`` contract.

    Bare explicit point coordinates are read in the simulation's default
    length (metres unless the project or simulation sets another).
    """

    def _unitless_inputs(self, defaults: Any) -> Iterator[Tuple[str, str, Any]]:
        defaults = _as_unit_defaults(defaults)
        for section in ("sources", "receivers"):
            for index, point in enumerate(self._data[section].get("points", [])):
                coordinates = point["coordinates"]
                if _is_unitless(coordinates):
                    yield (
                        f"{section}.points[{index}].coordinates",
                        defaults.unit_for("length"),
                        coordinates,
                    )

    schema = "fs-eikonal-1"

    def __init__(
        self,
        *,
        sources: Optional[Mapping[str, Any]] = None,
        receivers: Optional[Mapping[str, Any]] = None,
        solver: Optional[Mapping[str, Any]] = None,
        products: Optional[Mapping[str, Any]] = None,
        output: Optional[Mapping[str, Any]] = None,
        mesh: Optional[Mapping[str, Any]] = None,
        inversion: Optional[Mapping[str, Any]] = None,
        mode: Optional[str] = None,
    ):
        """Author an acoustic solve or select elastic mode P or S.

        ``mesh`` optionally tightens the frequency-independent sizing Sauce
        applies before the solve: ``aspect_limit`` (largest ratio of an
        element's axis lengths, default 2) and ``speed_variation`` (largest
        relative speed spread vmax/vmin - 1 inside one element, default 0.1).
        """
        product_data = {
            "field": True,
            "characteristics": False,
            **_mapping(products or {}, "products"),
        }
        if product_data.get("characteristics"):
            product_data.setdefault("max_points_per_characteristic", 10000)
            product_data.setdefault("max_characteristic_points", 1000000)
        payload: Dict[str, Any] = {
            "schema": self.schema,
            "physics": "acoustic" if mode is None else "elastic",
            **({"mode": mode} if mode is not None else {}),
            "sources": _mapping(
                sources if sources is not None else EikonalSources.acquisition(),
                "sources",
            ),
            "receivers": _mapping(
                receivers if receivers is not None else EikonalReceivers.disabled(),
                "receivers",
            ),
            "solver": _mapping(solver or {}, "solver"),
            "products": product_data,
            "output": {
                "directory": "eikonal",
                "hdf5_file": "first_arrivals.h5",
                "overwrite": False,
                **_mapping(output or {}, "output"),
            },
        }
        if inversion is not None:
            payload["inversion"] = _mapping(inversion, "inversion")
        if mesh is not None:
            payload["mesh"] = _mapping(mesh, "mesh")
        self._validate(payload)
        self._data = payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "EikonalConfig":
        """Load an exact solver-style Eikonal configuration."""

        payload = _mapping(data, "Eikonal")
        cls._validate(payload)
        result = cls.__new__(cls)
        result._data = payload
        return result

    def to_fs(self) -> Dict[str, Any]:
        """Return an isolated JSON-compatible solver payload."""

        payload = copy.deepcopy(self._data)
        for key in ("directory", "hdf5_file"):
            payload["output"][key] = _output_path(
                payload["output"][key], f"output.{key}"
            )
        for section in ("sources", "receivers"):
            for index, point in enumerate(payload[section].get("points", [])):
                point["coordinates"] = _point_coordinates(
                    point["coordinates"], f"{section}.points[{index}].coordinates"
                )
        return payload

    def with_updates(self, **sections: Mapping[str, Any]) -> "EikonalConfig":
        """Return a copy with complete top-level sections replaced."""

        payload = self.to_fs()
        for name, value in sections.items():
            if name not in {
                "sources",
                "receivers",
                "solver",
                "products",
                "output",
                "mesh",
                "inversion",
            }:
                raise ValueError(f"Unknown Eikonal section: {name}")
            payload[name] = _mapping(value, name)
        return self.from_fs(payload)

    @classmethod
    def _validate(cls, payload: Mapping[str, Any]) -> None:
        top = {
            "schema",
            "physics",
            "sources",
            "receivers",
            "solver",
            "products",
            "output",
        }
        _unknown(payload, top | {"mesh", "inversion", "mode"}, "Eikonal")
        _required(payload, top, "Eikonal")
        if payload["schema"] != cls.schema:
            raise ValueError(f"Eikonal.schema must be {cls.schema!r}")
        if payload["physics"] == "elastic":
            if payload.get("mode") not in ("P", "S"):
                raise ValueError("Expected elastic mode P or S")
            if "inversion" in payload:
                raise ValueError("Elastic Eikonal gradients are unavailable")
        elif payload["physics"] != "acoustic" or "mode" in payload:
            raise ValueError("Expected acoustic physics or an elastic mode")
        cls._validate_sources(_mapping(payload["sources"], "sources"))
        receivers = _mapping(payload["receivers"], "receivers")
        cls._validate_receivers(receivers)
        if "inversion" in payload:
            inv = _mapping(payload["inversion"], "inversion")
            keys = {"observed_s", "weight_per_s2"}
            _unknown(inv, keys | {"freeze_ties"}, "inversion")
            _required(inv, keys, "inversion")
            if not receivers["enabled"] or not isinstance(
                inv.get("freeze_ties", False), bool
            ):
                raise ValueError(
                    "Pick gradients require receivers and a boolean tie policy"
                )
            times = np.asarray(inv["observed_s"], float)
            weight = np.asarray(inv["weight_per_s2"], float)
            if (
                times.ndim != 1
                or weight.shape != times.shape
                or not np.isfinite(times).all()
                or not np.isfinite(weight).all()
                or not np.any(weight > 0)
                or np.any(weight < 0)
                or np.any(times[weight > 0] < 0)
            ):
                raise ValueError("Invalid flat source-major pick and weight arrays")
        cls._validate_solver(_mapping(payload["solver"], "solver"))
        cls._validate_products(
            _mapping(payload["products"], "products"),
            receivers_enabled=receivers["enabled"],
        )
        cls._validate_output(_mapping(payload["output"], "output"))
        if "mesh" in payload:
            cls._validate_mesh(_mapping(payload["mesh"], "mesh"))

    @staticmethod
    def _validate_mesh(data: Mapping[str, Any]) -> None:
        _unknown(data, {"aspect_limit", "speed_variation", "capture", "replay"}, "mesh")
        if not isinstance(data.get("capture", False), bool):
            raise ValueError("mesh.capture must be boolean")
        if "replay" in data:
            ref = _mapping(data["replay"], "mesh.replay")
            if (
                data.get("capture")
                or set(ref) != {"file", "sha256"}
                or not Path(ref["file"]).is_absolute()
                or not re.fullmatch("sha256:[0-9a-f]{64}", ref["sha256"])
            ):
                raise ValueError("Invalid Eikonal mesh replay")
        if "aspect_limit" in data:
            _positive(data["aspect_limit"], "mesh.aspect_limit")
            if float(data["aspect_limit"]) < 1:
                raise ValueError("mesh.aspect_limit must be at least 1")
        if "speed_variation" in data:
            _positive(data["speed_variation"], "mesh.speed_variation")

    @staticmethod
    def _validate_sources(data: Mapping[str, Any]) -> None:
        _unknown(data, {"kind", "names", "points", "incidence_slot"}, "sources")
        _required(data, {"kind"}, "sources")
        kind = _choice(data["kind"], ("acquisition", "explicit"), "sources.kind")
        if "incidence_slot" in data:
            _integer(data["incidence_slot"], "sources.incidence_slot", minimum=1)
        if kind == "acquisition":
            if "points" in data:
                raise ValueError("acquisition sources cannot define points")
            if "names" in data:
                _string_list(data["names"], "sources.names")
        else:
            _required(data, {"points"}, "explicit sources")
            if "names" in data:
                raise ValueError("explicit sources cannot define names")
            _named_points(data["points"], "sources.points")

    @staticmethod
    def _validate_receivers(data: Mapping[str, Any]) -> None:
        _unknown(data, {"enabled", "kind", "groups", "points"}, "receivers")
        _required(data, {"enabled"}, "receivers")
        if not isinstance(data["enabled"], bool):
            raise ValueError("receivers.enabled must be boolean")
        if not data["enabled"]:
            if set(data) != {"enabled"}:
                raise ValueError(
                    "disabled receivers cannot define kind, groups, or points"
                )
            return
        _required(data, {"kind"}, "enabled receivers")
        kind = _choice(data["kind"], ("acquisition", "explicit"), "receivers.kind")
        if kind == "acquisition":
            _required(data, {"groups"}, "acquisition receivers")
            if "points" in data:
                raise ValueError("acquisition receivers cannot define points")
            _string_list(data["groups"], "receivers.groups")
        else:
            _required(data, {"points"}, "explicit receivers")
            if "groups" in data:
                raise ValueError("explicit receivers cannot define groups")
            _named_points(data["points"], "receivers.points")

    @staticmethod
    def _validate_solver(data: Mapping[str, Any]) -> None:
        allowed = {
            "abs_tolerance",
            "rel_tolerance",
            "tie_tolerance",
            "batch_size",
            "source_order",
            "max_waves",
            "max_updates",
            "minimum_full_stencil_quality",
        }
        _unknown(data, allowed, "solver")
        if "abs_tolerance" in data:
            _positive(data["abs_tolerance"], "solver.abs_tolerance", allow_units=True)
        for field in ("rel_tolerance", "tie_tolerance"):
            if field in data:
                _positive(data[field], f"solver.{field}")
        for field in ("max_waves", "max_updates"):
            if field in data:
                _integer(data[field], f"solver.{field}", minimum=1)
        if "batch_size" in data:
            _integer(data["batch_size"], "solver.batch_size", minimum=1, maximum=64)
        if "source_order" in data:
            _choice(data["source_order"], ("spatial", "input"), "solver.source_order")
        if "minimum_full_stencil_quality" in data:
            if isinstance(data["minimum_full_stencil_quality"], bool) or not isinstance(
                data["minimum_full_stencil_quality"], (int, float)
            ):
                raise ValueError(
                    "solver.minimum_full_stencil_quality must be between 0 and 1"
                )
            try:
                quality = float(data["minimum_full_stencil_quality"])
            except (TypeError, ValueError):
                quality = math.nan
            if not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
                raise ValueError(
                    "solver.minimum_full_stencil_quality must be between 0 and 1"
                )

    @staticmethod
    def _validate_products(data: Mapping[str, Any], *, receivers_enabled: bool) -> None:
        allowed = {
            "allow_partial_paths",
            "field",
            "characteristics",
            "max_points_per_characteristic",
            "max_characteristic_points",
        }
        _unknown(data, allowed, "products")
        _required(data, {"field", "characteristics"}, "products")
        for field in ("field", "characteristics"):
            if not isinstance(data[field], bool):
                raise ValueError(f"products.{field} must be boolean")
        if not isinstance(data.get("allow_partial_paths", False), bool):
            raise ValueError("allow_partial_paths must be boolean")
        if not receivers_enabled and (not data["field"] or data["characteristics"]):
            raise ValueError(
                "disabled receivers require field=True and characteristics=False"
            )
        if data["characteristics"]:
            _required(
                data,
                {"max_points_per_characteristic"},
                "characteristic products",
            )
        for field in (
            "max_points_per_characteristic",
            "max_characteristic_points",
        ):
            if field in data:
                _integer(data[field], f"products.{field}", minimum=2)

    @staticmethod
    def _validate_output(data: Mapping[str, Any]) -> None:
        _unknown(data, {"directory", "hdf5_file", "overwrite"}, "output")
        _required(data, {"directory", "hdf5_file"}, "output")
        _output_path(data["directory"], "output.directory")
        hdf5_file = _output_path(data["hdf5_file"], "output.hdf5_file")
        if hdf5_file == "manifest.json":
            raise ValueError("output.hdf5_file must not collide with manifest.json")
        if "overwrite" in data and not isinstance(data["overwrite"], bool):
            raise ValueError("output.overwrite must be boolean")


@register_class
class EikonalJob(TraveltimeJob):
    """Single-task isotropic first-arrival workflow."""

    product_key = "eikonal"

    @property
    def max_ranks_per_task(self) -> Optional[int]:
        """Use domain decomposition only for receiver-only products."""
        payload = self.eikonal.to_fs()
        products = payload["products"]
        if payload["physics"] == "elastic":
            return 1
        if payload.get("mesh", {}).get("capture") or "replay" in payload.get(
            "mesh", {}
        ):
            return 1
        if (
            "inversion" not in payload
            and payload["receivers"]["enabled"]
            and not (products["field"] or products["characteristics"])
        ):
            return None
        return 1

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        config: Optional[Union[EikonalConfig, Mapping[str, Any]]] = None,
        *,
        sources: Optional[Mapping[str, Any]] = None,
        receivers: Optional[Mapping[str, Any]] = None,
        mode: Optional[str] = None,
        **config_sections: Mapping[str, Any],
    ):
        if config is not None and (
            sources is not None
            or receivers is not None
            or mode is not None
            or config_sections
        ):
            raise ValueError("Pass either config or section arguments, not both")
        if config is None:
            config = EikonalConfig(
                sources=sources,
                receivers=receivers,
                mode=mode,
                **config_sections,
            )
        elif isinstance(config, Mapping):
            config = EikonalConfig.from_fs(config)
        if not isinstance(config, EikonalConfig):
            raise TypeError("config must be an EikonalConfig or mapping")
        super().__init__(name, simulation, "eikonal", [0.0], JobOutputs())
        self.eikonal = config
        self._validate_simulation_support()

    def _traveltime_payload(self) -> dict[str, Any]:
        return self.eikonal.to_fs()

    def validate_outputs(self) -> None:
        """Validate the Eikonal contract instead of frequency outputs."""

        self.eikonal._validate(self.eikonal.to_fs())
        self._validate_simulation_support()

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize a Sauce ``eikonal`` job without ``f_list`` or ``Outputs``."""

        self._validate_simulation_support()
        payload = super().to_fs(ctx, project_relative=project_relative)
        payload.pop("f_list", None)
        payload.pop("Outputs", None)
        payload["Eikonal"] = _with_units_tagged(self.eikonal.to_fs())
        return payload

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "EikonalJob":
        """Deserialize a saved Eikonal job."""

        simulation = BaseJob._load_simulation_for_job(
            data["simulation"],
            base_path=base_path,
            project_path=project_path or data.get("project_path"),
            source_project=data.get("project_path"),
        )
        job = cls(
            name=str(data["name"]),
            simulation=simulation,
            config=EikonalConfig.from_fs(data["Eikonal"]),
        )
        job.preserve_task_outputs = data.get("preserve_task_outputs", False)
        if not isinstance(job.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        job._restore_simulation_overrides(data)
        job._job_id = data.get("job_id")
        return job

    @property
    def output_directory(self) -> Path:
        """Directory containing the Eikonal manifest and HDF5 product."""

        return self._result_path / self.eikonal.to_fs()["output"]["directory"]

    @property
    def eikonal_manifest_file(self) -> Path:
        """Path to the ``fs-eikonal-output-1`` manifest."""

        return self.output_directory / "manifest.json"

    @property
    def eikonal_hdf5_file(self) -> Path:
        """Path to the authoritative Eikonal HDF5 product."""

        return self.output_directory / self.eikonal.to_fs()["output"]["hdf5_file"]

    @property
    def result_manifest_file(self) -> Path:
        """Generic frequency-independent product manifest path."""

        return self.eikonal_manifest_file

    @property
    def result_hdf5_file(self) -> Path:
        """Generic frequency-independent authoritative HDF5 path."""

        return self.eikonal_hdf5_file

    @property
    def results(self) -> EikonalResults:
        """Open the typed ``fs-eikonal-output-1`` result handle."""

        return EikonalResults.from_job(self)

    def plot(self, **kwargs: Any) -> Any:
        """Plot the retained first-arrival field and characteristics."""

        return self.results.plot(**kwargs)

    @property
    def captured_mesh(self) -> Path:
        """The adapted discretization retained by mesh.capture."""
        return self._result_path / "eikonal_mesh.h5"

    def _product_files(self) -> tuple[Any, ...]:
        paths = super()._product_files()
        if self.eikonal.to_fs().get("mesh", {}).get("capture"):
            return (*paths, self.captured_mesh)
        return paths

    def replay_mesh(self) -> dict[str, Any]:
        """Pin subsequent calls to this capture by path, digest and native GMP checks."""
        if not self.eikonal.to_fs().get("mesh", {}).get("capture"):
            raise ValueError("Enable mesh.capture for the baseline job")
        digest = hashlib.sha256()
        with self.captured_mesh.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return {
            "replay": {
                "file": str(self.captured_mesh.resolve()),
                "sha256": "sha256:" + digest.hexdigest(),
            }
        }

    def results_exist(self) -> bool:
        """Return whether a complete, readable Eikonal product exists."""

        if (
            (
                self.eikonal.to_fs().get("mesh", {}).get("capture")
                and not self.captured_mesh.is_file()
            )
            or not self.eikonal_manifest_file.is_file()
            or not self.eikonal_hdf5_file.is_file()
        ):
            return False
        try:
            results = self.results
            return (
                results.status == "complete"
                and results.mode == self.eikonal.to_fs().get("mode")
                and results.hdf5_file == self.eikonal_hdf5_file.resolve()
            )
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return False
