"""Common validation and task lifecycle for physical traveltime products."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np

from frequensolve.geometry.frame import coordinate_value_to_fs
from frequensolve.simulation.jobs._operation import OperationJob
from frequensolve.units import default_units
from frequensolve.util.physics import canonical_dimension


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return copy.deepcopy(dict(value))


def _unknown(data: Mapping[str, Any], allowed: Iterable[str], name: str) -> None:
    fields = sorted(set(data) - set(allowed))
    if fields:
        raise ValueError(f"Unknown {name} field(s): {', '.join(fields)}")


def _required(data: Mapping[str, Any], fields: Iterable[str], name: str) -> None:
    missing = [field for field in fields if field not in data]
    if missing:
        raise ValueError(f"{name} requires: {', '.join(missing)}")


def _choice(value: Any, choices: Iterable[str], name: str) -> str:
    result = str(value)
    allowed = tuple(choices)
    if result not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    return result


def _integer(value: Any, name: str, *, minimum: int, maximum: int = 2**31 - 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return int(value)


def _positive(value: Any, name: str, *, allow_units: bool = False) -> None:
    if allow_units and isinstance(value, Mapping):
        item = _mapping(value, name)
        _unknown(item, {"value", "units"}, name)
        _required(item, {"value", "units"}, name)
        if not isinstance(item["units"], str) or not item["units"]:
            raise ValueError(f"{name}.units must be a non-empty string")
        value = item["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and positive")
    try:
        scalar = float(value)
    except (OverflowError, TypeError, ValueError):
        scalar = math.nan
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _output_path(value: Any, name: str) -> str:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"{name} must be a non-empty relative path")
    path = Path(value)
    if not str(value) or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a non-empty relative path")
    return path.as_posix()


def _string_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    result = [str(item) for item in value]
    if any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} values must be non-empty and unique")
    return result


def _point_coordinates(value: Any, name: str, dimension: Optional[int] = None) -> Any:
    """Normalize a finite physical-coordinate vector for an explicit point."""

    payload = coordinate_value_to_fs(value)
    raw = payload.get("value") if isinstance(payload, Mapping) else payload
    array = np.asarray(raw)
    if (
        array.ndim != 1
        or array.dtype.kind not in {"i", "u", "f"}
        or array.size not in {2, 3}
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{name} must contain two or three finite numeric coordinates")
    if dimension is not None and array.size != dimension:
        raise ValueError(
            f"{name} must have {dimension} coordinates for this simulation"
        )
    return payload


def _with_units_tagged(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Give bare explicit points the default length and a bare tolerance seconds."""

    for section in ("sources", "receivers"):
        for point in payload[section].get("points", []):
            coordinates = point["coordinates"]
            if not isinstance(coordinates, Mapping):
                coordinates = {"value": coordinates}
            if not coordinates.get("units"):
                coordinates = {**coordinates, "units": default_units("length")}
            point["coordinates"] = coordinates
    tolerance = payload.get("solver", {}).get("abs_tolerance")
    if tolerance is not None and not isinstance(tolerance, Mapping):
        payload["solver"]["abs_tolerance"] = {"value": tolerance, "units": "s"}
    return payload


def _named_points(points: Any, name: str) -> None:
    if not isinstance(points, list) or not points:
        raise ValueError(f"{name} must be a non-empty list")
    names = []
    for index, point in enumerate(points):
        item = _mapping(point, f"{name}[{index}]")
        _unknown(item, {"name", "coordinates"}, f"{name}[{index}]")
        _required(item, {"name", "coordinates"}, f"{name}[{index}]")
        _point_coordinates(item["coordinates"], f"{name}[{index}].coordinates")
        if not isinstance(item["name"], str) or not item["name"].strip():
            raise ValueError(f"{name}[{index}].name must be a non-empty string")
        names.append(item["name"])
    if any(not item for item in names) or len(set(names)) != len(names):
        raise ValueError(f"{name} names must be non-empty and unique")


class TraveltimeJob(OperationJob):
    """Shared single-product planning, validation and restart state."""

    product_key: str
    supports_trace_packing = False
    frequency_independent = True

    def _traveltime_payload(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _validate_simulation_support(self) -> None:
        physics = str(getattr(self.effective_simulation, "physics", "")).lower()
        config = self._traveltime_payload()
        if config["physics"] == "elastic":
            if physics not in ("elastic", "coupled"):
                raise ValueError(
                    "Elastic arrivals require elastic or coupled simulations"
                )
        elif physics != "acoustic":
            raise ValueError("Acoustic traveltimes require acoustic simulations")
        dimension = canonical_dimension(
            getattr(self.effective_simulation, "dimension", 0)
        )
        if dimension not in {2, 3}:
            raise ValueError(
                "Traveltime modeling supports only full-dimensional 2D and 3D"
            )
        self._validate_acquisition_selectors(config)
        for section in ("sources", "receivers"):
            for index, point in enumerate(config[section].get("points", [])):
                _point_coordinates(
                    point["coordinates"],
                    f"{section}.points[{index}].coordinates",
                    int(dimension),
                )
        if bool(getattr(self.effective_simulation, "axisymmetric", False)):
            raise ValueError(
                "Traveltime modeling does not support axisymmetric simulations"
            )

    def _validate_acquisition_selectors(self, config: Mapping[str, Any]) -> None:
        """Check selector names when a local acquisition catalog is available."""

        acquisition = getattr(self.effective_simulation, "acquisition", None)
        if acquisition is None:
            return
        sources = config["sources"]
        if sources["kind"] == "acquisition" and "names" in sources:
            known = set(acquisition.source_point_names())
            if known:
                missing = sorted(set(sources["names"]) - known)
                if missing:
                    raise ValueError(
                        f"Unknown {self.product_key.title()} acquisition source names: {missing}"
                    )
        receivers = config["receivers"]
        if receivers.get("kind") == "acquisition":
            known = {group.name for group in acquisition.receiver_groups}
            missing = sorted(set(receivers["groups"]) - known)
            if missing:
                raise ValueError(
                    f"Unknown {self.product_key.title()} acquisition receiver groups: {missing}"
                )

    def _product_files(self) -> tuple[Any, ...]:
        return (self.result_manifest_file, self.result_hdf5_file)

    def _remove_result_products(self) -> bool:
        removed = False
        for path in self._product_files():
            try:
                path.unlink()
                removed = True
            except FileNotFoundError:
                pass
        return removed
