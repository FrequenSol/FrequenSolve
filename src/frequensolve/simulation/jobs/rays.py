"""CPU isotropic two-point ray jobs on a shared acquisition or named coordinates."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from frequensolve.simulation.jobs._traveltime import (
    TraveltimeJob,
    _integer,
    _output_path,
    _positive,
    _with_units_tagged,
)
from frequensolve.simulation.jobs.base import BaseJob
from frequensolve.simulation.jobs.eikonal import EikonalConfig
from frequensolve.simulation.outputs import JobOutputs
from frequensolve.util.class_registry import register_class

__all__ = [
    "RayJob",
    "RayTargets",
    "RayDiscovery",
    "RayDiscovery3D",
    "RayInterface",
    "RayPhase",
]


def _label(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
        raise ValueError("Use a 1–64 character phase or interface identifier")
    return value


@dataclass(frozen=True)
class RayInterface:
    """A directed material contact or named exterior set. Depth seeds the solver.

    bounds_m optionally clips the physical patch with two Cartesian corners.
    Exterior faces use boundary and policy instead of material IDs.
    """

    name: str
    depth_m: float
    incident: int | None = None
    other: int | None = None
    boundary: str | None = None
    policy: str = "pressure_release"
    bounds_m: tuple | None = None
    outgoing: str | None = None

    def _event(self, action: str, rules: Any) -> dict[str, Any]:
        obj: dict[str, Any] = {
            "name": _label(self.name),
            "action": action,
            "depth_m": float(self.depth_m),
        }
        if self.outgoing is not None:
            if self.outgoing not in ("P", "S"):
                raise ValueError("Expected P or S outgoing mode")
            obj["outgoing"] = self.outgoing
        if not np.isfinite(obj["depth_m"]):
            raise ValueError("Expected a finite nominal depth")
        if self.boundary is None:
            obj["incident"] = _integer(self.incident, "incident", minimum=1)
            obj["other"] = _integer(self.other, "other", minimum=1)
            if self.incident == self.other:
                raise ValueError("The two material sides must differ")
        else:
            if (
                action != "reflect"
                or self.incident is not None
                or self.other is not None
            ):
                raise ValueError(
                    "Exterior boundaries only support reflection without material IDs"
                )
            if (
                not isinstance(self.boundary, str)
                or not self.boundary.strip()
                or len(self.boundary.encode()) > 128
                or self.policy not in ("pressure_release", "rigid")
            ):
                raise ValueError("Expected a named reflective exterior boundary")
            if rules.setdefault(self.boundary, self.policy) != self.policy:
                raise ValueError("Conflicting exterior policies")
            obj["boundary"] = self.boundary
        if self.bounds_m is not None:
            box = np.asarray(self.bounds_m, float)
            if (
                box.shape not in ((2, 2), (2, 3))
                or not np.isfinite(box).all()
                or (box[0] > box[1]).any()
            ):
                raise ValueError("Expected two ordered physical corners")
            obj["bounds_m"] = box.ravel().tolist()
        return obj


@dataclass(frozen=True)
class RayPhase:
    """Exact event sequence. Include every material crossing in order.

    Use mode="P" or "S" for elastic kinematics. Each interaction preserves
    the current mode unless an outgoing mode is supplied. Leg speeds only
    initialize shooting and never override the material model."""

    name: str
    events: tuple = ()
    leg_speeds_m_s: tuple | None = None
    mode: str | None = None

    def _append(
        self, action: str, interface: RayInterface, outgoing: str | None
    ) -> RayPhase:
        if outgoing is not None:
            interface = replace(interface, outgoing=outgoing)
        return replace(self, events=(*self.events, (action, interface)))

    def reflect(
        self, interface: RayInterface, *, outgoing: str | None = None
    ) -> RayPhase:
        return self._append("reflect", interface, outgoing)

    def transmit(
        self, interface: RayInterface, *, outgoing: str | None = None
    ) -> RayPhase:
        return self._append("transmit", interface, outgoing)

    def planar_seeds(
        self, sources: Any, receivers: Any, anchors_m: Any, normals: Any
    ) -> np.ndarray:
        """Match multiple legs at dipping planes for a survey in SI units.

        Supply one anchor and normal per event and set leg_speeds_m_s. Output
        has shape (shots, receivers, D+1). The native solver rechecks every
        trial on the physical mesh, with automatic fallback on failure.
        """
        from frequensolve.simulation.jobs._phase_seed import planar_seeds

        return planar_seeds(self, sources, receivers, anchors_m, normals)

    def _encode(self, rules: Any) -> dict[str, Any]:
        events = []
        previous = None
        if len(self.events) > 32:
            raise ValueError("At most 32 events per phase")
        for action, surface in self.events:
            if not isinstance(surface, RayInterface) or action not in (
                "reflect",
                "transmit",
            ):
                raise ValueError("Expected RayInterface reflection or transmission")
            events.append(surface._event(action, rules))
            if surface.boundary is None:
                if previous is not None and previous != surface.incident:
                    raise ValueError("Inconsistent material sequence")
                previous = surface.incident if action == "reflect" else surface.other
        result = {"name": _label(self.name), "events": events}
        if self.mode is not None:
            if self.mode not in ("P", "S"):
                raise ValueError("Expected P or S launch mode")
            result["mode"] = self.mode
        elif any("outgoing" in event for event in events):
            raise ValueError("Specify a launch mode for converted phases")
        if self.leg_speeds_m_s is not None:
            speeds = np.asarray(self.leg_speeds_m_s, float)
            if (
                speeds.shape != (len(events) + 1,)
                or not np.isfinite(speeds).all()
                or (speeds <= 0).any()
            ):
                raise ValueError("Supply one positive seed speed per leg")
            result["leg_speeds_m_s"] = speeds.tolist()
        return result


@dataclass(frozen=True)
class RayDiscovery:
    """Bound a 2D fan per shot and phase. Measure angles from +z towards +x.

    Horizontal receiver profiles use section_axis=2 (constant z), vertical
    profiles use 1 (constant x). The gap controls sampling in metres. It is
    independent of endpoint tolerance. Visibility and folds can be missed
    between samples. Positive fold_levels prioritizes folds near the receiver
    bounds and adds up to that many local passes within max_fan_rays.
    max_crossings bounds final-leg returns per direction and receiver
    section. Raise it for turning waves. Memory grows linearly with it.
    Check the discovery flags and repeat with a denser fan.
    """

    _dimension = 2
    min_angle_deg: float = -75.0
    max_angle_deg: float = 75.0
    section_axis: int = 2
    initial_intervals: int = 64
    max_levels: int = 6
    max_fan_rays: int = 1025
    max_gap_m: float = 30.0
    max_candidates: int = 24
    max_arrivals: int = 6
    merge_angle_deg: float = 0.02
    merge_time_s: float = 1.0e-5
    fold_levels: int = dataclass_field(default=0, kw_only=True)
    max_crossings: int = dataclass_field(default=1, kw_only=True)

    def denser(self, *, max_fan_rays: int) -> RayDiscovery:
        """Double the initial angular resolution and halve the gap for a new solve.

        Keep aperture, merge and retention controls fixed. The caller selects
        an explicit new budget because a 3D tensor fan can grow quadratically.
        """
        extra = (
            {"cross_intervals": 2 * self.cross_intervals}
            if isinstance(self, RayDiscovery3D)
            else {}
        )
        return replace(
            self,
            initial_intervals=2 * self.initial_intervals,
            max_gap_m=0.5 * self.max_gap_m,
            max_fan_rays=max_fan_rays,
            **extra,
        )

    def __post_init__(self) -> None:
        _integer(self.section_axis, "section_axis", minimum=1, maximum=self._dimension)
        _integer(self.max_crossings, "max_crossings", minimum=1, maximum=16)
        _integer(self.fold_levels, "fold_levels", minimum=0, maximum=8)
        _integer(self.max_levels, "max_levels", minimum=0, maximum=16)
        _integer(self.max_fan_rays, "max_fan_rays", minimum=3, maximum=2**20)
        _integer(
            self.initial_intervals,
            "initial_intervals",
            minimum=2,
            maximum=self.max_fan_rays - 1,
        )
        _integer(self.max_arrivals, "max_arrivals", minimum=1, maximum=64)
        _integer(
            self.max_candidates,
            "max_candidates",
            minimum=self.max_arrivals,
            maximum=1024,
        )
        for field in ("max_gap_m", "merge_angle_deg", "merge_time_s"):
            _positive(getattr(self, field), field)
        lo, hi = self.min_angle_deg, self.max_angle_deg
        if (
            any(
                isinstance(x, bool) or not isinstance(x, (int, float)) for x in (lo, hi)
            )
            or not -360 <= lo < hi <= 360
            or hi - lo > 360
            or self.merge_angle_deg > 1
        ):
            raise ValueError("Invalid discovery aperture or merge angle")


@dataclass(frozen=True)
class RayDiscovery3D(RayDiscovery):
    """Adaptive angular grid about a signed Cartesian launch axis (±1, ±2, ±3).

    Add the tangents of the two angles along the remaining axes in x,y,z
    order to the signed unit axis, then normalize. With launch_axis=3 the
    components are proportional to (tan(angle), tan(cross_angle), 1).
    Each bound must lie strictly between -90 and 90 degrees. Section axis
    is independent of launch. Use 3 for a horizontal receiver carpet.
    """

    _dimension = 3
    launch_axis: int = 3
    min_angle_deg: float = -55.0
    max_angle_deg: float = 55.0
    min_cross_angle_deg: float = -45.0
    max_cross_angle_deg: float = 45.0
    section_axis: int = 3
    initial_intervals: int = 16
    cross_intervals: int = 12
    max_levels: int = 2
    max_fan_rays: int = 4097
    max_gap_m: float = 80.0

    def __post_init__(self) -> None:
        super().__post_init__()
        _integer(self.launch_axis, "launch_axis", minimum=-3, maximum=3)
        if self.launch_axis == 0:
            raise ValueError("launch_axis must be a signed Cartesian axis")
        _integer(
            self.cross_intervals,
            "cross_intervals",
            minimum=2,
            maximum=self.max_fan_rays - 1,
        )
        if (self.initial_intervals + 1) * (
            self.cross_intervals + 1
        ) > self.max_fan_rays:
            raise ValueError("Initial angular grid exceeds max_fan_rays")
        for lo, hi in (
            (self.min_angle_deg, self.max_angle_deg),
            (self.min_cross_angle_deg, self.max_cross_angle_deg),
        ):
            if (
                any(
                    isinstance(x, bool) or not isinstance(x, (int, float))
                    for x in (lo, hi)
                )
                or not -90 < lo < hi < 90
                or hi - lo < 1e-6
            ):
                raise ValueError("Invalid 3D chart angle limits")


class RayTargets:
    """Target one legacy arrival or an ordered list of named phases per pair.

    Source and receiver selections use the EikonalSources and EikonalReceivers
    factories. Seeds have shape (shot, receiver, dimension + 1). Each final entry
    is a flight time in seconds. Zero requests automatic initialization. With phases, prepend a phase axis.
    """

    def __init__(
        self,
        *,
        receivers: Any,
        sources: Any = None,
        phases: tuple[RayPhase, ...] | list[RayPhase] | None = None,
        discovery: RayDiscovery | None = None,
        reflector_material: int | None = None,
        seed_depth_m: float | None = None,
        tolerance_m: float = 0.02,
        max_iterations: int = 12,
        max_time_s: float = 10.0,
        seeds: Any = None,
        step_variation: float = 0.05,
        regularity_scheduling: bool = False,
        max_pairs: int = 1_000_000,
        memory_bytes: int = 512 * 2**20,
    ) -> None:
        sources = {"kind": "acquisition"} if sources is None else copy.deepcopy(sources)
        receivers = copy.deepcopy(receivers)
        EikonalConfig._validate_sources(sources)
        EikonalConfig._validate_receivers(receivers)
        if not receivers["enabled"] or "incidence_slot" in sources:
            raise ValueError("Targets require receivers and automatic source incidence")
        _positive(step_variation, "step_variation")
        if not isinstance(regularity_scheduling, bool):
            raise ValueError("regularity_scheduling must be boolean")
        _positive(tolerance_m, "tolerance_m")
        _positive(max_time_s, "max_time_s")
        _integer(max_pairs, "max_pairs", minimum=1)
        _integer(memory_bytes, "memory_bytes", minimum=4096, maximum=2**63 - 1)
        launch = {
            "kind": "target",
            "max_iterations": _integer(
                max_iterations, "max_iterations", minimum=1, maximum=64
            ),
        }
        rules: dict[str, Any] = {}
        physics = "acoustic"
        if phases is not None:
            if reflector_material is not None or seed_depth_m is not None:
                raise ValueError("Phases replace the legacy reflector")
            if not 1 <= len(phases) <= 64 or not all(
                isinstance(x, RayPhase) for x in phases
            ):
                raise ValueError("Expected 1–64 RayPhase requests")
            launch["phases"] = [x._encode(rules) for x in phases]
            if any(x.mode is not None for x in phases):
                if any(x.mode is None for x in phases):
                    raise ValueError("Specify a launch mode for every elastic phase")
                physics = "elastic"
            if len({x.name for x in phases}) != len(phases):
                raise ValueError("Duplicate phase name")
        if (reflector_material is None) != (seed_depth_m is None):
            raise ValueError("Supply reflector_material and seed_depth_m together")
        if reflector_material is not None and seed_depth_m is not None:
            if not np.isfinite(seed_depth_m):
                raise ValueError("Nonfinite image depth")
            launch.update(
                reflector_material=_integer(
                    reflector_material, "reflector_material", minimum=1
                ),
                seed_depth_m=float(seed_depth_m),
            )
        if discovery is not None:
            if (
                not isinstance(discovery, RayDiscovery)
                or not phases
                or seeds is not None
            ):
                raise ValueError(
                    "RayDiscovery requires named phases without explicit seeds"
                )
            launch["discovery"] = asdict(discovery)
        if seeds is not None:
            array = np.asarray(seeds, dtype=float)
            if (
                array.ndim != (3 if phases is None else 4)
                or (phases is not None and array.shape[0] != len(phases))
                or array.shape[-1] not in (3, 4)
                or not np.isfinite(array).all()
                or (array[..., -1] < 0).any()
                or (
                    (array[..., -1] > 0)
                    & (np.linalg.norm(array[..., :-1], axis=-1) == 0)
                ).any()
            ):
                raise ValueError("Invalid source-major direction and time seeds")
            for i, selection in enumerate((sources, receivers)):
                if (
                    "points" in selection
                    and len(selection["points"]) != array.shape[i - 3]
                ):
                    raise ValueError("Seed counts and point catalog disagree")
            self._seed_dimension = array.shape[-1] - 1
            launch["seeds"] = array.ravel().tolist()
        receivers["capture_radius"] = {"value": float(tolerance_m), "units": "m"}
        self._payload = {
            "schema": "fs-ray-tracing-1",
            "physics": physics,
            "execution": {"backend": "cpu", "precision": "float64"},
            "sources": sources,
            "receivers": receivers,
            "launch": launch,
            "integrator": {
                "method": "dopri5",
                "parameter": "travel_time",
                "rel_tol": 1e-8,
                "step_region_relative_tolerance": step_variation,
                "regularity_scheduling": regularity_scheduling,
                "abs_tol": 1e-10,
                "h_min": {"value": 1e-9, "units": "s"},
                "h_max": {"value": 0.05, "units": "s"},
                "max_reject": 16,
                "max_steps": 10000,
                "tau_max": {"value": float(max_time_s), "units": "s"},
            },
            "branching": {
                "mode": "both",
                "max_interactions_per_ray": 32,
                "max_rays_per_source": max_pairs,
                "max_total_rays": max_pairs,
                "max_branch_depth": 32,
            },
            "weights": {
                "angular": {"kind": "generated", "normalize": False},
                "interface": "none" if physics == "elastic" else "both",
                "q_attenuation": False,
                "store_q_integral": False,
            },
            "boundaries": {
                "default": "terminate",
                "rules": [
                    {"boundary": key, "policy": value} for key, value in rules.items()
                ],
            },
            "path_storage": {
                "mode": "events_only",
                "max_points_per_ray": 2,
                "max_storage_bytes": memory_bytes,
                "store": [],
            },
            "output": {
                "directory": "arrivals",
                "hdf5_file": "arrivals.h5",
                "write_vtp": False,
                "overwrite": True,
            },
            "failure_policy": {
                "invalid_source": "error",
                "invalid_material": "error",
                "geometry_failure": "error",
                "step_failure": "terminate_ray",
                "branch_budget": "error",
                "path_budget": "error",
                "max_failed_rays": 0,
                "max_failed_fraction": 0.0,
            },
        }

    def to_fs(self) -> dict[str, Any]:
        return _with_units_tagged(copy.deepcopy(self._payload))


@register_class
class RayJob(TraveltimeJob):
    """Single-process isotropic arrival product with OpenMP pair scheduling."""

    product_key = "arrivals"
    config_key = "RayTracing"
    max_ranks_per_task = 1

    def __init__(self, name: str, simulation: Any, config: RayTargets) -> None:
        super().__init__(name, simulation, "raytrace", [0.0], JobOutputs())
        if not isinstance(config, RayTargets):
            raise TypeError("Expected RayTargets")
        self.targets = config
        dim = simulation.dimension
        policy = config._payload["launch"].get("discovery")
        if policy is not None:
            expected = 3 if "launch_axis" in policy else 2
            if dim != expected:
                raise ValueError(f"Ray discovery requires {expected}D for this policy")
        if getattr(config, "_seed_dimension", dim) != dim:
            raise ValueError("Seed and simulation dimensions disagree")
        for phase in config._payload["launch"].get("phases", []):
            for event in phase["events"]:
                if "bounds_m" in event and len(event["bounds_m"]) != 2 * dim:
                    raise ValueError("Patch and simulation dimensions disagree")
        self.validate_outputs()

    def _traveltime_payload(self) -> dict[str, Any]:
        return self.targets.to_fs()

    def validate_outputs(self) -> None:
        self._validate_simulation_support()

    def to_fs(
        self, ctx: Any = None, *, project_relative: bool = False
    ) -> dict[str, Any]:
        self.validate_outputs()
        payload = super().to_fs(ctx, project_relative=project_relative)
        payload.pop("f_list", None)
        payload.pop("Outputs", None)
        payload["RayTracing"] = self.targets.to_fs()
        return payload

    @classmethod
    def from_fs(
        cls, data: Any, base_path: Any = None, project_path: Any = None
    ) -> RayJob:
        simulation = BaseJob._load_simulation_for_job(
            data["simulation"],
            base_path=base_path,
            project_path=project_path or data.get("project_path"),
            source_project=data.get("project_path"),
        )
        section = copy.deepcopy(data["RayTracing"])
        if section["launch"]["kind"] != "target":
            raise ValueError("RayJob requires targeted arrivals")
        if section.get("schema") != "fs-ray-tracing-1" or section.get(
            "physics"
        ) not in ("acoustic", "elastic"):
            raise ValueError("Expected fs-ray-tracing-1")
        phases = section["launch"].get("phases", [])
        elastic = section["physics"] == "elastic"
        if "discovery" in section["launch"]:
            if not phases or any(
                k in section["launch"]
                for k in ("seeds", "reflector_material", "seed_depth_m")
            ):
                raise ValueError("Invalid discovery request")
            policy = section["launch"]["discovery"]
            cls_policy = RayDiscovery3D if "launch_axis" in policy else RayDiscovery
            section["launch"]["discovery"] = asdict(cls_policy(**policy))
        if elastic and not phases:
            raise ValueError("Elastic targets require named phases")
        for phase in phases:
            if ("mode" in phase) != elastic or (
                elastic and phase["mode"] not in ("P", "S")
            ):
                raise ValueError("Invalid launch mode")
            for event in phase["events"]:
                if "outgoing" in event and (
                    not elastic or event["outgoing"] not in ("P", "S")
                ):
                    raise ValueError("Invalid outgoing mode")
        for field in ("directory", "hdf5_file"):
            _output_path(section["output"][field], field)
        EikonalConfig._validate_sources(section["sources"])
        selection = dict(section["receivers"])
        radius = selection.pop("capture_radius")
        _positive(radius, "capture_radius", allow_units=True)
        EikonalConfig._validate_receivers(selection)
        if not selection["enabled"]:
            raise ValueError("Targets require receivers")
        config = RayTargets.__new__(RayTargets)
        config._payload = section
        job = cls(str(data["name"]), simulation, config)
        job._restore_simulation_overrides(data)
        job._job_id = data.get("job_id")
        job.preserve_task_outputs = data.get("preserve_task_outputs", False)
        return job

    @property
    def output_directory(self) -> Path:
        return self._result_path / self.targets._payload["output"]["directory"]

    @property
    def result_hdf5_file(self) -> Path:
        return self.output_directory / self.targets._payload["output"]["hdf5_file"]

    @property
    def result_manifest_file(self) -> Path:
        return self.output_directory / "manifest.json"

    @property
    def results(self) -> Any:
        from frequensolve.seismic.arrivals import RayArrivals

        return RayArrivals.read(self.result_hdf5_file)

    def results_exist(self) -> bool:
        try:
            manifest = json.loads(self.result_manifest_file.read_text())
            with h5py.File(self.result_hdf5_file) as h5:
                phases = self.targets._payload["launch"].get("phases")
                schema = "fs-arrivals-2" if phases else "fs-arrivals-1"
                elastic = self.targets._payload["physics"] == "elastic"
                if elastic:
                    schema = "fs-arrivals-3"
                    if h5["metadata/physics"].asstr()[()] != "elastic":
                        return False
                count = manifest["counts"]["pairs"]
                if phases:
                    count *= len(phases)
                    if count != manifest["counts"]["requests"] or len(
                        h5["phases"]
                    ) != len(phases):
                        return False
                    for index, phase in enumerate(phases, 1):
                        group = h5[f"phases/{index}"]
                        if elastic:
                            mode = phase["mode"]
                            if group["mode"].asstr()[()] != mode:
                                return False
                            for j, event in enumerate(phase["events"], 1):
                                mode = event.get("outgoing", mode)
                                if group[f"events/{j}/outgoing"].asstr()[()] != mode:
                                    return False
                        if group["name"].asstr()[()] != phase["name"] or len(
                            group["events"]
                        ) != len(phase["events"]):
                            return False
                policy = self.targets._payload["launch"].get("discovery")
                if policy is not None:
                    schema = "fs-arrivals-4"
                    d = h5["discovery"]
                    if (
                        h5["metadata/physics"].asstr()[()]
                        != self.targets._payload["physics"]
                    ):
                        return False
                    if any(
                        not np.isclose(d[k][()], v, rtol=1e-12, atol=0)
                        for k, v in policy.items()
                        if k in d or v != {"fold_levels": 0, "max_crossings": 1}.get(k)
                    ):
                        return False
                    if any(
                        d[key].shape != (count,)
                        for key in (
                            "retained",
                            "flags",
                            "candidates",
                            "rejected",
                            "duplicates",
                            "trials",
                        )
                    ):
                        return False
                    fans = len(phases) * len(h5["sources/source_id"])
                    if any(d[key].shape != (fans,) for key in ("fan_rays", "folds")):
                        return False
                    if "fold_levels" in d and any(
                        d[key].shape != (fans,)
                        for key in ("refinements", "fold_rays", "retries", "failures")
                    ):
                        return False
                    count *= policy["max_arrivals"]
                    if ("max_crossings" in d) != ("arrivals/crossing" in h5):
                        return False
                    if "max_crossings" in d and h5["arrivals/crossing"].shape != (
                        count,
                    ):
                        return False
                    if count != manifest["counts"]["slots"] or h5[
                        "arrivals/branch"
                    ].shape != (count,):
                        return False
                return (
                    manifest["schema"] == schema
                    and h5["schema"].asstr()[()] == schema
                    and len(h5["sources/source_id"]) * len(h5["receivers/point_id"])
                    == manifest["counts"]["pairs"]
                    and h5["arrivals/tau"].shape == h5["arrivals/status"].shape
                    and manifest["status"] in ("complete", "partial")
                    and h5["arrivals/status"].shape == (count,)
                )
        except (OSError, ValueError, KeyError, TypeError):
            return False
