"""Compare the recorded and target physical acquisition for imaging jobs."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


def check_sources(
    job: Any,
    survey: Any,
    target: Any,
    *,
    transient: bool,
    warned: Optional[set[str]] = None,
) -> bool:
    """Warn on unsafe index pairing and identify unencoded transient inputs."""
    from frequensolve.seismic._source_basis import source_basis
    from frequensolve.solver_warnings import SolverWarning, warn

    def severe(code: str, detail: str) -> None:
        if warned is not None:
            if detail in warned:
                return
            warned.add(detail)
        warn(
            [
                SolverWarning(
                    f"Observed job {job.name!r} {detail}. Traces will be paired by index. "
                    "Check the shot order and weights before interpreting the image or gradient.",
                    code=code,
                    severity="severe",
                )
            ]
        )

    recorded = survey.acquisition
    saved = job.run_state().get("source_basis") if transient else None
    actual = saved or source_basis(recorded)
    expected = source_basis(target.acquisition)
    if actual.get("shots") is None or expected["shots"] is None:
        severe("FS_OBSERVED_SHOTS", "has unverifiable physical shot order")
    elif actual["shots"] != expected["shots"]:
        severe(
            "FS_OBSERVED_SHOTS", "has a different physical shot order, IDs or geometry"
        )

    # Physical traces are intentionally encoded by the target during staging.
    if transient and actual.get("encoding") == "physical":
        return True
    if actual.get("encoding") is None or expected["encoding"] is None:
        severe("FS_OBSERVED_ENCODING", "has an unverifiable source encoding")
    elif actual["encoding"] != expected["encoding"]:
        severe(
            "FS_OBSERVED_ENCODING", "uses a different source encoding from the target"
        )
    elif (
        transient
        and not saved
        and recorded.source_encoding is not None
        and (
            recorded.source_encoding.file is not None
            or (
                recorded.source_encoding.filters is not None
                and recorded.source_encoding.filters.file is not None
            )
        )
    ):
        severe(
            "FS_OBSERVED_ENCODING",
            "has no record of the original external encoding weights",
        )
    return False


def _receiver_order(
    recorded: Any, target: Any, recorded_sim: Any = None, target_sim: Any = None
) -> Optional[np.ndarray]:
    """Return the recorded row for each target point in common physical units."""
    from frequensolve.seismic.receivers import CoordsGrid
    from frequensolve.units import simulation_unit_defaults, ureg, using_unit_defaults

    def positions(group: Any) -> Tuple[Any, np.ndarray]:
        coords = group.coordinates
        points = np.asarray(coords.get(None), dtype=float)
        # Match the solver export, including per-axis and file-supplied units.
        if isinstance(coords, CoordsGrid):
            system, units = coords.grid.system, coords.grid._export_units()
        else:
            system, units = coords.system, coords._payload_units()
        if not isinstance(units, (list, tuple)):
            units = [units] * points.shape[-1]
        axes = [ureg.Quantity(1, unit).to_base_units() for unit in units]
        frame = (system or "global", tuple(axis.units for axis in axes))
        return frame, points * [axis.magnitude for axis in axes]

    with using_unit_defaults(simulation_unit_defaults(recorded_sim)):
        frame, actual = positions(recorded)
    with using_unit_defaults(simulation_unit_defaults(target_sim)):
        expected_frame, expected = positions(target)
    if frame == expected_frame and actual.shape == expected.shape:

        def close(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            # One float32 rounding interval per coordinate, capped at 1 cm
            # for projected coordinates with large absolute eastings.
            tolerance = np.minimum(
                0.01, np.maximum(np.abs(a), np.abs(b)) * np.finfo(np.float32).eps
            )
            return np.abs(a - b) <= np.maximum(1e-9, tolerance)

        if close(actual, expected).all():
            return None
        # Preserve the acquisition order for coincident stations. A permutation
        # is safe only if each output identifies a unique physical station.
        src = np.lexsort(actual.T)
        dst = np.lexsort(expected.T)
        if close(actual[src], expected[dst]).all():
            for points in (actual[src], expected[dst]):
                if np.any(
                    np.all(
                        close(points[1:], points[:-1]),
                        axis=1,
                    )
                ):
                    raise ValueError(
                        f"Ambiguous receiver coordinates in {target.name!r}"
                    )
            order = np.empty_like(src)
            order[dst] = src
            return order
    raise ValueError(
        f"Observed receiver group {target.name!r} has different coordinates"
    )


def align_packed_survey(job: Any, observed: Any, target: Any) -> None:
    """Run dense RTM in the station order of the recorded forward job.

    This only changes the migration job's receiver list. The model, device
    definitions, source order and original packed traces are left intact.
    """
    from frequensolve.seismic.receivers import ReceiverNode
    from frequensolve.solver_warnings import SolverWarning, warn
    from frequensolve.units import simulation_unit_defaults, using_unit_defaults

    survey = observed.effective_simulation
    if survey is target:
        return
    check_sources(observed, survey, target, transient=False)
    groups = target.acquisition.receiver_groups
    recorded = {g.name: g for g in survey.acquisition.receiver_groups}
    overrides = {}
    for group in groups:
        original = recorded.get(group.name)
        if original is None:
            continue
        try:
            order = _receiver_order(original, group, survey, target)
            if order is None:
                continue
            if not (
                isinstance(group.device, ReceiverNode)
                and isinstance(original.device, ReceiverNode)
                and group.output_size == original.output_size == len(order)
            ):
                raise ValueError(
                    "Grouped receiver outputs have no unique station mapping"
                )
        except (ValueError, AttributeError, NotImplementedError, OSError) as error:
            warn(
                [
                    SolverWarning(
                        f"Observed job {observed.name!r}, receiver group {group.name!r}: {error}. Traces will be paired by index. Check the station order before interpreting the image.",
                        code="FS_OBSERVED_RECEIVERS",
                        severity="severe",
                    )
                ]
            )
            continue
        # Locations match uniquely. Reuse the recorded coordinate descriptor,
        # including its file reference and its own unit defaults.
        with using_unit_defaults(simulation_unit_defaults(survey)):
            overrides[group.name] = original.coordinates.to_fs()
    if overrides:
        with using_unit_defaults(simulation_unit_defaults(target)):
            payload = []
            for group in groups:
                entry = group.to_fs()
                if group.name in overrides:
                    entry["coordinates"] = overrides[group.name]
                payload.append(entry)
        job.override_simulation(Acquisition={"receiver_groups": payload})
