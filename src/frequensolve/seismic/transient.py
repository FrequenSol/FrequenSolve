"""Native physical-time receiver and sampled-wavefield output access."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

__all__ = ["TransientDataset"]


def _strings(value: Any) -> Any:
    return [
        v.decode().strip() if isinstance(v, bytes) else str(v).strip()
        for v in np.asarray(value).reshape(-1)
    ]


def _scalar(h5: Any, key: Any) -> Any:
    value = np.asarray(h5[key][()])
    if value.size != 1:
        raise ValueError(f"Expected scalar {key}")
    return value.item()


def _job_receiver_group(job: Any, group: Any) -> Any:
    """Return the job's definition of receiver ``group``, or ``None``."""
    try:
        groups = job.effective_simulation.acquisition.receiver_groups
    except Exception:
        return None
    return next((g for g in groups if g.name == group), None)


def _job_unit_defaults(job: Any) -> Any:
    """Return the default units the job's simulation reads bare numbers in."""
    from frequensolve.units import simulation_unit_defaults

    try:
        simulation = job.effective_simulation
    except Exception:
        simulation = None
    return simulation_unit_defaults(simulation)


# Per-sample shards (fs-time-step-1) and held block shards (fs-time-steps-1),
# whose payloads carry a leading sample axis matching the time_step vector.
_TIME_SCHEMAS = ("fs-time-step-1", "fs-time-steps-1")


class TransientDataset:
    """Committed native time shards, read one requested group at a time.

    Shards hold one sample (``step_<step>.h5``) or a block of consecutive
    scheduled samples (``steps_<first>_<last>.h5``); both read identically.

    ``read(group, steps=[...])`` returns an xarray DataArray with physical
    ``time`` and integer ``step`` coordinates. Dense data use source/component/
    receiver axes; sparse data retain their trace axis and trace-table IDs.
    This reader never reconstructs signals from frequencies or globs payloads.
    """

    def __init__(
        self, job: Any, role: Any, *, result_path: Any = None, task: Any = 1
    ) -> None:
        self.job = job
        self.role = role
        self.result = job.operation_result(result_path=result_path, task=task)
        self._time = job._result_time(self.result)
        self._groups: dict[str, Any] = {}
        self._schedules: dict[str, Any] = {}
        metadata = {
            a.id: a
            for a in self.result.artifacts
            if a.representation == "hdf5_metadata"
        }
        families: dict[str, Any] = {}
        for artifact in self.result.artifacts:
            if artifact.role != role or artifact.schema not in _TIME_SCHEMAS:
                continue
            block = artifact.schema == "fs-time-steps-1"
            if (
                not artifact.path.is_file()
                or artifact.path.stat().st_size != artifact.bytes
            ):
                raise ValueError(f"Missing or truncated time shard: {artifact.path}")
            deps = [metadata[d] for d in artifact.dependencies if d in metadata]
            if len(deps) != 1:
                raise ValueError(
                    "Time shard requires exactly one committed metadata dependency"
                )
            meta = deps[0]
            if not meta.path.is_file() or meta.path.stat().st_size != meta.bytes:
                raise ValueError(f"Missing or truncated time metadata: {meta.path}")
            with h5py.File(artifact.path, "r") as h5:
                if _strings(h5["sample_axis"][()]) != ["time"]:
                    raise ValueError("Expected a physical-time shard")
                if job.n_modes is not None and _scalar(h5, "task_id") != task:
                    raise ValueError("Time shard belongs to a different angular task")
                times: NDArray[np.float64]
                if block:
                    steps = np.asarray(h5["time_step"][()]).reshape(-1)
                    times = np.asarray(h5["time"][()], dtype=float).reshape(-1)
                    if (
                        steps.size == 0
                        or steps.size != times.size
                        or not np.issubdtype(steps.dtype, np.integer)
                        or np.any(np.diff(steps) <= 0)
                    ):
                        raise ValueError("Invalid time block step table")
                    samples = [int(v) for v in steps]
                    name = f"steps_{samples[0]:012d}_{samples[-1]:012d}.h5"
                else:
                    step, time = _scalar(h5, "time_step"), float(_scalar(h5, "time"))
                    if not isinstance(step, int):
                        raise ValueError("Invalid completed time step")
                    samples, times = [step], np.array([time])
                    name = f"step_{step:012d}.h5"
                for step, time in zip(samples, times):
                    if step < 0 or step > self._time.steps:
                        raise ValueError("Invalid completed time step")
                    expected = self._time.start + step * self._time.dt
                    if not np.isfinite(time) or abs(time - expected) > 64 * np.finfo(
                        float
                    ).eps * max(1, abs(expected)):
                        raise ValueError(
                            "Time shard does not match the integration grid"
                        )
                reference = _strings(h5["trace_metadata_file"][()])
                if reference != [meta.relative_path]:
                    raise ValueError(
                        "Time shard metadata reference differs from its committed dependency"
                    )
                if artifact.path.name != name:
                    raise ValueError(
                        "Time shard filename does not match its completed steps"
                    )
            rows = families.setdefault(meta.id, {"metadata": meta, "steps": {}})
            for index, step in enumerate(samples):
                if step in rows["steps"]:
                    raise ValueError("Duplicate output for a completed time step")
                rows["steps"][step] = (artifact.path, index if block else None)
        traces = role == "simulated_traces"
        requests = job._request_schedules(job.effective_simulation.acquisition)[
            "receivers" if traces else "wavefields"
        ]
        default_schedule = (
            (job._trace_schedule or job._output_schedule)
            if traces
            else job._output_schedule
        )
        try:
            first_step = job.restart_step(task)
        except FileNotFoundError:
            # Without the removed checkpoint copy, the committed series starts
            # at the restart step; coverage from there on is still required.
            first_step = min(
                (step for family in families.values() for step in family["steps"]),
                default=0,
            )
        all_steps: set[int] = set()
        for family in families.values():
            with h5py.File(family["metadata"].path, "r") as h5:
                base = "survey/receiver_groups/_catalog/"
                names = _strings(h5[base + "group_name"][()])
                paths = _strings(h5[base + "dataset_path"][()])
                if len(names) != len(paths):
                    raise ValueError("Invalid time-output group catalog")
                for name, path in zip(names, paths):
                    schedule = requests.get(name, default_schedule)
                    expected = {
                        s
                        for s in schedule.steps(self._time, legacy=name not in requests)
                        if s >= first_step
                    }
                    if set(family["steps"]) != expected:
                        raise ValueError(
                            f"Committed time output does not cover the requested schedule for {name!r}"
                        )
                    all_steps.update(expected)
                    if name in self._groups:
                        raise ValueError(f"Ambiguous time-output group: {name}")
                    self._groups[name] = (family, path)
                    self._schedules[name] = schedule
        for name, schedule in requests.items():
            if name not in self._groups and np.any(
                schedule.steps(self._time) >= first_step
            ):
                raise ValueError(f"Missing committed time output for {name!r}")
        if not self._groups:
            raise ValueError("No committed time outputs for this family")
        self.steps = np.array(sorted(all_steps), dtype=np.int64)
        self.times = self._time.start + self.steps * self._time.dt

    @property
    def groups(self) -> Any:
        """Available receiver or wavefield group names."""
        return tuple(self._groups)

    def read(self, group: Any, *, steps: Any = None) -> Any:
        """Read one group and optional completed steps as a physical xarray."""
        import xarray as xr

        from frequensolve.seismic.trace_store import (
            TraceStore,
            _receiver_position_coords,
        )

        family, path = self._groups[group]
        selected = (
            np.array(sorted(family["steps"]), dtype=np.int64)
            if steps is None
            else np.asarray(steps)
        )
        if (
            selected.ndim != 1
            or len(selected) == 0
            or any(
                isinstance(s, (bool, np.bool_))
                or not isinstance(s, (int, np.integer))
                or s not in family["steps"]
                for s in selected
            )
        ):
            raise ValueError(
                "steps must be a nonempty sequence of available integer steps"
            )
        arrays = []
        with h5py.File(family["metadata"].path, "r") as meta:
            attrs = meta[path].attrs
            dims = list(reversed(_strings(attrs["dims"])))
            if dims not in (["source", "component", "receiver"], ["trace"]):
                raise ValueError(f"Unsupported transient payload dimensions: {dims}")
            shape = None
            # Read each shard once, then take the requested samples in order.
            wanted: dict[Any, list[Any]] = {}
            for step in selected:
                file, index = family["steps"][int(step)]
                wanted.setdefault(file, []).append(index)
            loaded = {}
            for file, indices in wanted.items():
                with h5py.File(file, "r") as h5:
                    # Real shards say so; older shards hold a zero imaginary plane.
                    real = "value_kind" in h5 and _strings(h5["value_kind"][()]) == [
                        "real"
                    ]
                    if indices[0] is None:
                        loaded[file] = (real, {None: np.asarray(h5[path][()])})
                    else:
                        rows = sorted(set(indices))
                        block = np.asarray(h5[path][rows])
                        loaded[file] = (real, dict(zip(rows, block)))
            for step in selected:
                file, index = family["steps"][int(step)]
                real, samples = loaded[file]
                data = samples[index]
                if not real:
                    if data.ndim != len(dims) + 1 or data.shape[-1] != 2:
                        raise ValueError(
                            "Invalid transient complex-pair storage layout"
                        )
                    if np.any(data[..., 1] != 0):
                        raise ValueError("Native time output must be finite and real")
                    data = data[..., 0]
                elif data.ndim != len(dims):
                    raise ValueError("Invalid transient real storage layout")
                if shape is not None and data.shape != shape:
                    raise ValueError("Transient group shape changed between steps")
                shape = data.shape
                if not np.isfinite(data).all():
                    raise ValueError("Native time output must be finite and real")
                arrays.append(data)
            assert shape is not None
            coords: dict[str, Any] = dict(
                TraceStore._trace_coordinates(meta, meta[path], group, dims, shape)
            )
            coords.update(
                time=_schedule_times(self._schedules.get(group), self._time, selected),
                step=("time", selected.astype(np.int64)),
            )
            output = xr.DataArray(
                np.stack(arrays), dims=["time", *dims], coords=coords, name=group
            )
            for key in ("units", "dimension"):
                source_key = key
                if key == "units" and key not in attrs:
                    source_key = "value_convention_primal_units"
                if source_key in attrs:
                    values = _strings(attrs[source_key])
                    if key == "units" and values and len(set(values)) == 1:
                        # One unit for every component, as frequency traces report it.
                        output.attrs["units"] = values[0]
                        continue
                    if "component" in dims and len(values) == output.sizes["component"]:
                        output = output.assign_coords({key: ("component", values)})
                    else:
                        output.attrs[key] = values
            table = f"survey/receiver_groups/{group}/traces"
            if dims == ["trace"] and table in meta:
                for key in ("source_id", "receiver_id", "component", "weight"):
                    if key in meta[table]:
                        values = np.asarray(meta[table][key][()]).reshape(-1)
                        if len(values) != output.sizes["trace"]:
                            raise ValueError(
                                "Sparse trace table does not match payload"
                            )
                        output = output.assign_coords({key: ("trace", values)})
            if "receiver" in dims:
                output = output.assign_coords(
                    _receiver_position_coords(
                        meta,
                        group,
                        output.sizes["receiver"],
                        _job_receiver_group(self.job, group),
                        _job_unit_defaults(self.job),
                    )
                )
                from frequensolve.simulation._acquisition_motion import (
                    receiver_trace_coordinates,
                )

                output = output.assign_coords(
                    receiver_trace_coordinates(self.job, group, output.time)
                )
            output.attrs.update(sample_axis="time", time_units="s")
            output["time"].attrs.update(units="s", long_name="Time")
            return output

    def resolve_source(self, group: Any, source: Any) -> int:
        """Return the source id selected by a source name or id."""
        if not isinstance(source, (str, bytes, np.bytes_)):
            return source
        from frequensolve.seismic.trace_store import _source_names

        family, _ = self._groups[group]
        with h5py.File(family["metadata"].path, "r") as meta:
            return _source_names(meta).resolve(source, group)

    def time_domain(
        self,
        group: Any,
        component: Any = None,
        source: Any = None,
        *,
        steps: Any = None,
    ) -> Any:
        """Read native time samples, optionally selecting dense labels.

        ``source`` may be a source name given to the acquisition or a source id.
        """
        data = self.read(group, steps=steps)
        if not _is_source_label(data, source):
            source = self.resolve_source(group, source)
        selectors = {
            key: value
            for key, value in (("component", component), ("source", source))
            if value is not None
        }
        return data.sel(**selectors)


def _schedule_times(schedule: Any, time: Any, steps: NDArray[Any]) -> NDArray[Any]:
    """Return time labels from the output schedule, not from accumulated steps.

    Steps on an interval grid are labelled ``start + index * interval`` and
    steps of explicit output times take those times, so equal schedules give
    identical labels whatever the integration step. Other steps (stride
    schedules, end points off the grid) are ``start + step * dt``.
    """
    from frequensolve.simulation.time import _grid_integer

    steps = np.asarray(steps, dtype=np.int64)
    labels = time.start + steps * time.dt
    if schedule is None or time.dt is None:
        return labels
    if schedule.times is not None:
        for value in schedule.times:
            ratio = (value - time.start) / time.dt
            if _grid_integer(ratio):
                labels[steps == round(ratio)] = value
    elif schedule.interval is not None:
        ratio = schedule.interval / time.dt
        if _grid_integer(ratio) and round(ratio) >= 1:
            stride = round(ratio)
            on_grid = steps % stride == 0
            labels[on_grid] = (
                time.start + (steps[on_grid] // stride) * schedule.interval
            )
    return labels


def _is_source_label(data: Any, source: Any) -> bool:
    """Whether ``source`` is already one of the gather's dense source labels."""

    if not isinstance(source, str) or "source" not in getattr(data, "coords", {}):
        return False
    return source in np.asarray(data.coords["source"].values).tolist()


@dataclass(frozen=True)
class TransientOutputHandle:
    job: Any
    role: str

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from frequensolve.simulation.jobs.artifacts import (
            TraceOutputHandle,
            WavefieldOutputHandle,
        )

        handle = (
            TraceOutputHandle
            if self.role == "simulated_traces"
            else WavefieldOutputHandle
        )
        return handle(self.job)(*args, **kwargs)

    def open(
        self, upscale: Any = 1, project_path: Any = None, *, mode: Any = None
    ) -> Any:
        """Open committed native samples without a frequency-domain pack step."""
        if upscale != 1:
            raise ValueError("Transient output uses native samples; upscale must be 1")
        result_path = (
            None
            if project_path is None
            else self.job._saved_layout().with_project(project_path).result_dir
        )
        if self.job.n_modes is not None:
            if mode is None:
                return ModalTransientDataset(
                    self.job, self.role, result_path=result_path
                )
            if isinstance(mode, bool) or not isinstance(mode, Integral):
                raise ValueError("mode must be an integer angular order")
            self.job.mode_for_task(mode + 1)
            return TransientDataset(
                self.job, self.role, result_path=result_path, task=mode + 1
            )
        if mode is not None:
            raise ValueError("mode selection requires n_modes on TransientJob")
        return TransientDataset(self.job, self.role, result_path=result_path)


class ModalTransientDataset:
    """One angular task family, reconstructed directly from committed real time samples."""

    def __init__(self, job: Any, role: Any, *, result_path: Any = None) -> None:
        self.job, self.role = job, role
        self.datasets = {
            m: TransientDataset(job, role, result_path=result_path, task=m + 1)
            for m in range(job.n_modes)
        }
        first = self.datasets[0]
        for dataset in self.datasets.values():
            if dataset.groups != first.groups or not np.array_equal(
                dataset.steps, first.steps
            ):
                raise ValueError(
                    "Angular tasks must have identical output groups and time samples"
                )
        self.groups, self.steps, self.times = first.groups, first.steps, first.times

    def read_modes(self, group: Any, *, steps: Any = None) -> Any:
        """Read signed pressure coefficients with an explicit leading mode coordinate."""
        import xarray as xr

        values = self._read(group, steps)
        return xr.concat(
            list(values.values()),
            dim=xr.IndexVariable("mode", list(values)),
            join="exact",
        )

    def _read(self, group: Any, steps: Any) -> Any:
        values = {m: d.read(group, steps=steps) for m, d in self.datasets.items()}
        first = values[0]
        for value in values.values():
            if value.dims != first.dims or not value.coords.equals(first.coords):
                raise ValueError(
                    "Modal sample coordinates and dimensions must match exactly"
                )
        return values

    def read(self, group: Any, *, steps: Any = None, delta_theta: Any = 0.0) -> Any:
        """Reconstruct pressure at receiver-minus-source angle(s).

        ``delta_theta`` takes Pint angles; bare numbers are read in the job
        simulation's default angle (degrees unless its project or simulation
        sets another).
        """
        from frequensolve.seismic.azimuthal import reconstruct_azimuthal_pressure
        from frequensolve.units import using_unit_defaults

        values = self._read(group, steps)
        with using_unit_defaults(_job_unit_defaults(self.job)):
            return reconstruct_azimuthal_pressure(values, delta_theta)

    def time_domain(
        self,
        group: Any,
        component: Any = None,
        source: Any = None,
        *,
        steps: Any = None,
        delta_theta: Any = 0.0,
    ) -> Any:
        data = self.read(group, steps=steps, delta_theta=delta_theta)
        if not _is_source_label(data, source):
            source = self.datasets[0].resolve_source(group, source)
        return data.sel(
            **{
                k: v
                for k, v in (("component", component), ("source", source))
                if v is not None
            }
        )
