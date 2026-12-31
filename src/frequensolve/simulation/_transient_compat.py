"""Deprecated Python scheduling arguments and legacy transient schedule state."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from frequensolve.simulation.time import TimeOutput


def _warn(
    owner: str, names: Iterable[str], replacement: str, *, stacklevel: int
) -> None:
    warnings.warn(
        f"{owner} scheduling arguments {', '.join(sorted(names))} are deprecated. "
        f"{replacement}",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


@dataclass(frozen=True)
class _LegacyTimeOutputOptions:
    write_initial: bool | None = None
    shard_samples: int | None = None
    rate_operator: bool | None = None


_TIME_OUTPUT_ARGS = ("write_initial", "shard_samples", "rate_operator")
_TIME_OUTPUT_REPLACEMENT = (
    "Use times to select specific samples and set shard_samples and "
    "rate_operator on TraceOutput."
)


class _LegacyTimeOutputAPI:
    _legacy: _LegacyTimeOutputOptions

    def __getattr__(self, name: str) -> Any:
        if name not in _TIME_OUTPUT_ARGS:
            raise AttributeError(name)
        _warn("TimeOutput", [name], _TIME_OUTPUT_REPLACEMENT, stacklevel=3)
        return getattr(self._legacy, name)


def _deprecated_time_output_options(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> _LegacyTimeOutputOptions:
    if len(args) > len(_TIME_OUTPUT_ARGS):
        raise TypeError("TimeOutput accepts at most six positional arguments")
    options = dict(zip(_TIME_OUTPUT_ARGS, args))
    for name, value in kwargs.items():
        if name not in _TIME_OUTPUT_ARGS:
            raise TypeError(f"TimeOutput got an unexpected keyword argument {name!r}")
        if name in options:
            raise TypeError(f"TimeOutput got multiple values for argument {name!r}")
        options[name] = value
    if options:
        _warn(
            "TimeOutput",
            options,
            _TIME_OUTPUT_REPLACEMENT,
            stacklevel=4,
        )
    return _LegacyTimeOutputOptions(**options)


_JOB_OUTPUT_ARGS = {
    "output_schedule",
    "trace_schedule",
    "output_stride",
    "write_initial",
}
_JOB_REPLACEMENT = (
    "Set schedule=TimeOutput(...) on VtkOutput, WavefieldOutput, or TraceOutput."
)


class _LegacyTransientJobAPI:
    """Keep deprecated scheduling entry points out of the job implementation."""

    _output_schedule: TimeOutput
    _trace_schedule: TimeOutput | None

    def _configure_legacy_schedules(self, options: dict[str, Any]) -> None:
        from frequensolve.simulation.time import TimeOutput

        saved = options.pop("_saved_schedules", None)
        unknown = options.keys() - _JOB_OUTPUT_ARGS
        if unknown:
            raise TypeError(
                f"TransientJob got an unexpected keyword argument {min(unknown)!r}"
            )
        if options:
            _warn("TransientJob", options, _JOB_REPLACEMENT, stacklevel=4)
        if saved is None:
            output = options.get("output_schedule")
            trace = options.get("trace_schedule")
            stride = options.get("output_stride")
            initial = options.get("write_initial")
            if output is not None and (stride is not None or initial is not None):
                raise ValueError(
                    "Pass output_schedule or output_stride/write_initial, not both"
                )
            if output is None:
                output = TimeOutput.from_fs(
                    {
                        "stride": stride,
                        "write_initial": True if initial is None else initial,
                    }
                )
        else:
            output, trace = saved
        self._output_schedule = _normalized_schedule(output, "output_schedule")
        self._trace_schedule = (
            None if trace is None else _normalized_schedule(trace, "trace_schedule")
        )

    @property
    def output_schedule(self) -> TimeOutput:
        _warn("TransientJob", ["output_schedule"], _JOB_REPLACEMENT, stacklevel=3)
        return self._output_schedule

    @output_schedule.setter
    def output_schedule(self, schedule: TimeOutput) -> None:
        _warn("TransientJob", ["output_schedule"], _JOB_REPLACEMENT, stacklevel=3)
        self._output_schedule = _normalized_schedule(schedule, "output_schedule")

    @property
    def trace_schedule(self) -> TimeOutput | None:
        _warn("TransientJob", ["trace_schedule"], _JOB_REPLACEMENT, stacklevel=3)
        return self._trace_schedule

    @trace_schedule.setter
    def trace_schedule(self, schedule: TimeOutput | None) -> None:
        _warn("TransientJob", ["trace_schedule"], _JOB_REPLACEMENT, stacklevel=3)
        self._trace_schedule = (
            None
            if schedule is None
            else _normalized_schedule(schedule, "trace_schedule")
        )


def _normalized_schedule(schedule: TimeOutput, name: str) -> TimeOutput:
    from frequensolve.simulation.time import TimeOutput

    if not isinstance(schedule, TimeOutput):
        raise TypeError(f"Expected TimeOutput for {name}")
    if schedule._legacy.write_initial is None:
        schedule = TimeOutput.from_fs({**schedule.to_fs(), "write_initial": True})
    return schedule
