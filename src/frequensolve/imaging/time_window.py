"""Time windows and passbands of time-domain (transient) misfits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from frequensolve.units import _scalar_in_units, is_quantity

__all__ = ["TimeWindow"]


@dataclass(frozen=True)
class TimeWindow:
    """One closed time interval of a time-domain misfit, with raised-cosine edges.

    Windows apply to every shot and receiver on the simulation clock. The
    misfit sums the window contributions; overlapping windows count twice.

    Args:
        start: Window start, a time quantity or seconds.
        end: Window end, a time quantity or seconds (after ``start``).
        taper: Raised-cosine taper length at each edge, a time quantity or
            seconds; at most half the window length.

    Example:
        >>> im.TimeWindow(0.2 * u.s, 1.8 * u.s, taper=50 * u.ms)
    """

    start: Any
    end: Any
    taper: Any = 0.0

    def __post_init__(self) -> None:
        start = float(_scalar_in_units(self.start, "s", "TimeWindow start"))
        end = float(_scalar_in_units(self.end, "s", "TimeWindow end"))
        taper = float(_scalar_in_units(self.taper, "s", "TimeWindow taper"))
        if not start < end:
            raise ValueError(
                f"TimeWindow end ({end} s) must come after its start ({start} s)"
            )
        # A half-window taper and the endpoints may each be rounded to float32.
        duration = end - start
        half = duration / 2
        # Cancellation amplifies endpoint error for short windows at late times.
        rounding = float(np.finfo(np.float32).eps) * max(abs(start), abs(end))
        slack = min(1.0e-3 * duration, max(1.0e-6 * duration, rounding))
        if not 0.0 <= 2 * taper <= duration + slack:
            raise ValueError(
                f"TimeWindow taper ({taper} s) must lie between zero and half the "
                f"window length ({(end - start) / 2} s)"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "taper", min(taper, half))

    @classmethod
    def from_value(cls, value: Any) -> "TimeWindow":
        """Return ``value`` as a window (a window, mapping or ``(start, end[, taper])``)."""

        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            unknown = sorted(set(value).difference({"start", "end", "taper"}))
            if unknown:
                raise ValueError(f"unsupported TimeWindow key(s): {', '.join(unknown)}")
            return cls(value["start"], value["end"], value.get("taper", 0.0))
        if isinstance(value, (tuple, list)) and len(value) in (2, 3):
            return cls(*value)
        raise TypeError(
            "windows must contain im.TimeWindow(start, end, taper=...) objects"
        )

    def to_fs(self) -> Dict[str, float]:
        """Serialize as one ``control_sensitivities.misfit.windows`` entry (seconds)."""

        return {"start": self.start, "end": self.end, "taper": self.taper}

    def __repr__(self) -> str:
        return f"TimeWindow({self.start:g} s, {self.end:g} s, taper={self.taper:g} s)"


def time_windows(values: Any) -> Optional[Tuple[TimeWindow, ...]]:
    """Normalize ``windows=`` (``None``, one window, or a sequence of windows)."""

    if values is None:
        return None
    if isinstance(values, (TimeWindow, dict)):
        values = [values]
    windows = tuple(TimeWindow.from_value(value) for value in values)
    if not windows:
        raise ValueError(
            "windows must contain at least one TimeWindow; omit it for the full record"
        )
    return windows


def passband_hz(value: Any, name: str = "band") -> Tuple[float, float]:
    """Return a ``(low, high)`` passband in Hz from a frequency quantity or numbers."""

    if is_quantity(value):
        try:
            array = np.asarray(value.to("Hz").magnitude, dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"{name} must have frequency units") from exc
    else:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be a (low, high) pair of frequencies")
        array = np.asarray(
            [
                _scalar_in_units(item, "Hz", name)
                for item in np.asarray(value, dtype=object).reshape(-1)
            ],
            dtype=np.float64,
        )
    array = array.reshape(-1)
    if array.size != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite (low, high) pair of frequencies")
    low, high = float(array[0]), float(array[1])
    if not 0.0 <= low < high:
        raise ValueError(
            f"{name} must be ordered and nonnegative (got {low:g} Hz to {high:g} Hz)"
        )
    return low, high
