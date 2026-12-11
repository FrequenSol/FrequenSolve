"""JSON and TOML encoders for FrequenSolve objects."""

import json
import math
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    import toml
except ImportError:
    toml = None


_SMALLEST_NORMAL = sys.float_info.min
# Lists at least this long are screened as one NumPy array; shorter ones are
# walked element by element.
_VECTOR_SCREEN_LENGTH = 32


def _has_subnormal(values: np.ndarray) -> bool:
    magnitude = np.abs(values)
    return bool(np.any((magnitude > 0.0) & (magnitude < _SMALLEST_NORMAL)))


def flush_subnormal_floats(value: Any) -> Any:
    """Return ``value`` with subnormal floats replaced by zero of the same sign.

    Sauce reads solver inputs with flush-to-zero arithmetic on some builds, so
    a subnormal double in a saved file is read as a signed zero there and as
    itself elsewhere. Writing the zero keeps every build reading the same
    value, and keeps the expanded simulation Sauce fingerprints equal to the
    SDK's digest of it. Containers without subnormals are returned unchanged
    (not copied).
    """

    kind = type(value)
    if kind is dict:
        flushed = None
        for key, item in value.items():
            new = flush_subnormal_floats(item)
            if new is not item:
                if flushed is None:
                    flushed = dict(value)
                flushed[key] = new
        return value if flushed is None else flushed
    if kind is list or kind is tuple:
        if len(value) >= _VECTOR_SCREEN_LENGTH and type(value[0]) in (
            float,
            int,
            list,
        ):
            try:
                screened = np.array(value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                if not _has_subnormal(screened):
                    return value
        flushed_items = None
        for index, item in enumerate(value):
            new = flush_subnormal_floats(item)
            if new is not item:
                if flushed_items is None:
                    flushed_items = list(value)
                flushed_items[index] = new
        return value if flushed_items is None else flushed_items
    if kind is float or isinstance(value, float):
        if value != 0.0 and -_SMALLEST_NORMAL < value < _SMALLEST_NORMAL:
            return math.copysign(0.0, value)
    return value


class CustomJSONEncoder(json.JSONEncoder):
    """JSON encoder for FrequenSolve serialization helpers.

    Subnormal floats are written as signed zeros; see
    :func:`flush_subnormal_floats`.
    """

    def iterencode(self, o: Any, _one_shot: bool = False) -> Iterator[str]:
        """Encode ``o`` after flushing subnormal floats to signed zeros."""

        return super().iterencode(flush_subnormal_floats(o), _one_shot)

    def default(self, obj):
        """Encode FrequenSolve, NumPy, xarray, and path-like values.

        Args:
            obj: Object to encode.

        Returns:
            JSON-compatible representation, or the superclass result for
            unsupported objects.
        """

        from frequensolve.util.mixins import fs_serialize

        serialized = fs_serialize(obj)
        if serialized is not obj:
            return flush_subnormal_floats(serialized)
        return super().default(obj)


if toml is not None:

    class CustomTOMLEncoder(toml.TomlEncoder):
        """TOML encoder for FrequenSolve serialization helpers."""

        def dump_value(self, obj):
            from numpy import bool_, floating, integer, ndarray
            from xarray import DataArray

            if isinstance(obj, (integer, floating, bool_)):
                return obj.item()
            if isinstance(obj, ndarray):
                return obj.tolist()
            if isinstance(obj, DataArray):
                return obj.values.tolist()
            if isinstance(obj, Path):
                return str(obj)
            if hasattr(obj, "tolist"):
                return obj.tolist()
            return str(obj)

else:

    class CustomTOMLEncoder:
        """Placeholder that fails clearly when TOML support is unavailable."""

        def __init__(self, *args, **kwargs):
            raise ImportError("toml is required to use CustomTOMLEncoder")
