"""Extended images from sampled wavefields on named rectilinear coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isclose, prod
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import xarray as xr
from scipy.fft import irfft, next_fast_len, rfft

from frequensolve.geometry.grids import _grid_tolerance, _uniform_step
from frequensolve.seismic.trace_conversion import (
    _ordered_weights,
    _same_time_clock,
    _uniform_time_step,
)
from frequensolve.units import is_quantity, ureg


def _magnitudes(value: Any, unit: str, declared: Any = None) -> np.ndarray:
    """Convert declared units after spatial selection, leaving bare arrays alone."""
    if isinstance(value, xr.DataArray):
        declared = value.attrs.get("units")
        value = value.data
    if is_quantity(value):
        return np.asarray(value.to(unit).magnitude)
    values = np.asarray(value)
    if declared:
        scale = ureg.Quantity(1.0, declared).to(unit).magnitude
        if scale != 1:
            values = values * scale
    return values


def _numbers(values: Any, unit: str) -> np.ndarray:
    if isinstance(values, xr.DataArray):
        unit_name = values.attrs.get("units")
        values = values.data
        if unit_name and not is_quantity(values):
            values = ureg.Quantity(values, unit_name)
    if is_quantity(values):
        values = values.to(unit).magnitude
    if np.iscomplexobj(values):
        raise ValueError("Coordinates and shifts must be real")
    out = np.asarray(values, dtype=float)
    if not out.size or not np.isfinite(out).all():
        raise ValueError("Coordinates and shifts must be nonempty and finite")
    return out


def _unit(axis: str) -> str:
    return "s" if axis == "time" else "m"


def _zero_rows(coord: Any) -> np.ndarray:
    """Accept one rounded zero bin and its repetitions in sparse tuples."""
    x = np.asarray(coord).ravel()
    distinct = np.unique(x)
    if len(distinct) > 1 and not np.any(distinct == 0):
        i = np.argmin(np.abs(distinct))
        gap = np.min(np.abs(np.delete(distinct, i) - distinct[i]))
        if abs(distinct[i]) <= min(
            0.001 * gap, 4 * np.finfo(np.float32).eps * np.max(np.abs(distinct))
        ):
            return np.flatnonzero(x == distinct[i])
    return np.flatnonzero(x == 0)


@dataclass(frozen=True, init=False)
class HalfShifts:
    """Specify half-shifts by field dimension, in metres and seconds.

    Independent coordinates give a product. Coordinates on a shared
    'offset' dimension give paired samples. Omitted shifts are zero.
    Arrays with unit metadata are converted to SI.

    For positive time shifts, sign_convention="receiver_later" pairs the
    source at t-tau with the receiver at t+tau. "source_later" reverses
    the two time shifts. In both cases source and receiver are at x-h and
    x+h, respectively. Output labels retain the requested coordinates.
    """

    dims: tuple[str, ...]
    _columns: tuple[tuple[float, ...], ...]
    _paired: bool
    _labels: tuple[Any, ...] | None
    sign_convention: str

    def __init__(
        self,
        coords: Mapping[str, Any] | None = None,
        *,
        sign_convention: str = "receiver_later",
        **kwargs: Any,
    ):
        if not isinstance(sign_convention, str) or sign_convention not in (
            "receiver_later",
            "source_later",
        ):
            raise ValueError(
                "sign_convention must be 'receiver_later' or 'source_later'"
            )
        object.__setattr__(self, "sign_convention", sign_convention)
        if coords is not None and kwargs:
            raise ValueError("Supply a coordinate mapping or named coordinates")
        axes = kwargs if coords is None else coords
        if isinstance(coords, xr.Coordinates) and "offset" in coords:
            axes = {str(d): v for d, v in coords.items() if d != "offset"}
        if not axes:
            raise ValueError("Specify at least one half-shift coordinate")
        columns = []
        paired = []
        index = None
        for name, value in axes.items():
            if (
                not isinstance(name, str)
                or not name
                or name in {"frequency", "offset", "sign_convention"}
                or name.startswith("offset_")
            ):
                raise ValueError(f"Invalid half-shift dimension {name!r}")
            if isinstance(value, tuple) and value and isinstance(value[0], str):
                if len(value) not in (2, 3) or value[0] not in {name, "offset"}:
                    raise ValueError(f"Use dimension {name!r} or 'offset' for {name}")
                value = xr.DataArray(xr.Variable(*value))
            vector = isinstance(value, xr.DataArray) and value.dims == ("offset",)
            if vector and "offset" in value.coords:
                labels = value.get_index("offset")
                if not labels.is_unique:
                    raise ValueError("Paired offset labels must be unique")
                if index is None:
                    index = labels
                elif not labels.equals(index):
                    order = labels.get_indexer(index)
                    if len(labels) != len(index) or np.any(order < 0):
                        raise ValueError(
                            "Paired offset labels must match across columns"
                        )
                    value = value.isel(offset=order)
            axis = np.atleast_1d(_numbers(value, _unit(name)))
            if axis.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional axis")
            if not vector and len(np.unique(axis)) != len(axis):
                raise ValueError(f"Grid coordinates on {name} must be unique")
            if (
                not vector
                and len(axis) >= 3
                and axis.min() < 0 < axis.max()
                and not np.any(axis == 0)
            ):
                # A floating arange can miss its central zero by several ulps.
                # Only canonicalize a regular grid. Sparse tuples are literal.
                zero = _zero_rows(axis)
                if zero.size:
                    try:
                        _uniform_step(axis, name)
                    except ValueError:
                        pass
                    else:
                        axis = axis.copy()
                        axis[zero] = 0
            columns.append(tuple(axis.tolist()))
            paired.append(vector)
        if any(paired) and (not all(paired) or len(set(map(len, columns))) != 1):
            raise ValueError(
                "Paired coordinates must all share one offset dimension of equal length"
            )
        object.__setattr__(self, "dims", tuple(axes))
        object.__setattr__(self, "_columns", tuple(columns))
        object.__setattr__(self, "_paired", all(paired))
        object.__setattr__(self, "_labels", None if index is None else tuple(index))

    @classmethod
    def offsets(
        cls,
        values: Any,
        *,
        dims: Sequence[str],
        sign_convention: str = "receiver_later",
    ) -> HalfShifts:
        """Evaluate only the given tuples in order, including repeated rows."""
        units = {_unit(d) for d in dims}
        a = _numbers(values, units.pop() if len(units) == 1 else "")
        if (
            isinstance(dims, str)
            or len(set(dims)) != len(dims)
            or a.ndim != 2
            or a.shape[1] != len(dims)
        ):
            raise ValueError(
                "Supply an (n, len(dims)) table with distinct dimension names"
            )
        if (
            isinstance(values, xr.DataArray)
            and values.dims[0] == "offset"
            and "offset" in values.coords
        ):
            return cls(
                {
                    d: xr.DataArray(
                        col, dims="offset", coords={"offset": values["offset"]}
                    )
                    for d, col in zip(dims, a.T)
                },
                sign_convention=sign_convention,
            )
        return cls(
            {d: ("offset", col) for d, col in zip(dims, a.T)},
            sign_convention=sign_convention,
        )

    @classmethod
    def cuts(
        cls,
        coords: Mapping[str, Any] | None = None,
        *,
        sign_convention: str = "receiver_later",
        **kwargs: Any,
    ) -> HalfShifts:
        """Vary one component at a time and include a shared origin only once."""
        grid = cls(coords, sign_convention=sign_convention, **kwargs)
        if grid._paired:
            raise ValueError("Specify independent coordinate vectors for cuts")
        rows: dict[tuple[float, ...], None] = {}
        for i, col in enumerate(grid._columns):
            for v in col:
                row = tuple(v if j == i else 0.0 for j in range(len(grid.dims)))
                rows[row] = None
        return cls.offsets(
            list(rows), dims=grid.dims, sign_convention=grid.sign_convention
        )

    def _native_times(self, tau: np.ndarray) -> np.ndarray:
        """Encode signed SI delays once before evaluating or sending them to Sauce."""
        return tau if self.sign_convention == "receiver_later" else -tau

    def _attrs(self, name: str) -> dict[str, str]:
        attrs = {"units": _unit(name)}
        if name == "time":
            attrs["sign_convention"] = self.sign_convention
        return attrs

    @property
    def shape(self) -> tuple[int, ...]:
        """Trailing dimensions of the image, excluding midpoint coordinates."""
        return tuple(map(len, self._columns[:1] if self._paired else self._columns))

    @property
    def coords(self) -> xr.Coordinates:
        """A copy of the half-shift coordinates in SI units."""
        coords: dict[str, Any] = {
            d: ("offset" if self._paired else d, np.array(c), self._attrs(d))
            for d, c in zip(self.dims, self._columns)
        }
        if self._labels is not None:
            coords["offset"] = ("offset", list(self._labels))
        return xr.Coordinates(coords)

    def _groups(self) -> Iterator[tuple[dict[str, float], np.ndarray, Any]]:
        # Group lags by spatial displacement. Never expand a dense shift grid
        # into a tuple table, or sparse tuples into a Cartesian product.
        if self._paired:
            groups: dict[tuple[float, ...], list[int]] = {}
            for j, row in enumerate(zip(*self._columns)):
                key = tuple(v for n, v in zip(self.dims, row) if n != "time")
                groups.setdefault(key, []).append(j)
            spatial = [n for n in self.dims if n != "time"]
            tau = (
                np.asarray(self._columns[self.dims.index("time")])
                if "time" in self.dims
                else np.zeros(self.shape[0])
            )
            for key, indices in groups.items():
                yield dict(zip(spatial, key)), self._native_times(tau[indices]), indices
            return
        axes = dict(zip(self.dims, self._columns))
        tau = self._native_times(np.asarray(axes.pop("time", (0.0,))))
        for multi in product(*(range(len(col)) for col in axes.values())):
            cells = dict(zip(axes, multi))
            space = {n: axes[n][j] for n, j in cells.items()}
            idx = tuple(cells.get(n, slice(None)) for n in self.dims)
            yield space, tau, idx


def _coordinate(field: xr.DataArray, name: str) -> np.ndarray:
    """Convert physical coordinates to SI without changing output midpoint labels."""
    if name not in field.coords:
        raise ValueError(f"Missing coordinate values for {name}")
    coord = field.coords[name]
    unit = {"time": "s", "frequency": "Hz"}.get(name, "m")
    scale = ureg.Quantity(1, coord.attrs.get("units") or unit).to(unit).magnitude
    return _numbers(coord.values, unit) * scale


def _same_grid(left: np.ndarray, right: np.ndarray) -> bool:
    """Allow unit conversion roundoff up to a small fraction of one cell."""
    if left.shape != right.shape:
        return False
    spacing = abs(left[1] - left[0]) if left.size > 1 else 0.0
    return bool(np.allclose(left, right, rtol=0, atol=_grid_tolerance(left, spacing)))


def _laplace(field: xr.DataArray) -> np.ndarray:
    """Match the SDK convention of zero damping when the coordinate is absent."""
    if "laplace" not in field.coords:
        return np.zeros(field.sizes["frequency"])
    values = field.coords["laplace"]
    if values.dims not in ((), ("frequency",)):
        raise ValueError("Expected one Laplace damping value per frequency")
    return np.broadcast_to(_numbers(values, "Hz"), (field.sizes["frequency"],))


def _step(x: np.ndarray, name: str) -> float:
    if len(x) == 1:
        return 0.0
    return _uniform_step(x, name)


def _midpoint_labels(axis: xr.DataArray, labels: Any) -> Any:
    """Convert physical labels to the grid unit. A slice step counts cells."""
    unit = axis.attrs.get("units") or "m"
    x = axis.values

    def snap(values: np.ndarray) -> np.ndarray:
        step = (x[-1] - x[0]) / (x.size - 1) if x.size > 1 else 0.0
        nearest = np.zeros_like(values, dtype=int)
        if step:
            nearest = np.clip(np.rint((values - x[0]) / step), 0, x.size - 1).astype(
                int
            )
        point = x[nearest]
        return np.where(
            np.abs(values - point) <= _grid_tolerance(x, abs(step)), point, values
        )

    if isinstance(labels, slice):

        def endpoint(value: Any) -> Any:
            return None if value is None else snap(_numbers(value, unit)).item()

        return slice(endpoint(labels.start), endpoint(labels.stop), labels.step)
    vector = np.atleast_1d(_numbers(labels, unit))
    if vector.ndim != 1:
        raise ValueError(f"Expected midpoint labels on {axis.name}")
    return snap(vector)


def _same_spectral_axis(a: np.ndarray, b: np.ndarray) -> bool:
    """Accept a rounded coordinate only within its original spectral bin."""
    if np.array_equal(a, b):
        return True
    if a.shape != b.shape:
        return False
    tolerance = np.maximum(np.abs(a), np.abs(b)) * np.finfo(np.float32).eps
    for values in (a, b):
        bins = np.unique(values)
        if len(bins) > 1:
            tolerance = np.minimum(tolerance, 0.25 * np.min(np.diff(bins)))
    return bool(np.all(np.abs(a - b) <= tolerance))


def _index(value: float, step: float, name: str, *, temporal: bool = False) -> int:
    if not value:
        return 0
    if step:
        k = int(round(value / step))
        tolerance = min(0.01, max(1e-5, abs(k) * float(np.finfo(np.float32).eps)))
        if temporal:
            # A rounded sample interval also affects long, integral delays.
            tolerance = min(0.01, max(tolerance, abs(k) * 1e-6))
        if isclose(k, value / step, rel_tol=0, abs_tol=tolerance):
            return k
    raise ValueError(f"{name}={value} does not lie on the sample grid")


def _pairs(
    centers: list[np.ndarray], offsets: list[int], shape: tuple[int, ...], block: int
) -> Iterator[tuple[np.ndarray, tuple, tuple]]:
    lengths = tuple(map(len, centers))
    total = int(np.prod(lengths))
    for start in range(0, total, block):
        rows = np.arange(start, min(start + block, total))
        pos = [c[i] for c, i in zip(centers, np.unravel_index(rows, lengths))]
        valid = np.ones(len(rows), bool)
        for p, off, n in zip(pos, offsets, shape):
            valid &= (p >= abs(off)) & (p < n - abs(off))
        if valid.any():
            left = tuple(p[valid] - off for p, off in zip(pos, offsets))
            right = tuple(p[valid] + off for p, off in zip(pos, offsets))
            yield rows[valid], left, right


def _regions(
    centers: list[np.ndarray],
    offsets: list[int],
    shape: tuple[int, ...],
    block: int,
    contiguous: bool,
) -> Iterator[tuple[tuple, tuple, tuple, tuple]]:
    """Yield output, midpoint and donor indices. Regular windows are views."""
    if not contiguous:
        for rows, left, right in _pairs(centers, offsets, shape, block):
            mid = tuple(p + h for p, h in zip(left, offsets))
            yield (rows,), mid, left, right
        return
    low, high = [], []
    for c, h, n in zip(centers, offsets, shape):
        lo, hi = max(int(c[0]), abs(h)), min(int(c[-1]) + 1, n - abs(h))
        if lo >= hi:
            return
        low.append(lo)
        high.append(hi)
    # Split only where necessary, keeping the innermost axis continuous.
    tile = [1] * len(low)
    for d in reversed(range(len(low))):
        tile[d] = min(high[d] - low[d], block)
        block = max(1, block // tile[d])
    for start in product(*(range(l, u, t) for l, u, t in zip(low, high, tile))):
        region = [(k, min(k + t, u)) for k, u, t in zip(start, high, tile)]
        target = tuple(slice(i - c[0], j - c[0]) for (i, j), c in zip(region, centers))
        mid = tuple(slice(i, j) for i, j in region)
        left = tuple(slice(i - h, j - h) for (i, j), h in zip(region, offsets))
        right = tuple(slice(i + h, j + h) for (i, j), h in zip(region, offsets))
        yield target, mid, left, right


def _pressure_product(a: np.ndarray, b: np.ndarray, delay: int = 0) -> np.ndarray:
    if delay:
        n = max(0, a.shape[-1] - abs(delay))
        i, j = max(-delay, 0), max(delay, 0)
        a, b = a[..., i : i + n], b[..., j : j + n]
    v = np.einsum("...f,...f->...", a.real, b.real, dtype=float)
    if np.iscomplexobj(a) and np.iscomplexobj(b):
        v += np.einsum("...f,...f->...", a.imag, b.imag, dtype=float)
    return v


@dataclass(frozen=True)
class _LagFFT:
    """Linear correlation on a bounded spatial tile, shared by all requested delays."""

    size: int
    indices: np.ndarray
    outside: np.ndarray

    @classmethod
    def for_delays(cls, n: int, delays: list[int]) -> _LagFFT | None:
        # Compare the actual overlapping samples to three transform passes.
        # Widely separated, sparse delays can still be cheaper as direct sums.
        if len(delays) < 32:
            return None
        lags = np.asarray(delays)
        outside = np.abs(lags) >= n
        inside = np.abs(lags[~outside])
        if not inside.size:
            return None
        size = next_fast_len(n + int(inside.max()), real=True)
        if np.sum(n - inside, dtype=np.float64) < 3 * size * np.log2(size):
            return None
        return cls(size, np.where(outside, 0, lags).astype(np.intp), outside)

    def correlate(
        self, x: np.ndarray, y: np.ndarray, *, components: bool = False
    ) -> np.ndarray:
        """Return sum_t x(t) y(t+delay), preserving negative and repeated indices."""
        # For a missing x[p], the overlap includes p at -p <= lag < n-p.
        # All such intervals contain zero, so their union needs only two
        # endpoints. The receiver uses the same test with the opposite lag.
        invalid = None
        for side, samples in enumerate((x, y)):
            missing = ~np.isfinite(samples)
            if not missing.any():
                continue
            if side == 0:
                x = np.where(missing, 0, x)
                lag = self.indices
            else:
                y = np.where(missing, 0, y)
                lag = -self.indices
            if components:
                missing = missing.any(axis=-2)
            n = missing.shape[-1]
            first = np.argmax(missing, axis=-1)[..., None]
            last = n - 1 - np.argmax(missing[..., ::-1], axis=-1)[..., None]
            affected = (
                missing.any(axis=-1)[..., None] & (lag >= -last) & (lag < n - first)
            )
            invalid = affected if invalid is None else invalid | affected
        cross = rfft(np.asarray(x, dtype=float), self.size)
        np.conjugate(cross, out=cross)
        cross *= rfft(np.asarray(y, dtype=float), self.size)
        if components:
            cross = cross.sum(axis=-2)
        values = irfft(cross, self.size, overwrite_x=True)[..., self.indices]
        if invalid is not None:
            values[invalid] = np.nan
        values[..., self.outside] = 0
        return values


# A complex128 phase tile occupies at most 4 MiB. Bound the cross spectrum
# and matrix product independently of the number of requested lags.
_TILE_ELEMENTS = 262144


def _phase_tile(
    frequencies: np.ndarray, tau: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    phase = np.multiply.outer(4j * np.pi * frequencies, tau)
    np.exp(phase, out=phase)
    if weights is not None:
        phase *= weights[:, None]
    return phase


def _sample_tiles(
    shifts: HalfShifts,
    samples: np.ndarray,
    weights: np.ndarray | None,
    dt: float | None,
) -> Iterator[tuple]:
    """Reuse a phase tile across spatial blocks, splitting large lag requests."""
    last_tau = None
    for hvec, tau, index in shifts._groups():
        direct = len(tau) == 1 and tau[0] == 0 and weights is None
        if direct:
            yield hvec, index, slice(None), None, []
            continue
        if dt is not None:
            yield hvec, index, slice(None), None, [
                _index(2 * lag, dt, "2*time", temporal=True) for lag in tau
            ]
            continue
        fits = len(tau) * len(samples) <= _TILE_ELEMENTS
        nf = min(len(samples), _TILE_ELEMENTS)
        nl = max(1, _TILE_ELEMENTS // nf)
        for t in range(0, len(tau), nl):
            lags = slice(t, t + nl)
            if shifts._paired:
                selection = index[lags]
            else:
                selection = tuple(lags if isinstance(i, slice) else i for i in index)
            for f in range(0, len(samples), nf):
                bins = slice(f, f + nf)
                if last_tau is None or not np.array_equal(last_tau, tau):
                    phase = _phase_tile(
                        samples[bins],
                        tau[lags],
                        None if weights is None else weights[bins],
                    )
                    last_tau = tau if fits else None
                yield hvec, selection, bins, phase, []


_AxisWindow = dict[str, slice | np.ndarray]


@dataclass(frozen=True)
class _PointWindow:
    """Sparse paired donors, stored and addressed by their flat spatial index."""

    dims: tuple[str, ...]
    shape: tuple[int, ...]
    rows: np.ndarray

    def select(self, field: xr.DataArray) -> xr.DataArray:
        coords = np.unravel_index(self.rows, self.shape)
        # A shared index dimension tells xarray to gather tuples, not their product.
        index = {
            d: xr.Variable("_donor", idx)
            for d, idx in zip(self.dims, coords)
            if d in field.dims
        }
        return field.isel(index)


_Window = _AxisWindow | _PointWindow


def _select_field(field: xr.DataArray, window: _Window, sample: str) -> xr.DataArray:
    if isinstance(window, _PointWindow):
        return window.select(field).transpose("_donor", ..., sample)
    return field.isel(window).transpose(*window, ..., sample)


def _paired_windows(
    dims: tuple[str, ...],
    centers: list[np.ndarray],
    shape: tuple[int, ...],
    shifts: dict[str, list[int]],
    valid: np.ndarray,
    left: _AxisWindow,
    right: _AxisWindow,
    material: _AxisWindow,
    condition: str,
) -> tuple[_Window, _Window, _Window]:
    """Use a joint gather when axis-wise indexing would expand sparse spatial pairs."""
    if len(shifts) < 2 or not valid.any():
        return left, right, material
    volume = max(_window_size(left, shape), _window_size(right, shape))
    if prod(map(len, centers)) >= volume:
        return left, right, material
    all_offsets = np.zeros((int(valid.sum()), len(dims)), dtype=np.intp)
    for i, d in enumerate(dims):
        if d in shifts:
            all_offsets[:, i] = np.asarray(shifts[d])[valid]
    offsets = np.unique(all_offsets, axis=0)
    # Bound the planning work by the number of rows we would otherwise read.
    # Dense or highly overlapping apertures keep cheap rectangular views.
    if len(offsets) * prod(map(len, centers)) >= volume:
        return left, right, material
    axes = [np.unique(c) for c in centers]
    donors: list[list[np.ndarray]] = [[], []]
    for offset in offsets:
        valid_axes = [
            c[(c >= abs(h)) & (c < n - abs(h))] for c, h, n in zip(axes, offset, shape)
        ]
        for side, sign in enumerate((-1, 1)):
            indices = np.ix_(*(c + sign * h for c, h in zip(valid_axes, offset)))
            donors[side].append(np.ravel_multi_index(indices, shape).ravel())
    a, b = (
        _PointWindow(dims, shape, np.unique(np.concatenate(rows))) for rows in donors
    )
    if condition == "energy:elastic":
        mid = np.ravel_multi_index(np.ix_(*axes), shape).ravel()
        return (
            a,
            b,
            _PointWindow(dims, shape, np.unique(np.concatenate((a.rows, b.rows, mid)))),
        )
    return a, b, material


def _window_size(window: _AxisWindow, shape: tuple[int, ...]) -> int:
    return prod(
        len(range(*idx.indices(n))) if isinstance(idx, slice) else len(idx)
        for idx, n in zip(window.values(), shape)
    )


def _donor_window(centers: np.ndarray, n: int, offsets: set[int]) -> slice | np.ndarray:
    """Union the valid m+h rows, requiring the opposite donor m-h as well."""
    if not offsets:
        return slice(0, 0)
    if np.all(np.diff(centers) == 1):
        # Both clipped endpoints are monotone in h. Merge spans before
        # allocating any row lists, even for a very large dense image.
        spans: list[tuple[int, int]] = []
        for h in sorted(offsets):
            lo = max(int(centers[0]), abs(h)) + h
            hi = min(int(centers[-1]) + 1, n - abs(h)) + h
            if lo >= hi:
                continue
            if spans and lo <= spans[-1][1]:
                spans[-1] = spans[-1][0], hi
            else:
                spans.append((lo, hi))
        if not spans:
            return slice(0, 0)
        if len(spans) == 1:
            return slice(*spans[0])
        return np.concatenate([np.arange(i, j) for i, j in spans])

    halo = max(map(abs, offsets))
    lo = max(0, int(centers.min()) - halo)
    hi = min(n, int(centers.max()) + halo + 1)

    def donors(h: int) -> np.ndarray:
        return centers[(centers >= abs(h)) & (centers < n - abs(h))] + h

    # Avoid a full-grid mask for scattered requests, and avoid a large
    # midpoint-by-offset temporary when many donors overlap.
    if len(centers) * len(offsets) < (hi - lo) // 8:
        return np.unique(np.concatenate([donors(h) for h in offsets]))
    needed = np.zeros(hi - lo, dtype=bool)
    for h in offsets:
        needed[donors(h) - lo] = True
    return slice(lo, hi) if needed.all() else np.flatnonzero(needed) + lo


def _input_windows(
    dims: tuple[str, ...],
    centers: list[np.ndarray],
    field_shape: tuple[int, ...],
    displacements: dict[str, list[int]],
    pairs: int | None,
    condition: str,
) -> tuple[_Window, _Window, _Window]:
    """Gather only contributing source, receiver and static material rows."""
    # A paired offset that is impossible on one axis contributes on none.
    valid = None
    if pairs is not None:
        valid = np.ones(pairs, dtype=bool)
        for d, c, n in zip(dims, centers, field_shape):
            if d in displacements:
                limit = np.minimum(c, n - 1 - c).max()
                valid &= np.abs(displacements[d]) <= limit

    left_window: _AxisWindow = {}
    right_window: _AxisWindow = {}
    material_window: _AxisWindow = {}
    for d, c, n in zip(dims, centers, field_shape):
        offsets_d = displacements.get(d, [0])
        if valid is not None and d in displacements:
            offsets_d = [h for h, keep in zip(offsets_d, valid) if keep]
        shifts_d = set(offsets_d)
        opposite = {-h for h in shifts_d}
        right_window[d] = _donor_window(c, n, shifts_d)
        left_window[d] = (
            right_window[d] if shifts_d == opposite else _donor_window(c, n, opposite)
        )
        if condition != "pressure_correlation":
            # Elastic images must check the solid mask at both endpoints.
            required = (
                shifts_d | opposite | {0} if condition == "energy:elastic" else {0}
            )
            material_window[d] = (
                right_window[d]
                if required == shifts_d
                else _donor_window(c, n, required)
            )

    if valid is not None:
        return _paired_windows(
            dims,
            centers,
            field_shape,
            displacements,
            valid,
            left_window,
            right_window,
            material_window,
            condition,
        )
    return left_window, right_window, material_window


def _packed(indices: tuple, window: _Window) -> tuple:
    """Map a valid tile into compact storage, keeping contiguous tiles as views."""
    if isinstance(window, _PointWindow):
        return (
            np.searchsorted(window.rows, np.ravel_multi_index(indices, window.shape)),
        )
    result: list[slice | np.ndarray] = []
    for index, rows in zip(indices, window.values()):
        if isinstance(index, slice):
            start = (
                index.start - rows.start
                if isinstance(rows, slice)
                else int(np.searchsorted(rows, index.start))
            )
            result.append(slice(start, start + index.stop - index.start))
        else:
            result.append(
                index - rows.start
                if isinstance(rows, slice)
                else np.searchsorted(rows, index)
            )
    return tuple(result)


# Entries are ordered from the outermost donor towards the midpoint. The
# outermost pair determines whether the entire shifted stencil is in bounds.
_Stencil = tuple[tuple[tuple[int, ...], float], ...]


def _stencil(
    dims: tuple[str, ...], steps: dict[str, float], shifts: dict[str, float]
) -> _Stencil:
    """Linear tensor interpolation in grid coordinates at a physical half-shift."""
    choices: list[tuple[tuple[int, float], ...]] = []
    for dim in dims:
        h = shifts.get(dim, 0.0)
        step = steps[dim]
        try:
            choices.append(((_index(h, step, dim), 1.0),))
        except ValueError:
            if not step:
                raise
            cells = h / step
            inner = int(cells)
            outer = inner + (1 if cells > 0 else -1)
            fraction = abs(cells - inner)
            choices.append(((outer, fraction), (inner, 1 - fraction)))
    return tuple(
        (tuple(k for k, _ in row), prod(w for _, w in row)) for row in product(*choices)
    )


def _interpolate(
    field: np.ndarray,
    mid: tuple,
    stencil: _Stencil,
    sign: int,
    window: _Window,
    bins: slice,
) -> np.ndarray:
    """Interpolate the endpoint field before correlation, including complex phase."""
    result = None
    for offsets, weight in stencil:
        indices = tuple(
            (
                slice(c.start + sign * k, c.stop + sign * k)
                if isinstance(c, slice)
                else c + sign * k
            )
            for c, k in zip(mid, offsets)
        )
        samples = field[(*_packed(indices, window), bins)]
        if result is None:
            result = np.multiply(samples, weight, dtype=np.result_type(field, float))
        else:
            result += np.multiply(samples, weight, dtype=result.dtype)
    assert result is not None
    return result


def eiv(
    source: xr.DataArray | xr.Dataset,
    receiver: xr.DataArray | xr.Dataset,
    shifts: HalfShifts,
    *,
    condition: str = "pressure_correlation",
    material: xr.Dataset | Mapping[str, Any] | None = None,
    midpoints: Mapping[str, Any] | None = None,
    weights: Any = None,
    interpolation: str = "exact",
) -> xr.DataArray:
    """Compute an extended image from a shot's co-located sampled fields.

    Select pressure_correlation, isic:acoustic, energy:acoustic or energy:elastic. Pressure
    accepts DataArrays or a Dataset variable named pressure. Labelled pressure
    is converted to Pa and the sample product is reported in Pa². Unlabelled
    pressure paired with a labelled field is assumed to be in Pa. Energy requires
    Datasets with velocity on a labeled component axis, plus pressure or
    stress on a stress_component axis. Energy converts labelled fields and
    material values to Pa, m/s and kg/m³. Bare inputs retain their numerical
    values. Use SI for bare inputs when mixing with labelled data.

    For isic:acoustic, supply source pressure, receiver pressure (frequency)
    or pressure_tt (time), pressure_gradient in both Datasets with labelled
    spatial components, and static midpoint vp and rho. Use undamped spectra.
    The signed image is the negative sum of source pressure times receiver
    acceleration divided by vp squared and the gradient dot product, all
    divided by rho. Derivatives must refer to the original wavefields.

    Fields share spatial coordinates and one time or frequency axis.
    Supply the receiver field in forward physical time. Conjugate spectra
    from a reciprocal time-reversed solve once before passing them here.
    By default correlate source(m-h,t-tau) with receiver(m+h,t+tau). The pressure
    product has no derivative factor. Optional real weights multiply
    frequency bins without implicit Fourier normalization.

    Midpoints select labels or inclusive slices before evaluation. Bare labels
    use the field coordinate units. Quantities and labelled arrays are converted
    to those units. A slice stride counts cells. Spatial
    half-shifts must land on grid points by default. For pressure correlation or inverse scattering,
    interpolation="linear" samples each endpoint field separately at
    fractional spatial shifts on a uniform grid. Both endpoints must be in bounds,
    otherwise the image contains NaN. For transient fields the full delay
    must be an integer sample count. Time records are zero outside support.
    """
    if condition == "isic:acoustic":
        from ._eiv_isic import inverse_scattering

        if (
            not isinstance(source, xr.Dataset)
            or not isinstance(receiver, xr.Dataset)
            or material is None
        ):
            raise ValueError(
                "Acoustic inverse scattering requires wavefield Datasets and midpoint material"
            )
        return inverse_scattering(
            source, receiver, shifts, material, midpoints, weights, interpolation
        )
    return _evaluate(
        source, receiver, shifts, condition, material, midpoints, weights, interpolation
    )


def _evaluate(
    source: xr.DataArray | xr.Dataset,
    receiver: xr.DataArray | xr.Dataset,
    shifts: HalfShifts,
    condition: str,
    material: xr.Dataset | Mapping[str, Any] | None,
    midpoints: Mapping[str, Any] | None,
    weights: Any,
    interpolation: str,
    *,
    scalar_units: tuple[str, str] = ("Pa", "Pa"),
    spectral_acceleration: bool = False,
) -> xr.DataArray:
    """Shared scalar and energy gather planner and tiled sample contractions."""
    if interpolation not in ("exact", "linear"):
        raise ValueError("Choose interpolation='exact' or 'linear'")
    if interpolation == "linear" and condition != "pressure_correlation":
        raise ValueError("Linear shift interpolation requires pressure correlation")
    if condition not in ("pressure_correlation", "energy:acoustic", "energy:elastic"):
        raise ValueError(
            "Choose pressure_correlation, isic:acoustic, energy:acoustic or energy:elastic"
        )
    if condition == "pressure_correlation":
        if material is not None:
            raise ValueError("Pressure correlation takes no material")
        for item in (source, receiver):
            if isinstance(item, xr.Dataset) and "pressure" not in item:
                raise ValueError(
                    "A pressure correlation needs pressure in both Datasets"
                )
            if isinstance(item, xr.DataArray) and "component" in item.dims:
                raise ValueError("Select scalar pressure before correlation")
        a0, b0 = (
            f["pressure"] if isinstance(f, xr.Dataset) else f
            for f in (source, receiver)
        )
    else:
        if (
            not isinstance(source, xr.Dataset)
            or not isinstance(receiver, xr.Dataset)
            or material is None
        ):
            raise ValueError("Energy requires wavefield Datasets and midpoint material")
        if "velocity" not in source or "velocity" not in receiver:
            raise ValueError("Both fields require velocity")
        a0, b0 = source.velocity, receiver.velocity
        if "component" not in a0.dims or "component" not in b0.dims:
            raise ValueError("Velocity requires a component axis")
    if set(a0.dims) != set(b0.dims):
        raise ValueError("Fields must have the same dimensions")
    spectral = "frequency" in a0.dims
    sample = "frequency" if spectral else "time"
    dims = tuple(str(d) for d in a0.dims if d not in (sample, "component"))
    if (
        not dims
        or sample not in a0.dims
        or set(dims).intersection(
            {
                "time",
                "frequency",
                "offset",
                "shot",
                "source",
                "mode",
                "stress_component",
            }
        )
        or any(d.startswith("offset_") for d in dims)
    ):
        raise ValueError(
            "Supply a single shot on spatial dimensions and one time or frequency axis"
        )
    if "r" in dims and set(dims).intersection({"x", "y"}):
        raise ValueError("Use a meridional r and z grid without Cartesian x and y")
    if set(shifts.dims) - {"time", *dims}:
        raise ValueError(f"Shift axes {shifts.dims} do not match field axes {dims}")
    select = dict(midpoints or {})
    if set(select) - set(dims):
        raise ValueError(f"Midpoints must select spatial axes {dims}")
    coords: dict[str, Any] = {}
    steps = {}
    centers = []
    for d in dims:
        x = _coordinate(a0, d)
        if not _same_grid(x, _coordinate(b0, d)):
            raise ValueError(f"Fields differ on {d}")
        if d == "r" and x.min() < 0:
            raise ValueError("Radial coordinates must be nonnegative")
        steps[d] = _step(x, d)
        labels = select.get(d, slice(None))
        indices = xr.DataArray(np.arange(len(x)), dims=d, coords={d: a0[d]})
        chosen = indices.sel({d: _midpoint_labels(a0[d], labels)})
        if not chosen.size:
            raise ValueError(f"Empty midpoint selection on {d}")
        centers.append(chosen.values)
        coords[d] = chosen[d]
    samples = _coordinate(a0, sample)
    other = _coordinate(b0, sample)
    dt = None
    if not spectral and len(samples) > 1 and samples.shape == other.shape:
        dt = _uniform_time_step(samples)
        matches = _same_time_clock(
            other[0], _uniform_time_step(other), len(samples), samples[0], dt
        )
    else:
        matches = (
            _same_spectral_axis(samples, other)
            if spectral
            else np.array_equal(samples, other)
        )
    if not matches:
        raise ValueError(f"Fields differ on {sample}")
    w = None
    if spectral:
        damping = _laplace(a0)
        if not _same_spectral_axis(damping, _laplace(b0)):
            raise ValueError("Fields differ on Laplace damping")
        if (
            np.any(damping)
            and "time" in shifts.dims
            and np.any(shifts.coords["time"].values)
        ):
            raise ValueError("Temporal shifts require undamped frequencies")
        w = (
            None
            if weights is None
            else _numbers(_ordered_weights(weights, samples + 1j * damping), "")
        )
        if w is not None and w.shape != samples.shape:
            raise ValueError("Supply one real weight per frequency")
        if spectral_acceleration:
            if np.any(damping):
                raise ValueError("Inverse scattering requires undamped frequencies")
            multiplier = -((2 * np.pi * samples) ** 2)
            w = multiplier if w is None else w * multiplier
    else:
        if weights is not None or np.iscomplexobj(a0) or np.iscomplexobj(b0):
            raise ValueError(
                "Transient images require real fields and no spectral weights"
            )
        if dt is None:
            dt = _step(samples, sample)
    if shifts._labels is not None:
        coords["offset"] = ("offset", list(shifts._labels))
    displacements: dict[str, list[int]] = {}
    for name, col in zip(shifts.dims, shifts._columns):
        coords["offset_" + name] = (
            "offset" if shifts._paired else "offset_" + name,
            np.array(col),
            shifts._attrs(name),
        )
        if name != "time":
            if interpolation == "exact":
                displacements[name] = [_index(h, steps[name], name) for h in col]
        elif dt is not None:
            for lag in col:
                _index(2 * lag, dt, "2*tau", temporal=True)
    trailing = (
        ("offset",) if shifts._paired else tuple("offset_" + d for d in shifts.dims)
    )
    shape = tuple(map(len, centers))
    out = np.full((int(np.prod(shape)), *shifts.shape), np.nan)
    # Compact only sparse axes. Donor validity and offsets always use the
    # original grid indices, even if adjacent loaded rows are far apart.
    contiguous = all(np.all(np.diff(c) == 1) for c in centers)
    field_shape = tuple(a0.sizes[d] for d in dims)
    pairs = shifts.shape[0] if shifts._paired else None
    if interpolation == "linear":
        # Preserve paired sparse reads. For a product, bracket each axis
        # separately instead of enumerating the product of all offsets.
        if shifts._paired:
            displacements = {d: [] for d in dims}
            pairs = 0
            for group, _, _ in shifts._groups():
                for donor, _ in _stencil(dims, steps, group):
                    for d, k in zip(dims, donor):
                        displacements[d].append(k)
                    pairs += 1
        else:
            for d, column in zip(shifts.dims, shifts._columns):
                if d != "time":
                    displacements[d] = [
                        donor[0]
                        for h in column
                        for donor, _ in _stencil((d,), steps, {d: h})
                    ]
    left_window, right_window, material_window = _input_windows(
        dims,
        centers,
        field_shape,
        displacements,
        pairs,
        condition,
    )
    if isinstance(left_window, _PointWindow):
        contiguous = False
    energy = None
    attrs = {}
    if condition == "pressure_correlation":

        def pressure(field: xr.DataArray, window: _Window, target: str) -> np.ndarray:
            selected = _select_field(field, window, sample)
            data = selected.data
            unit = selected.attrs.get("units")
            if unit or is_quantity(data):
                attrs["units"] = "Pa^2"
            return _magnitudes(data, target, unit)

        a, b = pressure(a0, left_window, scalar_units[0]), pressure(
            b0, right_window, scalar_units[1]
        )
    else:
        assert (
            isinstance(source, xr.Dataset)
            and isinstance(receiver, xr.Dataset)
            and material is not None
        )
        from frequensolve.imaging._eiv_energy import Energy

        energy = Energy(
            source,
            receiver,
            material,
            dims,
            sample,
            (left_window, right_window),
            material_window,
            condition == "energy:elastic",
        )
        if energy.units:
            attrs["units"] = energy.units
    view = out.reshape(*shape, *shifts.shape) if contiguous else out
    for hvec, selection, bins, phase, delays in _sample_tiles(shifts, samples, w, dt):
        stencil = _stencil(dims, steps, hvec)
        offsets = list(stencil[0][0])
        lag_fft = _LagFFT.for_delays(len(samples), delays) if delays else None
        if lag_fft is not None:
            components = 1 if energy is None else energy.velocity[0].shape[-2]
            if energy is not None and energy.elastic:
                components = max(components, energy.nnormal)
            block = max(
                1, _TILE_ELEMENTS // max(len(delays), lag_fft.size * components)
            )
        elif phase is None and not delays and contiguous:
            block = _TILE_ELEMENTS
        else:
            width = (
                max(phase.shape)
                if phase is not None
                else max(len(samples), len(delays))
            )
            block = max(1, _TILE_ELEMENTS // width)
        if len(stencil) > 1:
            # Even a zero-delay direct product now needs two temporary fields.
            width = len(range(*bins.indices(len(samples))))
            block = min(block, max(1, _TILE_ELEMENTS // width))
        for target, mid, left, right in _regions(
            centers, offsets, field_shape, block, contiguous
        ):
            mask = None
            if energy is not None:
                mid = _packed(mid, material_window)
                if energy.elastic and not energy.all_solid:
                    mask = (
                        energy.solid[mid]
                        & energy.solid[_packed(left, material_window)]
                        & energy.solid[_packed(right, material_window)]
                    )
            if energy is None:
                if len(stencil) > 1:
                    src = _interpolate(a, mid, stencil, -1, left_window, bins)
                    rec = _interpolate(b, mid, stencil, 1, right_window, bins)
                else:
                    src = a[(*_packed(left, left_window), bins)]
                    rec = b[(*_packed(right, right_window), bins)]
            else:
                left = _packed(left, left_window)
                right = _packed(right, right_window)
            if phase is None and not delays:
                values = (
                    _pressure_product(src, rec)
                    if energy is None
                    else energy.correlate(left, right, mid, mask=mask)
                )[..., None]
            elif phase is not None:
                cross = (
                    np.multiply(src.conj(), rec, dtype=np.complex128)
                    if energy is None
                    else energy.correlate(
                        left, right, mid, mask=mask, spectra=True, bins=bins
                    )
                )
                if phase.shape[1] == 1:
                    values = np.einsum("...j,j->...", cross, phase[:, 0]).real[
                        ..., None
                    ]
                else:
                    values = (cross @ phase).real
            elif lag_fft is not None:
                values = (
                    lag_fft.correlate(src, rec)
                    if energy is None
                    else energy.correlate(left, right, mid, mask=mask, lag_fft=lag_fft)
                )
            else:
                values = np.stack(
                    [
                        (
                            _pressure_product(src, rec, delay)
                            if energy is None
                            else energy.correlate(
                                left, right, mid, mask=mask, delay=delay
                            )
                        )
                        for delay in delays
                    ],
                    axis=-1,
                )
            if shifts._paired:
                if len(selection) == 1:
                    dest = (*target, selection[0])
                    values = values[..., 0]
                elif contiguous:
                    dest = (*target, selection)
                else:
                    dest = np.ix_(target[0], selection)
            else:
                dest = (*target, *selection)
                if "time" not in shifts.dims:
                    values = values[..., 0]
            if bins.start:
                view[dest] += values
            else:
                view[dest] = values
    if interpolation == "linear":
        attrs["spatial_interpolation"] = interpolation
    return xr.DataArray(
        out.reshape(*shape, *shifts.shape),
        dims=(*dims, *trailing),
        coords=coords,
        name=condition,
        attrs=attrs,
    )


def pressure_eiv(
    source: xr.DataArray,
    receiver: xr.DataArray,
    shifts: HalfShifts,
    *,
    midpoints: Mapping[str, Any] | None = None,
    weights: Any = None,
    interpolation: str = "exact",
) -> xr.DataArray:
    """Correlate pressure fields without frequency differentiation."""
    return eiv(
        source,
        receiver,
        shifts,
        midpoints=midpoints,
        weights=weights,
        interpolation=interpolation,
    ).rename("pressure_eiv")
