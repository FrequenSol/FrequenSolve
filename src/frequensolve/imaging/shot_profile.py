"""Acoustic shot-record migration with native one-way wavefield extrapolation."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np
import xarray as xr

from frequensolve.geometry.grids import _grid_tolerance
from frequensolve.imaging.extended_image import HalfShifts, _index, _numbers, _step
from frequensolve.seismic.trace_conversion import (
    _align_spectrum,
    _ordered_weights,
    _spectral_coordinates,
)


def _survey_axes(value: Any, obs: xr.DataArray, *dims: str) -> Any:
    """Match named survey axes while preserving positional unlabelled input."""
    if not isinstance(value, xr.DataArray):
        return value
    if set(value.dims) != set(dims):
        if set(value.dims).intersection(dims):
            raise ValueError(f"Expected dimensions {dims}")
        return value
    value = value.transpose(*dims)
    for dim in dims:
        if dim == "frequency" or dim not in obs.indexes or dim not in value.indexes:
            continue
        if not value.indexes[dim].equals(obs.indexes[dim]):
            if (
                value.sizes[dim] != obs.sizes[dim]
                or not obs.indexes[dim].is_unique
                or not value.indexes[dim].is_unique
            ):
                raise ValueError(f"Ambiguous {dim} coordinates")
            try:
                value = value.sel({dim: obs.coords[dim]})
            except KeyError as exc:
                raise ValueError(f"Unmatched {dim} coordinates") from exc
    return value


def _samples(coordinates: Any, x: np.ndarray, dx: float, name: str) -> np.ndarray:
    """Convert physical positions to one-based sample numbers without silent snapping."""
    positions = (_numbers(coordinates, "m") - x[0]) / dx
    indices = np.rint(positions)
    if np.any(np.abs(indices - positions) * dx > _grid_tolerance(x, dx)) or np.any(
        (indices < 0) | (indices >= len(x))
    ):
        raise ValueError(f"{name} positions must coincide with the velocity grid")
    return indices.astype(np.int32) + 1


def _complex(values: np.ndarray) -> np.ndarray:
    """Real and imaginary components vary fastest in the native request."""
    a = np.ascontiguousarray(values, dtype=np.complex64)
    if not np.isfinite(a).all():
        raise ValueError("Spectra must be finite")
    return a.view(np.float32).reshape(*a.shape, 2)


@dataclass(kw_only=True)
class ShotProfileJob:
    """Migrate 2D acoustic reflection data on a depth grid with Sauce.

    Pass velocity(z,x) and observations(frequency,source,receiver) as xarray
    DataArrays. Each trace is an ordinary negative-exponent Fourier spectrum.
    Source and receiver positions are on the first depth plane. Supply
    source_x(source), receiver_x(receiver) or receiver_x(source,receiver).
    Use zero traces for missing channels. All positions and horizontal
    half-shifts must lie on the uniform x grid. Depth steps can vary
    except with vertical half-shifts, which need a regular depth grid.

    A unit impulse is the default source. The source spectrum may also be
    given per frequency or per frequency and shot. The real frequency
    weights are applied once. There is no implicit shot or frequency mean.
    The result contains the zero-shift section at every x and gathers at
    the selected midpoints. Lengths, times and frequencies default to SI.
    """

    velocity: xr.DataArray
    observed: xr.DataArray
    source_x: Any
    receiver_x: Any
    midpoints: Any
    shifts: HalfShifts
    signature: Any = None
    weights: Any = None
    padding: int = 0
    references: int = 4

    def _prepare(self, file: Path) -> dict[str, Any]:
        v = self.velocity.transpose("z", "x")
        obs = self.observed.transpose("frequency", "source", "receiver")
        nf, ns, nr = obs.shape
        if not {"x", "z"} <= set(v.coords) or "frequency" not in obs.coords:
            raise ValueError("Provide explicit x, z and frequency coordinates")
        x, z = (_numbers(v.coords[d], "m") for d in ("x", "z"))
        dx = _step(x, "x")
        if dx <= 0 or len(z) < 2 or np.any(np.diff(z) <= 0):
            raise ValueError("Use increasing horizontal and depth coordinates")
        speed = _numbers(v, "m/s")
        if np.any(speed <= 0):
            raise ValueError("Velocity must be positive")
        band = _spectral_coordinates(obs)
        if np.any(band.imag):
            raise ValueError(
                "Shot-profile migration requires undamped spectra (zero Laplace frequency)"
            )
        hz = band.real
        if np.any(hz <= 0) or len(np.unique(hz)) != nf or not ns or not nr:
            raise ValueError("Use distinct positive frequencies and a nonempty survey")
        sx = _samples(_survey_axes(self.source_x, obs, "source"), x, dx, "Source")
        rdims = (
            ("source", "receiver") if np.ndim(self.receiver_x) == 2 else ("receiver",)
        )
        rx = _samples(_survey_axes(self.receiver_x, obs, *rdims), x, dx, "Receiver")
        if rx.shape == (nr,):
            rx = np.broadcast_to(rx, (ns, nr))
        if sx.shape != (ns,) or rx.shape != (ns, nr):
            raise ValueError("Geometry must match the source and receiver axes")
        centers = np.atleast_1d(_samples(self.midpoints, x, dx, "Midpoint"))
        if centers.ndim != 1 or len(np.unique(centers)) != len(centers):
            raise ValueError("Midpoints must be a vector of distinct x coordinates")
        if not isinstance(self.shifts, HalfShifts) or set(self.shifts.dims) - {
            "x",
            "z",
            "time",
        }:
            raise ValueError("Shot-profile gathers support x, z and time half-shifts")
        if not isinstance(self.padding, int) or not 0 <= self.padding <= x.size:
            raise ValueError(
                "Padding must be between zero and the grid width in samples"
            )
        if not isinstance(self.references, int) or not 1 <= self.references <= 32:
            raise ValueError("Choose between 1 and 32 reference slownesses")
        weights = (
            np.ones(nf)
            if self.weights is None
            else _numbers(_ordered_weights(self.weights, hz), "")
        )
        if weights.shape != (nf,):
            raise ValueError("Provide one real weight per frequency")
        signature = _align_spectrum(self.signature, hz, "Source signature")
        sdims = ("frequency", "source") if np.ndim(signature) == 2 else ("frequency",)
        sig = (
            np.ones(nf)
            if signature is None
            else np.asarray(_survey_axes(signature, obs, *sdims))
        )
        if sig.shape == (nf,):
            sig = np.broadcast_to(sig[:, None], (nf, ns))
        if sig.shape != (nf, ns):
            raise ValueError(
                "Expected a source signature per frequency or per frequency and source"
            )
        shifts = self.shifts
        axes = {k: shifts.coords[k].values for k in shifts.dims}
        if not shifts._paired:
            axes = dict(zip(shifts.dims, np.meshgrid(*axes.values(), indexing="ij")))
        zeros = np.zeros(shifts.shape)
        steps = [_index(h, dx, "x") for h in axes.get("x", zeros).ravel()]
        vertical = axes.get("z", zeros).ravel()
        dz = _step(z, "z") if vertical.any() else 0.0
        levels = [_index(h, dz, "z") for h in vertical]
        if any(2 * abs(i) >= len(x) for i in steps) or any(
            2 * abs(i) >= len(z) for i in levels
        ):
            raise ValueError("Half-shift larger than the available support")
        groups, inverse = np.unique(
            np.column_stack((steps, levels)), axis=0, return_inverse=True
        )
        # Unique endpoint pairs let the solver contract the shots once for all time shifts.
        with h5py.File(file, "x") as h:
            h["version"] = np.int32(1)
            h["dx"] = dx
            h["padding"] = np.int32(self.padding)
            h["references"] = np.int32(self.references)
            h["depth"] = z
            h["velocity"] = speed.astype(np.float32)
            h["source"] = sx
            h["receiver"] = rx
            h["frequency"] = hz
            h["signature"] = _complex(sig)
            h["weight"] = weights
            h["records"] = _complex(obs.values)
            h["midpoints"] = centers
            h["half_steps"] = groups[:, 0].astype(np.int32)
            h["depth_steps"] = groups[:, 1].astype(np.int32)
            h["geometry"] = inverse.ravel().astype(np.int32) + 1
            h["half_times"] = shifts._native_times(axes.get("time", zeros).ravel())
        coords: dict[str, Any] = {
            "x": ("x", x, {"units": "m"}),
            "z": ("z", z, {"units": "m"}),
            "midpoint": ("midpoint", x[centers - 1], {"units": "m"}),
        }
        for d in shifts.dims:
            a = shifts.coords[d]
            key = "offset_" + d
            coords[key] = ("offset" if shifts._paired else key, a.values, a.attrs)
        return coords

    def run(
        self,
        solver: str | os.PathLike[str],
        *,
        threads: int = 1,
        scratch: str | os.PathLike[str] | None = None,
    ) -> xr.Dataset:
        """Run a local FFTW-enabled Sauce executable and read its reduced image."""
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        with TemporaryDirectory(prefix="fs-shot-profile-", dir=scratch) as directory:
            request = Path(directory).resolve() / "migration.h5"
            coords = self._prepare(request)
            command = [
                os.fspath(solver),
                "-nthreads",
                str(threads),
                "--shot-profile",
                str(request),
            ]
            subprocess.run(command, check=True)
            with h5py.File(str(request) + ".image.h5", "r") as h:
                image = h["section"][()]
                g = h["gather"][()].transpose(0, 2, 1)
        dims = (
            ("offset",)
            if self.shifts._paired
            else tuple("offset_" + d for d in self.shifts.dims)
        )
        return xr.Dataset(
            {
                "section": (("z", "x"), image),
                "gather": (
                    ("z", "midpoint", *dims),
                    g.reshape(*g.shape[:2], *self.shifts.shape),
                ),
            },
            coords=coords,
            attrs={
                "condition": "pressure_correlation",
                "propagation": "one_way",
                "shot_reduction": "sum",
                "references": self.references,
                "padding": self.padding,
            },
        )

    def _run_split_step(
        self,
        solver: str | os.PathLike[str],
        *,
        reference_slowness: Any,
        samples: Any,
        levels: Any = None,
        dual: Any = None,
        reflectivity: Any = None,
        threads: int = 1,
        scratch: str | os.PathLike[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Experimental sparse split-step action with fixed per-interval reference slowness.

        Return the section, gathers, and optional derivative with respect to s in s/m.
        The paired zero-based indices address the supplied x and z axes. A missing
        depth array requests full columns. A reflectivity seed returns M* M r.
        """
        if self.references != 1 or set(self.shifts.dims) - {"x", "time"}:
            raise ValueError(
                "Split-step requires one reference and horizontal or time shifts"
            )
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("Use a positive thread count")
        if dual is not None and reflectivity is not None:
            raise ValueError("Supply one seed at a time")
        if dual is not None and levels is None:
            raise ValueError("Sparse derivatives require paired depth indices")
        nz, nx = self.velocity.transpose("z", "x").shape
        samples = np.asarray(samples)
        if (
            samples.ndim != 1
            or not samples.size
            or samples.dtype.kind not in "iu"
            or np.any(samples >= nx)
            or np.any(samples < 0)
        ):
            raise ValueError("Expected valid horizontal indices")
        depths = np.zeros(samples.shape, dtype=np.int32)
        if levels is not None:
            levels = np.asarray(levels)
            if (
                levels.shape != samples.shape
                or levels.dtype.kind not in "iu"
                or np.any(levels < 0)
                or np.any(levels >= nz)
            ):
                raise ValueError("Expected one valid depth per horizontal index")
            depths = levels.astype(np.int32) + 1
        ref = _numbers(reference_slowness, "s/m")
        if ref.shape != (nz - 1,) or not np.all(np.isfinite(ref) & (ref > 0)):
            raise ValueError(
                "Supply one positive reference slowness per depth interval"
            )
        shape = (len(samples), *self.shifts.shape)
        seed = None
        if dual is not None:
            seed = np.asarray(dual, dtype=float)
            if seed.shape != shape:
                raise ValueError("Dual must match the sparse image")
            seed = seed.reshape(len(samples), -1).T
        if reflectivity is not None:
            seed = np.asarray(reflectivity, dtype=float)
            if seed.shape != (nz, nx):
                raise ValueError("Reflectivity must have shape (z, x)")
        if seed is not None and not np.isfinite(seed).all():
            raise ValueError("Use a finite seed")
        with TemporaryDirectory(prefix="fs-split-", dir=scratch) as directory:
            request = Path(directory).resolve() / "migration.h5"
            self._prepare(request)
            with h5py.File(request, "r+") as h:
                if not np.array_equal(h["midpoints"][()], np.unique(samples) + 1):
                    raise ValueError("Use the sorted distinct x locations as midpoints")
                radius = np.max(np.abs(h["half_steps"][()]))
                if np.any(samples < radius) or np.any(samples >= nx - radius):
                    raise ValueError("One or more shifts fall outside the mesh")
                h["version"][()] = 2
                h["action"] = np.int32(
                    1 if dual is not None else 2 if reflectivity is not None else 0
                )
                h["reference_slowness"] = ref
                del h["midpoints"]
                h["midpoints"] = samples.astype(np.int32) + 1
                h["levels"] = depths
                if seed is not None:
                    h["seed"] = seed
            subprocess.run(
                [
                    os.fspath(solver),
                    "-nthreads",
                    str(threads),
                    "--shot-profile",
                    str(request),
                ],
                check=True,
            )
            with h5py.File(str(request) + ".image.h5", "r") as h:
                gradient = h["slowness_gradient"][()] if dual is not None else None
                gathers = h["gather"][()].transpose(0, 2, 1).reshape(-1, *shape)
                return (
                    h["section"][()],
                    gathers if levels is None else gathers[0],
                    gradient,
                )
