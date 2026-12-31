"""Image-domain objectives on finite-element migrations."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import h5py
import numpy as np
import xarray as xr

from frequensolve.geometry.grids import CartesianGrid

from ._extended_result import image_layout, midpoint_layout, open_image
from ._image_axes import align_image
from .extended_image import HalfShifts, _numbers
from .extended_job import ExtendedImageJob


def _columns(values: np.ndarray, shifts: HalfShifts) -> np.ndarray:
    """Convert labeled order to the time-fast order used by the native stack."""
    a = values.reshape(-1, *shifts.shape)
    if shifts._paired:
        a = a[:, [i for _, _, ids in shifts._groups() for i in ids]]
    elif "time" in shifts.dims:
        a = np.moveaxis(a, 1 + shifts.dims.index("time"), -1)
    return a.reshape(len(a), -1).T


def _factor_columns(
    values: np.ndarray, shape: tuple[int, ...], shifts: HalfShifts
) -> np.ndarray:
    """Store singleton point or shift axes for broadcast factors, in native order."""
    a = np.broadcast_to(values, shape)
    spatial = a.ndim - len(shifts.shape)
    if not any(a.strides):
        return np.asarray(a.flat[0]).reshape(1, 1)
    if not any(a.strides[spatial:]):
        return a[(slice(None),) * spatial + (0,) * len(shifts.shape)].reshape(1, -1)
    if not any(a.strides[:spatial]):
        a = a[(0,) * spatial]
    return _columns(a, shifts)


class ImageDomainProblem:
    """Migrate fixed data and differentiate the signed, stacked image.

    Pass an ImagingProblem with direct meshed Vp or solid Vs controls.
    Acoustics correlates pressure. Elastic and coupled surveys correlate
    solid vector displacement, using displacement and water pressure data,
    respectively. The grid and all its depth columns must lie in the solid
    for displacement imaging. The optional contributions argument selects
    "all", "reflections" (opposite vertical directions) or "backscattering"
    (matching directions). This separates directions component by component
    and preserves mode conversions. All three survey types support
    centered stepping, fixed Radau-3 or Radau-7 steps and harmonic imaging.
    Radau needs one CPU rank, full history and unit imaging stride.
    Use free or fixed boundaries for Radau solid sensitivities.
    A common nonpositive imaginary part
    in Hz selects Laplace damping for paired propagation. Supply time samples
    from convert_traces and evaluate the source spectrum at the complex frequencies.
    The receiver transform reverses the damping and Sauce compensates each
    signed lag. Use a Fourier period long enough to avoid circular overlap.
    In frequency mode, spectrum gives one complex incident
    source coefficient per frequency and weights gives the real stack factors.
    They default to unit coefficients and the problem weights (ones if unset).
    Supply the wavelet and positive-frequency quadrature for broadband data.
    For frequency gradients, reuse_background keeps the paired wavefields
    on supported sites until the gradient job finishes. Set it to False
    to recompute them when temporary storage is scarce.
    For centered stepping, imaging_stride retains every Nth endpoint and
    checkpoint_interval replays segments of that many propagation steps
    during differentiation. The controls are differentiated at every step.
    Choose a stride that resolves the signal and divides the step count.
    The Cartesian grid
    specifies image sampling only. State and gradient use the original control
    space. For paired picks pass midpoint DataArrays sharing a cip dimension.
    For centered acoustic images, procs_per_job sets the MPI rank count for
    the image job alone. The forward simulation selects CPU or GPU execution.
    """

    def __init__(
        self,
        problem: Any,
        *,
        grid: CartesianGrid,
        shifts: HalfShifts,
        midpoints: Mapping[str, Any] | None = None,
        spectrum: Any = None,
        weights: Any = None,
        contributions: str = "all",
        imaging_stride: int = 1,
        checkpoint_interval: int | None = None,
        reuse_background: bool = True,
        procs_per_job: int = 1,
    ) -> None:
        from ._transient_problem import TransientImagingProblem, _misfit_payload
        from .controls import MeshParameters
        from .problem import ImagingProblem

        self._frequency = None
        self.reuse_background = bool(reuse_background)
        transient = isinstance(problem, TransientImagingProblem)
        if not transient and not isinstance(problem, ImagingProblem):
            raise ValueError("Use a frequency or transient ImagingProblem")
        if checkpoint_interval is not None and (
            not transient
            or isinstance(checkpoint_interval, bool)
            or not isinstance(checkpoint_interval, (int, np.integer))
            or checkpoint_interval < 1
        ):
            raise ValueError(
                "Use a positive integer checkpoint_interval for transient jobs"
            )
        self.checkpoint_interval = (
            None if checkpoint_interval is None else int(checkpoint_interval)
        )
        method = problem.template.resolved_time.method_name if transient else None
        self._radau = method in {"radau3", "radau7"}
        if transient and not self._radau and method != "central_difference":
            raise ValueError(
                "Image inversion needs central_difference, Radau-3 or Radau-7"
            )
        if self._radau and (checkpoint_interval is not None or imaging_stride != 1):
            raise ValueError(
                "Radau image inversion uses full storage and imaging_stride=1"
            )
        if contributions not in ("all", "reflections", "backscattering"):
            raise ValueError(
                "Use contributions='all', 'reflections' or 'backscattering'"
            )
        self.contributions = contributions
        physics = (
            problem.template.effective_simulation.physics
            if transient
            else problem.simulation.physics
        )
        if (
            isinstance(procs_per_job, bool)
            or not isinstance(procs_per_job, (int, np.integer))
            or procs_per_job < 1
        ):
            raise ValueError("procs_per_job must be a positive integer")
        if procs_per_job > 1 and (
            method != "central_difference" or physics != "acoustic"
        ):
            raise ValueError(
                "Multiple image ranks require centered acoustic propagation"
            )
        self.procs_per_job = int(procs_per_job)
        self._vector = physics in ("elastic", "coupled")
        self._needs_directional_build = self._vector or contributions != "all"
        properties = {"vp", "vs"} if self._vector else {"vp"}
        if any(
            not isinstance(spec, MeshParameters)
            or spec.prop.lower() not in properties
            or spec.transform != "identity"
            for spec in problem.full_space.specs.values()
        ):
            raise ValueError(
                "Use MeshParameters for Vp or solid Vs in image-domain inversion"
            )
        if transient and (
            problem.regularization is not None
            or _misfit_payload(problem.misfit, problem.band)
            != {"comparison": "waveform"}
        ):
            raise ValueError(
                "Image focusing requires unfiltered observations and no native model regularization"
            )
        self.problem = problem
        self.shifts = shifts
        if transient:
            if weights is not None or spectrum is not None:
                raise ValueError(
                    "Transient imaging uses the source and time step of the template"
                )
            template = problem.template
        else:
            from ._frequency_tomography import FrequencyMigration

            self._frequency = FrequencyMigration(problem, spectrum, weights)
            template = self._frequency.template
            weights = self._frequency.weights
        self._migration = ExtendedImageJob.from_forward(
            template,
            weights=weights,
            grid=grid,
            shifts=shifts,
            midpoints=midpoints,
            observed=problem.observed_store if transient else problem.observed_data,
            backpropagate="data",
            imaging_stride=imaging_stride,
        )
        self._migration.contributions = contributions
        if self._vector:
            self._migration.conditions["image"] = "displacement_correlation"
        if transient:
            self._options = self._migration.native_job.simulation_overrides["Solver"][
                "transient_rtm"
            ]
        else:
            assert self._frequency is not None
            self._options = self._frequency.configure(self._migration)
        if contributions != "all":
            self._options["contributions"] = contributions
        _, _, self._shape = midpoint_layout(
            self._migration.coords, self._migration.midpoints
        )
        self.shape = self._shape + shifts.shape

    @property
    def midpoints(self) -> Mapping[str, Any]:
        """Return the selected midpoint coordinates in the image grid units."""
        return copy.deepcopy(self._migration.midpoints)

    def _run(self, v: Any, options: dict[str, Any], gradient: bool = False) -> Any:
        if self._frequency is not None:
            return self._frequency.evaluate(self, v, options, gradient)
        base = self.problem
        catalog = base._solver_catalog()
        if (
            catalog is None
            or not catalog.supports("imaging.transient.tomography")
            or base._route() != "native"
        ):
            raise ValueError(
                "Use a Sauce build advertising imaging.transient.tomography and transient waveform controls"
            )
        if self._radau and not catalog.supports("imaging.transient.tomography.radau"):
            raise ValueError(
                "Use a Sauce build advertising imaging.transient.tomography.radau"
            )
        if (
            self._radau
            and self._vector
            and not catalog.supports("imaging.transient.tomography.radau.vector")
        ):
            raise ValueError(
                "Elastic and coupled Radau imaging require imaging.transient.tomography.radau.vector"
            )
        if self._needs_directional_build and not catalog.supports(
            "imaging.transient.tomography.vector"
        ):
            raise ValueError(
                "Use a Sauce build advertising imaging.transient.tomography.vector"
            )
        if (
            self._options.get("imaging_stride", 1) > 1
            or (gradient and self.checkpoint_interval is not None)
        ) and not catalog.supports("imaging.transient.tomography.replay"):
            raise ValueError(
                "Use a Sauce build advertising imaging.transient.tomography.replay "
                "for subsampling or checkpointed image gradients"
            )
        if gradient and self.checkpoint_interval is not None:
            options = {**options, "checkpoint_interval": self.checkpoint_interval}
        return base._evaluate(
            base._linearization_point(v),
            gradient=gradient,
            imaging={**self._options, "tomography": options},
            image_ranks=self.procs_per_job,
        )

    def read_image(self, lin: Any) -> xr.DataArray:
        """Open the committed signed stack from a previous image or focus evaluation."""
        migration = copy.copy(self._migration)
        migration.native_job = lin.job
        image = open_image(migration, self.problem.site).image
        image.attrs.update(contributions=self.contributions, shot_reduction="sum")
        return image

    def image(self, v: Any = None) -> xr.DataArray:
        """Return the signed stack before applying a focusing penalty."""
        return self.read_image(self._run(v, {"action": "image"}))

    def _samples(self, value: Any, unit: str, *, spatial: bool = False) -> np.ndarray:
        """Order labelled samples on this image before NumPy broadcasting."""
        if not isinstance(value, xr.DataArray) or (
            not value.coords and all(str(d).startswith("dim_") for d in value.dims)
        ):
            return _numbers(value, unit)
        dims, coords, _ = midpoint_layout(
            self._migration.coords, self._migration.midpoints
        )
        if not spatial:
            for axis, coord in self.shifts.coords.items():
                key = "offset" if axis == "offset" else f"offset_{axis}"
                coords[key] = (
                    "offset" if self.shifts._paired else key,
                    coord.values,
                    coord.attrs,
                )
            dims += (
                ("offset",)
                if self.shifts._paired
                else tuple(f"offset_{d}" for d in self.shifts.dims)
            )
        value = align_image(value, dims, xr.Coordinates(coords))
        return _numbers(value, unit).reshape(tuple(value.sizes.get(d, 1) for d in dims))

    def point_spread(self, v: Any = None, *, reflectivity: Any = None) -> xr.DataArray:
        """Demigrate unit spikes or given midpoint amplitudes and remigrate."""
        if self._frequency is not None:
            raise NotImplementedError(
                "Point-spread illumination requires a transient migration"
            )
        if not any(
            all(h == 0 for h in offsets.values())
            for offsets, _, _ in self.shifts._groups()
        ):
            raise ValueError("Include zero spatial shift for point-spread imaging")
        options: dict[str, Any] = {"action": "point_spread"}
        if reflectivity is not None:
            r = self._samples(reflectivity, "", spatial=True)
            if r.shape != self._shape or not np.all(np.isfinite(r)):
                raise ValueError("Supply one finite reflectivity per midpoint")
            options["reflectivity"] = r.ravel().tolist()
        return self.read_image(self._run(v, options))

    def illumination_gain(
        self, v: Any = None, *, stabilization: float = 1e-3
    ) -> np.ndarray:
        """Estimate Yang and Sava (2015) equation 15 on the selected support.

        Apply the zero-lag normal operator to the migrated reflectivity r.
        Return a stabilized ratio r_I r / (r² + epsilon²), scaled to unit
        maximum absolute gain. Epsilon is stabilization times max(abs(r)).
        Freeze this multiplier at the initial state. Use its square for
        objective weights. Sparse picks set reflectivity elsewhere to zero.
        """
        if self._frequency is not None:
            raise NotImplementedError(
                "Illumination gain requires a transient migration"
            )
        if not np.isfinite(stabilization) or stabilization <= 0:
            raise ValueError("Use positive finite stabilization")
        origin = []
        for dim in self.shifts.dims:
            origin.append(self.shifts.coords[dim].values == 0)
        if self.shifts._paired:
            zero = np.logical_and.reduce(origin)
        else:
            zero = origin[0]
            for mask in origin[1:]:
                zero = np.logical_and.outer(zero, mask)
        if np.count_nonzero(zero) != 1:
            raise ValueError("Include exactly one all-zero shift")

        def sample(data: xr.DataArray) -> np.ndarray:
            return data.values[..., zero][..., 0]

        r = sample(self.image(v))
        scale = np.max(np.abs(r))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Empty or invalid zero-shift reflectivity")
        r = r / scale
        response = sample(self.point_spread(v, reflectivity=r))
        gain = response * r / (r * r + stabilization**2)
        peak = np.max(np.abs(gain))
        if not np.isfinite(peak) or peak == 0:
            raise ValueError("Empty or invalid illumination gain")
        return gain / peak

    def illumination(self, v: Any = None, *, sigma: Any = 1.0) -> np.ndarray:
        """Smooth the temporal envelope of the point-spread response in lag samples."""
        from scipy.ndimage import gaussian_filter
        from scipy.signal import hilbert

        if self.shifts._paired or "time" not in self.shifts.dims:
            raise ValueError("Illumination requires a product grid with a time axis")
        for axis in self.shifts.coords.values():
            steps = np.diff(axis.values)
            if steps.size and not np.allclose(steps, steps[0]):
                raise ValueError("Uniform shift sampling is required for smoothing")
        widths = np.broadcast_to(sigma, len(self.shifts.dims))
        if (widths < 0).any() or not np.isfinite(widths).all():
            raise ValueError("Invalid smoothing widths")
        psf = self.point_spread(v)
        valid = np.isfinite(psf.values)
        env = np.abs(
            hilbert(
                np.where(valid, psf.values, 0.0), axis=psf.get_axis_num("offset_time")
            )
        )
        smooth = gaussian_filter(
            env, sigma=(*([0] * len(self._shape)), *widths), mode="constant"
        )
        return np.where(valid, smooth, 0.0)

    def dso(self, reference_speed: Any) -> np.ndarray:
        """Differential semblance distance in metres at a fixed reference speed."""
        v = np.broadcast_to(
            self._samples(reference_speed, "m/s", spatial=True), self._shape
        )
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise ValueError("Reference speed must be positive")
        v = v.reshape(*self._shape, *[1] * len(self.shifts.shape))
        distance = np.zeros(self.shape)
        for i, name in enumerate(self.shifts.dims):
            axis = self.shifts.coords[name]
            shape = [1] * len(self.shifts.shape)
            shape[0 if self.shifts._paired else i] = -1
            a = axis.values.reshape(shape)
            distance += (a * v if name == "time" else a) ** 2
        return np.sqrt(distance)

    def objective(
        self,
        operator: Any,
        *,
        maximize: bool = False,
        weights: Any = 1.0,
        normalize: bool = False,
    ) -> ImageObjective:
        """Freeze a diagonal focusing operator and its nonnegative sample weights.

        The solver sums the shots before squaring. Normalization divides by
        weighted image energy and differentiates that denominator too.
        """
        op = self._samples(operator, "")
        if not np.all(np.isfinite(op)):
            raise ValueError("Use finite operator values")
        w = self._samples(weights, "")
        if w.shape == self._shape:
            w = w.reshape(*self._shape, *[1] * len(self.shifts.shape))
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("Use nonnegative image weights")
        path = self._write_weights((-1 if maximize else 1) * op**2, w)
        return ImageObjective(self, path, bool(normalize))

    def adjoint(self, v: Any, dual: Any) -> Any:
        """Apply the image Jacobian transpose to an arbitrary signed gather."""
        q = self._samples(dual, "")
        if q.shape != self.shape:
            raise ValueError("Image dual must have the requested gather shape")
        path = self._write_weights(q, np.asarray(1.0))
        lin = self._run(v, dict(action="adjoint", weights=str(path)), gradient=True)
        return lin.gradient

    def _write_weights(self, coefficient: np.ndarray, w: np.ndarray) -> Path:
        layout, _ = image_layout(
            self._migration.coords, self._options["extended_image"], 1
        )
        weights = _factor_columns(w, self.shape, self.shifts)
        factors = _factor_columns(coefficient, self.shape, self.shifts)
        path = self.problem.workdir / "image_objectives" / (uuid4().hex + ".h5")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "x") as f:
            f["layout"] = np.asarray(layout, dtype=np.int32)
            f["half_times"] = self._options["extended_image"]["half_times"]
            f["weights"] = weights
            f["coefficient"] = factors
        return path.resolve()


@dataclass(frozen=True)
class ImageObjective:
    """A fixed image penalty evaluated through the parent problem's site."""

    problem: ImageDomainProblem
    weights: Path
    normalize: bool

    def linearize(self, v: Any = None, *, gradient: bool = True) -> Any:
        """Evaluate at v and optionally return the material covector on the original space."""
        return self.problem._run(
            v,
            dict(action="focus", weights=str(self.weights), normalize=self.normalize),
            gradient,
        )

    def value(self, v: Any = None) -> float:
        """Evaluate a line-search trial without storing derivative histories."""
        return self.linearize(v, gradient=False).value

    def value_and_gradient(self, v: Any = None) -> tuple[float, np.ndarray]:
        """Evaluate the objective and flat gradient in the active coordinates."""
        lin = self.linearize(v)
        return lin.value, lin.gradient.values
