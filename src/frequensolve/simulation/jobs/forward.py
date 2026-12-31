"""Forward simulation job classes.

Frequency-domain jobs run an explicit list of frequency or Laplace samples.
Time-domain jobs derive a uniform frequency sweep from ``f_min``/``f_max`` and
either ``df`` or ``T_max`` so the solver can reconstruct time traces.
"""

from __future__ import annotations

import copy
from numbers import Integral
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Union,
    cast,
)

from frequensolve.model.model import ModelBase

if TYPE_CHECKING:
    from xarray import DataArray

    from frequensolve.mesh.patches import PatchSet
    from frequensolve.simulation.simulation import SeismicSimulation
    from frequensolve.simulation.jobs._patches import PatchRunResult
    from frequensolve.simulation.source_motion import SourceMotion
    from frequensolve.simulation.time import TimeFunction

import numpy as np

from frequensolve.simulation.jobs.base import BaseJob, _in_simulation_units
from frequensolve.simulation.outputs import JobOutputs, Output
from frequensolve.simulation.simulation import BaseSimulation
from frequensolve.units import (
    _carry_units,
    _frequencies_in_hz,
    _is_unitless,
    _known,
    _scalar_in_units,
    reading_solver_input,
)
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext

__all__ = [
    "FrequencyDomainJob",
    "TimeDomainJob",
]


def _phase_derivative_order(value: int) -> int:
    """Normalize one public phase-derivative order."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("phase_derivatives must be an integer from 0 to 4")
    order = int(value)
    if not 0 <= order <= 4:
        raise ValueError("phase_derivatives must be an integer from 0 to 4")
    return order


def _reconstruction_method(value: str) -> Literal["standard", "hermite"]:
    method = str(value).lower()
    if method == "standard":
        return "standard"
    if method == "hermite":
        return "hermite"
    raise ValueError("reconstruction must be 'standard' or 'hermite'")


def _supports_gaussian_loads(simulation: Any, overrides: Mapping[str, Any]) -> bool:
    """Return whether a solve accepts automatic Gaussian widths for its sources."""
    return (
        overrides.get("dimension", simulation.dimension) in (2, 3)
        and not overrides.get("axisymmetric", simulation.axisymmetric)
        and overrides.get("physics", simulation.physics)
        in {
            "acoustic",
            "anisotropic_acoustic",
            "elastic",
            "coupled",
            "coupled_aep",
            "poroelastic",
        }
    )


def _gaussian_load(amplitude_ratio: float = 0.99) -> dict[str, Any]:
    """Serialize the automatic Gaussian point-load policy."""
    return {"type": "gaussian", "amplitude_ratio": float(amplitude_ratio)}


class _SpectralForwardJob(BaseJob):
    """Shared spatial loading for individual frequencies and reconstructed traces."""

    point_source: Literal["auto", "dirac"]
    gaussian_amplitude_ratio: float

    @staticmethod
    def _read_point_source(d: dict) -> tuple[Literal["auto", "dirac"], float]:
        # Old forward jobs omitted this policy and used singular point loads.
        policy = d.get("point_source", {"type": "dirac"})
        if (
            not isinstance(policy, dict)
            or policy.get("type") not in ("dirac", "gaussian")
            or policy.keys() - {"type", "amplitude_ratio"}
        ):
            raise ValueError("Invalid frequency-domain point_source policy")
        return (
            "auto" if policy["type"] == "gaussian" else "dirac",
            policy.get("amplitude_ratio", 0.99),
        )

    def _validate_point_source(self) -> None:
        if self.point_source not in ("auto", "dirac"):
            raise ValueError("point_source must be auto or dirac")
        ratio = self.gaussian_amplitude_ratio
        if not isinstance(ratio, (int, float, np.floating)) or not 0 < ratio < 1:
            raise ValueError(
                "gaussian_amplitude_ratio must lie strictly between 0 and 1"
            )

    def _automatic_point_sources(self) -> bool:
        """Limit the policy to Cartesian forward workflows with volume support."""
        self._validate_point_source()
        if self.point_source == "dirac" or self.workflow != "forward":
            return False
        return _supports_gaussian_loads(self.simulation, self.simulation_overrides)

    def _point_source_spec(self) -> Optional[dict[str, Any]]:
        """Return the incident load shared by a forward solve and its migration."""
        if not self._automatic_point_sources():
            return None
        return _gaussian_load(self.gaussian_amplitude_ratio)

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> dict:
        """Apply the same spatial load policy to both kinds of frequency sweep."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        support = self._point_source_spec()
        if support is not None:
            payload["point_source"] = support
        return payload

    @staticmethod
    def _fingerprint_job_payload(
        job_data: dict[str, Any], *, include_frequencies: bool = False
    ) -> dict[str, Any]:
        payload = BaseJob._fingerprint_job_payload(
            job_data, include_frequencies=include_frequencies
        )
        if "point_source" in job_data:
            payload["point_source"] = job_data["point_source"]
        if "patches" in job_data:
            payload["patches"] = job_data["patches"]
        return payload


@register_class
class FrequencyDomainJob(_SpectralForwardJob):
    """Forward job that solves explicitly requested frequency samples.

    With ``reference_model``, local runs solve a second fixed model with the
    same acquisition. Open the job's traces to read the physical difference.
    Both solves use the stationary point loads of the imaging operator.

    Args:
        name: Job name used in project paths and serialized payloads.
        simulation: Simulation object to run.
        f_list: Frequencies in Hz or Pint quantities, such as ``[1 * u.MHz]``.
            Complex values encode Laplace damping in their imaginary component;
            damping is normalized to a negative imaginary value for the solver.
        outputs: Optional output request or output collection.
        k_list: Optional signed physical Fourier wavenumbers for 2.5D jobs.
        k_weights: Optional quadrature weights paired with ``k_list``.
        k_units: Optional units for ``k_list`` and ``k_weights``.
        reference_model: Optional fixed model for differential receiver traces.
        patches: Optional ``PatchSet`` dispatched by ``site.run`` into ordinary
            child jobs. The returned composite exposes ``jobs`` and ``runs``.
        source: Temporal multiplier for one moving physical source. Supply with
            source_motion; ordinary stationary jobs retain their acquisition spectra.
        source_motion: Cartesian path and optional rotations, with quadrature_dt
            in seconds. The job owns compilation without modifying the simulation.
        receiver_times: Recording times, in seconds or as a Pint quantity, at
            which moving receiver groups are sampled. Required when a receiver
            group has ``motion``; read the traces with
            ``result.traces().time_domain(group, component, source)`` or
            :meth:`moving_receiver_trace`. Start an undamped ``f_list`` at
            ``df``; a damped one may start at ``-1j*sigma``.

        phase_derivatives: Highest physical-frequency derivative to compute,
            from zero (the default) through four. A positive value selects the
            solver's ``forward_df`` workflow and includes every derivative from
            first order through the requested order.
        point_source: Use automatic Gaussian widths for Cartesian seismic
            point loads in ordinary forward solves. Pass ``"dirac"`` to retain
            singular loads. Explicit source supports always take precedence.
        gaussian_amplitude_ratio: Nominal amplitude at the shortest wavelength
            for an unbounded Gaussian. The compact taper reduces attenuation.
        source_derivative: Include source frequency dependence (``"total"``,
            default), or hold the source load fixed (``"frozen"``). Use the
            same policy as the imaging comparison for synthetic observations.

    Raises:
        ValueError: If ``phase_derivatives`` is not an integer from zero
            through four.
    """

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        f_list: List[Union[float, complex]],
        outputs: Optional[Union[Output, Iterable[Output], JobOutputs]] = None,
        k_list: Optional[Iterable[float]] = None,
        k_weights: Optional[Iterable[float]] = None,
        k_units: Optional[str] = None,
        phase_derivatives: int = 0,
        *,
        source_derivative: Literal["total", "frozen"] = "total",
        point_source: Literal["auto", "dirac"] = "auto",
        gaussian_amplitude_ratio: float = 0.99,
        preserve_task_outputs: bool = False,
        patches: PatchSet | None = None,
        simulation_overrides: Mapping[str, Any] | None = None,
        source: TimeFunction | None = None,
        source_motion: SourceMotion | None = None,
        receiver_times: Any = None,
        reference_model: Optional[ModelBase] = None,
    ) -> None:
        from frequensolve.simulation.source_motion import SourceMotion, _motion_array
        from frequensolve.simulation.time import TimeFunction

        if (source is None) != (source_motion is None):
            raise ValueError(
                "Frequency source and source_motion must be supplied together"
            )
        if source_motion is not None and (
            not isinstance(source_motion, SourceMotion)
            or not isinstance(source, TimeFunction)
        ):
            raise TypeError("Expected SourceMotion and TimeFunction")
        self.source, self.source_motion = source, source_motion
        self._motion_compilation: tuple[str, dict[str, Any]] | None = None
        self._acquisition_motion_compilation: tuple[str, dict[str, Any]] | None = None
        self.receiver_times = (
            None if receiver_times is None else _motion_array(receiver_times, "s")
        )
        if source_derivative not in {"total", "frozen"}:
            raise ValueError("source_derivative must be total or frozen")
        self.source_derivative = source_derivative
        self.point_source = point_source
        self.gaussian_amplitude_ratio = gaussian_amplitude_ratio
        self._validate_point_source()
        phase_derivatives = _phase_derivative_order(phase_derivatives)
        if patches is not None:
            from frequensolve.mesh.patches import PatchSet

            if not isinstance(patches, PatchSet):
                raise TypeError("patches must be a PatchSet")
            if simulation.mesh is not None and simulation.mesh.root_patch is not None:
                raise ValueError("Patch forward jobs require the parent simulation")
        if reference_model is not None:
            if (
                not isinstance(reference_model, ModelBase)
                or reference_model.dimension != simulation.dimension
            ):
                raise ValueError("Select a reference model of the simulation dimension")
            if patches is not None or source_motion is not None:
                raise ValueError(
                    "Use a fixed acquisition and full survey with a reference model"
                )
        # Differential data must use the same stationary source support as
        # the imaging operator, for both the current and reference surveys.
        if reference_model is not None:
            self.point_source = "dirac"
        self.reference_model = reference_model
        self.patches = patches

        workflow = "forward_df" if phase_derivatives else "forward"
        frequencies = _frequencies_in_hz(f_list)
        if any(isinstance(f, complex) for f in frequencies):
            frequencies = [
                _carry_units(f, complex(f.real, -abs(f.imag))) for f in frequencies
            ]
        super().__init__(
            name=name,
            simulation=simulation,
            workflow=workflow,
            f_list=frequencies,
            outputs=JobOutputs(outputs),
            # BaseJob validates the original shape before normalizing to lists.
            k_list=cast(Optional[List[float]], k_list),
            k_weights=cast(Optional[List[float]], k_weights),
            k_units=k_units,
            preserve_task_outputs=preserve_task_outputs,
            simulation_overrides=(
                {} if simulation_overrides is None else dict(simulation_overrides)
            ),
        )
        self.phase_derivatives: int = phase_derivatives

    @_in_simulation_units
    def _simulation_overrides_payload(self) -> dict:
        # Bare motion paths and receiver coordinates are read in the
        # simulation's default units (its own, its project's, else SI).
        from frequensolve.simulation._acquisition_motion import (
            compile_receivers,
            frequency_sources,
            has_receiver_motion,
            has_source_motion,
        )

        if self.source_motion is not None and has_source_motion(
            cast(
                "SeismicSimulation",
                self._simulation_with_overrides(
                    super()._simulation_overrides_payload()
                ),
            ).acquisition
        ):
            raise ValueError(
                "Use acquisition source motion or job source_motion, not both"
            )
        explicit = self._legacy_motion_overrides_payload()
        a = cast("SeismicSimulation", self.simulation).acquisition
        if not (
            has_source_motion(a) or has_receiver_motion(a) or "Acquisition" in explicit
        ):
            self._acquisition_motion_compilation = None
            return explicit
        sim = cast("SeismicSimulation", self._simulation_with_overrides(explicit))
        a = sim.acquisition
        sources, receivers = has_source_motion(a), has_receiver_motion(a)
        if not (sources or receivers):
            self._acquisition_motion_compilation = None
            return explicit
        if (
            getattr(sim, "axisymmetric")
            or self.k_list is not None
            or self.phase_derivatives
        ):
            raise ValueError(
                "Acquisition motion requires Cartesian frequency jobs without spectral derivatives"
            )
        if sources and self.source_motion is not None:
            raise ValueError(
                "Use acquisition source motion or job source_motion, not both"
            )
        if receivers and self.receiver_times is None:
            raise ValueError("Moving frequency receivers require receiver_times")
        key = self._hash_payload(
            dict(
                acquisition=a.to_fs(),
                physics=sim.physics,
                dimension=sim.dimension,
                length_units=_simulation_length_units(sim),
                receiver_times=(
                    None
                    if self.receiver_times is None
                    else self.receiver_times.tolist()
                ),
            )
        )
        if (
            self._acquisition_motion_compilation is None
            or self._acquisition_motion_compilation[0] != key
        ):
            if sources:
                a = frequency_sources(a, sim.physics, cast(int, sim.dimension))
            if receivers:
                assert self.receiver_times is not None
                a = compile_receivers(
                    a,
                    self.receiver_times,
                    transient=False,
                    dimension=cast(int, sim.dimension),
                    length_units=_simulation_length_units(sim),
                )
            self._acquisition_motion_compilation = (
                key,
                a.to_fs(ExportContext(physics=sim.physics, dimension=sim.dimension)),
            )
        return {
            **explicit,
            "Acquisition": copy.deepcopy(self._acquisition_motion_compilation[1]),
        }

    def moving_receiver_trace(
        self, group: str, component: str, *, source: int = 1, weights: Any = None
    ) -> DataArray:
        """Stream frequency slices into a trace. Weights follow the job's frequency order.

        Default weights need a uniform grid of spacing ``df`` starting at
        ``df`` (the zero-frequency term is treated as zero) or at zero, with
        one shared Laplace damping. A damped grid may start at the regular
        zero-frequency sample ``-1j*sigma``, which keeps the mean of the
        damped trace; undamped grids start at ``df``.
        """
        if self.receiver_times is None:
            raise ValueError("This job has no receiver recording times")
        sim = cast(
            "SeismicSimulation",
            self._simulation_with_overrides(super()._simulation_overrides_payload()),
        )
        if sim.acquisition.receiver_groups[group].motion is None:
            raise ValueError("The requested receiver group is stationary")
        with self.traces.open() as traces:
            return traces.moving_receiver_trace(
                group, component, source=source, weights=weights
            )

    def _legacy_motion_overrides_payload(self) -> dict:
        """Compile job-owned source loads without modifying the shared simulation."""
        explicit = super()._simulation_overrides_payload()
        if (self.source is None) != (self.source_motion is None):
            raise ValueError(
                "Frequency source and source_motion must be supplied together"
            )
        if self.source_motion is None:
            return explicit
        sim = cast("SeismicSimulation", self._simulation_with_overrides(explicit))
        if (
            sim.physics not in {"acoustic", "elastic", "poroelastic"}
            or getattr(sim, "axisymmetric")
            or sim.dimension not in {2, 3}
            or self.k_list is not None
        ):
            raise ValueError(
                "Frequency source motion requires Cartesian acoustic, elastic or poroelastic physics"
            )
        if self.phase_derivatives:
            raise ValueError(
                "Moving-source frequency derivative jobs are not yet qualified"
            )
        if self.source_motion.positions.shape[1] != sim.dimension:
            raise ValueError("SourceMotion dimension must match the simulation")
        assert self.source is not None
        key = self._hash_payload(
            {
                "acquisition": sim.acquisition.to_fs(),
                "physics": sim.physics,
                "motion": self.source_motion.to_fs(),
                "source": self.source.to_fs(),
            }
        )
        if self._motion_compilation is None or self._motion_compilation[0] != key:
            acquisition = self.source_motion.frequency_acquisition(
                sim.acquisition,
                source=self.source,
                physics=sim.physics,
            )
            # Compact O(path samples) data stays job-owned and portable; exporting
            # an HDF5 geometry here would mix storage variants in the base overlay.
            ctx = ExportContext(physics=sim.physics, dimension=sim.dimension)
            self._motion_compilation = key, acquisition.to_fs(ctx)
        result = copy.deepcopy(explicit)
        result["Acquisition"] = copy.deepcopy(self._motion_compilation[1])
        return result

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> dict:
        """Serialize the requested derivative order using Sauce's job contract."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        if self.reference_model is not None:
            payload["reference_model"] = self.reference_model.to_fs(
                ctx.child("reference") if ctx else None
            )
        if self.phase_derivatives:
            payload["derivative_order"] = self.phase_derivatives
            payload["source_derivative"] = self.source_derivative
        if self.patches is not None:
            payload["patches"] = self.patches.to_dict()
        if self.source_motion is not None:
            assert self.source is not None
            payload["source_motion"] = {
                "motion": self.source_motion.to_fs(),
                "source": self.source.to_fs(),
                "base_overrides": super()._simulation_overrides_payload(),
            }
        if self._acquisition_motion_compilation is not None:
            payload["acquisition_motion"] = {
                "base_overrides": super()._simulation_overrides_payload(),
                "receiver_times": (
                    None
                    if self.receiver_times is None
                    else self.receiver_times.tolist()
                ),
            }
        return payload

    def _reference_job(self):
        """Use identical acquisition, solver settings, and frequency samples."""
        if self.reference_model is None:
            raise ValueError("No fixed reference model")
        sim = cast("SeismicSimulation", copy.deepcopy(self.simulation))
        sim.name = f"{sim.name}__{self.name}__reference"
        sim._file = sim._save_path()
        sim.model = copy.deepcopy(self.reference_model)
        return FrequencyDomainJob(
            self.name,
            sim,
            self.f_list,
            outputs=copy.deepcopy(self.outputs),
            k_list=self.k_list,
            k_weights=self.k_weights,
            k_units=self.k_units,
            phase_derivatives=self.phase_derivatives,
            source_derivative=self.source_derivative,
            point_source=self.point_source,
            gaussian_amplitude_ratio=self.gaussian_amplitude_ratio,
            simulation_overrides=copy.deepcopy(self.simulation_overrides),
            receiver_times=self.receiver_times,
        )

    def _run_composite(
        self,
        site: Any,
        *,
        timeout: float | None = None,
        poll_interval: float | None = None,
        check: bool = False,
        **kwargs: Any,
    ) -> PatchRunResult:
        """Prepare valid root selections and run ordinary child jobs through the site."""
        from frequensolve.simulation.jobs._patches import PatchRunResult

        self.save()
        assert self.patches is not None
        prepared = self.patches.prepare(
            cast("SeismicSimulation", self.simulation), self.f_list, site=site
        )
        children = prepared.simulations(name=f"{self.simulation.name}_{self.name}")
        jobs = tuple(
            FrequencyDomainJob(
                self.name,
                child,
                self.f_list,
                outputs=self.outputs,
                k_list=self.k_list,
                k_weights=self.k_weights,
                k_units=self.k_units,
                phase_derivatives=self.phase_derivatives,
                source_derivative=self.source_derivative,
                point_source=self.point_source,
                gaussian_amplitude_ratio=self.gaussian_amplitude_ratio,
                preserve_task_outputs=self.preserve_task_outputs,
                source=self.source,
                source_motion=self.source_motion,
                receiver_times=self.receiver_times,
            )
            for child in children
        )
        runs = tuple(
            site.run(
                job, timeout=timeout, poll_interval=poll_interval, check=check, **kwargs
            )
            for job in jobs
        )
        return PatchRunResult(jobs, runs, prepared)

    @classmethod
    def from_fs(
        cls,
        d: dict,
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> FrequencyDomainJob:
        """Deserialize a saved frequency-domain forward job.

        Args:
            d: Serialized job payload.
            base_path: Optional directory used to resolve relative simulation
                paths.
            project_path: Optional project root used to remap project-relative
                paths.

        Returns:
            Reconstructed ``FrequencyDomainJob``.
        """

        sim = BaseJob._load_simulation_for_job(
            d["simulation"],
            base_path=base_path,
            project_path=project_path or d.get("project_path"),
            source_project=d.get("project_path"),
        )
        f_list = cls._decode_frequencies(d["f_list"])
        workflow = str(d.get("workflow", "forward"))
        phase_derivatives = (
            int(d.get("derivative_order", 1)) if workflow == "forward_df" else 0
        )
        from frequensolve.simulation.source_motion import SourceMotion
        from frequensolve.simulation.time import TimeFunction

        moving = d.get("source_motion")
        acquisition_motion = d.get("acquisition_motion", {})
        point_source, ratio = cls._read_point_source(d)
        job = cls(
            name=d["name"],
            simulation=sim,
            f_list=f_list.tolist(),
            outputs=JobOutputs.from_fs(d.get("Outputs")),
            k_list=d.get("k_list"),
            k_weights=d.get("k_weights"),
            k_units=d.get("k_units"),
            phase_derivatives=phase_derivatives,
            source_derivative=d.get("source_derivative", "total"),
            point_source=point_source,
            gaussian_amplitude_ratio=ratio,
            receiver_times=acquisition_motion.get("receiver_times"),
            reference_model=(
                ModelBase.from_fs(d["reference_model"])
                if "reference_model" in d
                else None
            ),
            source=None if moving is None else TimeFunction.from_fs(moving["source"]),
            source_motion=(
                None if moving is None else SourceMotion.from_fs(moving["motion"])
            ),
            patches=(
                None if d.get("patches") is None else cls._restore_patches(d["patches"])
            ),
        )
        if job.reference_model is not None:
            from frequensolve.simulation.simulation import _bind_property_project_root

            _bind_property_project_root(job.reference_model, job.project_path)
        job._restore_simulation_overrides(d)
        if moving is not None:
            job.simulation_overrides = copy.deepcopy(moving.get("base_overrides", {}))
        if acquisition_motion:
            job.simulation_overrides = copy.deepcopy(
                acquisition_motion["base_overrides"]
            )
        job.preserve_task_outputs = d.get("preserve_task_outputs", False)
        if not isinstance(job.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        job._job_id = d.get("job_id")
        return job

    @staticmethod
    def _restore_patches(payload: dict[str, Any]) -> PatchSet:
        from frequensolve.mesh.patches import PatchSet

        return PatchSet.from_dict(payload)


@register_class
class TimeDomainJob(_SpectralForwardJob):
    """Forward job defined by a uniform frequency sweep for time traces.

    Args:
        name: Job name used in project paths and serialized payloads.
        simulation: Simulation object to run.
        f_max: Maximum frequency in the sweep.
        f_min: Minimum frequency in the sweep. Without damping a zero minimum
            is advanced to the first positive frequency increment. With
            damping the sweep keeps the zero-frequency sample ``-1j*sigma``,
            whose regular solve restores the mean of the damped trace; pass
            ``f_min=df`` to omit it.
        damping_factor: Optional time-domain damping factor converted to a
            Laplace value.
        laplace: Optional explicit Laplace damping value. Mutually exclusive
            with ``damping_factor``.
        df: Frequency spacing. Mutually exclusive with ``T_max``.
        T_max: Time-domain period used to derive ``df`` as ``1 / T_max``.
        outputs: Optional output request or output collection.
        k_list: Optional signed physical Fourier wavenumbers for 2.5D jobs.
        k_weights: Optional quadrature weights paired with ``k_list``.
        k_units: Optional units for ``k_list`` and ``k_weights``.
        reconstruction: Frequency-to-time reconstruction method. ``"standard"``
            preserves the uniform forward sweep. ``"hermite"`` requests
            ``forward_df`` and keeps every ``sample_every``-th frequency.
        sample_every: Positive integer selecting every Nth point on the target
            frequency grid for a Hermite solve. Defaults to four.
        high_frequency_taper: High-frequency continuation width in hertz.
            ``True`` uses one solved-frequency interval and a positive number
            specifies the width explicitly. The continuation uses the simulated
            first derivative at the highest frequency and is available for both
            standard and Hermite reconstruction.
        interpolation_time_shift: Time shift in seconds used to remove a linear
            phase trend before Hermite interpolation and restore it afterward.
        phase_derivatives: Highest physical-frequency derivative to compute,
            from zero through four. Hermite reconstruction and a nonzero
            ``high_frequency_taper`` require at least first order and enable it
            automatically.
        point_source: Use automatic compact Gaussian support for ordinary
            Cartesian seismic sweeps. Use ``"dirac"`` for singular point loads.
            Explicit source supports take precedence. Derivative workflows
            (including Hermite and high-frequency taper) keep their own loads.
        gaussian_amplitude_ratio: Nominal Gaussian transfer at the shortest
            wavelength. The solver sizes the support at each frequency with
            the same mesh frequency floor as ``FrequencyDomainJob``.

    Frequencies (``f_max``, ``f_min``, ``df``, ``laplace`` and
    ``high_frequency_taper``) and times (``T_max`` and ``interpolation_time_shift``)
    accept Pint quantities. Bare numbers use hertz and seconds. If any
    nonzero sweep input lacks units, ``check_units`` reports the generated
    ``f_list``.

    Raises:
        ValueError: If damping options conflict, neither ``df`` nor ``T_max``
            is supplied, spacing is non-positive, or ``f_max`` is not greater
            than ``f_min``, or ``phase_derivatives`` is outside zero through
            four.
    """

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        f_max: float,
        f_min: float = 0.0,
        damping_factor: Optional[float] = None,
        laplace: Optional[float] = None,
        df: Optional[float] = None,
        T_max: Optional[float] = None,
        outputs: Optional[Union[Output, Iterable[Output], JobOutputs]] = None,
        k_list: Optional[Iterable[float]] = None,
        k_weights: Optional[Iterable[float]] = None,
        k_units: Optional[str] = None,
        reconstruction: Literal["standard", "hermite"] = "standard",
        sample_every: Optional[int] = None,
        high_frequency_taper: Union[bool, float] = False,
        interpolation_time_shift: float = 0.0,
        phase_derivatives: int = 0,
        *,
        point_source: Literal["auto", "dirac"] = "auto",
        gaussian_amplitude_ratio: float = 0.99,
        preserve_task_outputs: bool = False,
        simulation_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.point_source = point_source
        self.gaussian_amplitude_ratio = gaussian_amplitude_ratio
        self._validate_point_source()
        if damping_factor is not None and laplace is not None:
            raise ValueError("Specify only one of damping_factor or laplace")
        # The sweep is derived from these inputs, so it has units exactly when
        # each nonzero input that shapes it had units.
        sweep_has_units = not any(
            _is_unitless(value) for value in (f_max, f_min, df, T_max, laplace)
        )
        f_max = _scalar_in_units(f_max, "Hz", "f_max")
        f_min = _scalar_in_units(f_min, "Hz", "f_min")
        if df is not None:
            df = _scalar_in_units(df, "Hz", "df")
        if T_max is not None:
            T_max = _scalar_in_units(T_max, "s", "T_max")
        if laplace is not None:
            laplace = _scalar_in_units(laplace, "Hz", "laplace")
        if T_max is not None:
            if df is not None:
                raise ValueError("Specify only one of df or T_max")
            if T_max <= 0:
                raise ValueError("T_max must be positive")
            df = 1.0 / T_max
        if df is None:
            raise ValueError("TimeDomainJob requires either df or T_max")
        if df <= 0:
            raise ValueError("df must be positive")
        if f_max <= f_min:
            raise ValueError("f_max must be greater than f_min")
        phase_derivatives = _phase_derivative_order(phase_derivatives)
        reconstruction = _reconstruction_method(reconstruction)
        if sample_every is None:
            sample_every = 4 if reconstruction == "hermite" else 1
        if isinstance(sample_every, bool) or not isinstance(sample_every, Integral):
            raise ValueError("sample_every must be an integer of at least one")
        sample_every = int(sample_every)
        if sample_every < 1:
            raise ValueError("sample_every must be an integer of at least one")
        if reconstruction == "standard" and sample_every != 1:
            raise ValueError("sample_every is only used by Hermite reconstruction")
        interpolation_time_shift = float(
            _scalar_in_units(interpolation_time_shift, "s", "interpolation_time_shift")
        )
        if reconstruction == "standard" and interpolation_time_shift != 0.0:
            raise ValueError(
                "interpolation_time_shift is only used by Hermite reconstruction"
            )
        if isinstance(high_frequency_taper, (bool, np.bool_)):
            high_frequency_taper = bool(high_frequency_taper)
        else:
            high_frequency_taper = float(
                _scalar_in_units(high_frequency_taper, "Hz", "high_frequency_taper")
            )
            if high_frequency_taper < 0.0:
                raise ValueError(
                    "high_frequency_taper width must be finite and non-negative"
                )
        if reconstruction == "hermite" or high_frequency_taper:
            phase_derivatives = max(1, phase_derivatives)

        period = 1.0 / df
        if damping_factor is not None:
            if damping_factor < 1.0:
                raise ValueError("damping_factor must be greater than or equal to 1")
            laplace = -np.log(float(damping_factor)) / (2.0 * np.pi * period)

        target_df = float(df)
        laplace = -abs(float(laplace or 0.0))
        # Undamped sweeps skip 0 Hz: the solve is singular and a zero-mean
        # source has no DC content. A damped sweep keeps the regular solve at
        # f = -i*sigma, which carries the mean of the damped trace.
        if f_min == 0.0 and laplace == 0.0:
            f_min = f_min + target_df
        dense_f_list = np.arange(f_min, f_max + target_df / 2, target_df)
        f_list = dense_f_list
        if reconstruction == "hermite":
            f_list = dense_f_list[::sample_every]
            dense_endpoint = dense_f_list[-1]
            if not np.isclose(
                f_list[-1], dense_endpoint, rtol=0.0, atol=target_df * 1.0e-8
            ):
                # Keep every Hermite solve frequency bit-for-bit on the fine
                # target grid. Appending the user-supplied f_max can differ by
                # a few ulps from np.arange's endpoint and breaks exact subset
                # checks even though the physical frequencies are equivalent.
                f_list = np.append(f_list, dense_endpoint)

        if laplace != 0.0:
            f_list = f_list + 1j * laplace

        workflow = "forward_df" if phase_derivatives else "forward"
        super().__init__(
            name=name,
            simulation=simulation,
            workflow=workflow,
            f_list=(
                [_known(f) for f in f_list.tolist()] if sweep_has_units else f_list
            ),
            simulation_overrides=(
                {} if simulation_overrides is None else dict(simulation_overrides)
            ),
            outputs=JobOutputs(outputs),
            k_list=k_list,
            k_weights=k_weights,
            k_units=k_units,
        )
        self.phase_derivatives: int = phase_derivatives
        self.reconstruction: str = reconstruction
        self.sample_every: int = sample_every
        self.target_df: float = target_df
        self.high_frequency_taper: bool = high_frequency_taper
        self.interpolation_time_shift: Optional[float] = interpolation_time_shift

    @property
    def time_reconstruction(self) -> dict:
        """Return the persisted frequency-to-time reconstruction settings."""

        return {
            "method": self.reconstruction,
            "target_df": self.target_df,
            "sample_every": self.sample_every,
            "high_frequency_taper": self.high_frequency_taper,
            "interpolation_time_shift": self.interpolation_time_shift,
        }

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> dict:
        """Serialize the time reconstruction settings with the solver job."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        if self.phase_derivatives:
            payload["derivative_order"] = self.phase_derivatives
        if self.reconstruction == "hermite" or self.high_frequency_taper:
            payload["time_reconstruction"] = self.time_reconstruction
        return payload

    @classmethod
    @reading_solver_input()
    def from_fs(
        cls,
        d: dict,
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> TimeDomainJob:
        """Deserialize a saved time-domain job from its frequency list.

        Args:
            d: Serialized job payload.
            base_path: Optional directory used to resolve relative simulation
                paths.
            project_path: Optional project root used to remap project-relative
                paths.

        Returns:
            Reconstructed ``TimeDomainJob``.

        Raises:
            ValueError: If the saved frequency list is too short or is not a
                uniform sweep.
        """

        f_list = cls._decode_frequencies(d["f_list"])
        if f_list.size < 2:
            raise ValueError("TimeDomainJob requires at least two frequencies")

        f_min = float(np.real(f_list[0]))
        f_max = float(np.real(f_list[-1]))
        reconstruction = d.get("time_reconstruction") or {}
        method = _reconstruction_method(reconstruction.get("method", "standard"))
        workflow = str(d.get("workflow", "forward"))
        phase_derivatives = (
            int(d.get("derivative_order", 1)) if workflow == "forward_df" else 0
        )
        sample_every = int(
            reconstruction.get(
                "sample_every",
                reconstruction.get(
                    "frequency_reduction", 4 if method == "hermite" else 1
                ),
            )
        )
        df = float(reconstruction.get("target_df", np.real(f_list[1] - f_list[0])))
        laplace = float(np.imag(f_list[0]))
        if method == "standard":
            expected = np.arange(f_min, f_max + df / 2, df) + 1j * laplace
            if not np.allclose(f_list, expected):
                raise ValueError("Frequency list does not appear to be uniform")

        sim = BaseJob._load_simulation_for_job(
            d["simulation"],
            base_path=base_path,
            project_path=project_path or d.get("project_path"),
            source_project=d.get("project_path"),
        )
        point_source, ratio = cls._read_point_source(d)
        job = cls(
            name=d["name"],
            point_source=point_source,
            gaussian_amplitude_ratio=ratio,
            simulation=sim,
            f_min=f_min,
            f_max=f_max,
            df=df,
            laplace=laplace,
            outputs=JobOutputs.from_fs(d.get("Outputs")),
            k_list=d.get("k_list"),
            k_weights=d.get("k_weights"),
            k_units=d.get("k_units"),
            phase_derivatives=phase_derivatives,
            reconstruction=method,
            sample_every=sample_every,
            high_frequency_taper=reconstruction.get("high_frequency_taper", False),
            interpolation_time_shift=float(
                reconstruction.get("interpolation_time_shift", 0.0)
            ),
        )
        job.f_list = _frequencies_in_hz(f_list.tolist())
        job._restore_simulation_overrides(d)
        job.preserve_task_outputs = d.get("preserve_task_outputs", False)
        if not isinstance(job.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        job._job_id = d.get("job_id")
        return job


def _simulation_length_units(sim: Any) -> str:
    """Return the length units bare coordinates of ``sim`` are read in."""

    from frequensolve.units import default_units

    defaults = getattr(sim, "unit_defaults", None)
    return (
        defaults().unit_for("length") if callable(defaults) else default_units("length")
    )
