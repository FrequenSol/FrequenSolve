"""Matched-acquisition, fixed-baseline waveform inversion on dense data blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from frequensolve.units import using_unit_defaults
from frequensolve.util.mixins import ExportContext

from .data import (
    DataSpace,
    DataVector,
    ObservedData,
    TraceStoreRef,
    canonical_json_sha256,
)
from .joint import ImagingSurvey
from .misfit import Misfit, Preprocess

if TYPE_CHECKING:
    import xarray as xr

    from .problem import ImagingProblem


@dataclass(frozen=True, eq=False)
class SurveyVintage:
    """One block of physical complex waveforms with a declared acquisition and unit.

    The acquisition ID must identify geometry, source signatures, components,
    conventions and ordering across vintages, independently of the earth model.
    Use a separate block for quantities with different units.
    """

    data: DataVector
    acquisition_id: str
    units: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, DataVector):
            raise TypeError("A survey requires a DataVector with a declared layout")
        for key in (self.units, self.acquisition_id):
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "Survey units and acquisition_id must be nonempty strings"
                )
        values = self.data.values
        if (
            not np.iscomplexobj(values)
            or not values.size
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite, nonempty complex waveform data")
        freq = np.asarray(self.data.space.frequencies, dtype=complex)
        if not np.isfinite(freq).all() or np.unique(freq).size != freq.size:
            raise ValueError("Survey frequencies must be finite and unique")
        data = self.data.copy()
        data.values.setflags(write=False)
        object.__setattr__(self, "data", data)

    @staticmethod
    def inline_acquisition_id(simulation: Any) -> str:
        """Hash an inline survey with its coordinate and unit conventions.

        For external stores also verify the underlying artifact digests at
        ingestion. A file name alone cannot identify the data inside it.
        """
        defaults = simulation.unit_defaults()
        ctx = ExportContext(
            default_length_units=defaults.unit_for("length"),
            dimension=simulation.dimension,
            physics=simulation.physics,
        )
        # Resolve bare source coordinates as in the solver job, independently
        # of the caller's ambient unit context.
        with using_unit_defaults(defaults):
            acquisition = simulation.acquisition.to_fs(ctx)
        definition = {
            "acquisition": acquisition,
            "dimension": simulation.dimension,
            "units": dict(simulation.units.defaults),
        }
        # A 2D pressure monopole loads amplitude per line length. Old digests
        # without this convention cannot safely identify a pressure survey.
        length = simulation.line_length
        if length is not None:
            definition["line_length_m"] = float(length.to("m").magnitude)
        elif simulation.dimension == 2 and simulation.physics in (
            "acoustic",
            "coupled",
        ):
            definition["line_length_m"] = None if simulation._axisymmetric else 1000.0
        return canonical_json_sha256(definition)

    def check_match(self, other: SurveyVintage) -> None:
        """Reject mismatches before any row-wise arithmetic."""
        if not isinstance(other, SurveyVintage):
            raise TypeError("Expected a SurveyVintage")
        if self.acquisition_id != other.acquisition_id:
            raise ValueError("The acquisitions differ. Register the surveys first.")
        if self.units != other.units:
            raise ValueError("Survey units differ")
        if self.data.space != other.data.space:
            raise ValueError(
                "Survey layouts differ in frequencies, groups, rows or dtype"
            )


class _MatchedSurvey(ImagingSurvey):
    """A deferred matched target must remain tied to its original acquisition."""

    def __init__(self, simulation: Any, *, acquisition_id: str, **options: Any):
        super().__init__(simulation, **options)
        self.acquisition_id = acquisition_id

    def with_controls(
        self, controls: Any, *, name: str | None = None
    ) -> ImagingProblem:
        from .controls import ControlSpace, SourceParameters

        if SurveyVintage.inline_acquisition_id(self.simulation) != self.acquisition_id:
            raise ValueError("Acquisition changed after creating the matched target")
        space = (
            controls if isinstance(controls, ControlSpace) else ControlSpace(controls)
        )
        if any(isinstance(s, SourceParameters) for s in space.specs.values()):
            raise ValueError("Matched acquisition requires fixed source controls")
        return super().with_controls(space, name=name)


class DoubleDifference:
    """Fixed-baseline L2 objective for one matched block.

    Weights are real, nonnegative *multipliers* of the complex residual
    (e.g. inverse standard deviations), in DataSpace order. Zero excludes
    a sample. Sum values and covectors across independent blocks.
    """

    def __init__(
        self,
        baseline: SurveyVintage,
        monitor: SurveyVintage,
        predicted_baseline: SurveyVintage,
        *,
        weights: Any = None,
    ) -> None:
        if not isinstance(baseline, SurveyVintage):
            raise TypeError("Expected a SurveyVintage for the baseline")
        baseline.check_match(monitor)
        baseline.check_match(predicted_baseline)
        self.predicted_baseline = predicted_baseline
        self._change = monitor.data.values - baseline.data.values
        if not np.isfinite(self._change).all():
            raise ValueError("Nonfinite observed difference")
        self._change.setflags(write=False)
        w = np.asarray(1.0 if weights is None else weights)
        if w.dtype.kind not in "iuf" or w.shape not in ((), self._change.shape):
            raise ValueError("Use a real scalar or one real weight per data row")
        if not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
            raise ValueError("Weights must be finite, nonnegative and not all zero")
        self._weights = w.astype(float, copy=True)
        self._weights.setflags(write=False)

    def effective_target(self) -> DataVector:
        """Equivalent absolute monitor data for matched, linear waveform comparison."""
        base = self.predicted_baseline.data
        return DataVector(base.values + self._change, base.space)

    def value_and_dual(self, predicted: SurveyVintage) -> tuple[float, DataVector]:
        """Return half squared norm and the dual of the simulated monitor.

        The pairing is Re(vdot(dual, perturbation)). The predicted baseline
        remains fixed for every trial, including line searches.
        """
        self.predicted_baseline.check_match(predicted)
        residual = predicted.data.values - self.predicted_baseline.data.values
        weighted = self._weights * (residual - self._change)
        value = 0.5 * float(np.vdot(weighted, weighted).real)
        dual = DataVector(self._weights * weighted, predicted.data.space)
        if not np.isfinite(value) or not np.isfinite(dual.values).all():
            raise ValueError("Nonfinite double-difference objective or dual")
        return value, dual

    def value_and_gradient(self, linearization: Any) -> tuple[float, Any]:
        """Apply a Sauce modeled-data VJP to a unit-weight waveform linearization.

        Requires inline, fixed acquisition. The observed vectors, rather than
        the native job, specify the targets and weighting.
        """
        problem = linearization.problem
        if any(b.kind == "source" for b in linearization.space.resolved_blocks):
            raise ValueError("Matched acquisition requires fixed source controls")
        groups = problem.observed_groups
        if (
            problem.kernel_derivative is not None
            or problem.weights is not None
            or problem.misfit.to_fs(groups) != Misfit.l2().to_fs(groups)
            or problem.sensitivity_quadrature != "wavefield"
        ):
            raise ValueError(
                "Use unweighted Misfit.l2() and sensitivity_quadrature='wavefield'"
            )
        predicted = SurveyVintage(
            linearization.simulated(),
            SurveyVintage.inline_acquisition_id(problem.simulation),
            self.predicted_baseline.units,
        )
        value, dual = self.value_and_dual(predicted)
        if value == 0:
            return value, linearization.point * 0.0
        gradient = linearization.modeled_vjp(dual)
        if not np.all(np.isfinite(gradient.values)):
            raise ValueError("Nonfinite double-difference gradient")
        return value, gradient

    def native_problem(
        self,
        simulation: Any,
        *,
        controls: Any,
        site: Any,
        store: Path,
        name: str = "time_lapse",
        max_relative_roundoff: float = 1e-5,
        batch_bytes: int = 64 * 1024**2,
        cache_capacity: int = 2,
        submit_options: dict[str, Any] | None = None,
    ) -> ImagingProblem:
        """Prepare one matched block for fused Sauce loss and gradient jobs.

        The returned ImagingProblem accepts the usual optimizer and site
        settings. Its observed store contains the effective monitor target.
        Use a new path on storage accessible to the site. Dense Fourier/Laplace
        surveys with one group and frequency-independent trace multipliers
        are supported. Split other surveys into independent blocks or use
        value_and_gradient on the original waveform linearization.

        The native trace format uses float32 components. Reject lost changes
        before writing when the weighted target rounding exceeds the specified
        fraction of the weighted observed change. Zero-weight data are redacted.
        """
        data, survey = self._survey(
            simulation,
            site,
            store,
            name,
            max_relative_roundoff,
            cache_capacity,
            submit_options,
        )
        problem = survey.with_controls(controls)
        self._write_target(data, store, batch_bytes)
        return problem

    def native_survey(
        self,
        simulation: Any,
        *,
        site: Any,
        store: Path,
        name: str | None = None,
        max_relative_roundoff: float = 1e-5,
        batch_bytes: int = 64 * 1024**2,
        cache_capacity: int = 2,
        submit_options: dict[str, Any] | None = None,
    ) -> ImagingSurvey:
        """Write one matched target for deferred shared material-field binding.

        Give each acquisition a fresh trace store. Combine these declarations
        before calling with_controls on their sum. The fixed acquisition and
        the physical baseline must match the supplied predictions.
        """
        data, survey = self._survey(
            simulation,
            site,
            store,
            name,
            max_relative_roundoff,
            cache_capacity,
            submit_options,
        )
        self._write_target(data, store, batch_bytes)
        return survey

    def _survey(
        self,
        simulation: Any,
        site: Any,
        store: Path,
        name: str | None,
        max_relative_roundoff: float,
        cache_capacity: int,
        submit_options: dict[str, Any] | None,
    ) -> tuple[xr.DataArray, ImagingSurvey]:
        if Path(store).exists():
            raise FileExistsError("Use a fresh trace store for each objective")
        data, observed, misfit = self._native_target(
            simulation, store, max_relative_roundoff
        )
        survey = _MatchedSurvey(
            simulation,
            acquisition_id=self.predicted_baseline.acquisition_id,
            observed=observed,
            site=site,
            misfit=misfit,
            sensitivity_quadrature="wavefield",
            gram_derivative="total",
            cache_capacity=cache_capacity,
            submit_options=submit_options,
        )
        if name is not None:
            survey.options["name"] = name
        return data, survey

    def _native_target(
        self, simulation: Any, store: Path, max_relative_roundoff: float
    ) -> tuple[xr.DataArray, ObservedData, Misfit]:
        import xarray as xr

        base = self.predicted_baseline
        space = base.data.space
        if base.acquisition_id != SurveyVintage.inline_acquisition_id(simulation):
            raise ValueError("Simulation does not match the fixed acquisition")
        frequencies = np.asarray(space.frequencies, dtype=complex)
        if (
            len(space.groups) != 1
            or np.any(frequencies.imag > 0)
            or np.any(frequencies.real < 0)
            or space != DataSpace.from_simulation(simulation, space.frequencies)
        ):
            raise ValueError(
                "Native DD requires one matching dense group at nonnegative frequencies with nonpositive imaginary shifts"
            )
        if not np.isfinite(max_relative_roundoff) or max_relative_roundoff < 0:
            raise ValueError("Invalid relative roundoff tolerance")
        segment = space.segments[0]
        shape = (len(frequencies), *segment.shape)
        weights = np.broadcast_to(self._weights, self._change.shape).reshape(shape)
        trace = weights[0]
        if any(not np.array_equal(row, trace) for row in weights[1:]):
            raise ValueError("Split frequency-dependent weights into separate blocks")
        # Sauce trace_weight multiplies the loss, whereas the public DD
        # weights multiply the residual. Square exactly once at this boundary.
        with np.errstate(over="ignore", under="ignore"):
            loss_weights = np.square(trace)
        if not np.isfinite(loss_weights).all() or np.any(
            (trace > 0) & (loss_weights == 0)
        ):
            raise ValueError("Trace weights cannot be squared safely")
        target = np.zeros(shape, dtype=complex)
        delta = self._change.reshape(shape)
        pred = base.data.values.reshape(shape)
        # A strong undamped signal must not hide loss of a weaker window
        # that may be optimized separately in a continuation schedule.
        for i, row in enumerate(target):
            np.add(pred[i], delta[i], out=row, where=trace > 0)
            with np.errstate(over="ignore", invalid="ignore"):
                rounded = row.astype(np.complex64)
                rounding = np.linalg.norm(trace * ((rounded - pred[i]) - delta[i]))
                signal = np.linalg.norm(trace * delta[i])
            if (
                not np.isfinite([rounding, signal]).all()
                or rounding > max_relative_roundoff * signal
            ):
                raise ValueError(
                    f"Trace-store precision would distort the change at {frequencies[i]} Hz. Use value_and_gradient."
                )
        data = xr.DataArray(
            target,
            dims=("frequency", "source", "component", "receiver"),
            coords=dict(
                frequency=frequencies.real,
                laplace=("frequency", frequencies.imag),
                source=list(segment.sources),
                component=list(segment.components),
                receiver=list(segment.receivers),
            ),
        )
        observed = ObservedData(
            {segment.group: TraceStoreRef(Path(store).resolve())},
            frequencies=space.frequencies,
        )
        return (
            data,
            observed,
            Misfit.l2(preprocess=[Preprocess.trace_weight(loss_weights)]),
        )

    def _write_target(self, data: xr.DataArray, store: Path, batch_bytes: int) -> None:
        from frequensolve.seismic.trace_conversion import convert_traces

        segment = self.predicted_baseline.data.space.segments[0]
        convert_traces(
            data,
            store,
            component_map={key: i + 1 for i, key in enumerate(segment.components)},
            batch_bytes=batch_bytes,
        )
