"""Build reciprocal target probes and pressure arrays for time and frequency RTM."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import xarray as xr

from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.convolution import ConvolutionFilters
from frequensolve.seismic.receivers import (
    EncodedReceiver,
    ReceiverComponent,
    ReceiverNode,
)
from frequensolve.seismic.source_signature import ReceiverTransferFunction
from frequensolve.seismic.sources import SourceEncoding
from frequensolve.seismic.spectra import TabulatedSpectrum
from frequensolve.seismic.trace_conversion import convert_traces

if TYPE_CHECKING:
    from frequensolve.geometry import CartesianGrid
    from frequensolve.imaging.jobs import ImageKernelJob
    from frequensolve.simulation.jobs.forward import FrequencyDomainJob
    from frequensolve.simulation.jobs.transient import TransientJob
    from frequensolve.simulation.simulation import SeismicSimulation
    from frequensolve.simulation.time import TimeFunction, TimeIntegration

__all__ = ["FocusedArray", "focus_probe", "focused_rtm_job"]


def _trace_axis(data: xr.DataArray) -> str:
    axes = [axis for axis in ("time", "frequency") if axis in data.dims]
    if len(axes) != 1:
        raise ValueError(
            "Focusing needs traces with exactly one time or frequency axis"
        )
    if axes[0] not in data.coords:
        raise ValueError(f"Focusing needs explicit {axes[0]} coordinates")
    return axes[0]


def _complex_traces(data: xr.DataArray) -> xr.DataArray:
    if "complex" in data.dims:
        return data.sel(complex="real", drop=True) + 1j * data.sel(
            complex="imag", drop=True
        )
    return data


class FocusedArray:
    """Matched pressure array derived from reciprocal target-to-aperture responses.

    The response dimensions are `source` (targets), `receiver` (aperture
    points), and `time` or `frequency`, with an optional singleton
    `component`. Keep the aperture points in the order used by production
    geometry. A common time window gates every aperture point before
    reversal about its last sample. The weights have unit aperture energy
    over the clock for each target, or per frequency for harmonic data.
    """

    def __init__(
        self,
        response: xr.DataArray,
        *,
        window: tuple[float, float] | None = None,
        names: Sequence[str] | None = None,
    ) -> None:
        axis = _trace_axis(response)
        if "component" in response.dims:
            if response.sizes["component"] != 1:
                raise ValueError("Focusing requires one pressure component")
            response = response.isel(component=0, drop=True)
        if axis == "frequency" and "laplace" in response.coords:
            if np.any(response.coords["laplace"] != 0):
                raise ValueError("Harmonic focusing requires undamped spectra")
        ordered = _complex_traces(response).transpose("source", "receiver", axis)
        coordinates = np.asarray(ordered[axis].values, dtype=float)
        if coordinates.size == 0 or not np.isfinite(coordinates).all():
            raise ValueError("The response clock must be nonempty and finite")
        differences = np.diff(coordinates)
        if np.any(differences <= 0):
            raise ValueError("Response coordinates must strictly increase")

        self.dt: float | None = None
        self.reversal_time: float | None = None
        coefficients = np.asarray(ordered.values)
        weights: np.ndarray
        if axis == "time":
            if differences.size == 0 or not np.allclose(
                differences, differences[0], rtol=1e-8, atol=0
            ):
                raise ValueError("Time focusing requires a uniform sampled clock")
            if np.iscomplexobj(coefficients):
                raise ValueError("Time focusing requires real pressure responses")
            self.dt = float(differences[0])
            if window is not None:
                start, stop = window
                selected = (coordinates >= start) & (coordinates <= stop)
                if not np.any(selected):
                    raise ValueError("The focusing window contains no response samples")
                coefficients = coefficients[..., selected]
                coordinates = coordinates[selected]
            self.reversal_time = float(coordinates[-1])
            weights = np.asarray(coefficients[..., ::-1], dtype=np.float64)
            norm = np.linalg.norm(weights, axis=(1, 2), keepdims=True)
        else:
            if window is not None or np.any(coordinates < 0):
                raise ValueError("Harmonic focusing uses nonnegative frequencies")
            weights = np.asarray(coefficients, dtype=np.complex128).conj()
            norm = np.linalg.norm(weights, axis=1, keepdims=True)
        if not np.isfinite(weights).all() or np.any(norm == 0) or weights.size == 0:
            raise ValueError("Each focus requires finite nonzero aperture responses")
        self._weights = weights / norm
        self._axis = coordinates.copy()
        self._weights.flags.writeable = self._axis.flags.writeable = False
        self.names = (
            tuple(names)
            if names is not None
            else tuple(f"focus_{i + 1:03d}" for i in range(len(weights)))
        )
        if (
            len(self.names) != len(weights)
            or len(set(self.names)) != len(self.names)
            or any(not isinstance(name, str) or not name for name in self.names)
        ):
            raise ValueError("Provide one unique nonempty name per target")

    @property
    def aperture_size(self) -> int:
        """Number of physical elements in the array."""
        return self._weights.shape[1]

    def _harmonic_weights(
        self, frequencies: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        requested = np.asarray(frequencies, dtype=float)
        if self.dt is not None:
            return ConvolutionFilters(self._weights, dt=self.dt).frequency_response(
                requested
            )
        indices = np.searchsorted(self._axis, requested)
        if np.any(indices == len(self._axis)) or not np.array_equal(
            self._axis[indices], requested
        ):
            raise ValueError("Use the frequencies measured by the target probe")
        return np.moveaxis(self._weights[..., indices], -1, 0)

    def source_encoding(
        self, *, frequencies: Sequence[float] | None = None
    ) -> SourceEncoding:
        """Return one native source field per target over the aperture."""
        if self.dt is not None and frequencies is None:
            return SourceEncoding.filtered(self._weights, dt=self.dt, names=self.names)
        axis = self._axis if frequencies is None else frequencies
        return SourceEncoding.frequency_dense(
            self._harmonic_weights(axis), axis, names=self.names
        )

    def receiver_device(
        self, *, frequencies: Sequence[float] | None = None, target: int | None = None
    ) -> EncodedReceiver:
        """Build pressure receiver beams for a fixed aperture.

        A time-domain device can hold all targets. Frequency-domain receiver
        transfers use one beam per receiver group. Select a zero-based
        `target` when the harmonic array has more than one target.
        """
        component = ReceiverComponent(name="p", field="pressure", units="Pa")
        if target is not None and not 0 <= target < len(self.names):
            raise ValueError("Receiver target is outside the focus catalog")
        if self.dt is not None and frequencies is None:
            selection = slice(None) if target is None else slice(target, target + 1)
            return EncodedReceiver(
                components=[component],
                filters=ConvolutionFilters(self._weights[selection, None], dt=self.dt),
                encoding_names=self.names[selection],
            )
        if target is None:
            if len(self.names) != 1:
                raise ValueError("Select one target for a harmonic receiver beam")
            target = 0
        axis = self._axis if frequencies is None else frequencies
        weights = self._harmonic_weights(axis)[:, target]
        signals = {
            i + 1: TabulatedSpectrum(axis, values) for i, values in enumerate(weights.T)
        }
        component.transfer = ReceiverTransferFunction(
            signals, frequencies=axis, spectral_derivative="frozen"
        )
        return EncodedReceiver(
            components=[component], weights=np.ones((1, self.aperture_size))
        )

    def _encode(
        self, traces: xr.DataArray, aperture_axis: str, target: int | None
    ) -> xr.DataArray:
        traces = _complex_traces(traces)
        axis = _trace_axis(traces)
        other = [dim for dim in traces.dims if dim not in (axis, aperture_axis)]
        ordered = traces.transpose(*other, aperture_axis, axis)
        if ordered.sizes[aperture_axis] != self.aperture_size:
            raise ValueError(
                f"Array size differs from the physical {aperture_axis} axis"
            )
        selection = slice(None) if target is None else slice(target, target + 1)
        if axis == "time":
            if self.dt is None or not np.allclose(
                np.diff(ordered[axis]), self.dt, rtol=1e-8, atol=0
            ):
                raise ValueError(
                    "The time records and focus filters need the same timestep"
                )
            bank = ConvolutionFilters(self._weights[selection], dt=self.dt)
            filtered = bank.apply(ordered.data)[..., : ordered.sizes[axis]]
        else:
            weights = self._harmonic_weights(ordered[axis].values)[:, selection]
            filtered = np.einsum(
                "fki,...if->...kf", weights, ordered.data, optimize=True
            )
        coords = {
            dim: ordered.coords[dim] for dim in other + [axis] if dim in ordered.coords
        }
        for name in ("laplace", "time_power"):
            if name in ordered.coords:
                coords[name] = ordered.coords[name]
        coords[aperture_axis] = np.arange(1, filtered.shape[-2] + 1)
        return xr.DataArray(
            filtered,
            dims=ordered.dims,
            coords=coords,
            attrs=traces.attrs,
        ).transpose(*traces.dims)

    def encode_sources(self, traces: xr.DataArray) -> xr.DataArray:
        """Synthesize focused shots from physical shots on the same clock."""
        return self._encode(traces, "source", None)

    def encode_receivers(
        self, traces: xr.DataArray, *, target: int = 0
    ) -> xr.DataArray:
        """Apply one forward beam to physical receiver records."""
        if not 0 <= target < len(self.names):
            raise ValueError("Receiver target is outside the focus catalog")
        return self._encode(traces, "receiver", target)


def focus_probe(
    name: str,
    simulation: SeismicSimulation,
    targets: Any,
    aperture: Any,
    *,
    time: TimeIntegration | None = None,
    source: TimeFunction | None = None,
    frequencies: Sequence[float] | None = None,
) -> TransientJob | FrequencyDomainJob:
    """Author pressure shots at targets and record each aperture element.

    Use coordinates with explicit units when they differ from the simulation
    defaults. The fixed aperture geometry can describe production sources
    or receivers. Read the `focus_aperture` group into `FocusedArray`.
    """
    from frequensolve.simulation.jobs.forward import FrequencyDomainJob
    from frequensolve.simulation.jobs.transient import TransientJob
    from frequensolve.simulation.outputs import TraceOutput
    from frequensolve.simulation.time import TimeOutput

    if (time is None) == (frequencies is None) or (time is None) != (source is None):
        raise ValueError("Provide a transient clock and source or harmonic frequencies")
    probe = simulation.copy(f"{name}_model")
    acquisition = Acquisition()
    acquisition.add_sources(kind="pressure_monopole", coords=targets)
    device = ReceiverNode(
        components=[ReceiverComponent(name="p", field="pressure", units="Pa")]
    )
    acquisition.add_receiver_group("focus_aperture", device, aperture)
    probe.acquisition = acquisition
    if time is not None:
        return TransientJob(
            name,
            probe,
            time=time,
            source=source,
            outputs=TraceOutput(schedule=TimeOutput(stride=1)),
        )
    assert frequencies is not None
    return FrequencyDomainJob(name, probe, list(frequencies), outputs=TraceOutput())


def focused_rtm_job(
    name: str,
    simulation: SeismicSimulation,
    grid: CartesianGrid,
    observed: xr.DataArray,
    *,
    observed_path: str | Path,
    source_array: FocusedArray | None = None,
    receiver_array: FocusedArray | None = None,
    receiver_target: int | None = None,
    time: TimeIntegration | None = None,
    source: TimeFunction | None = None,
    frequencies: Sequence[float] | None = None,
    reconstruction_surface: str | None = None,
    image_frequencies: Sequence[float] | None = None,
) -> TransientJob | ImageKernelJob:
    """Author native RTM of physical pressure records with one or both arrays.

    The simulation defines one physical pressure receiver group and the
    production source geometry. If a source array is given, the observed
    source axis lists those physical shots in geometry order and uses the
    same base signature as the RTM source. Transient RTM consumes physical
    receiver data and applies both FIR directions internally. Harmonic RTM
    consumes the receiver beam and applies its native Hermitian transpose.
    A transient request can also form an image at selected frequencies.
    """
    from frequensolve.imaging.data import ObservedGroup, TraceStoreRef
    from frequensolve.imaging.jobs import ImageKernelJob
    from frequensolve.simulation.jobs.transient import TransientJob
    from frequensolve.simulation.solver import SolverConfig

    if (time is None) == (frequencies is None) or (time is None) != (source is None):
        raise ValueError("Provide a transient clock and source or harmonic frequencies")
    if not (source_array or receiver_array):
        raise ValueError("Provide a source or receiver focus array")
    acquisition = simulation.acquisition
    if len(acquisition.receiver_groups) != 1:
        raise ValueError("Focused pressure RTM requires one physical receiver group")
    group = acquisition.receiver_groups[0]
    if group.size != observed.sizes["receiver"]:
        raise ValueError("Observed receivers differ from the physical aperture")
    axis = _trace_axis(observed)
    if axis != ("time" if time is not None else "frequency"):
        raise ValueError("Observed traces must use the selected RTM domain")
    if frequencies is not None and not np.array_equal(observed[axis], frequencies):
        raise ValueError("Observed frequencies must match the RTM frequencies in order")
    if time is not None:
        for array in (source_array, receiver_array):
            if array is not None and array.dt is None:
                raise ValueError("Time-domain RTM needs time-domain focus filters")
    model = simulation.copy(f"{name}_model")
    if source_array is not None:
        if source_array.aperture_size != acquisition.known_source_point_count():
            raise ValueError("Source array differs from the physical source geometry")
        model.acquisition.source_encoding = source_array.source_encoding(
            frequencies=frequencies
        )
        observed = source_array.encode_sources(observed)
    if receiver_array is not None:
        if receiver_array.aperture_size != group.size:
            raise ValueError(
                "Receiver array differs from the physical receiver geometry"
            )
        focused = deepcopy(model.acquisition.receiver_groups[0])
        focused.device = receiver_array.receiver_device(
            frequencies=frequencies, target=receiver_target
        )
        model.acquisition.receivers = [focused]
        if time is None:
            observed = receiver_array.encode_receivers(
                observed, target=0 if receiver_target is None else receiver_target
            )
    store = convert_traces(observed, observed_path, component="p")
    if time is None:
        assert frequencies is not None
        return ImageKernelJob(
            name,
            model,
            list(frequencies),
            grid=grid,
            images={"pressure": "pressure"},
            observed=store,
            misfit={
                "objective": {"kind": "l2"},
                "preprocess": {"include_defaults": False, "hooks": []},
                "receiver_groups": [
                    ObservedGroup(group.name, TraceStoreRef(store)).to_fs()
                ],
            },
        )
    solver = model.solver.to_fs() if model.solver is not None else {}
    options: dict[str, Any] = {"grid": grid.to_fs(), "observed": str(store)}
    if reconstruction_surface is None:
        options["full_storage"] = True
    else:
        options["boundary"] = {"surface": reconstruction_surface}
    if image_frequencies is not None:
        options["frequencies_hz"] = list(image_frequencies)
    model.solver = SolverConfig.from_fs({**solver, "transient_rtm": options})
    return TransientJob(name, model, time=time, source=source, outputs=[])
