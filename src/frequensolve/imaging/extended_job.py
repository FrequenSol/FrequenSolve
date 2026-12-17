"""Migrate modeled or recorded traces and form extended images on labeled grids."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import xarray as xr

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.imaging._extended_result import (
    Condition,
    open_image,
    ordered_products,
    plan,
)
from frequensolve.imaging.data import ObservedData, TraceStoreRef
from frequensolve.imaging.extended_image import (
    HalfShifts,
    _index,
    _midpoint_labels,
    _numbers,
    _step,
)
from frequensolve.imaging.jobs import (
    ImageKernelJob,
    ImageSpec,
    _input_path,
    _receiver_group_names,
)
from frequensolve.seismic.trace_conversion import _ordered_weights
from frequensolve.simulation.jobs.forward import FrequencyDomainJob
from frequensolve.simulation.jobs.transient import TransientJob

_PRESSURE = "pressure_correlation"
_DISPLACEMENT = "displacement_correlation"
_ACOUSTIC = "energy:acoustic"
_ELASTIC = "energy:elastic"


_FLUID = {"vp", "sp", "k", "beta", "qp", "rho"}
_SOLID = {
    "vp",
    "vs",
    "rho",
    "epsilon",
    "delta",
    "gamma",
    "sp",
    "ss",
    "k",
    "ks",
    "kp",
    "lambda",
    "mu",
    "qp",
    "qs",
}
_FWI_PROPERTIES = {"acoustic": _FLUID, "elastic": _SOLID, "coupled": _FLUID | _SOLID}


def _condition(
    value: Any, allowed: set[str], physics: str, transient: bool
) -> Condition:
    """Accept the same IC/property pairs as ImageKernelJob, always over all shots."""
    spec = ImageSpec.from_value(value)
    if spec.extension is not None:
        raise ValueError(
            "ExtendedImageJob uses shared shifts and cannot take a per-image extension"
        )
    if spec.sources is not None:
        raise ValueError("Extended images require all sources")
    ic = spec.condition.lower()
    if ic in allowed and spec.property is None:
        return ic
    if ic.startswith("fwi:"):
        if transient:
            raise ValueError("Extended FWI imaging requires a FrequencyDomainJob")
        medium = ic.removeprefix("fwi:")
        if medium not in _FWI_PROPERTIES or (
            medium != physics and physics != "coupled"
        ):
            raise ValueError(f"Use fwi:{physics} for a {physics} simulation")
        props = _FWI_PROPERTIES[medium]
        prop = (spec.property or "").lower()
        if prop not in props:
            raise ValueError(
                f"Specify ({spec.condition!r}, property) with a property in {sorted(props)}"
            )
        return (ic, prop)
    choices = sorted(allowed)
    if not transient:
        choices.append(f"fwi:{physics} with a property")
    raise ValueError(f"Supported conditions for {physics} imaging are {choices}")


def _axes(grid: CartesianGrid, dimension: Any) -> dict[str, xr.DataArray]:
    """Validate native image support while preserving the authored coordinate units."""
    dims = {2: ["x", "z"], 3: ["x", "y", "z"]}.get(dimension)
    if grid.dims != dims or grid.system not in (None, "global"):
        raise ValueError(f"Use a global Cartesian image grid with axes {dims}")
    result = {}
    for d, a in grid.coords.items():
        x = _numbers(a, "m")
        if len(x) < 2 or _step(x, str(d)) <= 0:
            raise ValueError("Image coordinates must increase")
        result[str(d)] = a
    return result


def _selection(
    axes: Mapping[str, xr.DataArray],
    midpoints: Mapping[str, Any],
    shifts: HalfShifts,
    dt: float | None,
) -> dict:
    """Validate the request before launching a propagation."""
    if set(midpoints) - set(axes) or set(shifts.dims) - {*axes, "time"}:
        raise ValueError("Midpoint and shift axes must agree with the image grid")
    chosen = {}
    paired = [
        d
        for d, v in midpoints.items()
        if isinstance(v, xr.DataArray) and v.dims == ("cip",)
    ]
    if paired and (
        set(paired) != set(axes) or len({midpoints[d].size for d in paired}) != 1
    ):
        raise ValueError(
            "Paired midpoints require one equally sized cip array per spatial axis"
        )
    # Join paired picks by ID before stripping units and snapping to the grid.
    # An unlabelled column is positional in the first indexed axis's order.
    index = next(
        (
            midpoints[d].indexes["cip"]
            for d in axes
            if paired and "cip" in midpoints[d].indexes
        ),
        None,
    )
    if index is not None and not index.is_unique:
        raise ValueError("Paired cip labels must be unique")
    for d, labels in midpoints.items():
        if index is not None and "cip" in labels.indexes:
            ids = labels.indexes["cip"]
            if not ids.is_unique:
                raise ValueError("Paired cip labels must be unique")
            if not ids.equals(index):
                order = ids.get_indexer(index)
                if np.any(order < 0):
                    raise ValueError("Paired cip labels must match across columns")
                labels = labels.isel(cip=order)
        a = axes[d].values
        labels = _midpoint_labels(axes[d], labels)
        try:
            subset = xr.DataArray(a, dims=d, coords={d: a}).sel({d: labels})
        except KeyError as exc:
            raise ValueError(f"Midpoints must be grid coordinates on {d}") from exc
        if subset.ndim != 1 or subset.size == 0:
            raise ValueError(f"Invalid midpoint selection on {d}")
        chosen[d] = (
            xr.DataArray(
                subset.values,
                dims="cip",
                coords={"cip": index} if index is not None else None,
            )
            if paired
            else subset.values
        )
    shift_coords = shifts.coords
    for d in shifts.dims:
        v = shift_coords[d]
        if d == "time":
            if dt is not None:
                for t in v.values:
                    _index(2 * t, dt, "2*time", temporal=True)
        else:
            step = _step(_numbers(axes[d], "m"), str(d))
            for h in v.values:
                _index(h, step, str(d))
    return chosen


def _frequency_migration(
    name: str,
    sim: Any,
    template: FrequencyDomainJob,
    grid: CartesianGrid,
    conditions: Mapping[str, Condition],
    observed: Any,
    mode: str,
    spec: dict,
) -> ImageKernelJob:
    """Use explicit L2 terms even for synthetic data, avoiding legacy unit loads."""
    groups = _receiver_group_names(sim)
    if not groups:
        raise ValueError("Extended imaging requires receiver groups")
    refs = []
    paths = {}
    if observed is not None:
        data = (
            observed if isinstance(observed, ObservedData) else ObservedData(observed)
        )
        for group in data.resolve(sim):
            if group.observed is None:
                raise ValueError(f"Missing observations for {group.name}")
            item = group.to_fs()
            if isinstance(group.observed, TraceStoreRef):
                paths[group.name] = group.observed.file
            else:
                paths[group.name] = group.observed
                item.pop("observed")
            refs.append(item)
    terms = [
        dict(
            id=g,
            receiver_group=g,
            objective={"kind": "l2"},
            comparison={"kind": "waveform"},
            normalization=dict(
                scale={"kind": "explicit", "value": 1.0}, reduction="sum"
            ),
        )
        for g in groups
    ]
    # Keep the property layout deterministic even when callers rename or reorder products.
    kernels: dict[str, Condition] = {}
    for c in ordered_products(conditions):
        if isinstance(c, str):
            kernels[c.split(":")[-1]] = "pressure" if c == _PRESSURE else c
        else:
            ic, prop = c
            medium = ic.removeprefix("fwi:")
            # On a coupled grid use medium-restricted samples and the interface incidence fraction.
            if sim.physics == "coupled" and medium != "coupled":
                ic = f"fwi:coupled:{medium}"
            kernels[f"fwi_{medium}_{prop}"] = (ic, prop)
    job = ImageKernelJob(
        name,
        sim,
        template.f_list,
        grid=grid,
        images=kernels,
        observed=paths or None,
        misfit=dict(
            objective_terms=terms,
            receiver_groups=refs,
            preprocess={"include_defaults": False, "hooks": []},
        ),
        field_retention="none",
        extended_image=spec,
        backpropagate=mode,
    )
    if observed is not None and data._source.kind == "job":
        from ._survey_alignment import align_packed_survey

        align_packed_survey(job, data._source.job, sim)
    return job


def _transient_migration(
    name: str,
    sim: Any,
    template: TransientJob,
    grid: CartesianGrid,
    observed: Any,
    mode: str,
    spec: dict,
    warned: set[str],
) -> TransientJob:
    """Accumulate the requested offsets during the native reverse sweep."""
    if (
        template.restart
        or template.source_motion
        or template.time.adapt
        or template.time.regional is not None
        or template.n_modes
    ):
        raise ValueError(
            "Extended imaging requires a fixed global-step Cartesian transient template without restart or source motion"
        )
    opts: dict[str, Any] = dict(
        grid=grid.to_fs(), backpropagate=mode, extended_image=spec, full_storage=True
    )
    if observed is not None:
        from ._transient_problem import _physical_basis, _physical_job

        if isinstance(observed, TransientJob):
            if _physical_job(observed, sim, warned=warned):
                opts["observed_source_basis"] = "source_geometry"
            observed = (
                Path(sim.project_path)
                / "jobs"
                / sim.name
                / name
                / "inputs"
                / "eiv_traces.h5"
            )
        if isinstance(observed, TraceStoreRef):
            if observed.missing is not None:
                opts["observed_missing"] = observed.missing
            if _physical_basis(observed.source_basis == "source_geometry", sim):
                opts["observed_source_basis"] = "source_geometry"
            observed = observed.file
        if not isinstance(observed, (str, Path)):
            raise TypeError(
                "Pass the time trace store from fs.convert_traces as observed"
            )
        opts["observed"] = str(_input_path(observed, sim))
    return TransientJob(
        name,
        sim,
        time=template.time,
        source=template.source,
        point_source=template.point_source,
        mass_damping=template.mass_damping,
        outputs=[],
        simulation_overrides={"Solver": {"transient_rtm": opts}},
    )


@dataclass
class _Images:
    """The signed stack from a successful migration."""

    _job: ExtendedImageJob | None = field(default=None, repr=False)
    _site: Any = field(default=None, repr=False)
    _dataset: xr.Dataset | None = field(default=None, repr=False)

    def open(self) -> xr.Dataset:
        """Open the most recent successful stack as an xarray Dataset."""
        if self._job is None:
            raise RuntimeError("Run the extended image job before opening its images")
        if self._dataset is None:
            self._dataset = open_image(self._job, self._site)
        return self._dataset


@dataclass
class ExtendedImageJob:
    """An independent migration workflow built with :meth:`from_forward`.

    Run with ``site.run(job, check=True)`` and read ``job.images.open()``.
    The template need not have run. Its ordinary outputs are ignored. The
    solver forms the image during migration. Frequency jobs reduce task images in pack.
    """

    native_job: ImageKernelJob | TransientJob
    grid: CartesianGrid
    shifts: HalfShifts
    conditions: dict[str, Condition]
    midpoints: dict[str, Any]
    backpropagate: str
    has_observations: bool
    weights: np.ndarray | None = None
    contributions: str = field(default="all", init=False)
    images: _Images = field(default_factory=_Images, init=False)
    _source_warnings: set[str] = field(default_factory=set, init=False, repr=False)
    _trace_job: TransientJob | None = field(default=None, init=False, repr=False)

    @property
    def coords(self) -> dict[str, xr.DataArray]:
        """Image coordinates in the units of the grid."""
        return _axes(self.grid, self.grid.dimension)

    @property
    def name(self) -> str:
        return self.native_job.name

    @classmethod
    def from_forward(
        cls,
        forward: FrequencyDomainJob | TransientJob,
        *,
        name: str = "extended_image",
        grid: CartesianGrid,
        shifts: HalfShifts,
        images: Mapping[str, Condition | ImageSpec] | None = None,
        midpoints: Mapping[str, Any] | None = None,
        observed: Any = None,
        backpropagate: str | None = None,
        simulation: Any = None,
        weights: Any = None,
        imaging_stride: int = 1,
    ) -> ExtendedImageJob:
        """Use a modeling job as a propagation template.

        With no observations backpropagate the synthetic traces. Otherwise
        the default is modeled minus observed. Select ``backpropagate="data"``
        to migrate the observations directly. Use metre coordinates or attach
        length units to a CartesianGrid. Optional real weights apply once per frequency.

        Args:
            forward: FrequencyDomainJob or fixed-step TransientJob template.
                Transient jobs use one CPU rank and the forward time integrator.
                Transient migration uses the global step with pressure receivers
                in fluids or a directed displacement channel in a pure elastic
                centered or Radau run. Adaptive stepping and remeshing are unsupported.
            name: Distinct migration job name.
            grid: Reusable CartesianGrid of image samples.
            shifts: Requested HalfShifts, including cuts or selected tuples.
            images: Output names mapped to imaging conditions. The default is
                pressure correlation, elastic energy for an elastic frequency
                template or displacement correlation for a coupled or explicit elastic transient.
                Frequency jobs also accept (IC, property) pairs, for example
                ``("fwi:acoustic", "vp")``, ``("fwi:elastic", "vs")`` or
                ``("fwi:coupled", "rho")``. On coupled models the
                acoustic and elastic ICs select the respective contributions.
            midpoints: Spatial labels or inclusive slices in grid units.
                Use DataArrays sharing dimension cip for paired coordinates.
                Labelled columns align by cip ID in grid-axis order. Unlabelled
                columns are positional and physical locations may repeat.
            observed: Recorded traces, a compatible completed forward job or
                a trace store. Omit to image modeled traces. For completed jobs,
                unambiguous dense station permutations are aligned by location.
                Shot order mismatches produce a severe warning and retain
                positional pairing. Supply unlabelled samples in target units.
            backpropagate: Receiver forcing, either data or residual.
            simulation: Optional replacement simulation for migration.
            imaging_stride: For centered second-order propagation, retain and
                correlate every Nth endpoint. N must divide the step count.
                Twice each half-time must align with that interval. Resolve
                the signal bandwidth when choosing N. No filter is applied.
            weights: One real weight per frequency. Labelled arrays match by
                frequency and damping. Bare vectors follow template order. Defaults
                to a sum. Use 1/N per frequency for the ordinary Cartesian mean.
        """
        if not isinstance(forward, (FrequencyDomainJob, TransientJob)):
            raise TypeError("Expected a FrequencyDomainJob or TransientJob template")
        if not isinstance(shifts, HalfShifts):
            raise TypeError("shifts must be a HalfShifts request")
        if backpropagate is None:
            backpropagate = "data" if observed is None else "residual"
        if backpropagate not in ("data", "residual"):
            raise ValueError("backpropagate must be 'data' or 'residual'")
        if backpropagate == "residual" and observed is None:
            raise ValueError("Residual migration requires observations")
        sim = forward.effective_simulation if simulation is None else simulation
        if name == forward.name:
            raise ValueError("Give the migration a separate job name")
        if not isinstance(grid, CartesianGrid):
            raise TypeError("grid must be a CartesianGrid")
        grid = deepcopy(grid)
        if grid.units is None:
            grid.units = "m"
        axes = _axes(grid, sim.dimension)
        transient = isinstance(forward, TransientJob)
        physics = sim.physics
        if physics not in ("acoustic", "elastic", "coupled"):
            raise ValueError("Expected acoustic, elastic or coupled physics")
        if isinstance(forward, TransientJob):
            if physics == "elastic" and forward.resolved_time.method_name not in {
                "central_difference",
                "radau3",
                "radau7",
            }:
                raise ValueError(
                    "Use central_difference, Radau-3 or Radau-7 for pure elastic extended imaging"
                )
            default = _DISPLACEMENT if physics in {"elastic", "coupled"} else _PRESSURE
            allowed = {default}
        else:
            default = _ELASTIC if physics == "elastic" else _PRESSURE
            allowed = {
                "acoustic": {_PRESSURE, _ACOUSTIC},
                "elastic": {_ELASTIC},
                "coupled": {_PRESSURE, _ACOUSTIC, _ELASTIC},
            }[physics]
        requested = {"image": default} if images is None else dict(images)
        reserved = {*axes, "cip", "offset", *("offset_" + d for d in shifts.dims)}
        if not requested or any(
            not isinstance(k, str) or not k.strip() or k in reserved for k in requested
        ):
            raise ValueError("Use nonempty image names distinct from the coordinates")
        products = {
            k: _condition(value, allowed, physics, transient)
            for k, value in requested.items()
        }
        dt = forward.time.dt if isinstance(forward, TransientJob) else None
        if (
            isinstance(imaging_stride, bool)
            or not isinstance(imaging_stride, (int, np.integer))
            or imaging_stride < 1
        ):
            raise ValueError("imaging_stride must be a positive integer")
        stride = int(imaging_stride)
        if stride > 1:
            if (
                not isinstance(forward, TransientJob)
                or forward.resolved_time.scheme != "central_difference"
                or dt is None
            ):
                raise ValueError(
                    "imaging_stride requires fixed central_difference steps"
                )
            if forward.time.steps % stride:
                raise ValueError(
                    "imaging_stride must divide the propagation step count"
                )
        centers = _selection(
            axes, midpoints or {}, shifts, None if dt is None else dt * stride
        )
        if isinstance(forward, TransientJob):
            if len(_receiver_group_names(sim)) != 1:
                raise ValueError("Transient RTM requires a single receiver group")
            if dt is None or weights is not None:
                raise ValueError(
                    "Transient migration requires a fixed dt and no frequency weights"
                )
            warned: set[str] = set()
            native: TransientJob | ImageKernelJob = _transient_migration(
                name,
                sim,
                forward,
                grid,
                observed,
                backpropagate,
                plan(axes, centers, shifts, None),
                warned,
            )
            if stride > 1:
                native.simulation_overrides["Solver"]["transient_rtm"][
                    "imaging_stride"
                ] = stride
        else:
            if (
                forward.patches is not None
                or forward.k_list is not None
                or forward.source_motion is not None
                or forward.receiver_times is not None
                or forward.phase_derivatives
            ):
                raise ValueError(
                    "Use a stationary, unpatched Cartesian template without wavenumber modes or phase derivatives"
                )
            if (
                any(complex(f).imag for f in forward.f_list)
                and "time" in shifts.dims
                and np.any(shifts.coords["time"].values)
            ):
                raise ValueError("Temporal shifts require undamped frequencies")
            if weights is not None:
                weights = _numbers(_ordered_weights(weights, forward.f_list), "")
                if weights.shape != (len(forward.f_list),):
                    raise ValueError("Supply one real weight per frequency")
            native = _frequency_migration(
                name,
                sim,
                forward,
                grid,
                products,
                observed,
                backpropagate,
                plan(axes, centers, shifts, weights),
            )
        job = cls(
            native,
            grid,
            shifts,
            products,
            centers,
            backpropagate,
            observed is not None,
            weights,
        )
        if transient and isinstance(observed, TransientJob):
            job._trace_job = observed
            job._source_warnings = warned
        return job

    def _stage_observations(self, observed: TransientJob) -> None:
        """Export the committed dense receiver samples on the template clock."""
        from frequensolve.seismic.trace_conversion import convert_traces

        native = self.native_job
        assert isinstance(native, TransientJob)
        from frequensolve.util.atomic import atomic_output_path

        from ._transient_problem import _job_traces, _physical_job

        target: Any = native.effective_simulation
        # The external operator may have changed since from_forward().
        _physical_job(observed, target, warned=self._source_warnings)
        self._source_warnings.clear()
        (group,) = target.acquisition.receiver_groups
        data = _job_traces(observed, native.resolved_time, target)
        # Keep numeric IDs aligned with the device labels for older readers
        # and for components without an unambiguous name.
        components = {
            c.name: i for i, c in enumerate(group.device.output_components(), 1)
        }
        path = native._local_path / "inputs" / "eiv_traces.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output_path(path) as stage:
            convert_traces(data, stage, component_map=components, overwrite=True)

    def _run_workflow(self, site: Any, **options: Any) -> Any:
        """Submit migration and expose the completed operation for lazy reading."""
        if isinstance(self.native_job, ImageKernelJob) and options.get("pack") is False:
            raise ValueError("Extended frequency images require the pack operation")
        self.images = _Images()
        if self._trace_job is not None:
            self._stage_observations(self._trace_job)
        result = site.run(self.native_job, **options)
        if result.successful:
            self.images._job = self
            if not options.get("fetch"):
                self.images._site = site
        return replace(result, job=self)
