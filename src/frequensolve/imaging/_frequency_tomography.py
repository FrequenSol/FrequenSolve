"""Frequency-domain paired migration and its material transpose."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from .tomography import ImageDomainProblem
    from .extended_job import ExtendedImageJob

from uuid import uuid4

import h5py
import numpy as np

from frequensolve.seismic.receivers import coordinate_array_metadata
from frequensolve.seismic.sources import _canonical_source_kind
from frequensolve.seismic.trace_conversion import _align_spectrum, _constant_laplace
from frequensolve.simulation.jobs.forward import FrequencyDomainJob
from frequensolve.units import Q_, simulation_default_units

from ._artifacts import ControlVectorFile
from ._extended_result import plan
from .controls import unqualified_block_name
from .extended_image import _numbers
from .jobs import ControlGradientJob


def _survey_points(
    sim: Any, sources: Any, receivers: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Place both legs of a reciprocal experiment in the global metre frame."""
    default = simulation_default_units(sim, "length") or "m"
    axes = dict(x="m", z="m") if sim.dimension == 2 else dict(x="m", y="m", z="m")

    def place(values: Any, units: Any, system: str | None) -> np.ndarray:
        if system in (None, "global") and not isinstance(units, (list, tuple)):
            return Q_(values, units or default).to("m").magnitude
        return sim.model._physical_points(
            values, units=units or default, system=system, axes_units=axes
        )

    # Transform a whole frame at a time, including mixed inline catalogs.
    src = np.empty((sources.point_count, sim.dimension))
    groups: dict[Any, list[int]] = {}
    for i, coordinate in enumerate(sources.coordinate_values()):
        values, units, system = coordinate_array_metadata(coordinate)
        src[i] = values
        groups.setdefault(
            (system, tuple(units) if isinstance(units, list) else units), []
        ).append(i)
    for (system, units), rows in groups.items():
        src[rows] = place(src[rows], units, system)
    return src, place(receivers.get(), receivers.units, receivers.system)


def _reciprocal_sources(
    data: np.ndarray, frequencies: np.ndarray, physics: str
) -> np.ndarray:
    """Map shot data to reciprocal loads for a pressure or displacement image.

    At a fluid/solid interface pressure drives traction while the reciprocal
    forcing of water is normal acceleration. For physical unit point sources
    G(p <- force) transposed equals omega**2 G(u <- pressure monopole).
    The conjugated data supply the opposite time convention. Both the stack
    and its material transpose use this same source batch.
    """
    rhs = data.conj()
    if physics == "coupled":
        rhs = rhs * (2 * np.pi * frequencies[:, None, None]) ** 2
    return rhs


def endpoints(
    axes: Mapping[str, Any], spec: Mapping[str, Any], *, columns: bool = False
) -> np.ndarray:
    """Return the x-fast union of the two valid endpoints of every requested pair."""
    n = tuple(len(a) for a in axes.values())
    center = (
        np.asarray(spec["midpoints"]) - 1
        if "midpoints" in spec
        else np.arange(np.prod(n))
    )
    ids: np.ndarray
    if len(center) == np.prod(n):
        ids = np.arange(len(center))
    else:
        pos = np.array(np.unravel_index(center, n, order="F")).T
        margin = np.minimum(pos, np.asarray(n) - 1 - pos)
        stride = np.cumprod((1, *n[:-1]))
        used = np.zeros(np.prod(n), bool)
        for h in np.array(spec["half_steps"]).reshape(-1, len(n)):
            valid = center[np.all(margin >= np.abs(h), axis=1)]
            used[valid + h @ stride] = True
            used[valid - h @ stride] = True
        ids = np.flatnonzero(used)
    if columns:
        # Vertical Fourier separation needs only the depth columns touched by a donor.
        width = int(np.prod(n[:-1]))
        ids = (np.arange(n[-1])[:, None] * width + np.unique(ids % width)).ravel()
    if not len(ids):
        raise ValueError("No requested endpoint pair is inside the grid")
    return np.column_stack(
        [
            _numbers(a, "m")[i]
            for a, i in zip(axes.values(), np.unravel_index(ids, n, order="F"))
        ]
    )


@dataclass
class FrequencyEvaluation:
    job: Any
    value: float | None = None
    gradient: Any = None
    gradient_job: Any = None


class FrequencyMigration:
    def __init__(self, base: Any, spectrum: Any, weights: Any) -> None:
        f = np.asarray(base.frequencies, complex)
        if (
            not len(f)
            or not np.isfinite(f).all()
            or not _constant_laplace(f)
            or np.any(f.real <= 0)
            or np.any(np.diff(f.real) <= 0)
        ):
            raise ValueError(
                "Use increasing positive frequencies and one nonpositive Laplace shift for tomography"
            )
        self.f = f.real + 1j * f.imag[0]
        if weights is None:
            weights = base.weights
        weights = _align_spectrum(weights, self.f, "Weight", real_labels=True)
        spectrum = _align_spectrum(
            spectrum, self.f, "Source spectrum", real_labels=True
        )
        self.weights = np.asarray(
            np.ones(len(f)) if weights is None else _numbers(weights, ""), float
        )
        if self.weights.shape != f.shape or not np.all(np.isfinite(self.weights)):
            raise ValueError("Supply one finite real weight per frequency")
        self.spectrum = (
            np.ones(len(f)) if spectrum is None else np.asarray(spectrum, complex)
        )
        if self.spectrum.shape != f.shape or not np.all(np.isfinite(self.spectrum)):
            raise ValueError("Supply one complex source spectrum value per frequency")
        sim = base.simulation
        if (
            sim.physics not in {"acoustic", "coupled", "elastic"}
            or len(base.observed_groups) != 1
            or base.patches is not None
        ):
            raise ValueError("Use an unpatched survey with one dense receiver group")
        if base.kernel_derivative is not None or any(
            x.observed is None for x in base.observed_groups
        ):
            raise ValueError("Use fixed data without spectral derivatives")
        load = base._shared.incident_load
        # This template supplies the grid layout only. The paired solver jobs
        # below carry the full complex frequencies and compensated source loads.
        self.template = FrequencyDomainJob(
            "image_template",
            sim,
            f.real.tolist(),
            point_source="dirac" if load is None else "auto",
            gaussian_amplitude_ratio=(load or {}).get("amplitude_ratio", 0.99),
        )
        self.base = base

    def configure(self, migration: ExtendedImageJob) -> dict[str, Any]:
        import frequensolve as fs

        base = self.base
        spec = plan(
            migration.coords, migration.midpoints, migration.shifts, self.weights
        )
        donors = endpoints(
            migration.coords, spec, columns=migration.contributions != "all"
        )
        a = base.simulation.acquisition
        if len(a.receiver_groups) != 1 or a.sources is None:
            raise ValueError("Use one unencoded source geometry and one dense group")
        g = a.receiver_groups[0]
        comps = g.device.components
        physics = base.simulation.physics
        solid = physics == "elastic"
        if (
            a.source_encoding is not None
            or a.source_signature is not None
            or len(comps) != 1
            or comps[0].time_derivative
        ):
            raise ValueError("Use unencoded sources and one direct receiver component")
        source_args = {}
        if solid:
            direction = (a.sources.defaults or {}).get("direction")
            if (
                _canonical_source_kind(a.sources.kind) != "force"
                or comps[0].field not in {"displacement", "elastic:displacement"}
                or comps[0].units != "m"
                or direction is None
                or not np.array_equal(direction, comps[0].direction)
            ):
                raise ValueError(
                    "Use force sources and displacement receivers in m with the same fixed direction"
                )
            source_args["direction"] = direction
        elif (
            a.sources.kind != "pressure_monopole"
            or comps[0].field not in {"pressure", "acoustic:pressure"}
            or comps[0].units != "Pa"
        ):
            raise ValueError("Use pressure monopoles and one pressure component in Pa")
        defaults = a.sources.defaults or {}
        if set(defaults) - set(source_args) - {"amplitude"}:
            raise ValueError(
                "Use stationary unit point sources and specify spectrum separately"
            )
        for i in range(a.sources.point_count):
            point = a.sources.point(i)
            amplitude = (
                point.amplitude
                if point.amplitude is not None
                else defaults.get("amplitude")
            )
            if (amplitude is not None and not np.array_equal(amplitude, 1.0)) or any(
                getattr(point, k, None) is not None
                for k in (
                    "direction",
                    "motion",
                    "support",
                    "time_function",
                    "mechanism",
                    "domain",
                )
            ):
                raise ValueError(
                    "Use stationary unit point sources and specify spectrum separately"
                )
        if (
            comps[0].weight is not None
            or comps[0].transfer is not None
            or g.device.transfer is not None
        ):
            raise ValueError("Tomography requires unit receiver response")
        src, rec = _survey_points(base.simulation, a.sources, g.coordinates)
        ns, nr = len(src), len(rec)
        if self.f[0].imag:
            from ._observed_store import read_store_segment
            from .data import TraceStoreRef

            ref = base.observed_groups[0].observed
            if not isinstance(ref, TraceStoreRef) or ref.dataset is not None:
                raise ValueError(
                    "Damped tomography needs a time trace store from convert_traces"
                )
            space = base.data_space
            (segment,) = space.segments
            raw = read_store_segment(ref, space, segment, reciprocal=True)
        else:
            raw = base.observed_vector().values
        data = raw.reshape(len(self.f), ns, nr)
        # The second field is the conjugate of the receiver-side adjoint.
        if not np.all(np.isfinite(data)):
            raise ValueError("Use finite observations")
        # Compact frequency slices have one shot coefficient and its receiver
        # loads. Keep complete pairs together within the usual 64 RHS budget.
        enc = np.empty((len(self.f), ns, 1 + nr), np.complex64)
        enc[..., 0] = self.spectrum[:, None]
        enc[..., 1:] = _reciprocal_sources(data, self.f, physics)
        batch = min(2 * ns, a.max_batch or 64)
        self.acquisition = fs.Acquisition(max_batch=max(2, batch - batch % 2))
        self.acquisition.add_sources(
            kind=a.sources.kind, coords=Q_(np.vstack([src, rec]), "m"), **source_args
        )
        self.acquisition.set_source_encoding(
            fs.SourceEncoding.frequency_dense(
                weights=enc, frequencies=self.f.real, reciprocal_pairs=True
            )
        )
        if physics == "acoustic":
            components = [fs.ReceiverComponent(name="p", field="pressure", units="Pa")]
            ic = "pressure"
        else:
            field = "elastic:displacement"
            components = [
                fs.ReceiverComponent(
                    name=f"u{i}", field=field, direction=d.tolist(), units="m"
                )
                for i, d in enumerate(np.eye(base.simulation.dimension))
            ]
            ic = "displacement"
        gauge = fs.ReceiverNode(components=components)
        self.acquisition.add_receiver_group("endpoints", gauge, coords=Q_(donors, "m"))
        return dict(
            grid=migration.grid.to_fs(),
            extended_image=spec,
            backpropagate="data",
            images=[dict(name="image", IC=ic)],
        )

    def evaluate(
        self, p: ImageDomainProblem, v: Any, options: Mapping[str, Any], gradient: bool
    ) -> FrequencyEvaluation:
        from .problem import _vector_from_file

        base = self.base
        if not base._solver_supports("imaging.frequency.tomography.pairs"):
            raise ValueError(
                "Use a Sauce build advertising imaging.frequency.tomography.pairs"
            )
        if p._needs_directional_build and not base._solver_supports(
            "imaging.frequency.tomography.vector"
        ):
            raise ValueError(
                "Use a Sauce build advertising imaging.frequency.tomography.vector"
            )
        base.restrict(frequencies=self.f[:1])._ensure_registry()
        state = base._state_at(v)
        key = uuid4().hex
        directory = base.workdir / key
        directory.mkdir(parents=True)
        current = directory / "current.h5"
        state.vector(base.full_space).to_file(native=True).write(current)
        # Keep the user's acquisition and controls untouched. Both passes
        # use the very same simulation and native current-coefficient file.
        sim = base.simulation.copy(base.simulation.name + "__pair_" + key[:8])
        sim.acquisition = self.acquisition

        reuse = (
            gradient
            and options["action"] == "focus"
            and p.reuse_background
            and getattr(base.site, "supports_background_reuse", False)
            and base._solver_supports("imaging.frequency.tomography.background")
        )

        def make_job(
            dual: Path | None = None, source: ControlGradientJob | None = None
        ) -> ControlGradientJob:
            spec = dict(p._options)
            if dual is not None:
                spec["weights"] = str(dual)
            if reuse:
                if source is None:
                    spec["background"] = "background.json"
                    spec["background_layout"] = getattr(
                        base.site, "background_layout", "rank"
                    )
                else:
                    # Multiple tasks look up a suffixed sibling. A single
                    # task opens the exact name supplied by its producer.
                    spec["background"] = source.background_file(
                        1 if source.n_tasks == 1 else None
                    )
            job = ControlGradientJob(
                base.backend.job_name("image_pair"),
                sim,
                self.f.tolist(),
                kind="rtm",
                tomography=spec,
                gradient="gradient.h5",
                current=current,
                active=[unqualified_block_name(k) for k in base.full_space.blocks],
                misfit=dict(receiver_groups=[dict(name="endpoints")]),
                weights=self.weights.tolist() if dual is not None else None,
                sensitivity_quadrature="wavefield",
                gram_derivative="total",
            )
            job._incident_load = self.template._point_source_spec()
            return job

        source = None if options["action"] == "adjoint" else make_job()
        result = FrequencyEvaluation(source)
        try:
            if source is None:
                dual = options["weights"]
            else:
                base._run_job(source)
                if options["action"] == "image":
                    return result
                dual = self._objective_dual(p, result, options, directory, gradient)
                if not gradient:
                    return result
            result.gradient_job = make_job(dual, source)
            base._run_job(result.gradient_job)
            result.gradient = _vector_from_file(
                ControlVectorFile.read(result.gradient_job.gradient_file()), base.space
            )
            return result
        finally:
            if reuse and source is not None:
                try:
                    base.backend.release_background(source)
                except Exception as exc:
                    # A cleanup failure must preserve the result or original job error.
                    warnings.warn(
                        f"Could not release paired fields for {source.name!r}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

    @staticmethod
    def _objective_dual(
        p: ImageDomainProblem,
        result: FrequencyEvaluation,
        options: Mapping[str, Any],
        directory: Path,
        gradient: bool,
    ) -> Path | None:
        """Evaluate the objective on the stack before forming any adjoint loads."""
        data = p.read_image(result)
        from .tomography import _columns

        x = _columns(data.values, p.shifts)
        with h5py.File(options["weights"], "r") as f:
            from ._extended_result import image_layout

            spec = p._options["extended_image"]
            layout, _ = image_layout(p._migration.coords, spec, 1)
            if not np.array_equal(f["layout"][()], layout) or not np.array_equal(
                f["half_times"][()], spec["half_times"]
            ):
                raise ValueError("Image objective sampling mismatch")
            c = f["coefficient"][()]
            w = f["weights"][()]
            if (
                c.ndim != 2
                or w.ndim != 2
                or any(
                    size not in (1, n)
                    for factor in (c, w)
                    for size, n in zip(factor.shape, x.shape)
                )
                or not np.all(np.isfinite(c))
                or not np.all(np.isfinite(w))
                or np.any(w < 0)
            ):
                raise ValueError("Invalid image objective weights")
        x = np.where(np.isnan(x), 0, x)
        energy = np.square(x, dtype=np.float64)
        energy *= w
        denom = energy.sum() if options["normalize"] else 1.0
        if denom <= 0:
            raise ValueError("Cannot normalize an empty image")
        energy *= c
        result.value = float(energy.sum() / (2 * denom))
        if not np.isfinite(result.value):
            raise ValueError("Nonfinite image objective")
        if not gradient:
            return None
        if options["normalize"]:
            c = c - 2 * result.value
        dual = directory / "dual.h5"
        with h5py.File(options["weights"], "r") as src, h5py.File(dual, "x") as out:
            for k in ("weights", "layout", "half_times"):
                src.copy(k, out)
            np.multiply(x, w, out=energy)
            energy *= c
            energy /= denom
            out["coefficient"] = energy
        return dual
