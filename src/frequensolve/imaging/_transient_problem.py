"""Time-domain (transient) FWI with the everyday imaging vocabulary.

``ImagingProblem`` becomes a :class:`TransientImagingProblem` when its observed
data are time traces of a :class:`~frequensolve.TransientJob` or when ``time=``
is given for recorded traces. Every objective evaluation is one
``TransientJob(control_sensitivities=...)``: Sauce steps the wave equation,
compares the traces and replays the adjoint from bounded checkpoints.

Solver routes (feature detection on the solver's ``--capabilities-json``
catalog, never on version numbers):

* ``native``: the solver lists ``imaging.transient.waveform``. Line-search
  trials send ``value_only`` (no adjoint sweep) and Sauce-owned control
  layouts (``MeshParameters``) are discovered with ``state_output`` /
  ``manifest`` / ``min_support``.
* ``full``: older builds (Sauce next 619a5a176) accept neither key. Every
  evaluation computes the objective and its gradient (a trial's gradient is
  kept for the optimizer), and controls must be authored by FrequenSolve
  (``DepthProfile``, ``GridParameters``): their coefficients are installed in
  the job's simulation, so no registry discovery is needed.

Model regularization (``smoothing=``, ``regularization=``) needs a solver that
lists ``imaging.transient.regularization``: Sauce then evaluates the native
Tikhonov energy inside each job, with the same material callback and stage
context as the frequency route's regularization jobs, and returns the
objective with its misfit and regularization parts and the covector with the
regularization gradient.

Physics and boundaries follow the catalog entries
``imaging.transient.fwi.<route>.<physics>`` and ``...<physics>.pml``: solvers
that list them take coupled acoustic-elastic physics and ``"pml:fixed"``
layers on the clocks they support; older solvers take acoustic or elastic
physics and a PML only on implicit acoustic Newmark, Gauss or Radau clocks.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, cast

import h5py
import numpy as np

from frequensolve.imaging._artifacts import (
    ControlRegistryManifest,
    ControlStateFile,
    ControlVectorFile,
    SmoothingConfig,
    unqualified_block_name,
)
from frequensolve.imaging._backend import content_fingerprint, fingerprint
from frequensolve.imaging._block_digest import block_digest
from frequensolve.imaging.controls import ControlSpace, ControlState, ControlVector
from frequensolve.imaging.data import MissingPolicy, ObservedData, TraceStoreRef
from frequensolve.imaging.misfit import Loss, Misfit, Normalization
from frequensolve.imaging.problem import (
    _FRS_AUTHORED_KINDS,
    ImagingProblem,
    _project_path,
    _resolve_path,
    _Shared,
    _smoothing_identity,
    _vector_from_file,
)
from frequensolve.imaging.time_window import passband_hz
from frequensolve.inversion.validation import gradient_taylor_test
from frequensolve.orchestrator.sites.execution import normalize_rank_options
from frequensolve.seismic.trace_conversion import (
    _axis,
    _same_time_clock,
    _uniform_time_step,
)
from frequensolve.simulation.jobs._transient_fwi import transient_fwi_support
from frequensolve.simulation.jobs.transient import TransientJob
from frequensolve.simulation.simulation import SeismicSimulation
from frequensolve.simulation.time import TimeFunction, TimeIntegration
from frequensolve.units import _scalar_in_units

__all__ = ["TransientImagingProblem", "TransientLinearization"]

logger = logging.getLogger(__name__)

_MATERIAL_KINDS = frozenset({"profile", "grid", "mesh"})
#: Catalog entry of builds that accept ``value_only`` and transient registry keys.
NATIVE_CAPABILITY = "imaging.transient.waveform"
WASSERSTEIN_CAPABILITY = "imaging.transient.wasserstein"
#: Catalog entry of builds that evaluate model regularization inside the job.
REGULARIZATION_CAPABILITY = "imaging.transient.regularization"
_REGULARIZATION_SOLVER = (
    f"transient model regularization needs a Sauce build that lists "
    f"{REGULARIZATION_CAPABILITY} (Sauce 0.9.0 from branch transient-regularization "
    "c752f4f28 or later); update Sauce or remove regularization=/smoothing="
)
PROXIMAL_CAPABILITY = "imaging.transient.proximal_regularization"
_PROXIMAL_SOLVER = (
    f"transient TV/TGV regularization needs a Sauce build that lists "
    f"{PROXIMAL_CAPABILITY} (branch transient-regularization); update Sauce or "
    "use im.Tikhonov"
)
_FIRST_ORDER = (
    "transient FWI provides objective values and gradients (no Jacobian, normal "
    "or curvature); use im.FWI with im.LBFGS"
)
_UNSET: Any = object()
#: Stored planes per state (displacement, velocity, acceleration and a
#: scheme auxiliary): an upper bound for the history size estimate.
_STATE_PLANES = 4
#: Sauce's default explicit CFL number (``Time/cfl``).
_DEFAULT_CFL = 0.9


def _misfit_payload(
    misfit: Misfit, band: Optional[Tuple[float, float]]
) -> Dict[str, Any]:
    """Serialize ``misfit`` as ``control_sensitivities.misfit`` (validated separately)."""

    loss, comparison = _loss_and_comparison(misfit)
    payload: Dict[str, Any] = {"comparison": comparison}
    if comparison == "waveform" and loss is not None and loss.kind != "l2":
        payload["objective"] = loss.to_fs()
    if band is not None:
        payload["band_hz"] = [float(band[0]), float(band[1])]
    if misfit.windows:
        payload["windows"] = [window.to_fs() for window in misfit.windows]
    return payload


def _loss_and_comparison(misfit: Misfit) -> Tuple[Optional[Loss], str]:
    explicit = misfit.explicit_terms
    if explicit:
        return explicit[0].loss, explicit[0].comparison.kind
    assert misfit.comparison is not None
    return misfit.loss, misfit.comparison.kind


def _misfit_errors(misfit: Misfit, groups: List[str]) -> List[str]:
    """Return why ``misfit`` cannot be a native transient receiver objective."""

    errors: List[str] = []
    terms = misfit.objective_terms(groups)
    if Counter(term.receiver_group for term in terms) != Counter(groups):
        errors.append(
            "transient FWI applies one objective to all receivers; include each "
            "receiver group exactly once or use a single shared Misfit"
        )
    kinds = {term.comparison.kind for term in terms}
    unsupported = sorted(kinds - {"waveform", "wasserstein"})
    if unsupported:
        errors.append(
            f"transient FWI compares waveforms or Wasserstein transport (misfit "
            f"uses {unsupported}); use im.Misfit.l2() or im.Misfit.wasserstein()"
        )
    identities = {
        (repr(term.loss.to_fs()), term.comparison.kind, term.weight) for term in terms
    }
    if len(identities) > 1:
        errors.append(
            "transient FWI applies one loss and comparison to every receiver group; "
            "use one Misfit without per-group terms or weights"
        )
    if any(term.weight != 1.0 for term in terms):
        errors.append("transient FWI does not weight receiver groups; omit weights=")
    default = Normalization().to_fs()
    if any(term.normalization.to_fs() != default for term in terms):
        errors.append(
            "transient FWI compares traces in their physical units; omit "
            "normalization= and noise_std="
        )
    if any(
        term.comparison.kind == "wasserstein" and term.loss.kind != "l2"
        for term in terms
    ):
        errors.append(
            "Misfit.wasserstein() has its own transport cost; drop the loss or use "
            "im.Misfit.huber()/... for waveform comparisons"
        )
    if (
        misfit.preprocess
        or misfit.group_preprocess
        or misfit.include_default_preprocess
        or any(term.preprocess for term in terms)
    ):
        errors.append(
            "transient FWI applies only band= and windows= to the traces; remove the "
            "Preprocess hooks"
        )
    projections = (
        list(misfit.projection.values())
        if isinstance(misfit.projection, Mapping)
        else [misfit.projection]
    )
    if any(projection.kind != "identity" for projection in projections):
        errors.append(
            "transient FWI compares the recorded components; remove projection="
        )
    return errors


@dataclass(frozen=True)
class TransientLinearization:
    """Objective value and optional gradient of one transient evaluation.

    Attributes:
        job: The :class:`~frequensolve.TransientJob` that evaluated it.
        point: Active control vector of the evaluated model.
        value: Objective: the data term (waveform: half the sum of squared
            residuals; Wasserstein: summed transport cost in seconds squared)
            plus the native model regularization of a
            :meth:`TransientImagingProblem.regularized` view.
        gradient: Covector on :attr:`space` (regularization included), or
            ``None`` for a value-only trial.
        route: ``"native"`` (value-only trials) or ``"full"`` (every
            evaluation computes the gradient); see the module notes.
        regularization_value: The model regularization part of ``value``.
        state: Complete control state of the evaluated model.
    """

    job: TransientJob
    point: ControlVector
    value: float
    gradient: Optional[ControlVector]
    route: str = "full"
    regularization_value: float = 0.0
    state: Optional[ControlState] = None

    @property
    def data_value(self) -> float:
        """Return the data (trace misfit) part of :attr:`value`."""

        return self.value - self.regularization_value

    @property
    def space(self) -> ControlSpace:
        return self.point.space

    @property
    def jacobian(self) -> Any:
        raise ValueError(_FIRST_ORDER)

    @property
    def normal(self) -> Any:
        raise ValueError(_FIRST_ORDER)


@dataclass
class _TransientContext:
    """Settings shared by a transient problem and all of its views."""

    template: TransientJob
    store: Path
    physical_sources: bool
    missing: Optional[MissingPolicy]
    # Explicit ``slots``/``ram_slots``; ``None`` sizes the budget per job.
    replay: Optional[Dict[str, int]]
    replay_memory: float
    observed_job: Optional[TransientJob] = None
    external_sources: Dict[str, Optional[str]] = field(default_factory=dict)
    dofs: Optional[int] = None
    logged_budget: Optional[Dict[str, int]] = None
    cache: "OrderedDict[str, TransientLinearization]" = field(
        default_factory=OrderedDict
    )
    route: Optional[str] = None
    construction_errors: List[str] = field(default_factory=list)


class TransientImagingProblem(ImagingProblem):
    """Time-domain FWI problem: value and gradient from native transient jobs.

    Build it with :class:`ImagingProblem` and time-domain observed data, or
    with :meth:`ImagingProblem.from_forward`. It follows the frequency-domain
    protocol (:meth:`restrict`, :meth:`linearize`, :meth:`value`,
    :meth:`gradient`, :attr:`state`) so :class:`~frequensolve.imaging.FWI`,
    :class:`~frequensolve.imaging.Stage` and :class:`~frequensolve.imaging.LBFGS`
    work unchanged; stages select a passband with ``band=`` instead of
    frequencies.

    Args:
        simulation: Starting model; its controls are installed per evaluation.
        controls: Material controls (``DepthProfile``, ``GridParameters``,
            ``MeshParameters``).
        observed: Time traces: a :class:`~frequensolve.TransientJob`,
            ``im.ObservedData(job)``, or a trace store written by
            ``fs.convert_traces`` (then pass ``time`` and ``source``).
        misfit: ``im.Misfit.l2()`` (default), a robust loss, or
            ``im.Misfit.wasserstein()``; ``windows=`` select time intervals.
        time: Simulation clock; defaults to the observed job's.
        source: Source wavelet; defaults to the observed job's.
        point_source: ``"dirac"`` (required by transient FWI); defaults to the
            observed job's.
        submit_options: Optional keyword arguments passed to the site's
            ``submit`` method for every evaluation, as in frequency-domain FWI.
            The site chooses the rank count unless explicitly overridden.
        slots, ram_slots: Checkpoint budget of the adjoint replay. By
            default the whole state history is kept in memory (no forward
            recomputation) when it fits in ``replay_memory``; above it the
            replay keeps as many states as fit and recomputes the rest.
        replay_memory: Memory for the stored history, bytes or a Pint
            quantity; defaults to 25 % of the site's memory (this machine's
            for local sites, 2 GiB when the site does not report it).
        forward: Explicit forward template (:meth:`ImagingProblem.from_forward`).
        smoothing: Native model regularization inherited by FWI stages
            (Tikhonov; needs a solver that lists
            ``imaging.transient.regularization``), as for frequency problems.
    """

    propagation_domain = "time"

    def __init__(
        self,
        simulation: Any,
        *,
        controls: Any,
        observed: Any,
        misfit: Optional[Misfit] = None,
        time: Optional[TimeIntegration] = None,
        source: Optional[TimeFunction] = None,
        point_source: Optional[str] = None,
        frequencies: Any = None,
        site: Any = None,
        smoothing: Any = None,
        workdir: Any = None,
        name: str = "imaging",
        min_support: Optional[float] = None,
        submit_options: Optional[Mapping[str, Any]] = None,
        cache_capacity: int = 2,
        slots: Optional[int] = None,
        ram_slots: Optional[int] = None,
        replay_memory: Any = None,
        forward: Optional[TransientJob] = None,
        outputs: Any = None,
        kernel_derivative: Any = None,
        patches: Any = None,
    ) -> None:
        unsupported = {
            "frequencies": (
                frequencies,
                "frequencies= selects frequency-domain FWI, but the observed data "
                "are time traces; omit frequencies= (stages select band=)",
            ),
            "kernel_derivative": (
                kernel_derivative,
                "kernel_derivative= is a frequency-domain spectral objective; use "
                "Misfit windows= for time intervals",
            ),
            "patches": (
                patches,
                "transient FWI updates the full domain; omit patches=",
            ),
            "outputs": (outputs, "transient FWI jobs write no visualization outputs"),
        }
        for value, message in unsupported.values():
            if value is not None:
                raise ValueError(message)
        if misfit is not None and not isinstance(misfit, Misfit):
            raise TypeError(
                "misfit must be im.Misfit.l2(), a robust loss or im.Misfit.wasserstein()"
            )
        observed_data = (
            observed if isinstance(observed, ObservedData) else ObservedData(observed)
        )
        template = _template(
            simulation, observed_data, forward, time, source, point_source
        )
        problem_name = str(name).strip()
        root = (
            Path(workdir).expanduser().resolve()
            if workdir is not None
            else _project_path(simulation) / "imaging" / problem_name
        )
        store, physical, missing = _observed_store(
            observed_data, template, root, simulation
        )
        shared = _Shared(
            simulation,
            controls=controls,
            observed=ObservedData(
                TraceStoreRef(
                    store,
                    source_basis="source_geometry" if physical else None,
                    missing=missing,
                )
            ),
            misfit=Misfit.l2() if misfit is None else misfit,
            frequencies=None,
            site=site,
            smoothing=smoothing,
            workdir=root,
            name=name,
            min_support=min_support,
            submit_options=submit_options,
            cache_capacity=cache_capacity,
            time_domain=True,
        )
        shared.observed_source = observed
        # Fingerprint the same physical sections the job will propagate, even
        # when a caller supplies an explicit base simulation. Do not persist a
        # second acquisition or include output files in checkpoint metadata.
        if forward is not None:
            identity_job = copy.copy(template)
            identity_job.simulation = shared.simulation
            overrides = identity_job._simulation_overrides_payload()
            overrides.pop("Outputs", None)
            shared.identity_simulation = identity_job._simulation_with_overrides(
                overrides
            )
        replay = None
        if slots is not None or ram_slots is not None:
            if slots is None:
                raise ValueError("ram_slots= needs slots=")
            ram_slots = slots if ram_slots is None else ram_slots
            if (
                any(
                    isinstance(x, bool) or not isinstance(x, (int, np.integer))
                    for x in (slots, ram_slots)
                )
                or not 1 <= slots
                or not 0 <= ram_slots <= slots
            ):
                raise ValueError(
                    "the replay budget must satisfy 1 <= slots and "
                    "0 <= ram_slots <= slots"
                )
            replay = {"slots": int(slots), "ram_slots": int(ram_slots)}
        if replay_memory is None:
            memory = _site_memory_bytes(site)
            budget = 2.0 * 1024**3 if memory is None else 0.25 * memory
        else:
            budget = _scalar_in_units(replay_memory, "byte", "replay_memory")
            if not np.isfinite(budget) or budget <= 0:
                raise ValueError("replay_memory must be positive")
        shared.transient = _TransientContext(  # type: ignore[attr-defined]
            template,
            store,
            physical,
            missing,
            replay,
            float(budget),
            observed_job=observed_data.transient_job,
            external_sources=(
                shared.external_sources()
                if observed_data.transient_job is not None
                else {}
            ),
            dofs=(
                None
                if observed_data.transient_job is None
                else _job_dofs(observed_data.transient_job)
            ),
        )
        self._patches = None
        self._patch_runtime = None
        self._prepared_patches = None
        self._shared = shared
        self._init_view()

    # -- settings -------------------------------------------------------------

    @property
    def _transient(self) -> _TransientContext:
        return cast(_TransientContext, self._shared.transient)  # type: ignore[attr-defined]

    @property
    def template(self) -> TransientJob:
        """Return the forward template: clock, wavelet and point-source treatment."""

        return self._transient.template

    @property
    def time(self) -> TimeIntegration:
        """Return the simulation clock shared by the observed and predicted traces."""

        return self._transient.template.resolved_time

    @property
    def observed_store(self) -> Path:
        """Return the observed trace store compared by every evaluation."""

        return self._transient.store

    @property
    def band(self) -> Optional[Tuple[float, float]]:
        """Return this view's trace passband in Hz (``None``: full band)."""

        return self._overrides.get("band_hz")

    @property
    def frequencies(self) -> List[Any]:
        return []

    def __repr__(self) -> str:
        return (
            f"TransientImagingProblem(name={self.name!r}, blocks="
            f"{list(self.space.blocks)}, band={self.band}, misfit={self.misfit!r})"
        )

    # -- views ----------------------------------------------------------------

    def restrict(
        self,
        frequencies: Any = None,
        active: Any = None,
        *,
        band: Any = _UNSET,
        misfit: Optional[Misfit] = None,
        loss: Any = None,
        support: str = "inherit",
        min_support: Any = _UNSET,
        smoothing: Any = _UNSET,
        weights: Any = _UNSET,
        kernel_derivative: Any = _UNSET,
        patches: Any = _UNSET,
    ) -> "TransientImagingProblem":
        """Return a stage view with a trace passband, misfit and active blocks.

        ``band=(low, high) * u.Hz`` (or numbers in Hz) filters the predicted
        and observed traces before windowing; ``band=None`` restores the full
        band. ``misfit``/``loss`` switch the objective for the stage.
        ``smoothing=`` replaces the native model regularization that FWI
        stages inherit (see :meth:`regularized`).
        """

        if frequencies is not None:
            raise ValueError(
                "a transient problem solves no frequencies; select a passband with "
                "restrict(band=(low, high) * u.Hz)"
            )
        for label, value in (
            ("weights", weights),
            ("kernel_derivative", kernel_derivative),
            ("patches", patches),
        ):
            if value is not _UNSET and value is not None:
                raise ValueError(f"transient FWI stages take no {label}=")
        extra: Dict[str, Any] = {}
        if min_support is not _UNSET:
            extra["min_support"] = min_support
        if smoothing is not _UNSET:
            extra["smoothing"] = smoothing
        view = cast(
            TransientImagingProblem,
            super().restrict(
                active=active, misfit=misfit, loss=loss, support=support, **extra
            ),
        )
        if band is not _UNSET:
            if band is None:
                view._overrides.pop("band_hz", None)
            else:
                view._overrides["band_hz"] = passband_hz(band)
            report = view.capabilities()
            if report["errors"]:
                raise ValueError(
                    "transient FWI stage is not supported: "
                    + "; ".join(report["errors"])
                )
        return view

    @property
    def regularization(self) -> Optional["TransientRegularization"]:
        """Return the model regularization evaluated in this view's jobs."""

        return self._overrides.get("transient_regularization")

    @property
    def proximal_regularization(self) -> Any:
        """Return this view's TV/TGV term (an ``im.NativeRegularization``).

        Transient jobs do not evaluate it: FWI binds it like the frequency
        route (``NativeRegularization.bind`` with a transient linearization)
        and takes proximal gradient steps whose values and constrained
        proximal maps Sauce solves in ``--smooth`` regularization jobs on the
        stage's transient job.
        """

        return self._overrides.get("transient_proximal")

    def regularized(
        self, regularization: Any = _UNSET, *, model: Any = None
    ) -> "TransientImagingProblem":
        """Return a view whose jobs add native model regularization.

        Sauce evaluates the energy inside each transient job with the material
        callback of the frequency route's regularization jobs: the objective
        becomes misfit plus regularization (value-only trials included) and
        the covector holds the regularization gradient. ``regularization`` is
        an ``im.Tikhonov``, ``im.TV``, ``im.TGV``, an
        ``im.NativeRegularization`` or a smoothing configuration (default:
        this view's ``smoothing``); ``None`` or ``False`` removes it. TV and
        TGV are not differentiable: the view records them as
        :attr:`proximal_regularization` for FWI's proximal gradient steps
        instead, and its jobs evaluate the data misfit only. Weights and amplitude
        scales are prepared at ``model`` (default: this view's state) by the
        first job, whose context every later job reuses, and wavelength
        weights use that model's sizing wavespeed and the top of the trace
        passband (else the mesh adaptation frequency). FWI applies stage and
        workflow regularization this way; call it directly for gradient checks
        or custom loops.
        """

        if regularization is _UNSET:
            regularization = self.smoothing
        view = cast(TransientImagingProblem, super().restrict())
        native = _native_specification(regularization)
        view._overrides.pop("transient_regularization", None)
        view._overrides.pop("transient_proximal", None)
        if native is None:
            return view
        report = self._solver_catalog()
        if report is not None:
            capability, message = _required_capability(native)
            if not report.supports(capability):
                raise ValueError(message)
        if native.smoothing.kind != "tikhonov":
            view._overrides["transient_proximal"] = native
            return view
        state = self._linearization_point(model)
        if state is None:
            # Sauce owns the layout: discover it before writing the stage model.
            self._discover_registry()
            state = self._linearization_point(model)
        assert state is not None
        view._overrides["transient_regularization"] = TransientRegularization(
            native, view, state
        )
        return view

    def with_controls(self, *_: Any, **__: Any) -> Any:
        raise ValueError(
            "transient FWI keeps one control layout across stages; build a new "
            "problem for another layout"
        )

    def clear_cache(self) -> None:
        """Forget evaluations shared by all views of this transient problem."""
        super().clear_cache()
        self._transient.cache.clear()

    def identity(self) -> Dict[str, Any]:
        """Include the clock, wavelet, passband and misfit in the identity."""

        context = self._transient
        template = context.template
        identity = {
            **super().identity(),
            "domain": "time",
            "time": template._time_payload(),
            "transient_misfit": _misfit_payload(self.misfit, self.band),
        }
        # Construction checked the original pairing. Repeat the advisory only
        # when an external dependency of the forward operator changes.
        external = identity.get("external_sources", {})
        if context.observed_job is not None and external != context.external_sources:
            _physical_job(context.observed_job, self._shared.identity_simulation)
            context.external_sources = external
        if self.regularization is not None:
            identity["transient_regularization"] = self.regularization.identity()
        return identity

    # -- validation -----------------------------------------------------------

    def capabilities(self, *, extension: Any = None) -> Dict[str, Any]:
        """Validate the transient FWI setup statically (no job is submitted).

        Returns ``errors`` (combinations Sauce rejects; each names the fix),
        ``warnings``, the solver ``route`` when the site's solver catalog is
        known (``"native"`` or ``"full"``) and the trace ``band``. Physics,
        boundaries and clock are checked against the catalog's
        ``imaging.transient.fwi.<route>.<physics>[.pml]`` entries; an unknown
        catalog is assumed to list them, with a warning when the setup needs
        them.
        """

        shared = self._shared
        context = self._transient
        template = context.template
        simulation = shared.simulation
        errors: List[str] = list(context.construction_errors)
        warnings: List[str] = []
        if extension is not None:
            errors.append("transient FWI updates material controls; remove extension")
        report = self._solver_catalog()
        ranks = normalize_rank_options(shared.submit_options).get("ranks_per_task")
        if (
            ranks is not None
            and ranks > 1
            and shared.identity_simulation.physics == "coupled"
        ):
            errors.append("Coupled transient FWI requires one MPI rank per task")
        support, notes = transient_fwi_support(
            shared.identity_simulation, template.time, report
        )
        errors.extend(support)
        warnings.extend(notes)
        model = getattr(simulation, "model", None)
        attenuation = getattr(model, "attenuation_model", None)
        if isinstance(attenuation, str) and attenuation.strip().lower() not in {"none"}:
            errors.append(
                f"transient FWI supports lossless media; model "
                f"{getattr(model, 'name', '')!r} uses attenuation_model="
                f"{attenuation!r}; set attenuation_model='none'"
            )
        blocks = list(self.space.resolved_blocks) if shared.space.resolved else []
        others = [block.name for block in blocks if block.kind not in _MATERIAL_KINDS]
        if others:
            errors.append(
                "transient FWI updates material controls (DepthProfile, "
                "GridParameters, MeshParameters); remove " + ", ".join(others)
            )
        errors.extend(_template_errors(template))
        names = [group.name for group in shared.groups]
        misfit = self.misfit
        errors.extend(_misfit_errors(misfit, names))
        time = template.resolved_time
        band = self.band
        if band is not None and time.dt is not None:
            nyquist = 0.5 / float(time.dt)
            if band[1] > nyquist:
                errors.append(
                    f"band {band[0]:g}-{band[1]:g} Hz exceeds the Nyquist frequency "
                    f"{nyquist:g} Hz of the {float(time.dt) * 1e3:g} ms clock; lower "
                    "the band or the time step"
                )
        if misfit.windows and time.dt is not None:
            start, end = float(time.start), float(time.actual_end)
            wasserstein = _loss_and_comparison(misfit)[1] == "wasserstein"
            step = float(time.dt)
            tol = min(
                0.01 * step,
                float(np.finfo(np.float32).eps)
                * max(abs(start), abs(end), end - start + step),
            )
            for window in misfit.windows:
                if window.start < start - tol or window.end > end + tol:
                    errors.append(
                        f"{window!r} lies outside the record {start:g}-{end:g} s"
                    )
                elif wasserstein and (window.end - window.start) + 2 * tol < step:
                    errors.append(
                        f"{window!r} holds fewer than two samples of the "
                        f"{float(time.dt) * 1e3:g} ms clock; Wasserstein needs two"
                    )
        route = None
        regularized = self.regularization is not None or self.smoothing is not None
        if regularized:
            try:
                _native_specification(
                    self.smoothing
                    if self.regularization is None
                    else self.regularization.regularization
                )
            except (TypeError, ValueError) as error:
                errors.append(str(error))
        if report is not None:
            route = "native" if report.supports(NATIVE_CAPABILITY) else "full"
            if regularized:
                try:
                    capability, message = _required_capability(
                        _native_specification(
                            self.smoothing
                            if self.regularization is None
                            else self.regularization.regularization
                        )
                    )
                    if not report.supports(capability):
                        errors.append(message)
                except (TypeError, ValueError):
                    pass
            if (
                route == "native"
                and _loss_and_comparison(misfit)[1] == "wasserstein"
                and not report.supports(WASSERSTEIN_CAPABILITY)
            ):
                errors.append(
                    f"this Sauce build does not advertise {WASSERSTEIN_CAPABILITY}; "
                    "update Sauce or use im.Misfit.l2()"
                )
            if route == "full" and shared.sauce_owned:
                errors.append(_discovery_error(self))
        elif shared.sauce_owned:
            warnings.append(
                "MeshParameters need a Sauce build that advertises "
                f"{NATIVE_CAPABILITY} (transient control-registry discovery)"
            )
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "domain": "time",
            "procs_per_job": ranks,
            "blocks": list(self.space.blocks),
            "kinds": sorted({block.kind for block in blocks}),
            "comparisons": [_loss_and_comparison(misfit)[1]],
            "band": band,
            "route": route,
            "frequencies": [],
            "smoothing": _smoothing_identity(self.smoothing, self.simulation),
            "regularization": (
                None if self.regularization is None else self.regularization.payload()
            ),
        }

    def _solver_catalog(self) -> Any:
        """Return the site's solver catalog, or ``None`` when not (yet) known."""

        query = getattr(self.site, "solver_capabilities", None)
        if not callable(query):
            return None
        from frequensolve.solver import solver_backend_selection

        report = query(**solver_backend_selection(self._shared.identity_simulation))
        if report is None or getattr(report, "operations", None) is None:
            return None
        return report

    def _route(self) -> str:
        """Return the solver route; ``native`` only when the catalog lists it."""

        context = self._transient
        if context.route is None:
            report = self._solver_catalog()
            context.route = (
                "native"
                if report is not None and report.supports(NATIVE_CAPABILITY)
                else "full"
            )
            logger.info(
                "transient FWI uses the %s route (%s %s)",
                context.route,
                NATIVE_CAPABILITY,
                "advertised" if context.route == "native" else "not advertised",
            )
        return context.route

    # -- evaluation -----------------------------------------------------------

    def _discover_registry(self) -> None:
        if self._route() != "native":
            raise ValueError(_discovery_error(self))
        self._evaluate(self._shared.authored, gradient=False)

    def linearize(  # type: ignore[override]
        self, v: Any = None, *, gradient: bool = True, **options: Any
    ) -> TransientLinearization:
        """Evaluate the transient objective (and its gradient) at ``v``."""

        if any(value is not None and value is not False for value in options.values()):
            raise ValueError(_FIRST_ORDER)
        report = self.capabilities()
        if report["errors"]:
            raise ValueError(
                "transient FWI problem is not supported: " + "; ".join(report["errors"])
            )
        return self._evaluate(self._linearization_point(v), gradient=gradient)

    def _evaluate(
        self, state: Optional[ControlState], *, gradient: bool
    ) -> TransientLinearization:
        shared = self._shared
        context = self._transient
        route = self._route()
        if route != "native":
            # Older builds always run the adjoint: keep the trial's gradient.
            gradient = True
        key = self._fingerprint(state)
        cached = context.cache.get(key)
        if cached is not None and (cached.gradient is not None or not gradient):
            context.cache.move_to_end(key)
            return cached
        discover = shared.baseline is None and shared.sauce_owned
        self._sync_simulation(state)
        request = self._request(state, key, gradient=gradient, discover=discover)
        job = self._job(request)
        self.backend.run(job)
        context.dofs = _job_dofs(job) or context.dofs
        if discover:
            shared.adopt_baseline(
                ControlStateFile.read(_product(job, "control_state", "baseline.h5")),
                ControlRegistryManifest.load(
                    _product(job, "control_registry", "registry.json")
                ),
            )
            state = shared.authored
            key = self._fingerprint(state)
        assert state is not None
        regularization = self.regularization
        if regularization is None:
            value = job.control_objective_value
            part = 0.0
        else:
            terms = job.control_objective_terms
            value, part = terms["value"], terms["regularization"]
            if (
                not np.isfinite(part)
                or part < 0
                or not terms["regularization_in_gradient"]
            ):
                raise ValueError(
                    f"transient FWI job {job.name!r} returned no Tikhonov "
                    f"regularization (value {part!r})"
                )
            regularization.adopt(job)
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"transient FWI job {job.name!r} returned an invalid objective {value!r}"
            )
        covector = None
        if gradient:
            artifact = ControlVectorFile.read(job.control_gradient_file, native=True)
            covector = _vector_from_file(artifact, self.space)
        linearization = TransientLinearization(
            job,
            state.vector(self.space),
            float(value),
            covector,
            route,
            regularization_value=float(part),
            state=state,
        )
        context.cache[key] = linearization
        context.cache.move_to_end(key)
        while len(context.cache) > max(shared.cache.capacity, 1):
            context.cache.popitem(last=False)
        return linearization

    def _request(
        self,
        state: Optional[ControlState],
        key: str,
        *,
        gradient: bool,
        discover: bool,
    ) -> Dict[str, Any]:
        """Return the ``control_sensitivities`` request of one evaluation."""

        context = self._transient
        names = list(self._shared.space.blocks)
        request: Dict[str, Any] = {
            "observed": str(context.store),
            # Every block, so a stage restriction keeps the inactive values.
            "active": [unqualified_block_name(name) for name in names],
            "gradient": "gradient.h5",
            "objective": "objective.h5",
            "misfit": _misfit_payload(self.misfit, self.band),
            **self._replay(),
        }
        if context.missing is not None:
            request["observed_missing"] = context.missing
        if context.physical_sources:
            request["observed_source_basis"] = "source_geometry"
        if self._transient.route == "native":
            if not gradient:
                request["value_only"] = True
            if discover:
                request.update(state_output="baseline.h5", manifest="registry.json")
                if self.min_support is not None:
                    request["min_support"] = self.min_support
        if (
            not discover
            and state is not None
            and not self._inline_authoring()
            and not self._is_authored(state)
        ):
            baseline = self._complete_state_file(state)
            path = self.workdir / key.split(":")[-1][:16] / "current.h5"
            path.parent.mkdir(parents=True, exist_ok=True)
            ControlVectorFile(
                {name: baseline[name] for name in names},
                native=True,
                control_spaces={
                    name: baseline.control_spaces[name]
                    for name in names
                    if name in baseline.control_spaces
                },
            ).write(path)
            request["current"] = str(path)
        if self.regularization is not None:
            request["Regularization"] = self.regularization.payload()
        return request

    def _replay(self) -> Dict[str, int]:
        """Return the checkpoint budget of the next evaluation.

        Explicit ``slots``/``ram_slots`` win. Otherwise every state is kept in
        memory when the history fits in ``replay_memory``; the state size is
        learned from the observed job or the previous evaluation (an empty
        mapping leaves Sauce's own default for the very first evaluation).
        """

        context = self._transient
        if context.replay is not None:
            return dict(context.replay)
        if context.dofs is None:
            return {}
        template = context.template
        steps = _steps(template.resolved_time)
        acquisition = cast(
            SeismicSimulation, self._shared.identity_simulation
        ).acquisition
        # Replay stores one state per propagated RHS. Avoid loading the names
        # of every shot when no boundary load can share a source field.
        if acquisition.boundary_loadings:
            sources = acquisition.known_source_field_count()
        elif acquisition.source_encoding is not None:
            sources = acquisition.source_encoding.field_count
        else:
            sources = acquisition.known_source_point_count()
            geometry = acquisition.source_geometry
            if (
                sources is None
                and geometry is not None
                and geometry.file is not None
                and Path(geometry.file).is_file()
            ):
                with h5py.File(geometry.file, "r") as store:
                    sources = len(store[geometry.dataset])
        if not sources:
            return {}
        state = float(context.dofs) * sources * 8.0 * _STATE_PLANES
        slots = int(min(steps + 1, max(1, context.replay_memory // state)))
        budget = {"slots": slots, "ram_slots": slots}
        if budget != context.logged_budget:
            logger.info(
                "transient FWI replay keeps %d of %d states in memory (%.3g MB of "
                "%.3g MB budget)%s",
                slots,
                steps + 1,
                slots * state / 1e6,
                context.replay_memory / 1e6,
                "" if slots > steps else "; the rest are recomputed",
            )
            context.logged_budget = budget
        return budget

    def _job(self, request: Mapping[str, Any]) -> TransientJob:
        template = self._transient.template
        job = TransientJob(
            self.backend.job_name("transient"),
            self._shared.simulation,
            time=copy.deepcopy(template.resolved_time),
            source=copy.deepcopy(template.source),
            point_source=template.point_source,
            control_sensitivities=request,
            simulation_overrides=copy.deepcopy(template.simulation_overrides),
        )
        if hasattr(template, "_imported_point_source"):
            job._imported_point_source = copy.deepcopy(template._imported_point_source)
        if "Regularization" in request and self.regularization is not None:
            job._assumed_units = (
                *job._assumed_units,
                *getattr(self.regularization, "_assumed_units", ()),
            )
        return job

    def dry_run(self, v: Any = None) -> Dict[str, Any]:
        """Describe the next evaluation job at ``v`` without submitting anything."""

        shared = self._shared
        state = shared.state if v is None else self._state_at(v, discover=False)
        key = self._fingerprint(state)
        route = self._route()
        discover = shared.baseline is None and shared.sauce_owned
        request = self._request(state, key, gradient=True, discover=discover)
        payload = self.backend.dry_run(self._job(request))
        payload.update(
            fingerprint=key,
            route=route,
            registry_discovery=discover,
            capabilities=self.capabilities(),
        )
        return payload

    def check(
        self,
        v: Any = None,
        *,
        direction: Any = None,
        seed: int = 0,
        steps: Any = (1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3),
        **_: Any,
    ) -> Dict[str, Any]:
        """Taylor-test the gradient against objective values along ``direction``.

        ``direction`` defaults to a random vector of the active space.
        """

        lin = self.linearize(v, gradient=True)
        space = lin.space
        dv = space.random(seed) if direction is None else direction
        values = getattr(dv, "values", dv)
        base = lin.point.values

        def objective(m: np.ndarray) -> float:
            return self.linearize(ControlVector(m, space), gradient=False).value

        def gradient(m: np.ndarray) -> np.ndarray:
            result = self.linearize(ControlVector(m, space), gradient=True).gradient
            assert result is not None
            return result.values

        taylor = gradient_taylor_test(objective, gradient, base, values, steps=steps)
        return {"taylor": taylor, "passed": bool(taylor["passed"])}

    # -- first-order only -----------------------------------------------------

    def jacobian(self, v: Any = None) -> Any:
        raise ValueError(_FIRST_ORDER)

    def normal(self, v: Any = None) -> Any:
        raise ValueError(_FIRST_ORDER)

    def forward(self, v: Any = None) -> Any:
        raise ValueError(
            "transient FWI returns objective values and gradients; run a "
            "fs.TransientJob with problem.simulation_at(v) for predicted traces"
        )

    def residual(self, v: Any = None) -> Any:
        raise ValueError(
            "transient FWI evaluates residuals inside Sauce; compare traces of a "
            "fs.TransientJob run on problem.simulation_at(v)"
        )

    def observed_vector(self) -> Any:
        raise ValueError(
            "transient observed data are time traces; read them with "
            "problem.template / fs.TransientJob traces"
        )

    def rwi(self, *_: Any, **__: Any) -> Any:
        raise ValueError("RWI is frequency-domain only")

    def awi(self, *_: Any, **__: Any) -> Any:
        raise ValueError("AWI is frequency-domain only")

    def extend(self, *_: Any, **__: Any) -> Any:
        raise ValueError("transient FWI updates material controls; no extensions")

    def focus(self, *_: Any, **__: Any) -> Any:
        raise ValueError("focusing objectives are frequency-domain only")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _native_specification(regularization: Any) -> Any:
    """Return the native specification of a transient stage, or ``None``.

    Accepts ``im.Tikhonov``, ``im.TV``, ``im.TGV``, ``im.NativeRegularization``
    and smoothing configurations (``SmoothingConfig`` or a mapping); zero
    strength and ``kind="none"`` mean no regularization. Sums and scaled
    terms are not supported.
    """

    from ._native_regularization import NativeRegularization
    from .regularization import TGV, TV, Tikhonov

    if regularization is None or regularization is False:
        return None
    if isinstance(regularization, TransientRegularization):
        return regularization.regularization
    if isinstance(regularization, (Tikhonov, TV, TGV)):
        if isinstance(regularization, (Tikhonov, TV)) and regularization.alpha == 0:
            return None
        reference = getattr(regularization, "reference", None)
        if reference is not None and not isinstance(reference, ControlState):
            raise TypeError(
                "transient Tikhonov/TV needs a complete ControlState reference "
                "(e.g. problem.state.with_update(vector))"
            )
        config = (
            SmoothingConfig(
                kind="tgv",
                alpha1=regularization.alpha1,
                alpha2=regularization.alpha2,
                epsilon=regularization.epsilon,
            )
            if isinstance(regularization, TGV)
            else SmoothingConfig(
                kind="tv" if isinstance(regularization, TV) else "tikhonov",
                alpha=regularization.alpha,
                derivative_order=regularization.order,
                epsilon=getattr(regularization, "epsilon", 1e-3),
            )
        )
        regularization = NativeRegularization(config, reference=reference)
    elif isinstance(regularization, (SmoothingConfig, Mapping)):
        regularization = NativeRegularization(regularization)
    if not isinstance(regularization, NativeRegularization):
        raise TypeError(
            "transient FWI regularizes with one native term (im.Tikhonov, im.TV, "
            "im.TGV, im.NativeRegularization or a smoothing configuration); got "
            f"{type(regularization).__name__}"
        )
    if regularization.smoothing.kind == "none":
        return None
    return regularization


def _required_capability(native: Any) -> Tuple[str, str]:
    """Return the Sauce capability (and its error) a native term needs."""

    if native.smoothing.kind == "tikhonov":
        return REGULARIZATION_CAPABILITY, _REGULARIZATION_SOLVER
    return PROXIMAL_CAPABILITY, _PROXIMAL_SOLVER


class TransientRegularization:
    """Native model regularization that Sauce evaluates inside transient jobs.

    The binding of one stage: it writes the stage model (whose sizing
    wavespeed sets wavelength weights) and the optional reference once, lets
    the first job prepare the weights and amplitude scales at that model and
    passes the prepared context to every later job, as the frequency route's
    :class:`~frequensolve.imaging.NativeRegularization` does with separate
    regularization jobs.
    """

    is_smooth = True

    def __init__(
        self,
        regularization: Any,
        problem: "TransientImagingProblem",
        state: ControlState,
    ) -> None:
        from ._native_regularization import bare_native_inputs, resolve_native_units

        space = problem.space
        self.active = [
            unqualified_block_name(name)
            for name in space.blocks
            if name.startswith("model.")
        ]
        if not self.active:
            raise ValueError("transient regularization needs model.* control blocks")
        known = set(self.active)
        unknown = set(regularization.fractional_scales or {}) - known
        if unknown:
            raise ValueError(
                f"fractional scales refer to inactive material blocks: {sorted(unknown)}"
            )
        # Requests are built outside a job's serialization: fix the bare
        # lengths and scales in the simulation's units once, here.
        self.regularization = resolve_native_units(
            regularization, space, problem.simulation
        )
        # Jobs carry the resolved values; they report the authored bare ones.
        self._assumed_units = bare_native_inputs(regularization, space)
        full = problem._shared.space
        self._model_digest = block_digest(np.ascontiguousarray(state.values))
        self._reference_digest: Optional[str] = None
        reference = regularization.reference
        if reference is not None:
            if not reference.space.without_support().equivalent(
                state.space.without_support()
            ):
                raise ValueError("native reference has a different full control layout")
            self._reference_digest = block_digest(
                np.ascontiguousarray(reference.values)
            )
        # One directory per stage binding: model, reference and context.
        key = fingerprint(**self.identity())
        root = problem.workdir / "regularization" / key.split(":")[-1][:16]
        root.mkdir(parents=True, exist_ok=True)
        self.model = root / "model.h5"
        _control_file(full, state.values).write(self.model)
        self.reference: Optional[Path] = None
        if reference is not None:
            self.reference = root / "reference.h5"
            _control_file(full, reference.values, self.active).write(self.reference)
        self.context: Optional[Path] = None
        self.context_identity: Optional[Dict[str, Any]] = None
        self._context_path = root / "regularization_context.json"

    def payload(self) -> Dict[str, Any]:
        """Return the job's ``control_sensitivities.Regularization`` request."""

        specification = self.regularization
        request: Dict[str, Any] = dict(specification.smoothing.to_control_fs())
        if specification.fractional_scales:
            request["fractional_scales"] = dict(specification.fractional_scales)
        request["active"] = list(self.active)
        request["model"] = str(self.model)
        if self.reference is not None:
            request["reference"] = str(self.reference)
        if self.context is None:
            request["context_output"] = "regularization_context.json"
        else:
            request["context"] = str(self.context)
        return request

    def identity(self) -> Dict[str, Any]:
        """Return the cache identity: configuration, stage model and reference."""

        specification = self.regularization
        return {
            "config": specification.smoothing.to_control_fs(),
            "fractional_scales": dict(specification.fractional_scales or {}),
            "active": list(self.active),
            "model": self._model_digest,
            "reference": self._reference_digest,
        }

    def adopt(self, job: TransientJob) -> None:
        """Keep the context the stage's first job prepared for every later job."""

        if self.context is not None:
            return
        identity = json.loads(job.control_regularization_context.read_text())
        self._context_path.write_text(json.dumps(identity))
        self.context = self._context_path
        self.context_identity = identity

    def checkpoint(self) -> Dict[str, Any]:
        """Return the record that lets a resumed stage reuse this context."""

        specification = self.regularization
        return {
            "config": specification.smoothing.to_control_fs(),
            "fractional_scales": dict(specification.fractional_scales or {}),
            "factor": 1.0,
            "reference": self._reference_digest,
            "context": self.context_identity,
        }

    def restore(self, recorded: Mapping[str, Any]) -> None:
        """Reuse the weights frozen at the start of an interrupted stage."""

        current = self.checkpoint()
        if recorded.get("fractional_scales", {}) != current["fractional_scales"]:
            raise ValueError("checkpoint fractional reference scales changed")
        if any(
            recorded.get(k) != current[k] for k in ("config", "factor", "reference")
        ):
            raise ValueError(
                "checkpoint regularization configuration or reference changed"
            )
        previous = recorded.get("context")
        if previous is None:
            return
        self._context_path.write_text(json.dumps(previous))
        self.context = self._context_path
        self.context_identity = dict(previous)


def _control_file(
    space: ControlSpace, values: np.ndarray, names: Optional[List[str]] = None
) -> ControlVectorFile:
    """Return the native control file of a complete state's (selected) blocks."""

    blocks = {}
    spaces = {}
    for block, sl in zip(space.resolved_blocks, space.full_slices.values()):
        name = unqualified_block_name(block.name)
        if names is not None and name not in names:
            continue
        blocks[name] = np.asarray(values[sl], dtype=float)
        if block.basis_identity:
            spaces[name] = block.basis_identity
    return ControlVectorFile(blocks, native=True, control_spaces=spaces)


def _template(
    simulation: Any,
    observed: ObservedData,
    forward: Optional[TransientJob],
    time: Optional[TimeIntegration],
    source: Optional[TimeFunction],
    point_source: Optional[str],
) -> TransientJob:
    """Return the forward template (clock, wavelet, point sources, overrides)."""

    overrides: Dict[str, Any] = {}
    observed_job = observed.transient_job
    if forward is not None:
        if not isinstance(forward, TransientJob):
            raise TypeError("forward must be a fs.TransientJob template")
        if time is not None or source is not None:
            raise ValueError(
                "from_forward takes the clock and source from the template; pass "
                "time=/source= only without a forward template"
            )
        time, source = forward.time, forward.source
        point_source = point_source or forward.point_source
        overrides = copy.deepcopy(forward.simulation_overrides)
        reference = forward
    elif observed_job is not None:
        if time is None:
            # The clock the observed traces were recorded on (an automatic
            # step resolves against the true model, not the starting one).
            try:
                time = observed_job.result_time()
            except Exception:
                time = observed_job.resolved_time
        source = observed_job.source if source is None else source
        point_source = point_source or observed_job.point_source
        reference = observed_job
    else:
        missing = [
            label
            for label, value in (("time", time), ("source", source))
            if value is None
        ]
        if missing:
            raise ValueError(
                "recorded time traces need the simulation clock and wavelet: pass "
                + " and ".join(f"{label}=" for label in missing)
                + " (or observe a fs.TransientJob, whose settings are reused)"
            )
        point_source = point_source or "dirac"
        reference = None
    if not isinstance(time, TimeIntegration):
        raise TypeError("time must be a fs.TimeIntegration")
    if not isinstance(source, TimeFunction):
        raise TypeError("source must be a fs.TimeFunction")
    if time.dt is not None and time.cfl is not None and time.cfl < _DEFAULT_CFL:
        # The CFL number chose the recorded step; evaluations keep that step
        # and only check it against the stability bound at the solver default,
        # so trial models up to that velocity stay valid.
        time = dataclasses.replace(time, cfl=_DEFAULT_CFL)
    if point_source != "dirac":
        owner = (
            f"TransientJob {reference.name!r}"
            if reference is not None
            else "the problem"
        )
        raise ValueError(
            f"transient FWI requires point_source='dirac' ({owner} uses "
            f"{point_source!r}); rerun it with point_source='dirac'"
        )
    template = TransientJob(
        "transient_template",
        simulation,
        time=copy.deepcopy(time),
        source=copy.deepcopy(source),
        point_source="dirac",
        outputs=[],
        simulation_overrides=overrides,
    )
    if reference is not None and hasattr(reference, "_imported_point_source"):
        template._imported_point_source = copy.deepcopy(
            reference._imported_point_source
        )
    if forward is not None:
        for name in ("source_motion", "n_modes", "restart"):
            setattr(template, name, getattr(forward, name))
        template.mass_damping = forward.mass_damping
        template.checkpoint = copy.deepcopy(forward.checkpoint)
    return template


def _template_errors(template: TransientJob) -> List[str]:
    errors: List[str] = []
    time = template.time
    if time.dt is None:
        errors.append(
            "transient FWI needs a fixed clock: set TimeIntegration(dt=...) (the "
            "observed traces must be sampled on it)"
        )
    if time.adapt is not None:
        errors.append(
            "transient FWI needs a fixed wavefield mesh; remove TimeIntegration(adapt=...)"
        )
    if time.scheme == "explicit_generalized_alpha":
        errors.append(
            "transient FWI has no adjoint for scheme='explicit_generalized_alpha'; "
            "use newmark, generalized_alpha, a Gauss/Radau scheme, "
            "central_difference(4), rk4 or imex4"
        )
    if time.regional is not None:
        errors.append(
            "transient FWI steps the global timestep; remove "
            "TimeIntegration(regional=...)"
        )
    if template.source_motion is not None or template.n_modes is not None:
        errors.append(
            "transient FWI needs stationary sources and Cartesian geometry; remove "
            "source_motion=/n_modes= from the template"
        )
    if template.mass_damping:
        errors.append("transient FWI needs mass_damping=0 in the template")
    if template.restart is not None or template.checkpoint.stride:
        errors.append(
            "transient FWI manages its own adjoint checkpoints; remove restart= and "
            "checkpoint= from the template (use slots=/ram_slots=)"
        )
    from frequensolve.simulation._acquisition_motion import (
        has_receiver_motion,
        has_source_motion,
    )

    acquisition = cast(SeismicSimulation, template.effective_simulation).acquisition
    if has_source_motion(acquisition) or has_receiver_motion(acquisition):
        errors.append(
            "transient FWI needs stationary sources and receivers; remove the "
            "acquisition motion"
        )
    filtered = [
        str(group.name)
        for group in acquisition.receiver_groups
        if getattr(group.device, "transfer", None) is not None
        or any(
            getattr(component, "transfer", None) is not None
            for component in getattr(group.device, "components", ())
        )
    ]
    if filtered:
        errors.append(
            "transient FWI compares unfiltered receiver samples; remove the transfer "
            "filters of receiver group(s) " + ", ".join(filtered)
        )
    return errors


def _discovery_error(problem: TransientImagingProblem) -> str:
    owned = [
        block.name
        for block in problem._shared.space.resolved_blocks
        if block.kind not in _FRS_AUTHORED_KINDS
    ] or list(problem._shared.space.blocks)
    return (
        f"controls {owned} have a solver-owned layout (MeshParameters), which "
        f"needs transient control-registry discovery; this Sauce build does not "
        f"advertise {NATIVE_CAPABILITY}. Use DepthProfile or GridParameters "
        "controls, or update Sauce"
    )


def _product(job: TransientJob, artifact_id: str, filename: str) -> Path:
    """Return a committed transient artifact by id/role, else ``<result>/<filename>``."""

    result = job.operation_result()
    for artifact in result.artifacts:
        if artifact.id == artifact_id or artifact.role == artifact_id:
            return Path(artifact.path)
    path = Path(job._result_path) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"transient job {job.name!r} did not publish {artifact_id} ({filename})"
        )
    return path


def _observed_store(
    observed: ObservedData,
    template: TransientJob,
    workdir: Path,
    simulation: Any,
) -> Tuple[Path, bool, Optional[MissingPolicy]]:
    """Resolve the store and whether its shots require forward encoding."""

    job = observed.transient_job
    time = template.resolved_time
    if job is not None:
        target = cast(SeismicSimulation, template.effective_simulation)
        physical = _physical_job(job, target)
        return _store_from_job(job, time, workdir, target), physical, None
    groups = observed.resolve(simulation)
    policies = {
        group.observed.missing
        for group in groups
        if isinstance(group.observed, TraceStoreRef)
        and group.observed.missing is not None
    }
    if len(policies) > 1:
        raise ValueError(
            "One transient observation store requires one missing-trace policy"
        )
    bases = {
        (
            g.observed.source_basis
            if isinstance(g.observed, TraceStoreRef)
            else g.source_basis
        )
        or "source_encoding"
        for g in groups
        if g.observed is not None
    }
    if len(bases) > 1:
        raise ValueError(
            "One transient observation store requires a single source basis"
        )
    physical = _physical_basis(
        "source_geometry" in bases, template.effective_simulation
    )
    project = _project_path(simulation)
    files = {
        _resolve_path(
            (
                group.observed.file
                if isinstance(group.observed, TraceStoreRef)
                else group.observed
            ),
            project,
        )
        for group in groups
        if group.observed is not None
    }
    if len(files) != 1:
        raise ValueError(
            "transient FWI reads one observed trace store for every receiver group "
            "(fs.convert_traces); got " + (", ".join(map(str, sorted(files))) or "none")
        )
    store = next(iter(files))
    if not store.is_file():
        raise FileNotFoundError(f"observed trace store {store} does not exist")
    with h5py.File(store, "r") as h5:
        if not isinstance(h5.get("data/time/value"), h5py.Dataset):
            raise ValueError(
                f"{store} holds no time samples; transient FWI compares time traces "
                "(write them with fs.convert_traces)"
            )
        dt = float(np.asarray(h5["data/time/dt"][()]))
        t0 = float(np.asarray(h5["data/time/t0"][()]))
        samples = int(h5["data/time/value"].shape[1])
    _check_clock(f"observed store {store.name!r}", t0, dt, samples, time)
    return store, physical, next(iter(policies), None)


def _job_dofs(job: TransientJob) -> Optional[int]:
    """Return the wavefield size a finished transient job reports, if any."""

    try:
        misc = job.operation_result().metadata.get("misc", {})
        value = int(misc["fine_grid_dofs"])
    except Exception:
        return None
    return value if value > 0 else None


def _site_memory_bytes(site: Any) -> Optional[float]:
    """Return the memory one job may use on ``site`` (``None``: unknown)."""

    config = getattr(site, "config", None)
    for name in ("memory_per_node", "memory"):
        value = getattr(config, name, None)
        if isinstance(value, (int, float)) and value > 0:
            return float(value) * 1024**2  # site configs state MB
    if site is None or type(site).__name__ == "LocalSite":
        try:
            import os

            return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, ValueError):
            return None
    return None


def _steps(time: TimeIntegration) -> int:
    """Return the completed steps of a fixed clock (1 when it is adaptive).

    Sauce advances only whole steps that fit in the interval (an end that is
    not a step multiple, e.g. a CFL-chosen step, ends at ``actual_end``):
    ``TimeIntegration.steps`` is that count, never a rounded ratio.
    """

    if time.dt is None:
        return 1
    return max(1, time.steps)


def _check_clock(
    label: str, t0: float, dt: float, samples: int, time: TimeIntegration
) -> None:
    """Require observed samples on the accepted simulation clock."""

    if time.dt is None:
        return
    expected = _steps(time) + 1
    step = float(time.dt)
    if samples != expected or not _same_time_clock(
        t0, dt, samples, float(time.start), step
    ):
        raise ValueError(
            f"{label} is sampled every {dt * 1e3:g} ms from {t0:g} s ({samples} "
            f"samples), but the simulation clock steps {step * 1e3:g} ms from "
            f"{float(time.start):g} s ({expected} samples); resample the traces to "
            "the simulation clock before fs.convert_traces(..., dt=..., t0=...) or "
            "record every step of the same TimeIntegration"
        )


def _physical_basis(physical: bool, target: Any) -> bool:
    """Only request encoding for unencoded input and a nontrivial acquisition."""
    encoding = target.acquisition.source_encoding
    if not physical or encoding is None:
        return False
    if encoding.filters is not None:
        raise ValueError(
            "Pre-encode observed sources for convolution filters and use source_encoding"
        )
    return True


def _physical_job(
    job: TransientJob, target: Any, *, warned: Optional[set[str]] = None
) -> bool:
    """A completed job has already applied its own source encoding."""
    from frequensolve.seismic._source_basis import source_basis
    from frequensolve.solver_warnings import SolverWarning, warn

    def severe(code: str, detail: str) -> None:
        if warned is not None:
            if detail in warned:
                return
            warned.add(detail)
        warn(
            [
                SolverWarning(
                    f"Observed job {job.name!r} {detail}. Traces will be paired by index. "
                    "Check the shot order and weights before interpreting the image or gradient.",
                    code=code,
                    severity="severe",
                )
            ]
        )

    recorded = cast(SeismicSimulation, job.effective_simulation).acquisition
    saved = job.run_state().get("source_basis")
    actual = saved or source_basis(recorded)
    expected = source_basis(target.acquisition)
    if actual.get("shots") is None or expected["shots"] is None:
        severe("FS_OBSERVED_SHOTS", "has unverifiable physical shot order")
    elif actual["shots"] != expected["shots"]:
        severe(
            "FS_OBSERVED_SHOTS", "has a different physical shot order, IDs or geometry"
        )

    # Physical traces are intentionally encoded by the target during staging.
    if actual.get("encoding") == "physical":
        return _physical_basis(True, target)
    if actual.get("encoding") is None or expected["encoding"] is None:
        severe("FS_OBSERVED_ENCODING", "has an unverifiable source encoding")
    elif actual["encoding"] != expected["encoding"]:
        severe(
            "FS_OBSERVED_ENCODING", "uses a different source encoding from the target"
        )
    elif (
        not saved
        and recorded.source_encoding is not None
        and (
            recorded.source_encoding.file is not None
            or (
                recorded.source_encoding.filters is not None
                and recorded.source_encoding.filters.file is not None
            )
        )
    ):
        severe(
            "FS_OBSERVED_ENCODING",
            "has no record of the original external encoding weights",
        )
    return False


def _receiver_order(recorded: Any, target: Any) -> Optional[np.ndarray]:
    """Return the recorded row for each target point in common physical units."""
    from frequensolve.seismic.receivers import CoordsGrid
    from frequensolve.units import ureg

    def positions(group: Any) -> Tuple[Any, np.ndarray]:
        coords = group.coordinates
        points = np.asarray(coords.get(None), dtype=float)
        # Match the solver export, including per-axis and file-supplied units.
        if isinstance(coords, CoordsGrid):
            system, units = coords.grid.system, coords.grid._export_units()
        else:
            system, units = coords.system, coords._payload_units()
        if not isinstance(units, (list, tuple)):
            units = [units] * points.shape[-1]
        axes = [ureg.Quantity(1, unit).to_base_units() for unit in units]
        frame = (system or "global", tuple(axis.units for axis in axes))
        return frame, points * [axis.magnitude for axis in axes]

    frame, actual = positions(recorded)
    expected_frame, expected = positions(target)
    if frame == expected_frame and actual.shape == expected.shape:

        def matches(a: np.ndarray, b: np.ndarray) -> bool:
            return bool(np.allclose(a, b, rtol=1e-10, atol=1e-9))

        if matches(actual, expected):
            return None
        # Preserve the acquisition order for coincident stations. A permutation
        # is safe only if each output identifies a unique physical station.
        src = np.lexsort(actual.T)
        dst = np.lexsort(expected.T)
        if matches(actual[src], expected[dst]):
            for points in (actual[src], expected[dst]):
                if np.any(
                    np.all(
                        np.isclose(points[1:], points[:-1], rtol=1e-10, atol=1e-9),
                        axis=1,
                    )
                ):
                    raise ValueError(
                        f"Ambiguous receiver coordinates in {target.name!r}"
                    )
            order = np.empty_like(src)
            order[dst] = src
            return order
    raise ValueError(
        f"Observed receiver group {target.name!r} has different coordinates"
    )


def _job_traces(
    job: TransientJob, time: TimeIntegration, target: SeismicSimulation
) -> Any:
    """Map completed traces to the target acquisition before flattening them."""

    import xarray as xr

    if job.control_sensitivities is not None:
        raise ValueError(
            f"TransientJob {job.name!r} computes a gradient, not observed traces"
        )
    try:
        dataset = job.traces.open()
    except Exception as exc:
        raise ValueError(
            f"observed TransientJob {job.name!r} has no committed traces ({exc}); "
            "run it to completion first (site.submit(job).wait(check=True))"
        ) from exc
    # Sauce numbers receivers consecutively in the inversion acquisition.
    # Flatten each group independently so unequal component sets stay ragged.
    recorded = cast(
        SeismicSimulation, job.effective_simulation
    ).acquisition.receiver_groups
    by_name = {group.name: group for group in recorded}
    groups = target.acquisition.receiver_groups
    names = [group.name for group in groups]
    if (
        not names
        or len(names) != len(set(names))
        or len(recorded) != len(by_name)
        or set(names) != set(by_name)
    ):
        raise ValueError(
            "Observed and target receiver groups must have the same unique names"
        )
    arrays = []
    offset = 0
    for group in groups:
        name = group.name
        original = by_name[name]
        order = _receiver_order(original, group)
        data = dataset.read(name)
        if "receiver" not in data.dims or "time" not in data.dims:
            raise ValueError(
                f"traces of receiver group {name!r} need receiver and time axes; "
                "convert them with fs.convert_traces"
            )
        count = data.sizes["receiver"]
        if group.known_output_size is not None and count != group.known_output_size:
            raise ValueError(f"Unexpected receiver count in observed group {name!r}")
        if order is not None:
            if count != len(order):
                raise ValueError(
                    f"Cannot permute grouped receiver outputs for {name!r}"
                )
            data = data.isel(receiver=order)
        expected = [c.name for c in group.device.output_components()]
        labels = [c.name for c in original.device.output_components()]
        if "component" not in data.dims:
            data = data.expand_dims(component=1)
        if "component" in data.coords and data.component.dtype.kind not in "iu":
            labels = data.component.values.tolist()
        if len(labels) != data.sizes["component"] or Counter(labels) != Counter(
            expected
        ):
            raise ValueError(
                f"Incompatible components in observed receiver group {name!r}"
            )
        if "source" not in data.dims:
            data = data.expand_dims(source=[1])
        if "source" not in data.coords:
            data = data.assign_coords(source=np.arange(1, data.sizes["source"] + 1))
        data = data.assign_coords(
            component=labels, receiver=np.arange(offset + 1, offset + count + 1)
        )
        offset += count
        traces = data.reset_coords(drop=True).stack(
            trace=("source", "component", "receiver"), create_index=False
        )
        arrays.append(traces.transpose("trace", "time"))
    combined = (
        arrays[0] if len(arrays) == 1 else xr.concat(arrays, dim="trace", join="exact")
    )
    times = _axis(combined.coords["time"], "time")
    if times.size < 2:
        raise ValueError(
            f"observed TransientJob {job.name!r} recorded fewer than two samples"
        )
    try:
        dt = _uniform_time_step(times)
    except ValueError as error:
        raise ValueError(
            f"observed TransientJob {job.name!r} recorded irregular samples; record "
            "every step (default trace schedule)"
        ) from error
    _check_clock(
        f"observed TransientJob {job.name!r}", float(times[0]), dt, times.size, time
    )
    return combined


def _store_from_job(
    job: TransientJob, time: TimeIntegration, workdir: Path, target: SeismicSimulation
) -> Path:
    """Reuse a staged survey while its shards, receiver map and clock are unchanged."""
    from tempfile import TemporaryDirectory
    from uuid import uuid4

    from frequensolve.seismic.trace_conversion import convert_traces
    from frequensolve.simulation.simulation import _file_status
    from frequensolve.util.input_hashing import hashing_mode, remember_published_file

    directory = workdir / "observed"
    key = None
    if job.result_manifest_file.is_file():
        result = job.operation_result()
        sources = [
            (str(a.path), _file_status(a.path))
            for a in result.artifacts
            if a.role == "simulated_traces" or a.representation == "hdf5_metadata"
        ]
        if sources and all(status is not None for _, status in sources):
            original = cast(SeismicSimulation, job.effective_simulation)
            recorded = {
                group.name: group for group in original.acquisition.receiver_groups
            }
            receivers = [
                (
                    g.name,
                    _receiver_order(recorded[g.name], g),
                    [c.name for c in g.device.output_components()],
                )
                for g in target.acquisition.receiver_groups
                if g.name in recorded
            ]
            if (
                len(receivers)
                == len(recorded)
                == len(target.acquisition.receiver_groups)
            ):
                key = fingerprint(
                    sources=sources,
                    job=result.fingerprints,
                    clock=time.to_fs(),
                    receivers=receivers,
                ).split(":")[-1]
    cached = getattr(job, "_staged_observations", None)
    if key and cached and hashing_mode() != "off":
        previous, store, status = cached
        if (
            previous == key
            and store.parent == directory
            and status is not None
            and _file_status(store) == status
        ):
            return store

    traces = _job_traces(job, time, target)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / "traces.h5"
        convert_traces(traces, stage)
        digest = content_fingerprint(stage).get("sha256")
        # Metadata-only exports never claim a verified content address.
        name = digest.split(":")[-1] if digest else "metadata-" + (key or uuid4().hex)
        store = directory / f"{name}.h5"
        if (
            not store.exists()
            or not digest
            or content_fingerprint(store).get("sha256") != digest
        ):
            stage.replace(store)
            if digest:
                remember_published_file(store, digest)
    if key:
        job._staged_observations = (key, store, _file_status(store))
    return store


def check_transient_fwi(
    fwi: Any,
    *,
    regularization: Any,
    preconditioner: Any,
    smoothing: Any,
    scaling: Any,
    patch_updates: Any,
    uncertainty: Any,
) -> None:
    """Reject FWI options a transient problem cannot honor (before any job)."""

    errors: List[str] = []
    needed: set = set()
    for value in (regularization, smoothing, getattr(fwi.problem, "smoothing", None)):
        try:
            native = _native_specification(value)
        except (TypeError, ValueError) as error:
            errors.append(str(error))
            continue
        if native is not None:
            needed.add(_required_capability(native))
    for index, stage in enumerate(fwi.stages):
        optimizer = fwi.optimizer if stage.optimizer is None else stage.optimizer
        if getattr(optimizer, "kind", None) != "lbfgs":
            errors.append(
                f"stage {stage.label(index)!r} uses "
                f"{getattr(optimizer, 'kind', type(optimizer).__name__)}; "
                + _FIRST_ORDER
            )
        if stage.frequencies:
            errors.append(
                f"stage {stage.label(index)!r} selects frequencies; transient stages "
                "select a passband with Stage(band=(low, high) * u.Hz)"
            )
        for value in (stage.regularization, stage.smoothing):
            try:
                native = _native_specification(value)
            except (TypeError, ValueError) as error:
                errors.append(f"stage {stage.label(index)!r}: {error}")
                continue
            if native is not None:
                needed.add(_required_capability(native))
        if stage.controls is not None:
            errors.append(
                f"stage {stage.label(index)!r} changes controls; transient FWI keeps "
                "one control layout"
            )
        if stage.weights is not None or stage.patches is not None:
            errors.append(f"stage {stage.label(index)!r} sets weights or patches")
    if needed:
        catalog = getattr(fwi.problem, "_solver_catalog", None)
        report = catalog() if callable(catalog) else None
        if report is not None:
            errors.extend(
                message
                for capability, message in sorted(needed)
                if not report.supports(capability)
            )
    if isinstance(scaling, str) and scaling == "curvature":
        errors.append("scaling='curvature' needs Jacobian products; " + _FIRST_ORDER)
    if patch_updates is not None:
        errors.append("transient FWI updates the full domain; remove patch_updates=")
    if uncertainty is not None or getattr(fwi, "_transfer_enabled", False):
        errors.append(
            "BFGS uncertainty and curvature transfer need curvature products; "
            + _FIRST_ORDER
        )
    if preconditioner is not None and callable(getattr(preconditioner, "bind", None)):
        errors.append(
            "bound preconditioners (im.Diagonal, ...) need curvature products; pass a "
            "plain (model, g) -> ndarray callable or none"
        )
    if errors:
        raise ValueError("transient FWI: " + "; ".join(errors))
