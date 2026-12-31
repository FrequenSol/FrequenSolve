"""Imaging problems and their linearizations.

:class:`ImagingProblem` binds a simulation, a control space, observed data, a
misfit, a frequency list and an execution site once.  Everything else derives
from it: scalar objective values, gradients, the Jacobian and Gauss-Newton
normal operators of :mod:`frequensolve.imaging.operators`, stage views over
restricted block/frequency subsets, and validation checks.

Every :meth:`ImagingProblem.linearize` maps to one saved Sauce ``fwi_operator``
state (one task per frequency).  Linearizations are cached by a content
fingerprint of the problem identity and the full control state; ``jvp`` /
``vjp`` / ``normal`` actions reuse the saved state and are memoized per input
vector.

Conventions
-----------
- ``J.H @ r`` returns the **real** control covector (real part of the
  Hermitian pairing, Sauce's ``real_interleaved`` packing, no factor 2).
- Per-frequency task outputs are reduced with unit weights (Sauce's own
  unweighted sum).  Frequency weighting is a Sauce preprocess hook
  (:meth:`~frequensolve.imaging.misfit.Preprocess.frequency_weight`) and is
  therefore already contained in the reported totals and covectors.
- ``problem.smoothing`` supplies native model regularization to FWI/LSRTM.
  ``gradient`` is the data-objective derivative, paired with its Jacobian
  and normal. Workflows assemble the regularization objective separately.
- Support masks (§4.1.1) are taken from the first ``linearize`` of a problem
  view (the AND of every frequency task's masks) and held fixed for that
  view; a view created by :meth:`restrict` inherits the masks its parent
  already adopted unless it asks for ``support="refresh"`` (stage
  transitions).
- A view may override the misfit (or just its loss), the smoothing, the
  support threshold and the per-frequency objective weights of the shared
  problem (:meth:`restrict`); overrides are part of the linearization
  fingerprint, so stage views never share cache entries with the base
  problem when they differ.  Frequency weights scale the objective side
  (value, gradient, normal operator); the Jacobian ``J`` stays unweighted.
- ``source.<i>.position`` coordinates are metres (Sauce's frame).
  ``source.<i>.mechanism`` coordinates are ``physical / s_ref`` with one
  reference scale per block fixed for the problem's lifetime
  (:attr:`ImagingProblem.mechanism_scaling`).  Sauce keeps mechanism
  directions and covectors in each executing task's nondimensional units
  (``/scaling`` = ``s_t``), so directions enter task ``t`` as ``y * s_ref /
  s_t`` and covector parts are summed as ``g_t * s_ref / s_t``.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
)

import numpy as np

if TYPE_CHECKING:
    from frequensolve.simulation.jobs.base import BaseJob
    from frequensolve.imaging._native_regularization import BoundNativeRegularization
    from frequensolve.imaging._patch_problem import _PatchRuntime
    from frequensolve.mesh.patches import PatchSet, PreparedPatchSet
    from frequensolve.mesh._stage_snapshot import PatchStageSnapshot

from frequensolve.imaging._artifacts import (
    ControlRegistryManifest,
    ControlStateFile,
    ControlVectorFile,
    ControlVectorSetFile,
    ObjectiveReport,
    SmoothingConfig,
    control_smoothing,
    unqualified_block_name,
)
from frequensolve.imaging._backend import (
    Backend,
    LinearizationCache,
    LinearizationEntry,
    content_fingerprint,
    fingerprint,
    frequency_weights,
    read_manifest,
    read_report,
    read_state_output,
    read_task_objective_vectors,
    reduce_covectors,
    task_covectors,
    task_inputs,
    total_value,
)
from frequensolve.imaging._objective import (
    ObjectiveState,
    objective_residual,
    objective_simulated,
    objective_space,
    residual_sign,
)
from frequensolve.imaging._vector_sets import reduce_covector_sets
from frequensolve.imaging.controls import (
    BoundControlSpace,
    ControlSpace,
    ControlState,
    ControlVector,
    MeshParameters,
    ResolvedBlock,
    SupportMask,
    _model_coefficient_factor,
    _same_basis,
    source_metres_per_unit,
)
from frequensolve.imaging.data import (
    DataSpace,
    DataVector,
    ObservedData,
    ObservedGroup,
    TraceStoreRef,
)
from frequensolve.imaging.jobs import (
    FWIOperatorJob,
    _kernel_derivative,
    _kernel_window_fingerprint,
)
from frequensolve.imaging.joint import Composable, ImagingSurvey, JointProblem
from frequensolve.imaging.misfit import Loss, Misfit
from frequensolve.imaging.operators import Jacobian, Normal, adjoint_test_tolerance
from frequensolve.imaging.transfer import Transfer, resolve_transfer
from frequensolve.inversion.validation import gradient_taylor_test, real_adjoint_test
from frequensolve.orchestrator.sites.base import BaseSite
from frequensolve.orchestrator.sites.execution import resolve_execution
from frequensolve.seismic.sources import _canonical_source_kind
from frequensolve.seismic.trace_conversion import _frequency_indices, _ordered_weights
from frequensolve.simulation.discretization import _imported_method
from frequensolve.solver import (
    KERNEL_DERIVATIVE_NORMAL_DIRECTIONS,
    solver_backend_selection,
)
from frequensolve.units import (
    UnitDefaults,
    UnitInputs,
    UnitReport,
    _solver_frequencies_in_hz,
    check_units,
    simulation_unit_defaults,
    using_unit_defaults,
)

__all__ = ["ImagingProblem", "Linearization"]

_VectorLike = Union[ControlVector, np.ndarray, Sequence[float]]


class _AuthoredInputs(UnitInputs):
    """Named authoring objects checked together by :func:`check_units`.

    ``assumed`` holds ``(path, dimension, value)`` bare inputs that no object
    keeps (see :func:`~frequensolve.units._assumed_inputs`).
    """

    def __init__(
        self,
        *items: Tuple[str, Any],
        assumed: Sequence[Tuple[str, str, Any]] = (),
    ) -> None:
        self._items = tuple((name, value) for name, value in items if value is not None)
        self._assumed_units = tuple(assumed)

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        return iter(self._items)


def _check_authored(
    items: Sequence[Tuple[str, Any]],
    simulation: Any,
    *,
    assumed: Sequence[Tuple[str, str, Any]] = (),
) -> UnitReport:
    """Check named authoring inputs in ``simulation``'s default units."""

    with using_unit_defaults(simulation_unit_defaults(simulation)):
        return check_units(_AuthoredInputs(*items, assumed=assumed))


def _control_unit_sources(
    family: Sequence["_Shared"], job: Any
) -> Tuple[Tuple[str, Any], ...]:
    """Return the control space a family member built ``job`` on.

    Jobs run the member's bound simulation copy; the space's block specs
    hold the bare lengths and limits that no job field keeps.
    """

    simulation = getattr(job, "simulation", None)
    for member in family:
        if member.simulation is simulation:
            return (("controls", member.space),)
    return ()


def _smoothing_identity(smoothing: Any, simulation: Any) -> Any:
    """Return the control smoothing payload with bare lengths in ``simulation``'s units."""

    if smoothing is None:
        return None
    with using_unit_defaults(simulation_unit_defaults(simulation)):
        return smoothing.to_control_fs()


class _Unset:
    """Sentinel type for keyword arguments where ``None`` is a valid value."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unset>"


_UNSET: Any = _Unset()

# Block kinds whose authored baseline FrequenSolve installs in the simulation;
# the baseline of every other kind is Sauce's (``controls.state_output``).
_FRS_AUTHORED_KINDS = frozenset({"profile", "grid", "interface"})


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _digest(values: Any) -> str:
    """Return a hex digest of an array's bytes (memoization key)."""

    array = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(array.tobytes()).hexdigest()


class _FingerprintStore:
    """Stand-in HDF5 store that fingerprints large arrays instead of writing them.

    ``Preprocess.to_fs`` refuses to inline more than 256 trace weights without
    a store. Identity fingerprints must still see those weights (and every
    other misfit field), so this store answers ``put_dataarray`` with a digest
    reference of the array's values, shape and dtype.
    """

    class _Ref:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self._payload = payload

        def to_fs(self, **_: Any) -> Dict[str, Any]:
            return dict(self._payload)

    def put_dataarray(
        self, dataset: str, array: Any, **_: Any
    ) -> "_FingerprintStore._Ref":
        values = np.asarray(getattr(array, "values", array))
        return self._Ref(
            {
                "dataset": str(dataset),
                "digest": _digest(values),
                "shape": list(values.shape),
                "dtype": str(values.dtype),
            }
        )


class _FingerprintContext:
    """Export context whose only purpose is a complete misfit fingerprint."""

    def __init__(self) -> None:
        self.store = _FingerprintStore()
        self.project_path = None
        self.rel_path = None


def _is_time_domain_request(options: Mapping[str, Any]) -> bool:
    """Whether ``ImagingProblem(**options)`` describes a time-domain problem.

    Time traces of a :class:`~frequensolve.TransientJob` (directly or through
    :class:`ObservedData`) or an explicit ``time=`` select transient FWI.
    """

    if options.get("time") is not None:
        return True
    observed = options.get("observed")
    if isinstance(observed, ObservedData):
        return observed.transient_job is not None
    from frequensolve.simulation.jobs.transient import TransientJob

    return isinstance(observed, TransientJob)


def _mechanism_blocks(space: ControlSpace) -> List[str]:
    """Return the qualified ``source.<i>.mechanism`` blocks of ``space``."""

    return [
        block.name
        for block in space.resolved_blocks
        if block.kind == "source" and block.quantity == "mechanism"
    ]


def _normalize_frequencies(values: Iterable[Any]) -> List[Any]:
    """Normalize Laplace samples like :class:`FWIOperatorJob` does.

    Values may be Pint quantities (an array or a list of them); bare numbers
    are hertz.
    """

    frequencies = _solver_frequencies_in_hz(values)
    if not frequencies:
        raise ValueError("an imaging problem requires at least one frequency")
    return frequencies


def _project_path(simulation: Any) -> Path:
    project = getattr(simulation, "project_path", None)
    if project is None:
        raise ValueError("the simulation has no project_path; save it in a project")
    return Path(project).expanduser().resolve()


def _resolve_path(value: Any, project: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project / path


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


def _vector_from_file(file: ControlVectorFile, space: ControlSpace) -> ControlVector:
    """Read a covector file onto ``space`` without adopting its support masks."""

    from .controls import _check_artifact_basis

    _check_artifact_basis(file, space)
    full = np.zeros(space.full_size, dtype=np.float64)
    for name, sl in space.full_slices.items():
        try:
            values = file[name]
        except KeyError as exc:
            raise ValueError(f"covector has no block {name!r}") from exc
        if values.size != sl.stop - sl.start:
            raise ValueError(
                f"block {name!r} has {values.size} entries in the covector; the "
                f"space has {sl.stop - sl.start}"
            )
        full[sl] = values
    return space.from_sauce_vector(full)


def _observed_descriptor(
    group: ObservedGroup, files: Optional[Dict[Path, Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Describe one observed group for fingerprinting (content hashes when local)."""

    payload: Dict[str, Any] = group.to_fs()
    if files is None:
        files = {}
    hashes: Dict[str, Any] = {}
    refs: List[Tuple[str, Any]] = []
    if group.observed is not None:
        refs.append(("observed", group.observed))
    for axis, ref in group.derivatives.items():
        refs.append((f"derivative:{axis}", ref))
    for label, ref in refs:
        path = Path(ref.file) if isinstance(ref, TraceStoreRef) else Path(ref)
        if path not in files and path.exists():
            files[path] = content_fingerprint(path)
        if path in files:
            hashes[label] = files[path]
    if hashes:
        payload["content"] = hashes
    return payload


def _misfit_with_loss(misfit: Misfit, loss: Any) -> Misfit:
    """Return ``misfit`` with every objective term's loss replaced by ``loss``."""

    loss = Loss.from_value(loss)
    explicit = misfit.explicit_terms
    if explicit is not None:
        terms = [dataclasses.replace(term, loss=loss) for term in explicit]
        return Misfit(
            terms=terms,
            preprocess=misfit.preprocess,
            projection=misfit.projection,
            group_preprocess=misfit.group_preprocess,
            include_default_preprocess=misfit.include_default_preprocess,
            windows=misfit.windows,
        )
    return Misfit(
        loss=loss,
        comparison=misfit.comparison,
        normalization=misfit.normalization,
        weights=misfit.weights,
        preprocess=misfit.preprocess,
        projection=misfit.projection,
        group_preprocess=misfit.group_preprocess,
        include_default_preprocess=misfit.include_default_preprocess,
        windows=misfit.windows,
    )


class _MisfitPayload(UnitInputs):
    """``Imaging.misfit`` adapter with the job's ``to_fs(ctx)`` calling convention.

    Bare dimensional misfit inputs (e.g. offset-taper distances) are written
    with ``unit_defaults``, the simulation's default units, and a job's
    :meth:`~frequensolve.simulation.jobs.base.BaseJob.check_units` reports
    them as the misfit's.
    """

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        return self.misfit._unit_children()

    def __init__(
        self,
        misfit: Misfit,
        groups: Sequence[ObservedGroup],
        unit_defaults: Optional[UnitDefaults] = None,
    ) -> None:
        self.misfit = misfit
        self.groups = list(groups)
        self.unit_defaults = unit_defaults

    def to_fs(
        self, ctx: Any = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        with using_unit_defaults(self.unit_defaults):
            return self.misfit.to_fs(self.groups, ctx)

    def __repr__(self) -> str:
        return f"_MisfitPayload({self.misfit!r})"


# ---------------------------------------------------------------------------
# shared problem state
# ---------------------------------------------------------------------------


class _Shared:
    """State shared by an :class:`ImagingProblem` and its restricted views."""

    def __init__(
        self,
        simulation: Any,
        *,
        controls: Any,
        observed: Any,
        misfit: Misfit,
        frequencies: Optional[Iterable[Any]],
        site: Optional[BaseSite],
        smoothing: Any,
        workdir: Optional[Union[str, Path]],
        name: str,
        min_support: Optional[float],
        submit_options: Optional[Mapping[str, Any]],
        cache_capacity: int,
        outputs: Any = None,
        sensitivity_quadrature: Optional[str] = None,
        gram_derivative: Optional[str] = None,
        kernel_derivative: Optional[Mapping[str, Any]] = None,
        point_source: Any = None,
        parent: Optional["_Shared"] = None,
        working_name: Optional[str] = None,
        time_domain: bool = False,
        steady: bool = False,
    ) -> None:
        self.name = str(name).strip()
        if not self.name or "/" in self.name:
            raise ValueError("ImagingProblem name must be a non-empty path segment")
        if not isinstance(controls, ControlSpace):
            controls = ControlSpace(controls)
        self.project = _project_path(simulation)
        # The caller's simulation (never mutated); ``with_controls`` rebinds a
        # new control layout against it.
        self.source_simulation = simulation
        self.reference_traces = getattr(parent, "reference_traces", None)
        self.forward: Any = None
        self.survey_inputs: dict[str, Any] = {}
        self.joint_survey = getattr(parent, "joint_survey", False)
        # Jobs persist their simulation under ``<project>/simulations/<name>``;
        # work on a renamed copy so the authored simulation file stays untouched.
        name = working_name or f"{simulation.name}__{self.name}"
        # Simulation.copy() re-exports the caller's model and can invalidate
        # observations recorded against it. Binding deep-copies the model.
        if time_domain:
            working = copy.copy(simulation)
        else:
            # Keep the solver-unit representation that a frequency job uses
            # without saving or pruning the forward simulation's artifacts.
            draft = copy.deepcopy(simulation)
            draft.name = name
            draft._file = draft._save_path()
            working = simulation.from_fs(draft.to_fs())
            working._project = simulation._project
            working.relocate(simulation.project_path)
        working.name = name
        working._file = working._save_path()
        self.space: BoundControlSpace = controls.bind(working)
        self.simulation = self.space.simulation
        self.identity_simulation = self.simulation
        self.observed_source = observed
        self.observed_data = (
            observed if isinstance(observed, ObservedData) else ObservedData(observed)
        )
        self.groups: List[ObservedGroup] = (
            []
            if steady
            else [
                group.resolved(lambda p: _resolve_path(p, self.project))
                for group in self.observed_data.resolve(self.simulation)
            ]
        )
        if not isinstance(misfit, Misfit):
            raise TypeError("misfit must be a Misfit")
        self.misfit = misfit
        self.incident_load: Optional[Dict[str, Any]] = (
            None if time_domain else self._resolve_incident_load(point_source)
        )
        self.outputs = (
            outputs if outputs is not None else getattr(parent, "outputs", None)
        )
        if sensitivity_quadrature not in (None, "auto", "wavefield"):
            raise ValueError("sensitivity_quadrature must be 'auto' or 'wavefield'")
        self.sensitivity_quadrature = (
            "wavefield" if sensitivity_quadrature == "wavefield" else None
        )
        if gram_derivative not in (None, "frozen", "total"):
            raise ValueError("gram_derivative must be 'frozen' or 'total'")
        self.gram_derivative = gram_derivative
        self.kernel_derivative = _kernel_derivative(
            kernel_derivative, residuals=("derivative", "window")
        )
        self.misfit_payload = _MisfitPayload(
            misfit, self.groups, simulation_unit_defaults(self.simulation)
        )
        if time_domain:
            # A transient problem compares time traces and solves no frequencies.
            frequencies = ()
        elif frequencies is None:
            frequencies = self.observed_data.frequencies
            if frequencies is None:
                raise ValueError(
                    "frequencies are required when the observed data does not "
                    "declare them; for time traces pass time= and source= "
                    "(transient FWI)"
                )
        self.frequencies: List[Any] = (
            [] if time_domain else _normalize_frequencies(frequencies)
        )
        self.smoothing: Optional[SmoothingConfig] = control_smoothing(smoothing)
        if min_support is not None:
            threshold = float(min_support)
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("min_support must be finite and non-negative")
            min_support = threshold
        self.min_support = min_support
        self.workdir = (
            Path(workdir).expanduser().resolve()
            if workdir is not None
            else self.project / "imaging" / self.name
        )
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._site = site
        self.wave_mesh: Any = None
        self._backend: Optional[Backend] = None
        self.submit_options: Dict[str, Any] = dict(submit_options or {})
        # Problems derived with ``with_controls`` share one backend (job name
        # counter), one LRU cache and the family list that lets an eviction
        # by any member forget the evicted linearization everywhere.
        self.family: List["_Shared"]
        self.cache: LinearizationCache
        if parent is not None:
            self._backend = parent.backend
            self.cache = parent.cache
            self.family = parent.family
        else:
            # Evicted linearizations delete their native background checkpoints.
            self.cache = LinearizationCache(
                self.workdir,
                cache_capacity,
                release=lambda entry: self.backend.release_background(entry.job),
            )
            self.family = []
        self.family.append(self)
        self.linearizations: Dict[str, "Linearization"] = {}
        self.pending_manifest = not self.space.resolved
        # ``authored`` is the reference point Sauce runs when no
        # ``controls.state`` is staged.  Material and interface blocks are
        # authored by FrequenSolve (the bind installs their coefficients);
        # every other block (sources, reflectivity, mesh, registry) has a
        # baseline only Sauce knows, so until registry discovery those blocks
        # hold provisional placeholders (``ControlState.from_simulation``) and
        # ``sauce_owned`` makes the public state accessors discover first.
        self.authored: Optional[ControlState] = (
            None if self.pending_manifest else ControlState.from_simulation(self.space)
        )
        self.sauce_owned = self.pending_manifest or any(
            block.kind not in _FRS_AUTHORED_KINDS
            for block in self.space.resolved_blocks
        )
        self.state: Optional[ControlState] = self.authored
        # ``state`` still is the provisional ``authored`` (replaced on adoption).
        self.state_provisional = True
        # Sauce's ``controls.state`` must carry every registry block (source
        # blocks included); the complete baseline is learned from the first
        # ``state_output`` and merged with the space's blocks afterwards.
        self.baseline: Optional[ControlStateFile] = None
        self.manifest: Optional[ControlRegistryManifest] = None
        # Digest of the state whose coefficients are authored in the working
        # simulation (material/interface-only spaces, see ``_sync_simulation``).
        self.installed: Optional[str] = None
        self._identity: Optional[Dict[str, Any]] = None
        self._source_specs: Dict[str, Optional[Tuple[Any, ...]]] = {}
        # Optimizer coordinate of every ``source.<i>.mechanism`` block:
        # ``physical / s_ref`` with one reference scale per block, fixed for
        # the problem's lifetime (``_Shared.pin_reference``).  Sauce stores
        # mechanisms in the writing task's nondimensional units (``/scaling``
        # is task dependent under robust scaling); states carry
        # ``/scaling = s_ref`` and direction/covector vectors are converted
        # per task with ``s_ref / s_task`` (:class:`Linearization`).
        self.reference_scaling: Optional[Dict[str, float]] = (
            None
            if parent is None or parent.reference_scaling is None
            else dict(parent.reference_scaling)
        )
        self.reference_units: Dict[str, str] = (
            {} if parent is None else dict(parent.reference_units)
        )

    @property
    def site(self) -> BaseSite:
        if self._site is None:
            from frequensolve.orchestrator.sites.config_file import Site

            self._site = Site()
        return resolve_execution(self._site)

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self.site  # Resolve a lazily configured site before binding the backend.
            assert self._site is not None
            self._backend = Backend(
                self._site,
                self.workdir,
                submit_options=self.submit_options,
                prefix=self.name,
            )
            self._backend.incident_load = self.incident_load
            self._backend.unit_sources = functools.partial(
                _control_unit_sources, self.family
            )
        return self._backend

    def _resolve_incident_load(self, choice: Any) -> Optional[Dict[str, Any]]:
        """Return the point loads of the observed forward job, or the job default."""
        from frequensolve.simulation.jobs.forward import (
            _gaussian_load,
            _supports_gaussian_loads,
        )

        if isinstance(choice, Mapping):
            return dict(choice)
        if choice not in (None, "auto", "dirac"):
            raise ValueError("point_source must be 'auto' or 'dirac'")
        observed = self.observed_data.forward_job
        if choice is None and hasattr(observed, "_point_source_spec"):
            return observed._point_source_spec()
        if choice == "dirac" or not _supports_gaussian_loads(self.simulation, {}):
            return None
        return _gaussian_load()

    def external_sources(self) -> Dict[str, Optional[str]]:
        """Use the same file versions and hashing policy as forward jobs."""
        from frequensolve.seismic._source_basis import source_basis

        acquisition = getattr(self.identity_simulation, "acquisition", None)
        if not hasattr(acquisition, "source_geometry"):
            return {}
        return source_basis(
            acquisition, external_only=True, fixed_inputs=self._source_specs
        )

    def identity(self) -> Dict[str, Any]:
        """Refresh file versions before cache lookup and checkpoint comparison."""
        files: Dict[Path, Dict[str, Any]] = {}
        identity = {
            **self._static_identity(),
            "observed": [_observed_descriptor(group, files) for group in self.groups],
        }
        external = self.external_sources()
        if external:
            identity["external_sources"] = external
        return identity

    def _static_identity(self) -> Dict[str, Any]:
        """Serialize the fixed problem and digest inline weights just once."""

        if self._identity is None:
            try:
                simulation: Any = self.identity_simulation.to_fs()
            except Exception:  # pragma: no cover - defensive fallback
                simulation = repr(self.identity_simulation)
            # A fingerprint context digests large trace weights instead of
            # inlining them; repr(misfit) would drop weights and source_delay.
            misfit: Any = self.misfit_payload.to_fs(_FingerprintContext())
            self._identity = {
                "problem": self.name,
                "simulation": simulation,
                "misfit": misfit,
                "kernel_derivative": copy.deepcopy(self.kernel_derivative),
                "min_support": self.min_support,
                "smoothing": _smoothing_identity(self.smoothing, self.simulation),
            }
            if self.sensitivity_quadrature is not None:
                self._identity["sensitivity_quadrature"] = self.sensitivity_quadrature
            if self.gram_derivative is not None:
                self._identity["gram_derivative"] = self.gram_derivative
            if self.incident_load is not None:
                self._identity["point_source"] = self.incident_load
        return self._identity

    def pin_reference(
        self,
        scaling: Mapping[str, float],
        units: Optional[Mapping[str, str]] = None,
        *,
        strict: bool = False,
    ) -> None:
        """Fix the mechanism reference scales ``s_ref`` (first come, kept after).

        Blocks without a reference take ``scaling``'s value.  A block whose
        reference is already fixed keeps it; with ``strict`` a different
        value raises ``ValueError`` (checkpoint resume).
        """

        table = dict(self.reference_scaling or {})
        for name, value in scaling.items():
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError(f"mechanism scaling of {name!r} must be positive")
            mine = table.get(name)
            if mine is None:
                table[name] = number
                if units is not None and name in units:
                    self.reference_units[name] = str(units[name])
            elif strict and not math.isclose(mine, number, rel_tol=1.0e-12):
                raise ValueError(
                    f"mechanism block {name!r} uses reference scaling {mine!r}; "
                    f"expected {number!r} (the optimizer coordinates of "
                    "source mechanisms are physical / s_ref with s_ref fixed "
                    "for the problem's lifetime)"
                )
        self.reference_scaling = table

    def normalize(self, state: ControlState) -> ControlState:
        """Return ``state`` with its mechanism blocks in reference coordinates.

        A mechanism block whose ``/scaling`` differs from ``s_ref`` is
        rescaled by ``scaling / s_ref`` (the physical source is unchanged); a
        block without scaling is taken as reference coordinates.  Every
        mechanism block of the result carries ``/scaling = s_ref``.
        """

        reference = self.reference_scaling
        if not reference:
            return state
        slices = state.space.full_slices
        values: Optional[np.ndarray] = None
        scaling = dict(state.scaling)
        units = dict(state.scaling_units)
        for name, s_ref in reference.items():
            if name not in slices:
                continue
            stored = scaling.get(name)
            if stored is not None and stored != s_ref:
                if values is None:
                    values = np.array(state.values, copy=True)
                values[slices[name]] *= stored / s_ref
            scaling[name] = s_ref
            if name in self.reference_units:
                units[name] = self.reference_units[name]
        if values is None and scaling == state.scaling and units == state.scaling_units:
            return state
        return ControlState(
            state.space,
            state.values if values is None else values,
            scaling=scaling,
            scaling_units=units,
        )

    def set_state(self, state: ControlState) -> None:
        if not isinstance(state, ControlState):
            raise TypeError("problem.state must be a ControlState")
        if self.pending_manifest:
            raise ValueError(
                "the control layout is unknown until the first linearize supplies "
                "the registry manifest"
            )
        if not state.space.without_support().equivalent(self.space.without_support()):
            raise ValueError("state does not cover the problem's control blocks")
        self.state = self.normalize(
            ControlState(
                self.space.without_support(),
                state.values,
                scaling=state.scaling,
                scaling_units=state.scaling_units,
            )
        )
        self.state_provisional = False

    def adopt_baseline(
        self, baseline: ControlStateFile, manifest: ControlRegistryManifest
    ) -> None:
        """Adopt Sauce's registry baseline as the authored reference point.

        Sauce-owned blocks (every kind but material profiles/lattices and
        interfaces) take their values, ``/scaling`` and ``/scaling_units``
        from ``baseline``; material and interface blocks keep FrequenSolve's
        authored values.  The first adopted baseline fixes the mechanism
        reference scales (its task's ``/scaling``) unless they are already
        pinned (``with_controls``, checkpoint resume); mechanism values are
        then converted to reference coordinates.  A still-provisional
        :attr:`state` becomes the new authored state; a state the caller set
        explicitly is kept (in reference coordinates).
        """

        self.manifest = manifest
        self.baseline = baseline
        if self.pending_manifest:
            self.space = self.space.with_manifest(manifest)  # type: ignore[assignment]
            self.pending_manifest = False
        full = self.space.without_support()
        base = (
            ControlState.from_simulation(full)
            if self.authored is None
            else self.authored
        )
        values = np.array(base.values, copy=True)
        scaling: Dict[str, float] = {}
        units: Dict[str, str] = {}
        for block, sl in zip(full.resolved_blocks, full.full_slices.values()):
            if block.kind in _FRS_AUTHORED_KINDS:
                continue
            if block.name not in baseline.blocks:
                raise ValueError(
                    f"Sauce's registry baseline has no block {block.name!r}"
                )
            exported = np.asarray(baseline[block.name], dtype=np.float64).reshape(-1)
            if exported.size != sl.stop - sl.start:
                raise ValueError(
                    f"block {block.name!r} has {sl.stop - sl.start} DOFs locally but "
                    f"{exported.size} in Sauce's registry baseline"
                )
            values[sl] = exported
            if block.name in baseline.scaling:
                scaling[block.name] = baseline.scaling[block.name]
                if block.name in baseline.scaling_units:
                    units[block.name] = baseline.scaling_units[block.name]
        self.pin_reference(scaling, units)
        self.authored = self.normalize(
            ControlState(full, values, scaling=scaling, scaling_units=units)
        )
        if self.state_provisional:
            self.state = self.authored
        elif self.state is not None:
            self.state = self.normalize(self.state)

    def forget(self, entries: Iterable[LinearizationEntry]) -> None:
        for entry in entries:
            for member in self.family:
                member.linearizations.pop(entry.fingerprint, None)


# ---------------------------------------------------------------------------
# problem
# ---------------------------------------------------------------------------


class ImagingProblem(Composable):
    """Declare an imaging inverse problem once and derive everything from it.

    Args:
        outputs: Optional visualization requests for gradient jobs, such as
            ``fs.vtk.property_mesh("vp", source={"kind": "control_gradient",
            "control": "vp"})``. These export per-frequency covectors, not
            preconditioned updates or the frequency-weighted sum.
        simulation: Simulation whose model and acquisition define the control
            registry.  It is deep-copied; the caller's object is untouched.
        controls: :class:`~frequensolve.imaging.controls.ControlSpace` or a
            single block. Omit to declare a survey and bind shared controls
            on a weighted sum using ``with_controls``.
        observed: :class:`~frequensolve.imaging.data.ObservedData` or any
            source it accepts (forward job, path stem, mapping, dataset).
        misfit: :class:`~frequensolve.imaging.misfit.Misfit`; defaults to
            ``Misfit.l2()``.
        frequencies: Frequencies solved per linearization; inferred from the
            observed data when omitted.
        site: Execution site; defaults to the configured ``Site()`` lazily.
        smoothing: Optional native regularization configuration inherited by FWI/LSRTM.
            Problem derivatives remain derivatives of the data objective.
        workdir: Directory for staged inputs and cache bookkeeping; defaults
            to ``<project>/imaging/<name>``.  On remote sites operator inputs
            written outside the project are uploaded with each job (below
            its ``inputs/external`` directory), so any local path works.
        name: Problem name, used for job prefixes and the default workdir.
        min_support: ``fwi_operator.controls.min_support`` relative support
            threshold (Sauce default ``1e-2``).
        submit_options: Site submission options pinned for every job.
        cache_capacity: Number of linearizations kept alive.
        sensitivity_quadrature: Use "wavefield" for discrete coefficient
            covectors on tensor controls. The default "auto" permits nodal
            sensitivity samples for imaging.
        gram_derivative: Use "total" to differentiate the DPG Gram matrix.
            The default keeps it frozen.
        kernel_derivative: Optional spectral-data objective, using ``residual="derivative"``
            with ``order=0..4``, or ``residual="window"`` with polynomial coefficients
            in physical seconds. Applies to all waveform terms and all derivative
            actions. Combine with complex frequencies for Laplace time windowing.
        point_source: Point loads of the solves: ``"auto"`` for Gaussian widths,
            ``"dirac"`` for singular loads. By default the loads follow the
            forward job in ``observed``, or ``"auto"`` for other data. Source
            derivatives treat a Gaussian source as a point at its center.

    Time-domain (transient) FWI: observed time traces of a
    :class:`~frequensolve.TransientJob` (``im.ObservedData(job)`` or the job
    itself) make the problem a
    :class:`~frequensolve.imaging.TransientImagingProblem` that reuses the
    job's clock, source wavelet and point-source treatment. For recorded time
    traces (``fs.convert_traces``) pass ``time=fs.TimeIntegration(...)`` and
    ``source=fs.TimeFunction(...)``. :meth:`from_forward` is the explicit form.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> "ImagingProblem":
        if (
            cls is ImagingProblem
            and "controls" not in kwargs
            and (args or "simulation" in kwargs)
        ):
            return cast(Any, ImagingSurvey(*args, **kwargs))
        if cls is ImagingProblem and _is_time_domain_request(kwargs):
            from frequensolve.imaging._transient_problem import (
                TransientImagingProblem,
            )

            return super().__new__(TransientImagingProblem)
        return super().__new__(cls)

    @overload
    @classmethod
    def from_forward(
        cls, forward: Mapping[str, BaseJob], *, simulation: Any = None, **options: Any
    ) -> JointProblem: ...

    @overload
    @classmethod
    def from_forward(
        cls, forward: BaseJob, *, simulation: Any = None, **options: Any
    ) -> ImagingProblem: ...

    @classmethod
    def from_forward(
        cls, forward: Any, *, simulation: Any = None, **options: Any
    ) -> ImagingProblem | JointProblem:
        """Define an inverse problem with the propagation settings of a forward job.

        A :class:`~frequensolve.SteadyJob` fits stationary observations using
        material controls. A mapping of named jobs with matching observations
        sums the survey misfits in one shared control space.
        A :class:`~frequensolve.TransientJob` template gives a time-domain
        problem with its clock, source wavelet, point-source treatment and
        solver overrides; a :class:`~frequensolve.FrequencyDomainJob` gives a
        frequency-domain problem at its frequencies. ``simulation`` replaces
        the template's simulation (e.g. the starting model); every other
        keyword is passed to the problem (``controls``, ``observed``, ...).
        """

        from frequensolve.simulation.jobs.forward import FrequencyDomainJob
        from frequensolve.simulation.jobs.steady import SteadyJob
        from frequensolve.simulation.jobs.transient import TransientJob

        if isinstance(forward, Mapping):
            from ._survey_bindings import bind_surveys

            return bind_surveys(forward, simulation=simulation, **options)
        if isinstance(forward, SteadyJob):
            from ._steady_problem import SteadyImagingProblem

            return SteadyImagingProblem(forward, simulation=simulation, **options)
        if isinstance(forward, TransientJob):
            from frequensolve.imaging._transient_problem import (
                TransientImagingProblem,
            )

            return TransientImagingProblem(
                forward.effective_simulation if simulation is None else simulation,
                forward=forward,
                **options,
            )
        if not isinstance(forward, FrequencyDomainJob):
            raise TypeError(
                "from_forward needs a SteadyJob, FrequencyDomainJob, TransientJob or mapping of jobs"
            )
        if "frequencies" in options:
            raise TypeError("the forward template supplies the solved frequencies")
        if options.get("point_source") is None:
            options["point_source"] = forward._point_source_spec() or "dirac"
        reference = None
        if forward.reference_model is not None:
            from frequensolve.simulation.jobs._reference import shifted_observations

            options["observed"], reference = shifted_observations(
                forward, options["observed"], options.get("misfit") or Misfit.l2()
            )
        problem = cls(
            forward.effective_simulation if simulation is None else simulation,
            frequencies=tuple(forward.f_list),
            **options,
        )
        problem._shared.reference_traces = reference
        return problem

    def __init__(
        self,
        simulation: Any,
        *,
        controls: Any = None,
        observed: Any,
        misfit: Optional[Misfit] = None,
        frequencies: Optional[Iterable[Any]] = None,
        site: Optional[BaseSite] = None,
        smoothing: Any = None,
        workdir: Optional[Union[str, Path]] = None,
        name: str = "imaging",
        min_support: Optional[float] = None,
        submit_options: Optional[Mapping[str, Any]] = None,
        cache_capacity: int = 2,
        outputs: Any = None,
        sensitivity_quadrature: Optional[str] = None,
        gram_derivative: Optional[str] = None,
        kernel_derivative: Optional[Mapping[str, Any]] = None,
        patches: Any = None,
        point_source: Optional[str] = None,
    ) -> None:
        from frequensolve.mesh.patches import PatchSet

        if patches is not None and not isinstance(patches, PatchSet):
            raise TypeError("patches must be a PatchSet")
        self._patches = patches
        self._patch_runtime: _PatchRuntime | None = None
        self._prepared_patches: PreparedPatchSet | None = None
        self._shared = _Shared(
            simulation,
            controls=controls,
            observed=observed,
            misfit=Misfit.l2() if misfit is None else misfit,
            frequencies=frequencies,
            site=site,
            smoothing=smoothing,
            workdir=workdir,
            name=name,
            min_support=min_support,
            submit_options=submit_options,
            cache_capacity=cache_capacity,
            outputs=outputs,
            sensitivity_quadrature=sensitivity_quadrature,
            gram_derivative=gram_derivative,
            kernel_derivative=kernel_derivative,
            point_source=point_source,
        )
        self._init_view()

    def _init_view(self) -> None:
        """Initialize the view-level attributes of a full (unrestricted) problem."""

        if not hasattr(self, "_patches"):
            self._patches = None
            self._patch_runtime = None
            self._prepared_patches = None
        self._patch_selection: tuple[int, ...] | None = None
        self._pml_stage: PatchStageSnapshot | None = None
        self._pml_simulation: Any = None
        self._active: Optional[Tuple[str, ...]] = None
        self._frequencies: Tuple[Any, ...] = tuple(self._shared.frequencies)
        self._masks: Dict[str, np.ndarray] = {}
        self._masks_adopted = False
        self._data_space: Optional[DataSpace] = None
        # View-level overrides of shared settings (``restrict``); absent keys
        # fall through to ``_shared``.
        self._overrides: Dict[str, Any] = {}
        self._misfit_payload_cache: Optional[_MisfitPayload] = None
        report = self.capabilities()
        if report["errors"]:
            raise ValueError(
                "imaging problem is not supported by Sauce: "
                + "; ".join(report["errors"])
            )

    @property
    def patches(self) -> PatchSet | None:
        """Reusable patch selection policy, or ``None`` for full-domain execution."""
        return self._patches

    def prepare_patches(self, *, edge_samples: bool = False) -> PreparedPatchSet:
        """Prepare and inspect patch geometry/acquisition without wave solves.

        ``edge_samples=True`` retains native edge samples for ``prepared.plot()``.
        """
        if self.patches is None:
            raise ValueError("this imaging problem has no patches")
        from types import SimpleNamespace

        self._prepared_patches = self.patches.prepare(
            self.simulation,
            self.frequencies,
            site=SimpleNamespace(run=self.backend.run_preparation),
            edge_samples=edge_samples,
        )
        return self._prepared_patches

    # -- identity -------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._shared.name

    @property
    def simulation(self) -> Any:
        """Return the bound copy of the simulation (controls installed)."""

        return self._shared.simulation

    @property
    def site(self) -> BaseSite:
        return self._shared.site

    @property
    def backend(self) -> Backend:
        return self._shared.backend

    @property
    def workdir(self) -> Path:
        return self._shared.workdir

    @property
    def cache(self) -> LinearizationCache:
        return self._shared.cache

    @property
    def observed_data(self) -> ObservedData:
        return self._shared.observed_data

    @property
    def observed_groups(self) -> List[ObservedGroup]:
        """Return the observed groups resolved against the simulation."""

        return list(self._shared.groups)

    @property
    def misfit(self) -> Misfit:
        """Return this view's misfit (a :meth:`restrict` override or the shared one)."""

        misfit = self._overrides.get("misfit")
        return self._shared.misfit if misfit is None else misfit

    @property
    def _misfit_payload(self) -> _MisfitPayload:
        if "misfit" not in self._overrides:
            return self._shared.misfit_payload
        if self._misfit_payload_cache is None:
            self._misfit_payload_cache = _MisfitPayload(
                self.misfit,
                self._shared.groups,
                self._shared.misfit_payload.unit_defaults,
            )
        return self._misfit_payload_cache

    @property
    def smoothing(self) -> Optional[SmoothingConfig]:
        """Return this view's gradient smoothing (override or shared)."""

        if "smoothing" in self._overrides:
            return self._overrides["smoothing"]
        return self._shared.smoothing

    def check_units(self) -> UnitReport:
        """Find inputs of this problem given as bare numbers.

        Covers the control blocks (``controls``), the misfit, the gradient
        smoothing and the simulation, read in the simulation's default units.
        Jobs the problem submits report the same inputs, and submission
        applies the project's ``missing_units`` setting to them.

        Returns:
            Report of each dimensional input without units, the units
            assumed for it and where they come from.
        """

        return _check_authored(self._authored_inputs(), self.simulation)

    def _authored_inputs(self) -> Tuple[Tuple[str, Any], ...]:
        """Return the ``(name, object)`` authoring inputs :meth:`check_units` walks."""

        return (
            ("controls", self._shared.space),
            ("misfit", self.misfit),
            ("smoothing", self.smoothing),
            ("simulation", self._shared.source_simulation),
        )

    @property
    def sensitivity_quadrature(self) -> str:
        """Material pullback integration policy shared by all restricted views."""
        return self._shared.sensitivity_quadrature or "auto"

    @property
    def gram_derivative(self) -> str:
        """DPG Gram derivative policy shared by all restricted views."""
        return self._wave_sensitivity() or "frozen"

    @property
    def kernel_derivative(self) -> Optional[Dict[str, Any]]:
        """Return the spectral-data selection, copied to keep cache identity stable."""

        return copy.deepcopy(
            self._overrides.get("kernel_derivative", self._shared.kernel_derivative)
        )

    @property
    def min_support(self) -> Optional[float]:
        """Return this view's relative support threshold (override or shared)."""

        if "min_support" in self._overrides:
            return self._overrides["min_support"]
        return self._shared.min_support

    @property
    def weights(self) -> Optional[Tuple[float, ...]]:
        """Return this view's per-frequency objective weights (``None`` = unit)."""

        return self._overrides.get("weights")

    def identity(self) -> Dict[str, Any]:
        """Return the state-independent identity of this view.

        The mapping combines the shared problem identity (simulation, misfit,
        observed data, smoothing, support threshold) with this view's active
        blocks, frequencies and overrides.  Workflows fingerprint it to reject
        checkpoints that belong to a different problem.
        """

        return {
            **self._shared.identity(),
            **(
                {"material_metric_derivative": True} if self._wave_sensitivity() else {}
            ),
            **(
                {"pml_stage": self._pml_stage.identity}
                if self._pml_stage is not None
                else {}
            ),
            **(
                {"wave_mesh": self._shared.wave_mesh.identity}
                if self._shared.wave_mesh
                else {}
            ),
            **({"patches": self.patches.to_dict()} if self.patches is not None else {}),
            **(
                {"patch_selection": self._patch_selection}
                if self._patch_selection is not None
                else {}
            ),
            "active": list(self.space.blocks),
            "frequencies": list(self._frequencies),
            **self._override_identity(),
            **_kernel_window_fingerprint(self.kernel_derivative, self._shared.project),
        }

    def _override_identity(self) -> Dict[str, Any]:
        """Return the fingerprint contribution of this view's overrides."""

        parts: Dict[str, Any] = {}
        if "misfit" in self._overrides:
            misfit: dict[str, Any] = self._misfit_payload.to_fs(_FingerprintContext())
            # Explicitly restating the shared misfit does not change the
            # receiver state. Keep equivalent views on the same cache entry.
            if fingerprint(misfit=misfit) != fingerprint(
                misfit=self._shared._static_identity()["misfit"]
            ):
                parts["misfit_override"] = misfit
        if "smoothing" in self._overrides:
            parts["smoothing_override"] = _smoothing_identity(
                self._overrides["smoothing"], self.simulation
            )
        if "min_support" in self._overrides:
            parts["min_support_override"] = self._overrides["min_support"]
        if "weights" in self._overrides:
            parts["weights_override"] = list(self._overrides["weights"])
        if (
            "kernel_derivative" in self._overrides
            and self.kernel_derivative != self._shared.kernel_derivative
        ):
            parts["kernel_derivative_override"] = self.kernel_derivative
        return parts

    @property
    def frequencies(self) -> List[Any]:
        """Return the frequencies of this view."""

        return list(self._frequencies)

    @property
    def full_space(self) -> BoundControlSpace:
        """Return the complete bound space (every block, no support masks)."""

        return self._shared.space

    @property
    def space(self) -> ControlSpace:
        """Return this view's control space (active blocks, adopted support)."""

        space: ControlSpace = self._shared.space
        if self._active is not None:
            space = space.restrict(list(self._active))
        if self._masks:
            space = space.with_support(self._masks, self.min_support)
        return space

    @property
    def data_space(self) -> DataSpace:
        if self.patches is not None:
            return self.linearize(gradient=False).data_space
        if self._data_space is None:
            self._data_space = DataSpace.from_simulation(
                self.simulation, frequencies=self._frequencies
            )
        return self._data_space

    @property
    def state(self) -> Optional[ControlState]:
        """Return the current full baseline (shared by every view).

        Source, reflectivity, mesh and registry blocks have baselines only
        Sauce knows (``controls.state_output``).  On a space with such blocks
        the first access runs registry discovery (one value-only linearize at
        the authored point, see :meth:`linearize`) so the state never exposes
        FrequenSolve's provisional placeholders; material/interface-only
        spaces are known locally and submit nothing.
        """

        self._ensure_registry()
        return self._shared.state

    @state.setter
    def state(self, value: ControlState) -> None:
        self._shared.set_state(value)

    @property
    def mechanism_scaling(self) -> Dict[str, float]:
        """Return the reference scale ``s_ref`` of every mechanism block.

        The optimizer coordinate of ``source.<i>.mechanism`` is ``physical /
        s_ref``: one reference per block, taken from the first discovered
        registry baseline (task 1 of that linearize) and kept for the
        problem's lifetime -- across :meth:`restrict` views with other
        frequencies, :meth:`with_controls` and checkpoint resume.  Empty until
        a baseline with mechanism blocks is known.
        """

        return dict(self._shared.reference_scaling or {})

    def _pin_mechanism_scaling(
        self,
        scaling: Mapping[str, float],
        units: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Fix ``s_ref`` (checkpoint resume); a different fixed value raises."""

        self._shared.pin_reference(scaling, units, strict=True)
        state = self._shared.state
        if state is not None and not self._shared.state_provisional:
            self._shared.state = self._shared.normalize(state)

    def __repr__(self) -> str:
        return (
            f"ImagingProblem(name={self.name!r}, blocks={list(self.space.blocks)}, "
            f"frequencies={self.frequencies})"
        )

    # -- views ----------------------------------------------------------------

    def restrict(
        self,
        frequencies: Optional[Iterable[Any]] = None,
        active: Optional[Union[str, Sequence[str]]] = None,
        *,
        misfit: Optional[Misfit] = None,
        loss: Any = None,
        smoothing: Any = _UNSET,
        min_support: Any = _UNSET,
        weights: Any = _UNSET,
        kernel_derivative: Any = _UNSET,
        support: str = "inherit",
        patches: Any = _UNSET,
    ) -> "ImagingProblem":
        """Return a stage view sharing state, cache, backend and simulation.

        Args:
            frequencies: Subset of this view's frequencies (matched with
                ``numpy.isclose``).
            active: Block keys, addresses or qualified names selecting the
                active subspace, in order.
            misfit: Replace the misfit for this view (stage-level objective).
            loss: Keep this view's misfit but swap the loss of every term
                (``"huber"``, :class:`~frequensolve.imaging.misfit.Loss`, ...).
                Cannot be combined with ``misfit``.
            smoothing: Replace the gradient smoothing for this view
                (``None`` switches it off; omit to inherit).
            min_support: Replace the relative support threshold for this
                view (``None`` restores Sauce's default; omit to inherit).
            weights: One nonnegative objective weight per frequency of the
                new view (``None`` restores unit weights; omit to inherit,
                in which case an inherited table is sliced with
                ``frequencies``).  Weights scale value, gradient and normal
                operator; ``J`` stays unweighted.
            support: ``"inherit"`` reuses the support masks this view already
                adopted; ``"refresh"`` makes the new view adopt masks from its
                own first ``linearize`` (stage transitions, spec §4.1.1).
            kernel_derivative: Replace the spectral-data selection for this stage;
                ``None`` restores ordinary waveform data, omission inherits it.
        """

        if support not in {"inherit", "refresh"}:
            raise ValueError("support must be 'inherit' or 'refresh'")
        if misfit is not None and loss is not None:
            raise ValueError("pass either misfit or loss, not both")
        view = object.__new__(type(self))
        view._shared = self._shared
        from frequensolve.mesh.patches import PatchSet

        if self._shared.wave_mesh and patches is not _UNSET and patches is not None:
            raise ValueError("Cannot attach root patches to a full-domain wave mesh")
        view._patches = self.patches if patches is _UNSET else patches
        if view._patches is not None and not isinstance(view._patches, PatchSet):
            raise TypeError("patches must be a PatchSet")
        same_patches = patches is _UNSET or patches is self.patches
        view._patch_runtime = (
            self._patch_runtime
            if same_patches
            and support == "inherit"
            and misfit is None
            and loss is None
            and kernel_derivative is _UNSET
            else None
        )
        view._patch_selection = self._patch_selection
        view._pml_stage = self._pml_stage
        view._pml_simulation = self._pml_simulation
        view._prepared_patches = self._prepared_patches if same_patches else None
        view._data_space = None
        view._overrides = dict(self._overrides)
        view._misfit_payload_cache = None
        if misfit is not None:
            if not isinstance(misfit, Misfit):
                raise TypeError("misfit must be a Misfit")
            view._overrides["misfit"] = misfit
        elif loss is not None:
            view._overrides["misfit"] = _misfit_with_loss(self.misfit, loss)
        if smoothing is not _UNSET:
            view._overrides["smoothing"] = control_smoothing(smoothing)
        if kernel_derivative is not _UNSET:
            view._overrides["kernel_derivative"] = _kernel_derivative(
                kernel_derivative, residuals=("derivative", "window")
            )
        if min_support is not _UNSET:
            if min_support is not None:
                threshold = float(min_support)
                if not math.isfinite(threshold) or threshold < 0.0:
                    raise ValueError("min_support must be finite and non-negative")
                min_support = threshold
            view._overrides["min_support"] = min_support
        if active is None:
            view._active = self._active
        else:
            view._active = tuple(self.space.restrict(active).blocks)
        inherited = self._overrides.get("weights")
        if frequencies is None:
            view._frequencies = self._frequencies
        else:
            selected: List[Any] = []
            positions: List[int] = []
            available = np.asarray(self._frequencies, dtype=complex)
            requested = _normalize_frequencies(frequencies)
            indices = _frequency_indices(
                available, np.asarray(requested, dtype=complex)
            )
            for value, position in zip(requested, indices):
                if position < 0:
                    raise ValueError(
                        f"frequency {value!r} is not one of {self.frequencies}"
                    )
                canonical = self._frequencies[int(position)]
                if canonical in selected:
                    raise ValueError(f"frequency {value!r} selected twice")
                selected.append(canonical)
                positions.append(int(position))
            view._frequencies = tuple(selected)
            if inherited is not None:
                view._overrides["weights"] = tuple(inherited[i] for i in positions)
        if weights is not _UNSET:
            if weights is None:
                view._overrides.pop("weights", None)
            else:
                table = np.asarray(
                    _ordered_weights(weights, view._frequencies), dtype=np.float64
                ).reshape(-1)
                if table.size != len(view._frequencies):
                    raise ValueError(
                        f"expected {len(view._frequencies)} frequency weights, "
                        f"received {table.size}"
                    )
                if not np.all(np.isfinite(table)) or np.any(table < 0.0):
                    raise ValueError("frequency weights must be finite and nonnegative")
                view._overrides["weights"] = tuple(float(w) for w in table)
        names = set(view._active or self._shared.space.blocks)
        if support == "refresh":
            view._masks = {}
            view._masks_adopted = False
        else:
            view._masks = {n: m for n, m in self._masks.items() if n in names}
            view._masks_adopted = self._masks_adopted
        report = view.capabilities()
        if report["errors"]:
            raise ValueError(
                "restricted imaging problem is not supported by Sauce: "
                + "; ".join(report["errors"])
            )
        return view

    def with_misfit(
        self, misfit: Optional[Misfit] = None, *, loss: Any = None
    ) -> "ImagingProblem":
        """Return this view with another misfit (or loss); see :meth:`restrict`."""

        return self.restrict(misfit=misfit, loss=loss)

    def freeze_pml(
        self, directory: str | Path, *, stage: PatchStageSnapshot | None = None
    ) -> "ImagingProblem":
        """Use the stage-entry boundary material for the PML in this view.

        The stage keeps its exterior coefficients fixed while physical material
        controls change. Create a new stage after accepting a new reference
        model. On resume pass the original verified stage.
        """
        from frequensolve.mesh._stage_snapshot import PatchStageSnapshot
        from frequensolve.simulation.simulation import BaseSimulation

        if self._shared.wave_mesh is not None:
            raise ValueError("A replayed wave mesh already fixes its PML stage")
        if self.patches is not None:
            raise ValueError(
                "Patch imaging freezes its exterior during patch preparation"
            )
        self._ensure_registry()
        if self._shared.baseline is None:
            self._discover_registry()
        if stage is None:
            state = self._complete_state_file(self._require_state())
            stage = PatchStageSnapshot.publish(
                Path(directory),
                self.simulation,
                state,
                None,
                name=self.name,
                frequencies=[complex(f) for f in self.frequencies],
            )
        else:
            stage = stage.verify()
        view = self.restrict(support="refresh")
        view._pml_stage = stage
        view._pml_simulation = BaseSimulation.load(
            stage.simulation_file,
            project_path=stage.manifest.parent,
        )
        return view

    def freeze_reliability(
        self, v: Any = None, *, relative_floor: Any = None, window: Any = None
    ) -> "ImagingProblem":
        """Return a native receiver view with predicted confidence frozen.

        Prepare one multifrequency forward reference, then store immutable
        confidence weights for all trial models. The returned view supports
        ordinary FWI, Huber/Student-t, normal actions and regularization.
        Call again on the original problem at an accepted model to begin a
        new stage with refreshed confidence; never refresh within a line search.
        Synthetic arrays use pooled predicted power. Frozen reliability scales
        the loss and gradient while the static normalization stays unchanged.
        Sparse receiver weights are stored by public trace ID. Patch problems
        are unsupported.
        ``relative_floor`` sets confidence independently of attribute stabilization.
        With ``window=im.SyntheticArray.gaussian(sigma=...)``, confidence uses a
        local predicted-power reference (default floor 0.1), instead of the
        shot-wide observed RMS. The window smooths only the confidence reference;
        the comparison's array, if supplied, separately pools the attributes.
        Author separate receiver groups for lines
        that must not share a confidence neighborhood.
        """
        from ._reliability import freeze

        return freeze(self, v, relative_floor=relative_floor, window=window)

    def with_controls(
        self,
        controls: Any,
        *,
        state: Optional[ControlState] = None,
        mesh_averaging_wavelengths: float = 0.5,
        mesh_transfer: Optional[str] = None,
        mesh_smoothing_length: Optional[Any] = None,
        transfer: Optional[Transfer] = None,
        discovery_frequencies: Optional[Iterable[Any]] = None,
    ) -> "ImagingProblem":
        """Return a problem over another control layout (resolution change).

        The new problem shares this problem's caller simulation, site,
        backend (job naming), observed data, misfit, frequencies, smoothing,
        support threshold, workdir root and linearization cache; its
        linearizations are keyed by an identity that includes the new
        control layout, so they never collide with this problem's.  It is a
        full problem: this view's active blocks, frequency subset and
        overrides are not carried over (stage views re-apply them).

        Args:
            controls: A complete :class:`ControlSpace` (or single block), or a
                mapping ``{block key: new block spec}`` replacing those blocks
                of :attr:`full_space` and keeping the others (e.g.
                ``{"vp": im.DepthProfile("vp", "sediment", spacing=25*u.m)}``).
            mesh_averaging_wavelengths: Half-width of the sizing-only averaging
                window in material-average wavelengths (default 0.5). Used when
                explicitly replacing mesh blocks.
            transfer: ``im.Transfer.nodal()`` (default) or
                ``im.Transfer.l2(smooth=100 * u.m)`` for integral projection
                with optional model smoothing. Bare smoothing lengths are in
                the simulation's default length (``m`` unless
                ``Project(units=...)`` says otherwise).
                Use ``smooth_wavelengths`` instead for accepted-wavespeed-dependent smoothing.
                Cannot be combined with the legacy mesh transfer keywords.
            mesh_transfer: Legacy spelling: ``"nodal"`` (default) or ``"l2"``. L2 transfer
                integrates the source and target constrained bases on their
                common partition, for refinement or coarsening.
            mesh_smoothing_length: Nonnegative smoothing length for L2
                transfer, a length quantity or a bare number in the default
                length. Zero gives an L2 projection; positive values solve
                the target mass-plus-length-squared-stiffness system. Smooths
                control coefficients (log updates for log controls), not the
                authored reference. Requires ``mesh_transfer="l2"``.
            state: The initial state.  ``None`` transfers the current state;
                a state on this problem's layout is transferred; a state on
                the new layout is adopted as is.
            discovery_frequencies: Restrict native registry discovery to these
                frequencies when changing layout. The returned problem still
                supports the complete frequency schedule.

        The transfer is block-wise: blocks whose layout is unchanged are
        copied, material profile / lattice blocks are projected with
        :meth:`ControlSpace.transfer_to` (exact for fields the new basis
        represents, e.g. a hat profile refined by node bisection), blocks
        absent from this problem take the new problem's authored values, and
        mesh blocks explicitly listed in ``controls`` are rebuilt by Sauce from
        the accepted, spatially averaged material and transferred by the selected
        native interpolation or projection method. Their material, reference and
        transform remain fixed.
        Interface, source, reflectivity and registry blocks must keep their layout.
        General mesh coarsening is approximate; native setup currently uses one
        MPI rank, while subsequent solves may use distributed controls.

        Raises:
            KeyError: A mapping names a block key this problem does not have.
            ValueError: The layouts cannot be transferred.
        """
        policy = resolve_transfer(transfer, mesh_transfer, mesh_smoothing_length)
        if self._shared.wave_mesh:
            raise ValueError(
                "Rebind controls on the parent and capture a new wave mesh"
            )
        mesh_transfer = policy.method
        mesh_smoothing_length = policy.smoothing_length_m(self.simulation)
        shared = self._shared
        self._ensure_registry()
        old_full = shared.space
        explicit_keys = set(controls) if isinstance(controls, Mapping) else None
        space = _control_layout(controls, old_full)
        if getattr(self, "propagation_domain", None) == "steady":
            if mesh_transfer != "nodal" or mesh_smoothing_length:
                raise ValueError("Use nodal transfer on a shared material basis")
            return _rebind_surveys(
                shared, space, self._require_state() if state is None else state
            )
        transferred_mesh = None
        mesh_keys = {
            key
            for key, spec in space.specs.items()
            if isinstance(spec, MeshParameters)
            and (explicit_keys is None or key in explicit_keys)
        }
        if not mesh_keys and (mesh_transfer != "nodal" or mesh_smoothing_length):
            raise ValueError(
                "mesh transfer options require an explicit MeshParameters replacement"
            )
        if mesh_keys:
            from ._mesh_adaptation import adapt_meshes

            if state is None:
                state = self._require_state()
            if not state.space.without_support().equivalent(old_full.without_support()):
                raise ValueError(
                    "mesh adaptation needs the accepted state on the previous layout"
                )
            space, transferred_mesh = adapt_meshes(
                self,
                space,
                state,
                mesh_averaging_wavelengths,
                mesh_keys,
                transfer=mesh_transfer,
                smoothing_length=mesh_smoothing_length,
                **(
                    {
                        "smoothing_wavelengths": policy.smoothing_wavelengths,
                        "smoothing_frequency": policy.frequency,
                    }
                    if policy.smoothing_wavelengths is not None
                    else {}
                ),
            )
        layout = fingerprint(
            space=[[key, repr(spec)] for key, spec in space.specs.items()]
        )
        source = shared.source_simulation
        derived = _Shared(
            source,
            controls=space,
            observed=shared.observed_source,
            misfit=shared.misfit,
            frequencies=shared.frequencies,
            site=shared._site,
            smoothing=shared.smoothing,
            workdir=shared.workdir,
            name=shared.name,
            min_support=shared.min_support,
            submit_options=shared.submit_options,
            cache_capacity=shared.cache.capacity,
            sensitivity_quadrature=shared.sensitivity_quadrature,
            gram_derivative=shared.gram_derivative,
            kernel_derivative=shared.kernel_derivative,
            point_source=shared.incident_load or "dirac",
            parent=shared,
            working_name=f"{source.name}__{shared.name}__{layout.split(':')[-1][:10]}",
        )
        problem = object.__new__(ImagingProblem)
        problem._shared = derived
        problem._patches = self.patches
        problem._patch_runtime = None
        problem._prepared_patches = None
        problem._init_view()
        if derived.pending_manifest:
            discovery = (
                problem
                if discovery_frequencies is None
                else problem.restrict(frequencies=discovery_frequencies)
            )
            discovery._ensure_registry()
        new_full = derived.space.without_support()
        if state is None:
            state = self._require_state()
        # The mechanism reference scales outlive the layout change: the new
        # problem's coordinates are the same ``physical / s_ref``.
        if shared.reference_scaling:
            derived.pin_reference(shared.reference_scaling, shared.reference_units)
        if state.space.without_support().equivalent(new_full):
            derived.set_state(state)
        else:
            derived.set_state(
                _transfer_state(state, old_full, derived, transferred_mesh)
            )
        return problem

    # -- states and vectors ---------------------------------------------------

    def _ensure_registry(self) -> None:
        """Run registry discovery if Sauce owns baselines this problem lacks."""

        shared = self._shared
        if shared.baseline is None and shared.sauce_owned:
            self._discover_registry()

    def _require_state(self, *, discover: bool = True) -> ControlState:
        if discover:
            self._ensure_registry()
        state = self._shared.state
        if state is None:
            raise ValueError(
                "the control state is unknown until the first linearize supplies "
                "the registry manifest (mesh controls)"
            )
        return state

    def _state_at(
        self,
        v: Any,
        base: Optional[ControlState] = None,
        *,
        discover: bool = True,
    ) -> ControlState:
        """Return the full state at ``v`` (vector on this view's space).

        ``discover=False`` skips registry discovery (``dry_run`` submits
        nothing), leaving Sauce-owned blocks at their provisional values.
        """

        if isinstance(v, ControlState):
            if v.space.blocks != self._shared.space.blocks:
                raise ValueError("state does not cover the problem's control blocks")
            return self._shared.normalize(v)
        state = self._require_state(discover=discover) if base is None else base
        if v is None:
            return state
        vector = v if isinstance(v, ControlVector) else ControlVector(v, self.space)
        return state.with_update(vector)

    def _linearization_point(self, v: Any) -> Optional[ControlState]:
        """Return the state a linearize at ``v`` runs (``None``: pending layout).

        ``v=None`` before registry discovery is the authored point, which
        discovers the registry in its own job; anything else goes through
        :meth:`_state_at` (discovering first when Sauce owns baselines).
        """

        shared = self._shared
        if v is None and (
            shared.state is None
            or (shared.baseline is None and shared.state_provisional)
        ):
            return shared.state
        return self._state_at(v)

    def vector(self, state: Optional[ControlState] = None) -> ControlVector:
        """Return the active slice of ``state`` (default: the current state)."""

        return (self._require_state() if state is None else state).vector(self.space)

    def state_from(self, vector: _VectorLike) -> ControlState:
        """Return the current state with ``vector`` written into the active DOFs."""

        return self._state_at(vector)

    # -- linearization --------------------------------------------------------

    def _fingerprint(self, state: Optional[ControlState]) -> str:
        return fingerprint(
            **self.identity(),
            state=None if state is None else state.values,
        )

    def _control_active(self, space: ControlSpace) -> Optional[List[str]]:
        """Return ``control_sensitivities.active`` for a smoothed job."""

        model = [
            unqualified_block_name(name)
            for name in space.blocks
            if name.startswith("model.")
        ]
        if not model:
            raise ValueError("smoothing requires at least one model.* block")
        return None if len(model) == len(space.blocks) else model

    def _wave_sensitivity(self) -> Optional[str]:
        """Include changes in the test norm for joint and differential waveforms.

        The wave operator is reassembled at each trial model. Omitting these
        terms can bias relative survey sensitivities on coarse meshes.
        """
        shared = self._shared
        if shared.gram_derivative is not None:
            return "total" if shared.gram_derivative == "total" else None
        if not shared.joint_survey and shared.reference_traces is None:
            return None
        sim = shared.simulation
        if (
            sim.physics not in {"acoustic", "em", "elastic"}
            or getattr(sim, "_axisymmetric", False)
            or _imported_method(sim) not in {"", "dpg"}
            or self.kernel_derivative is not None
            or self.misfit.explicit_terms is not None
            or self.misfit.comparison is None
            or self.misfit.comparison.kind != "waveform"
            or self._reflectivity() is not None
            or any(
                b.kind not in {"profile", "grid"} for b in self.space.resolved_blocks
            )
        ):
            return None
        return "total"

    def _linearize_job(
        self,
        space: ControlSpace,
        control_state: Optional[Path],
        *,
        gradient: bool,
        discover: bool = False,
        receiver_diagonal: Optional[Mapping[str, Any]] = None,
        background: bool = False,
    ) -> FWIOperatorJob:
        shared = self._shared
        smoothing = None  # Model regularization is assembled by the workflow.
        # The registry discovery linearize asks for ``state_output`` and
        # ``manifest`` (task-suffixed when the job has several tasks); a
        # space with active mechanism blocks asks for ``state_output`` on
        # every linearize, whose ``/scaling`` gives each task's mechanism
        # coordinate scale ``s_task`` (see :class:`Linearization`).
        wants_scaling = bool(_mechanism_blocks(space))
        return FWIOperatorJob(
            shared.backend.job_name("linearize"),
            self._pml_simulation if self._pml_stage is not None else shared.simulation,
            list(self._frequencies),
            action="linearize",
            active=list(space.blocks),
            state="state.json",
            background="background.json" if background else None,
            # A file-system property of the site (one file per rank or task).
            background_layout=(
                getattr(shared.backend.site, "background_layout", "rank")
                if background
                else None
            ),
            covector="gradient.h5" if gradient else None,
            objective="report.json",
            control_state=control_state,
            **self._stage_inputs(),
            state_output="baseline.h5" if discover or wants_scaling else None,
            manifest="registry.json" if discover or not gradient else None,
            min_support=self.min_support,
            misfit=self._misfit_payload,
            reflectivity=self._reflectivity(),
            receiver_diagonal=receiver_diagonal,
            sensitivity_quadrature=self._shared.sensitivity_quadrature,
            gram_derivative=(
                self._wave_sensitivity() if receiver_diagonal is None else None
            ),
            kernel_derivative=self.kernel_derivative,
            source_controls=self._source_controls(space),
            # Sauce only accepts weights on covector-carrying jobs (they drive
            # the --smooth aggregation); value-only linearizations weight the
            # reports on the FrequenSolve side (Linearization.frequency_weights).
            weights=(
                None if self.weights is None or not gradient else list(self.weights)
            ),
            smoothing=smoothing,
            outputs=shared.outputs if gradient else None,
            control_active=(
                self._control_active(space) if smoothing is not None else None
            ),
        )

    def _run_job(self, job: FWIOperatorJob) -> None:
        """Run ``job`` through the backend and fail on any failed task."""

        self.backend.run(job)
        self._check_tasks(job)

    def _solver_supports(
        self, operation: str, *, require_catalog: bool = False
    ) -> bool:
        """Whether the site's solver backend lists catalog ``operation``.

        A site without a capability report is assumed compatible unless
        ``require_catalog`` is true.
        """

        query = getattr(self.site, "solver_capabilities", None)
        report = (
            query(**solver_backend_selection(self.simulation))
            if callable(query)
            else None
        )
        return (not require_catalog) if report is None else report.supports(operation)

    @staticmethod
    def _check_tasks(job: FWIOperatorJob) -> None:
        """Fail on any failed task of a finished job.

        Sites may report a run as completed while a task failed on solver
        convergence; surface those failures with their reasons.
        """

        failed_tasks = getattr(job, "failed_tasks", None)
        failures = failed_tasks() if callable(failed_tasks) else []
        if failures:
            details = "; ".join(
                f"task {row.get('task')} ({row.get('frequency')} Hz): "
                f"{row.get('reason') or row.get('status')}"
                for row in failures
            )
            raise RuntimeError(
                f"{job.action} job {job.name!r} has failed task(s): {details}; "
                f"see {job._stdout_path}"
            )

    def _source_controls(self, space: ControlSpace) -> Optional[Dict[str, Any]]:
        if any(b.kind == "source" for b in space.resolved_blocks):
            return {"location_method": "analytic"}
        return None

    def _reflectivity(self) -> Optional[Dict[str, Any]]:
        """Preserve the physical scattering model independently of active controls.

        ``controls.active`` selects derivative columns, not which fields
        contribute to the prediction. Frozen contrasts still need their
        definitions so Sauce registers and restores their baseline values.
        """

        payload = getattr(self._shared.space, "reflectivity_payload", None)
        return None if payload is None else payload()

    def _stage_inputs(self) -> dict[str, Any]:
        """Use the verified mesh and its own PML stage together when replaying."""
        mesh = self._shared.wave_mesh
        if mesh is not None:
            return mesh.inputs()
        return {"pml_stage": self._pml_stage}

    def _operator_job(
        self,
        space: ControlSpace,
        action: str,
        *,
        frequencies: Sequence[Any],
        **kwargs: Any,
    ) -> FWIOperatorJob:
        """Build one jvp/vjp/normal job over ``space`` (shared by Linearization)."""

        shared = self._shared
        if action in {"jvp", "vjp", "normal"} and not kwargs.get("extension"):
            kwargs.setdefault("gram_derivative", self._wave_sensitivity())
        return FWIOperatorJob(
            shared.backend.job_name(action),
            self._pml_simulation if self._pml_stage is not None else shared.simulation,
            list(frequencies),
            action=action,
            active=list(space.blocks),
            misfit=self._misfit_payload,
            reflectivity=self._reflectivity(),
            source_controls=self._source_controls(space),
            sensitivity_quadrature=self._shared.sensitivity_quadrature,
            kernel_derivative=self.kernel_derivative,
            **self._stage_inputs(),
            **kwargs,
        )

    def _is_authored(self, state: Optional[ControlState]) -> bool:
        authored = self._shared.authored
        return (
            state is None
            or authored is None
            or np.array_equal(state.values, authored.values)
        )

    def is_authored(self, state: Optional[ControlState] = None) -> bool:
        """Return whether ``state`` (default: the current one) is the authored baseline."""

        return self._is_authored(self._shared.state if state is None else state)

    def _inline_authoring(self) -> bool:
        """Return whether points are authored into the simulation, not a state file.

        Sauce's ``controls.state`` must carry every registry block.  A space
        made only of material and interface blocks avoids the file: the
        coefficients are installed in the working simulation (Sauce's
        authored baseline is then the point itself).  Other spaces stage
        ``controls.state`` built on the discovered registry baseline; its
        mechanism ``/scaling`` lets every frequency task replay it.
        """

        space = self._shared.space
        if not space.resolved:
            return False
        return all(block.kind in _FRS_AUTHORED_KINDS for block in space.resolved_blocks)

    def _sync_simulation(self, state: Optional[ControlState]) -> None:
        """Author ``state``'s coefficients in the working simulation when inline."""

        shared = self._shared
        if (
            self._pml_stage is not None
            or shared.wave_mesh is not None
            or state is None
            or not self._inline_authoring()
        ):
            return
        digest = _digest(state.values)
        if shared.installed == digest:
            return
        simulation = shared.simulation
        full = shared.space
        for block, sl in zip(full.resolved_blocks, full.full_slices.values()):
            values = np.array(state.values[sl], copy=True)
            block_id = unqualified_block_name(block.name)
            if block.kind == "interface":
                _install_interface(simulation, block_id, values)
            else:
                _install_material(simulation, block_id, values)
        simulation.save()
        shared.installed = digest

    def _stage_state(
        self, key: str, state: Optional[ControlState]
    ) -> Tuple[Path, Optional[Path]]:
        """Stage ``controls.state`` for ``state``; ``None`` runs the authored baseline.

        Sauce requires the complete registry baseline, so a state can only be
        written once :attr:`_Shared.baseline` is known (after the first
        linearize).  The authored baseline itself needs no file, and neither
        does a point authored inline (:meth:`_inline_authoring`).
        """

        stage = self.workdir / key.split(":")[-1][:16]
        stage.mkdir(parents=True, exist_ok=True)
        if self._pml_stage is not None:
            candidate = self._require_state() if state is None else state
            return stage, self._complete_state_file(candidate).write(stage / "state.h5")
        baseline = self._shared.baseline
        if self._shared.wave_mesh:
            if state is None or baseline is None:
                raise ValueError("Mesh replay requires a complete registered state")
            return stage, self._complete_state_file(state).write(stage / "state.h5")
        if (
            state is None
            or self._is_authored(state)
            or baseline is None
            or self._inline_authoring()
        ):
            return stage, None
        self._complete_state_file(state).write(stage / "state.h5")
        return stage, stage / "state.h5"

    def save_state(self, path: Union[str, Path], v: Any = None) -> Path:
        """Save a complete solver control state, including inactive registry blocks.

        Unlike ``problem.state.save``, this includes Sauce-owned source
        baselines and mesh basis identities needed to replay a standalone job.
        Registry discovery runs when necessary.
        """
        if self._shared.baseline is None:
            self._discover_registry()
        state = self._state_at(v)
        return self._complete_state_file(state).write(path)

    def _complete_state_file(self, state: ControlState) -> ControlStateFile:
        """Overlay active state values on the complete discovered registry."""
        baseline = self._shared.baseline
        if baseline is None:
            raise RuntimeError(
                "Complete control-state export requires registry discovery"
            )
        blocks = dict(baseline.blocks)
        for name, values in state.blocks().items():
            if name not in blocks:
                raise ValueError(f"Sauce's control registry has no block {name!r}")
            if values.size != blocks[name].size:
                raise ValueError(
                    f"block {name!r} has {values.size} DOFs locally but "
                    f"{blocks[name].size} in Sauce's registry"
                )
            blocks[name] = values
        # ``/scaling`` states the coordinate scale of each mechanism block so
        # Sauce can replay it in any frequency task: blocks taken from the
        # registry baseline keep its scaling, blocks of ``state`` use the
        # state's (a block without scaling is read in task coordinates).
        own = set(state.space.blocks)
        scaling = {
            name: value for name, value in baseline.scaling.items() if name not in own
        }
        units = {
            name: value
            for name, value in baseline.scaling_units.items()
            if name in scaling
        }
        scaling.update(state.scaling)
        units.update(state.scaling_units)
        identities = dict(baseline.control_spaces)
        if self._shared.manifest is not None:
            identities.update(
                {
                    b.name: b.basis_identity
                    for b in self._shared.manifest.blocks
                    if b.basis_identity
                }
            )
        return ControlStateFile(
            blocks, scaling=scaling, scaling_units=units, control_spaces=identities
        )

    def _read_masks(
        self, job: FWIOperatorJob, space: ControlSpace
    ) -> Optional[Dict[str, np.ndarray]]:
        """Return Sauce's support masks for ``space`` or ``None`` when absent.

        Every task of a multi-frequency job measures support on its own
        (per-frequency mesh adaptation and quadrature), but the optimizer
        coordinate is shared by all tasks: a DOF is supported only if every
        task supports it (logical AND).  A DOF that some task cannot resolve
        would otherwise be moved by the gradient of the tasks that can, with
        no data constraint from the others, and the freeze would depend on
        which frequency happens to be task 1.  The AND matches the reduction
        of the covector parts' masks (:func:`reduce_covectors`).
        """

        files: List[Any] = []
        tasks = range(1, job.n_tasks + 1)
        if job.state_output is not None and all(
            job.state_output_file(task).is_file() for task in tasks
        ):
            files = [read_state_output(job, task) for task in tasks]
        elif job.covector is not None and all(
            job.covector_file(task).is_file() for task in tasks
        ):
            files = [
                ControlVectorFile.read(job.covector_file(task), native=False)
                for task in tasks
            ]
        elif self._shared.baseline is not None:
            files = [self._shared.baseline]
        files = [file for file in files if file.support]
        if not files:
            return None
        masks: Dict[str, np.ndarray] = {}
        for name in space.blocks:
            for file in files:
                if name not in file.blocks:
                    continue
                mask = np.asarray(file.support_mask(name), dtype=bool)
                masks[name] = mask if name not in masks else masks[name] & mask
        return masks

    def _task_factors(
        self, job: FWIOperatorJob, space: ControlSpace
    ) -> List[Dict[str, float]]:
        """Return ``s_ref / s_task`` of every active mechanism block per task.

        ``s_task`` is the ``/scaling/<block>`` of task ``task``'s
        ``state_output`` (requested on every linearize of a space with
        mechanism blocks); ``s_ref`` is the problem's fixed reference.
        Without ``/scaling`` (older Sauce builds) the coordinates of a
        single-task job are used as they are; a multi-task job cannot convert
        them and raises.
        """

        names = _mechanism_blocks(space)
        tables: List[Dict[str, float]] = [{} for _ in range(job.n_tasks)]
        if not names:
            return tables
        reference = self._shared.reference_scaling or {}
        for task in range(1, job.n_tasks + 1):
            exported = (
                read_state_output(job, task).scaling
                if job.state_output is not None
                else {}
            )
            for name in names:
                s_ref = reference.get(name)
                s_task = exported.get(name)
                if s_ref is None or s_task is None:
                    if job.n_tasks == 1 and s_ref is None and s_task is None:
                        continue
                    raise ValueError(
                        f"linearize job {job.name!r} task {task}: no /scaling for "
                        f"mechanism block {name!r} (reference {s_ref!r}, task "
                        f"{s_task!r}); Sauce writes mechanisms in each task's "
                        "nondimensional units and FrequenSolve needs "
                        "/scaling/<block> in every task's state_output to "
                        "convert multi-frequency mechanism vectors"
                    )
                tables[task - 1][name] = s_ref / s_task
        return tables

    def _fallback_masks(self, space: ControlSpace) -> Dict[str, np.ndarray]:
        bound = self._shared.space
        if not isinstance(bound, BoundControlSpace):
            return {}
        try:
            masks = bound.geometric_support()
        except Exception:  # pragma: no cover - geometry fallback is best effort
            return {}
        return {name: mask for name, mask in masks.items() if name in space.blocks}

    def _adopt_masks(self, masks: Mapping[str, np.ndarray]) -> None:
        if self._masks_adopted:
            return
        self._masks = {
            name: np.array(mask, dtype=bool)
            for name, mask in masks.items()
            if not np.all(mask)
        }
        self._masks_adopted = True
        for name, mask in self._masks.items():
            _warn_unsupported_interior(self._shared.space, name, mask, self.min_support)

    def _linearize_state(
        self,
        state: Optional[ControlState],
        *,
        gradient: bool,
        receiver_diagonal: Optional[Mapping[str, Any]] = None,
        background: bool = False,
    ) -> "Linearization":
        shared = self._shared
        key = self._fingerprint(state)
        cached = shared.linearizations.get(key)

        def has_products(candidate: Any) -> Any:
            if candidate is None:
                return False
            if background and candidate.job.background is None:
                return False
            if receiver_diagonal is not None:
                saved = candidate.job.receiver_diagonal
                if saved is None or any(
                    (
                        any(
                            saved.get(k, {}).get(field) != value
                            for field, value in v.items()
                        )
                        if k == "blocks"
                        else saved.get(k) != v
                    )
                    for k, v in receiver_diagonal.items()
                ):
                    return False
            return True

        if (
            cached is not None
            and has_products(cached)
            and (cached.gradient is not None or not gradient)
        ):
            shared.cache.get(key)
            self._adopt_masks(cached.support_masks)
            if self.space.equivalent(cached.space):
                return cached
            # A view may have inherited a different fixed support mask.
            # Recompute on its effective space below.
        discover = shared.baseline is None
        if discover and not self._is_authored(state):
            # A point away from the authored one needs the complete registry
            # baseline for its ``controls.state``: discover it first with a
            # value-only linearize at the authored point.
            self._discover_registry()
            discover = False
            if state is None:
                state = shared.state
                key = self._fingerprint(state)
                cached = shared.linearizations.get(key)
                if (
                    cached is not None
                    and has_products(cached)
                    and (cached.gradient is not None or not gradient)
                ):
                    shared.cache.get(key)
                    self._adopt_masks(cached.support_masks)
                    if self.space.equivalent(cached.space):
                        return cached
        space = self.space
        self._sync_simulation(state)
        stage, control_state = self._stage_state(key, state)
        job = self._linearize_job(
            space,
            control_state,
            gradient=gradient,
            discover=discover,
            receiver_diagonal=receiver_diagonal,
            background=background,
        )
        self._run_job(job)

        if discover:
            # The job ran without ``controls.state``, i.e. at Sauce's own
            # baseline: adopt it (every task exports the complete baseline;
            # mechanism blocks carry ``/scaling`` so task 1's replays in any
            # task) and key the linearization by the adopted point.
            shared.adopt_baseline(read_state_output(job), read_manifest(job))
            state = shared.authored
            key = self._fingerprint(state)
            space = self.space
        assert shared.manifest is not None
        manifest = shared.manifest
        assert state is not None

        masks = self._read_masks(job, space)
        if masks is None:
            masks = self._fallback_masks(space)
        self._adopt_masks(masks)
        space = self.space

        reports = read_report(job)
        state_fp: Optional[str] = None
        registry_fp: Optional[str] = manifest.fingerprint
        if job.covector is not None and job.covector_file(1).is_file():
            part = ControlVectorFile.read(job.covector_file(1), native=False)
            state_fp = part.state_fingerprint
            registry_fp = part.control_registry_fingerprint or registry_fp
        if state_fp is None:
            state_fp = next(
                (r.state_fingerprint for r in reports if r.state_fingerprint), None
            )
        if state_fp is None or registry_fp is None:
            raise ValueError(
                f"linearize job {job.name!r} reported no state/registry fingerprints"
            )
        entry = LinearizationEntry(
            fingerprint=key,
            job=job,
            directory=stage,
            state_fingerprint=state_fp,
            control_registry_fingerprint=registry_fp,
            extra={"active": list(space.blocks), "frequencies": list(job.f_list)},
        )
        factors = self._task_factors(job, space)
        entry.extra["mechanism_factors"] = factors
        gradient_file: Optional[ControlVectorFile] = None
        if gradient:
            gradient_file = reduce_covectors(job, factors=factors)
        linearization = Linearization(
            self,
            space=space,
            state=state,
            entry=entry,
            manifest=manifest,
            reports=reports,
            gradient_file=gradient_file,
            support_masks=masks,
            task_factors=factors,
        )
        shared.forget(shared.cache.put(entry))
        shared.linearizations[key] = linearization
        return linearization

    def _discover_registry(self) -> None:
        """Learn Sauce's complete registry baseline (``state_output``/``manifest``).

        Runs one value-only linearize of this view at the authored point
        (one job over the view's frequencies; each task exports its baseline
        and manifest under ``<stem>_<task><ext>``) and adopts task 1's
        baseline (:meth:`_Shared.adopt_baseline`).  The linearization is
        cached like any other, so a following value-only linearize at the
        authored point reuses it.
        """

        shared = self._shared
        parent = self if self.patches is None else self.restrict(patches=None)
        parent._linearize_state(shared.authored, gradient=False)
        assert shared.baseline is not None

    def _supports_background_reuse(self) -> bool:
        """Whether the native ordinary-waveform material checkpoint is sufficient."""
        return (
            self.patches is None
            and self.kernel_derivative is None
            and self._reflectivity() is None
            and not any(
                block.kind in {"source", "reflectivity", "interface"}
                for block in self.space.resolved_blocks
            )
            and not any(
                term.comparison.requires_derivatives
                for term in self.misfit.objective_terms(
                    [group.name for group in self._shared.groups]
                )
            )
        )

    def linearize(
        self,
        v: Any = None,
        *,
        gradient: bool = True,
        receiver_diagonal: Optional[Mapping[str, Any]] = None,
        receiver_blocks: Optional[Mapping[str, Any]] = None,
        background: bool = False,
        reference: Any = None,
    ) -> "Linearization":
        """Save (or reuse) the Sauce state at ``v`` and return its linearization.

        Args:
            v: Point on this view's space (``ControlVector`` or array), a full
                ``ControlState``, or ``None`` for the current state.
            gradient: Request the covector.  A cached gradient-carrying
                linearization of the same point is reused either way.
            receiver_diagonal: Request shared receiver probes in the same run.
                ``{}`` uses min(16, source RHS); ``{"probes": 32, "seed": 0}``
                overrides it. Matching cached probe products are reused. A
                preconditioner such as ``Diagonal(probes="receiver",
                probe_count=12)`` supplies its own request, so a later
                workflow using it finds this linearization in the cache.
            receiver_blocks: Retain collocated cross-parameter products from
                those same probes, e.g. ``{"controls": ["ss", "sp", "rho"],
                "probes": 4, "source_samples": 16}``. Also provides the
                diagonal. Selected controls must share a meshed material
                basis and transform. Use either request, not both.
            background: Save native forward DOFs for ordinary material actions
                on the same model, source batches and MPI rank count, in the
                site's ``background_layout``.
            reference: Synthetic-comparison linearization whose array and
                reliability snapshot should be retained. Equivalently call
                ``reference.trial(v, gradient=...)``. Omitting it prepares a
                new local objective, including fresh predicted reliability.

        The first linearize of a problem learns Sauce's complete registry
        baseline from ``state_output``/``manifest``: a linearize at the
        authored point does so in its own job; a non-authored point first runs
        one value-only linearize at the authored point.  Source, reflectivity,
        mesh and registry blocks of :attr:`state` then carry Sauce's baseline
        (with the mechanism ``/scaling``); material and interface blocks keep
        FrequenSolve's authored values.  Asking for :attr:`state`,
        :meth:`vector`, :meth:`state_from` or a point ``v`` on a space with
        Sauce-owned blocks runs that discovery first, so no caller sees (or
        steps from) the provisional placeholders.  A point of a
        material/interface-only space is authored into the working
        simulation; other spaces stage it as ``controls.state``.  Each action
        is one job over the view's frequencies (one task per frequency).
        """

        from ._synthetic_comparison import selected as synthetic_selected

        if callable(getattr(receiver_diagonal, "receiver_probe_request", None)):
            request = receiver_diagonal.receiver_probe_request()  # type: ignore[union-attr]
            if request is None:
                raise ValueError(
                    f"{type(receiver_diagonal).__name__} does not use receiver "
                    "probes; use probes='receiver'"
                )
            receiver_diagonal = request
        if receiver_blocks is not None:
            if receiver_diagonal is not None:
                raise ValueError(
                    "receiver_blocks already includes receiver_diagonal; supply one request"
                )
            from .receiver_blocks import block_probe_request

            receiver_diagonal = block_probe_request(receiver_blocks, self.space)
            if self.patches is not None:
                raise ValueError(
                    "receiver_blocks is not yet supported for patch linearizations"
                )
        if synthetic_selected(self) and receiver_diagonal is None:
            if background:
                raise ValueError(
                    "synthetic comparisons do not support receiver_diagonal or background checkpoints"
                )
            from ._synthetic_comparison import linearize as synthetic_linearize

            return synthetic_linearize(self, v, gradient=gradient, reference=reference)
        if reference is not None:
            raise ValueError("reference is only used by synthetic comparisons")
        if self.patches is not None:
            if background:
                raise ValueError(
                    "Background checkpoints are not supported for patch linearizations"
                )
            from ._patch_problem import linearize_patches

            return linearize_patches(
                self,
                self._linearization_point(v),
                gradient=gradient,
                receiver_diagonal=receiver_diagonal,
            )
        return self._linearize_state(
            self._linearization_point(v),
            gradient=gradient,
            receiver_diagonal=receiver_diagonal,
            background=background,
        )

    def value(self, v: Any = None) -> float:
        """Return the misfit value at ``v``."""

        return self.linearize(v, gradient=False).value

    def gradient(self, v: Any = None) -> ControlVector:
        """Return the raw misfit derivative (real covector) at ``v``."""

        gradient = self.linearize(v, gradient=True).gradient
        assert gradient is not None
        return gradient

    def jacobian(self, v: Any = None) -> Jacobian:
        """Return the Jacobian operator at ``v``."""

        return self.linearize(v, gradient=False).jacobian

    def normal(self, v: Any = None) -> Normal:
        """Return the Gauss-Newton normal operator at ``v``."""

        return self.linearize(v, gradient=False).normal

    # -- forward modelling ----------------------------------------------------

    def forward(self, v: Any = None) -> DataVector:
        """Return the synthetic data at ``v`` over this view's frequencies.

        Sites exposing a ``forward(simulation, state_file, frequencies,
        active=...)`` hook (the test fake) are used directly; otherwise a
        :class:`~frequensolve.simulation.jobs.forward.FrequencyDomainJob` runs
        on :meth:`simulation_at` and its traces are packed.
        """

        if self.patches is not None:
            return self.linearize(v, gradient=False).simulated()
        state = self._state_at(v)
        hook = getattr(self.site, "forward", None)
        if callable(hook):
            data = hook(
                self.simulation,
                ControlStateFile(
                    state.blocks(),
                    scaling=state.scaling,
                    scaling_units=state.scaling_units,
                ),
                list(self._frequencies),
                active=list(self.space.blocks),
            )
            return DataVector(self.data_space.pack(data), self.data_space)
        from frequensolve.simulation.jobs.forward import FrequencyDomainJob

        load = self._shared.incident_load
        job = FrequencyDomainJob(
            self.backend.job_name("forward"),
            self.simulation_at(state),
            list(self._frequencies),
            # Match the point loads used by the imaging linearization.
            point_source="dirac" if load is None else "auto",
            gaussian_amplitude_ratio=(load or {}).get("amplitude_ratio", 0.99),
        )
        result = self.backend.run(job)
        values = DataVector(self.data_space.pack(result.traces()), self.data_space)
        return self._subtract_reference(values)

    def _subtract_reference(self, values: DataVector) -> DataVector:
        reference = self._shared.reference_traces
        if reference is None:
            return values
        from frequensolve.seismic.traces import TraceDataset

        with TraceDataset.from_manifest(reference) as background:
            packed = self.data_space.pack(background)
        return values - DataVector(packed, self.data_space)

    def observed_vector(self) -> DataVector:
        """Return the observed data as a :class:`DataVector`.

        Reads the site's ``observed`` hook (the test fake), a forward job, a
        ``TraceDataset``, a trace store (:class:`TraceStoreRef`, frequency or
        time samples transformed like Sauce) or a packed trace root, at this
        view's frequencies in order.
        """

        if self.patches is not None:
            from ._patch_problem import patch_observed_vector

            return patch_observed_vector(self)
        hook = getattr(self.site, "observed", None)
        space = self.space
        if callable(hook):
            data = hook(
                self.simulation,
                list(space.blocks),
                list(self._frequencies),
                sizes=space.sizes,
            )
            return DataVector(self.data_space.pack(data), self.data_space)
        source = self._shared.observed_source
        if hasattr(source, "trace_path") and hasattr(source, "f_list"):
            from frequensolve.seismic.traces import TraceDataset

            with TraceDataset.from_job(source) as dataset:
                return DataVector(self.data_space.pack(dataset), self.data_space)
        try:
            from frequensolve.seismic.traces import TraceDataset
        except ImportError:  # pragma: no cover - seismic extras present in tests
            TraceDataset = None  # type: ignore[assignment,misc]
        if TraceDataset is not None and isinstance(source, TraceDataset):
            return DataVector(self.data_space.pack(source), self.data_space)
        if isinstance(source, ObservedData) and source._source.manifest is not None:
            with TraceDataset.from_manifest(source._source.manifest) as dataset:
                return DataVector(self.data_space.pack(dataset), self.data_space)
        from ._observed_store import observed_vector_values

        values = observed_vector_values(self.data_space, self._shared.groups)
        return self._subtract_reference(DataVector(values, self.data_space))

    def residual(self, v: Any = None) -> DataVector:
        """Return ``forward(v) - observed``."""

        return self.forward(v) - self.observed_vector()

    def simulation_at(self, v: Any = None) -> Any:
        """Return a simulation copy with the state's coefficients installed.

        Material (profile, lattice) and interface blocks are always installed.
        Every other block of the full space is compared with its authored
        baseline and skipped when unchanged.  Changed source blocks:

        - ``source.<i>.position`` (metres) moves the (inline) physical source
          point, converted to the point's authored coordinate units (its own
          units, else the simulation's default length, ``m`` unless
          ``Project(units=...)`` says otherwise).
        - ``source.<i>.mechanism`` is installed when its coordinate scale is
          known (``/scaling/<block>`` of the state, else the problem's
          reference :attr:`mechanism_scaling`, else Sauce's registry
          baseline): the physical components ``coordinate * scaling`` in
          ``/scaling_units/<block>`` become the inline source's basis --
          ``amplitude`` for scalar/monopole kinds, unit ``direction`` plus
          ``amplitude`` for ``force`` and ``dipole`` kinds, and a
          ``moment_tensor`` mechanism (``xx/zz/xz`` in 2D, embedded in the
          x-z plane; ``xx/yy/zz/yz/xz/xy`` in 3D) for tensor kinds.  Complex
          coordinates must share one phase; the phase is applied like a
          signature.  Without scaling the coordinates are task-dependent and
          :class:`NotImplementedError` is raised.
        - ``source.<i>.signature`` ``q`` multiplies source ``i``'s column of
          the source encoding (``C = E diag(q)``; an identity encoding is made
          explicit first).  ``q`` is frequency independent, so a complex ``q``
          applies a frequency-independent gain ``|q|`` and phase ``arg q`` to
          the source.
        - ``source.<i>.signature_df`` (an additive per-Hz term), reflectivity
          maps and mesh blocks have no representation in the authored
          simulation and raise :class:`NotImplementedError` naming the block.
        """

        state = self._state_at(v)
        simulation = copy.deepcopy(self.simulation)
        full = self._shared.space
        factors: Dict[int, complex] = {}
        for block, sl in zip(full.resolved_blocks, full.full_slices.values()):
            values = np.array(state.values[sl], copy=True)
            if block.kind in {"profile", "grid"}:
                _install_material(
                    simulation, unqualified_block_name(block.name), values
                )
                continue
            if block.kind == "interface":
                _install_interface(
                    simulation, unqualified_block_name(block.name), values
                )
                continue
            baseline = self._authored_block(block.name, sl)
            if baseline is not None and np.array_equal(values, baseline):
                continue
            if block.kind == "source" and block.quantity == "position":
                _install_source_position(simulation, block, values)
                continue
            source_id = int(block.source_id or 0)
            if block.kind == "source" and block.quantity == "signature":
                q = complex(values[0], values[1])
                factors[source_id] = factors.get(source_id, 1.0 + 0.0j) * q
                continue
            if block.kind == "source" and block.quantity == "mechanism":
                scale, units = self._mechanism_scaling(state, block.name)
                if scale is None:
                    raise NotImplementedError(_uninstallable_message(block))
                phase = _install_source_mechanism(
                    simulation, block, values, scale, units
                )
                if phase != 1.0:
                    factors[source_id] = factors.get(source_id, 1.0 + 0.0j) * phase
                continue
            raise NotImplementedError(_uninstallable_message(block))
        for source_id, factor in sorted(factors.items()):
            _scale_source(simulation, source_id, factor)
        return simulation

    def _mechanism_scaling(
        self, state: ControlState, name: str
    ) -> Tuple[Optional[float], Optional[str]]:
        """Return ``(scaling, units)`` of a mechanism block.

        The state's ``/scaling`` wins; a block without one is in reference
        coordinates (``s_ref``), and before a reference is fixed Sauce's
        registry baseline supplies it.
        """

        if name in state.scaling:
            return state.scaling[name], state.scaling_units.get(name)
        reference = self._shared.reference_scaling or {}
        if name in reference:
            return reference[name], self._shared.reference_units.get(name)
        baseline = self._shared.baseline
        if baseline is not None and name in baseline.scaling:
            return baseline.scaling[name], baseline.scaling_units.get(name)
        return None, None

    def _authored_block(self, name: str, sl: slice) -> Optional[np.ndarray]:
        """Return the authored baseline of block ``name`` (Sauce layout), if known.

        The authored state (the bind's baselines) is the reference; before it
        is known (pending mesh sizes) Sauce's discovered registry baseline is.
        """

        authored = self._shared.authored
        if authored is not None:
            return np.asarray(authored.values[sl])
        baseline = self._shared.baseline
        if baseline is not None and name in baseline.names:
            return np.asarray(baseline[name], dtype=np.float64)
        return None

    # -- diagnostics ----------------------------------------------------------

    def dry_run(self, v: Any = None) -> Dict[str, Any]:
        """Describe the linearize job at ``v`` without submitting it.

        Nothing is submitted, not even registry discovery: before the first
        linearize the complete registry baseline is unknown, so a non-authored
        ``v`` is described without ``controls.state`` and
        ``payload["registry_discovery"]`` is ``True`` (a discovery linearize
        at the authored point would run first).
        """

        state = (
            None
            if (v is None and self._shared.state is None)
            else self._state_at(v, discover=False)
        )
        key = self._fingerprint(state)
        _stage, control_state = self._stage_state(key, state)
        job = self._linearize_job(
            self.space,
            control_state,
            gradient=True,
            discover=self._shared.baseline is None,
        )
        payload = self.backend.dry_run(job)
        payload["fingerprint"] = key
        payload["registry_discovery"] = bool(
            self._shared.baseline is None and not self._is_authored(state)
        )
        return payload

    def _reflectivity_rules(
        self, blocks: Sequence[Any], comparisons: set, extension: Any
    ) -> Tuple[List[str], List[str]]:
        """Return ``(errors, warnings)`` of a reflectivity-carrying space.

        ``fwi_operator.reflectivity`` needs full-dimensional first-order
        acoustic or classic elastic DPG and waveform objectives (relaxed
        assembly is an accepted approximation); it rejects ``extension``, coupled physics, Galerkin,
        2.5D, axisymmetry, phase objectives, interface (geometry) controls and
        ``signature_df`` source blocks (spectral observation support).
        """

        errors: List[str] = []
        warnings: List[str] = []
        simulation = self._shared.simulation
        if extension is not None:
            errors.append(
                "reflectivity and extension are mutually exclusive in one problem"
            )
        phase = sorted(comparisons - {"waveform"})
        if phase:
            errors.append(
                f"reflectivity requires waveform comparisons (misfit uses {phase})"
            )
        interface = [b.name for b in blocks if b.kind == "interface"]
        if interface:
            errors.append(
                "reflectivity rejects interface (geometry) controls: "
                + ", ".join(interface)
            )
        spectral = [
            b.name
            for b in blocks
            if b.kind == "source" and b.quantity == "signature_df"
        ]
        if spectral:
            errors.append(
                "reflectivity rejects signature_df source blocks: "
                + ", ".join(spectral)
            )
        physics = str(getattr(simulation, "physics", "") or "")
        if physics not in {"acoustic", "elastic"}:
            errors.append(
                "reflectivity requires acoustic or elastic physics "
                f"(simulation uses {physics!r})"
            )
        if getattr(simulation, "_axisymmetric", False):
            errors.append("reflectivity rejects axisymmetric simulations")
        dimension = getattr(simulation, "dimension", None)
        if dimension not in (2, 3):
            errors.append(
                f"reflectivity requires a 2D or 3D simulation (dimension {dimension!r})"
            )
        if _imported_method(simulation) not in {"", "dpg"}:
            errors.append(
                "Reflectivity requires the default discretization. Remove the override."
            )
        return errors, warnings

    def capabilities(self, *, extension: Any = None) -> Dict[str, Any]:
        """Statically validate the block/misfit/physics combination.

        Returns a mapping with ``errors`` (combinations Sauce rejects) and
        ``warnings`` (documented limitations); ``ok`` is ``not errors``.
        ``extension`` (an :class:`Extension`, when the caller is an extended
        problem) is checked against the reflectivity blocks, which Sauce
        rejects alongside ``fwi_operator.extension``.
        """

        shared = self._shared
        space = self.space
        blocks = list(space.resolved_blocks)
        kinds = {block.kind for block in blocks}
        has_reflectivity = self._reflectivity() is not None
        errors: List[str] = []
        warnings: List[str] = []
        misfit = self.misfit
        smoothing = self.smoothing
        comparisons = {
            term.comparison.kind
            for term in misfit.objective_terms([group.name for group in shared.groups])
        }
        if "wasserstein" in comparisons:
            errors.append(
                "Misfit.wasserstein() compares time traces; use time-domain observed "
                "data (a TransientJob, or time= and source= for recorded traces)"
            )
        if getattr(misfit, "windows", None):
            errors.append(
                "Misfit windows= select time intervals of a transient problem; a "
                "frequency-domain problem uses kernel_derivative windows"
            )
        if self.kernel_derivative is not None:
            kernel = self.kernel_derivative
            phase = {"phase_derivative", "spectral_derivative", "wavenumber"}
            if comparisons & phase:
                # Windowed traveltime: the phase comparison of (S, dS/df), S the windowed series.
                window = kernel.get("window")
                degree = (
                    len(window) - 1
                    if isinstance(window, list)
                    else kernel.get("order", 1)
                )
                if comparisons - phase:
                    errors.append(
                        "a windowed phase kernel needs phase comparisons in every objective term"
                    )
                if kernel.get("axis", "fourier") != "fourier":
                    errors.append("windowed phase comparisons require the fourier axis")
                if isinstance(window, Mapping):
                    errors.append("receiver windows do not support phase comparisons")
                if degree > 3:
                    errors.append(
                        "windowed phase comparisons support window degree three at most"
                    )
                # A total source is mixed into the frozen planes from its derivatives through the hierarchy order.
                signature = getattr(
                    self.simulation.acquisition, "source_signature", None
                )
                exported = 1
                if isinstance(
                    signature, Mapping
                ):  # materialized table of a loaded simulation
                    exported += len(
                        signature.get("higher_frequency_derivative_datasets", ())
                    )
                elif signature is not None:
                    exported = signature.derivative_order
                if (
                    kernel.get("source_derivative", "frozen") == "total"
                    and degree > 0
                    and signature is not None
                    and exported < degree + 1
                ):
                    errors.append(
                        f"a total-source windowed phase of degree {degree} needs "
                        f"SourceSignature(derivative_order={degree + 1})"
                    )
            elif comparisons - {"waveform"}:
                errors.append("kernel_derivative requires waveform comparisons")
            if "source" in kinds or has_reflectivity or extension is not None:
                errors.append(
                    "kernel_derivative requires fixed sources and no extension or reflectivity"
                )
            if _imported_method(self.simulation) not in {"", "dpg"}:
                errors.append(
                    "kernel_derivative requires the default discretization. Remove the override."
                )
        if "source" in kinds and comparisons - {"waveform"}:
            errors.append(
                "source controls require waveform comparisons "
                f"(misfit uses {sorted(comparisons)})"
            )
        if has_reflectivity:
            rejected, limited = self._reflectivity_rules(blocks, comparisons, extension)
            errors.extend(rejected)
            warnings.extend(limited)
        if smoothing is not None:
            if not any(b.name.startswith("model.") for b in blocks):
                errors.append("smoothing requires at least one model.* block")
            if (
                "grid" in kinds
                and smoothing.kind != "none"
                and smoothing.derivative_order != 1
            ):
                warnings.append(
                    "GridParameters (tensor_hat, tensor_bspline) smoothing supports "
                    "derivative_order 1 only; Sauce rejects derivative_order "
                    f"{smoothing.derivative_order}"
                )
        if shared.pending_manifest:
            warnings.append(
                "mesh control sizes are unknown until the first linearize returns "
                "the registry manifest"
            )
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "blocks": list(space.blocks),
            "kinds": sorted(kinds),
            "comparisons": sorted(comparisons),
            "frequencies": self.frequencies,
            "smoothing": None if smoothing is None else smoothing.kind,
        }

    def clear_cache(self) -> None:
        """Forget every linearization and remove owned staging directories."""

        self._shared.forget(self._shared.cache.clear())
        self._shared.linearizations.clear()
        if self._patch_runtime is not None:
            self._patch_runtime.cache.clear()

    def rwi(
        self, *, reflectivity: Any = None, execution: Any = "sdk", **solver: Any
    ) -> Any:
        """Return a shared-frequency acoustic or elastic RWI view with reduced GN curvature.

        RWI is disabled in this version; calling this raises
        ``NotImplementedError``.

        Select inner blocks with ``reflectivity``; other contrasts stay frozen.
        Solver options include ``damping`` (``"auto"``, the default, scales the
        penalty to ``relative_damping`` (1e-3) times the largest eigenvalue of
        the reflectivity normal, frozen per stage; a number is the absolute
        weight ``lambda`` in ``(BᴴB + lambda I) r = Bᴴd``),
        ``relative_tolerance`` (1e-3), ``max_iterations`` (200), ``absolute_tolerance``
        and ``require_convergence``. SDK coordination is the
        default; ``execution="native"`` retains acoustic native grouped fitting, where
        ``cache_mb`` controls incident-field storage. Reduced normal actions
        use SDK coordination in either mode.

        The fit tolerance controls reflectivity stationarity. Wave solves use the
        simulation's ``SolverConfig``. If a reduced-gradient or finite-difference
        comparison depends on small differences between independent wave solves,
        repeat it with double precision and check convergence as the wave
        tolerance decreases.
        """
        from .rwi import RWIProblem

        return RWIProblem(
            self, reflectivity=reflectivity, execution=execution, **solver
        )

    def wri(
        self,
        penalty: Any = 1.0,
        *,
        scale: Any = None,
        curvature: Optional[str] = None,
        formulation: str = "centered",
        data_scale: Any = "auto",
    ) -> Any:
        """Return a wavefield reconstruction inversion (WRI) view of this problem.

        ``penalty`` weights wave-equation violations against the data misfit
        in the reconstructed wavefields; ``1`` makes the two terms equal at
        the starting model (``scale`` is that calibration). The view's
        objective, gradient and ``lin.normal`` replace FWI's, and it runs in
        ``im.FWI``/``im.Stage`` (``Stage(penalty=...)`` changes it per stage).
        See :class:`~frequensolve.imaging.wri.WRIProblem`.
        """
        from .wri import WRIProblem

        return WRIProblem(
            self,
            penalty,
            curvature=curvature,
            formulation=formulation,
            data_scale=data_scale,
            scale=scale,
        )

    def extend(self, extension: Any) -> Any:
        """Return an :class:`~frequensolve.imaging.extension.ExtendedProblem`.

        The extended problem shares this view's state, cache, backend and
        simulation and exposes Sauce's auxiliary model extension (FWIME)
        actions; see :mod:`frequensolve.imaging.extension`.
        """

        from frequensolve.imaging.extension import ExtendedProblem

        return ExtendedProblem(self, extension)

    def awi(
        self,
        config: Any,
        *,
        trace_weights: Any = None,
        synthetic_array: Any = None,
        coordinates: Any = None,
    ) -> Any:
        """Fit finite-duration matching filters through the receiver-band workflow."""
        from .awi import AWIProblem

        return AWIProblem(
            self,
            config,
            trace_weights=trace_weights,
            synthetic_array=synthetic_array,
            coordinates=coordinates,
        )

    def hv(self, config: Any) -> Any:
        """Use native HV receiver geometry with material gradients or reduced GN."""
        from .hv import HVProblem

        return HVProblem(self, config)

    def focus(self, focusing: Any) -> Any:
        """Return a :class:`~frequensolve.imaging.focusing.FocusingProblem`.

        The view's objective becomes the frequency-coherent time-reversal
        focus of :class:`~frequensolve.imaging.focusing.Focusing`; it shares
        this view's state, cache and simulation.
        """

        from frequensolve.imaging.focusing import FocusingProblem

        return FocusingProblem(self, focusing)

    def check(
        self,
        v: Any = None,
        *,
        seed: int = 0,
        steps: Sequence[float] = (1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3),
        tolerance: Optional[float] = None,
        taylor: bool = True,
    ) -> Dict[str, Any]:
        """Run adjoint, normal-consistency and Taylor tests at ``v``.

        Returns a mapping with ``adjoint`` (``<J dv, r>_Re`` versus
        ``<dv, J^H r>``), ``normal`` (``H dv`` versus ``J^H W J dv``), optionally
        ``taylor`` (:func:`~frequensolve.inversion.validation.gradient_taylor_test`
        on ``value``/``gradient``), and ``passed``. ``tolerance`` (relative, for
        the adjoint and normal tests) defaults to
        :func:`~frequensolve.imaging.operators.adjoint_test_tolerance` of the
        simulation's solver.
        """

        if tolerance is None:
            tolerance = adjoint_test_tolerance(self.simulation)
        lin = self.linearize(v, gradient=taylor)
        J = lin.jacobian
        dv = lin.space.random(seed)
        r = lin.data_space.random(seed + 1)
        adjoint = real_adjoint_test(
            lambda p: np.asarray(J @ p),
            lambda y: np.asarray(J.H @ y),
            dv.values,
            r.values,
            relative_tolerance=tolerance,
        )
        h_dv = np.asarray(lin.normal @ dv)
        jhj_dv = np.asarray(J.H @ lin.weight_data(J @ dv))
        scale = max(float(np.linalg.norm(jhj_dv)), float(np.finfo(np.float64).tiny))
        normal_error = float(np.linalg.norm(h_dv - jhj_dv) / scale)
        normal = {"relative_error": normal_error, "passed": normal_error <= tolerance}
        report: Dict[str, Any] = {
            "fingerprint": lin.fingerprint,
            "adjoint": adjoint,
            "normal": normal,
        }
        passed = bool(adjoint["passed"] and normal["passed"])
        if taylor:
            base = lin.state
            space = lin.space

            def objective(m: np.ndarray) -> float:
                state = self._state_at(ControlVector(m, space), base=base)
                return self._linearize_state(state, gradient=False).value

            def gradient(m: np.ndarray) -> np.ndarray:
                state = self._state_at(ControlVector(m, space), base=base)
                result = self._linearize_state(state, gradient=True).gradient
                assert result is not None
                return result.values

            report["taylor"] = gradient_taylor_test(
                objective, gradient, lin.point.values, dv.values, steps=steps
            )
            passed = passed and bool(report["taylor"]["passed"])
        report["passed"] = passed
        return report


_FIXED_LAYOUT_KINDS = {"interface", "source", "reflectivity", "mesh", "registry"}


def _control_layout(controls: Any, old_full: ControlSpace) -> ControlSpace:
    """Apply partial replacements with the same block rules for one or many surveys."""
    if isinstance(controls, Mapping) and not isinstance(controls, ControlSpace):
        unknown = [key for key in controls if key not in old_full.keys]
        if unknown:
            raise KeyError(
                f"with_controls names unknown block keys {unknown}; the "
                f"problem has {list(old_full.keys)}"
            )
        specs = old_full.specs
        space = ControlSpace(
            **{key: controls.get(key, spec) for key, spec in specs.items()}
        )
    elif isinstance(controls, ControlSpace):
        space = controls
    else:
        space = ControlSpace(controls)
    return space


def _rebind_surveys(shared: _Shared, space: ControlSpace, state: ControlState) -> Any:
    """Transfer accepted controls once in the common physical basis."""
    layout = fingerprint(specs={key: repr(spec) for key, spec in space.specs.items()})
    problem = ImagingProblem.from_forward(
        shared.forward,
        controls=space,
        name=f"{shared.name}__{layout.split(':')[-1][:10]}",
        site=shared._site,
        workdir=shared.workdir,
        submit_options=shared.submit_options,
        cache_capacity=shared.cache.capacity,
        **shared.survey_inputs,
    )
    target = getattr(problem, "_binding", None) or problem._shared
    if state.space.without_support().equivalent(problem.full_space.without_support()):
        problem.state = state
    else:
        problem.state = _transfer_state(state, shared.space, target)
    return problem


def _transfer_state(
    state: ControlState,
    old: ControlSpace,
    shared: "_Shared",
    mesh_transfer: Optional[ControlVectorFile] = None,
) -> ControlState:
    """Transfer a full state on ``old`` to ``shared.space`` block by block."""

    source_space = old.without_support()
    if not state.space.without_support().equivalent(source_space):
        raise ValueError(
            "with_controls state covers neither the current nor the new layout"
        )
    target_space = shared.space.without_support()
    authored = shared.authored
    by_key = {(b.key, b.address): b for b in source_space.resolved_blocks}
    by_name = {b.name: b for b in source_space.resolved_blocks}
    values = np.zeros(target_space.full_size, dtype=np.float64)
    transfers: List[str] = []
    for target, sl in zip(
        target_space.resolved_blocks, target_space.full_slices.values()
    ):
        # Qualified names first: the blocks of one ``SourceParameters`` share
        # their key and address (``src.mechanism`` of every source).
        source = by_name.get(target.name) or by_key.get((target.key, target.address))
        if source is None:
            if authored is None:
                raise ValueError(
                    f"block {target.name!r} is new and has no authored baseline"
                )
            values[sl] = authored.values[sl]
            continue
        old_values = state.values[source_space.full_slices[source.name]]
        same = (
            source.size == target.size
            and source.complex == target.complex
            and source.kind == target.kind
            and _same_layout(source, target)
        )
        if same:
            values[sl] = old_values
            continue
        if target.kind == source.kind == "mesh" and mesh_transfer is not None:
            name = unqualified_block_name(target.name)
            if mesh_transfer.control_spaces.get(name) != target.basis_identity:
                raise ValueError(f"transferred mesh basis differs for {target.name}")
            mesh_values = np.asarray(mesh_transfer.blocks[name], dtype=float)
            if mesh_values.size != target.size or not np.all(np.isfinite(mesh_values)):
                raise ValueError(f"invalid transferred coefficients for {target.name}")
            values[sl] = np.clip(mesh_values, target.lower, target.upper)
            continue
        if target.kind in _FIXED_LAYOUT_KINDS or source.kind in _FIXED_LAYOUT_KINDS:
            raise ValueError(
                f"with_controls cannot change the layout of {target.kind} block "
                f"{target.name!r} ({source.size} -> {target.size} DOFs); only "
                "material profile and lattice blocks change resolution"
            )
        transfers.append(target.name)
    if transfers:
        # ``transfer_to`` projects every material block of a two-space pair;
        # restrict both to the blocks that actually change.
        mine = source_space.restrict(
            [
                (by_name.get(b.name) or by_key[(b.key, b.address)]).name
                for b in target_space.resolved_blocks
                if b.name in transfers
            ]
        )
        theirs = target_space.restrict(transfers)
        moved = mine.transfer_to(theirs, state.vector(mine))
        full = theirs.to_sauce_vector(moved)
        for name, sl in theirs.full_slices.items():
            values[target_space.full_slices[name]] = full[sl]
    return ControlState(
        target_space, values, scaling=state.scaling, scaling_units=state.scaling_units
    )


def _same_layout(a: ResolvedBlock, b: ResolvedBlock) -> bool:
    return _same_basis(a, b)


def _install_material(simulation: Any, block_id: str, values: np.ndarray) -> None:
    """Author block coefficients (in the block's units) in the model.

    A bare controlled property's block is in its registered units, while the
    model reads its bare coefficients in the default units
    (:func:`~frequensolve.imaging.controls._model_coefficient_factor`).
    """

    from frequensolve.model.parameterization import ParameterizedProperty

    for subdomain in simulation.model.subdomains:
        for collection in (subdomain.properties, getattr(subdomain, "fields", {})):
            for name, prop in collection.items():
                if isinstance(prop, ParameterizedProperty) and prop.id == block_id:
                    factor = _model_coefficient_factor(
                        name,
                        prop.reference,
                        prop.transform,
                        simulation_unit_defaults(simulation),
                    )
                    collection[name] = prop.with_coefficients(values * factor)
                    return
    raise KeyError(f"no parameterized property carries block id {block_id!r}")


def _install_interface(simulation: Any, block_id: str, values: np.ndarray) -> None:
    surfaces = simulation.model.implicit_surfaces
    for index, surface in enumerate(list(surfaces)):
        control = getattr(surface, "control", None)
        if control is not None and getattr(control, "id", None) == block_id:
            surfaces[index] = surface.with_coefficients(values)
            return
    raise KeyError(f"no implicit surface carries control id {block_id!r}")


def _install_source_position(
    simulation: Any, block: ResolvedBlock, values: np.ndarray
) -> None:
    """Move physical source ``block.source_id`` to ``values`` (metres).

    Sauce's position coordinates are metres; the inline point is authored in
    its own coordinate units (see :func:`source_metres_per_unit`), so the
    values are converted before they replace the point's leading coordinates.
    """

    geometry = getattr(simulation.acquisition, "source_geometry", None)
    source_id = int(block.source_id or 0)
    if geometry is None or geometry.geometry_type != "Inline":
        kind = "none" if geometry is None else geometry.geometry_type
        raise NotImplementedError(
            f"source block {block.name!r} differs from its authored baseline, but "
            f"the acquisition's source geometry is {kind}; only inline source "
            "points can be moved by simulation_at"
        )
    try:
        factors = source_metres_per_unit(simulation)
        if factors is None or not 0 < source_id <= factors.size:
            raise IndexError("source point index is out of range")
        geometry.set_point_coordinates(
            source_id - 1, np.asarray(values, dtype=np.float64) / factors[source_id - 1]
        )
    except (IndexError, ValueError) as exc:
        raise NotImplementedError(
            f"source block {block.name!r}: cannot move physical source "
            f"{source_id}: {exc}"
        ) from exc


# Relative imaginary residual left after projecting a recovered mechanism onto
# one common phase. Single-precision solves and their adjoint gradients carry
# relative errors around 1e-5..1e-4, so a recovered mechanism is "one phase"
# well inside 1e-3; a larger residual is a genuinely complex mechanism.
_MECHANISM_PHASE_TOLERANCE = 1.0e-3


def _warn_unsupported_interior(
    space: Any, name: str, mask: np.ndarray, min_support: Optional[float]
) -> None:
    """Warn when Sauce froze lattice coefficients between supported ones.

    Such a coefficient's basis function holds (almost) no solver quadrature
    points: the control lattice is finer than the quadrature of the adapted
    mesh. The suggested spacing spans the longest frozen run.
    """

    import warnings

    from frequensolve.imaging.controls import interior_frozen_coefficients

    try:
        block = space.block(name)
    except (KeyError, ValueError):
        return
    # Tensor grids: a profile's basis integrates over the whole lateral extent.
    if block.kind != "grid" or block.complex or not block.dims or block.coords is None:
        return
    count, runs = interior_frozen_coefficients(block.shape, mask)
    if count == 0:
        return
    spacing = [
        (
            float(np.max(np.diff(np.asarray(block.coords[dim], dtype=float))))
            if len(block.coords[dim]) > 1
            else 0.0
        )
        for dim in block.dims
    ]
    suggested = ", ".join(
        f"{dim} >= {step * (run + 1):g}"
        for dim, step, run in zip(block.dims, spacing, runs)
        if run
    )
    units = f" {block.units}" if block.units else ""
    threshold = "" if min_support is None else f" (min_support={min_support:g})"
    warnings.warn(
        f"{count} of {mask.size} coefficients of control block {name!r} are "
        f"frozen between supported ones{threshold}. Unless they lie in another "
        "material, their basis functions hold too few solver quadrature "
        "points: the control spacing "
        f"({', '.join(f'{d} {h:g}' for d, h in zip(block.dims, spacing))}{units}) "
        "is finer than the adapted mesh's quadrature, and a spacing of about "
        f"{suggested}{units} avoids it. to_grid interpolates across them.",
        RuntimeWarning,
        stacklevel=4,
    )


def _inline_point(simulation: Any, block: ResolvedBlock) -> Tuple[Any, Any, int]:
    """Return ``(geometry, point, index)`` of an inline physical source."""

    geometry = getattr(simulation.acquisition, "source_geometry", None)
    if geometry is None or geometry.geometry_type != "Inline":
        kind = "none" if geometry is None else geometry.geometry_type
        raise NotImplementedError(
            f"source block {block.name!r} differs from its authored baseline, but "
            f"the acquisition's source geometry is {kind}; only inline sources "
            "can carry a per-source mechanism"
        )
    index = int(block.source_id or 0) - 1
    count = int(geometry.point_count or 0)
    if index < 0 or index >= count:
        raise NotImplementedError(
            f"source block {block.name!r}: the geometry has {count} sources"
        )
    return geometry, geometry.sources[index], index


def _real_components(values: np.ndarray, name: str) -> Tuple[np.ndarray, complex]:
    """Split complex coordinates ``c`` into real ``r`` and a phase with ``c ~ r * phase``.

    Real coordinates (to the relative tolerance ``_MECHANISM_PHASE_TOLERANCE``)
    keep phase 1 and their signs. Otherwise the phase is the least-squares common
    phase ``exp(i arg(sum c^2) / 2)`` (``Re(phase) >= 0``). The imaginary residual
    ``|Im(c / phase)| / |c|`` left by the projection must be within the tolerance:
    components with different phases have no real representation.
    """

    coords = np.asarray(values[0::2], dtype=np.float64) + 1j * np.asarray(
        values[1::2], dtype=np.float64
    )
    norm = float(np.linalg.norm(coords))
    if norm == 0.0:
        return np.zeros(coords.size), 1.0 + 0.0j

    def residual(phase: complex) -> float:
        return float(np.linalg.norm((coords / phase).imag)) / norm

    phase = 1.0 + 0.0j
    if residual(phase) > _MECHANISM_PHASE_TOLERANCE:
        phase = complex(np.exp(0.5j * np.angle(np.sum(coords * coords))))
        if phase.real < 0.0 or (phase.real == 0.0 and phase.imag < 0.0):
            phase = -phase
        left = residual(phase)
        if left > _MECHANISM_PHASE_TOLERANCE:
            raise NotImplementedError(
                f"source block {name!r} has complex mechanism components with "
                f"different phases (relative residual {left:.2e} after projecting "
                f"onto one phase, above {_MECHANISM_PHASE_TOLERANCE:g}); only a "
                "real mechanism times one common phase can be authored (the "
                "phase is installed like a signature)"
            )
    return np.asarray((coords / phase).real, dtype=np.float64), phase


def _install_source_mechanism(
    simulation: Any,
    block: ResolvedBlock,
    values: np.ndarray,
    scale: float,
    units: Optional[str],
) -> complex:
    """Author ``coordinate * scale`` as source ``block.source_id``'s basis.

    Returns the common phase of the complex coordinates; the caller applies
    it to the source encoding like a signature.
    """

    geometry, point, _index = _inline_point(simulation, block)
    kind = _canonical_source_kind(str(point.kind or geometry.kind).strip().lower())
    dimension = int(simulation.dimension)
    real, phase = _real_components(values, block.name)
    physical = real * float(scale)
    if kind in {
        "scalar",
        "monopole",
        "volume_injection",
        "pressure_monopole",
        "isotropic_moment",
    }:
        if physical.size != 1:
            raise ValueError(f"{block.name!r} must have one component for {kind}")
        default_units = {
            "volume_injection": "m^3/s",
            "pressure_monopole": "m^3/s^2",
        }.get(kind, "N*m")
        if kind == "scalar" and str(simulation.physics).lower() in {
            "acoustic",
            "acoustic_axisym",
            "coupled",
            "coupled_axisym",
            "coupled2",
            "coupled_aep",
        }:
            default_units = "m^3/s^2"
        point.amplitude = {"value": float(physical[0]), "units": units or default_units}
        return phase
    if kind in {"force", "dipole"}:
        if physical.size != dimension:
            raise ValueError(
                f"{block.name!r} must have {dimension} components for {kind}"
            )
        strength = float(np.linalg.norm(physical))
        default_units = "N" if kind == "force" else "N*m"
        if strength > 0.0:
            point.direction = (physical / strength).tolist()
        point.amplitude = {"value": strength, "units": units or default_units}
        return phase
    if kind == "tensor":
        tensor = np.zeros((3, 3), dtype=np.float64)
        if dimension == 2 and physical.size == 3:
            xx, zz, xz = physical
            tensor[0, 0], tensor[2, 2] = xx, zz
            tensor[0, 2] = tensor[2, 0] = xz
        elif dimension == 3 and physical.size == 6:
            xx, yy, zz, yz, xz, xy = physical
            tensor[0, 0], tensor[1, 1], tensor[2, 2] = xx, yy, zz
            tensor[1, 2] = tensor[2, 1] = yz
            tensor[0, 2] = tensor[2, 0] = xz
            tensor[0, 1] = tensor[1, 0] = xy
        else:
            raise ValueError(
                f"{block.name!r} has {physical.size} components; a {dimension}-D "
                "tensor source needs " + ("3" if dimension == 2 else "6")
            )
        point.mechanism = {
            "type": "moment_tensor",
            "tensor": tensor.tolist(),
            "units": units or "N*m",
        }
        # The raw tensor entries are the physical moment components; a
        # separate strength would renormalize them.
        point.amplitude = None
        point.extra.pop("moment_magnitude", None)
        return phase
    raise NotImplementedError(
        f"source block {block.name!r}: cannot author a mechanism for {kind!r} sources"
    )


def _scale_source(simulation: Any, source_id: int, factor: complex) -> None:
    """Multiply physical source ``source_id`` by ``factor`` through the encoding.

    ``C = E diag(q)``: the source's column of the source encoding is scaled.
    Without an encoding (identity, one field per source named after it) the
    identity is made explicit as a dense encoding first.
    """

    if factor == 1.0:
        return
    from frequensolve.seismic.sources import SourceEncoding

    acquisition = simulation.acquisition
    geometry = getattr(acquisition, "source_geometry", None)
    if geometry is None:
        raise NotImplementedError("the acquisition has no physical sources to scale")
    index = int(source_id) - 1
    names = acquisition.source_point_names()
    encoding = acquisition.source_encoding
    if encoding is None:
        count = acquisition.known_source_point_count()
        if count is None or len(names) != int(count):
            raise NotImplementedError(
                f"cannot make the identity encoding of source {source_id} explicit: "
                "the physical source catalog is not known locally"
            )
        encoding = SourceEncoding.dense(
            np.eye(int(count), dtype=np.complex128), names=names
        )
    try:
        scaled = encoding.scaled_source(
            index,
            factor,
            source_name=names[index] if 0 <= index < len(names) else None,
        )
    except (ValueError, IndexError) as exc:
        raise NotImplementedError(
            f"cannot apply the signature of source {source_id}: {exc}"
        ) from exc
    acquisition.source_encoding = scaled


def _uninstallable_message(block: ResolvedBlock) -> str:
    """Return why a changed non-material block cannot be authored."""

    if block.kind == "source" and block.quantity == "mechanism":
        return (
            f"source block {block.name!r} differs from its authored baseline, but "
            "no /scaling is known for it: Sauce's mechanism coordinates are in "
            "the writing task's nondimensional units, and only a state export "
            "with /scaling/<block> (Sauce >= imaging-api/multitask-operators) "
            "converts them to physical source strengths"
        )
    if block.kind == "source":
        return (
            f"source block {block.name!r} differs from its authored baseline; "
            f"the {block.quantity} coefficients have no representation on the "
            "authored sources (signature_df is an additive per-Hz term and "
            "installing it requires rematerializing the authored spectral response), so "
            "simulation_at cannot install them"
        )
    if block.kind == "mesh":
        return (
            f"mesh block {block.name!r} differs from its authored baseline; "
            "installing mesh control coefficients requires a control checkpoint"
        )
    if block.kind == "reflectivity":
        return (
            f"reflectivity block {block.name!r} differs from its authored "
            "baseline; reflectivity maps have no representation in the authored "
            "simulation"
        )
    return (
        f"{block.kind} block {block.name!r} differs from its authored baseline "
        "and cannot be installed in the simulation"
    )


# ---------------------------------------------------------------------------
# linearization
# ---------------------------------------------------------------------------


class _ControlFieldView:
    """Shared control field conversion for transient and frequency solves."""

    def field(
        self: Any,
        vector: Any = None,
        *,
        input_role: Any = "dual",
        local_solver: Any = None,
    ) -> Any:
        """View a mesh-control gradient as a field using Sauce's lumped mass.

        Defaults to this linearization's gradient. Use input_role='primal' for
        model coefficients or already-preconditioned updates; these are sampled
        without mass scaling. The original optimizer vector is never changed.
        """
        from ._field_export import NativeControlField

        vector = self.gradient if vector is None else vector
        if vector is None:
            raise ValueError("This linearization has no gradient to export")
        if input_role not in {"dual", "primal"}:
            raise ValueError("input_role must be dual or primal")
        if not isinstance(vector, ControlVector):
            vector = ControlVector(vector, self.space)
        if not vector.space.equivalent(self.space):
            raise ValueError("Field and linearization control spaces differ")
        return NativeControlField(
            self, vector, input_role=input_role, local_solver=local_solver
        )


class Linearization(_ControlFieldView):
    """One saved ``fwi_operator`` state (one task per frequency).

    Attributes:
        problem: The view that produced it.
        space: Control space with the support mask applied.
        point: The linearization point on ``space``.
        state: The full baseline the state was saved at.
        frequencies: Frequencies of the saved tasks.
        fingerprint: Cache key.
        state_fingerprint: Sauce state fingerprint every operator input carries.
        registry_fingerprint: Sauce control registry fingerprint.
        entry: Cache bookkeeping (paths of the saved state).
        job: The ``linearize`` job.
        manifest: The ``fs-control-registry-1`` manifest.
        reports: Per-task objective reports.
        frequency_weights: One objective weight per task (unit by default).
        value: Total misfit value (weighted sum over tasks).
        report: ``term id -> weighted value`` summed over tasks.
        gradient: Raw objective derivative on ``space``, or ``None`` for a
            value-only linearization.
    """

    def illumination(self, config: Any) -> Any:
        """Calibrate reference illumination with this frozen normal operator."""
        from .illumination import ReferenceIllumination

        if not isinstance(config, ReferenceIllumination):
            raise TypeError("illumination needs a ReferenceIllumination configuration")
        return config.bind(self)

    def __init__(
        self,
        problem: ImagingProblem,
        *,
        space: ControlSpace,
        state: ControlState,
        entry: LinearizationEntry,
        manifest: ControlRegistryManifest,
        reports: Sequence[ObjectiveReport],
        gradient_file: Optional[ControlVectorFile],
        support_masks: Mapping[str, np.ndarray],
        task_factors: Optional[Sequence[Mapping[str, float]]] = None,
    ) -> None:
        self.problem = problem
        self.space = space
        self.state = state
        self.point = state.vector(space)
        self.entry = entry
        self._job: FWIOperatorJob = entry.job
        self.frequencies: List[Any] = list(self.job.f_list)
        self.fingerprint = entry.fingerprint
        assert entry.state_fingerprint is not None
        assert entry.control_registry_fingerprint is not None
        self.state_fingerprint: str = entry.state_fingerprint
        self.registry_fingerprint: str = entry.control_registry_fingerprint
        self.manifest = manifest
        self.reports: List[ObjectiveReport] = list(reports)
        # Sauce fingerprints every frequency task's saved objective state on
        # its own (per-frequency mesh adaptation makes them differ) and checks
        # each task's objective-vector input against its own fingerprint, so
        # operator inputs are written per task.
        self.task_fingerprints: List[Tuple[str, str]] = self._task_fingerprints()
        self.control_identity: Optional[str] = self._control_identity()
        self.frequency_weights: np.ndarray = frequency_weights(
            self.job, problem.weights
        )
        self.value: float = total_value(self.reports, self.frequency_weights.tolist())
        merged: Dict[str, float] = {}
        for weight, report in zip(self.frequency_weights, self.reports):
            for term, weighted in report.weighted_values.items():
                merged[term] = merged.get(term, 0.0) + float(weight) * weighted
        self.report: Dict[str, float] = merged
        self.gradient: Optional[ControlVector] = (
            None
            if gradient_file is None
            else _vector_from_file(gradient_file, space)._as_gradient()
        )
        if self.gradient is not None:
            self.gradient._field_factory = self.field
        self.support_masks: Dict[str, np.ndarray] = {
            name: np.array(mask, dtype=bool) for name, mask in support_masks.items()
        }
        # ``s_ref / s_task`` per task and active mechanism block: directions
        # enter task ``t`` as ``y * s_ref / s_t`` and its covector parts leave
        # as ``g_t * s_ref / s_t`` (empty tables: no conversion).
        self.task_factors: List[Dict[str, float]] = [
            {name: float(value) for name, value in dict(table).items()}
            for table in (task_factors or [{} for _ in self.frequencies])
        ]
        if len(self.task_factors) != len(self.frequencies):
            raise ValueError("task_factors needs one table per frequency task")
        self._objective_states: Optional[List[ObjectiveState]] = None
        self._data_space: Optional[DataSpace] = None
        self._jacobian: Optional[Jacobian] = None
        self._normal: Optional[Normal] = None
        self._ops: Dict[Tuple[str, str], Any] = {}
        self._reuse_background = True
        self._counter = itertools.count(1)

    def __repr__(self) -> str:
        return (
            f"Linearization(value={self.value:.6g}, blocks={list(self.space.blocks)}, "
            f"frequencies={self.frequencies}, gradient={self.gradient is not None})"
        )

    # -- descriptors ----------------------------------------------------------

    @property
    def job(self) -> FWIOperatorJob:
        """Native job backing this single-context linearization."""
        return self._job

    @property
    def regularization_job(self) -> FWIOperatorJob:
        """Full physical model context for one global regularization term."""
        return self.job

    @property
    def jobs(self) -> tuple[FWIOperatorJob, ...]:
        """Native child jobs in execution order."""
        return (self.job,)

    @property
    def receiver_diagonal(self) -> ControlVector:
        """Sum control-basis GN diagonals with the objective's frequency weights."""
        diagonal = self.space.zeros()
        for task, weight in enumerate(self.frequency_weights, 1):
            part = ControlVectorFile.read(self.job.diagonal_file(task), native=True)
            diagonal = diagonal + float(weight) * _vector_from_file(part, self.space)
        return diagonal

    @property
    def receiver_blocks(self) -> Any:
        """Frequency-weighted native-unit local curvature from shared receiver probes."""
        from .receiver_blocks import ReceiverBlocks

        return ReceiverBlocks.from_linearization(self)

    @property
    def support(self) -> SupportMask:
        """Return the per-DOF support mask of ``space``."""

        return self.space.support

    @property
    def objective_states(self) -> List[ObjectiveState]:
        if self._objective_states is None:
            self._objective_states = [
                ObjectiveState(self.job.state_file(task))
                for task in range(1, len(self.frequencies) + 1)
            ]
        return self._objective_states

    def objective_residual(self) -> DataVector:
        """Return the frozen, weighted comparison residual used by the Jacobian."""
        return objective_residual(self.data_space, self.objective_states)

    @property
    def residual_sign(self) -> float:
        """Return ``s`` with ``objective_residual = s W (observed - simulated)``.

        Sauce's ``fs-objective-linearization-3`` residual is observed minus
        simulated (``s = +1``); :attr:`jacobian` is that residual's derivative.
        """

        return residual_sign(self.objective_states)

    def simulated(self) -> DataVector:
        """Return the modeled receiver values in the rows of :attr:`data_space`."""

        return objective_simulated(self.data_space, self.objective_states)

    def observed(self) -> DataVector:
        """Return the observed values of the objective rows.

        Recovered as ``simulated + s * residual``, which is exact for
        unit-weight waveform terms (explicit unit scale, ``sum`` reduction, no
        preprocessing or projection); other misfits weight the residual.
        """

        residual = self.objective_residual().values
        return DataVector(
            self.simulated().values + self.residual_sign * residual, self.data_space
        )

    @property
    def data_space(self) -> DataSpace:
        if self._data_space is None:
            self._data_space = objective_space(
                self.problem.simulation, self.frequencies, self.objective_states
            )
        return self._data_space

    def _with_covector(self) -> "Linearization":
        """Return a linearization of this point that carries covector parts.

        Sauce checks every direction against its task's control registry
        fingerprint, and only the covector parts of a ``linearize`` reveal
        the per-task fingerprints (mesh adaptation makes them differ per
        frequency), so operators hang off a gradient-carrying linearization.
        """

        if self.gradient is not None:
            return self
        return self.problem._linearize_state(self.state, gradient=True)

    @property
    def jacobian(self) -> Jacobian:
        if self._jacobian is None:
            self._jacobian = Jacobian(self._with_covector())
        return self._jacobian

    @property
    def normal(self) -> Normal:
        if self._normal is None:
            self._normal = Normal(self._with_covector())
        return self._normal

    # -- operator actions -----------------------------------------------------

    def _control_vector(self, dv: Any) -> ControlVector:
        if isinstance(dv, ControlVector):
            if dv.space is not self.space and not dv.space.equivalent(self.space):
                raise ValueError("direction belongs to a different control space")
            return dv
        return ControlVector(dv, self.space)

    def _data_vector(self, r: Any) -> DataVector:
        if isinstance(r, DataVector):
            if r.space != self.data_space:
                raise ValueError("objective vector belongs to a different data space")
            return r
        return DataVector(np.asarray(r, dtype=self.data_space.dtype), self.data_space)

    def _ops_dir(self) -> Path:
        assert self.entry.directory is not None
        path = Path(self.entry.directory) / "ops" / f"{next(self._counter):04d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _task_fingerprints(self) -> List[Tuple[str, str]]:
        """Return ``(state, registry)`` Sauce fingerprints of every saved task."""

        job = self.job
        pairs: List[Tuple[str, str]] = []
        for task, report in enumerate(self.reports, start=1):
            state_fp: Optional[str] = None
            registry_fp: Optional[str] = None
            if job.covector is not None and job.covector_file(task).is_file():
                part = ControlVectorFile.read(job.covector_file(task), native=False)
                state_fp = part.state_fingerprint
                registry_fp = part.control_registry_fingerprint
            if registry_fp is None and job.manifest is not None:
                registry_fp = read_manifest(job, task=task).fingerprint
            if state_fp is None:
                state_fp = report.state_fingerprint
            pairs.append(
                (
                    state_fp or self.state_fingerprint,
                    registry_fp or self.registry_fingerprint,
                )
            )
        return pairs

    def _control_identity(self) -> Optional[str]:
        """Return the control identity every task's linearization covector carries, if any.

        Sauce writes one frequency-independent ``/control_identity`` (control
        space and linearization inputs) on every covector; a solver without it,
        or tasks that disagree, keep per-task direction copies.
        """

        job = self.job
        if job.covector is None:
            return None
        identities = set()
        for task in range(1, len(self.reports) + 1):
            path = job.covector_file(task)
            if not path.is_file():
                return None
            identities.add(ControlVectorFile.read(path, native=False).control_identity)
        if len(identities) != 1 or None in identities:
            return None
        return identities.pop()

    @property
    def _uses_direction_sets(self) -> bool:
        """Whether jobs send one direction set: the solver reported a control identity."""

        return self.control_identity is not None

    def _direction_set(
        self,
        directions: Sequence[ControlVector],
        directory: Path,
        name: str = "directions.h5",
    ) -> Path:
        """Write every direction once, as a row of one file every task reads; return it.

        Sauce checks the set against :attr:`control_identity` and rescales
        mechanism rows into each task's coordinates from ``/scaling`` (the
        reference strength of one stored coordinate, ``y * s_ref / s_task``).
        """

        assert self.control_identity is not None
        reference = self.problem._shared.reference_scaling or {}
        scaling = {
            block: reference[block]
            for block in _mechanism_blocks(self.space)
            if block in reference
        }
        return ControlVectorSetFile.from_vectors(
            [dv.to_file() for dv in directions],
            control_identity=self.control_identity,
            scaling=scaling,
        ).write(directory / name)

    def _direction_stem(
        self, dv: ControlVector, directory: Path, name: str = "direction.h5"
    ) -> Path:
        """Write ``dv`` once per task under its fingerprints; return the job input.

        Sauce resolves a direction input of a multi-task job to the
        task-suffixed sibling ``<stem>_<task><ext>``, so task ``t`` reads its
        own copy (each carries that task's state/registry fingerprints).
        """

        stem = directory / name
        for task, path in task_inputs(stem, len(self.frequencies)):
            state_fp, registry_fp = self.task_fingerprints[task - 1]
            file = dv.to_file(
                state_fingerprint=state_fp, registry_fingerprint=registry_fp
            )
            # Mechanism directions are read in the executing task's
            # coordinates: y * s_ref / s_task.
            for name, factor in self.task_factors[task - 1].items():
                if factor != 1.0 and name in file.blocks:
                    file.blocks[name] = file.blocks[name] * factor
            file.write(path)
        return stem

    def _objective_vector_stem(self, dual: DataVector, directory: Path) -> Path:
        """Write each task's rows of ``dual`` under its fingerprint; return the input."""

        stem = directory / "dual.json"
        for task, path in task_inputs(stem, len(self.frequencies)):
            dual.write_objective_vector(
                path,
                state_fingerprint=self.task_fingerprints[task - 1][0],
                term_layout=self.data_space.term_layouts(
                    frequency=self.frequencies[task - 1]
                ),
                **self.objective_states[task - 1].vector_options(),
            )
        return stem

    def _memo(self, action: str, digest: str, compute: Callable[[], Any]) -> Any:
        key = (action, digest)
        if key not in self._ops:
            self._ops[key] = compute()
        return self._ops[key]

    def _state_input(self) -> Path:
        """Return the saved-state input of a derivative action on this point.

        ``linearize`` always writes ``<state stem>_<task><ext>``; a multi-task
        derivative job names the stem (Sauce resolves each task's sibling)
        and a single-task job names task 1's file exactly.
        """

        return (
            self.job.state_file(1)
            if len(self.frequencies) == 1
            else self.job.state_file()
        )

    def _action_job(self, action: str, **options: Any) -> FWIOperatorJob:
        """Build the one ``action`` job over every saved task of this point.

        The working simulation is re-synchronized to this linearization's
        point first (a later linearize may have moved it).
        """

        self.problem._sync_simulation(self.state)
        job = self.problem._operator_job(
            self.space,
            action,
            frequencies=self.frequencies,
            state=self._state_input(),
            control_state=self.job.control_state,
            background=(
                (
                    self.job.background_file(1)
                    if len(self.frequencies) == 1
                    else self.job.background
                )
                if self.job.background is not None and self._reuse_background
                else None
            ),
            **options,
        )

        # Reuse the frozen job's materialized weights. Re-exporting arrays to
        # another inputs.h5 changes native context identity despite equal values.
        if self.job.job_file.is_file():
            payload = json.loads(self.job.job_file.read_text())
            imaging = payload.get("Imaging", payload.get("Image", {}))
            if "misfit" in imaging:
                job.misfit = imaging["misfit"]
        return job

    def weight_data(self, r: Any) -> DataVector:
        """Return ``W r``: the data vector scaled by the per-frequency weights.

        ``W`` is the objective-side frequency weighting this linearization
        carries (unit unless the view set ``weights``); ``J.H @ W (J dv)``
        equals ``normal @ dv``.
        """

        dual = self._data_vector(r)
        space = self.data_space
        out = DataVector(dual.values, space)
        weights = np.asarray(self.frequency_weights, dtype=float)
        if np.all(weights == 1.0):
            return out
        nf = len(space.frequencies)
        for segment in space.segments:
            start = space.offset(segment.group)
            rows = out.values[start : start + segment.size(nf)].reshape(nf, -1)
            counts = space._active_row_counts(segment.group)
            if counts is None:
                rows *= weights[:, None]
            else:
                for row, count, weight in zip(rows, counts, weights):
                    row[:count] *= weight
        return out

    def jvp(self, dv: Any) -> DataVector:
        """Return ``J @ dv`` (memoized per direction)."""

        direction = self._control_vector(dv)

        def compute() -> DataVector:
            directory = self._ops_dir()
            if self._uses_direction_sets:
                inputs = {"direction_set": self._direction_set([direction], directory)}
            else:
                inputs = {"direction": self._direction_stem(direction, directory)}
            job = self._action_job("jvp", objective_vector="jvp.json", **inputs)
            self.problem._run_job(job)
            return read_task_objective_vectors(
                job,
                self.data_space,
                state_fingerprint=[fp for fp, _ in self.task_fingerprints],
            )

        return self._memo("jvp", _digest(direction.values), compute)

    def _vjp_job(self, dual: DataVector) -> FWIOperatorJob:
        """Run (once per dual) the ``vjp`` job whose task parts hold ``J_t^H r_t``."""

        def compute() -> FWIOperatorJob:
            directory = self._ops_dir()
            job = self._action_job(
                "vjp",
                objective_vector=self._objective_vector_stem(dual, directory),
                covector="vjp.h5",
            )
            self.problem._run_job(job)
            return job

        return self._memo("vjp_job", _digest(dual.values), compute)

    def vjp(self, r: Any) -> ControlVector:
        """Return the real covector ``Re(J^H r)`` on ``space`` (memoized)."""

        dual = self._data_vector(r)

        def compute() -> ControlVector:
            job = self._vjp_job(dual)
            return _vector_from_file(
                reduce_covectors(job, [1.0] * job.n_tasks, self.task_factors),
                self.space,
            )

        return self._memo("vjp", _digest(dual.values), compute)

    def vjp_tasks(self, r: Any) -> List[ControlVector]:
        """Return ``Re(J_t^H r_t)`` per frequency task, unsummed (one ``vjp`` job).

        Mechanism blocks are converted to reference coordinates like
        :meth:`vjp`; the sum of the parts equals ``vjp(r)``.
        """

        dual = self._data_vector(r)

        def compute() -> List[ControlVector]:
            job = self._vjp_job(dual)
            return [
                _vector_from_file(part, self.space)
                for part in task_covectors(job, self.task_factors)
            ]

        return self._memo("vjp_tasks", _digest(dual.values), compute)

    def modeled_vjp(self, g: Any, *, per_task: bool = False) -> Any:
        """Return ``Re((d simulated / dm)^H g)`` for a dual ``g`` on the modeled rows.

        The Jacobian is the residual's, ``-s d(simulated)/dm`` for unit-weight
        waveform terms, so this runs ``vjp(-s g)``.  ``per_task`` returns the
        unsummed task parts (:meth:`vjp_tasks`).
        """

        dual = self._data_vector(g)
        flipped = DataVector(-self.residual_sign * dual.values, self.data_space)
        return self.vjp_tasks(flipped) if per_task else self.vjp(flipped)

    def apply_normal(
        self, dv: Any, *, regularization: Optional[BoundNativeRegularization] = None
    ) -> ControlVector:
        """Return ``Re(J^H W J) dv`` from Sauce's ``normal`` action (memoized).

        ``regularization`` adds a bound native Tikhonov term's Hessian action
        ``R dv``; see :meth:`apply_normal_batch`.
        """

        return self.apply_normal_batch([dv], regularization=regularization)[0]

    def apply_normal_batch(
        self,
        directions: Any,
        *,
        cache: bool = True,
        regularization: Optional[BoundNativeRegularization] = None,
    ) -> List[ControlVector]:
        """Return ``Re(J^H W J) d`` for every direction from one ``normal`` job.

        ``directions`` is a sequence of control vectors or a 2-D array with one
        direction per row. Every frequency task applies all of them after one
        background solve (or checkpoint restore) and one factorization per
        source batch, so ``k`` products cost one job rather than ``k``.
        Products are memoized per direction digest; directions not yet known
        share one job, split only beyond :attr:`max_normal_directions`.
        ``cache=False`` bypasses that memoization for one-use setup directions,
        retaining no additional controls-by-directions arrays on this object.
        Frequency weights and task factors reduce each product exactly as
        :meth:`apply_normal` does.

        ``regularization`` is a bound native Tikhonov term
        (:class:`~frequensolve.imaging._native_regularization.BoundNativeRegularization`);
        each result is then ``Re(J^H W J) d + R d`` with ``R`` its native
        Hessian, computed and scaled exactly as its ``hessian_operator()``.
        The ``normal`` job's postprocess applies ``R`` when that is exact:
        weights that do not sample the model (explicit ``alpha`` or
        ``reference_wavelength``), or a term bound at this linearization
        (LS-RTM). Otherwise ``hessian_operator()`` runs its own jobs. Its
        products are memoized per direction and regularization identity.
        """

        vectors = [self._control_vector(d) for d in self._direction_rows(directions)]
        key = None
        if regularization is not None:
            if regularization.space is not self.space and not (
                regularization.space.equivalent(self.space)
            ):
                raise ValueError("regularization belongs to a different control space")
            key = "regularization:" + fingerprint(**regularization.checkpoint())
        fold = key is not None and self._folds_regularization(regularization)
        if not cache:
            results: list[ControlVector] = []
            operator = None
            if regularization is not None and not fold:
                operator = regularization.hessian_operator(self.point)
            chunk = max(1, int(self.max_normal_directions))
            for first in range(0, len(vectors), chunk):
                part = vectors[first : first + chunk]
                if fold:
                    products, images = self._normal_job(part, regularization)
                    results.extend(p + image for p, image in zip(products, images))
                else:
                    products = self._normal_products(part)
                    if operator is None:
                        results.extend(products)
                    else:
                        results.extend(
                            p
                            + ControlVector(
                                np.asarray(operator @ v.values).reshape(-1), self.space
                            )
                            for p, v in zip(products, part)
                        )
            return results
        digests = [_digest(v.values) for v in vectors]
        unknown = {
            d: v for d, v in zip(digests, vectors) if ("normal", d) not in self._ops
        }
        pending = list(unknown.items())
        chunk = max(1, int(self.max_normal_directions))
        for first in range(0, len(pending), chunk):
            pending_part = pending[first : first + chunk]
            if fold:
                assert key is not None and regularization is not None
                products, images = self._normal_job(
                    [v for _, v in pending_part], regularization
                )
                for (digest, _), image in zip(pending_part, images):
                    self._ops[(key, digest)] = image
            else:
                products = self._normal_products([v for _, v in pending_part])
            for (digest, _), product in zip(pending_part, products):
                self._ops[("normal", digest)] = product
        results = [self._ops[("normal", d)] for d in digests]
        if key is None or regularization is None:
            return results
        operator = None
        for d, v in zip(digests, vectors):
            if (key, d) in self._ops:
                continue
            if operator is None:
                operator = regularization.hessian_operator(self.point)
            self._ops[(key, d)] = ControlVector(
                np.asarray(operator @ v.values, dtype=np.float64).reshape(-1),
                self.space,
            )
        return [r + self._ops[(key, d)] for r, d in zip(results, digests)]

    #: New directions sharing one ``normal`` job; each holds a tangent and a
    #: covector slot per rank, so split larger batches when memory is tight.
    max_normal_directions: int = 64

    def _direction_rows(self, directions: Any) -> List[Any]:
        """Split a direction sequence or a ``(k, n)`` array into rows."""

        if isinstance(directions, ControlVector):
            return [directions]
        if isinstance(directions, np.ndarray):
            if directions.ndim == 1:
                return [directions]
            if directions.ndim != 2:
                raise ValueError("directions must be one vector or a (k, n) array")
            return list(directions)
        return list(directions)

    def _normal_products(
        self, directions: Sequence[ControlVector]
    ) -> List[ControlVector]:
        """Run one ``normal`` job over ``directions`` and reduce every product."""

        return self._normal_job(directions)[0]

    def _normal_job(
        self,
        directions: Sequence[ControlVector],
        regularization: Optional[BoundNativeRegularization] = None,
    ) -> Tuple[List[ControlVector], List[ControlVector]]:
        """Run one ``normal`` job; its postprocess may apply ``regularization``."""

        if len(directions) > 1 and (
            self.problem._reflectivity() is not None
            or any(
                block.kind in {"source", "reflectivity"}
                for block in self.space.resolved_blocks
            )
            or (
                self.problem.kernel_derivative is not None
                and not self.problem._solver_supports(
                    KERNEL_DERIVATIVE_NORMAL_DIRECTIONS
                )
            )
        ):
            # Sauce applies several directions to material ordinary, phase and
            # kernel_derivative normals only; older solvers reject the latter.
            parts = [self._normal_job([d], regularization) for d in directions]
            return [p[0][0] for p in parts], [i for p in parts for i in p[1]]
        directory = self._ops_dir()
        weights = self.frequency_weights.tolist()
        options: Dict[str, Any] = {}
        if regularization is not None:
            options = self._regularization_options(
                regularization, directions, directory
            )
        if self._uses_direction_sets:
            # One file of every direction serves all frequency tasks; each writes one covector set.
            job = self._action_job(
                "normal",
                direction_set=self._direction_set(directions, directory),
                covector_set="normal.h5",
                **options,
            )
            self.problem._run_job(job)
            products = [
                _vector_from_file(part, self.space)
                for part in reduce_covector_sets(job, weights, self.task_factors)
            ]
            if regularization is None:
                return products, []
            return products, self._regularization_images(job, regularization)
        if len(directions) == 1:
            job = self._action_job(
                "normal",
                direction=self._direction_stem(directions[0], directory),
                covector="normal.h5",
                **options,
            )
        else:
            job = self._action_job(
                "normal",
                directions=[
                    self._direction_stem(direction, directory, f"direction_{i}.h5")
                    for i, direction in enumerate(directions)
                ],
                covectors=[f"normal_{i}.h5" for i in range(len(directions))],
                **options,
            )
        self.problem._run_job(job)
        products = [
            _vector_from_file(
                reduce_covectors(
                    job,
                    weights,
                    self.task_factors,
                    output=None if len(directions) == 1 else i,
                ),
                self.space,
            )
            for i in range(len(directions))
        ]
        images: List[ControlVector] = []
        if regularization is not None:
            images = self._regularization_images(job, regularization)
        return products, images

    def _folds_regularization(self, regularization: Any) -> bool:
        """Whether a ``normal`` job's postprocess applies ``regularization`` exactly.

        Its regularization jobs run on the model of the linearization it was
        bound to. Lengths ``lambda v(x)/f`` sample that model's wavespeed, so
        they fold only into jobs of that same linearization; explicit weights
        do not depend on the model.
        """

        from frequensolve.imaging._native_regularization import (
            BoundNativeRegularization,
        )

        if type(self)._normal_products is not Linearization._normal_products:
            return False
        if not isinstance(regularization, BoundNativeRegularization):
            return False
        if not regularization.is_smooth:
            return False
        sampled = any(
            float(block.get("local_frequency_hz") or 0.0) > 0.0
            for block in regularization.context_identity.values()
            if isinstance(block, Mapping)
        )
        source = getattr(regularization.source, "state", None)
        return not sampled or (source is not None and source == self.job.state)

    def _regularization_options(
        self,
        regularization: BoundNativeRegularization,
        directions: Sequence[ControlVector],
        directory: Path,
    ) -> Dict[str, Any]:
        """Return the ``normal`` job options that apply ``R`` to every direction.

        Inputs are the native full-model tangents (zero fixed coefficients)
        that ``hessian_operator()`` would submit one job at a time.
        """

        zero = regularization._full(np.zeros(regularization.space.size))
        inputs: List[Path] = []
        active: List[str] = []
        for i, direction in enumerate(directions):
            model = regularization._model_file(regularization._full(direction) - zero)
            active = [unqualified_block_name(name) for name in model.blocks]
            path = directory / f"regularization_input_{i}.h5"
            ControlVectorFile(
                {unqualified_block_name(k): v for k, v in model.blocks.items()},
                native=True,
                control_spaces={
                    unqualified_block_name(k): v
                    for k, v in model.control_spaces.items()
                },
            ).write(path)
            inputs.append(path)
        spec = regularization.regularization
        request = spec.smoothing.to_control_fs()
        if spec.fractional_scales:
            request["fractional_scales"] = dict(spec.fractional_scales)
        request.update(
            operation="gradient",
            context=regularization.context,
            result=directory / "regularization_result.json",
            tau=1.0,
            iterations=spec.iterations,
            relative_tolerance=spec.relative_tolerance,
            absolute_tolerance=spec.absolute_tolerance,
            inputs=inputs,
            outputs=[
                directory / f"regularization_{i}.h5" for i in range(len(directions))
            ],
        )
        return dict(regularization=request, control_active=active)

    def _regularization_images(
        self, job: FWIOperatorJob, regularization: BoundNativeRegularization
    ) -> List[ControlVector]:
        """Read ``factor * R d`` per direction exactly as ``hessian_operator()`` does."""

        request = job.regularization
        assert request is not None
        report = json.loads(Path(request["result"]).read_text())
        if report.get(
            "schema"
        ) != "fs-control-regularization-result-1" or not report.get("converged"):
            raise RuntimeError("Sauce returned an incomplete regularization result")
        space = regularization.space
        images = []
        for path in request["outputs"]:
            result = ControlVectorFile.read(path, native=True)
            values = np.zeros(space.size)
            for block in space.resolved_blocks:
                if block.name.startswith("model."):
                    values[space.slices[block.name]] = result[block.name][
                        space._mask_of(block)
                    ]
            images.append(ControlVector(regularization.factor * values, self.space))
        return images
