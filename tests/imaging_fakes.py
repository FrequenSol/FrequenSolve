"""Solver-free execution site for imaging tests.

:class:`FakeImagingSite` executes :class:`~frequensolve.imaging.jobs.FWIOperatorJob`
requests by writing the artifacts Sauce would write, computed from a
deterministic *linear* surrogate of the forward problem:

``F(m) = J m``, ``residual = J m - d``, ``objective = 0.5 * ||J m - d||^2``

``J`` is a seeded complex matrix of shape ``(data_space.size, n_active)`` and
``d`` a seeded observed vector.  Both depend only on the seed, the simulation
name, the active blocks, their sizes and the frequencies of the job, so every
job of one problem sees the same operator; the rows of one frequency do not
depend on which other frequencies the job carries.

Per action (``task`` is one-based; ``f`` its frequency; ``R`` the rows of
``f``; ``m`` the active slice of ``controls.state`` or zeros):

``linearize``
    writes ``state_<task>.json`` (an ``fs-objective-linearization-5`` manifest
    with one canonical ``state_<task>_cache.h5`` and per-dataset digests, or a
    ``-3`` manifest with per-rank shards; either also holds the invented
    fingerprints, active blocks, sizes, ``m`` and ``f``, under ``fake`` in
    version 5), ``<report stem>_<task>.json``
    (``fs-objective-report-1`` with ``total = 0.5*||J[R] m - d[R]||^2`` and one
    term per receiver group), the covector ``Re(J[R]^H (J[R] m - d[R]))`` as
    ``<covector stem>_<task>.h5`` (``fs-control-vector-1`` with all-ones
    ``/support/<block>`` masks and the fingerprints), plus ``state_output``
    (``fs-control-state-1``) and ``manifest`` (``fs-control-registry-1``) when
    requested: exact paths in a single-task job, ``<stem>_<task><ext>`` per
    task otherwise.  The authored registry baseline covers every physical
    source (positions in metres, a nonzero mechanism with ``/scaling``, unit
    signatures) like Sauce's; see :meth:`FakeImagingSite._source_baselines`.

Mechanism coordinates follow Sauce's per-task nondimensionalization: task
``t`` (frequency ``f``) stores ``source.<i>.mechanism`` as ``physical /
s(f)`` with ``s(f) = mechanism_scaling * (mechanism_reference_frequency /
|f|) ** mechanism_scaling_exponent`` (``/scaling`` of its ``state_output``;
imports rescale by ``stored / s(f)``).  The surrogate acts on the normalized
physical coordinate ``m = physical / mechanism_scaling``, so in task
coordinates its mechanism columns carry ``c_t = s(f) / mechanism_scaling``:
directions are read and covectors written in the executing task's
coordinates (``J[R] (c_t dv)`` and ``c_t Re(J[R]^H r)``), exactly like Sauce.
:attr:`FakeLinearization.m` and :attr:`FakeLinearization.gradient` are in
the normalized physical coordinate.
``jvp``
    reads ``direction`` and writes ``<objective_vector stem>_<task>.json`` with
    ``J[R] dv`` (``fs-objective-vector-5`` in the state's precision, or ``-3``
    for a ``-3`` state).
``vjp``
    reads the ``objective_vector`` input (rejecting another format than its
    state's dual, like Sauce) and writes ``Re(J[R]^H r[R])`` as the task
    covector.

Operator inputs (``state``, ``direction``, ``objective_vector`` of vjp,
``extension.direction``) resolve like Sauce's: a multi-task job reads the
task sibling ``<stem>_<task><ext>`` when it exists and the exact path
otherwise; a single-task job reads the exact path.
``normal``
    writes ``Re(J[R]^H J[R] dv)`` as the task covector.

When ``job.smoothing`` is set the site emulates the ``--smooth`` postprocess:
the unsuffixed covector receives the frequency-weighted sum of the parts and
``<stem>_raw.h5`` receives the same vector (the fake's smoothing is the
identity).  Every direction and objective vector must carry the state and
registry fingerprints of the state it is applied to, as Sauce requires.

Auxiliary model extension (``fwi_operator.extension``): a second seeded
complex matrix ``B`` of shape ``(data_space.size, n_taps)`` per linearization
(see :class:`FakeExtension`) makes the extended forward ``J m + B t``:

``linearize``
    as above, plus ``<manifest>_<task>.json`` (``fs-model-extension-1``) and
    the residual extension covector ``Re(B[R]^H (J[R] m - d[R]))`` as
    ``<extension covector>_<task>.h5`` (``fs-extension-vector-1``).
``jvp`` / ``vjp`` / ``normal``
    ``B[R] t``, ``Re(B[R]^H r[R])`` and ``Re(B[R]^H B[R] t)`` in the tap
    space (``extension.direction`` / ``extension.covector``).
``solve``
    the closed-form minimizer of ``0.5 ||r + B S z||^2 + 0.5 z^T D z`` with
    ``S`` the per-field scales, ``D = damping^2 + (axis penalty)^2`` and
    ``taps = S z`` (``fs-extension-solve-1`` report beside it); with
    ``model_gradient`` the physical covector ``Re(J[R]^H (r + B taps))``;
    with ``reduced_normal`` the Schur action ``G*G dv - G*B_S (B_S*B_S +
    D)^-1 B_S*G dv`` on the physical ``direction``.

Two more job kinds run on the same surrogate:

``ImageKernelJob`` (``workflow="rtm"``)
    every task writes ``image_<t>.h5`` under ``save_path`` holding
    ``/frequency`` and ``/image/raw`` with one dataset per image filled by
    :meth:`FakeImagingSite.image_values`; the aggregate ``image.h5`` is the
    weighted sum of the parts.  Task and ``smooth`` operation results are
    committed to the artifact catalog so :meth:`ImageKernelJob.load_images`
    resolves them.
``SmoothJob`` (``postprocess_only=True``, explicit ``input_vector``)
    ``control_sensitivities.input`` is copied to ``gradient`` and
    ``<gradient>_raw.h5`` (identity smoothing).

Forward modelling (``FrequencyDomainJob``) is not executed; use
:meth:`FakeImagingSite.forward` and :meth:`FakeImagingSite.observed` instead.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.imaging._artifacts import (
    ControlStateFile,
    ControlVectorFile,
    ControlVectorSetFile,
    ExtensionVectorField,
    ExtensionVectorFile,
    qualified_block_name,
    unqualified_block_name,
)
from frequensolve.imaging._block_digest import flat_block_digest
from frequensolve.imaging.data import (
    DataSpace,
    DataVector,
    canonical_json_sha256,
    file_sha256,
)
from frequensolve.imaging.jobs import (
    ControlGradientJob,
    FWIOperatorJob,
    ImageKernelJob,
    RegularizationJob,
    SmoothJob,
    _task_path,
)
from frequensolve.orchestrator.sites.base import (
    BaseSite,
    JobStatus,
    RunHandle,
    RunResult,
)
from frequensolve.simulation.artifact_contract import (
    ARTIFACT_CONTRACT_VERSION,
    OPERATION_CONTRACT_VERSION,
    operation_result_path,
    task_result_path,
)

FAKE_STATE_SCHEMA = "fs-objective-linearization-5"
LEGACY_STATE_SCHEMA = "fs-objective-linearization-3"
# The objective-vector schema Sauce writes and reads for each state.
_VECTOR_SCHEMAS = {
    FAKE_STATE_SCHEMA: "fs-objective-vector-5",
    LEGACY_STATE_SCHEMA: "fs-objective-vector-3",
}
FAKE_IMAGE_SCHEMA = "fs-image-hdf5-1"
_ZERO_DIGEST = "sha256:" + "0" * 64
_FAKE_JOBS = (FWIOperatorJob, ControlGradientJob, ImageKernelJob, SmoothJob)


def _sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed(*parts: Any) -> int:
    digest = hashlib.sha256(
        json.dumps(list(parts), sort_keys=True, default=str).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass(frozen=True)
class FakeLinearization:
    """One linearization the fake produced (for reference computations)."""

    state_fingerprint: str
    control_registry_fingerprint: str
    active: Tuple[str, ...]
    sizes: Dict[str, int]
    frequencies: Tuple[complex, ...]
    space: DataSpace
    J: np.ndarray
    d: np.ndarray
    m: np.ndarray

    def rows(self, frequency: Any) -> np.ndarray:
        """Return the data-space rows of ``frequency``."""

        return _rows(self.space, frequency)

    @property
    def residual(self) -> np.ndarray:
        return self.J @ self.m - self.d

    @property
    def gradient(self) -> np.ndarray:
        """Return ``Re(J^H (J m - d))`` summed over every frequency."""

        return np.real(self.J.conj().T @ self.residual)


def seal_state_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Set an ``fs-objective-linearization-5`` manifest's ``manifest_fingerprint``.

    The fingerprint hashes the canonical JSON of every other key except
    ``state_fingerprint`` (Sauce's rule).
    """

    manifest.pop("manifest_fingerprint", None)
    manifest["manifest_fingerprint"] = canonical_json_sha256(
        {k: v for k, v in manifest.items() if k != "state_fingerprint"}
    )
    return manifest


def reseal_state(path: Union[str, Path]) -> Dict[str, Any]:
    """Recompute the digests and fingerprints of an edited version-5 state.

    Tests that change a cache or the manifest call this so the state stays
    self-consistent: every dataset of each term group is digested again.
    """

    path = Path(path)
    manifest = json.loads(path.read_text())
    for term in manifest["terms"]:
        cache = path.parent / term["cache"]["file"]
        with h5py.File(cache, "r") as h5:
            group = h5[term["cache"]["group"]]
            digests = {
                name: flat_block_digest(group[name][()])
                for name in group
                if isinstance(group[name], h5py.Dataset)
            }
        term["cache"]["digests"] = digests
        term["runtime"]["cache_fingerprint"] = canonical_json_sha256(digests)
    seal_state_manifest(manifest)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _rows(space: DataSpace, frequency: Any) -> np.ndarray:
    return np.concatenate(
        [layout.indices for layout in space.term_layouts(frequency=frequency)]
    )


def _seconds(value: float, units: str) -> float:
    from frequensolve.units import ureg

    return float(ureg.Quantity(float(value), units).to("s").magnitude)


def _meters(values: Any, units: str) -> np.ndarray:
    from frequensolve.units import ureg

    return np.asarray(
        ureg.Quantity(np.asarray(values, dtype=np.float64), units).to("m").magnitude,
        dtype=np.float64,
    )


def extension_descriptor(
    fields: Sequence[Mapping[str, Any]], sizes: Mapping[str, int]
) -> List[Dict[str, Any]]:
    """Return the fake's per-field descriptor of ``fwi_operator.extension.fields``.

    ``sizes`` maps qualified block names to spatial DOF counts.  Lag
    coordinates are half lags in seconds (a legacy full-delay ``lags`` request
    is halved and flagged, so both requests describe the same taps),
    half-offsets meters (one vector per offset).
    """

    out = []
    for field in fields:
        control = unqualified_block_name(str(field["control"]))
        count = int(sizes[qualified_block_name(control)])
        legacy = "lags" in field
        if legacy or "half_lags" in field:
            lags = field["lags" if legacy else "half_lags"]
            units = str(lags["units"])
            coordinates = [
                _seconds(float(lags["origin"]) + k * float(lags["spacing"]), units)
                * (0.5 if legacy else 1.0)
                for k in range(int(lags["count"]))
            ]
            axis = "lag"
        else:
            offsets = field["offsets"]
            coordinates = _meters(
                offsets["half_offsets"], str(offsets["units"])
            ).tolist()
            axis = "offset"
        out.append(
            {
                "control": control,
                "axis": axis,
                "legacy_lags": legacy,
                "spatial_count": count,
                "coordinates": coordinates,
            }
        )
    return out


@dataclass(frozen=True)
class FakeExtension:
    """The tap-space surrogate ``B`` attached to one :class:`FakeLinearization`.

    Taps are packed like ``fs-extension-vector-1``: spatial index fastest,
    then axis, then field.
    """

    fingerprint: str
    baseline: str
    fields: Tuple[Dict[str, Any], ...]
    B: np.ndarray

    @property
    def size(self) -> int:
        return int(self.B.shape[1])

    @property
    def shapes(self) -> List[Tuple[int, int]]:
        return [(int(f["spatial_count"]), len(f["coordinates"])) for f in self.fields]

    def field_scales(self, solver: Mapping[str, Any]) -> np.ndarray:
        """Return the per-tap scale ``S`` (``field_scales`` expanded, else ones)."""

        scales = solver.get("field_scales")
        out = np.ones(self.size, dtype=np.float64)
        if scales is None:
            return out
        offset = 0
        for scale, (count, n_axis) in zip(scales, self.shapes):
            out[offset : offset + count * n_axis] = float(scale)
            offset += count * n_axis
        return out

    def regularizer(self, solver: Mapping[str, Any]) -> np.ndarray:
        """Return the diagonal ``D = damping^2 + (axis penalty)^2`` per tap."""

        damping = float(solver["damping"])
        out = np.full(self.size, damping**2, dtype=np.float64)
        offset = 0
        for field, (count, n_axis) in zip(self.fields, self.shapes):
            if field["axis"] == "lag":
                penalty = float(solver.get("lag_penalty", 0.0))
                scale = solver.get("lag_scale")
                if penalty > 0.0 and scale is not None:
                    seconds = _seconds(scale["value"], scale["units"])
                    # Legacy solvers penalize the full delay 2*tau.
                    delays = np.asarray(field["coordinates"]) * (
                        2.0 if field.get("legacy_lags") else 1.0
                    )
                    weights = (penalty * np.abs(delays) / seconds) ** 2
                else:
                    weights = np.zeros(n_axis)
            else:
                penalty = float(solver.get("offset_penalty", 0.0))
                scale = solver.get("offset_scale")
                if penalty > 0.0 and scale is not None:
                    meters = float(_meters([scale["value"]], scale["units"])[0])
                    weights = (
                        penalty
                        * np.linalg.norm(np.asarray(field["coordinates"]), axis=1)
                        / meters
                    ) ** 2
                else:
                    weights = np.zeros(n_axis)
            out[offset : offset + count * n_axis] += np.repeat(weights, count)
            offset += count * n_axis
        return out

    def normal_matrix(self, rows: np.ndarray, solver: Mapping[str, Any]) -> np.ndarray:
        """Return ``Re(B_S^H B_S) + D`` over ``rows`` (``B_S = B[rows] S``)."""

        Bs = self.B[rows] * self.field_scales(solver)[None, :]
        return np.real(Bs.conj().T @ Bs) + np.diag(self.regularizer(solver))

    def solve(
        self,
        rows: np.ndarray,
        residual: np.ndarray,
        solver: Mapping[str, Any],
        *,
        target: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(z, taps)`` minimizing the regularized quadratic.

        Without ``target`` the data term is ``0.5 ||residual + B_S z||^2``
        (observed-data target); with it ``0.5 ||B_S z - target||^2``.
        """

        S = self.field_scales(solver)
        Bs = self.B[rows] * S[None, :]
        rhs = (
            -np.real(Bs.conj().T @ residual)
            if target is None
            else np.real(Bs.conj().T @ target)
        )
        z = np.linalg.solve(self.normal_matrix(rows, solver), rhs)
        return z, S * z

    def reduced_normal_matrix(
        self, rows: np.ndarray, G: np.ndarray, solver: Mapping[str, Any]
    ) -> np.ndarray:
        """Return the dense Schur complement ``G*G - G*B_S (B_S*B_S + D)^-1 B_S*G``."""

        Bs = self.B[rows] * self.field_scales(solver)[None, :]
        GG = np.real(G.conj().T @ G)
        GB = np.real(G.conj().T @ Bs)
        BG = np.real(Bs.conj().T @ G)
        return GG - GB @ np.linalg.solve(self.normal_matrix(rows, solver), BG)


class FakeImagingSite(BaseSite):
    """Execute ``fwi_operator`` jobs against a seeded linear surrogate.

    Args:
        block_sizes: Real DOF count per qualified block (``model.vp`` ...).
            Required when a job has no ``controls.state``; when it has one the
            file's sizes are used and checked against this table.
        seed: Seed of the surrogate.
        n_ranks: Rank count of the emulated run, recorded in version-3
            objective states and vectors and in the control registry;
            version-5 states and vectors carry no partition.
        state_schema: ``fs-objective-linearization-5`` (default) or ``-3``.
        state_dtype: Stored value type of version-5 caches and vectors
            (``float32`` emulates a single-precision build).
        support_masks: Optional ``qualified block -> bool mask`` written to
            ``/support/<block>`` of every state output and covector (blocks
            not listed are fully supported).  Emulates Sauce freezing DOFs.
        mechanism_baseline: Every component of source ``i``'s authored
            mechanism is ``mechanism_baseline * i`` in the normalized physical
            coordinate (its task coordinate at the reference frequency;
            Sauce's baseline, known to FrequenSolve only through
            ``state_output``).
        mechanism_scaling: ``/scaling/<block>`` of exported mechanism blocks
            at ``mechanism_reference_frequency`` (physical strength of one
            coordinate).
        mechanism_reference_frequency: Frequency (Hz) of ``mechanism_scaling``.
        mechanism_scaling_exponent: ``s(f) = mechanism_scaling *
            (reference / |f|) ** exponent``; ``0`` makes the scaling
            frequency independent (default ``2``: a force scale under
            frequency-derived robust scaling).
        mechanism_units: ``/scaling_units/<block>`` of exported mechanisms.
        verbose: Print status messages like other sites.

    ``submissions`` records one summary per submit and ``jobs`` the submitted
    job objects in the same order. Background checkpoints are written like
    Sauce's (task manifest and the HDF5 file of the job's layout) and
    ``removed`` records ``remove_result_files`` calls, which unlink files
    (but, unlike ``LocalSite``, leave directories in place).
    """

    supports_background_reuse = True

    def __init__(
        self,
        block_sizes: Optional[Mapping[str, int]] = None,
        *,
        seed: int = 0,
        n_ranks: int = 1,
        state_schema: str = FAKE_STATE_SCHEMA,
        state_dtype: Any = np.float64,
        support_masks: Optional[Mapping[str, Any]] = None,
        mechanism_baseline: float = 0.75,
        mechanism_scaling: float = 2.0e9,
        mechanism_reference_frequency: float = 4.0,
        mechanism_scaling_exponent: float = 2.0,
        mechanism_units: str = "N*m",
        control_identity: bool = True,
        verbose: bool = False,
    ) -> None:
        super().__init__(verbose=verbose)
        # Current Sauce writes a frequency-independent /control_identity on covectors and reads
        # direction sets; False emulates an older solver that needs per-task direction copies.
        self.emits_control_identity = bool(control_identity)
        self.mechanism_baseline = float(mechanism_baseline)
        self.mechanism_scaling = float(mechanism_scaling)
        self.mechanism_reference_frequency = float(mechanism_reference_frequency)
        self.mechanism_scaling_exponent = float(mechanism_scaling_exponent)
        self.mechanism_units = str(mechanism_units)
        self.block_sizes: Dict[str, int] = {
            qualified_block_name(name): int(size)
            for name, size in dict(block_sizes or {}).items()
        }
        self.seed = int(seed)
        # Extension solves that resolved relative_damping (Lanczos estimates).
        self.extension_scale_estimates = 0
        self.n_ranks = int(n_ranks)
        if state_schema not in _VECTOR_SCHEMAS:
            raise ValueError(f"unsupported fake state schema {state_schema!r}")
        self.state_schema = state_schema
        self.state_dtype = np.dtype(state_dtype)
        self.support_masks: Dict[str, Any] = {
            qualified_block_name(name): (
                mask if callable(mask) else np.asarray(mask, dtype=bool).reshape(-1)
            )
            for name, mask in dict(support_masks or {}).items()
        }
        self.submissions: List[Dict[str, Any]] = []
        self.jobs: List[Any] = []
        self.removed: List[Tuple[str, Tuple[str, ...]]] = []
        self.linearizations: Dict[str, FakeLinearization] = {}
        self.direction_set_rows: Dict[str, int] = (
            {}
        )  # job name -> rows of its direction set

    def support_mask(self, name: str, size: int, frequency: Any = None) -> np.ndarray:
        """Return the configured support mask of ``name`` (all true by default).

        A configured mask may be a callable ``frequency -> mask`` (task
        dependent support, like Sauce's per-task measures).
        """

        mask = self.support_masks.get(qualified_block_name(name))
        if mask is None:
            return np.ones(int(size), dtype=bool)
        if callable(mask):
            mask = np.asarray(mask(frequency), dtype=bool).reshape(-1)
        if mask.size != int(size):
            raise ValueError(f"support mask for {name!r} needs {size} flags")
        return np.array(mask, copy=True)

    def mechanism_scale(self, frequency: Any) -> float:
        """Return ``s(f)``: the ``/scaling`` of mechanism blocks in a task at ``f``."""

        f = abs(complex(frequency))
        if self.mechanism_scaling_exponent == 0.0:
            return self.mechanism_scaling
        return (
            self.mechanism_scaling
            * (self.mechanism_reference_frequency / f)
            ** self.mechanism_scaling_exponent
        )

    def column_scale(
        self, active: Sequence[str], sizes: Mapping[str, int], frequency: Any
    ) -> np.ndarray:
        """Return ``c_t``: task coordinate -> normalized physical, per active DOF."""

        factor = self.mechanism_scale(frequency) / self.mechanism_scaling
        return np.concatenate(
            [
                np.full(
                    int(sizes[name]),
                    factor if str(name).endswith(".mechanism") else 1.0,
                )
                for name in active
            ]
            or [np.zeros(0)]
        )

    def task_export(
        self, baseline: ControlStateFile, frequency: Any, **support: Any
    ) -> ControlStateFile:
        """Return ``baseline`` (normalized coordinates) in the task at ``frequency``."""

        scale = self.mechanism_scale(frequency)
        blocks = dict(baseline.blocks)
        mechanisms = [n for n in blocks if n.endswith(".mechanism")]
        for name in mechanisms:
            blocks[name] = blocks[name] * (self.mechanism_scaling / scale)
        return ControlStateFile(
            blocks,
            scaling={n: scale for n in mechanisms},
            scaling_units={
                n: baseline.scaling_units.get(n, self.mechanism_units)
                for n in mechanisms
            },
            **support,
        )

    # -- surrogate ------------------------------------------------------------

    def registry_fingerprint(
        self, simulation: Any, active: Sequence[str], sizes: Mapping[str, int]
    ) -> str:
        """Return the control registry fingerprint of one active subspace."""

        return _sha256(
            {
                "kind": "registry",
                "seed": self.seed,
                "simulation": simulation.name,
                "active": [qualified_block_name(name) for name in active],
                "sizes": {qualified_block_name(k): int(v) for k, v in sizes.items()},
            }
        )

    def state_fingerprint(self, registry_fingerprint: str, m: np.ndarray) -> str:
        """Return the state fingerprint of baseline ``m`` (task independent)."""

        return _sha256(
            {
                "kind": "state",
                "registry": registry_fingerprint,
                "m": np.asarray(m, dtype=np.float64).round(12).tolist(),
            }
        )

    def surrogate(
        self,
        simulation: Any,
        active: Sequence[str],
        sizes: Mapping[str, int],
        frequencies: Sequence[Any],
    ) -> Tuple[np.ndarray, np.ndarray, DataSpace]:
        """Return ``(J, d, space)`` for one simulation, subspace and frequencies."""

        names = [qualified_block_name(name) for name in active]
        n = int(sum(int(sizes[name]) for name in names))
        space = DataSpace.from_simulation(simulation, frequencies=frequencies)
        J = np.zeros((space.size, n), dtype=np.complex128)
        d = np.zeros(space.size, dtype=np.complex128)
        key = [self.seed, simulation.name, names, [int(sizes[k]) for k in names]]
        for frequency in space.frequencies:
            f = complex(frequency)
            for layout in space.term_layouts(frequency=frequency):
                rng = np.random.default_rng(_seed(*key, [f.real, f.imag], layout.id))
                rows = layout.indices
                J[rows, :] = rng.standard_normal((rows.size, n)) + 1j * (
                    rng.standard_normal((rows.size, n))
                )
                d[rows] = rng.standard_normal(rows.size) + 1j * rng.standard_normal(
                    rows.size
                )
        return J, d, space

    def forward(
        self,
        simulation: Any,
        vector: Union[ControlVectorFile, ControlStateFile, np.ndarray],
        frequencies: Sequence[Any],
        *,
        active: Optional[Sequence[str]] = None,
        sizes: Optional[Mapping[str, int]] = None,
    ) -> DataVector:
        """Return ``J m`` for ``vector`` over ``frequencies``.

        ``vector`` may be a control vector (its blocks are the active
        subspace), a control state (``active`` selects the blocks), or a
        packed array (``active`` and ``sizes`` required).
        """

        names, table, m = self._coefficients(vector, active, sizes)
        J, _, space = self.surrogate(simulation, names, table, frequencies)
        return DataVector(J @ m, space)

    def observed(
        self,
        simulation: Any,
        active: Sequence[str],
        frequencies: Sequence[Any],
        *,
        sizes: Optional[Mapping[str, int]] = None,
    ) -> DataVector:
        """Return the surrogate observed data ``d``."""

        _, d, space = self.surrogate(
            simulation, active, self._sizes(active, sizes), frequencies
        )
        return DataVector(d, space)

    # -- site protocol --------------------------------------------------------

    def submit(self, job: Any, *, check: bool = False, **kwargs: Any) -> RunHandle:
        """Execute ``job`` synchronously and return a completed handle."""

        options = dict(kwargs)
        postprocess_only = bool(options.pop("postprocess_only", False))
        validate = bool(options.pop("validate", True))
        self.submissions.append(
            {
                "job": job.name,
                "action": getattr(job, "action", None),
                "workflow": getattr(job, "workflow", None),
                "options": options,
                "postprocess_only": postprocess_only,
            }
        )
        self.jobs.append(job)
        if not isinstance(job, _FAKE_JOBS):
            raise TypeError(
                f"{type(self).__name__} executes "
                f"{', '.join(cls.__name__ for cls in _FAKE_JOBS)} only; "
                f"received {type(job).__name__}"
            )
        self.prepare_job(job, validate=validate)
        job._job_id = f"fake:{job.name}"
        started = datetime.now()
        try:
            if postprocess_only:
                self._postprocess(job)
            else:
                self._execute(job)
        except Exception as exc:  # the fake reports failures like a site would
            status = JobStatus(
                state="failed",
                return_code=1,
                job_id=job._job_id,
                message=f"{type(exc).__name__}: {exc}",
                start_time=started,
                end_time=datetime.now(),
            )
            job.write_run_state(status="failed", error=str(exc))
        else:
            label = getattr(job, "action", None) or job.workflow
            status = JobStatus(
                state="completed",
                return_code=0,
                job_id=job._job_id,
                message=f"fake {label} over {job.n_tasks} task(s)",
                start_time=started,
                end_time=datetime.now(),
            )
            job.write_run_state(status="completed")
        handle = RunHandle(
            site=self,
            job=job,
            id=job._job_id,
            mode="fake",
            poll_interval=0.0,
            check=check,
        )
        handle._last_status = status
        handle._result = RunResult(job=job, status=status, site=self)
        self._emit_status(status, force=False)
        return handle

    def cancel_job(self, job_id: str) -> bool:
        return False

    def remove_result_files(self, job: Any, relative_paths: Iterable[str]) -> None:
        paths = tuple(relative_paths)
        super().remove_result_files(job, paths)
        self.removed.append((job.name, paths))
        for name in paths:
            (Path(job._result_path) / name).unlink(missing_ok=True)

    @staticmethod
    def _write_background(job: FWIOperatorJob, task: int, state_fp: str) -> None:
        """Write a one-rank, one-batch ``fs-background-state-2`` checkpoint.

        Laid out like Sauce's in the job's ``background_layout``: one file
        per rank (``rank``, the default) or one shared file per task.
        """

        manifest = job.background_file(task)
        layout = job.background_layout or "rank"
        name = "fields.h5" if layout == "shared" else "rank_00000.h5"
        data = f"{manifest.stem}/generations/fake/{name}"
        payload = manifest.parent / data
        payload.parent.mkdir(parents=True, exist_ok=True)
        payload.write_bytes(b"\0" * 4096)
        digest = hashlib.sha256(state_fp.encode("utf-8")).hexdigest()
        manifest.write_text(
            json.dumps(
                {
                    "schema": "fs-background-state-2",
                    "layout": layout,
                    "storage": "full",
                    "context": "fake",
                    "state": state_fp,
                    "build": "fake",
                    "ranks": 1,
                    "slabs": [{"columns": 256, "offset": 0}],
                    "batches": [
                        {
                            "source_first": 1,
                            "n_sources": 2,
                            "digest": f"fs-block-sha256-1:{digest}",
                        }
                    ],
                    **(
                        {"file": data}
                        if layout == "shared"
                        else {"shards": [{"file": data}]}
                    ),
                }
            )
        )

    # -- execution ------------------------------------------------------------

    def _execute(self, job: Any) -> None:
        if isinstance(job, RegularizationJob):
            self._postprocess_regularization(job)
            return
        if isinstance(job, SmoothJob):
            raise ValueError("SmoothJob runs as a postprocess-only submission")
        if isinstance(job, ControlGradientJob):
            raise NotImplementedError(
                f"{type(self).__name__} does not execute control gradient jobs"
            )
        if isinstance(job, ImageKernelJob):
            self._execute_images(job)
            return
        if job.action not in {"linearize", "jvp", "vjp", "normal", "solve"}:
            raise NotImplementedError(
                f"{type(self).__name__} does not execute action {job.action!r}"
            )
        # Reflectivity blocks are sized from ``block_sizes`` like any other
        # registry block, so the surrogate treats them as ordinary controls.
        if job.extension is not None:
            self._execute_extension(job)
            if job.requires_pack:
                self._pack_extension(job)
            return
        if job.action == "solve":
            raise ValueError("solve requires an extension")
        if job.action == "linearize":
            self._linearize(job)
        else:
            self._apply(job)
        if job.requires_postprocess():
            self._postprocess(job)

    # -- extension ------------------------------------------------------------

    def extension_surrogate(
        self,
        lin: FakeLinearization,
        fields: Sequence[Mapping[str, Any]],
        sizes: Mapping[str, int],
    ) -> FakeExtension:
        """Return the tap surrogate ``B`` of ``lin`` for ``extension.fields``.

        ``sizes`` maps qualified block names to spatial DOF counts (the
        registry sizes; fields may borrow inactive blocks).  Rows of one
        frequency depend only on the seed, the linearization's identity and
        the field descriptor.
        """

        descriptor = extension_descriptor(fields, sizes)
        # The request convention does not change the taps (or the surrogate).
        taps = [{k: v for k, v in f.items() if k != "legacy_lags"} for f in descriptor]
        fingerprint = _sha256(
            {
                "kind": "extension",
                "registry": lin.control_registry_fingerprint,
                "fields": taps,
            }
        )
        n = int(sum(f["spatial_count"] * len(f["coordinates"]) for f in descriptor))
        B = np.zeros((lin.space.size, n), dtype=np.complex128)
        key = [self.seed, "extension", list(lin.active), dict(lin.sizes), taps]
        for frequency in lin.space.frequencies:
            f = complex(frequency)
            for layout in lin.space.term_layouts(frequency=frequency):
                rng = np.random.default_rng(_seed(*key, [f.real, f.imag], layout.id))
                rows = layout.indices
                B[rows, :] = rng.standard_normal((rows.size, n)) + 1j * (
                    rng.standard_normal((rows.size, n))
                )
        return FakeExtension(
            fingerprint=fingerprint,
            baseline=lin.state_fingerprint,
            fields=tuple(descriptor),
            B=B,
        )

    def _registry_sizes(self, job: FWIOperatorJob) -> Dict[str, int]:
        baseline = self._baseline(job)
        return {name: int(baseline[name].size) for name in baseline.names}

    def _pack_extension(self, job: FWIOperatorJob) -> None:
        """Emulate remote pack and expose only its durable covector to the SDK."""
        assert job.extension is not None
        model = job.action == "solve"
        root = "controls" if model else "fields"
        role = "joint_control_covector" if model else "model_extension_covector"
        baseline = "state_fingerprint" if model else "baseline"
        part = job.covector_file if model else job.extension_covector_file
        weights = job.extension["stack_weights"]
        output = job._result_path / "extension/aggregate.h5"
        output.parent.mkdir(parents=True, exist_ok=True)
        lin, _ = self._load_state(job, 1)
        tasks = []
        with h5py.File(output, "w") as out:
            out["control_identity"] = self.control_identity(lin)
            for task, weight in enumerate(weights, 1):
                file = part(task)
                with h5py.File(file, "r") as h:
                    tasks.append({"baseline": h[baseline].asstr()[()]})
                    if model:
                        tasks[-1]["registry"] = h[
                            "control_registry_fingerprint"
                        ].asstr()[()]
                    if task == 1:
                        for key in (
                            ("control_spaces",)
                            if model
                            else ("fingerprint", "schema", "role")
                        ):
                            if key in h:
                                h.copy(key, out)
                        h.copy(root, out)
                    if "support" in h:
                        for name, data in h["support"].items():
                            key = f"support/{name}"
                            out.require_group("support")
                            if key in out:
                                out[key][...] = np.bitwise_and(out[key][()], data[()])
                            else:
                                out[key] = data[()]

                    def add(name, dataset):
                        if isinstance(dataset, h5py.Dataset):
                            target = out[root][name]
                            target[...] = (
                                0 if task == 1 else target[()]
                            ) + weight * dataset[()]

                    h[root].visititems(add)
                file.unlink()
            freqs = np.asarray(job.f_list)
            out["band"] = json.dumps(
                dict(
                    schema="fs-extension-stack-1",
                    action=job.action,
                    frequency=freqs.real.tolist(),
                    laplace=freqs.imag.tolist(),
                    weights=weights,
                    tasks=tasks,
                )
            )
        result = job._result_path / "_fs_run/operations/pack/result.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(
            json.dumps(
                {
                    "schema": "fs-operation-result-1",
                    "operation": {"name": "pack", "generation": "generation-7"},
                    "fingerprints": {
                        "job": "a" * 64,
                        "simulation": "b" * 64,
                        "outputs": "c" * 64,
                    },
                    "status": {"state": "success", "code": 0},
                    "timings": {},
                    "artifacts": [
                        dict(
                            id="extension:stack",
                            role=role,
                            schema="fs-extension-stack-1",
                            representation="hdf5",
                            path=output.relative_to(job._result_path).as_posix(),
                            retention="durable",
                            bytes=output.stat().st_size,
                        )
                    ],
                }
            )
        )

    def _execute_extension(self, job: FWIOperatorJob) -> None:
        assert job.extension is not None
        fields = job.extension["fields"]
        sizes = self._registry_sizes(job)
        if job.action == "linearize":
            self._linearize(job)
            for task in range(1, job.n_tasks + 1):
                lin, frequency = self._load_state(job, task)
                ext = self.extension_surrogate(lin, fields, sizes)
                if job.extension.get("manifest") is not None:
                    self._write_extension_manifest(
                        _task_path(job.extension_manifest_file(), task),
                        ext,
                        (
                            self.control_identity(lin)
                            if self.emits_control_identity
                            else None
                        ),
                    )
                if job.extension.get("covector") is not None:
                    rows = lin.rows(frequency)
                    residual = lin.J[rows] @ lin.m - lin.d[rows]
                    self._write_taps(
                        job.extension_covector_file(task),
                        ext,
                        np.real(ext.B[rows].conj().T @ residual),
                        role="covector",
                    )
            return
        for task in range(1, job.n_tasks + 1):
            lin, frequency = self._load_state(job, task)
            ext = self.extension_surrogate(lin, fields, sizes)
            rows = lin.rows(frequency)
            B = ext.B[rows]
            if job.action == "jvp":
                t = self._taps(job, ext, task)
                values = np.zeros(lin.space.size, dtype=np.complex128)
                values[rows] = B @ t
                DataVector(values, lin.space).write_objective_vector(
                    job.objective_vector_file(task),
                    state_fingerprint=lin.state_fingerprint,
                    term_layout=lin.space.term_layouts(frequency=frequency),
                    **self._vector_options(),
                )
            elif job.action == "vjp":
                r = self._objective_vector(job, task, lin, frequency)
                self._write_taps(
                    job.extension_covector_file(task),
                    ext,
                    np.real(B.conj().T @ r[rows]),
                    role="covector",
                )
            elif job.action == "normal":
                t = self._taps(job, ext, task)
                self._write_taps(
                    job.extension_covector_file(task),
                    ext,
                    np.real(B.conj().T @ (B @ t)),
                    role="covector",
                )
            else:
                self._solve_extension(job, task, lin, frequency, ext)
            if job.objective is not None:
                residual = lin.J[rows] @ lin.m - lin.d[rows]
                self._write_report(job, task, lin, frequency, residual)

    def _solve_extension(
        self,
        job: FWIOperatorJob,
        task: int,
        lin: FakeLinearization,
        frequency: Any,
        ext: FakeExtension,
    ) -> None:
        assert job.extension is not None
        solver = dict(job.extension["solver"])
        rows = lin.rows(frequency)
        scale_report: Dict[str, Any] = {}
        if "relative_damping" in solver:
            # Sauce's Lanczos estimate, here exact: the largest eigenvalue of B_S^H B_S.
            Bs = ext.B[rows] * ext.field_scales(solver)[None, :]
            rho = float(np.linalg.eigvalsh(np.real(Bs.conj().T @ Bs))[-1])
            epsilon = float(solver.pop("relative_damping"))
            solver["damping"] = float(np.sqrt(epsilon * rho))
            scale_report = {
                "relative_damping": epsilon,
                "normal_scale": rho,
                "normal_scale_steps": 4,
                "normal_scale_actions": 4,
            }
            self.extension_scale_estimates += 1
        elif np.ndim(solver["damping"]):
            solver["damping"] = float(solver["damping"][task - 1])
        G = lin.J[rows]
        residual = G @ lin.m - lin.d[rows]
        target: Optional[np.ndarray] = None
        if job.objective_vector is not None:
            target = self._objective_vector(job, task, lin, frequency)[rows]
        z, taps = ext.solve(rows, residual, solver, target=target)
        S = ext.field_scales(solver)
        Bs = ext.B[rows] * S[None, :]
        misfit = residual + Bs @ z if target is None else Bs @ z - target
        data_objective = 0.5 * float(np.vdot(misfit, misfit).real)
        regularization = 0.5 * float(z @ (ext.regularizer(solver) * z))
        rhs = (
            -np.real(Bs.conj().T @ residual)
            if target is None
            else np.real(Bs.conj().T @ target)
        )
        converged = int(solver.get("max_iterations", 50)) > 0
        lag_scale = solver.get("lag_scale")
        offset_scale = solver.get("offset_scale")
        report: Dict[str, Any] = {
            "schema": "fs-extension-solve-1",
            "baseline": ext.baseline,
            "fingerprint": ext.fingerprint,
            "damping": float(solver["damping"]),
            "damping_weight": float(solver["damping"]) ** 2,
            **scale_report,
            "lag_penalty": float(solver.get("lag_penalty", 0.0)),
            "lag_scale_seconds": (
                0.0
                if lag_scale is None
                else _seconds(lag_scale["value"], lag_scale["units"])
            ),
            "offset_penalty": float(solver.get("offset_penalty", 0.0)),
            "offset_scale_meters": (
                0.0
                if offset_scale is None
                else float(_meters([offset_scale["value"]], offset_scale["units"])[0])
            ),
            "field_scales": [
                float(v) for v in solver.get("field_scales", [1.0] * len(ext.fields))
            ],
            "background_batches": 1,
            "resident_background_bytes": int(ext.B.nbytes),
            "regularization": regularization,
            "method": "cg",
            "iterations": 1 if converged else 0,
            "normal_actions": 2 if converged else 0,
            "converged": converged,
            "rhs_norm": float(np.linalg.norm(rhs)),
            "residual_norm": 0.0 if converged else float(np.linalg.norm(rhs)),
            "quadratic_change": -0.5 * float(z @ rhs),
            "quadratic_objective": data_objective + regularization,
            "data_objective": data_objective,
            "objective": data_objective + regularization,
            "reduced_objective": data_objective + regularization,
            "runtime": {"site": type(self).__name__, "task": task},
        }
        if job.model_gradient:
            gradient = np.real(G.conj().T @ (residual + Bs @ z))
            self._write_covector(
                job.covector_file(task), lin, gradient, frequency=frequency
            )
            report["background_gradient_stationary"] = True
        if job.reduced_normal is not None:
            if job.direction_set is not None:
                (dv,) = self._direction_rows(job, lin, frequency)
            else:
                dv = self._direction(job, lin, task)
            options = job.reduced_normal
            response_converged = int(options.get("max_iterations", 50)) > 0
            action = ext.reduced_normal_matrix(rows, G, solver) @ dv
            w = np.real(Bs.conj().T @ (G @ dv))
            self._write_covector(
                job.covector_file(task), lin, action, frequency=frequency
            )
            report["reduced_normal"] = {
                "method": "gauss_newton_schur",
                "iterations": 1 if response_converged else 0,
                "normal_actions": 2 if response_converged else 0,
                "converged": response_converged,
                "rhs_norm": float(np.linalg.norm(w)),
                "residual_norm": (
                    0.0 if response_converged else float(np.linalg.norm(w))
                ),
                "quadratic_change": -0.5
                * float(w @ np.linalg.solve(ext.normal_matrix(rows, solver), w)),
            }
        self._write_taps(job.extension_solution_file(task), ext, taps, role="tangent")
        path = job.extension_report_file(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    def _taps(self, job: FWIOperatorJob, ext: FakeExtension, task: int) -> np.ndarray:
        assert job.extension is not None
        path = job.extension.get("direction")
        if path is None:
            raise ValueError(f"extension {job.action!r} requires extension.direction")
        path = job.task_input(path, task)
        vector = ExtensionVectorFile.read(path)
        if vector.fingerprint != ext.fingerprint:
            raise ValueError(f"{path} belongs to another extension basis")
        if vector.control_identity is not None:
            # One tap vector for every task: checked against the linearization's identity.
            if not self.emits_control_identity:
                raise ValueError("this fake solver predates single-copy tap vectors")
            if vector.control_identity != _sha256({"control_identity": ext.baseline}):
                raise ValueError(f"{path} belongs to another linearization")
        elif vector.baseline != ext.baseline:
            raise ValueError(f"{path} belongs to another objective state")
        if vector.role != "tangent":
            raise ValueError(f"{path} is not a tangent extension vector")
        shapes = [field_.values.shape for field_ in vector.fields]
        if shapes != ext.shapes:
            raise ValueError(f"{path} field shapes {shapes} differ from {ext.shapes}")
        return vector.pack()

    def _write_taps(
        self, path: Path, ext: FakeExtension, packed: np.ndarray, *, role: str
    ) -> None:
        fields = []
        offset = 0
        for field, (count, n_axis) in zip(ext.fields, ext.shapes):
            block = packed[offset : offset + count * n_axis]
            fields.append(
                ExtensionVectorField(
                    block.reshape((count, n_axis), order="F"),
                    axis=field["axis"],
                    control=field["control"],
                )
            )
            offset += count * n_axis
        ExtensionVectorFile(
            fields, fingerprint=ext.fingerprint, baseline=ext.baseline, role=role
        ).write(path)

    @staticmethod
    def _write_extension_manifest(
        path: Path, ext: FakeExtension, control_identity: Optional[str] = None
    ) -> None:
        fields = []
        for field in ext.fields:
            entry: Dict[str, Any] = {
                "control": field["control"],
                "basis": f"fake:model.{field['control']}",
                "property": field["control"],
                "spatial_count": int(field["spatial_count"]),
            }
            if field["axis"] == "lag" and field.get("legacy_lags"):
                entry["seconds"] = [2.0 * c for c in field["coordinates"]]
            elif field["axis"] == "lag":
                entry["half_lag_seconds"] = list(field["coordinates"])
            else:
                entry["half_offsets_meters"] = [list(v) for v in field["coordinates"]]
            fields.append(entry)
        payload = {
            "schema": "fs-model-extension-1",
            "fingerprint": ext.fingerprint,
            "baseline": ext.baseline,
            "fields": fields,
        }
        if control_identity is not None:
            payload["control_identity"] = control_identity
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _linearize(self, job: FWIOperatorJob) -> None:
        active = list(job.active or [])
        baseline = self._baseline(job)
        sizes = {name: int(baseline[name].size) for name in active}
        m = (
            np.concatenate([baseline[name] for name in active])
            if active
            else np.zeros(0)
        )
        registry = self.registry_fingerprint(job.simulation, active, sizes)
        state_fp = self.state_fingerprint(registry, m)
        J, d, space = self.surrogate(job.simulation, active, sizes, job.f_list)
        lin = FakeLinearization(
            state_fingerprint=state_fp,
            control_registry_fingerprint=registry,
            active=tuple(active),
            sizes=sizes,
            frequencies=tuple(complex(f) for f in job.f_list),
            space=space,
            J=J,
            d=d,
            m=m,
        )
        self.linearizations[state_fp] = lin
        for task in range(1, job.n_tasks + 1):
            frequency = job.f_list[task - 1]
            rows = lin.rows(frequency)
            residual = J[rows] @ m - d[rows]
            self._write_state(job, task, lin, frequency)
            if job.background is not None:
                self._write_background(job, task, state_fp)
            if job.receiver_diagonal is not None:
                ControlVectorFile.from_packed(
                    np.sum(np.abs(J[rows]) ** 2, axis=0),
                    lin.sizes,
                    native=True,
                ).write(job.diagonal_file(task))
            if job.objective is not None:
                self._write_report(job, task, lin, frequency, residual)
            if job.covector is not None:
                # the covector of task t is in its own coordinates: c_t * g
                gradient = self.column_scale(active, sizes, frequency) * np.real(
                    J[rows].conj().T @ residual
                )
                self._write_covector(
                    job.covector_file(task), lin, gradient, frequency=frequency
                )
        # Every task exports the complete baseline (in its own mechanism
        # coordinates, with its /scaling) and registry, at the exact path in a
        # single-task job and task-suffixed otherwise (like Sauce).
        for task in range(1, job.n_tasks + 1):
            frequency = job.f_list[task - 1]
            export = self.task_export(
                baseline,
                frequency,
                support={
                    name: self.support_mask(name, sizes[name], frequency)
                    for name in active
                },
                support_min_support=job.min_support,
            )
            if job.state_output is not None:
                export.write(job.state_output_file(task))
            if job.manifest is not None:
                self._write_manifest(job, lin, export, job.manifest_file(task))

    def _apply(self, job: FWIOperatorJob) -> None:
        for task in range(1, job.n_tasks + 1):
            lin, frequency = self._load_state(job, task)
            rows = lin.rows(frequency)
            J = lin.J[rows]
            # directions and covectors are in the executing task's coordinates
            c = self.column_scale(lin.active, lin.sizes, frequency)
            if job.action == "jvp":
                if job.direction_set is not None:
                    (dv,) = self._direction_rows(job, lin, frequency)
                else:
                    dv = self._direction(job, lin, task)
                values = np.zeros(lin.space.size, dtype=np.complex128)
                values[rows] = J @ (c * dv)
                DataVector(values, lin.space).write_objective_vector(
                    job.objective_vector_file(task),
                    state_fingerprint=lin.state_fingerprint,
                    term_layout=lin.space.term_layouts(frequency=frequency),
                    **self._vector_options(),
                )
            elif job.action == "vjp":
                r = self._objective_vector(job, task, lin, frequency)
                self._write_covector(
                    job.covector_file(task),
                    lin,
                    c * np.real(J.conj().T @ r[rows]),
                    frequency=frequency,
                )
            elif (
                job.direction_set is not None
            ):  # one direction set, a covector set per task
                rows = [
                    c * np.real(J.conj().T @ (J @ (c * dv)))
                    for dv in self._direction_rows(job, lin, frequency)
                ]
                parts = [ControlVectorFile.from_packed(row, lin.sizes) for row in rows]
                ControlVectorSetFile(
                    {
                        name: np.stack([part.blocks[name] for part in parts])
                        for name in lin.sizes
                    },
                    control_identity=self.control_identity(lin),
                    state_fingerprint=lin.state_fingerprint,
                    control_registry_fingerprint=lin.control_registry_fingerprint,
                    support={
                        name: self.support_mask(name, size, frequency)
                        for name, size in lin.sizes.items()
                    },
                ).write(job.covector_set_file(task))
            elif job.directions is not None:  # one normal job, several directions
                for output, direction in enumerate(job.directions):
                    dv = self._direction(job, lin, task, direction)
                    self._write_covector(
                        job.covector_file(task, output=output),
                        lin,
                        c * np.real(J.conj().T @ (J @ (c * dv))),
                        frequency=frequency,
                    )
            else:  # normal
                dv = self._direction(job, lin, task)
                self._write_covector(
                    job.covector_file(task),
                    lin,
                    c * np.real(J.conj().T @ (J @ (c * dv))),
                    frequency=frequency,
                )
            if job.objective is not None:
                residual = J @ lin.m - lin.d[rows]
                self._write_report(job, task, lin, frequency, residual)

    def _postprocess(self, job: Any) -> None:
        """Emulate ``--smooth``: weighted sum at the stem, ``_raw`` beside it."""

        if isinstance(job, RegularizationJob):
            self._postprocess_regularization(job)
            return
        if isinstance(job, SmoothJob):
            self._postprocess_smooth(job)
            return
        if isinstance(job, ControlGradientJob):
            raise NotImplementedError(
                f"{type(self).__name__} does not postprocess control gradient jobs"
            )
        if isinstance(job, ImageKernelJob):
            self._aggregate_images(job)
            return
        if getattr(job, "regularization", None) is not None:
            self._postprocess_job_regularization(job)
            return
        if not job.requires_postprocess():
            raise ValueError("postprocess requires a smoothing configuration")
        weights = (
            np.ones(job.n_tasks) if job.weights is None else np.asarray(job.weights)
        )
        total: Optional[ControlVectorFile] = None
        blocks: Dict[str, np.ndarray] = {}
        for task in range(1, job.n_tasks + 1):
            path = job.covector_file(task)
            if not path.is_file():
                raise FileNotFoundError(f"missing covector part {path}")
            part = ControlVectorFile.read(path, native=False)
            if total is None:
                total = part
                blocks = {k: weights[task - 1] * v for k, v in part.blocks.items()}
            else:
                for name, values in part.blocks.items():
                    blocks[name] = blocks[name] + weights[task - 1] * values
        assert total is not None
        aggregate = ControlVectorFile(
            blocks,
            state_fingerprint=total.state_fingerprint,
            control_registry_fingerprint=total.control_registry_fingerprint,
            support={
                name: np.logical_and.reduce(
                    [self.support_mask(name, v.size, f) for f in job.f_list]
                )
                for name, v in blocks.items()
            },
        )
        aggregate.write(job.covector_file(raw=True))
        aggregate.write(job.covector_file())

    # -- images ---------------------------------------------------------------

    @staticmethod
    def image_values(grid: CartesianGrid, index: int, frequency: Any) -> np.ndarray:
        """Return the flat (first axis fastest) image ``index`` at ``frequency``.

        ``(index + 1) * (1 + Re f) * prod_k cos(pi * s_k)`` with ``s_k`` the
        normalized coordinate along axis ``k``; the flat order matches
        Sauce's ``reshape(n_grid[::-1])`` convention read by ``ImageSet``.
        """

        axes = [
            np.linspace(float(x0), float(x1), int(n))
            for x0, x1, n in zip(grid.x0, grid.x1, grid.n)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        values = np.full(tuple(int(n) for n in grid.n), float(index + 1))
        values *= 1.0 + float(complex(frequency).real)
        for axis, coords in zip(mesh, axes):
            span = coords[-1] - coords[0]
            if span == 0.0:
                continue
            values = values * np.cos(np.pi * (axis - coords[0]) / span)
        return np.asarray(values, dtype=np.float64).reshape(-1, order="F")

    def _image_relative(self, job: ImageKernelJob, path: Path) -> str:
        root = Path(job._result_path).resolve()
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError as exc:
            raise NotImplementedError(
                f"the fake site commits images under {root} only; got {path}"
            ) from exc

    def _fingerprints(self, job: Any) -> Dict[str, str]:
        digests = job._artifact_contract_fingerprints()
        if digests is None:
            return {key: _ZERO_DIGEST for key in ("job", "simulation", "outputs")}
        return {key: str(digests[key]) for key in ("job", "simulation", "outputs")}

    def _image_record(self, job: ImageKernelJob, path: Path) -> Dict[str, Any]:
        return {
            "id": "image",
            "role": "image",
            "representation": "hdf5",
            "schema": FAKE_IMAGE_SCHEMA,
            "path": self._image_relative(job, path),
            "retention": "durable",
            "bytes": int(path.stat().st_size),
        }

    def _write_image(
        self,
        job: ImageKernelJob,
        path: Path,
        images: Mapping[str, np.ndarray],
        frequency: Optional[Any],
    ) -> None:
        grid = job.grid
        path.parent.mkdir(parents=True, exist_ok=True)
        strings = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as h5:
            if frequency is not None:
                h5.create_dataset("frequency", data=float(complex(frequency).real))
            group = h5.create_group("image/raw")
            group.create_dataset(
                "properties", data=np.array(list(images), dtype=strings)
            )
            for name, values in images.items():
                dataset = group.create_dataset(name, data=np.asarray(values))
                dataset.attrs["x0"] = np.asarray(grid.x0, dtype=np.float64)
                dataset.attrs["x1"] = np.asarray(grid.x1, dtype=np.float64)
                dataset.attrs["n_grid"] = np.asarray(grid.n, dtype=np.int64)
                dataset.attrs["dims"] = np.array(list(grid.dims), dtype=strings)

    def _execute_images(self, job: ImageKernelJob) -> None:
        if job.workflow != "rtm":
            raise NotImplementedError(
                f"{type(self).__name__} executes rtm image kernels only"
            )
        fingerprints = self._fingerprints(job)
        for task in range(1, job.n_tasks + 1):
            frequency = complex(job.f_list[task - 1])
            path = job.save_path / f"image_{task}.h5"
            self._write_image(
                job,
                path,
                {
                    name: self.image_values(job.grid, index, frequency)
                    for index, name in enumerate(job.images)
                },
                frequency,
            )
            result = task_result_path(job._result_path, task)
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(
                json.dumps(
                    {
                        "schema": ARTIFACT_CONTRACT_VERSION,
                        "partition": {
                            "task": task,
                            "task_count": job.n_tasks,
                            "frequency": {
                                "real": frequency.real,
                                "imag": frequency.imag,
                            },
                        },
                        "fingerprints": fingerprints,
                        "status": {"state": "success", "code": 0},
                        "artifacts": [self._image_record(job, path)],
                    },
                    indent=2,
                )
            )
        self._aggregate_images(job)

    def _aggregate_images(self, job: ImageKernelJob) -> None:
        """Stack the per-task images (weighted sum) and commit ``smooth``."""

        weights = (
            np.ones(job.n_tasks) if job.weights is None else np.asarray(job.weights)
        )
        stacked: Dict[str, np.ndarray] = {}
        for task in range(1, job.n_tasks + 1):
            path = job.save_path / f"image_{task}.h5"
            if not path.is_file():
                raise FileNotFoundError(f"missing image part {path}")
            with h5py.File(path, "r") as h5:
                group = h5["image/raw"]
                for name in job.images:
                    values = np.asarray(group[name][()], dtype=np.float64)
                    stacked[name] = stacked.get(name, 0.0) + weights[task - 1] * values
        aggregate = job.save_path / "image.h5"
        self._write_image(job, aggregate, stacked, None)
        result = operation_result_path(job._result_path, "smooth")
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(
            json.dumps(
                {
                    "schema": OPERATION_CONTRACT_VERSION,
                    "operation": {"name": "smooth", "generation": f"fake:{job.name}"},
                    "fingerprints": self._fingerprints(job),
                    "status": {"state": "success", "code": 0},
                    "artifacts": [self._image_record(job, aggregate)],
                },
                indent=2,
            )
        )

    # -- explicit-vector smoothing --------------------------------------------

    def _postprocess_regularization(self, job):
        """Model callback fixture: native numerics are covered by compiled probes.

        Use a diagonal convex energy so constrained proximal orchestration has
        an independent exact answer, including full frozen coefficients.
        """
        source = ControlVectorFile.read(job.input_vector, native=True)
        if job.operation == "prepare":
            context = {
                name: {
                    "fractional_scale": job.fractional_scales.get(name, 1.0),
                    "identity": source.control_spaces.get(
                        name, f"fake-native-{name}-{len(v)}"
                    ),
                    "amplitude": (
                        max(1.0, float(np.max(np.abs(v))))
                        if job.smoothing.normalize_amplitude
                        and name not in job.fractional_scales
                        else 1.0
                    ),
                }
                for name, v in source.blocks.items()
            }
            job.context.write_text(json.dumps(context))
        else:
            context = json.loads(job.context.read_text())
        alpha = 0.1 if job.smoothing.alpha is None else job.smoothing.alpha
        blocks = dict(source.blocks)
        value = 0.0
        for name, v in blocks.items():
            if job.operation in {"mass", "mass_inverse", "mass_diagonal"}:
                # Nonuniform SPD surrogate; different support sizes matter.
                matrix = np.diag(np.linspace(0.5, 2.0, len(v)))
                if len(v) > 1:
                    matrix += np.diag(np.full(len(v) - 1, 0.05), 1)
                    matrix += np.diag(np.full(len(v) - 1, 0.05), -1)
                if job.operation == "mass_diagonal":
                    blocks[name] = matrix.diagonal().copy()
                else:
                    blocks[name] = (
                        matrix @ v
                        if job.operation == "mass"
                        else np.linalg.solve(matrix, v)
                    )
                continue
            a = context[name]["amplitude"]
            weight = np.sqrt(alpha) * a if job.smoothing.kind == "tv" else alpha
            scale = context[name].get("fractional_scale", 1.0)
            weight /= scale if job.smoothing.kind == "tv" else scale**2
            if job.operation == "proximal":
                metric, lower, upper = (
                    ControlVectorFile.read(job.regularization_inputs[k], native=True)[
                        name
                    ]
                    for k in ("metric", "lower", "upper")
                )
                v = (
                    np.sign(v) * np.maximum(np.abs(v) - job.tau * weight / metric, 0.0)
                    if job.smoothing.kind == "tv"
                    else v / (1.0 + job.tau * weight / metric)
                )
                v = np.clip(v, lower, upper)
                blocks[name] = v
            if job.operation == "gradient":
                blocks[name] = weight * v
            if job.operation == "diagonal":
                blocks[name] = np.full_like(v, weight)
            value += weight * float(
                np.abs(v).sum() if job.smoothing.kind == "tv" else 0.5 * (v @ v)
            )
        ControlVectorFile(blocks, native=True).write(job.gradient_file())
        job.result.write_text(
            json.dumps(
                {
                    "schema": "fs-control-regularization-result-1",
                    "value": value,
                    "converged": True,
                }
            )
        )

    def _postprocess_job_regularization(self, job: FWIOperatorJob) -> None:
        """Emulate a normal job's batched Tikhonov ``gradient`` postprocess.

        Uses the same diagonal energy as :meth:`_postprocess_regularization`.
        """

        request = job.regularization
        assert request is not None and request["operation"] == "gradient"
        context = json.loads(Path(request["context"]).read_text())
        alpha = request.get("alpha", 0.1)
        value = 0.0
        for source, output in zip(request["inputs"], request["outputs"]):
            vector = ControlVectorFile.read(source, native=True)
            blocks = {
                name: alpha * v / context[name].get("fractional_scale", 1.0) ** 2
                for name, v in vector.blocks.items()
            }
            value += sum(
                0.5 * float(v @ blocks[name]) for name, v in vector.blocks.items()
            )
            ControlVectorFile(blocks, native=True).write(output)
        Path(request["result"]).write_text(
            json.dumps(
                {
                    "schema": "fs-control-regularization-result-1",
                    "value": value,
                    "converged": True,
                }
            )
        )

    def _postprocess_smooth(self, job: SmoothJob) -> None:
        """Copy ``control_sensitivities.input`` to ``gradient`` (identity)."""

        if job.input_vector is None:
            raise NotImplementedError(
                f"{type(self).__name__} smooths explicit input vectors only"
            )
        source = ControlVectorFile.read(job.input_vector, native=True)
        smoothed = ControlVectorFile(dict(source.blocks), native=True)
        smoothed.write(job.gradient_file(raw=True))
        smoothed.write(job.gradient_file())

    # -- inputs ---------------------------------------------------------------

    def _sizes(
        self, active: Sequence[str], sizes: Optional[Mapping[str, int]]
    ) -> Dict[str, int]:
        table = dict(self.block_sizes)
        if sizes is not None:
            table.update(
                {qualified_block_name(k): int(v) for k, v in dict(sizes).items()}
            )
        missing = [
            qualified_block_name(name)
            for name in active
            if qualified_block_name(name) not in table
        ]
        if missing:
            raise ValueError(f"unknown block sizes for {', '.join(missing)}")
        return {
            qualified_block_name(name): table[qualified_block_name(name)]
            for name in active
        }

    def _coefficients(
        self,
        vector: Union[ControlVectorFile, ControlStateFile, np.ndarray],
        active: Optional[Sequence[str]],
        sizes: Optional[Mapping[str, int]],
    ) -> Tuple[List[str], Dict[str, int], np.ndarray]:
        if isinstance(vector, ControlVectorFile):
            names = list(vector.names) if active is None else list(active)
            table = {qualified_block_name(n): int(vector[n].size) for n in names}
            return names, table, vector.pack(names)
        if isinstance(vector, ControlStateFile):
            if active is None:
                raise ValueError("forward with a control state requires active")
            names = list(active)
            table = {qualified_block_name(n): int(vector[n].size) for n in names}
            # mechanism blocks with /scaling become the normalized coordinate
            parts = [
                vector[n]
                * (
                    vector.scaling[qualified_block_name(n)] / self.mechanism_scaling
                    if qualified_block_name(n) in vector.scaling
                    else 1.0
                )
                for n in names
            ]
            return names, table, np.concatenate(parts)
        if active is None:
            raise ValueError("forward with a packed array requires active")
        names = list(active)
        table = self._sizes(names, sizes)
        m = np.asarray(vector, dtype=np.float64).reshape(-1)
        if m.size != sum(table.values()):
            raise ValueError("packed vector size does not match the active blocks")
        return names, table, m

    def _baseline(self, job: FWIOperatorJob) -> ControlStateFile:
        """Return the registry baseline a job runs at (``controls.state`` or authored).

        Mechanism blocks are returned in the normalized physical coordinate
        (``physical / mechanism_scaling``, ``/scaling = mechanism_scaling``);
        :meth:`task_export` gives a task's coordinates.  Like Sauce, an
        imported block with ``/scaling`` keeps its physical strength
        (``stored * scaling``) and one without is read in the executing
        task's coordinates (which must then agree across the job's tasks).
        """

        active = [qualified_block_name(name) for name in job.active or ()]
        if job.control_state is not None:
            state = ControlStateFile.read(job.control_state)
            missing = [name for name in active if name not in state.names]
            if missing:
                raise ValueError(
                    f"controls.state lacks active block(s) {', '.join(missing)}"
                )
            for name in active:
                expected = self.block_sizes.get(name)
                if expected is not None and expected != state[name].size:
                    raise ValueError(
                        f"controls.state block {name!r} has {state[name].size} "
                        f"DOFs; the fake site expects {expected}"
                    )
            blocks = dict(state.blocks)
            mechanisms = [n for n in blocks if n.endswith(".mechanism")]
            for name in mechanisms:
                stored = state.scaling.get(name)
                if stored is None:
                    scales = {self.mechanism_scale(f) for f in job.f_list}
                    if len(scales) != 1:
                        raise ValueError(
                            f"controls.state block {name!r} has no /scaling; its "
                            "coordinates differ between the job's tasks"
                        )
                    stored = scales.pop()
                blocks[name] = blocks[name] * (stored / self.mechanism_scaling)
            return ControlStateFile(
                blocks,
                scaling={n: self.mechanism_scaling for n in mechanisms},
                scaling_units={
                    n: state.scaling_units.get(n, self.mechanism_units)
                    for n in mechanisms
                },
            )
        baselines = self._simulation_baselines(job.simulation)
        for name, values in self._source_baselines(job.simulation).items():
            baselines.setdefault(name, values)
        for name, size in self.block_sizes.items():
            baselines.setdefault(name, np.zeros(size))
        for name in active:
            if name not in baselines:
                raise ValueError(
                    f"no controls.state and no block size for {name!r}; pass "
                    "block_sizes to FakeImagingSite"
                )
        mechanisms = [n for n in baselines if n.endswith(".mechanism")]
        return ControlStateFile(
            baselines,
            scaling={n: self.mechanism_scaling for n in mechanisms},
            scaling_units={n: self.mechanism_units for n in mechanisms},
        )

    def _source_baselines(self, simulation: Any) -> Dict[str, np.ndarray]:
        """Return Sauce's registry baseline of every physical source's blocks.

        Positions are the acquisition coordinates converted to metres (from
        the points' authored units, like Sauce), signatures ``1 + 0j``,
        ``signature_df`` zero and mechanisms the nonzero normalized
        coordinates ``mechanism_baseline * source_id`` per component (real, so
        one phase), which only a ``state_output`` reveals.
        """

        from frequensolve.imaging.controls import (
            _mechanism_components,
            source_metres_per_unit,
        )

        acquisition = getattr(simulation, "acquisition", None)
        try:
            coords = np.asarray(acquisition.source_point_coords(), dtype=np.float64)
            kind = str(acquisition.source_geometry.kind)
            factors = source_metres_per_unit(simulation)
        except Exception:  # no locally known point sources
            return {}
        if coords.ndim != 2 or not coords.size:
            return {}
        if factors is not None and factors.size == coords.shape[0]:
            coords = coords * factors[:, None]
        dimension = int(getattr(simulation, "dimension", coords.shape[1]))
        try:
            components = _mechanism_components(kind, dimension)
        except ValueError:
            components = 0
        baselines: Dict[str, np.ndarray] = {}
        for source_id in range(1, coords.shape[0] + 1):
            prefix = f"source.{source_id}"
            baselines[f"{prefix}.position"] = coords[source_id - 1, :dimension]
            if components:
                mechanism = np.zeros(2 * components)
                mechanism[0::2] = self.mechanism_baseline * source_id
                baselines[f"{prefix}.mechanism"] = mechanism
            baselines[f"{prefix}.signature"] = np.array([1.0, 0.0])
            baselines[f"{prefix}.signature_df"] = np.zeros(2)
        return baselines

    @staticmethod
    def _simulation_baselines(simulation: Any) -> Dict[str, np.ndarray]:
        """Return ``model.<id> -> authored coefficients`` of the installed controls.

        Mirrors Sauce, whose registry baseline covers every parameterized
        property and controlled rbf surface of the simulation, in the units
        the coefficients are written in (a bare reference's registered units).
        """

        from itertools import chain

        from frequensolve.imaging.controls import _model_coefficient_factor
        from frequensolve.model.parameterization import ParameterizedProperty
        from frequensolve.units import simulation_unit_defaults

        baselines: Dict[str, np.ndarray] = {}
        model = getattr(simulation, "model", None)
        defaults = simulation_unit_defaults(simulation)
        for subdomain in getattr(model, "subdomains", None) or []:
            for name, prop in chain(
                subdomain.properties.items(), getattr(subdomain, "fields", {}).items()
            ):
                if isinstance(prop, ParameterizedProperty):
                    coefficients = prop.control.coefficients
                    factor = _model_coefficient_factor(
                        name, prop.reference, prop.transform, defaults
                    )
                    baselines[f"model.{prop.id}"] = (
                        np.zeros(prop.control.size)
                        if coefficients is None
                        else np.asarray(coefficients, dtype=np.float64).reshape(-1)
                        / factor
                    )
        for surface in getattr(model, "implicit_surfaces", None) or []:
            control = getattr(surface, "control", None)
            if control is not None:
                baselines[f"model.{control.id}"] = np.asarray(
                    surface.coefficients, dtype=np.float64
                ).reshape(-1)
        return baselines

    @staticmethod
    def control_identity(lin: FakeLinearization) -> str:
        """Return the fake frequency-independent control identity of ``lin``."""

        return _sha256({"control_identity": lin.state_fingerprint})

    def _direction_rows(
        self, job: FWIOperatorJob, lin: FakeLinearization, frequency: Any
    ) -> List[np.ndarray]:
        """Read every row of ``direction_set`` in the executing task's coordinates."""

        if not self.emits_control_identity:
            raise ValueError("this fake solver predates direction sets")
        vectors = ControlVectorSetFile.read(job.direction_set)
        if vectors.control_identity != self.control_identity(lin):
            raise ValueError("direction set control identity mismatch")
        self.direction_set_rows[job.name] = vectors.n_vectors
        rows = []
        for index in range(vectors.n_vectors):
            vector = vectors.vector(index)
            for name, stored in vectors.scaling.items():
                if name.endswith(".mechanism"):
                    vector.blocks[name] = vector.blocks[name] * (
                        stored / self.mechanism_scale(frequency)
                    )
            dv = vector.pack(lin.active)
            if dv.size != lin.J.shape[1]:
                raise ValueError("direction size does not match the active subspace")
            rows.append(dv)
        return rows

    def _direction(
        self,
        job: FWIOperatorJob,
        lin: FakeLinearization,
        task: int,
        stem: Optional[Path] = None,
    ) -> np.ndarray:
        stem = job.direction if stem is None else stem
        if stem is None:
            raise ValueError(f"action {job.action!r} requires a direction")
        path = job.task_input(stem, task)
        vector = ControlVectorFile.read(path, native=False)
        self._check_binding(vector, lin, path)
        dv = vector.pack(lin.active)
        if dv.size != lin.J.shape[1]:
            raise ValueError("direction size does not match the active subspace")
        return dv

    def _vector_options(self) -> Dict[str, Any]:
        """Return the ``write_objective_vector`` format Sauce uses for its state."""

        schema = _VECTOR_SCHEMAS[self.state_schema]
        if schema == "fs-objective-vector-3":
            return {"schema": schema, "n_ranks": self.n_ranks}
        return {"schema": schema, "dtype": self.state_dtype}

    def _objective_vector(
        self,
        job: FWIOperatorJob,
        task: int,
        lin: FakeLinearization,
        frequency: Any,
    ) -> np.ndarray:
        if job.objective_vector is None:
            raise ValueError("vjp requires an objective_vector input")
        path = job.task_input(job.objective_vector, task)
        state = self._load_state_payload(job, task)
        expected = _VECTOR_SCHEMAS[state["schema"]]
        schema = json.loads(path.read_text()).get("schema")
        if schema != expected:
            raise ValueError(
                f"objective vector {path} is {schema!r}; the state reads {expected!r}"
            )
        return DataVector.read_objective_vector(
            path,
            lin.space,
            frequency=frequency,
            state_fingerprint=lin.state_fingerprint,
        ).values

    @staticmethod
    def _check_binding(
        vector: ControlVectorFile, lin: FakeLinearization, path: Path
    ) -> None:
        if vector.state_fingerprint != lin.state_fingerprint:
            raise ValueError(f"{path} belongs to another objective state")
        if vector.control_registry_fingerprint != lin.control_registry_fingerprint:
            raise ValueError(f"{path} belongs to another control registry")

    # -- outputs --------------------------------------------------------------

    def _write_state(
        self,
        job: FWIOperatorJob,
        task: int,
        lin: FakeLinearization,
        frequency: Any,
    ) -> None:
        path = job.state_file(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        f = complex(frequency)
        payload = {
            "schema": self.state_schema,
            "state_fingerprint": lin.state_fingerprint,
            "control_registry_fingerprint": lin.control_registry_fingerprint,
            "task": task,
            "frequency": [f.real, f.imag],
            "frequencies": [
                [complex(v).real, complex(v).imag] for v in lin.frequencies
            ],
            "active": list(lin.active),
            "sizes": dict(lin.sizes),
            "m": lin.m.tolist(),
        }
        if self.state_schema == FAKE_STATE_SCHEMA:
            self._write_canonical_state(path, payload, lin, frequency, task)
            return
        payload["partition"] = {
            "n_ranks": self.n_ranks,
            "compatibility": "same_mesh_partition",
        }
        simulated = lin.J @ lin.m
        residual = simulated - lin.d
        payload["shards"] = []
        for rank in range(self.n_ranks):
            shard = path.with_name(f"{path.stem}_rank_{rank}.json")
            cache = shard.with_suffix(".h5")
            terms = []
            with h5py.File(cache, "w") as h5:
                for index, layout in enumerate(
                    lin.space.term_layouts(frequency=frequency)
                ):
                    select = slice(rank, layout.n_global_rows, self.n_ranks)
                    group = h5.create_group(f"terms/{index}")
                    group["row_ids"] = layout.row_ids[select]
                    group["coordinate_keys"] = layout.coordinate_keys[select]
                    group["n_global_rows"] = layout.n_global_rows
                    values = residual[layout.indices[select]]
                    group["objective_residual"] = np.column_stack(
                        (values.real, values.imag)
                    )
                    # The surrogate's residual is simulated - observed (Sauce's
                    # contract is the opposite); record it so readers adapt.
                    group["objective_residual"].attrs[
                        "convention"
                    ] = "simulated_minus_observed"
                    modeled = simulated[layout.indices[select]]
                    group["simulated"] = np.column_stack((modeled.real, modeled.imag))
                    terms.append(
                        {
                            "id": layout.id,
                            "receiver_group": layout.id,
                            "cache": {"file": str(cache), "group": f"/terms/{index}"},
                            "runtime": {},
                        }
                    )
            for term in terms:
                term["runtime"]["cache_fingerprint"] = file_sha256(cache)
            shard.write_text(json.dumps({"terms": terms}))
            payload["shards"].append({"file": str(shard), "sha256": file_sha256(shard)})
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _write_canonical_state(
        self,
        path: Path,
        payload: Dict[str, Any],
        lin: FakeLinearization,
        frequency: Any,
        task: int,
    ) -> None:
        """Write an ``fs-objective-linearization-5`` manifest and its one cache.

        The manifest has every field of the contract; the fake's own surrogate
        data (fingerprints, active blocks, sizes, ``m`` and the frequencies)
        sits under one ``fake`` key. Rows are stored in canonical row-id
        order; every dataset of a term group is identified by its flattened
        ``fs-block-sha256-1`` digest and the term's ``cache_fingerprint``
        hashes those digests, like Sauce. Row values use ``state_dtype``.
        """

        simulated = lin.J @ lin.m
        residual = simulated - lin.d
        cache = path.with_name(f"{path.stem}_cache.h5")
        rows = self.state_dtype
        terms = []
        with h5py.File(cache, "w") as h5:
            for index, layout in enumerate(lin.space.term_layouts(frequency=frequency)):
                n_rhs, n_components, _ = lin.space.segment(layout.id).shape
                count = layout.n_global_rows
                position = layout.row_ids - 1
                keys = np.empty((count, 3), dtype=np.int32)
                keys[position] = layout.coordinate_keys
                datasets: Dict[str, np.ndarray] = {
                    "metadata": np.array(
                        [5, 0, n_rhs, n_components, 1, 0, 0], dtype=np.int32
                    ),
                    "n_global_rows": np.array([count], dtype=np.int64),
                    "metric_weight": np.ones(n_components),
                    "objective_factor": np.ones(n_components, dtype=np.float32),
                    "phase_floor": np.zeros((n_components, n_rhs), dtype=np.float32),
                    "active_mask": np.ones((n_components, n_rhs), dtype=np.int32),
                    "rhs_required": np.ones(n_rhs, dtype=np.int32),
                    "coordinate_keys": keys,
                    "simulated_df": np.zeros((count, 2), dtype=rows),
                    "static_weight": np.ones(count, dtype=rows),
                    "robust_weight": np.ones(count, dtype=rows),
                }
                for name, values in (
                    ("objective_residual", residual),
                    ("simulated", simulated),
                ):
                    packed = np.empty((count, 2), dtype=rows)
                    packed[position, 0] = values[layout.indices].real
                    packed[position, 1] = values[layout.indices].imag
                    datasets[name] = packed
                group = h5.create_group(f"terms/{index}")
                for name, data in datasets.items():
                    group[name] = data
                # The surrogate's residual is simulated - observed (Sauce's
                # contract is the opposite); record it so readers adapt.
                group["objective_residual"].attrs[
                    "convention"
                ] = "simulated_minus_observed"
                digests = {
                    name: flat_block_digest(data) for name, data in datasets.items()
                }
                terms.append(
                    {
                        "id": layout.id,
                        "receiver_group": layout.id,
                        "weight": 1.0,
                        "reduction": "sum",
                        "effective_weight_mass": 1.0,
                        "scale": {
                            "policy": "none",
                            "components": list(lin.space.segment(layout.id).components),
                            "dimensions": ["none"] * n_components,
                            "units": ["1"] * n_components,
                            "values": [1.0] * n_components,
                        },
                        "objective": {"kind": "l2", "delta": 1.0, "c2": 1.0, "nu": 1.0},
                        "comparison": {
                            "kind": "waveform",
                            "derivative_axis": "frequency",
                            "source_derivative": "frozen",
                            "relative_amplitude_floor": 0.0,
                        },
                        "receiver_layout": "dense",
                        "data_metric": {
                            "pairing": "real_hermitian",
                            "components": list(lin.space.segment(layout.id).components),
                            "weights": [1.0] * n_components,
                        },
                        "layout_fingerprint": layout.layout_fingerprint,
                        "cache": {
                            "file": cache.name,
                            "group": f"/terms/{index}",
                            "digests": digests,
                        },
                        "runtime": {
                            "n_rhs": n_rhs,
                            "n_components": n_components,
                            "n_inactive": 0,
                            "n_global_rows": count,
                            "cache_fingerprint": canonical_json_sha256(digests),
                        },
                    }
                )
        f = complex(frequency)
        context = _sha256({"kind": "context", "state": lin.state_fingerprint})
        manifest = {
            "schema": FAKE_STATE_SCHEMA,
            "task": task,
            "frequency_hz": f.real,
            "laplace_damping_hz": f.imag,
            "resolved_context": context,
            "fingerprints": {
                "resolved_context": context,
                "model": lin.state_fingerprint,
                "observations": _ZERO_DIGEST,
                "acquisition": _ZERO_DIGEST,
                "source_signature": "none",
                "preprocessing": _ZERO_DIGEST,
                "objective_terms": _ZERO_DIGEST,
            },
            "runtime": {"n_terms": len(terms)},
            "terms": terms,
            "state_fingerprint": lin.state_fingerprint,
            # Surrogate data Sauce does not write (validators drop this key).
            "fake": {
                key: value
                for key, value in payload.items()
                if key not in {"schema", "state_fingerprint", "task"}
            },
        }
        seal_state_manifest(manifest)
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    @staticmethod
    def _state_path(job: FWIOperatorJob, task: int) -> Path:
        # ``linearize`` writes ``<stem>_<task>``; a derivative action resolves
        # its ``state`` input like Sauce (task sibling first in a multi-task
        # job, the exact path otherwise).
        if job.action == "linearize":
            return job.state_file(task)
        if job.state is None:
            raise ValueError(f"action {job.action!r} requires a state")
        return job.task_input(job.state, task)

    def _load_state_payload(self, job: FWIOperatorJob, task: int) -> Dict[str, Any]:
        path = self._state_path(job, task)
        if not path.is_file():
            raise FileNotFoundError(f"missing objective state {path}")
        data = json.loads(path.read_text())
        if data.get("schema") not in _VECTOR_SCHEMAS:
            raise ValueError(f"{path} is not a fake imaging state")
        return {**data, **data.get("fake", {})}

    def _load_state(
        self, job: FWIOperatorJob, task: int
    ) -> Tuple[FakeLinearization, complex]:
        data = self._load_state_payload(job, task)
        frequency = complex(*data["frequency"])
        expected = complex(job.f_list[task - 1])
        if not np.isclose(frequency, expected):
            raise ValueError(
                f"task {task} frequency {expected} differs from the state's {frequency}"
            )
        if list(job.active or []) != list(data["active"]):
            raise ValueError("job active blocks differ from the state's")
        state_fp = str(data["state_fingerprint"])
        lin = self.linearizations.get(state_fp)
        frequencies = [complex(*pair) for pair in data["frequencies"]]
        if lin is None or list(lin.frequencies) != frequencies:
            # The state fingerprint ignores the task frequencies (like Sauce's
            # per-task fingerprints, one per saved task); rebuild the surrogate
            # over this state's frequencies when a cached one differs.
            J, d, space = self.surrogate(
                job.simulation, data["active"], data["sizes"], frequencies
            )
            lin = FakeLinearization(
                state_fingerprint=state_fp,
                control_registry_fingerprint=str(data["control_registry_fingerprint"]),
                active=tuple(data["active"]),
                # JSON sorted the keys; restore the active block order the
                # packed covectors are split by.
                sizes={str(k): int(data["sizes"][k]) for k in data["active"]},
                frequencies=tuple(frequencies),
                space=space,
                J=J,
                d=d,
                m=np.asarray(data["m"], dtype=np.float64),
            )
            self.linearizations.setdefault(state_fp, lin)
        return lin, frequency

    def _write_report(
        self,
        job: FWIOperatorJob,
        task: int,
        lin: FakeLinearization,
        frequency: Any,
        residual: np.ndarray,
    ) -> None:
        rows = lin.rows(frequency)
        position = {int(row): index for index, row in enumerate(rows)}
        terms = []
        for layout in lin.space.term_layouts(frequency=frequency):
            local = residual[[position[int(i)] for i in layout.indices]]
            raw = float(np.vdot(local, local).real)
            terms.append(
                {
                    "id": layout.id,
                    "raw_sum": raw,
                    "effective_weight_mass": float(local.size),
                    "normalized_value": 0.5 * raw,
                    "weight": 1.0,
                    "weighted_value": 0.5 * raw,
                    "active_samples": int(local.size),
                    "scale": [1.0],
                }
            )
        payload = {
            "schema": "fs-objective-report-1",
            "state_fingerprint": lin.state_fingerprint,
            "total": float(sum(term["weighted_value"] for term in terms)),
            "terms": terms,
            "runtime": {"site": type(self).__name__, "task": task},
        }
        path = job.report_file(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _write_covector(
        self,
        path: Path,
        lin: FakeLinearization,
        packed: np.ndarray,
        *,
        frequency: Any = None,
    ) -> None:
        vector = ControlVectorFile.from_packed(
            packed,
            lin.sizes,
            state_fingerprint=lin.state_fingerprint,
            control_registry_fingerprint=lin.control_registry_fingerprint,
        )
        vector.support = {
            name: self.support_mask(name, size, frequency)
            for name, size in lin.sizes.items()
        }
        if self.emits_control_identity:
            vector.control_identity = self.control_identity(lin)
        vector.write(path)

    def _write_manifest(
        self,
        job: FWIOperatorJob,
        lin: FakeLinearization,
        baseline: ControlStateFile,
        path: Path,
    ) -> None:
        blocks = []
        offset = 1
        active_offsets = [0] * len(baseline.names)
        active_ids = []
        active_offset = 1
        for block_id, name in enumerate(baseline.names, start=1):
            size = int(baseline[name].size)
            blocks.append(
                {
                    "id": block_id,
                    "name": name,
                    "binding": [1, block_id, 1],
                    "layout": [offset, size, 1, 1],
                    "units": "1",
                    "actions": 3,
                    "transform": 1,
                    "scaling": [1.0, 0.0, 1.0, 0.0],
                    "basis_identity": f"fake:{name}",
                    "distributed": False,
                }
            )
            offset += size
        for name in lin.active:
            block_id = list(baseline.names).index(name) + 1
            active_ids.append(block_id)
            active_offsets[block_id - 1] = active_offset
            active_offset += lin.sizes[name]
        values = np.concatenate([baseline[name] for name in baseline.names])
        payload = {
            "schema": "fs-control-registry-1",
            "fingerprint": lin.control_registry_fingerprint,
            "packing": "real_interleaved",
            "pairing": "real_euclidean",
            "coordinates": [0.0] * int(values.size),
            "values": values.tolist(),
            "active_blocks": active_ids,
            "active_offsets": active_offsets,
            "blocks": blocks,
            "descriptor_rank": 0,
            "n_ranks": self.n_ranks,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# shared simulation fixture
# ---------------------------------------------------------------------------


def layered_simulation(
    project_path: Path,
    *,
    name: str = "shelf",
    sources: int = 2,
    receivers: int = 3,
    groups: Sequence[str] = ("surface",),
    save: bool = True,
    source_units: Optional[str] = "m",
) -> Any:
    """Return a saved 2D acoustic layered ``SeismicSimulation`` for imaging tests.

    The model has a ``water`` layer over a ``sediment`` layer (named
    subdomains for :class:`~frequensolve.imaging.controls.DepthProfile`), an
    rbf ``salt_top`` surface, ``sources`` scalar point sources and one
    hydrophone receiver group per name in ``groups``.  The source points
    declare ``source_units`` (``None``: the default length).
    """

    from frequensolve.model import LayeredModel
    from frequensolve.model.implicit_geometry import RBFSurface
    from frequensolve.seismic.acquisition import Acquisition
    from frequensolve.seismic.receivers import ReceiverComponent, ReceiverNode
    from frequensolve.seismic.sources import SourceGeometry
    from frequensolve.simulation.simulation import SeismicSimulation

    model = LayeredModel(name=name, dimension=2, x_limits=[0.0, 4000.0])
    model.add_surface(0.0, name="top")
    model.add_layer(
        name="water", physics="acoustic", properties={"vp": 1500.0, "rho": 1000.0}
    )
    model.add_surface(200.0, name="seabed")
    model.add_layer(
        name="sediment", physics="acoustic", properties={"vp": 1900.0, "rho": 2000.0}
    )
    model.add_surface(1500.0, name="bottom")
    model += RBFSurface(
        name="salt_top",
        support_radius=800.0,
        centers=[[1000.0, 900.0], [2000.0, 900.0], [3000.0, 900.0]],
        coefficients=[-100.0, -200.0, -100.0],
        bias=50.0,
    )
    coords = [[1000.0 * (i + 1), 10.0] for i in range(sources)]
    acquisition = Acquisition(
        source_geometry=SourceGeometry.points(
            kind="scalar", coords=coords, units=source_units
        )
    )
    for group in groups:
        device = ReceiverNode(
            name=f"{group}_hydrophone",
            components=[ReceiverComponent(name="p", field="pressure")],
        )
        acquisition.add_receiver_group(
            name=group,
            device=device,
            coords=np.array([[x, 20.0] for x in np.linspace(500.0, 3500.0, receivers)]),
        )
    simulation = SeismicSimulation(
        name=name,
        physics="acoustic",
        dimension=2,
        project_path=project_path,
        model=model,
        acquisition=acquisition,
    )
    if save:
        simulation.save()
    return simulation
