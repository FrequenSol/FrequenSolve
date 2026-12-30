# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Full-domain wave meshes held fixed across an optimization stage."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._backend import fingerprint
from .controls import ControlVector
from .data import DataSpace, DataVector
from .jobs import FWIOperatorJob
from .joint import Composable
from .problem import ImagingProblem, _MisfitPayload
from .time_lapse import DoubleDifference, SurveyVintage


@dataclass(frozen=True)
class _Frequency:
    stage: Any
    mesh: Any

    @property
    def identity(self) -> dict[str, Any]:
        return self.mesh.identity

    def inputs(self) -> dict[str, Any]:
        return dict(pml_stage=self.stage, stage_mesh=self.mesh)


def _check_problem(problem: Any) -> None:
    if (
        problem.patches is not None
        or problem._shared.wave_mesh is not None
        or problem._pml_stage is not None
    ):
        raise ValueError("Start from a full-domain, unfrozen problem")
    if not problem.frequencies or len(set(problem.frequencies)) != len(
        problem.frequencies
    ):
        raise ValueError("Expected distinct physical frequencies")
    if not problem.full_space.resolved or any(
        b.kind not in ("grid", "profile") or b.complex
        for b in problem.full_space.resolved_blocks
    ):
        raise ValueError(
            "Fixed wave meshes currently require real grid or profile material controls"
        )
    if problem.smoothing is not None or problem.kernel_derivative is not None:
        raise ValueError(
            "Use independent waveform terms and apply regularization once outside the band"
        )


@dataclass(frozen=True)
class WaveMeshBand(Composable):
    """Capture once and replay one full-domain native hp hierarchy per frequency.

    Choose a representative resolution-demanding reference in the problem's
    active coordinates. A frozen mesh guarantees a common discretization,
    not adequacy outside the validated model range. Start a new stage on
    changes to support, acquisition, geometry, controls or resolution.
    Individual frequency views are ordinary ImagingProblem instances.
    """

    problems: tuple[ImagingProblem, ...]
    directory: Path
    identity: str
    data_space: DataSpace

    def _terms(self) -> tuple[tuple[float, ImagingProblem], ...]:
        """Compose the pinned frequency views, preserving their weights and meshes."""
        return tuple((1.0, p) for p in self.problems)

    @property
    def space(self) -> Any:
        return self.problems[0].space

    @classmethod
    def capture(
        cls, problem: Any, directory: Any, *, reference: Any = None
    ) -> WaveMeshBand:
        """Publish the index last. Failed captures cannot be reopened as a band."""
        from frequensolve.mesh._stage_snapshot import (
            PatchStageSnapshot,
            _digest,
            _write_json,
        )
        from frequensolve.simulation.jobs._patches import PatchPreparationJob
        from frequensolve.simulation.simulation import BaseSimulation

        _check_problem(problem)
        dest = Path(directory).resolve()
        dest.mkdir(parents=True, exist_ok=False)
        problem._require_state()
        if problem._shared.baseline is None:
            problem._discover_registry()
        state = problem._complete_state_file(problem._state_at(reference))
        # A previous inline trial may still be installed in the working
        # simulation. The mesh reference belongs in controls.state alone.
        if problem._shared.installed is not None:
            problem._sync_simulation(problem._shared.authored)
        inventory = PatchPreparationJob(
            problem.backend.job_name("wave_inventory"),
            problem.simulation,
            problem.frequencies,
            {"units": "m"},
        )
        problem.backend.run(inventory, check=True)
        stage = PatchStageSnapshot.publish(
            dest / "inputs",
            problem.simulation,
            state,
            inventory,
            name="full_domain",
            frequencies=problem.frequencies,
        )
        simulation = BaseSimulation.load(
            stage.simulation_file, project_path=stage.manifest.parent
        )
        ids = []
        for i, f in enumerate(problem.frequencies):
            job = FWIOperatorJob(
                problem.backend.job_name("wave_capture"),
                simulation,
                [f],
                action="linearize",
                active=list(problem.space.blocks),
                misfit=problem._misfit_payload,
                control_state=stage.control_state,
                pml_stage=stage,
                stage_mesh="capture",
                state="unused.json",
                sensitivity_quadrature=problem._shared.sensitivity_quadrature,
                gram_derivative=problem._shared.gram_derivative,
            )
            problem.backend.run(job, check=True)
            paths = list(
                Path(job._result_path).glob("_fs_run/tasks/*/stage_mesh/manifest.json")
            )
            if len(paths) != 1:
                raise ValueError("Expected one native mesh capture")
            mesh = stage.publish_mesh(paths[0], dest / f"frequency_{i}")
            ids.append(mesh.identity)
        index = dest / "band.json"
        temporary = dest / ".band.tmp"
        _write_json(
            temporary,
            dict(
                schema="wave-mesh-band-1",
                stage=stage.identity,
                problem=fingerprint(**problem.identity()),
                meshes=ids,
            ),
        )
        temporary.rename(index)
        return cls.open(problem, dest, identity=_digest(index))

    @classmethod
    def open(cls, problem: Any, directory: Any, *, identity: Any) -> WaveMeshBand:
        """Reopen using a separately retained digest and the same survey definition."""
        from frequensolve.mesh._stage_mesh import PatchStageMesh
        from frequensolve.mesh._stage_snapshot import PatchStageSnapshot, _digest
        from frequensolve.simulation.simulation import BaseSimulation

        _check_problem(problem)
        problem._require_state()
        dest = Path(directory).resolve()
        index = dest / "band.json"
        if _digest(index) != identity:
            raise ValueError("Wave mesh band digest mismatch")
        meta = json.loads(index.read_text())
        if (
            meta["schema"] != "wave-mesh-band-1"
            or meta["problem"] != fingerprint(**problem.identity())
            or len(meta["meshes"]) != len(problem.frequencies)
        ):
            raise ValueError("Wave mesh band and imaging problem differ")
        stage = PatchStageSnapshot.read(
            dest / "inputs/manifest.json", identity=meta["stage"]
        )
        sim = BaseSimulation.load(
            stage.simulation_file, project_path=stage.manifest.parent
        )
        if problem._shared.baseline is None:
            problem._discover_registry()
        views = []
        for i, f in enumerate(problem.frequencies):
            mesh = PatchStageMesh.read(
                dest / f"frequency_{i}/manifest.json",
                identity=meta["meshes"][i],
                stage=stage,
            )
            actual = complex(
                *json.loads(mesh.manifest.read_text())["context"]["frequency_hz"]
            )
            if actual != complex(f):
                raise ValueError("Reordered frequency mesh")
            view = problem.restrict([f])
            view._shared = copy.copy(problem._shared)
            view._shared.simulation = sim
            view._shared.wave_mesh = _Frequency(stage, mesh)
            views.append(view)
        return cls(tuple(views), dest, identity, problem.data_space)

    def restrict(self, frequencies: Any, *, weights: Any = None) -> WaveMeshBand:
        """Select exact Fourier/Laplace pairs in stage order without recapture.

        Each optional weight replaces the objective multiplier for that
        frequency, including its gradient and normal. Keep the capture digest
        and record the actual stage separately when checkpointing.
        """
        requested = tuple(frequencies)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("Expected a nonempty sequence of distinct frequencies")
        available = dict(zip(self.data_space.frequencies, self.problems, strict=True))
        if any(f not in available for f in requested):
            raise ValueError(
                "Requested Fourier/Laplace pair absent from captured survey"
            )
        views = tuple(available[f] for f in requested)
        if weights is not None:
            w = np.asarray(weights)
            if w.shape != (len(views),) or w.dtype.kind not in "iuf":
                raise ValueError("Expected a real objective multiplier per frequency")
            views = tuple(
                p.restrict(weights=[float(v)]) for p, v in zip(views, w, strict=True)
            )
        space = DataSpace(requested, self.data_space.segments, self.data_space.dtype)
        return WaveMeshBand(views, self.directory, self.identity, space)

    def double_difference(
        self,
        baseline: SurveyVintage,
        monitor: SurveyVintage,
        *,
        baseline_controls: Any,
        store: Path,
        weights: Any = None,
        max_relative_roundoff: float = 1e-5,
        batch_bytes: int = 64 * 1024**2,
    ) -> tuple[WaveMeshBand, DoubleDifference]:
        """Bind a fused matched-survey objective on the captured meshes.

        Evaluate the reference on these same meshes and write a fresh native
        trace store with the effective targets. The input band is unchanged.
        Residual multipliers replace previous loss and frequency weights.
        The returned objective gives a full-precision reference for checks.
        """
        store = Path(store).resolve()
        if store.exists():
            raise FileExistsError("Use a fresh trace store for each objective")
        baseline.check_match(monitor)
        if baseline.data.space != self.data_space:
            raise ValueError("The survey layout does not match the wave mesh band")
        sim = self.problems[0].simulation
        if baseline.acquisition_id != SurveyVintage.inline_acquisition_id(sim):
            raise ValueError("Acquisition differs from captured survey")
        if any(
            p.sensitivity_quadrature != "wavefield" or p.gram_derivative != "total"
            for p in self.problems
        ):
            raise ValueError(
                "Use wavefield sensitivities and the total Gram derivative"
            )
        reference = self.linearize(baseline_controls, gradient=False).simulated()
        predicted = SurveyVintage(reference, baseline.acquisition_id, baseline.units)
        dd = DoubleDifference(baseline, monitor, predicted, weights=weights)
        data, observed, misfit = dd._native_target(sim, store, max_relative_roundoff)
        dd._write_target(data, store, batch_bytes)
        # Absolute store locators allow the pinned simulation to live under
        # the snapshot root. Keep solver state, control masks and job naming.
        groups = list(observed.resolve(sim))
        views = []
        for parent in self.problems:
            view = parent.restrict(misfit=misfit, weights=None)
            shared = view._shared = copy.copy(parent._shared)
            shared.observed_source = shared.observed_data = observed
            shared.groups = groups
            shared.misfit = misfit
            shared.misfit_payload = _MisfitPayload(misfit, groups)
            # Recompute both group content hashes and the objective identity
            # before any candidate can hit the shared linearization cache.
            shared._identity = None
            views.append(view)
        return (
            WaveMeshBand(tuple(views), self.directory, self.identity, self.data_space),
            dd,
        )

    def linearize(self, v: Any = None, *, gradient: bool = True) -> WaveMeshEvaluation:
        """Sum independent frequency terms in the common control coordinates."""
        results = []
        for problem in self.problems:
            lin = problem.linearize(v, gradient=gradient)
            if not lin.space.equivalent(self.space):
                raise ValueError("Wave mesh band requires common control support")
            results.append(lin)
        return WaveMeshEvaluation(tuple(results), self.data_space)


@dataclass(frozen=True)
class WaveMeshEvaluation:
    """Band value, gradient, predicted traces and batched normal products."""

    terms: tuple[Any, ...]
    data_space: DataSpace

    def __post_init__(self) -> None:
        if len(self.terms) != len(self.data_space.frequencies):
            raise ValueError("Expected exactly one linearization per frequency")

    @property
    def space(self) -> Any:
        return self.terms[0].space

    @property
    def value(self) -> float:
        return sum(x.value for x in self.terms)

    @property
    def gradient(self) -> ControlVector | None:
        if any(t.gradient is None for t in self.terms):
            return None
        return ControlVector(sum(t.gradient.values for t in self.terms), self.space)

    def _blocks(self, index: int, local: Any) -> Any:
        # The outer packing axis is receiver group, then frequency.
        if local.segments != self.data_space.segments or local.frequencies != (
            self.data_space.frequencies[index],
        ):
            raise ValueError("Inconsistent frequency data layout")
        src = 0
        for segment in local.segments:
            n = segment.size(1)
            dest = self.data_space.offset(segment.group) + index * n
            yield slice(src, src + n), slice(dest, dest + n)
            src += n

    def _join(self, vectors: Any) -> DataVector:
        out = np.empty(self.data_space.size, dtype=self.data_space.dtype)
        for i, v in enumerate(vectors):
            for source, target in self._blocks(i, v.space):
                out[target] = v.values[source]
        return DataVector(out, self.data_space)

    def simulated(self) -> DataVector:
        """Modeled receiver values in the original survey layout."""
        return self._join(t.simulated() for t in self.terms)

    def jvp(self, direction: Any) -> DataVector:
        """Apply the residual Jacobian in each captured discretization."""
        return self._join(t.jvp(direction) for t in self.terms)

    def vjp(self, dual: Any) -> ControlVector:
        """Real transpose of the residual Jacobian on the full data layout."""
        values = self.data_space.pack(dual)
        out = np.zeros(self.space.size)
        for i, t in enumerate(self.terms):
            local = np.empty(t.data_space.size, dtype=t.data_space.dtype)
            for target, source in self._blocks(i, t.data_space):
                local[target] = values[source]
            out += t.vjp(local).values
        return ControlVector(out, self.space)

    def apply_normal_batch(
        self, directions: Any, *, cache: Any = True
    ) -> list[ControlVector]:
        directions = tuple(directions)
        out = np.zeros((len(directions), self.space.size))
        for t in self.terms:
            for row, part in zip(
                out, t.apply_normal_batch(directions, cache=cache), strict=True
            ):
                row += part.values
        return [ControlVector(v, self.space) for v in out]
