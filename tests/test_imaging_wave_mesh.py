# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from frequensolve.imaging import (
    ControlVector,
    DataVector,
    WaveMeshBand,
    WaveMeshEvaluation,
)
from frequensolve.imaging.data import DataSpace, _DataSegment
from frequensolve.mesh._stage_snapshot import PatchStageSnapshot
from frequensolve.simulation.jobs._patches import PatchPreparationJob
from frequensolve.simulation.simulation import _relocate_owned_file_references
from frequensolve.units import _KnownReal
from tests.imaging_fakes import FakeImagingSite
from tests.test_imaging_problem import _problem
from tests.test_patch_stage_snapshot import _fixture

pytestmark = pytest.mark.unit


def test_group_major_data_and_real_adjoint(tmp_path):
    _, p = _problem(tmp_path, FakeImagingSite())
    a, b = (
        _DataSegment(name, ("p",), (0,), ids)
        for name, ids in (("top", (1, 2)), ("down", (4,)))
    )
    whole = DataSpace(frequencies=[4.0, 6.0], segments=[a, b])
    rng = np.random.default_rng(403)

    def term(f, amplitude):
        local = DataSpace(frequencies=[f], segments=[a, b])
        traces = np.arange(3) + amplitude
        m = rng.standard_normal((3, p.space.size)) + 1j * rng.standard_normal(
            (3, p.space.size)
        )
        return SimpleNamespace(
            space=p.space,
            data_space=local,
            value=amplitude,
            gradient=ControlVector(np.full(p.space.size, amplitude), p.space),
            simulated=lambda: DataVector(traces, local),
            jvp=lambda v: DataVector(m @ v, local),
            vjp=lambda x: ControlVector((m.conj().T @ x).real, p.space),
            apply_normal_batch=lambda vs, cache: [
                ControlVector((m.conj().T @ (m @ v)).real, p.space) for v in vs
            ],
        )

    terms = (term(4.0, 10), term(6.0, 20))
    lin = WaveMeshEvaluation(terms, whole)
    np.testing.assert_equal(lin.simulated().values, [10, 11, 20, 21, 12, 22])
    assert lin.value == 30
    np.testing.assert_allclose(lin.gradient.values, 30)
    v = rng.standard_normal(p.space.size)
    w = whole.random(seed=24)
    jv = lin.jvp(v)
    np.testing.assert_allclose(np.vdot(w.values, jv.values).real, v @ lin.vjp(w).values)
    np.testing.assert_allclose(
        lin.vjp(jv).values, lin.apply_normal_batch([v])[0].values
    )
    terms[0].gradient = None
    assert lin.gradient is None
    with pytest.raises(ValueError, match="layout"):
        WaveMeshEvaluation(terms[::-1], whole).simulated()
    with pytest.raises(ValueError, match="per frequency"):
        WaveMeshEvaluation(terms[:1], whole)


def test_reject_untrusted_index_before_native_job(tmp_path):
    _, problem = _problem(tmp_path, FakeImagingSite())
    (tmp_path / "band.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        WaveMeshBand.open(problem, tmp_path, identity="sha256:" + "0" * 64)


def test_replay_and_explicit_pml_stages_are_exclusive(tmp_path):
    _, problem = _problem(tmp_path, FakeImagingSite())
    assert problem._stage_inputs() == {"pml_stage": None}
    stage = Mock(spec=PatchStageSnapshot)
    problem._pml_stage = stage
    assert problem._stage_inputs() == {"pml_stage": stage}
    with pytest.raises(ValueError, match="unfrozen"):
        WaveMeshBand.capture(problem, tmp_path / "band")
    assert not (tmp_path / "band").exists()

    _, replay = _problem(tmp_path, FakeImagingSite())
    inputs = {"pml_stage": stage, "stage_mesh": object()}
    replay._shared.wave_mesh = Mock(inputs=Mock(return_value=inputs))
    assert replay._stage_inputs() == inputs
    with pytest.raises(ValueError, match="already fixes its PML stage"):
        replay.freeze_pml(tmp_path / "exterior")
    assert not (tmp_path / "exterior").exists()


def test_parent_only_stage_and_unit_markers(tmp_path):
    sim, prepared, state = _fixture(tmp_path)
    job = Mock(spec=PatchPreparationJob)
    job._result_path = prepared.jobs[0]._result_path
    job.geometry_report = prepared.geometry

    def publish():
        return PatchStageSnapshot.publish(
            tmp_path / "full", sim, state, job, name="full", frequencies=[3.0]
        )

    with pytest.raises(ValueError, match="patch selections"):
        publish()
    job.geometry_report["patches"] = []
    stage = publish()
    assert stage.verify().identity == stage.identity
    _relocate_owned_file_references(
        [_KnownReal(1.5)],
        source_project_path=tmp_path,
        target_project_path=tmp_path / "full",
    )
