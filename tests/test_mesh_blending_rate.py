"""Mesh/blending_rate: the opt-in modal extension of curved element edges and faces."""

import pytest

from frequensolve.mesh.mesh_manager import MeshManager


def test_blending_rate_is_omitted_unless_set():
    assert "blending_rate" not in MeshManager().to_fs()


@pytest.mark.parametrize("rate", [0, 0.5, 1])
def test_blending_rate_round_trips(rate):
    data = MeshManager(blending_rate=rate).to_fs()
    assert data["blending_rate"] == float(rate)
    assert MeshManager.from_fs(data).blending_rate == float(rate)


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_blending_rate_outside_the_unit_interval_is_rejected(rate):
    with pytest.raises(ValueError, match="blending_rate"):
        MeshManager(blending_rate=rate).to_fs()


@pytest.mark.parametrize("rate", [True, "1"])
def test_blending_rate_must_be_a_number(rate):
    with pytest.raises(TypeError, match="blending_rate"):
        MeshManager(blending_rate=rate).to_fs()
