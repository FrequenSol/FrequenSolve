"""Opt-in native triangle refinement controls survive SDK serialization."""

import pytest

from frequensolve.mesh.mesh_manager import MeshAdaptor, MeshManager


def test_triangle_quad_refinement_is_opt_in_and_round_trips():
    assert "triangle_quad_refinement" not in MeshAdaptor(elems_per_wave=2).to_fs()
    mesh = MeshManager()
    for enabled in (False, True):
        mesh.set_adapt(elems_per_wave=2, triangle_quad_refinement=enabled)
        payload = mesh.adapt.to_fs()
        assert payload["triangle_quad_refinement"] is enabled
        assert MeshAdaptor.from_fs(payload).to_fs() == payload


@pytest.mark.parametrize("invalid", [1, "true", [], {}])
def test_triangle_quad_refinement_requires_boolean(invalid):
    with pytest.raises(TypeError, match="boolean"):
        MeshAdaptor(elems_per_wave=2, triangle_quad_refinement=invalid)
