"""Named guided-wave sizing options of MeshManager.set_adapt."""

import pytest

from frequensolve.mesh.mesh_manager import MeshAdaptor, MeshManager
from frequensolve.units import ureg as u


def _adapt(**kwargs):
    mesh = MeshManager()
    mesh.set_adapt(order=4, elems_per_wave=2.0, f_adapt=20 * u.Hz, **kwargs)
    return mesh.adapt.to_fs()


def test_guided_wave_switches_write_the_solver_blocks():
    payload = _adapt(scholte=True, gravity_surface=False)

    assert payload["scholte"] == {"enabled": True}
    assert payload["gravity_surface"] == {"enabled": False}
    assert "krauklis" not in payload


def test_guided_wave_mappings_pass_through_with_unit_bounds():
    payload = _adapt(
        scholte={
            "enabled": True,
            "lower_bound": 300 * u.m / u.s,
            "normal": {"h0": 0.5, "factor": 2.0},
        },
        krauklis={"normal": {"thickness": 3.0}, "tangential": {"factor": 1.5}},
        stoneley={"tangential": {"grading": 2.0}},
    )

    assert payload["scholte"] == {
        "enabled": True,
        "lower_bound": {"value": 300.0, "units": "m/s"},
        "normal": {"h0": 0.5, "factor": 2.0},
    }
    assert payload["krauklis"] == {
        "normal": {"thickness": 3.0},
        "tangential": {"factor": 1.5},
    }
    assert payload["stoneley"] == {"tangential": {"grading": 2.0}}
    assert MeshAdaptor.from_fs(payload).to_fs() == payload


def test_legacy_extra_fields_still_reach_the_payload():
    payload = _adapt(adapt_sources=1)

    assert payload["adapt_sources"] == 1


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"krauklis": True}, TypeError, "always on"),
        ({"scholte": "yes"}, TypeError, "bool or a mapping"),
        ({"scholte": {"enable": True}}, ValueError, "enable"),
        ({"gravity_surface": {"lower_bound": 1.0}}, ValueError, "lower_bound"),
        ({"krauklis": {"normal": {"factor": 2.0}}}, ValueError, "factor"),
        ({"scholte": {"normal": 2.0}}, TypeError, "mapping"),
        ({"scholte": {"enabled": 1}}, TypeError, "bool"),
        (
            {"scholte": {"lower_bound": 300 * u.m}},
            ValueError,
            "compatible with km/s",
        ),
    ],
)
def test_guided_wave_options_reject_unknown_keys(options, error, message):
    with pytest.raises(error, match=message):
        _adapt(**options)
