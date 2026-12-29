"""Finite-aperture geometry, unit conversion, and RHS authoring."""

import numpy as np
import pytest

import frequensolve as fs


def array(**kwargs):
    args = dict(
        radius=fs.Q_(10, "cm"),
        width=fs.Q_(2, "cm"),
        count=8,
        sound_speed=fs.Q_(1.5, "km/s"),
    )
    return fs.CircularTransducerArray(**(args | kwargs))


def test_geometry_and_acquisition_roundtrip():
    a = array(center=fs.Q_([1, 2], "cm"))
    np.testing.assert_allclose(
        a.centers.to("m").magnitude[0], [0.01, -0.08], atol=1e-16
    )
    payload = a.acquisition().to_fs()
    assert payload["max_batch"] == 8
    source = payload["equivalent_sources"]
    assert source["incident_field"]["speed_m_s"] == 1500
    assert source["incident_field"]["width"]["value"] == 0.02
    assert len(source["incident_field"]["angles_deg"]) == 8
    assert payload["source_geometry"]["defaults"]["amplitude"] == 0
    assert fs.Acquisition.from_fs(payload).to_fs() == payload


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(count=0),
        dict(count=True),
        dict(width=fs.Q_(20, "cm")),
        dict(width=fs.Q_(-1, "cm")),
        dict(taper_fraction=0),
        dict(taper_fraction=1.1),
        dict(center=fs.Q_([0, 0, 0], "m")),
        dict(sound_speed=fs.Q_(np.nan, "m/s")),
    ],
)
def test_invalid_arrays(kwargs):
    with pytest.raises(ValueError):
        array(**kwargs)


def test_units_required():
    with pytest.raises(TypeError, match="physical units"):
        array(width=0.02)


def test_transient_rejects_huygens_before_running(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="water", dimension=2, physics="acoustic")
    sim += array().acquisition()
    with pytest.raises(ValueError, match="require a frequency-domain job"):
        fs.TransientJob(
            "pulse",
            sim,
            time=fs.TimeIntegration(0, 1, 0.1),
            source=fs.TimeFunction.ricker(10, delay=0.3),
        )
