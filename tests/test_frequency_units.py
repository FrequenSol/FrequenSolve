"""Physical frequency quantities at job and mesh authoring boundaries."""

import json

import numpy as np
import pint
import pytest

import frequensolve as fs


@pytest.mark.parametrize("registry", [fs.ureg, pint.UnitRegistry()])
@pytest.mark.parametrize("form", ["list", "array", "mixed"])
def test_frequency_quantities_export_in_hz(tmp_path, registry, form):
    u = registry
    frequencies = {
        "list": [1 * u.MHz, (2 - 0.02j) * u.MHz],
        "array": np.array([1, 2 - 0.02j]) * u.MHz,
        "mixed": [1e6, (2000 - 20j) * u.kHz],
    }[form]
    project = fs.Project(name="units", path=tmp_path, log_to_console=False)
    simulation = project.new_simulation(name="water", dimension=2, physics="acoustic")
    job = fs.FrequencyDomainJob("harmonic", simulation, frequencies)
    assert job.f_list == [1e6, 2e6 - 2e4j]
    simulation.save()
    assert json.loads(json.dumps(job.to_fs()))["f_list"] == [[1e6, 0], [2e6, -2e4]]


def test_frequency_units_preserve_laplace_sign_convention(tmp_path):
    project = fs.Project(name="units", path=tmp_path, log_to_console=False)
    simulation = project.new_simulation(name="water", dimension=2, physics="acoustic")
    job = fs.FrequencyDomainJob("harmonic", simulation, [(1 + 0.01j) * fs.ureg.MHz])
    assert job.f_list == [1e6 - 1e4j]
    with pytest.raises(pint.DimensionalityError):
        fs.FrequencyDomainJob("invalid", simulation, [1 * fs.ureg.mm])


def test_mesh_frequency_quantities_roundtrip():
    u = fs.ureg
    mesh = fs.MeshManager()
    mesh.set_adapt(
        epw=1.5, order=4, f_adapt=2 * u.MHz, f_low=100 * u.kHz, f_high=3 * u.MHz
    )
    payload = json.loads(json.dumps(mesh.to_fs()))
    assert payload["adapt"]["f_adapt"] == 2e6
    assert payload["adapt"]["f_low"] == 1e5
    assert payload["adapt"]["f_high"] == 3e6
    assert fs.MeshManager.from_fs(payload).to_fs() == payload
    mesh.adapt.f_adapt = 1 * u.mm
    with pytest.raises(ValueError, match="units compatible with Hz"):
        mesh.to_fs()
