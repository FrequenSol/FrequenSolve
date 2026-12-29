"""Quadrature selections survive SDK serialization without changing defaults."""

import pytest

import frequensolve as fs
from frequensolve import Discretization, SeismicSimulation


@pytest.mark.parametrize("rule", ["gauss", "ainsworth"])
def test_quadrature_simulation_roundtrip(rule, tmp_path):
    simulation = SeismicSimulation(
        name="quadrature", physics="acoustic", dimension=2, project_path=tmp_path
    )
    simulation.discretization = Discretization(quadrature=rule)
    payload = simulation.to_fs()["Discretization"]
    assert payload == {"quadrature": rule}
    assert Discretization.from_fs(payload).to_fs() == payload
    assert Discretization().to_fs() == {}


def test_discretization_method_is_not_an_authoring_option(tmp_path):
    rules = fs.load_simulation_knowledge().lookup_authoring_rule("discretization")
    assert "method" in rules.rejected_fields
    with pytest.raises(ValueError, match="automatically"):
        Discretization(method="Galerkin")
    with pytest.raises(ValueError, match="automatically"):
        SeismicSimulation(
            name="wave",
            physics="elastic",
            dimension=2,
            project_path=tmp_path,
            discretization={"method": "DPG"},
        )
    settings = Discretization()
    settings.extra["method"] = "DPG"
    with pytest.raises(ValueError, match="automatically"):
        settings.to_fs()


def test_native_document_and_standalone_settings_have_distinct_import_paths(tmp_path):
    raw = {"method": "Galerkin", "quadrature": "gauss"}
    with pytest.raises(ValueError, match="automatically"):
        Discretization.from_fs(raw)

    simulation = SeismicSimulation.from_fs(
        {
            "name": "wave",
            "physics": "acoustic",
            "dimension": 2,
            "project_path": str(tmp_path),
            "Discretization": raw,
        }
    )
    settings = simulation.discretization
    assert settings.extra == {"quadrature": "gauss"}
    assert settings.to_fs() == raw
