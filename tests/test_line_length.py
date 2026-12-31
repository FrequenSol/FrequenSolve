"""The out-of-plane line length of plain 2D simulations."""

import json

import pytest

import frequensolve as fs
from frequensolve.seismic import Acquisition, PointSource, SourceGeometry
from frequensolve.simulation.config import SimulationConfig
from frequensolve.units import Q_
from frequensolve.units import ureg as u


def project_at(tmp_path):
    return fs.Project(name="p", path=tmp_path / "p")


def test_omitted_line_length_uses_the_one_metre_solver_default(tmp_path):
    sim = project_at(tmp_path).new_simulation(name="s", physics="acoustic", dimension=2)
    assert sim.line_length is None
    assert "line_length" not in sim.to_fs()


@pytest.mark.parametrize(
    "value",
    [250 * u.m, Q_(0.25, "km"), {"value": 250, "units": "m"}],
)
def test_override_serializes_as_a_length_quantity(tmp_path, value):
    sim = project_at(tmp_path).new_simulation(
        name="s", physics="elastic", dimension="2D", line_length=value
    )
    payload = sim.to_fs()
    line = payload["line_length"]
    assert Q_(line["value"], line["units"]).to("m").magnitude == pytest.approx(250)
    restored = fs.SeismicSimulation.from_fs(json.loads(json.dumps(payload)))
    assert restored.line_length.to("m").magnitude == pytest.approx(250)
    assert restored.to_fs()["line_length"] == line


def test_saved_bare_number_reads_in_kilometres():
    config = SimulationConfig.from_fs(
        {"name": "s", "physics": "acoustic", "dimension": 2, "line_length": 0.5}
    )
    assert config.line_length.to("m").magnitude == pytest.approx(500)


@pytest.mark.parametrize(
    "options",
    [
        {"dimension": 2.5},
        {"dimension": 3},
        {"dimension": 2, "axisymmetric": True},
        {"dimension": 2, "physics": "acoustic_axisym"},
    ],
)
def test_rejected_outside_plain_2d(tmp_path, options):
    options = {"physics": "acoustic", **options}
    with pytest.raises(ValueError, match="only to plain 2D"):
        project_at(tmp_path).new_simulation(name="s", line_length=1 * u.km, **options)


@pytest.mark.parametrize(
    "value,message",
    [
        (1000, "needs length units"),
        (1 * u.s, "must be a length"),
        (0 * u.m, "finite positive"),
        (-5 * u.m, "finite positive"),
        (float("inf") * u.m, "finite positive"),
        ([1, 2] * u.m, "finite positive"),
        ({"value": 1}, "value/units"),
    ],
)
def test_rejects_values_that_are_not_one_positive_length(tmp_path, value, message):
    with pytest.raises(ValueError, match=message):
        project_at(tmp_path).new_simulation(
            name="s", physics="acoustic", dimension=2, line_length=value
        )


def test_changing_dimension_after_construction_is_caught_on_export(tmp_path):
    sim = project_at(tmp_path).new_simulation(
        name="s", physics="acoustic", dimension=2, line_length=1 * u.km
    )
    sim.dimension = 3
    with pytest.raises(ValueError, match="only to plain 2D"):
        sim.to_fs()


def test_one_setting_for_every_source_kind(tmp_path):
    """Source strengths keep their authored point values; only the simulation carries L."""
    project = project_at(tmp_path)
    kinds = {
        "pressure_monopole": 2.0 * u.m**3 / u.s**2,
        "volume_injection": 0.5 * u.m**3 / u.s,
        "isotropic_moment": 3.0e9 * u.N * u.m,
    }
    payloads = {}
    for line_length in (None, 250 * u.m):
        options = {} if line_length is None else {"line_length": line_length}
        sim = project.new_simulation(
            name=f"s{len(payloads)}", physics="acoustic", dimension=2, **options
        )
        sim += Acquisition(
            source_geometry=SourceGeometry(
                kind="pressure_monopole",
                sources=[
                    PointSource(coords=[0.1 * i, 0.2], kind=kind, amplitude=amplitude)
                    for i, (kind, amplitude) in enumerate(kinds.items())
                ],
            )
        )
        payloads[line_length is None] = sim.to_fs()
    default, override = payloads[True], payloads[False]
    assert default["Acquisition"] == override["Acquisition"]
    assert "line_length" not in default
    assert override["line_length"] == {"value": 250, "units": "m"}


def test_job_override_applies_and_is_validated(tmp_path):
    sim = project_at(tmp_path).new_simulation(name="s", physics="acoustic", dimension=2)
    job = fs.FrequencyDomainJob(
        "f", sim, [8], simulation_overrides={"line_length": 250 * u.m}
    )
    assert job.effective_simulation.to_fs()["line_length"] == {
        "value": 250,
        "units": "m",
    }
    assert sim.line_length is None
    bad = fs.FrequencyDomainJob(
        "g",
        sim,
        [8],
        simulation_overrides={"line_length": 250 * u.m, "dimension": 3},
    )
    with pytest.raises(ValueError, match="only to plain 2D"):
        bad.effective_simulation.to_fs()
