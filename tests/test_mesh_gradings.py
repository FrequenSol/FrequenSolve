"""Mesh gradings: inactive rules are rejected and set_adapt keeps gradings."""

import pytest

from frequensolve.mesh.mesh_manager import DistanceGrading, MeshManager, SurfaceGrading
from frequensolve.units import reading_solver_input
from frequensolve.units import ureg as u


@pytest.mark.parametrize(
    "configure, match",
    [
        (lambda mesh: mesh.set_source_grading(d1=0.05), "factor"),
        (lambda mesh: mesh.set_source_grading(d1=0.05, factor=1.0), "factor"),
        (lambda mesh: mesh.set_receiver_grading(d1=0.05, factor=0.5), "factor"),
        (
            lambda mesh: mesh.set_receiver_grading(
                d1=0.05, factor={"x": 1.0, "z": 0.5}
            ),
            "factor",
        ),
        (lambda mesh: mesh.set_source_grading(d1=0.0, factor=2.0), "d1"),
        (lambda mesh: mesh.set_source_grading(d1=0 * u.m, factor=2.0), "d1"),
        (lambda mesh: mesh.add_surface_grading("interface", d1=0.05), "interface"),
        (
            lambda mesh: mesh.add_surface_grading(
                "interface", d1=0.05, factor=1.0, factor_min=1.0
            ),
            "interface",
        ),
        (
            lambda mesh: mesh.set_adapt(epw=2.0, source_grading={"d1": 0.05}),
            "factor",
        ),
        (
            lambda mesh: mesh.set_adapt(
                epw=2.0, surface_gradings={"interface": {"d1": 0.05}}
            ),
            "interface",
        ),
    ],
)
def test_gradings_the_solver_would_ignore_are_rejected(configure, match):
    mesh = MeshManager()
    with pytest.raises(ValueError, match=match):
        configure(mesh)
    assert mesh.adapt is None


def test_gradings_with_any_factor_above_one_are_accepted():
    mesh = MeshManager()
    mesh.set_adapt(epw=2.0)
    mesh.set_source_grading(d1=0.05, factor={"x": 1.0, "z": 2.0})
    mesh.set_receiver_grading(d1=50 * u.m, factor_max=1.5)
    mesh.add_surface_grading("top", d1=0.05, factor_max=2.0)
    mesh.add_surface_grading("base", d1=0.05, factor_min=1.25)
    mesh.add_surface_grading("off", d1=0.05, mode="none")

    payload = mesh.to_fs()["adapt"]

    assert payload["src_grading"]["factor"] == {"x": 1.0, "z": 2.0}
    assert payload["rcv_grading"]["factor_max"] == 1.5
    assert [item["surface"] for item in payload["surface_gradings"]] == [
        "top",
        "base",
        "off",
    ]


def test_saved_inactive_gradings_still_load():
    with reading_solver_input():
        mesh = MeshManager.from_fs(
            {
                "adapt": {
                    "elems_per_wave": 2.0,
                    "src_grading": {"d0": 0.0, "d1": 0.05},
                    "surface_gradings": [{"surface": "interface", "d1": 0.05}],
                }
            }
        )

    assert isinstance(mesh.adapt.source_grading, DistanceGrading)
    assert mesh.adapt.source_grading.factor is None
    assert isinstance(mesh.adapt.surface_gradings[0], SurfaceGrading)


@pytest.mark.parametrize(
    "order",
    [
        ("adapt", "source", "receiver", "surface"),
        ("source", "receiver", "surface", "adapt"),
        ("surface", "adapt", "source", "receiver"),
    ],
)
def test_set_adapt_keeps_gradings_in_any_call_order(order):
    mesh = MeshManager()
    steps = {
        "adapt": lambda: mesh.set_adapt(epw=3.0, order=4),
        "source": lambda: mesh.set_source_grading(d1=0.05 * u.km, factor=2.0),
        "receiver": lambda: mesh.set_receiver_grading(d1=0.04 * u.km, factor=1.5),
        "surface": lambda: mesh.add_surface_grading(
            "interface", d1=0.03 * u.km, factor=2.0
        ),
    }
    for step in order:
        steps[step]()

    zero = {"value": 0.0, "units": "m"}
    assert mesh.to_fs()["adapt"] == {
        "elems_per_wave": 3.0,
        "order": 4,
        "src_grading": {
            "d0": zero,
            "d1": {"value": 0.05, "units": "km"},
            "factor": 2.0,
        },
        "rcv_grading": {
            "d0": zero,
            "d1": {"value": 0.04, "units": "km"},
            "factor": 1.5,
        },
        "surface_gradings": [
            {
                "surface": "interface",
                "mode": "abs_band",
                "d0": zero,
                "d1": {"value": 0.03, "units": "km"},
                "factor": 2.0,
            }
        ],
    }


def test_set_adapt_gradings_replace_or_extend_earlier_ones():
    mesh = MeshManager()
    mesh.set_source_grading(d1=0.05, factor=2.0)
    receiver = mesh.set_receiver_grading(d1=0.04, factor=1.5)
    surface = mesh.add_surface_grading("interface", d1=0.03, factor=2.0)

    mesh.set_adapt(
        epw=2.0,
        source_grading={"d1": 0.1, "factor": 4.0},
        surface_gradings=[surface, {"surface": "top", "d1": 0.02, "factor": 3.0}],
    )

    assert mesh.adapt.source_grading.factor == 4.0
    assert mesh.adapt.receiver_grading is receiver
    assert [grading.surface for grading in mesh.adapt.surface_gradings] == [
        "interface",
        "top",
    ]

    mesh.adapt.surface_gradings.clear()
    mesh.set_adapt(epw=2.0)
    assert mesh.adapt.surface_gradings == []
    assert mesh.adapt.receiver_grading is receiver


def test_set_adapt_hp_reaches_the_solver_hp_rules(tmp_path):
    import frequensolve as fs

    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.mesh.set_adapt(elems_per_wave=2.0, f_adapt=10.0, hp={"order": 3})
    payload = sim.to_fs()
    assert payload["Solver"]["hp"] == {"order": 3}
    assert "hp" not in payload["Mesh"]["adapt"]

    sim.solver = fs.SolverConfig(hp={"order": 4})
    with pytest.raises(ValueError, match="set it in one place"):
        sim.to_fs()
