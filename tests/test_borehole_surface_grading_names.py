"""Surface gradings may name a borehole surface as it was authored."""

import pytest

import frequensolve as fs
from frequensolve.mesh.mesh_generators import HexMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.receivers import ReceiverNode

u = fs.ureg


def _job(tmp_path, wells=("well",), surface="wall"):
    model = fs.LayeredModel(dimension=2, x_limits=fs.Q_([0, 50], "m"))
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(name="formation", properties={"vp": 2600, "rho": 2400})
    model.add_surface(name="bottom", depth=200 * u.m)
    for index, name in enumerate(wells):
        well = model.add_borehole(name=name, x=(10 + 20 * index) * u.m)
        well.add_layer("fluid", physics="acoustic", properties={"vp": 1500})
        well.add_surface(surface, r=0.0762 * u.m)

    acquisition = Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[25.0, 50.0]] * u.m)
    device = ReceiverNode()
    device.add_component(name="p", field="pressure")
    acquisition.add_receiver_group("line", device, [[5.0, 1.0], [45.0, 1.0]] * u.m)

    simulation = fs.SeismicSimulation(
        name="hole", physics="acoustic", dimension=2, project_path=tmp_path
    )
    simulation += model
    simulation += acquisition
    simulation.mesh = MeshManager(
        HexMeshGenerator(l_bound=[0.0, 0.0], u_bound=[50.0, 200.0], n=[1, 1])
    )
    return fs.FrequencyDomainJob(name="freq", simulation=simulation, f_list=[10.0])


def _graded(job, *names):
    for name in names:
        job.simulation.mesh.add_surface_grading(name, d1=1 * u.m, factor=2.0)
    payload = job.simulation.to_fs()["Mesh"]["adapt"]["surface_gradings"]
    return [grading["surface"] for grading in payload]


def test_bare_borehole_surface_name_exports_the_solver_name(tmp_path):
    job = _job(tmp_path)

    assert _graded(job, "wall", "WALL") == ["well_wall", "well_wall"]
    assert job.simulation.mesh.adapt.surface_gradings[0].surface == "wall"
    assert job.validate().ok


def test_solver_names_and_model_horizons_are_kept(tmp_path):
    job = _job(tmp_path)

    assert _graded(job, "well_wall", "bottom", "missing") == [
        "well_wall",
        "bottom",
        "missing",
    ]


def test_surface_already_named_for_its_borehole_is_not_prefixed_again(tmp_path):
    job = _job(tmp_path, surface="well_casing")

    assert _graded(job, "well_casing", "casing") == ["well_casing", "casing"]


def test_bare_name_shared_by_boreholes_is_rejected_at_preflight(tmp_path):
    job = _job(tmp_path, wells=("north", "south"))

    assert _graded(job, "wall") == ["wall"]
    report = job.validate()
    (issue,) = [
        issue
        for issue in report.errors
        if issue.code == "mesh.surface_grading.surface.ambiguous"
    ]
    assert issue.path == "mesh.adapt.surface_gradings[0].surface"
    assert "north_wall" in issue.hint and "south_wall" in issue.hint
    with pytest.raises(Exception, match="more than one borehole"):
        job.validate(raise_errors=True)
