"""Bare angles follow ``Project(units={"angle": ...})``; old saves keep radians.

Angles stored on objects resolved at export (Motion, borehole sectors and
cracks) are read in the simulation's default angle then, like bare lengths.
Helpers that build geometry when called (dipping planes, transducer
apertures) read the default in scope at the call and refuse to export under
a different one. Simulations saved before bare angles became degrees hold
anisotropy angles and Motion rotations in radians and still load that way.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs

from .test_borehole_sectors import make_well

u = fs.ureg
RAD = {"angle": "rad"}
LEGACY = Path(__file__).parent / "fixtures" / "legacy-units-project"


def _elastic_sim(tmp_path, units=None, *, depth=None, acquisition=None):
    project = fs.Project(name="p", path=tmp_path / "p", units=units)
    sim = project.new_simulation(name="sim", physics="elastic", dimension=2)
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 1000.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(
        name="rock", physics="elastic", properties={"vp": 3000, "vs": 1500, "rho": 2400}
    )
    if depth is not None:
        model.add_surface(name="dip", depth=depth)
        model.add_layer(
            name="deep",
            physics="elastic",
            properties={"vp": 3500, "vs": 1800, "rho": 2500},
        )
    model.add_surface(name="bottom", depth=1000.0)
    sim += model
    if acquisition is None:
        acquisition = fs.Acquisition()
        acquisition.add_sources(kind="scalar", coords=[[500.0, 100.0]])
    sim += acquisition
    return project, sim


def _rover(rotation_angles):
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[500.0, 100.0]])
    node = fs.ReceiverNode(name="n")
    node.add_component(name="p", field="pressure")
    motion = fs.Motion(
        [0.0, 1.0], [[200.0, 100.0], [300.0, 100.0]], rotation_angles=rotation_angles
    )
    acquisition.add_receiver_group(
        name="rover", device=node, coords=[[200.0, 100.0]], motion=motion
    )
    return acquisition


@pytest.mark.parametrize(
    "units,expected", [(None, np.deg2rad([0.0, 1.0])), (RAD, [0.0, 1.0])]
)
def test_motion_rotation_angles_resolve_with_the_simulation(tmp_path, units, expected):
    _, sim = _elastic_sim(tmp_path, units, acquisition=_rover([0.0, 1.0]))
    motion = sim.to_fs()["Acquisition"]["receiver_groups"][0]["motion"]
    np.testing.assert_allclose(motion["rotation_angles"], expected)


def test_motion_rotation_angles_with_units_ignore_the_default(tmp_path):
    _, sim = _elastic_sim(
        tmp_path, RAD, acquisition=_rover(np.array([0.0, 90.0]) * u.deg)
    )
    motion = sim.to_fs()["Acquisition"]["receiver_groups"][0]["motion"]
    np.testing.assert_allclose(motion["rotation_angles"], [0.0, np.pi / 2])


def test_borehole_sector_and_crack_angles_resolve_at_export(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p", units=RAD)
    model, well = make_well()
    well.add_sector(
        "water",
        layer="cement",
        start_angle=3 * np.pi / 4,
        end_angle=5 * np.pi / 4,
        physics="acoustic",
        properties={"Vp": 1500},
    )
    with fs.using_unit_defaults(project):
        sector = model.to_fs()["boreholes"][0]["layers"][-1]["sectors"][0]
    assert sector["start_angle"] == pytest.approx(135.0)
    assert sector["end_angle"] == pytest.approx(225.0)
    # Read in the built-in degrees the same numbers are off the quadrant seeds.
    with pytest.raises(ValueError, match="45 \\+ 90\\*n"):
        model.to_fs()

    model, well = make_well()
    water = fs.BoreholeFluidInterface(aperture=3 * u.mm, viscosity=0)
    well.add_radial_crack("left", layer="cement", angle=5 * np.pi / 4, fluid=water)
    with fs.using_unit_defaults(project):
        crack = model.to_fs()["boreholes"][0]["radial_cracks"][0]
    assert crack["angle"] == pytest.approx(225.0)


def test_bare_borehole_angles_are_checked_at_export():
    _, well = make_well()
    common = dict(layer="cement", physics="acoustic", properties={"Vp": 1500})
    well.add_sector("first", start_angle=135, end_angle=225, **common)
    well.add_sector("second", start_angle=135, end_angle=315, **common)
    with pytest.raises(ValueError, match="overlap"):
        well.to_fs()

    _, well = make_well()
    water = fs.BoreholeFluidInterface(aperture=3 * u.mm, viscosity=0)
    well.add_radial_crack("a", layer="cement", angle=225, fluid=water)
    well.add_radial_crack("b", layer="cement", angle=-135, fluid=water)
    with pytest.raises(ValueError, match="overlap"):
        well.to_fs()


def test_dipping_plane_reads_the_project_angle_in_scope(tmp_path):
    x = np.linspace(0.0, 1000.0, 5)
    project = fs.Project(name="q", path=tmp_path / "q", units=RAD)
    with fs.using_unit_defaults(project):
        plane = fs.dipping_plane_2d((0.0, 400.0), dip=np.pi / 8, x=x)
    np.testing.assert_allclose(plane.values, 400.0 + np.tan(np.pi / 8) * x)
    _, sim = _elastic_sim(tmp_path, RAD, depth=plane)
    assert sim.to_fs()["Model"]["surfaces"][1]["name"] == "dip"

    # Sampled in the built-in degrees, the surface refuses a radian simulation.
    degrees = fs.dipping_plane_2d((0.0, 400.0), dip=22.5, x=x)
    np.testing.assert_allclose(degrees.values, plane.values)
    _, sim = _elastic_sim(tmp_path / "b", RAD, depth=degrees)
    with pytest.raises(ValueError, match="bare angles read in deg"):
        sim.to_fs()


def test_transducer_acquisition_reads_the_project_angle_in_scope(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p", units=RAD)
    array = fs.CircularTransducerArray(
        radius=fs.Q_(10, "cm"),
        width=fs.Q_(2, "cm"),
        count=4,
        sound_speed=fs.Q_(1.5, "km/s"),
        start_angle=-np.pi / 2,
    )
    with fs.using_unit_defaults(project):
        acquisition = array.acquisition()
        payload = acquisition.to_fs()
    angles = payload["equivalent_sources"]["incident_field"]["angles_deg"]
    np.testing.assert_allclose(angles, [-90.0, 0.0, 90.0, 180.0])
    with pytest.raises(ValueError, match="bare angles read in rad"):
        acquisition.to_fs()


def _load_legacy(tmp_path):
    root = tmp_path / "legacy"
    shutil.copytree(LEGACY, root)
    for path, key in [
        (root / "legacy.json", "path"),
        (root / "simulations" / "sim" / "sim.json", "project_path"),
    ]:
        data = json.loads(path.read_text())
        data[key] = str(root)
        path.write_text(json.dumps(data))
    return fs.Project(name="legacy", path=root, load_if_exists=True)


def test_simulation_saved_before_degrees_keeps_radians(tmp_path):
    sim = _load_legacy(tmp_path).simulations[0]
    properties = sim.to_fs()["Model"]["subdomains"][0]["properties"]
    # The old SDK wrote bare properties in the solver's registered units.
    assert properties["phi"] == {"value": 0.5, "units": "rad"}
    assert properties["theta"] == {"value": 0.25, "units": "rad"}
    assert properties["vp"] == {"value": 3.0, "units": "km/s"}
    assert properties["rho"] == {"value": 2.4, "units": "g/cm^3"}
    motion = sim.acquisition.receiver_groups[0].motion
    np.testing.assert_allclose(motion.rotation_angles, [0.0, 1.0])


def test_resaved_legacy_simulation_keeps_radians(tmp_path):
    _load_legacy(tmp_path).save()
    project = fs.Project(name="legacy", path=tmp_path / "legacy", load_if_exists=True)
    reloaded = project.simulations[0]
    properties = reloaded.to_fs()["Model"]["subdomains"][0]["properties"]
    assert properties["phi"] == {"value": 0.5, "units": "rad"}
    np.testing.assert_allclose(
        reloaded.acquisition.receiver_groups[0].motion.rotation_angles, [0.0, 1.0]
    )


def test_check_units_reports_only_bare_borehole_angles():
    model, well = make_well()
    common = dict(layer="cement", physics="acoustic", properties={"Vp": 1500})
    well.add_sector("given", start_angle=45 * u.deg, end_angle=135 * u.deg, **common)
    well.add_sector("bare", start_angle=135, end_angle=225, **common)
    with fs.using_unit_defaults(RAD):
        report = fs.check_units(well)
    angles = {item.path: item.assumed for item in report if "sectors" in item.path}
    assert angles == {
        "parts[2].sectors['bare'].start_angle": "rad",
        "parts[2].sectors['bare'].end_angle": "rad",
    }
