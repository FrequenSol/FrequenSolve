"""Projects saved before default units keep their meaning when loaded.

The fixture under ``fixtures/legacy-units-project`` was saved by the SDK as it
was before bare numbers used the default-units table (``bb3dfe95``):

* ``sim`` holds bare km lengths (model limits, depths, a gridded and an RBF
  surface, mesh bounds and gradings, blend and control lengths, source and
  receiver coordinates, fiber lengths, receiver-array offsets) and bare
  properties in the solver's units (km/s, g/cm^3); a frequency job writes two
  output requests.
* ``well`` saved ``units.defaults["length"] = "m"``, so its receiver
  coordinates were written in metres while its model, borehole radii and
  sources stayed in km. Its borehole fluid interface and wall size, its
  coordinate-system origin and its receiver path were SI, and its anisotropy
  angles and path rotations radians.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.simulation._legacy_units import LegacyUnitsError, metadata_path
from frequensolve.simulation.jobs.base import BaseJob
from frequensolve.units import writing_tagged_quantities

u = fs.ureg
FIXTURE = Path(__file__).parent / "fixtures" / "legacy-units-project"
ROOT_TOKEN = "/legacy-project-root"


def _copy_fixture(tmp_path):
    root = tmp_path / "legacy"
    shutil.copytree(FIXTURE, root)
    for path in root.rglob("*.json"):
        path.write_text(path.read_text().replace(ROOT_TOKEN, str(root)))
    return root


def _open(root):
    project = fs.Project(name="legacy", path=root, load_if_exists=True)
    return {sim.name: sim for sim in project.simulations}, project


def _payload(sim):
    with writing_tagged_quantities(True):
        return json.loads(json.dumps(sim.to_fs(), default=str))


def _m(node, units=None):
    """Return a payload length, ``{value, units}`` or bare with ``units``, in metres."""

    if isinstance(node, dict):
        node, units = node["value"], node["units"]
    return u.Quantity(np.asarray(node, dtype=float), units).to("m").magnitude


def _si(node, target):
    return (
        u.Quantity(np.asarray(node["value"], dtype=float), node["units"])
        .to(target)
        .magnitude
    )


def _acoustic_geometry(payload):
    model = payload["Model"]
    surfaces = {s["name"]: s for s in model["surfaces"]}
    rock = {d["name"]: d for d in model["subdomains"]}["rock"]["properties"]["vp"]
    control = rock["blend"]["outside"]["parameterized"]["control"]
    generator = payload["Mesh"]["generator"]
    groups = {g["name"]: g for g in payload["Acquisition"]["receiver_groups"]}
    sources = payload["Acquisition"]["source_geometry"]["sources"]
    array = groups["array"]["device"]
    fiber = groups["das"]["device"]
    water = {d["name"]: d for d in model["subdomains"]}["water"]["properties"]
    return {
        "x_limits": _m(model["x_limits"], model["units"]),
        "bottom": _m(surfaces["bottom"]["depth"]),
        "dome_units": surfaces["dome"]["depth"]["units"],
        "salt_radius": _m(
            surfaces["salt"]["support_radius"], surfaces["salt"]["units"]
        ),
        "blend_width": _m(rock["blend"]["width"]),
        "control_spacing": _m(control["spacing"], control["units"]),
        "u_bound": _m(generator["u_bound"], generator["units"]),
        "source_d1": _m(payload["Mesh"]["adapt"]["src_grading"]["d1"]),
        "source": _m(sources[0]["coordinates"]),
        "line": _m(
            groups["line"]["coordinates"]["value"],
            groups["line"]["coordinates"]["units"],
        ),
        "offsets": _m(array["offsets"], array["offset_units"]),
        "gauge_length": _m(fiber["gauge_length"]),
        "water_vp": _si(water["vp"], "m/s"),
        "water_rho": _si(water["rho"], "kg/m^3"),
    }


def _well_geometry(payload):
    model = payload["Model"]
    well = model["boreholes"][0]
    surface = well["surfaces"][0]
    interface = surface["interface"]
    groups = {g["name"]: g for g in payload["Acquisition"]["receiver_groups"]}
    properties = model["subdomains"][0]["properties"]
    motion = groups["rover"]["motion"]
    return {
        "x_limits": _m(model["x_limits"], model["units"]),
        "origin": _m(payload["coordinate_systems"][0]["origin"]),
        "radius": _m(surface["r"]),
        "aperture": _m(interface["aperture"]),
        "fluid_density": _si(interface["constitutive"]["fluid_density"], "kg/m^3"),
        "wall_size": _m(well["nearfield"]["h0"]),
        "receiver": _m(
            groups["metres"]["coordinates"]["value"],
            groups["metres"]["coordinates"]["units"],
        ),
        "source": _m(
            payload["Acquisition"]["source_geometry"]["sources"][0]["coordinates"]
        ),
        "phi": _si(properties["phi"], "rad"),
        "theta": _si(properties["theta"], "rad"),
        "vp": _si(properties["vp"], "m/s"),
        "path": _m(motion["positions"]["value"], motion["positions"]["units"]),
        "rotation": _si(motion["rotation_angles"], "rad"),
    }


ACOUSTIC_METRES = {
    "x_limits": [0.0, 2000.0],
    "bottom": 1000.0,
    "salt_radius": 300.0,
    "blend_width": 20.0,
    "control_spacing": 500.0,
    "u_bound": [2000.0, 1000.0],
    "source_d1": 50.0,
    "source": [600.0, 20.0],
    "line": [[100.0, 60.0], [1900.0, 60.0]],
    "offsets": [[-2.0, 0.0], [2.0, 0.0]],
    "gauge_length": 10.0,
    "water_vp": 1500.0,
    "water_rho": 1000.0,
}

WELL_SI = {
    "x_limits": [0.0, 20.0],
    "origin": [100.0, 5.0],
    "radius": 0.1,
    "aperture": 0.001,
    "fluid_density": 1000.0,
    "wall_size": 0.002,
    "receiver": [[10.0, 20.0]],
    "source": [5.0, 20.0],
    "phi": 0.5,
    "theta": 0.25,
    "vp": 3000.0,
    "path": [[12.0, 20.0], [13.0, 20.0]],
    "rotation": [0.0, 1.0],
}


def _check(geometry, expected):
    for key, value in expected.items():
        np.testing.assert_allclose(geometry[key], value, rtol=1e-12, err_msg=key)


def test_legacy_geometry_loads_in_metres(tmp_path):
    sims, _ = _open(_copy_fixture(tmp_path))
    acoustic = _acoustic_geometry(_payload(sims["sim"]))
    _check(acoustic, ACOUSTIC_METRES)
    assert acoustic["dome_units"] == "km"
    _check(_well_geometry(_payload(sims["well"])), WELL_SI)
    assert sims["sim"].unit_defaults().resolve("length") == ("km", "legacy")


def test_legacy_project_round_trips_through_a_save(tmp_path):
    root = _copy_fixture(tmp_path)
    sims, project = _open(root)
    before = {name: _payload(sim) for name, sim in sims.items()}
    project.save()
    for sim in sims.values():
        sim.save()
        assert metadata_path(sim._file).is_file()
    reloaded, _ = _open(root)
    assert reloaded["sim"].unit_defaults().source_for("length") != "legacy"
    _check(_acoustic_geometry(_payload(reloaded["sim"])), ACOUSTIC_METRES)
    _check(_well_geometry(_payload(reloaded["well"])), WELL_SI)
    # The re-saved files carry units, so a third load reads the same.
    for name, sim in _open(root)[0].items():
        assert _payload(sim) == _payload(reloaded[name])
    assert before["sim"]["Model"]["units"] == "km"


def test_legacy_job_loads_with_its_legacy_simulation(tmp_path):
    root = _copy_fixture(tmp_path)
    job = BaseJob.load(root / "jobs" / "sim" / "freq" / "freq.json")
    with writing_tagged_quantities(True):
        payload = job.to_fs()
    # Saved output requests keep their meaning: the bare plane offset was read
    # by the solver in km, and is now written with that unit.
    planes = payload["Outputs"]["ParaView"][0]["target"]["selection"]
    assert planes[0]["value"] == {"value": 0.3, "units": "km"}
    _check(_acoustic_geometry(_payload(job.simulation)), ACOUSTIC_METRES)


def test_bare_angular_coordinates_in_a_legacy_file_raise(tmp_path):
    root = _copy_fixture(tmp_path)
    path = root / "simulations" / "well" / "well.json"
    data = json.loads(path.read_text())
    data["coordinate_systems"][0]["type"] = "cylindrical"
    path.write_text(json.dumps(data))
    with pytest.raises(LegacyUnitsError, match="cannot be told apart"):
        fs.SeismicSimulation.load(path)
