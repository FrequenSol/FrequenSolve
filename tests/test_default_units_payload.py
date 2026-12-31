"""Bare numbers never reach the solver input untagged.

The same physical simulations are authored three times: with bare SI numbers
and no defaults, with bare numbers in km, km/s, g/cm^3 and GPa under
``Project(units=...)``, and with Pint quantities. Every number that differs
between the two bare payloads must sit under a ``units`` entry that differs
too; a number written bare would be read in the solver's own fallback unit.

For a solver that lists ``units.tagged_quantities`` every dimensional number is
written with its units, so no bare number may remain apart from dimensionless
ones. Bare angles are degrees unless ``Project(units={"angle": ...})`` says
otherwise.
"""

import json

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.geometry.frame import (
    CoordinateSystem,
    CoordinateValue,
    _frames_in_scope,
)
from frequensolve.geometry.grids import CartesianGrid
from frequensolve.model.implicit_geometry import RBFSurface
from frequensolve.model.parameterization import HatControl, ParameterizedProperty
from frequensolve.simulation.jobs.eikonal import (
    EikonalJob,
    EikonalReceivers,
    EikonalSources,
)
from frequensolve.units import using_unit_defaults, writing_tagged_quantities
from frequensolve.util.encoders import CustomJSONEncoder

u = fs.ureg

SI = {"length": 1.0, "velocity": 1.0, "density": 1.0, "pressure": 1.0}
KM = {"length": 1e-3, "velocity": 1e-3, "density": 1e-3, "pressure": 1e-9}
KM_UNITS = {"length": "km", "velocity": "km/s", "density": "g/cm^3", "pressure": "GPa"}
PINT = {
    "length": u.m,
    "velocity": u.m / u.s,
    "density": u.kg / u.m**3,
    "pressure": u.Pa,
}


class Values:
    """Turn SI magnitudes into bare numbers or quantities of one unit system."""

    def __init__(self, scale):
        self.scale = scale

    def _make(self, dimension, value):
        value = np.asarray(value, dtype=float)
        factor = self.scale[dimension]
        if not isinstance(factor, float):
            return value * factor if value.ndim else float(value) * factor
        scaled = value * factor
        return scaled.tolist() if scaled.ndim else float(scaled)

    def L(self, value):
        return self._make("length", value)

    def V(self, value):
        return self._make("velocity", value)

    def D(self, value):
        return self._make("density", value)

    def P(self, value):
        return self._make("pressure", value)


def _acoustic(tmp_path, name, scale, units=None):
    v = Values(scale)
    project = fs.Project(name=name, path=tmp_path / name, units=units)
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)

    x = np.linspace(0.0, 2000.0, 9)
    model = fs.LayeredModel(name="model", dimension=2, x_limits=v.L([0.0, 2000.0]))
    model.add_surface(name="top", depth=v.L(0.0))
    model.add_layer(name="water", properties={"vp": v.V(1500.0), "rho": v.D(1000.0)})
    model.add_surface(name="dome", x=v.L(x), depth=v.L(500 - 100 * np.sin(x / 700)))
    model += RBFSurface(
        name="salt",
        support_radius=v.L(300.0),
        centers=v.L([[1000.0, 700.0]]),
        coefficients=v.L([-50.0]),
        bias=v.L(20.0),
    )
    controlled = ParameterizedProperty(
        v.V(2500.0),
        id="background",
        transform="identity",
        control=HatControl(
            axis="z", origin=v.L(0.0), spacing=v.L(500.0), coefficients=[0, 0, 0]
        ),
    )
    blend = fs.BlendProperty(
        "salt", width=v.L(20.0), inside=v.V(4500.0), outside=controlled
    )
    model.add_layer(name="rock", properties={"vp": blend, "rho": v.D(2200.0)})
    model.add_surface(name="bottom", depth=v.L(1000.0))
    sim += model

    sim.mesh = fs.MeshManager(
        fs.HexMeshGenerator(
            l_bound=v.L([0.0, 0.0]), u_bound=v.L([2000.0, 1000.0]), n=[4, 2]
        )
    )
    sim.mesh.set_adapt(order=3, elems_per_wave=2.0, f_adapt=10.0, f_low=5.0)
    sim.mesh.set_source_grading(d1=v.L(50.0), factor=4.0)
    sim.mesh.add_surface_grading("dome", d1=v.L(30.0), factor=2.0)
    sim += fs.BoundaryCondition(
        name="surface", boundaries=["z_min"], conditions=["free"]
    )
    sim += fs.PML(boundaries=["x_min", "x_max", "z_max"], max_thickness=v.L(200.0))
    sim += fs.BoundaryCondition(
        name="absorbing",
        boundaries=["z_max"],
        conditions=["pml"],
        pml_advanced={"cfs_frequency": 2.0},
    )

    acquisition = fs.Acquisition()
    acquisition.add_sources(
        kind="pressure_monopole",
        coords=v.L([[600.0, 20.0], [1400.0, 20.0]]),
        names=["shot", "shot_2"],
    )
    node = fs.ReceiverNode(name="hydrophone")
    node.add_component(name="p", field="pressure")
    acquisition.add_receiver_group(
        name="line", device=node, coords=v.L([[100.0, 60.0], [1900.0, 60.0]])
    )
    array = fs.ReceiverArray(
        components=[fs.ReceiverComponent(name="p", field="pressure")],
        offsets=v.L([[-2.0, 0.0], [2.0, 0.0]]),
    )
    acquisition.add_receiver_group(
        name="array", device=array, coords=v.L([[500.0, 80.0]])
    )
    fiber = fs.ReceiverFiber(gauge_length=v.L(10.0), channel_spacing=v.L(5.0))
    acquisition.add_receiver_group(
        name="das", device=fiber, coords=v.L([[200.0, 100.0], [1800.0, 100.0]])
    )
    sim += acquisition

    outputs = [
        fs.VtkOutput.surface(
            name="slice",
            fields=["pressure"],
            plane=fs.AxisAlignedPlane(axis="z", value=v.L(300.0)),
        ),
        fs.VtkOutput.grid(
            fs.CartesianGrid(n=[5, 3], x0=v.L([0.0, 0.0]), x1=v.L([2000.0, 1000.0])),
            name="grid",
            fields=["pressure"],
        ),
    ]
    frequency = fs.FrequencyDomainJob("freq", sim, [10.0], outputs=outputs)

    moving = sim.copy("moving")
    moving.acquisition.source_geometry.sources[0].motion = fs.Motion(
        [0, 1] * u.s, v.L([[600.0, 20.0], [700.0, 20.0]])
    )
    transient = fs.TransientJob(
        "transient",
        moving,
        time=fs.TimeIntegration(0, 0.5, dt=1e-3),
        source=fs.TimeFunction.ricker(10, delay=0.15),
        outputs=fs.TraceOutput(schedule=fs.TimeOutput(times=[0.1, 0.2])),
    )
    eikonal = EikonalJob(
        "eikonal",
        sim,
        sources=EikonalSources.acquisition(["shot"], incidence_slot=1),
        receivers=EikonalReceivers.acquisition(["line"]),
    )
    return {
        "simulation": sim.to_fs(),
        "moving": moving.to_fs(),
        "frequency": frequency.to_fs(),
        "transient": transient.to_fs(),
        "eikonal": eikonal.to_fs(),
    }


def _elastic(tmp_path, name, scale, units=None):
    v = Values(scale)
    project = fs.Project(name=name, path=tmp_path / name, units=units)
    sim = project.new_simulation(name="sim", physics="elastic", dimension=2)
    model = fs.LayeredModel(dimension=2, x_limits=v.L([0.0, 10.0]))
    model.add_surface(name="top", depth=v.L(0.0))
    model.add_layer(
        name="rock",
        physics="elastic",
        properties={"Vp": v.V(3000.0), "Vs": v.V(1500.0), "rho": v.D(2400.0)},
    )
    model.add_fracture(
        name="crack",
        depth=v.L(8.0),
        gap=v.L(1e-3),
        fracture_model="lower_dimensional_fluid",
        constitutive={"fluid_density": v.D(1000.0), "fluid_bulk_modulus": v.P(2.25e9)},
    )
    model.add_surface(name="bottom", depth=v.L(20.0))
    well = model.add_borehole(name="well", x=v.L(0.0))
    well.add_layer(
        "casing",
        width=v.L(0.1),
        physics="elastic",
        properties={"Vp": v.V(5900.0), "Vs": v.V(3200.0), "rho": v.D(7850.0)},
    )
    sim += model
    sim.mesh = fs.MeshManager(
        fs.HexMeshGenerator(
            l_bound=v.L([0.0, 0.0]), u_bound=v.L([10.0, 20.0]), n=[2, 2]
        )
    )
    return {"elastic": sim.to_fs()}


def _plain(payload):
    return json.loads(json.dumps(payload, cls=CustomJSONEncoder))


def _units_tags(node):
    return {key: value for key, value in node.items() if "units" in str(key).lower()}


def _is_value_with_units(node):
    return set(node) == {"value", "units"} and isinstance(node["units"], str)


def _physical_differences(a, b, path):
    """``{value, units}`` pairs must hold the same physical value."""

    try:
        left = u.Quantity(np.asarray(a["value"], dtype=float), a["units"])
        right = u.Quantity(np.asarray(b["value"], dtype=float), b["units"])
        same = np.allclose(left.to(right.units).magnitude, right.magnitude, rtol=1e-9)
    except Exception as exc:
        return [f"{path}: {a} vs {b} ({type(exc).__name__})"]
    return [] if same else [f"{path}: {a} != {b}"]


def untagged_differences(a, b, path="", tagged=False):
    """Paths whose numbers differ with no differing ``units`` above them."""

    if isinstance(a, dict) and isinstance(b, dict):
        if _is_value_with_units(a) and _is_value_with_units(b):
            return _physical_differences(a, b, path)
        tagged = tagged or _units_tags(a) != _units_tags(b)
        out = []
        for key in sorted(set(a) | set(b), key=str):
            if key in a and key in b:
                out += untagged_differences(a[key], b[key], f"{path}/{key}", tagged)
            elif not tagged:
                out.append(f"{path}/{key} (only in one payload)")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [] if tagged else [f"{path} (length {len(a)} != {len(b)})"]
        out = []
        for index, (x, y) in enumerate(zip(a, b)):
            out += untagged_differences(x, y, f"{path}[{index}]", tagged)
        return out
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool):
        if not np.isclose(a, b, rtol=1e-9, atol=0) and not tagged:
            return [f"{path}: {a} != {b}"]
    return []


def _payloads(builder, tmp_path):
    si = builder(tmp_path / "si", "p", SI)
    km = builder(tmp_path / "km", "p", KM, units=KM_UNITS)
    return si, km


@pytest.mark.parametrize("builder", [_acoustic, _elastic], ids=["acoustic", "elastic"])
def test_bare_numbers_are_written_with_their_units(tmp_path, builder):
    si, km = _payloads(builder, tmp_path)
    problems = {
        name: untagged_differences(_plain(si[name]), _plain(km[name])) for name in si
    }
    assert {name: rows for name, rows in problems.items() if rows} == {}


@pytest.mark.parametrize("builder", [_acoustic, _elastic], ids=["acoustic", "elastic"])
def test_bare_si_numbers_serialize_like_quantities(tmp_path, builder):
    bare = builder(tmp_path / "bare", "p", SI)
    pint = builder(tmp_path / "pint", "p", PINT)
    for name in bare:
        assert untagged_differences(_plain(bare[name]), _plain(pint[name])) == [], name


# Bare numbers that carry no units in the solver contract.
DIMENSIONLESS_KEYS = {
    "adapt_sources",
    "amplitude",
    "amplitude_ratio",
    "coefficients",
    "dimension",
    "elems_per_wave",
    "factor",
    "incidence_slot",
    "max_volume_ratio",
    "order",
    "source_id",
    "stride",
}


def bare_dimensional_numbers(node, path="", tagged=False):
    """Paths of numbers with no ``units`` entry above them."""

    if isinstance(node, dict):
        tagged = tagged or any("units" in str(key).lower() for key in node)
        out = []
        for key, value in node.items():
            if str(key) in DIMENSIONLESS_KEYS:
                continue
            out += bare_dimensional_numbers(value, f"{path}/{key}", tagged)
        return out
    if isinstance(node, list):
        return sorted(
            {
                item
                for value in node
                for item in bare_dimensional_numbers(value, f"{path}[]", tagged)
            }
        )
    if isinstance(node, (int, float)) and not isinstance(node, bool) and not tagged:
        return [path]
    return []


@pytest.mark.parametrize("builder", [_acoustic, _elastic], ids=["acoustic", "elastic"])
def test_tagged_payloads_hold_no_bare_dimensional_number(tmp_path, builder):
    with writing_tagged_quantities(True):
        payloads = builder(tmp_path, "p", SI)
    bare = {
        name: bare_dimensional_numbers(_plain(payload), name)
        for name, payload in payloads.items()
    }
    assert {name: paths for name, paths in bare.items() if paths} == {}


@pytest.mark.parametrize("builder", [_acoustic, _elastic], ids=["acoustic", "elastic"])
def test_tagged_and_bare_contract_values_match(tmp_path, builder):
    with writing_tagged_quantities(True):
        tagged = builder(tmp_path / "tagged", "p", SI)
    bare = builder(tmp_path / "bare", "p", SI)
    for name in tagged:
        assert untagged_differences(_plain(tagged[name]), _plain(bare[name])) == []
        assert untagged_differences(_plain(bare[name]), _plain(tagged[name])) == []


def _angles(tmp_path, name, angle, units=None):
    """Angles in deferred inputs, written in the default angle in scope."""

    project = fs.Project(name=name, path=tmp_path / name, units=units)
    sim = project.new_simulation(name="sim", physics="elastic", dimension=2)
    sim.add_coordinate_system(CoordinateSystem(type="cylindrical", name="well"))
    model = fs.LayeredModel(dimension=2, x_limits=[0.0, 10.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(
        name="rock",
        physics="elastic",
        properties={
            "Vp": 3000.0,
            "Vs": 1500.0,
            "rho": 2400.0,
            "epsilon": 0.1,
            "phi": angle(20.0),
            "theta": angle(10.0),
        },
    )
    model.add_surface(name="bottom", depth=20.0)
    sim += model
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="pressure_monopole", coords=[[5.0, 1.0]])
    fiber = fs.ReceiverFiber(gauge_length=10.0, radius=0.05, angle=angle(30.0))
    acquisition.add_receiver_group(
        name="das", device=fiber, coords=[[2.0, 10.0], [8.0, 10.0]]
    )
    sim += acquisition
    with using_unit_defaults(sim.unit_defaults()), _frames_in_scope(sim):
        theta = angle(90.0)
        point = CoordinateValue([100.0, theta, 5.0], system="well").to_fs()
        grid = CartesianGrid(
            dims=["r", "theta", "z"],
            x0=[0.0, angle(0.0), 0.0],
            x1=[10.0, angle(180.0), 5.0],
            n=[2, 3, 2],
            system="well",
        ).to_fs()
    return {"simulation": sim.to_fs(), "point": point, "grid": grid}


ANGLES = {
    "degrees": (lambda degrees: degrees, None),
    "radians": (lambda degrees: float(np.deg2rad(degrees)), {"angle": "rad"}),
    "pint": (lambda degrees: degrees * u.deg, None),
}


@pytest.mark.parametrize("tagged", [False, True], ids=["bare", "tagged"])
@pytest.mark.parametrize("variant", ["radians", "pint"])
def test_bare_angles_follow_the_default_angle(tmp_path, variant, tagged):
    angle, units = ANGLES[variant]
    reference_angle, _ = ANGLES["degrees"]
    with writing_tagged_quantities(tagged):
        reference = _angles(tmp_path / "deg", "p", reference_angle)
        other = _angles(tmp_path / variant, "p", angle, units=units)
    for name in reference:
        a, b = _plain(reference[name]), _plain(other[name])
        assert untagged_differences(a, b) == [], name
    point = _plain(reference["point"])
    assert point["units"] == ["m", "deg", "m"]
    assert _plain(reference["grid"])["units"] == ["m", "deg", "m"]
    if tagged:
        assert bare_dimensional_numbers(_plain(other["simulation"])) == []


def test_early_resolved_angles_read_bare_degrees():
    pint = fs.Motion([0, 1], [[0, 0], [1, 0]], rotation_angles=[0, 90] * u.deg)
    bare = fs.Motion([0, 1], [[0, 0], [1, 0]], rotation_angles=[0, 90])
    np.testing.assert_allclose(bare.rotation_angles, pint.rotation_angles)
    with writing_tagged_quantities(True):
        payload = bare.to_fs()
    assert payload["rotation_angles"]["units"] == "rad"
    np.testing.assert_allclose(payload["rotation_angles"]["value"], [0, np.pi / 2])


def test_saved_tagged_output_request_matches_the_live_request(tmp_path):
    payloads = {}
    for tagged in (False, True):
        project = fs.Project(name=f"p{int(tagged)}", path=tmp_path / str(tagged))
        sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
        sim.mesh.set_adapt(elems_per_wave=2.0, f_adapt=10.0)
        job = fs.TransientJob(
            "td",
            sim,
            time=fs.TimeIntegration(0.0, 0.4, dt=1e-3),
            source=fs.TimeFunction.ricker(10.0, delay=0.12),
            outputs=fs.TraceOutput(schedule=fs.TimeOutput(times=[0.1, 0.2])),
        )
        with writing_tagged_quantities(tagged):
            job.save()
        saved = json.loads(job.job_file.read_text())
        payloads[tagged] = saved
        digest = saved["artifact_contract"]["output_request"]["digest"]
        assert job.effective_output_request_fingerprint() == digest
    assert payloads[True]["Time"]["end"] == {"value": 0.4, "units": "s"}
    assert payloads[False]["Time"]["end"] == 0.4


def test_plain_saves_keep_the_form_a_run_wrote(tmp_path):
    project = fs.Project(name="p", path=tmp_path)
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    sim.mesh.set_adapt(elems_per_wave=2.0, f_adapt=10.0)
    job = fs.FrequencyDomainJob("fd", sim, [4.0, 6.0])
    job.save()
    assert json.loads(job.job_file.read_text())["f_list"] == [4.0, 6.0]

    with writing_tagged_quantities(True):
        job.save()
    files = [job.job_file, sim._file]
    ran = [path.read_bytes() for path in files]
    assert json.loads(ran[0])["f_list"]["units"] == "Hz"

    reopened = fs.Project.load(tmp_path / "p.json")
    for save in (job.save, sim.save, project.save, reopened.save):
        save()
        assert [path.read_bytes() for path in files] == ran

    # Submitting to a solver that reads bare numbers still switches the form.
    with writing_tagged_quantities(False):
        job.save()
    assert json.loads(job.job_file.read_text())["f_list"] == [4.0, 6.0]
    job.save()
    assert json.loads(job.job_file.read_text())["f_list"] == [4.0, 6.0]


def test_saving_a_job_leaves_other_simulations_in_their_form(tmp_path):
    project = fs.Project(name="p", path=tmp_path)
    jobs = []
    for name in ("ran", "new"):
        sim = project.new_simulation(name=name, physics="acoustic", dimension=2)
        sim.mesh.set_adapt(elems_per_wave=2.0, f_adapt=10.0)
        jobs.append(fs.FrequencyDomainJob(f"fd_{name}", sim, [4.0]))
    ran, new = jobs
    with writing_tagged_quantities(True):
        ran.save()
    before = ran.simulation._file.read_bytes()

    new.save()
    assert ran.simulation._file.read_bytes() == before
    with writing_tagged_quantities(False):
        new.save()
    assert ran.simulation._file.read_bytes() == before
