"""Imaging inputs follow the simulation's default units.

Each test authors the same physical imaging setup with bare SI numbers, with
bare numbers in km (km/s, g/cm^3, GPa) under ``Project(units=...)`` and with
Pint quantities, and checks that the solver inputs and the resolved values
agree: a bare number means the simulation's default unit, never a fixed one.
"""

import numpy as np
import pytest

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging.extension import Extension, HalfOffsets
from frequensolve.imaging.focusing import SourceAperture
from frequensolve.imaging.jobs import _source_taper, _spatial_window, _with_window_units
from frequensolve.imaging.misfit import Misfit, Preprocess
from frequensolve.imaging.problem import _MisfitPayload
from frequensolve.model.implicit_geometry import RBFSurface
from frequensolve.units import simulation_default_units, using_unit_defaults
from tests.test_default_units_payload import (
    KM,
    KM_UNITS,
    PINT,
    SI,
    Values,
    _plain,
    untagged_differences,
)

u = fs.ureg

SYSTEMS = {"si": (SI, None), "km": (KM, KM_UNITS), "pint": (PINT, None)}


def _simulation(tmp_path, system):
    scale, units = SYSTEMS[system]
    v = Values(scale)
    project = fs.Project(name=system, path=tmp_path / system, units=units)
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="shelf", dimension=2, x_limits=v.L([0.0, 4000.0]))
    model.add_surface(name="top", depth=v.L(0.0))
    model.add_layer(name="water", properties={"vp": v.V(1500.0), "rho": v.D(1000.0)})
    model.add_surface(name="seabed", depth=v.L(200.0))
    model.add_layer(name="sediment", properties={"vp": v.V(1900.0), "rho": v.D(2000.0)})
    model.add_surface(name="bottom", depth=v.L(1500.0))
    model += RBFSurface(
        name="salt_top",
        support_radius=v.L(800.0),
        centers=v.L([[1000.0, 900.0], [3000.0, 900.0]]),
        coefficients=v.L([-100.0, -200.0]),
        bias=v.L(50.0),
    )
    sim += model
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=v.L([[1000.0, 10.0], [2000.0, 10.0]]))
    sim += acquisition
    return sim, v


def _bind(tmp_path, system):
    sim, v = _simulation(tmp_path, system)
    space = im.ControlSpace(
        vp=im.DepthProfile(
            "vp", "sediment", spacing=v.L(400.0), limits=(v.V(1500.0), v.V(3000.0))
        ),
        rho=im.GridParameters("rho", "water", spacing=[v.L(1000.0), v.L(100.0)]),
        salt=im.InterfaceParameters("salt_top", maximum_displacement=v.L(150.0)),
        src=im.SourceParameters(position=True, signature=False),
    )
    return sim, space.bind(sim)


def test_bound_controls_write_the_same_physical_model(tmp_path):
    bound = {system: _bind(tmp_path, system)[1] for system in SYSTEMS}
    payloads = {}
    # in the simulation's defaults, as SeismicSimulation.to_fs writes them
    for system, b in bound.items():
        with using_unit_defaults(b.simulation.unit_defaults()):
            payloads[system] = _plain(
                b.simulation.model.to_fs(b.simulation.export_context())
            )
    assert untagged_differences(payloads["si"], payloads["km"]) == []
    assert untagged_differences(payloads["si"], payloads["pint"]) == []
    # same node count everywhere: spacing was not misread in other units
    sizes = {system: b.sizes for system, b in bound.items()}
    assert sizes["si"] == sizes["km"] == sizes["pint"]


def test_source_positions_are_metres_in_every_unit_system(tmp_path):
    for system in SYSTEMS:
        _, bound = _bind(tmp_path, system)
        state = im.ControlState.from_simulation(bound)
        np.testing.assert_allclose(state["source.2.position"], [2000.0, 10.0])


def test_material_limits_convert_to_the_block_units(tmp_path):
    bounds = {system: _bind(tmp_path, system)[1].block("vp") for system in SYSTEMS}
    # bare references are written in Sauce's registered km/s: bounds in km/s
    np.testing.assert_allclose(bounds["si"].lower, 1.5 - 1.9)
    np.testing.assert_allclose(bounds["si"].upper, 3.0 - 1.9)
    np.testing.assert_allclose(bounds["km"].lower, bounds["si"].lower)
    np.testing.assert_allclose(bounds["km"].upper, bounds["si"].upper)
    # a m/s reference keeps its own units
    np.testing.assert_allclose(bounds["pint"].lower, 1500.0 - 1900.0)


def test_mixed_unit_limits_compare_in_one_unit(tmp_path):
    sim, _ = _simulation(tmp_path, "si")

    def bounds(reference, limits):
        sim.model.layers["sediment"].set_property("vp", reference)
        block = im.ControlSpace(
            vp=im.DepthProfile("vp", "sediment", count=2, limits=limits)
        ).bind(sim)
        return block.bounds

    # bare limits are m/s whatever units the reference has
    lower, upper = bounds(1.9 * u.km / u.s, (1500.0, 3.0 * u.km / u.s))
    np.testing.assert_allclose(lower, 1.5 - 1.9)
    np.testing.assert_allclose(upper, 3.0 - 1.9)
    # quantity limits on a bare (m/s) reference: the registered km/s block
    lower, upper = bounds(1900.0, (1.5 * u.km / u.s, 3000.0 * u.m / u.s))
    np.testing.assert_allclose(lower, 1.5 - 1.9)
    np.testing.assert_allclose(upper, 3.0 - 1.9)
    with pytest.raises(ValueError, match="lower < upper"):
        im.DepthProfile(
            "vp", "sediment", count=2, limits=(3 * u.km / u.s, 2000 * u.m / u.s)
        )


def test_spacing_in_a_model_with_declared_units(tmp_path):
    project = fs.Project(name="p", path=tmp_path / "p")
    sim = project.new_simulation(name="sim", physics="acoustic", dimension=2)
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0.0, 4.0] * u.km)
    model.add_surface(name="top", depth=0.0 * u.km)
    model.add_layer(name="rock", properties={"vp": 2000.0, "rho": 2000.0})
    model.add_surface(name="bottom", depth=2.0 * u.km)
    sim += model
    bound = im.ControlSpace(
        vp=im.GridParameters("vp", "rock", spacing=[1000.0, 500.0 * u.m]),
        rho=im.DepthProfile("rho", "rock", datum="global", count=3),
    ).bind(sim)
    # bare 1000 m and 500 m spacings fit the km lattice as 1 km and 0.5 km
    lattice = bound.block("vp").control
    assert lattice.units == "km"
    np.testing.assert_allclose(lattice.axis_coordinates[0], [0, 1, 2, 3, 4])
    np.testing.assert_allclose(lattice.axis_coordinates[1], [0, 0.5, 1, 1.5, 2])
    # an extent-derived profile carries the model's units too
    profile = bound.block("rho").control
    assert profile.units == "km"
    np.testing.assert_allclose(profile.coordinates, [0.0, 1.0, 2.0])


def _payload(misfit, sim):
    from frequensolve.imaging.data import ObservedGroup

    group = ObservedGroup(name="line", observed="obs.h5")
    return _plain(_MisfitPayload(misfit, [group], sim.unit_defaults()).to_fs())


@pytest.mark.parametrize("system", ["km", "pint"])
def test_preprocess_lengths_and_velocities_follow_the_defaults(tmp_path, system):
    def misfit(v):
        return Misfit.l2(
            preprocess=[
                Preprocess.offset_taper(v.L(100.0), v.L(500.0)),
                Preprocess.slow_velocity_mute(v.V(300.0), v.V(600.0)),
            ],
            group_preprocess={"line": [Preprocess.scholte_notch(v.V(900.0))]},
        )

    si, _ = _simulation(tmp_path, "si")
    other, v = _simulation(tmp_path, system)
    reference = _payload(misfit(Values(SI)), si)
    assert untagged_differences(reference, _payload(misfit(v), other)) == []
    (notch,) = reference["receiver_groups"][0]["preprocess"]
    assert notch["params"]["phase_velocity"] == {"value": 900.0, "units": "m/s"}
    taper = reference["preprocess"]["hooks"][0]["params"]
    assert taper["d0"] == {"value": 100.0, "units": "m"}


def test_bare_preprocess_bounds_are_checked_once_units_are_known():
    with pytest.raises(ValueError, match="d1 must not be smaller"):
        Preprocess.offset_taper(0.5 * u.km, 100 * u.m)
    with pytest.raises(ValueError, match="pass_velocity must exceed"):
        Preprocess.slow_velocity_mute(0.6 * u.km / u.s, 300 * u.m / u.s)
    # a bare and a unit-bearing distance are compared when written
    Preprocess.offset_taper(100.0, 0.5 * u.km)


@pytest.mark.parametrize("system", ["km", "pint"])
def test_extension_lengths_follow_the_defaults(tmp_path, system):
    def extension(v, sim):
        bound = Extension(
            fields=[HalfOffsets("vp", v.L([[-25.0, 0.0], [25.0, 0.0]]))],
            damping=1.0,
            offset_penalty=1.0,
            offset_scale=v.L(50.0),
        ).with_default_length(simulation_default_units(sim, "length"))
        return bound

    si, _ = _simulation(tmp_path, "si")
    other, v = _simulation(tmp_path, system)
    a, b = extension(Values(SI), si), extension(v, other)
    assert untagged_differences(_plain(a.to_fs()), _plain(b.to_fs())) == []
    assert a.offset_scale_meters() == pytest.approx(b.offset_scale_meters()) == 50.0
    np.testing.assert_allclose(a.fields[0].coordinates(), b.fields[0].coordinates())


@pytest.mark.parametrize("system", ["km", "pint"])
def test_sensitivity_windows_follow_the_defaults(tmp_path, system):
    def requests(v, sim):
        with using_unit_defaults(sim.unit_defaults()):
            return _plain(
                [
                    _with_window_units(
                        _source_taper({"d0": v.L(20.0), "d1": v.L(40.0)})
                    ),
                    _with_window_units(
                        _spatial_window(
                            {"axis": "z", "minimum": v.L(0.0), "maximum": v.L(500.0)}
                        )
                    ),
                ]
            )

    si, _ = _simulation(tmp_path, "si")
    other, v = _simulation(tmp_path, system)
    si_requests, other_requests = requests(Values(SI), si), requests(v, other)
    for a, b in zip(si_requests, other_requests):
        scale = u.Quantity(1.0, b["units"]).to(a["units"]).magnitude
        for key in a:
            if key not in ("units", "axis"):
                assert a[key] == pytest.approx(b[key] * scale)


@pytest.mark.parametrize("system", ["km", "pint"])
def test_focusing_aperture_lengths_follow_the_defaults(tmp_path, system):
    si, _ = _simulation(tmp_path, "si")
    other, v = _simulation(tmp_path, system)

    def nodes(aperture, sim):
        default = simulation_default_units(sim, "length")
        return aperture.nodes(np.array([[1000.0, 10.0]]), "m", default)

    reference = nodes(
        SourceAperture(100.0, 50.0, bounds=[(None, None), (5.0, None)]), si
    )
    value = nodes(
        SourceAperture(v.L(100.0), v.L(50.0), bounds=[(None, None), (v.L(5.0), None)]),
        other,
    )
    for a, b in zip(reference, value):
        np.testing.assert_allclose(a, b)
