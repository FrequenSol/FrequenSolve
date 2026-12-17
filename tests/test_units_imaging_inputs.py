"""Bare dimensional imaging inputs: read in the default units and reported."""

import json

import numpy as np
import pytest

import frequensolve.imaging as im
from frequensolve.imaging._artifacts import ControlVectorFile, SmoothingConfig
from frequensolve.imaging._native_regularization import (
    bare_native_inputs,
    resolve_native_units,
)
from frequensolve.imaging.hv_attributes import HVAttribute
from frequensolve.imaging.jobs import ControlGradientJob, MeshAdaptationJob
from frequensolve.simulation.simulation import SeismicSimulation
from frequensolve.units import (
    UnitDefaults,
    check_units,
)
from frequensolve.units import ureg as u
from frequensolve.units import (
    using_unit_defaults,
    writing_tagged_quantities,
)
from frequensolve.util.encoders import CustomJSONEncoder
from tests.imaging_fakes import FakeImagingSite, layered_simulation

pytestmark = pytest.mark.unit

KM = {"length": "km", "velocity": "km/s", "density": "g/cm^3", "pressure": "GPa"}


def _rows(obj):
    return {m.path: m.assumed for m in check_units(obj)}


def _job_rows(owner, *prefixes):
    """Rows of ``owner.check_units()`` (a job or a problem) under ``prefixes``."""

    return {
        m.path: m.assumed for m in owner.check_units() if m.path.startswith(prefixes)
    }


# -- smoothing reference wavelength (km contract) ------------------------------


def test_bare_reference_wavelength_is_the_default_length_written_in_km():
    config = SmoothingConfig(
        kind="tv", wavelength_fraction=0.25, reference_wavelength=400.0
    )

    assert config.to_control_fs()["reference_wavelength"] == pytest.approx(0.4)
    assert config.reference_length() == pytest.approx(0.1)
    assert config.resolved_alpha() == pytest.approx(0.1**2)
    assert _rows(config) == {"reference_wavelength": "m"}


def test_reference_wavelength_quantity_and_project_default_agree():
    quantity = SmoothingConfig(
        kind="tv", wavelength_fraction=0.25, reference_wavelength=0.4 * u.km
    )
    bare = SmoothingConfig(
        kind="tv", wavelength_fraction=0.25, reference_wavelength=0.4
    )

    assert quantity.to_control_fs()["reference_wavelength"] == pytest.approx(0.4)
    assert _rows(quantity) == {}
    with using_unit_defaults(UnitDefaults(project=KM)):
        assert bare.to_control_fs() == quantity.to_control_fs()
        assert _rows(bare) == {"reference_wavelength": "km"}


def test_reference_wavelength_round_trips_through_the_solver_payload():
    config = SmoothingConfig(
        kind="tikhonov", wavelength_fraction=0.5, reference_wavelength=250 * u.m
    )
    payload = config.to_control_fs()

    loaded = SmoothingConfig.from_value(payload)

    assert loaded.to_control_fs() == payload
    assert _rows(loaded) == {}
    with writing_tagged_quantities():
        tagged = config.to_control_fs()["reference_wavelength"]
    assert tagged == {"value": pytest.approx(0.25), "units": "km"}
    reloaded = SmoothingConfig.from_value({**payload, "reference_wavelength": tagged})
    assert reloaded.reference_length() == pytest.approx(config.reference_length())


def test_bound_regularization_fixes_bare_lengths_and_scales(tmp_path):
    sim = layered_simulation(tmp_path / "project")
    space = im.ControlSpace(
        vp=im.DepthProfile("vp", "sediment", count=5),
        rho=im.DepthProfile("rho", "sediment", count=3),
    ).bind(sim)
    units = {
        b.name: b.value_units
        for b in space.resolved_blocks
        if b.name.startswith("model.")
    }
    spec = im.NativeRegularization(
        SmoothingConfig(kind="tikhonov", reference_wavelength=400.0),
        fractional_scales={"vp": 800.0, "rho": 2.0 * u.g / u.cm**3},
    )

    resolved = resolve_native_units(spec, space, sim)

    assert resolved.smoothing.to_control_fs()["reference_wavelength"] == pytest.approx(
        0.4
    )
    assert resolved.fractional_scales["vp"] == pytest.approx(
        (800.0 * u.m / u.s).to(units["model.vp"]).magnitude
    )
    assert resolved.fractional_scales["rho"] == pytest.approx(
        (2.0 * u.g / u.cm**3).to(units["model.rho"]).magnitude
    )
    rows = {path: dimension for path, dimension, _ in bare_native_inputs(spec, space)}
    assert set(rows) == {
        "regularization.smoothing.reference_wavelength",
        "regularization.fractional_scales['vp']",
    }


# -- control blocks --------------------------------------------------------------


def test_block_specs_report_bare_spacing_and_limits():
    space = im.ControlSpace(
        vp=im.DepthProfile("vp", "sediment", spacing=100.0, limits=(1500.0, 4000.0)),
        rho=im.DepthProfile(
            "rho", "sediment", count=3, limits=(1.5 * u.g / u.cm**3, 3 * u.g / u.cm**3)
        ),
        top=im.InterfaceParameters("salt_top", maximum_displacement=50.0),
    )

    assert _rows(space) == {
        "vp.spacing": "m",
        "vp.limits": "m/s",
        "top.maximum_displacement": "m",
    }
    with using_unit_defaults(UnitDefaults(project=KM)):
        assert _rows(space) == {
            "vp.spacing": "km",
            "vp.limits": "km/s",
            "top.maximum_displacement": "km",
        }


def test_mesh_limits_bare_and_quantity_give_the_same_bounds(tmp_path):
    sim = layered_simulation(tmp_path / "project")

    def bounds(limits):
        space = im.ControlSpace(
            mesh=im.MeshParameters(
                "vp", "sediment", frequency=8.0, epw=2.0, limits=limits
            )
        )
        block = space.bind(sim).block("model.mesh")
        return block.lower, block.upper, _rows(space)

    low, high, rows = bounds((1500.0, 4000.0))
    q_low, q_high, q_rows = bounds((1.5 * u.km / u.s, 4.0 * u.km / u.s))

    assert (low, high) == pytest.approx((q_low, q_high))
    assert rows == {"mesh.limits": "m/s"}
    assert q_rows == {}


def test_installed_coefficients_are_written_in_the_block_units(tmp_path):
    from frequensolve.imaging.problem import _install_material

    sim = layered_simulation(tmp_path / "project")
    bound = im.ControlSpace(
        vp=im.DepthProfile("vp", "sediment", count=3),
        s=im.DepthProfile("rho", "sediment", count=3, transform="inverse"),
    ).bind(sim)
    units = {b.name: b.value_units for b in bound.resolved_blocks}

    _install_material(bound.simulation, "vp", np.array([0.1, 0.2, 0.3]))
    _install_material(bound.simulation, "s", np.array([0.5, 0.5, 0.5]))

    payload = json.loads(
        json.dumps(bound.simulation.model.to_fs(), cls=CustomJSONEncoder)
    )
    blocks = _parameterized(payload)
    # The solver input carries the block values in the block's units.
    assert blocks["vp"]["units"] == units["model.vp"]
    np.testing.assert_allclose(
        blocks["vp"]["parameterized"]["control"]["coefficients"], [0.1, 0.2, 0.3]
    )
    np.testing.assert_allclose(
        blocks["s"]["parameterized"]["control"]["coefficients"], [0.5, 0.5, 0.5]
    )


def _parameterized(node):
    """Return ``{block id: parameterized property payload}`` found in ``node``."""

    found = {}
    if isinstance(node, dict):
        if "parameterized" in node:
            found[node["parameterized"]["id"]] = node
        for value in node.values():
            found.update(_parameterized(value))
    elif isinstance(node, list):
        for value in node:
            found.update(_parameterized(value))
    return found


# -- problems and their jobs ------------------------------------------------------


def _problem(tmp_path, **kwargs):
    sim = layered_simulation(tmp_path / "project")
    options = dict(
        controls=im.ControlSpace(
            vp=im.DepthProfile(
                "vp", "sediment", spacing=100.0, limits=(1500.0, 4000.0)
            ),
            rho=im.DepthProfile("rho", "sediment", count=3),
        ),
        observed={"surface": tmp_path / "observed.h5"},
        frequencies=[4.0, 6.0],
        site=FakeImagingSite(seed=7),
        name="fwi",
        misfit=im.Misfit.l2(
            preprocess=[im.Preprocess.offset_taper(d0=100.0, d1=500.0)]
        ),
    )
    options.update(kwargs)
    return im.ImagingProblem(sim, **options)


def test_problem_reports_control_misfit_and_smoothing_inputs(tmp_path):
    problem = _problem(
        tmp_path,
        smoothing=SmoothingConfig(kind="tv", reference_wavelength=300.0),
    )

    report = problem.check_units()

    assert _job_rows(problem, "controls", "misfit", "smoothing") == {
        "controls.vp.spacing": "m",
        "controls.vp.limits": "m/s",
        "misfit.preprocess[0].params['d0']": "m",
        "misfit.preprocess[0].params['d1']": "m",
        "smoothing.reference_wavelength": "m",
    }
    # The authored simulation is part of the problem's inputs.
    assert any(m.path.startswith("simulation.") for m in report)


def test_problem_jobs_report_the_control_space_and_misfit(tmp_path):
    problem = _problem(tmp_path)
    job = problem._linearize_job(problem.space, None, gradient=True)
    problem.backend._attach_unit_sources(job)

    assert _job_rows(job, "controls", "misfit") == {
        "controls.vp.spacing": "m",
        "controls.vp.limits": "m/s",
        "misfit.preprocess[0].params['d0']": "m",
        "misfit.preprocess[0].params['d1']": "m",
    }


# -- misfit hooks --------------------------------------------------------------------


def test_preprocess_reports_bare_dimensional_parameters_only():
    bare = im.Preprocess.offset_taper(d0=100.0, d1=500.0)
    tagged = im.Preprocess.offset_taper(d0=100.0, d1=500.0, units="km")
    fraction = im.Preprocess.offset_taper(d0=0.1, d1=0.2, scale="domain_fraction")
    mute = im.Preprocess.slow_velocity_mute(300.0, 600 * u.m / u.s)

    assert _rows(bare) == {"params['d0']": "m", "params['d1']": "m"}
    assert _rows(tagged) == {}
    assert _rows(fraction) == {}
    assert _rows(mute) == {"params['stop_velocity']": "m/s"}


def test_misfit_reports_shared_and_group_hooks():
    misfit = im.Misfit.l2(
        preprocess=[im.Preprocess.offset_taper(d0=100 * u.m, d1=500 * u.m)],
        group_preprocess={"surface": [im.Preprocess.offset_taper(d0=50.0, d1=80.0)]},
    )

    with using_unit_defaults(UnitDefaults(project=KM)):
        assert _rows(misfit) == {
            "group_preprocess['surface'][0].params['d0']": "km",
            "group_preprocess['surface'][0].params['d1']": "km",
        }


# -- jobs ------------------------------------------------------------------------------


def _born(tmp_path, **kwargs):
    simulation = SeismicSimulation(
        name="controlled", physics="acoustic", dimension=2, project_path=tmp_path
    )
    direction = tmp_path / "direction.h5"
    direction.write_bytes(b"direction")
    return ControlGradientJob(
        "born", simulation, [4.0], kind="born", direction=direction, **kwargs
    )


def test_control_gradient_reports_bare_taper_and_window_lengths(tmp_path):
    bare = _born(
        tmp_path,
        source_taper={"d0": 20.0, "d1": 40.0},
        spatial_window={"axis": "x", "minimum": 250.0, "maximum": 750.0},
    )
    tagged = _born(
        tmp_path,
        source_taper={"d0": 20 * u.m, "d1": 40 * u.m},
        spatial_window={"axis": "x", "minimum": 250.0, "maximum": 750.0, "units": "m"},
    )

    assert _job_rows(bare, "source_taper", "spatial_window") == {
        "source_taper['d0']": "m",
        "source_taper['d1']": "m",
        "spatial_window['minimum']": "m",
        "spatial_window['maximum']": "m",
    }
    assert _job_rows(tagged, "source_taper", "spatial_window") == {}


def test_mesh_adaptation_reads_a_bare_smoothing_length_in_the_default(tmp_path):
    sim = SeismicSimulation(
        name="controlled", physics="acoustic", dimension=2, project_path=tmp_path
    )
    sim.units.defaults["length"] = "km"
    sim.save()
    source = im.FWIOperatorJob(
        "mesh_source",
        sim,
        [4.0],
        action="linearize",
        active=["model.vp"],
        state="state.json",
        covector="g.h5",
    )

    def job(length):
        return MeshAdaptationJob(
            source,
            input_vector=ControlVectorFile({"model.vp": [0.2, 0.3]}),
            property_spaces={
                "vp": {"artifact": str(tmp_path / "s.h5"), "frequency": 8.0, "epw": 2.0}
            },
            source_identity="accepted-state",
            frequency=8.0,
            transfer="l2",
            smoothing_length=length,
        )

    bare, quantity = job(0.125), job(125 * u.m)

    assert bare.smoothing_length == pytest.approx(125.0)
    assert quantity.smoothing_length == pytest.approx(125.0)
    assert _job_rows(bare, "smoothing_length") == {"smoothing_length": "km"}
    assert _job_rows(quantity, "smoothing_length") == {}


# -- extension, transfer, stage and auxiliary objectives ------------------------------


def test_extension_reports_bare_half_offsets_and_offset_scale():
    bare = im.Extension(
        fields=im.HalfOffsets("vp", [[0.0, 0.0], [100.0, 0.0]]),
        offset_penalty=1.0,
        offset_scale=50.0,
    )
    tagged = im.Extension(
        fields=im.HalfOffsets("vp", [[0.0, 0.0], [100.0, 0.0]], units="m"),
        offset_penalty=1.0,
        offset_scale=50 * u.m,
    )

    assert _rows(bare) == {"offset_scale": "m", "fields[0].half_offsets": "m"}
    assert _rows(tagged) == {}


def test_transfer_and_stage_report_bare_smoothing_lengths():
    transfer = im.Transfer.l2(smooth=100.0)
    stage = im.Stage(
        frequencies=[4.0],
        iterations=2,
        controls={"vp": im.DepthProfile("vp", "sediment", count=4)},
        mesh_transfer="l2",
        mesh_smoothing_length=50.0,
    )

    assert _rows(transfer) == {"smoothing_length": "m"}
    assert _rows(im.Transfer.l2(smooth=100 * u.m)) == {}
    with using_unit_defaults(UnitDefaults(project=KM)):
        assert _rows(stage) == {"mesh_smoothing_length": "km"}


def test_hv_scale_illumination_and_attribute_width_are_reported():
    assert _rows(im.HV(scale=2.0)) == {"scale": "Pa"}
    assert _rows(im.HV(scale=2.0 * u.Pa)) == {}
    illumination = im.ReferenceIllumination(reference=[1.0], smoothing={"x": 50.0})
    assert _rows(illumination) == {"smoothing": "m"}
    assert _rows(HVAttribute(sigma=300.0)) == {"sigma": "m"}
    assert _rows(HVAttribute(sigma=0.3 * u.km)) == {}
    assert HVAttribute(sigma_m=0.3 * u.km).sigma_m == pytest.approx(300.0)


def test_receiver_block_scales_follow_the_default_units():
    from types import SimpleNamespace

    def block(prop, transform, units):
        return SimpleNamespace(
            name=f"model.{prop}", prop=prop, transform=transform, value_units=units
        )

    space = SimpleNamespace(
        simulation=None,
        resolved_blocks=(
            block("vp", "identity", "km/s"),
            block("rho", "identity", "g/cm^3"),
            block("vs", "inverse", "s/km"),
        ),
    )
    config = im.ReceiverBlockDiagonal(
        controls=("vp", "rho", "vs"),
        scales={"vp": 2000.0, "rho": 2.0 * u.g / u.cm**3, "vs": 1.0e-3},
    )
    bound = config.bind(space)

    # Bare scales are SI (s/m for the inverse vs block), converted to block units.
    assert bound._scale("vp", space) == pytest.approx(2.0)
    assert bound._scale("rho", space) == pytest.approx(2.0)
    assert bound._scale("vs", space) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        im.ReceiverBlockDiagonal(
            controls=("vp", "rho"), scales={"vp": -1 * u.m / u.s, "rho": 1.0}
        )
