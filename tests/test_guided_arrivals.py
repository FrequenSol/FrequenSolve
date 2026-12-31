"""Analytic and native checks for ordered acoustic and guided arrivals."""

import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.simulation.jobs import BaseJob
from tests.fixtures.arrivals.survey import solver_path


def well(**kwargs):
    values = dict(
        nodes_m=[0.0, 100.0, 300.0],
        names=["top", "change", "bottom"],
        speed_m_s=[1000.0, 2000.0],
        density_kg_m3=1000.0,
        radius_m=0.1,
        bottom="pressure_release",
        top="hard",
    )
    return fs.TubeWell(**dict(values, **kwargs))


def test_tube_jump_echoes_and_reciprocity(tmp_path):
    tube = well()
    table = tube.predict(
        [25.0, 150.0],
        [50.0, 200.0],
        echoes={
            "r": ["change"],
            "bottom": ["bottom"],
            "double": ["bottom", "top"],
            "wrong": ["change", "bottom"],
        },
    )
    np.testing.assert_allclose(
        table.seconds.sel(phase="direct"), [[0.025, 0.125], [0.075, 0.025]]
    )
    np.testing.assert_allclose(
        table.pressure_factor.sel(phase="direct"), [[1.0, 4 / 3], [2 / 3, 1.0]]
    )
    np.testing.assert_allclose(
        table.pressure_factor.sel(phase="r"), [[1 / 3, np.nan], [np.nan, -1 / 3]]
    )
    np.testing.assert_allclose(
        table.seconds.sel(phase="r"), [[0.125, np.nan], [np.nan, 0.075]]
    )
    np.testing.assert_allclose(
        table.pressure_factor.sel(phase="bottom")[0], [-8 / 9, -4 / 3]
    )
    np.testing.assert_allclose(
        table.pressure_factor.sel(phase="double")[0], [-8 / 9, -32 / 27]
    )
    np.testing.assert_allclose(
        table.event_seconds.sel(phase="double")[0], [0.175, 0.375]
    )
    np.testing.assert_allclose(table.event_m.sel(phase="double"), [300.0, 0.0])
    assert np.isnan(table.seconds.sel(phase="wrong")[0]).all()
    assert table.direction.sel(phase="double")[0, 0] == 1
    assert tube.traveltime(200.0, 25.0) == pytest.approx(tube.traveltime(25.0, 200.0))
    table.to_netcdf(tmp_path / "tube.nc", engine="scipy")
    xr.testing.assert_equal(
        table, xr.load_dataset(tmp_path / "tube.nc", engine="scipy")
    )


def test_area_load_and_wall_compliance():
    def factor(model):
        return float(
            model.predict(5.0, [30.0], echoes={"r": ["change"]})
            .pressure_factor.sel(phase="r")
            .item()
        )

    assert factor(well(radius_m=[1.0, np.sqrt(2)])) == pytest.approx(0.0)
    assert factor(well(radius_m=[1.0, 2.0])) == pytest.approx(-1 / 3)
    assert (
        well(bottom=0)
        .predict(150.0, [200.0], echoes={"r": ["bottom"]})
        .pressure_factor[0, 1, 0]
        == -1
    )
    tube = fs.TubeWell.compliant(
        [0.0, 1.0, 2.0],
        fluid_bulk_pa=1.0e9,
        density_kg_m3=1000.0,
        wall_compliance_pa_inv=[0.0, 1.0e-9],
        radius_m=0.1,
    )
    np.testing.assert_allclose(tube.speed_m_s, [1000.0, 1000.0 / np.sqrt(2)])


def test_deviated_body_conversion_and_missing_input():
    tube = well(coordinates_m=[[0.0, 0.0], [60.0, 80.0], [60.0, 280.0]])
    md = [50.0, 100.0]
    np.testing.assert_allclose(tube.position(md), [[30, 40], [60, 80]])
    incident = fs.ArrivalTable(
        np.array([2, 4]),
        np.array([[1.0, 0.0], [2.0, 0.0]]),
        np.ones(2, int),
        np.array([1, 2]),
        tube.position(md),
        np.array([[0.02, 0.03], [0.04, 0.05]]),
        np.array([[0, 0], [0, 3]]),
    )
    out = tube.generate(incident, md, [25.0, 100.0, 150.0])
    np.testing.assert_allclose(
        out.seconds[0], [[0.045, 0.07, 0.095], [0.105, 0.03, 0.055]]
    )
    np.testing.assert_equal(out.direction.values, [[-1, 1, 1], [-1, 0, 1]])
    assert out.seconds[1, 1].isnull().all()
    assert "pressure_factor" not in out
    with pytest.raises(ValueError, match="intersections"):
        tube.generate(incident, md[::-1], [25.0])
    with pytest.raises(ValueError, match="max_values"):
        tube.generate(incident, md, [25.0], max_values=3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nodes_m": [0.0, 0.0, 1.0]},
        {"names": ["a", "a", "b"]},
        {"speed_m_s": 0.0},
        {"density_kg_m3": np.nan},
        {"radius_m": -1.0},
        {"top": "rigidish"},
        {"bottom": -2.0},
        {"coordinates_m": [[0.0, 0.0], [0.0, 101.0], [0.0, 200.0]]},
    ],
)
def test_bad_well(kwargs):
    with pytest.raises(ValueError):
        well(**kwargs)


def test_invalid_paths():
    for options in (
        dict(max_values=1),
        dict(echoes={"r": ["change", "change"]}),
        dict(echoes={"r": ["imaginary"]}),
        dict(echoes={"direct": ["bottom"]}),
    ):
        with pytest.raises(ValueError):
            well().predict(1.0, [2.0, 3.0], **options)
    with pytest.raises(ValueError):
        well().predict(-1.0, [100.0])


def test_prescribed_job_roundtrip(tmp_path):
    proj = fs.Project(name="phase", path=tmp_path / "project")
    sim = proj.new_simulation(name="earth", physics="acoustic", dimension=2)
    args = dict(
        receivers=fs.EikonalReceivers.explicit(
            [{"name": "r", "coordinates": [3.0, 5.0]}]
        ),
        sources=fs.EikonalSources.explicit([{"name": "s", "coordinates": [1.0, 4.0]}]),
    )
    base = fs.RayInterface("base", 20.0, 1, 2, bounds_m=((0.0, 19.0), (5.0, 21.0)))
    air = fs.RayInterface("top", 0.0, boundary="z_min")
    phase = fs.RayPhase("multiple").reflect(base).reflect(air).reflect(base)
    cfg = fs.RayTargets(
        **args, phases=[fs.RayPhase("direct"), phase], seeds=np.zeros((2, 1, 1, 3))
    )
    saved = fs.RayJob("multi", sim, cfg).save()
    assert BaseJob.load(saved).targets.to_fs() == cfg.to_fs()
    assert cfg.to_fs()["boundaries"]["rules"] == [
        {"boundary": "z_min", "policy": "pressure_release"}
    ]
    for phases in (
        [],
        [phase, phase],
        [phase.transmit(air)],
        [phase.transmit(base).reflect(base)],
        [fs.RayPhase("bad", leg_speeds_m_s=(1.0, 2.0))],
        [fs.RayPhase("bad").reflect(fs.RayInterface("id", 1.0, 1, 1))],
    ):
        with pytest.raises(ValueError):
            fs.RayTargets(**args, phases=phases)
    with pytest.raises(ValueError):
        fs.RayTargets(**args, phases=[phase], reflector_material=2, seed_depth_m=20.0)


@pytest.mark.integration
def test_ordered_phases_and_dipping_reflector(tmp_path):
    binary = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not binary:
        pytest.skip("Provide FS_SAUCE_EXECUTABLE")
    from tests.fixtures.arrivals.phases import phase_survey, verify_paths

    solver = Path(binary).resolve().parent
    phase_survey(tmp_path, solver, 2)
    verify_paths(tmp_path, solver, 2)
    if solver_path(3, solver) is not None:
        phase_survey(tmp_path, solver, 2, dim=3)


@pytest.mark.parametrize("dim", [2, 3])
def test_planar_multileg_seed(dim):
    # Mirror an arbitrary receding plane, then validate three sequential bounces.
    source = np.array([[100.0, 110.0, 50.0], [170.0, 115.0, 100.0]])[:, -dim:]
    stations = np.array([[1100.0, 790.0, 130.0], [1500.0, 1300.0, 145.0]])[:, -dim:]
    base = fs.RayInterface("marker", 500.0, 1, 2)
    top = fs.RayInterface("top", 0.0, boundary="z_min")
    p = (
        fs.RayPhase("three", leg_speeds_m_s=(2000.0,) * 4)
        .reflect(base)
        .reflect(top)
        .reflect(base)
    )
    normals = np.tile(np.eye(dim)[-1], (3, 1))
    anchors = normals * np.array([500.0, 0.0, 500.0])[:, None]
    result = p.planar_seeds(source, stations, anchors, normals)
    image = stations.copy()
    image[:, -1] = 2000.0 - image[:, -1]
    u = image[None, :] - source[:, None]
    length = np.linalg.norm(u, axis=-1)
    np.testing.assert_allclose(result[..., -1], length / 2000, atol=1.0e-9)
    np.testing.assert_allclose(result[..., :-1], u / length[..., None], atol=1.0e-8)
    invalid = fs.RayPhase("wrong", leg_speeds_m_s=(2000.0, 2000.0)).transmit(base)
    np.testing.assert_array_equal(
        invalid.planar_seeds(source, stations, anchors[:1], normals[:1]), 0.0
    )
