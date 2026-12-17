"""Conforming planar borehole cracks preserve aperture, units and material scope."""

from types import SimpleNamespace

import numpy as np
import pytest

import frequensolve as fs

from .test_borehole_sectors import make_well

u = fs.ureg


def test_opposite_fluid_cracks_roundtrip_without_volume_domains():
    model, well = make_well()
    count = len(model.subdomains)
    water = fs.BoreholeFluidInterface(aperture=3 * u.mm, viscosity=0)
    left = well.add_radial_crack(
        "left", layer="cement", angle=225 * u.degree, fluid=water
    )
    right = well.add_radial_crack(
        "right", layer="cement", angle=np.pi / 4 * u.radian, fluid=water
    )
    assert (left, right) == ("well_crack_left", "well_crack_right")
    assert len(model.subdomains) == count
    payload = model.to_fs()
    cracks = payload["boreholes"][0]["radial_cracks"]
    assert [c["angle"] for c in cracks] == [225, 45]
    assert cracks[0]["interface"]["aperture"] == 0.003
    assert cracks[0]["interface"]["model"] == "lower_dimensional_fluid"
    assert fs.LayeredModel.from_fs(payload).to_fs() == payload


@pytest.mark.parametrize("angle", [0, 90, np.nan, np.inf])
def test_off_mesh_angles_rejected_without_mutation(angle):
    _, well = make_well()
    with pytest.raises(ValueError, match="angles"):
        well.add_radial_crack(
            "bad",
            layer="cement",
            angle=angle * u.degree,
            fluid=fs.BoreholeFluidInterface(aperture=0.003, viscosity=0),
        )
    assert not well.extra.get("radial_cracks")


def test_duplicate_and_unsupported_combinations_rejected():
    _, well = make_well()
    water = fs.BoreholeFluidInterface(aperture=0.003, viscosity=0)
    well.add_radial_crack("left", layer="cement", angle=225 * u.degree, fluid=water)
    with pytest.raises(ValueError, match="overlap"):
        well.add_radial_crack(
            "again", layer="cement", angle=-135 * u.degree, fluid=water
        )
    with pytest.raises(ValueError, match="radial cracks"):
        well.add_sector(
            "sector",
            layer="cement",
            start_angle=135 * u.degree,
            end_angle=225 * u.degree,
            physics="acoustic",
            properties={"Vp": 1500},
        )
    well.set_interface(
        "cement",
        fs.BoreholeLinearSlip(normal_stiffness=1e10, tangential_stiffness=1e10),
    )
    with pytest.raises(ValueError, match="interface laws"):
        well.to_fs()


def test_site_rejects_backend_that_would_ignore_cracks():
    from frequensolve.orchestrator.sites.base import BaseSite
    from frequensolve.solver import SolverFeatureError

    model, well = make_well()
    well.add_radial_crack(
        "left",
        layer="cement",
        angle=225 * u.degree,
        fluid=fs.BoreholeFluidInterface(aperture=0.003, viscosity=0),
    )
    job = SimpleNamespace(
        simulation=SimpleNamespace(model=model, dimension=3, solver=fs.SolverConfig())
    )
    site = SimpleNamespace(
        solver_capabilities=lambda **kwargs: SimpleNamespace(
            supports=lambda operation: False
        )
    )
    with pytest.raises(SolverFeatureError, match="older backends ignore"):
        BaseSite._require_solver_features(site, job)
