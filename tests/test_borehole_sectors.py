"""Conforming 3D annular material sectors and material-domain round trips."""

import numpy as np
import pytest

import frequensolve as fs

u = fs.ureg


def make_well(dimension=3):
    model = fs.LayeredModel(
        dimension=dimension,
        x_limits=[-3, 3] * u.m,
        **({"y_limits": [-3, 3] * u.m} if dimension == 3 else {}),
    )
    model.add_surface(name="top", depth=0 * u.m)
    model.add_layer(name="rock", physics="elastic", properties={"Vp": 3200, "Vs": 1500})
    model.add_surface(name="bottom", depth=20 * u.m)
    well = model.add_borehole(
        name="well", x=0 * u.m, **({"y": 0 * u.m} if dimension == 3 else {})
    )
    for name, radius in [("fluid", 0.0762), ("PVC", 0.01), ("cement", 0.1016)]:
        well.add_layer(
            name,
            width=radius * u.m,
            physics="elastic",
            properties={"Vp": 3000, "Vs": 1500},
        )
    return model, well


def test_water_quadrant_has_acoustic_domain_and_roundtrips():
    model, well = make_well()
    water = well.add_sector(
        "water_channel",
        layer="cement",
        start_angle=3 * np.pi / 4 * u.radian,
        end_angle=225 * u.degree,
        physics="acoustic",
        properties={"Vp": 1500 * u.m / u.s, "Rho": 1000 * u.kg / u.m**3},
    )
    payload = model.to_fs()
    sector = payload["boreholes"][0]["layers"][-1]["sectors"][0]
    assert sector == {
        "name": "water_channel",
        "start_angle": 135.0,
        "end_angle": 225.0,
        "mesh_block_id": water.mesh_block_id,
    }
    domain = next(
        d for d in payload["subdomains"] if d["mesh_block_id"] == water.mesh_block_id
    )
    assert domain["physics"] == "acoustic"
    assert "vs" not in domain["properties"]
    assert fs.LayeredModel.from_fs(payload).to_fs() == payload


@pytest.mark.parametrize(
    "start,end", [(0, 90), (135, 135), (225, 135), (45, 495), (np.nan, 225)]
)
def test_invalid_angles_do_not_add_a_domain(start, end):
    model, well = make_well()
    before = len(model.subdomains)
    with pytest.raises(ValueError):
        well.add_sector(
            "bad",
            layer="cement",
            start_angle=start * u.degree,
            end_angle=end * u.degree,
            physics="acoustic",
            properties={"Vp": 1500},
        )
    assert len(model.subdomains) == before


def test_overlap_rejected_and_adjacent_sectors_allowed():
    _, well = make_well()
    common = dict(layer="cement", physics="acoustic", properties={"Vp": 1500})
    well.add_sector(
        "first", start_angle=135 * u.degree, end_angle=225 * u.degree, **common
    )
    with pytest.raises(ValueError, match="overlap"):
        well.add_sector(
            "overlap", start_angle=135 * u.degree, end_angle=315 * u.degree, **common
        )
    well.add_sector(
        "adjacent", start_angle=225 * u.degree, end_angle=315 * u.degree, **common
    )
    assert len(well.parts[-1].extra["sectors"]) == 2


def test_two_dimensional_and_central_sector_rejected():
    _, well = make_well(2)
    with pytest.raises(ValueError, match="3D"):
        well.add_sector(
            "bad",
            layer="cement",
            start_angle=135 * u.degree,
            end_angle=225 * u.degree,
            physics="acoustic",
            properties={"Vp": 1500},
        )
    _, well = make_well()
    with pytest.raises(ValueError, match="annular"):
        well.add_sector(
            "bad",
            layer="fluid",
            start_angle=135 * u.degree,
            end_angle=225 * u.degree,
            physics="acoustic",
            properties={"Vp": 1500},
        )


def test_site_rejects_backend_that_would_ignore_sector():
    from types import SimpleNamespace

    from frequensolve.orchestrator.sites.base import BaseSite
    from frequensolve.solver import SolverFeatureError

    model, well = make_well()
    well.add_sector(
        "water",
        layer="cement",
        start_angle=135 * u.degree,
        end_angle=225 * u.degree,
        physics="acoustic",
        properties={"Vp": 1500},
    )
    job = SimpleNamespace(
        simulation=SimpleNamespace(
            model=model, dimension=3, solver=fs.SolverConfig(precision="double")
        )
    )
    site = SimpleNamespace(
        solver_capabilities=lambda **kwargs: SimpleNamespace(
            supports=lambda operation: False
        )
    )
    with pytest.raises(SolverFeatureError, match="Older backends ignore"):
        BaseSite._require_solver_features(site, job)
    site.solver_capabilities = lambda **kwargs: SimpleNamespace(
        supports=lambda operation: True
    )
    BaseSite._require_solver_features(site, job)
