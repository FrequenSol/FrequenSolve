"""3D angular charts, sheet topology, physical endpoints and result contracts."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.simulation.jobs import BaseJob


@pytest.mark.parametrize(
    "values",
    [
        {"launch_axis": 0},
        {"launch_axis": -4},
        {"section_axis": 4},
        {"initial_intervals": 64, "cross_intervals": 64},
        {"cross_intervals": 1},
        {"max_angle_deg": 90},
        {"min_cross_angle_deg": -90.0},
        {"max_cross_angle_deg": False},
        {"max_cross_angle_deg": np.nan},
        {"max_cross_angle_deg": -45.0},
    ],
)
def test_chart_bounds(values):
    with pytest.raises(ValueError):
        fs.RayDiscovery3D(**values)


def test_chart_job(tmp_path):
    project = fs.Project(name="test", path=tmp_path)
    sim = project.new_simulation(name="volume", physics="acoustic", dimension=3)
    line = dict(
        sources=fs.EikonalSources.explicit(
            [dict(name="s", coordinates=[0.0, 0.0, 0.0])]
        ),
        receivers=fs.EikonalReceivers.explicit(
            [dict(name="r", coordinates=[100.0, 10.0, 20.0])]
        ),
    )
    cfg = fs.RayTargets(
        **line,
        phases=[fs.RayPhase("P")],
        discovery=fs.RayDiscovery3D(launch_axis=-1, section_axis=1),
    )
    job = fs.RayJob("discover", sim, cfg)
    path = job.save()
    assert BaseJob.load(path).targets.to_fs() == cfg.to_fs()
    raw = json.loads(path.read_text())
    raw["RayTracing"]["launch"]["discovery"]["cross_intervals"] = 1
    with pytest.raises(ValueError, match="cross_intervals"):
        fs.RayJob.from_fs(raw, base_path=path.parent)
    with pytest.raises(ValueError, match="3D"):
        fs.RayJob(
            "bad",
            project.new_simulation(name="section", physics="acoustic", dimension=2),
            cfg,
        )


@pytest.fixture
def native(monkeypatch):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not exe or not (Path(exe).parent / "fs3d").is_file():
        pytest.skip("Set FS_SAUCE_EXECUTABLE with a sibling fs3d")
    return Path(exe).parent


@pytest.mark.integration
def test_signed_chart_and_sections(tmp_path, native):
    from tests.fixtures.arrivals.elastic_checks import COVER, earth
    from tests.fixtures.arrivals.multipath3d import targets

    sim = earth(tmp_path, 3)
    stations = np.array(
        [
            [520.0, 490.0, 160.0],
            [620.0, 580.0, 220.0],
            [520.0, 560.0, 130.0],
            [620.0, 560.0, 130.0],
        ]
    )
    shots = np.array([[900.0, 560.0, 130.0], [940.0, 550.0, 170.0]])
    policy = fs.RayDiscovery3D(
        launch_axis=-1,
        section_axis=1,
        initial_intervals=6,
        cross_intervals=6,
        min_angle_deg=-30.0,
        max_angle_deg=30.0,
        min_cross_angle_deg=-30.0,
        max_cross_angle_deg=30.0,
        max_levels=1,
    )
    phases = [fs.RayPhase(m, mode=m) for m in ("P", "S")]
    job, meta, _ = targets(
        sim, native, 4, receivers=stations, shots=shots, phases=phases, search=policy
    )
    assert meta["status"] == "complete"
    for key, p in job.results.items():
        assert np.all(p.retained == 1)
        assert np.all(p.branch[0] < 0)
        assert np.all(p.candidates == 1)
        assert np.isnan(p.ranks[1].seconds).all()
        dist = np.linalg.norm(stations[None] - shots[:, None], axis=2)
        np.testing.assert_allclose(
            p.first.seconds, dist / COVER["V" + key.lower()], atol=2e-6
        )
        part = fs.load(job.result_manifest_file, phase=key, shots=slice(1, 2))
        np.testing.assert_array_equal(part.first.seconds, p.first.seconds[1:])
    with h5py.File(job.result_hdf5_file, "r+") as h:
        h["discovery/launch_axis"][()] = 0
    assert not job.results_exist()
    with pytest.raises(ValueError, match="launch_axis"):
        fs.RayArrivals.read(job.result_hdf5_file)


@pytest.mark.integration
def test_converted_and_limited(tmp_path, native):
    from tests.fixtures.arrivals.elastic_checks import COVER, earth, reference
    from tests.fixtures.arrivals.elastic_vsp import CONTACT
    from tests.fixtures.arrivals.multipath3d import targets

    sim = earth(tmp_path, 3)
    shots = np.array([[800.0, 490.0, 180.0]])
    stations = np.array([[1060.0, 590.0, 220.0], [1200.0, 780.0, 220.0]])
    interface = fs.RayInterface("contact", CONTACT, 1, 2)
    phases = [fs.RayPhase("PS", mode="P").reflect(interface, outgoing="S")]
    cfg = dict(receivers=stations, shots=shots, phases=phases)
    job, meta, _ = targets(
        sim,
        native,
        3,
        **cfg,
        search=fs.RayDiscovery3D(initial_intervals=8, cross_intervals=8, max_levels=1),
    )
    assert meta["status"] == "complete"
    p = job.results["PS"].first
    for i, r in enumerate(stations):
        t, hit = reference(shots[0], r, CONTACT, COVER["Vp"], COVER["Vs"])
        np.testing.assert_allclose(p.seconds[0, i], t, atol=2e-6)
        np.testing.assert_allclose(p.events[0].position[0, i], hit, atol=0.01)
    cap = fs.RayDiscovery3D(
        initial_intervals=8, cross_intervals=8, max_fan_rays=81, max_gap_m=1.0
    )
    limited, meta, _ = targets(sim, native, 2, name="limited", search=cap, **cfg)
    assert meta["status"] == "partial" and meta["counts"]["limited"] == 2
    assert np.all(limited.results["PS"].flags & fs.DiscoveryFlag.FAN_LIMIT)
    empty = fs.RayDiscovery3D(launch_axis=-3, initial_intervals=4, cross_intervals=4)
    up, meta, _ = targets(sim, native, 2, name="up", search=empty, **cfg)
    assert (
        meta["counts"]["missing"] == 2
        and np.isnan(up.results["PS"].first.seconds).all()
    )
    with pytest.raises(RuntimeError):
        targets(sim, native, 2, name="budget", search=cap, memory_bytes=4096, **cfg)


@pytest.mark.integration
def test_out_of_plane_sheets(tmp_path, native):
    from tests.fixtures.arrivals.multipath3d import (
        ARRAY,
        earth,
        gather,
        reference,
        targets,
    )

    sim = earth(tmp_path)
    sample = ARRAY[[0, 41, 85, 178, 184, 190, 283, 327, 368, 37, 79, 100, 83]]
    job, meta, _ = targets(sim, native, 4, receivers=sample)
    p = job.results["primary"]
    assert meta["status"] == "complete" and np.all(p.retained == 3)
    assert p.fan_rays[0] > 17 * 11
    assert np.all(p.ranks[3].status == fs.TargetStatus.NO_ARRIVAL)
    assert abs(p.first.seconds[0, 4] - p.ranks[1].seconds[0, 4]) < 1.0e-5
    assert p.first.reflection[0, 4, 0] * p.ranks[1].reflection[0, 4, 0] < 0
    assert np.max(np.abs(p.first.reflection[0, 5, 1])) > 60.0
    rows = gather(p)
    check = reference(rows, sample)
    assert not check["mismatched"] and check["max_ms"] < 0.05
    assert len({r["branch"] for r in rows[4]}) == 3
    assert rows[3][0]["branch"] == rows[5][0]["branch"]
    assert rows[3][0]["rank"] != rows[5][0]["rank"]
    assert np.all(p.first.miss_m <= 0.002)


@pytest.mark.integration
def test_fold_convergence(tmp_path, monkeypatch, native):
    from dataclasses import replace

    from tests.fixtures.arrivals import multipath3d as demo

    # Broaden the trough so the observed plane cuts a fold inside the receiver aperture.
    monkeypatch.setattr(demo, "WIDTH", 380.0)
    sim = demo.earth(tmp_path)
    receivers = np.array(
        [[float(x), 0.0, demo.Z] for x in (375, 385, 388, 389, 390, 391, 400)]
    )
    policy = fs.RayDiscovery3D(
        min_angle_deg=-55.0,
        max_angle_deg=55.0,
        min_cross_angle_deg=-23.0,
        max_cross_angle_deg=23.0,
        initial_intervals=18,
        cross_intervals=6,
        max_levels=2,
        max_fan_rays=7200,
        max_gap_m=100.0,
    )
    coarse = demo.targets(sim, native, 4, receivers=receivers, search=policy)[
        0
    ].results["primary"]
    assert coarse.folds[0] > 0
    assert coarse.flags[0, 4] & fs.DiscoveryFlag.NEAR_FOLD
    fine = demo.targets(
        sim,
        native,
        4,
        name="fine",
        receivers=receivers,
        search=replace(policy, max_levels=3),
    )[0].results["primary"]
    assert fine.fan_rays[0] > coarse.fan_rays[0]
    np.testing.assert_array_equal(fine.retained[0], [3, 3, 3, 3, 3, 1, 1])
    check = demo.reference(demo.gather(fine), receivers)
    assert not check["mismatched"] and check["max_ms"] < 0.05
    assert len(set(fine.branch[:3, 0, 4])) == 3

    focused = demo.targets(
        sim,
        native,
        4,
        name="targeted",
        receivers=receivers,
        search=replace(policy, fold_levels=1),
    )[0].results["primary"]
    np.testing.assert_array_equal(focused.retained, fine.retained)
    assert 0 < focused.fold_rays[0] < fine.fan_rays[0] - coarse.fan_rays[0]
    assert focused.refinements[0] == 3
    assert focused.fold_rays[0] == focused.fan_rays[0] - coarse.fan_rays[0]
    assert coarse.convergence(focused).gained[0, 4] >= 1
    assert focused.convergence(fine).summary()["max_abs_s"] < 0.00005
    # Enough space for part of the next conforming level. Retain the cap warning.
    budget = replace(policy, fold_levels=1, max_fan_rays=int(coarse.fan_rays[0]) + 120)
    capped = demo.targets(
        sim, native, 4, name="capped", receivers=receivers, search=budget
    )[0].results["primary"]
    assert coarse.fan_rays[0] < capped.fan_rays[0] <= budget.max_fan_rays
    assert np.all(coarse.convergence(capped).limited)
    assert not coarse.convergence(capped).stable.any()
