"""Bounded discovery, ranked product validation and native branch recovery."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.simulation.jobs import BaseJob


@pytest.mark.parametrize(
    "change",
    [
        {"initial_intervals": 0},
        {"initial_intervals": 64, "max_fan_rays": 64},
        {"max_arrivals": 5, "max_candidates": 4},
        {"max_levels": 17},
        {"max_crossings": 0},
        {"max_crossings": 17},
        {"max_crossings": True},
        {"max_crossings": 1.1},
        {"max_gap_m": np.inf},
        {"section_axis": True},
        {"section_axis": 3},
        {"max_angle_deg": -76.0},
        {"min_angle_deg": -190.0, "max_angle_deg": 190.0},
        {"merge_angle_deg": 0},
        {"merge_time_s": np.nan},
    ],
)
def test_policy(change):
    with pytest.raises(ValueError):
        fs.RayDiscovery(**change)


def test_discovery_job(tmp_path):
    project = fs.Project(name="case", path=tmp_path)
    sim = project.new_simulation(name="test", physics="acoustic", dimension=2)
    line = dict(
        sources=fs.EikonalSources.explicit([dict(name="shot", coordinates=[1.0, 2.0])]),
        receivers=fs.EikonalReceivers.explicit(
            [dict(name="station", coordinates=[5.0, 6.0])]
        ),
    )
    policy = fs.RayDiscovery(initial_intervals=20)
    phase = fs.RayPhase("p")
    for extra in ({}, {"phases": [phase], "seeds": np.zeros((1, 1, 1, 3))}):
        with pytest.raises(ValueError, match="named phases"):
            fs.RayTargets(**line, **extra, discovery=policy)
    config = fs.RayTargets(**line, phases=[phase], discovery=policy)
    job = fs.RayJob("discover", sim, config)
    path = job.save()
    assert BaseJob.load(path).targets.to_fs() == config.to_fs()
    raw = json.loads(path.read_text())
    raw["RayTracing"]["launch"]["discovery"]["max_fan_rays"] = 20
    with pytest.raises(ValueError, match="initial_intervals"):
        fs.RayJob.from_fs(raw, base_path=path.parent)
    with pytest.raises(ValueError, match="2D"):
        fs.RayJob(
            "bad",
            project.new_simulation(name="vol", physics="acoustic", dimension=3),
            config,
        )


@pytest.fixture
def native(monkeypatch):
    exe = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not exe or not Path(exe).is_file():
        pytest.skip("Set FS_SAUCE_EXECUTABLE to a native build")
    return Path(exe).parent


@pytest.mark.integration
def test_syncline(tmp_path, native):
    from tests.fixtures.arrivals.multipath import earth, gather, reference, targets

    sim = earth(tmp_path)
    job, meta, _ = targets(sim, native, 3)
    assert meta["status"] == "complete"
    assert meta["counts"]["converged"] == 395
    t = job.results["primary"]
    assert t.folds[0] >= 2 and t.fan_rays[0] > 49
    assert t.retained[0, 80] == 3
    assert t.flags[0, 138] & fs.DiscoveryFlag.NEAR_FOLD
    assert fs.load(job.result_manifest_file, phase="primary").retained[0, 80] == 3
    assert np.isnan(t.ranks[3].seconds).all()
    assert (t.ranks[3].status == fs.TargetStatus.NO_ARRIVAL).all()
    assert abs(t.first.seconds[0, 80] - t.ranks[1].seconds[0, 80]) < 1e-5
    assert t.first.reflection[0, 80, 0] * t.ranks[1].reflection[0, 80, 0] < 0
    assert t.branch[0, 0, 70] == t.branch[1, 0, 90]
    assert t.branch_seconds(t.branch[0, 0, 70])[0, 90] == t.ranks[1].seconds[0, 90]
    check = reference(gather(t))
    assert not check["mismatched"] and check["max_ms"] < 0.05
    single = targets(sim, native, 1, name="single")[0].results["primary"]
    for a, b in zip(t.ranks, single.ranks):
        np.testing.assert_array_equal(a.seconds, b.seconds)
        np.testing.assert_array_equal(a.reflection, b.reflection)
    np.testing.assert_array_equal(t.branch, single.branch)
    np.testing.assert_array_equal(t.crossing, t.branch != 0)
    with h5py.File(job.result_hdf5_file, "r+") as h:
        h["arrivals/crossing"][80] = 2
    with pytest.raises(ValueError, match="crossing"):
        fs.RayArrivals.read(job.result_hdf5_file)
    with h5py.File(job.result_hdf5_file, "r+") as h:
        del h["arrivals/crossing"]
    assert not job.results_exist()
    with pytest.raises(ValueError, match="crossing"):
        fs.RayArrivals.read(job.result_hdf5_file)
    with h5py.File(job.result_hdf5_file, "r+") as h:
        del h["discovery/max_crossings"]
        h["discovery/fold_rays"][0] = 100
    with pytest.raises(ValueError, match="refinement"):
        fs.RayArrivals.read(job.result_hdf5_file)
    with h5py.File(job.result_hdf5_file, "r+") as h:
        for name in ["fold_rays", "refinements", "fold_levels", "retries", "failures"]:
            del h[f"discovery/{name}"]
    old = fs.load(job.result_manifest_file, phase="primary")
    assert old.policy.max_crossings == 1
    np.testing.assert_array_equal(old.crossing, t.crossing)
    assert old.policy.fold_levels == 0 and old.fold_rays is None and job.results_exist()
    with h5py.File(job.result_hdf5_file, "r+") as h:
        h["discovery/retained"][80] = 0
    with pytest.raises(ValueError, match="rank"):
        fs.RayArrivals.read(job.result_hdf5_file)


@pytest.mark.integration
def test_limits(tmp_path, native):
    from tests.fixtures.arrivals.multipath import earth, targets

    sim = earth(tmp_path)
    for label, opts, flag in [
        ("rank", dict(max_arrivals=1), fs.DiscoveryFlag.RANK_LIMIT),
        (
            "candidate",
            dict(max_arrivals=1, max_candidates=1),
            fs.DiscoveryFlag.CANDIDATE_LIMIT,
        ),
        (
            "fan",
            dict(initial_intervals=12, max_fan_rays=13),
            fs.DiscoveryFlag.FAN_LIMIT,
        ),
    ]:
        job, meta, _ = targets(
            sim, native, 2, name=label, stations=[100.0], search=fs.RayDiscovery(**opts)
        )
        assert meta["status"] == "partial"
        assert meta["counts"]["limited"] == 1
        assert job.results["primary"].flags.item() & flag
    job, meta, _ = targets(
        sim,
        native,
        2,
        name="up",
        stations=[0.0],
        search=fs.RayDiscovery(min_angle_deg=150.0, max_angle_deg=210.0),
    )
    assert meta["counts"]["missing"] == 1
    assert np.isnan(job.results["primary"].first.seconds).all()
    with pytest.raises(RuntimeError):
        targets(sim, native, 2, name="budget", memory_bytes=4096)
    # The same fan and station fit with one return but exceed the map budget at sixteen.
    for n in (1, 16):
        kwargs = dict(
            name=f"cap{n}",
            stations=[100.0],
            search=fs.RayDiscovery(max_crossings=n),
            memory_bytes=512 * 1024,
        )
        if n == 1:
            targets(sim, native, 2, **kwargs)
        else:
            with pytest.raises(RuntimeError):
                targets(sim, native, 2, **kwargs)


@pytest.mark.integration
def test_converted_blocks(tmp_path, native):
    from tests.fixtures.arrivals.multipath import earth, targets

    sim = earth(tmp_path, elastic=True)
    face = fs.RayInterface("base", 880.0, 1, 2)
    phases = [
        fs.RayPhase("PP", mode="P").reflect(face),
        fs.RayPhase("PS", mode="P").reflect(face, outgoing="S"),
    ]
    job, _, _ = targets(
        sim,
        native,
        3,
        shots=[[20.0, 0.0], [0.0, 0.0]],
        stations=[-100.0, 0.0, 100.0],
        phases=phases,
    )
    all_tables = job.results
    for name, paths in all_tables.items():
        selected = fs.RayArrivals.read(job.result_hdf5_file, slice(1, 2), phase=name)
        assert np.all(selected.retained == 3)
        assert selected.first.events[0].outgoing == name[-1]
        np.testing.assert_array_equal(selected.branch, paths.branch[:, 1:])
        for rank, full in zip(selected.ranks, paths.ranks):
            np.testing.assert_array_equal(rank.seconds, full.seconds[1:])
            np.testing.assert_array_equal(
                rank.events[0].position, full.events[0].position[1:]
            )
    assert all_tables["PS"].first.seconds[1, 1] > all_tables["PP"].first.seconds[1, 1]


@pytest.mark.integration
def test_vertical_sections(tmp_path, native):
    from tests.fixtures.arrivals.multipath import earth, targets

    sim = earth(tmp_path, flat=True)
    stations = np.array([[200.0, 200.0], [400.0, 100.0], [200.0, 50.0], [300.0, -80.0]])
    job, _, _ = targets(
        sim,
        native,
        2,
        receivers=stations,
        phases=[fs.RayPhase("direct")],
        search=fs.RayDiscovery(section_axis=1, min_angle_deg=5.0, max_angle_deg=140.0),
    )
    p = job.results["direct"]
    np.testing.assert_allclose(
        p.first.seconds[0], np.linalg.norm(stations, axis=1) / 2000.0, atol=1.0e-6
    )
    assert np.all(p.retained == 1)


@pytest.mark.integration
def test_heterogeneous_channel(tmp_path, native):
    from dataclasses import replace

    from tests.fixtures.arrivals.channel_policy import policies
    from tests.fixtures.arrivals.complex_earth import CHANNEL

    sim = CHANNEL.earth(tmp_path)
    config = policies(CHANNEL)
    # Includes the critical fold at 570 m and two previously noisy endpoint corrections.
    receivers = CHANNEL.stations[[0, 72, 75, 110, 145, 147, 150, 180]]

    def paths(label, policy):
        job, _ = CHANNEL.rays(sim, native, 3, policy, label, receivers)
        return job.results["deep"]

    coarse = paths("coarse", config["baseline"])
    focused = paths("focused", config["focused"])
    check = paths("check", config["check"])
    assert focused.failures[0] == 0
    assert focused.fold_rays[0] > 0 and focused.fan_rays[0] < check.fan_rays[0]
    assert [e.action for e in focused.first.events] == [
        "transmit",
        "reflect",
        "transmit",
    ]
    assert focused.retained[0, 5] == 3
    assert coarse.convergence(focused).gained[0, 5] == 2
    assert focused.convergence(check).stable.all()
    capped = paths("capped", replace(config["focused"], max_fan_rays=39))
    assert capped.fan_rays[0] == 39 and capped.flags[0, 5] & fs.DiscoveryFlag.FAN_LIMIT
    assert not capped.convergence(check).stable.any()


@pytest.mark.integration
@pytest.mark.parametrize("dim", [2, 3])
def test_graded_guide(tmp_path, native, dim):
    """Compare five half periods on axis, including a non-axial 3D launch."""
    from tests.fixtures.arrivals.geology import guide, guide_policy

    if not (native / f"fs{dim}d").is_file():
        pytest.skip(f"Requires fs{dim}d")
    case = guide(dim)
    sim = case.earth(tmp_path)

    def solve(order, threads=3):
        j, _ = case.rays(
            sim, native, threads, guide_policy(dim, order), f"run{order}t{threads}"
        )
        return j.results["direct"]

    cap = solve(1)
    assert np.all(cap.flags & fs.DiscoveryFlag.REPEATED_CROSSING)
    np.testing.assert_array_equal(cap.retained[0], [1, 1, 0, 0, 0])
    partial = solve(2)
    np.testing.assert_array_equal(partial.retained[0], [1, 1, 1, 1, 0])
    assert np.all(partial.flags & fs.DiscoveryFlag.REPEATED_CROSSING)
    complete = solve(3)
    assert not complete.flags.any()
    assert not complete.rejected.any()
    assert np.all(complete.retained == 1)
    assert complete.policy.max_crossings == 3
    np.testing.assert_array_equal(complete.crossing[0, 0], [1, 1, 2, 2, 3])
    assert not complete.crossing[1:].any()
    assert np.unique(complete.branch[0, 0]).size == 5
    np.testing.assert_array_equal(np.sign(complete.branch[0, 0]), [-1, 1, -1, 1, -1])
    expected = (
        np.arange(1, 6) * np.pi * 200 / 2000 * (1 - 0.5 * np.sin(np.deg2rad(29)) ** 2)
    )
    np.testing.assert_allclose(complete.first.seconds[0], expected, atol=2e-5, rtol=0)
    np.testing.assert_allclose(
        complete.first.endpoint[0], case.stations, atol=0.02, rtol=0
    )
    serial = solve(3, 1)
    for field in ("crossing", "branch", "retained", "trials"):
        np.testing.assert_array_equal(getattr(serial, field), getattr(complete, field))
    np.testing.assert_array_equal(serial.first.seconds, complete.first.seconds)


@pytest.mark.integration
def test_distinct_returns_at_one_station(tmp_path, native):
    from dataclasses import replace

    from tests.fixtures.arrivals.geology import packets
    from tests.fixtures.arrivals.section_policy import policies

    case = replace(packets(), stations=np.array([[1840.0, 0.0]]))
    sim = case.earth(tmp_path)
    policy = policies(case)["check"]

    def solve(p, label):
        return case.rays(sim, native, 2, p, label)[0].results["direct"]

    all_paths = solve(policy, "allpaths")
    assert all_paths.retained.item() == 3
    np.testing.assert_array_equal(all_paths.crossing[:3, 0, 0], [2, 2, 3])
    np.testing.assert_array_equal(np.sign(all_paths.branch[:3, 0, 0]), [-1, 1, -1])
    k = np.array([3, 4, 5])
    expected = k * np.pi * 0.05 * (1 + (1840 / (k * np.pi * 200)) ** 2)
    np.testing.assert_allclose(
        [r.seconds.item() for r in all_paths.ranks[:3]], expected, atol=2e-5, rtol=0
    )
    limited = solve(replace(policy, max_arrivals=2), "earliest")
    assert limited.flags.item() & fs.DiscoveryFlag.RANK_LIMIT
    np.testing.assert_array_equal(limited.crossing, all_paths.crossing[:2])
    for a, b in zip(limited.ranks, all_paths.ranks):
        np.testing.assert_array_equal(a.seconds, b.seconds)
