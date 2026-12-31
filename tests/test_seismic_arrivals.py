"""Physical arrival alignment, masking, catalog I/O and solver-facing payloads."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.simulation.jobs import BaseJob


def table(seconds, sources=None):
    ns, nr = np.shape(seconds)
    return fs.ArrivalTable(
        np.arange(1, ns + 1),
        np.column_stack((np.arange(ns), np.zeros(ns))) if sources is None else sources,
        np.ones(nr, int),
        np.arange(1, nr + 1),
        np.column_stack((np.arange(nr), np.ones(nr))),
        np.array(seconds, float),
        np.zeros((ns, nr), int),
    )


def test_catalog_identity_and_masking():
    a = table([[1, 2], [3, 4]])
    b = fs.ArrivalTable(
        a.source_ids[::-1],
        a.sources[::-1],
        a.group_ids,
        a.point_ids[::-1],
        a.receivers[::-1],
        a.seconds[::-1, ::-1],
        np.array([[1, 0], [0, 0]]),
    )
    np.testing.assert_allclose(a.align(b), [[1, 2], [3, np.nan]])
    with pytest.raises(ValueError, match="coordinates"):
        a.align(table(a.seconds, a.sources + 1.0))
    with pytest.raises(ValueError):
        fs.receiver_windows(b.seconds, before_s=0.05, after_s=0.05)
    picks = fs.pick_objective(b.seconds, 0.5)
    assert picks["weight_per_s2"] == [0.0, 4.0, 4.0, 4.0]
    with pytest.raises(ValueError):
        fs.pick_objective(b.seconds, 0.5, mask=np.zeros_like(b.seconds, bool))


def test_gradient_seed_and_surface_fallback():
    s = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    times = 2.0 - (s @ np.array([0.3, 0.4]))[:, None]
    seeds = table(times, s).shooting_seeds()
    np.testing.assert_allclose(seeds[:, 0, :2], np.tile([0.6, 0.8], (4, 1)))
    np.testing.assert_allclose(seeds[..., 2], times)
    assert not table(times).shooting_seeds().any()


def test_guided_crossing_and_frozen_windows(tmp_path):
    t = np.arange(301) * 0.001
    y = np.zeros((1, 3, len(t)))
    y[0, 0, 105:111] = 1.0
    y[0, 0, 95] = 0.9
    y[0, 2, 105:110] = np.nan
    a = table([[0.1] * 3])
    picks = fs.guided_picks(y, t, a, fraction=0.5, block_size=1)
    assert picks.residual_s[0, 0] == pytest.approx(0.0045)
    assert picks.valid.tolist() == [[True, False, False]]
    win, dataset = fs.export_windows(
        a, a, tmp_path / "window.h5", before_s=0.02, after_s=0.02, taper_s=0.01
    )
    assert dataset.endswith(":/coefficients")
    assert win[0]["receiver_ids"] == [1, 2, 3]
    np.testing.assert_allclose(
        fs.tapered_gate(t, win[0])[0, 0, [0, 85, 100, 125]], [0, 0.5, 1, 0]
    )


def test_regularized_profile_and_scaling():
    target = np.array([0.05, -0.04, 0.02])

    def evaluate(x):
        return {
            "controls": x,
            "objective": 0.5 * np.sum((x - target) ** 2),
            "gradient": x - target,
        }

    fit = fs.invert_profile(
        evaluate, np.zeros(3), smoothness=0.5, bounds=[(-0.1, 0.1)] * 3
    )
    diff = np.array([[1, -2, 1]])
    np.testing.assert_allclose(
        fit.x, np.linalg.solve(np.eye(3) + 0.5 * diff.T @ diff, target), atol=1.0e-6
    )
    with pytest.raises(ValueError, match="scaling"):
        fs.invert_profile(
            lambda x: dict(evaluate(x), controls=x + 1),
            np.zeros(3),
            bounds=[(-1, 1)] * 3,
        )


def test_horizon_bin_edges_missing_pairs_and_slicing(tmp_path):
    path = tmp_path / "arrivals.h5"
    with h5py.File(path, "w") as h:
        h["schema"] = "fs-arrivals-1"
        h["metadata/reflector_material"] = 2
        h["sources/source_id"] = [1, 2]
        h["sources/position"] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        h["receivers/point_id"] = [1, 2]
        h["receivers/group_id"] = [1, 1]
        h["receivers/position"] = [[0.0, 1.0, 0.0], [2.0, 1.0, 0.0]]
        h["arrivals/status"] = [0, 3, 0, 0]
        h["arrivals/bounce"] = [1, 0, 1, 1]
        h["arrivals/reflection"] = [
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 1.0, 1.0],
            [2.0, 2.0, 1.0],
        ]
        for name in ("launch", "arrival", "endpoint"):
            h["arrivals/" + name] = np.zeros((4, 3))
        for name in (
            "iterations",
            "trials",
            "seed_retry",
            "trace_code",
            "reason",
            "interactions",
            "tau",
            "length",
            "miss",
            "cosine",
        ):
            h["arrivals/" + name] = np.ones(4)
    d = fs.load(path)
    assert np.isnan(d.seconds[0, 1])
    assert fs.load(path, shots=slice(1, 2)).seconds.shape == (1, 2)
    info = fs.illumination(d, [[0, 1, 2], [0, 1, 2]])
    assert info.fold.tolist() == [[1, 1], [0, 1]]
    assert (info.requested, info.unresolved, info.outside) == (4, 1, 0)
    assert info.azimuth_fold.sum() == 3
    assert (
        fs.illumination(d, [[0, 1], [0, 1]], stations=np.array([False, True])).outside
        == 1
    )


def test_target_job_roundtrip_and_fingerprint(tmp_path):
    proj = fs.Project(name="demo", path=tmp_path / "project")
    sim = proj.new_simulation(name="earth", physics="acoustic", dimension=2)
    config = fs.RayTargets(
        sources=fs.EikonalSources.explicit([{"name": "s", "coordinates": [1, 2]}]),
        receivers=fs.EikonalReceivers.explicit([{"name": "r", "coordinates": [7, 4]}]),
        reflector_material=2,
        seed_depth_m=5.0,
        seeds=np.array([[[1.0, 1.0, 0.004]]]),
    )
    job = fs.RayJob("target", sim, config)
    path = job.save()
    payload = json.loads(path.read_text())
    assert payload["workflow"] == "raytrace" and "f_list" not in payload
    assert payload["RayTracing"] == job.task_fingerprint_payload(1)["job"]["RayTracing"]
    assert BaseJob.load(path).targets.to_fs() == config.to_fs()
    assert job.max_ranks_per_task == 1
    with pytest.raises(ValueError):
        fs.RayTargets(receivers=config.to_fs()["receivers"], reflector_material=2)


@pytest.mark.integration
def test_native_target_traveltimes(tmp_path):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not solver:
        pytest.skip("Set FS_SAUCE_EXECUTABLE to the local fs2d binary")
    from tests.fixtures.arrivals.products import targets

    targets(tmp_path, Path(solver).resolve().parent, 2)
