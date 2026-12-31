"""Convergence by physical path independent of rank and sampled branch identity."""

from dataclasses import replace

import numpy as np
import pytest

import frequensolve as fs


def sample(xs, count, *, flags=0, rejected=0):
    def row(x):
        coords = np.array([[[x, 200.0]]])
        value = np.ones((1, 1))
        v = np.array([[[0.0, -1.0]]])
        event = fs.RayInteraction(
            "deep", "reflect", 1, 2, 0, None, coords, value / 2, value, None
        )
        return fs.RayArrivals(
            np.array([1]),
            np.zeros((1, 2)),
            np.array([1]),
            np.array([7]),
            np.array([[1.0, 1.0]]),
            value,
            value * 0,
            2,
            value * 0,
            value,
            v,
            v,
            coords,
            coords,
            value,
            value,
            value,
            value,
            value,
            value,
            value,
            (event,),
        )

    n = len(xs)
    zeros = np.zeros((1, 1), int)
    return fs.MultipathArrivals(
        tuple(row(x) for x in xs),
        np.arange(1, n + 1)[:, None, None],
        zeros + n,
        zeros + flags,
        zeros + n + rejected,
        zeros + rejected,
        zeros,
        zeros,
        np.array([count]),
        np.array([2]),
        policy=fs.RayDiscovery(),
        phase="deep",
    )


def test_rank_crossing_and_masks():
    a = sample([-120, 210], 80)
    b = sample([210, -120], 161, flags=8)
    check = a.convergence(replace(b, branch=b.branch + 7))
    assert isinstance(check, fs.MultipathConvergence)
    assert check.stable.item() and check.near_fold.item()
    assert check.summary()["matched"] == 2
    assert check.fine_rank.ravel().tolist() == [1, 0]
    assert not a.convergence(a).stable.item()
    assert a.convergence(a).under_sampled.item()
    for f in (1, 2, 4, 16, 32):
        assert a.convergence(replace(b, flags=b.flags | f)).limited.item()
    assert not a.convergence(replace(b, rejected=b.rejected + 1)).stable.item()
    c = a.convergence(sample([210, 70], 165))
    assert c.gained.item() == c.lost.item() == 1
    assert np.isnan(c.delta_s[0, 0, 0])
    assert c.fine_rank[0, 0, 0] == -1
    assert not c.stable.item()
    assert a.convergence(replace(b, branch=-b.branch)).summary()["matched"] == 0
    later = replace(
        b,
        policy=replace(b.policy, max_crossings=2),
        crossing=np.array([2, 1])[:, None, None],
    )
    changed = a.convergence(later)
    assert changed.summary()["matched"] == 1
    assert changed.gained.item() == changed.lost.item() == 1


def test_maximum_cardinality_then_drift():
    # Greedy matching takes 0->1 and leaves 4 with no eligible partner.
    a = sample([0, 4], 80)
    b = sample([1, -3], 161)
    test = a.convergence(b, event_m=1.0)
    assert test.fine_rank.ravel().tolist() == [1, 0]
    assert test.drift.item() and not test.stable.item()
    assert a.convergence(b, event_m=4.0).stable.item()
    altered = replace(a.first, seconds=a.first.seconds + 0.0002)
    b = replace(a, ranks=(altered, a.ranks[1]), fan_rays=np.array([120]))
    assert a.convergence(b).drift.item()
    assert a.convergence(b).delta_s[0, 0, 0] == pytest.approx(0.0002)
    altered = replace(a.first, launch=np.array([[[1.0, 0.0]]]))
    assert a.convergence(replace(b, ranks=(altered, a.ranks[1]))).lost.item() == 1


def test_catalog_checks_and_empty():
    a = sample([120], 70)
    b = sample([120], 81)
    with pytest.raises(ValueError, match="catalogs"):
        a.convergence(
            replace(b, ranks=(replace(b.first, receivers=b.first.receivers + 1),))
        )
    with pytest.raises(ValueError, match="directed phase"):
        a.convergence(replace(b, phase="other"))
    with pytest.raises(ValueError, match="directed phase"):
        a.convergence(
            replace(
                b,
                ranks=(
                    replace(b.first, events=(replace(b.first.events[0], incident=2),)),
                ),
            )
        )
    with pytest.raises(ValueError, match="section_axis"):
        a.convergence(replace(b, policy=fs.RayDiscovery(section_axis=1)))
    with pytest.raises(ValueError, match="positive"):
        a.convergence(b, angle_deg=np.nan)
    missing = replace(
        a,
        retained=a.retained * 0,
        branch=a.branch * 0,
        ranks=(replace(a.first, status=np.array([[10]])),),
    )
    check = missing.convergence(b)
    assert check.empty.item() and not check.stable.item()
    assert check.gained.item() == 1 and check.summary()["max_abs_s"] is None


def test_refinement_controls():
    p = fs.RayDiscovery3D(fold_levels=1)
    q = p.denser(max_fan_rays=16384)
    assert q.cross_intervals == 2 * p.cross_intervals
    assert (
        q.initial_intervals == 2 * p.initial_intervals
        and q.max_gap_m == p.max_gap_m / 2
    )
    assert q.fold_levels == 1
    with pytest.raises(ValueError, match="grid"):
        p.denser(max_fan_rays=512)
    for v in (-1, 9, True, 1.2):
        with pytest.raises(ValueError, match="fold_levels"):
            fs.RayDiscovery(fold_levels=v)
