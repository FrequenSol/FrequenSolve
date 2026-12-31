"""Ensemble-space assimilation with independent and correlated observations."""

import numpy as np
import pytest

from frequensolve.assimilation import (
    BoundedParameter,
    Observation,
    ObservationBlock,
    assimilate,
)


def observations(values, error):
    return ObservationBlock(
        tuple(Observation(str(i), v, 0, 1) for i, v in enumerate(values)), error
    )


@pytest.mark.parametrize("alpha", [(1.0,), (2.0, 2.0), (4.0, 4.0, 2.0)])
def test_matches_gaussian_conditioning_for_correlated_data(alpha):
    x = np.random.default_rng(133).normal(size=(20, 4))
    H = np.array([[2.0, 0.0, -0.5, 1.0], [1.0, 1.0, 1.0, 0.0]])
    cov = np.array([[3.0, 1.2], [1.2, 1.0]])
    data = np.array([0.42, 1.1])
    C = np.cov(x.T)
    gain = C @ H.T @ np.linalg.inv(H @ C @ H.T + cov)
    mean = x.mean(axis=0)
    seen = []

    def predict(z, blocks):
        assert not z.flags.writeable
        seen.append(z.copy())
        yield z @ H.T

    updates = assimilate(
        x, [observations(data, cov)], predict, cutoff=1, inflation=alpha
    )
    post = updates[-1].ensemble
    np.testing.assert_allclose(
        post.mean(axis=0), mean + gain @ (data - H @ mean), atol=2e-13
    )
    np.testing.assert_allclose(np.cov(post.T), C - gain @ H @ C, atol=2e-13)
    np.testing.assert_array_equal(seen[0], x)
    assert len(seen) == len(alpha)
    for before, step in zip(seen[1:], updates):
        np.testing.assert_array_equal(before, step.ensemble)
    assert all(0 < step.effective_rank <= 2 for step in updates)


def test_cutoff_filters_late_and_future_data_before_whitening():
    x = np.array([[-1.0], [1.0]])
    block = ObservationBlock(
        (
            Observation("late", 1000, 0, 8),
            Observation("now", 1, 2, 3),
            Observation("future", 1e5, 7, 9),
        ),
        [[4, 1, 0.1], [1, 4, 1], [0.1, 1, 4]],
    )

    def forward(z, blocks):
        assert blocks[0].names == ("now",)
        yield z

    assert assimilate(x, [block], forward, cutoff=2) == ()
    post = assimilate(x, [block], forward, cutoff=3)[-1].ensemble
    np.testing.assert_allclose(post.mean(), 1 / 3)
    np.testing.assert_allclose(post.var(ddof=1), 4 / 3)
    assert block.names == ("late", "now", "future")


def test_streamed_diagonal_and_dense_blocks_agree():
    rng = np.random.default_rng(56)
    x = rng.normal(size=(12, 5))
    measured = rng.normal(size=5)
    errors = np.arange(1, 6, dtype=float)
    joint = observations(measured, np.diag(errors**2))
    split = [
        ObservationBlock(joint.observations[s], errors[s])
        for s in (slice(2), slice(2, None))
    ]
    a = assimilate(x, [joint], lambda z, _: [z], cutoff=1)
    b = assimilate(x, split, lambda z, _: (p for p in (z[:, :2], z[:, 2:])), cutoff=1)
    np.testing.assert_allclose(a[-1].ensemble, b[-1].ensemble, atol=1e-13)


def test_bounded_transform_and_unobservable_data():
    p = BoundedParameter("perm", 0.1, 4.0)
    z = np.array([[-1.0], [0.0], [2.0]])
    b = observations([0.5], [0.4])
    step = assimilate(z, [b], lambda x, _: [np.ones_like(x)], cutoff=1)[-1]
    np.testing.assert_allclose(step.ensemble, z)
    np.testing.assert_allclose(p.decode([-1000.0, 0.0, 1000.0]), [0.1, 2.05, 4.0])
    assert step.effective_rank == 0


@pytest.mark.parametrize(
    "error",
    [
        [0, 1],
        [-1, 1],
        [1],
        [[1, 2], [2, 1]],
        [[1, 1], [1, 1]],
        [[1, 2], [0, 1]],
        [np.nan, 1],
    ],
)
def test_invalid_error_models(error):
    with pytest.raises(ValueError):
        observations([1, 2], error)


def test_invalid_batches_and_double_counting():
    b = observations([0.5], [0.4])
    x = np.ones((2, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        assimilate(x, [b, b], lambda *_: [], cutoff=1)
    for predictions_ in ([], [x, x], [x[:1]], [x.astype(complex)], [x * np.nan]):
        with pytest.raises(ValueError):
            assimilate(x, [b], lambda *_: predictions_, cutoff=1)
    for inflation in ((), (2.0,), (-1.0, 1.0), (np.nan,)):
        with pytest.raises(ValueError, match="inflation"):
            assimilate(x, [b], lambda *_: [x], cutoff=1, inflation=inflation)


def test_shared_sensor_and_baseline_errors_match_dense_marginal():
    rng = np.random.default_rng(63)
    x = rng.normal(size=(13, 4))
    h = rng.normal(size=(4, 12))
    obs = tuple(Observation(str(i), 0.1 * i, 0, i % 3) for i in range(12))
    sigma = rng.uniform(0.3, 2.0, size=12)
    loadings = rng.normal(size=(12, 2))
    dense = ObservationBlock(obs, np.diag(sigma**2) + loadings @ loadings.T)
    compact = ObservationBlock(obs, sigma, loadings)
    for cutoff in (0.0, 1.0, 2.0):

        def predict(z, blocks):
            return [z @ h[:, [int(n) for n in blocks[0].names]]]

        a = assimilate(x, [dense], predict, cutoff=cutoff)
        b = assimilate(x, [compact], predict, cutoff=cutoff)
        np.testing.assert_allclose(a[-1].ensemble, b[-1].ensemble, atol=2e-13)
        assert a[-1].whitened_rms == pytest.approx(b[-1].whitened_rms)
    with pytest.raises(ValueError, match="shared"):
        ObservationBlock(obs, sigma, loadings[:-1])


def test_large_observation_count_uses_only_small_independent_blocks():
    # 32,768 readings would require an 8 GiB double precision dense covariance.
    chunks = 128
    width = 256
    blocks = [
        ObservationBlock(
            tuple(Observation(f"{i}/{j}", 1.0, 1.0, 1.0) for j in range(width)),
            np.full(width, 100.0),
        )
        for i in range(chunks)
    ]
    x = np.array([[-1.0], [0.0], [1.0]])

    def predict(z, active):
        for block in active:
            yield np.broadcast_to(z, (len(z), len(block.names)))

    step = assimilate(x, blocks, predict, cutoff=1, inflation=(1.0,))[0]
    assert step.observations == width * chunks
    assert step.ensemble.mean() == pytest.approx(
        width * chunks / (1.0e4 + width * chunks)
    )
