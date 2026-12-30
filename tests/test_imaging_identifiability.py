"""Checks against small explicit normals and separable difference matrices."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.sparse.linalg import LinearOperator

from frequensolve import imaging as im

pytestmark = pytest.mark.unit


def test_exact_coupling_and_local_inverses():
    rng = np.random.default_rng(42)
    j = rng.normal(size=(31, 15))
    h = j.T @ j
    sketch = im.MultiparameterSketch(h, ["vp", "rho", "vs"], probes=5, batch_size=4)
    np.testing.assert_allclose(
        sketch.eigenvalues, np.linalg.eigvalsh(h)[::-1], rtol=1.0e-10
    )
    np.testing.assert_allclose(
        sketch.inverse(2.0) @ np.eye(15),
        np.linalg.inv(h + 2.0 * np.eye(15)),
        atol=1.0e-12,
    )
    blocks = sketch.local_blocks()
    inv = sketch.inverse(2.0, mode="block") @ np.eye(15)
    for i in range(5):
        idx = np.arange(i, 15, 5)
        hi = h[np.ix_(idx, idx)]
        np.testing.assert_allclose(blocks[i], hi, atol=1.0e-11)
        np.testing.assert_allclose(
            inv[np.ix_(idx, idx)], np.linalg.inv(hi + 2.0 * np.eye(3)), atol=1.0e-12
        )
    np.testing.assert_allclose(
        sketch.inverse(2.0, mode="diagonal") @ np.ones(15), 1 / (np.diag(h) + 2.0)
    )
    for i, energy in enumerate(sketch.independent_energy):
        take = np.arange(15) // 5 == i
        r = (
            j[:, take]
            - j[:, ~take] @ np.linalg.lstsq(j[:, ~take], j[:, take], rcond=None)[0]
        )
        assert energy == pytest.approx(
            np.linalg.norm(r) ** 2 / np.linalg.norm(j[:, take]) ** 2
        )


def test_distinguishes_same_mode_and_shifted_ambiguity():
    q = np.eye(4)
    j = np.hstack([q, np.roll(q, 1, axis=0)])
    s = im.MultiparameterSketch(j.T @ j, ["v", "r"], probes=4)
    assert s.correlations[0, 1] == pytest.approx(0, abs=1.0e-12)
    np.testing.assert_allclose(s.independent_energy, 0.0, atol=1.0e-12)
    assert len(s.eigenvalues) == 4
    zero = im.MultiparameterSketch(np.zeros((8, 8)), ["v", "r"], probes=3)
    assert np.isnan(zero.independent_energy).all() and np.isnan(zero.correlations).all()
    for mode in ("diagonal", "block", "coupled"):
        np.testing.assert_allclose(
            zero.inverse(0.25, mode=mode) @ q.repeat(2, axis=0), 4 * q.repeat(2, axis=0)
        )


def test_memory_guards_and_seeded_batching():
    calls = []

    def act(x):
        calls.append(x.shape[1])
        return x.copy()

    h = LinearOperator((26, 26), matvec=lambda x: x, matmat=act, dtype=float)
    with pytest.raises(MemoryError):
        im.MultiparameterSketch(h, ["a", "b"], max_memory_bytes=5)
    assert not calls
    s = im.MultiparameterSketch(h, ["a", "b"], batch_size=3, seed=51)
    assert calls == [3, 3, 2]
    m = s.inverse(0.5)
    v = np.arange(26, dtype=float)
    assert v @ (m @ v) > 0
    assert len(calls) == 3
    other = im.MultiparameterSketch(h, ["a", "b"], batch_size=1, seed=51)
    np.testing.assert_allclose(m @ v, other.inverse(0.5) @ v, atol=1.0e-12)
    assert not s.modes.flags.writeable and not s.projection.flags.writeable
    with pytest.raises(ValueError, match="orthonormal"):
        im.MultiparameterSketch(h, ["a", "b"], basis=np.ones((13, 4)))
    for bad in (
        -np.eye(8),
        np.ones((8, 8)) * 1j,
        np.triu(np.ones((8, 8))),
        np.full((8, 8), np.nan),
    ):
        with pytest.raises(ValueError):
            im.MultiparameterSketch(bad, ["a", "b"])
    with pytest.raises(ValueError):
        s.inverse(0.0)


@pytest.mark.parametrize("shape", [(5,), (5, 3), (5, 2, 3)])
def test_tensor_metric_and_whitening(shape):
    weights = np.arange(len(shape)) + 0.3
    metric = im.TensorGridMetric(shape, mass=0.01, differences=weights)
    r = 0.01 * np.eye(metric.size)
    for i, n in enumerate(shape):
        d = np.diff(np.eye(n), axis=0)
        a = np.kron(
            np.eye(int(np.prod(shape[i + 1 :]))),
            np.kron(d.T @ d, np.eye(int(np.prod(shape[:i])))),
        )
        r += weights[i] * a
    h = block_diag(r, r)
    op = metric.operator(2)
    eye = np.eye(h.shape[0])
    np.testing.assert_allclose(op @ eye, h, atol=1.0e-12)
    w = metric.operator(2, power=-0.5)
    np.testing.assert_allclose(w @ h @ w.matmat(eye), eye, atol=1.0e-12)
    basis = metric.smooth_basis(3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1.0e-13)
    np.testing.assert_allclose(
        basis.T @ r @ basis, np.diag(np.linalg.eigvalsh(r)[:3]), atol=1.0e-12
    )
    with pytest.raises(ValueError):
        metric.smooth_basis(metric.size + 1)
