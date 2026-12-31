"""Recovered source mechanisms are projected onto one phase within solver precision."""

import numpy as np
import pytest

from frequensolve.imaging.problem import _real_components


def _pack(coords):
    coords = np.asarray(coords, dtype=complex)
    values = np.zeros(2 * coords.size)
    values[0::2], values[1::2] = coords.real, coords.imag
    return values


def test_single_precision_imaginary_noise_keeps_a_real_mechanism():
    mechanism = np.array([1.0, -0.6, 0.25])
    noise = 1e-5 * np.array([0.7, -1.0, 0.4])  # what an FP32 recovery carries

    real, phase = _real_components(_pack(mechanism + 1j * noise), "m")

    assert phase == 1.0
    np.testing.assert_allclose(real, mechanism)


def test_a_common_phase_is_recovered_with_noise():
    mechanism = np.array([1.0, -0.6, 0.25])
    rotation = np.exp(0.4j)
    noisy = mechanism * rotation + 1e-5j * np.array([1.0, 0.0, -1.0])

    real, phase = _real_components(_pack(noisy), "m")

    assert phase == pytest.approx(rotation, abs=1e-4)
    np.testing.assert_allclose(real * phase, noisy, atol=2e-5)


def test_different_phases_raise_with_the_residual():
    with pytest.raises(NotImplementedError, match=r"residual \d\.\d+e"):
        _real_components(_pack([1.0, 1.0j]), "m")
