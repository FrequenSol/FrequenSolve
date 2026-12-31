"""Frequency-dense source encodings convert frequency quantities to Hz."""

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.units import ureg as u

WEIGHTS = np.ones((2, 1, 3), dtype=complex)


@pytest.mark.parametrize(
    "frequencies",
    [[5.0, 0.007] * u.kHz, [5000.0 * u.Hz, 7.0 * u.Hz], [5000.0, 7.0]],
    ids=["quantity", "list", "bare"],
)
def test_frequency_dense_encoding_stores_hertz(frequencies):
    encoding = fs.SourceEncoding.frequency_dense(WEIGHTS, frequencies)
    np.testing.assert_allclose(encoding.frequencies, [5000.0, 7.0])


def test_frequency_dense_encoding_rejects_non_frequencies():
    with pytest.raises(ValueError, match="frequency units"):
        fs.SourceEncoding.frequency_dense(WEIGHTS, [1.0, 2.0] * u.m)
