"""source_spectrum_correction holds one q per RHS; spectra go to SourceSignature."""

import numpy as np
import pytest
import xarray as xr

from frequensolve.imaging.misfit import Preprocess


@pytest.mark.parametrize(
    "scale",
    [
        np.ones((3, 2), dtype=complex),  # (frequency, source)
        xr.DataArray(np.ones(3, dtype=complex), dims="frequency"),
        lambda f: 1.0 + 0.0 * f,
    ],
)
def test_per_frequency_values_point_to_source_signature(scale):
    with pytest.raises(ValueError, match="SourceSignature"):
        Preprocess.source_spectrum_correction(scale, [0.0])


def test_per_rhs_values_and_real_imaginary_pairs_are_accepted():
    hook = Preprocess.source_spectrum_correction([1 + 1j, 2.0], [[0.0, 0.1], [0, 0]])
    assert hook.params["scale"] == [[1.0, 1.0], [2.0, 0.0]]
