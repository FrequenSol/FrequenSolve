"""Lattice coefficients Sauce freezes between supported ones are reported."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from frequensolve.imaging.controls import interior_frozen_coefficients
from frequensolve.imaging.problem import _warn_unsupported_interior


def _stripes():
    # (x, z) = (6, 4), first axis fastest; x columns 2 and 3 frozen inside,
    # the last x column frozen at the edge (outside the material).
    supported = np.ones((6, 4), dtype=bool)
    supported[[2, 3], :] = False
    supported[5, :] = False
    return supported.reshape(-1, order="F")


def test_interior_gaps_are_counted_apart_from_edges():
    count, runs = interior_frozen_coefficients((6, 4), _stripes())
    assert count == 8 and runs == (2, 0)


def test_adopting_a_striped_mask_warns_with_a_spacing():
    block = SimpleNamespace(
        kind="grid",
        complex=False,
        dims=("x", "z"),
        coords={"x": np.arange(6) * 25.0, "z": np.arange(4) * 25.0},
        shape=(6, 4),
        units="m",
    )
    space = SimpleNamespace(block=lambda name: block)

    with pytest.warns(RuntimeWarning, match=r"8 of 24 .*x >= 75 m"):
        _warn_unsupported_interior(space, "vp", _stripes(), 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        edge_only = np.ones((6, 4), dtype=bool)
        edge_only[5, :] = False
        _warn_unsupported_interior(space, "vp", edge_only.reshape(-1, order="F"), 0.01)
