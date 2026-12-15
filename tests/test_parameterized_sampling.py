"""Sampling a model whose gridded property carries an imaging control."""

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im

pytestmark = pytest.mark.unit


def test_gridded_reference_in_another_axis_order_samples_with_its_control(
    tmp_path,
):
    x = np.linspace(0.0, 2400.0, 25)
    z = np.linspace(0.0, 900.0, 10)
    vp = xr.DataArray(
        1500.0 + 2.0 * z[:, None] + 0.0 * x[None, :],
        dims=("z", "x"),  # model arrays are commonly (depth, lateral)
        coords={"z": z, "x": x},
    )
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0.0, 2400.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(
        name="water", physics="acoustic", properties={"vp": 1500.0, "rho": 1000.0}
    )
    model.add_surface(name="seabed", depth=100.0)
    model.add_layer(
        name="sediment", physics="acoustic", properties={"vp": vp, "rho": 2100.0}
    )
    model.add_surface(name="bottom", depth=900.0)
    project = fs.Project(name="p", path=tmp_path / "project")
    sim = project.new_simulation(name="s", physics="acoustic", dimension=2)
    sim += model
    controls = im.ControlSpace(
        vp=im.GridParameters(
            "vp", "sediment", spacing=[400.0, 200.0], degree=3, transform="log"
        )
    )
    inverted = controls.bind(sim).simulation
    sediment = next(
        layer for layer in inverted.model.layers if layer.name == "sediment"
    )
    sediment.properties["vp"].control.coefficients[...] = 0.1

    sampled = inverted.model.sample_uniform([25, 10])["vp"]

    reference = sim.model.sample_uniform([25, 10])["vp"]
    inside = reference.coords["z"] > 150.0  # away from the layer boundary
    np.testing.assert_allclose(
        sampled.where(inside, drop=True),
        reference.where(inside, drop=True) * np.exp(0.1),
        rtol=1e-12,
    )
