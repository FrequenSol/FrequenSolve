"""Acquisition legend labels in model plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.units import ureg as u


@pytest.mark.parametrize(
    "group, label",
    [
        ("receivers", "Receivers"),
        ("Receivers", "Receivers"),
        ("obn", "Receivers (obn)"),
    ],
)
def test_receiver_legend_label_does_not_repeat_a_generic_name(group, label):
    model = fs.LayeredModel(name="m", dimension=2, x_limits=[0.0, 1.0] * u.km)
    model.add_surface(name="top", depth=0.0 * u.km)
    model.add_layer(name="rock", properties={"vp": 2.0 * u.km / u.s})
    model.add_surface(name="bottom", depth=0.5 * u.km)
    acquisition = fs.Acquisition()
    acquisition.add_sources(kind="scalar", coords=[[0.5, 0.01]] * u.km)
    x = np.linspace(0.1, 0.9, 5)
    acquisition.add_receiver_group(
        name=group,
        device=fs.ReceiverNode(name="hydrophone"),
        coords=np.column_stack([x, np.full_like(x, 0.02)]) * u.km,
    )

    fig, ax = plt.subplots()
    try:
        model.plot("vp", resolution=[3, 3], ax=ax, acquisition=acquisition)
        labels = ax.get_legend_handles_labels()[1]
    finally:
        plt.close(fig)

    assert labels == [label, "Sources"]
