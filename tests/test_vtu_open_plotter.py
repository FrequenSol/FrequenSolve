"""plot_vtu(show=False) hands back a plotter the caller can keep drawing into."""

import pytest

from frequensolve.plotting.vtu import plot_vtu
from tests.test_seismic_plotting import _write_sample_vtu


def test_plot_vtu_without_show_returns_an_open_plotter(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = _write_sample_vtu(tmp_path)

    plotter = plot_vtu(path, "pressure", part="abs", show=False)

    assert isinstance(plotter, pv.Plotter)
    plotter.add_mesh(pv.Sphere(radius=0.1), color="white")
    plotter.screenshot(str(tmp_path / "added.png"))  # still renderable
    plotter.close()
    # Screenshot-only calls keep closing the plotter they made.
    assert (
        plot_vtu(path, "pressure", show=False, screenshot=tmp_path / "only.png") is None
    )
