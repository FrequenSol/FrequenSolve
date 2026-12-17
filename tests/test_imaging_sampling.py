"""Physical coordinate, frequency and time sampling across imaging workflows."""

import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging._objective import _ObjectiveSpace
from frequensolve.imaging.data import DataVector, _DataSegment
from frequensolve.imaging.problem import Linearization
from tests.imaging_fakes import FakeImagingSite, layered_simulation
from tests.test_imaging_statistics import StatisticalSite
from tests.test_imaging_workflows import _problem
from tests.test_transient_fwi import WAVELET, TransientFWISite, _store


@pytest.mark.parametrize("degree", [None, 1, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_refine_profile_in_physical_coordinates(tmp_path, degree, reverse):
    u = fs.ureg
    sim = fs.Project(name="p", path=tmp_path / "p").new_simulation(
        name="sim", physics="acoustic", dimension=2
    )
    model = fs.LayeredModel(name="model", dimension=2, x_limits=[0, 4] * u.km)
    model.add_surface(name="top", depth=0 * u.km)
    model.add_layer(name="rock", properties={"vp": 2000.0, "rho": 2000.0})
    model.add_surface(name="bottom", depth=0.65 * u.km)
    sim += model

    def space(n, bare):
        options = dict(nodes=np.linspace(0, 650, n)) if bare else dict(count=n)
        spec = im.DepthProfile("vp", "rock", degree=degree, **options)
        return im.ControlSpace(vp=spec).bind(sim)

    source, target = space(5, not reverse), space(9, reverse)

    def ramp(space):
        profile = space.zeros().to_xarray("vp")
        coord = profile[profile.dims[0]]
        return (
            0.01
            + 0.04 * fs.Q_(coord.values, coord.attrs["units"]).to("m").magnitude / 650
        )

    np.testing.assert_allclose(
        source.transfer_to(target, ramp(source)).values, ramp(target), atol=1e-10
    )
    nodes = fs.Q_(np.linspace(0, 0.65, 17, dtype=np.float32), "km")
    assert (
        im.ControlSpace(vp=im.DepthProfile("vp", "rock", nodes=nodes)).bind(sim).size
        == 17
    )


def test_frequency_binding_never_writes_forward_simulation(tmp_path, monkeypatch):
    simulation = layered_simulation(tmp_path / "project")
    path = simulation._save_path()
    before = path.stat().st_mtime_ns, path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Imaging construction re-exported the original simulation")

    monkeypatch.setattr(simulation, "save", forbidden)
    problem = im.ImagingProblem(
        simulation,
        controls=im.DepthProfile("vp", "sediment", count=5),
        observed={"surface": tmp_path / "data.h5"},
        frequencies=[4],
        site=FakeImagingSite(seed=7),
    )
    assert problem.simulation._save_path() != path
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before


def test_physical_weights_and_stage_selection(tmp_path):
    bins = [4, 4.00002, 1000 - 0.005j]
    problem = _problem(tmp_path, FakeImagingSite(seed=7), frequencies=bins)
    weights = xr.DataArray(
        [3, 1, 2],
        dims="frequency",
        coords={
            "frequency": ("frequency", [1, 0.004, 0.00400002], {"units": "kHz"}),
            "laplace": ("frequency", [-0.005, 0, 0], {"units": "Hz"}),
        },
    )
    view = problem.restrict(weights=weights)
    assert view.weights == (1, 2, 3)
    assert im.Stage(frequencies=bins, weights=weights, iterations=1).weights == (
        1,
        2,
        3,
    )
    assert view.restrict(frequencies=[bins[2], bins[1]]).weights == (3, 2)
    with pytest.raises(ValueError, match="not one of"):
        view.restrict(frequencies=[1000])
    with pytest.raises(ValueError, match="frequency"):
        view.restrict(weights=weights.drop_vars("laplace"))


def test_weight_data_leaves_sparse_padding_and_input_alone(monkeypatch):
    segments = [
        _DataSegment(g, ("p",), (1,), (1, 2, 3), ("Pa",)) for g in ("dense", "partial")
    ]
    space = _ObjectiveSpace((4.0, 6.0), segments)
    space._dense = {"dense"}
    space._keys = [{"partial": np.zeros((n, 3))} for n in (1, 2)]
    lin = object.__new__(Linearization)
    lin._data_space = space
    lin.frequencies = space.frequencies
    lin.frequency_weights = (2.0, 0.0)
    monkeypatch.setattr(space, "term_layouts", lambda **kw: pytest.fail("layout built"))
    data = DataVector(np.full(space.size, 1 + 2j), space)
    np.testing.assert_array_equal(
        lin.weight_data(data).values,
        np.array([2, 2, 2, 0, 0, 0, 2, 1, 1, 0, 0, 1]) * (1 + 2j),
    )
    np.testing.assert_array_equal(data.values, 1 + 2j)


def test_illumination_matches_physical_nonuniform_depth(tmp_path):
    spec = im.DepthProfile.bspline(
        "vp", "sediment", nodes=[0, 100, 350, 1300], degree=2
    )
    lin = _problem(
        tmp_path, StatisticalSite(), controls=im.ControlSpace(vp=spec)
    ).linearize()
    field = (lin.space.zeros() + 1).to_xarray("vp")
    dim = field.dims[0]

    def weights(scale):
        coord = (field[dim].values * scale).astype(np.float32)
        ref = field.assign_coords({dim: (dim, coord, {"units": "km"})})
        return lin.illumination(im.ReferenceIllumination(reference=ref)).weights.values

    with pytest.raises(ValueError, match="coordinates"):
        weights(1.0)
    expected = lin.illumination(
        im.ReferenceIllumination(reference=field)
    ).weights.values
    np.testing.assert_allclose(weights(0.001), expected)


def test_rounded_clock_and_nyquist(tmp_path):
    clock = fs.TimeIntegration(
        0, 0.4, dt=np.float32(0.004), scheme="newmark", f_max=20.0
    )
    assert clock.steps == 100
    assert fs.TimeOutput(interval=0.004).steps(clock)[-1] == 100
    times = np.linspace(0, 0.4, 101, dtype=np.float32)
    assert fs.TimeOutput(times=times, align="exact").steps(clock)[-1] == 100
    with pytest.raises(ValueError, match="align"):
        fs.TimeOutput(times=[0.039], align="exact").steps(clock)
    assert (
        fs.TimeIntegration(0, 0.399, dt=0.004, scheme="newmark", f_max=20.0).steps == 99
    )
    problem = im.ImagingProblem(
        layered_simulation(tmp_path / "project"),
        controls=im.DepthProfile("vp", "sediment", count=4),
        observed=_store(tmp_path / "observations.h5", dt=0.004),
        time=clock,
        source=WAVELET,
        site=TransientFWISite(None),
    )
    assert problem.restrict(band=(0, 125)).band == (0, 125)
    with pytest.raises(ValueError, match="Nyquist"):
        problem.restrict(band=(0, 125.01))
