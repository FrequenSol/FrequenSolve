"""Extended migration templates, coordinate reuse and native result loading."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from frequensolve.imaging import _extended_result as kernels
from frequensolve.orchestrator.sites.base import BaseSite, JobStatus, RunResult
from tests.imaging_fakes import layered_simulation


def test_named_cartesian_grid_round_trip():
    grid = fs.CartesianGrid(
        x=np.arange(281) * 25 * fs.ureg.m, z=np.arange(61) * 0.025 * fs.ureg.km
    )
    assert grid.n == [281, 61]
    assert grid.x1 == pytest.approx([7000, 1500])
    assert grid.dx == pytest.approx([25, 25])
    assert grid.units == "m"
    template = grid.as_xarray()
    assert template.dims == ("z", "x")
    assert template.x.attrs["units"] == "m"
    payload = grid.to_fs()
    for copy in (
        fs.CartesianGrid.from_fs(payload),
        fs.CartesianGrid(coords=template.coords),
        fs.CartesianGrid.from_xarray(template),
        fs.CartesianGrid(z=template.z, x=template.x),
    ):
        assert copy.to_fs() == payload
    assert (
        fs.CartesianGrid([281, 61], [0, 0], [7000, 1500], units="m").to_fs() == payload
    )
    wave = fs.WavefieldOutput(grid=grid, field="pressure")
    assert wave.grid["dims"] == ["z", "x"]


@pytest.mark.parametrize(
    "params",
    [
        {"x": [0, 0, 2]},
        {"x": [0, 2, 1]},
        {"z": [0, np.nan]},
        {"z": [0, 1, 3]},
        {"x": [0, 1], "dx": [1]},
        {"x": [0, 1], "coords": {"z": [0, 1]}},
        {"x": [0, 1], "dims": ["y"]},
        {"coords": {}},
    ],
)
def test_invalid_grid(params):
    with pytest.raises(ValueError):
        fs.CartesianGrid(**params)


def test_grid_names_and_coordinate_units():
    grid = fs.CartesianGrid(
        coords={"z": ("z", [0, 1, 2], {"units": "km"}), "r": [0, 500, 1000]}, units="m"
    )
    assert grid.dims == ["r", "z"]
    assert grid.x1 == [1000, 2000]
    assert fs.CartesianGrid(y=[0, 1], x=[0, 1], z=[0, 1]).dims == ["x", "y", "z"]


@pytest.fixture
def simulation(tmp_path):
    return layered_simulation(tmp_path / "project")


def template(simulation, transient):
    if transient:
        return fs.TransientJob(
            "template",
            simulation,
            time=fs.TimeIntegration(
                0.0, 0.04, dt=0.004, f_max=20.0, scheme="gauss", order=4
            ),
            source=fs.TimeFunction.ricker(10.0, delay=0.2),
        )
    return fs.FrequencyDomainJob("template", simulation, [5.0])


def migration(forward, **options):
    grid = fs.CartesianGrid(x=[0.0, 0.025, 0.05], z=[0.0, 0.025], units="km")
    options.setdefault(
        "shifts", im.HalfShifts.cuts(x=[-25, 0, 25], time=[-0.002, 0, 0.002])
    )
    return im.ExtendedImageJob.from_forward(forward, grid=grid, **options)


@pytest.mark.parametrize("transient", [False, True])
@pytest.mark.parametrize(
    "observed,override,expected",
    [(None, None, "data"), ("obs.h5", None, "residual"), ("obs.h5", "data", "data")],
)
def test_from_forward(simulation, transient, observed, override, expected):
    f = template(simulation, transient)
    before = f.to_fs()
    j = migration(
        f, observed=observed, backpropagate=override, midpoints={"x": 25 * fs.ureg.m}
    )
    payload = j.native_job.to_fs()
    assert j.backpropagate == expected
    assert j.midpoints["x"].tolist() == [0.025]
    if transient:
        assert j.native_job.time == f.time and j.native_job.source == f.source
        opts = payload["simulation"]["overrides"]["Solver"]["transient_rtm"]
        assert "retain_pairs" not in opts
        assert ("observed" in opts) == bool(observed)
    else:
        assert payload["_type"] == "ImageKernelJob"
        assert j.native_job.f_list == f.f_list
        opts = payload["Imaging"]
        assert opts["field_retention"] == "none"
        assert not j.native_job.requires_postprocess()
        assert not j.native_job.preserve_task_outputs
        assert opts["misfit"]["objective_terms"][0]["objective"]["kind"] == "l2"
    assert opts["extended_image"] == {
        "half_steps": [-1, 0, 0, 0, 1, 0],
        "half_times": [0, 0, -0.002, 0.002, 0],
        "counts": [1, 3, 1],
        "midpoints": [2, 5],
    }
    assert opts["backpropagate"] == expected
    assert opts["grid"]["units"] == "km"
    assert f.to_fs() == before


@pytest.mark.parametrize(
    "scheme",
    [
        "central_difference",
        "central_difference4",
        "rk4",
        "imex4",
        "explicit_generalized_alpha",
    ],
)
@pytest.mark.parametrize("observed", [None, "observed.h5"])
def test_explicit_template_preserves_method_and_clock(simulation, scheme, observed):
    forward = fs.TransientJob(
        "pulse",
        simulation,
        time=fs.TimeIntegration.explicit(
            0.0, 0.04, dt=0.004, scheme=scheme, f_max=20.0
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    before = forward.to_fs()
    job = migration(forward, observed=observed)
    assert job.native_job.time == forward.time
    assert job.native_job.time.method_name == scheme
    options = job.native_job.to_fs()["simulation"]["overrides"]["Solver"][
        "transient_rtm"
    ]
    assert options["extended_image"]["half_times"] == [0, 0, -0.002, 0.002, 0]
    assert options["backpropagate"] == ("residual" if observed else "data")
    assert ("observed" in options) == bool(observed)
    assert forward.to_fs() == before


def test_regional_template_rejected_before_migration(simulation):
    forward = fs.TransientJob(
        "regional",
        simulation,
        time=fs.TimeIntegration.explicit(
            0.0,
            0.04,
            dt=0.004,
            f_max=20.0,
            regional=fs.RegionalTimeStepping("local_explicit"),
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    with pytest.raises(ValueError, match="fixed global-step"):
        migration(forward)


def test_native_weights_follow_physical_labels(simulation):
    f = fs.FrequencyDomainJob("template", simulation, [4.0, 6.0])
    weights = xr.DataArray(
        [0.0, 1.0], dims="frequency", coords={"frequency": [6.0, 4.0]}
    )
    job = migration(f, weights=weights)
    assert job.native_job.to_fs()["Imaging"]["extended_image"]["weights"] == [1.0, 0.0]


def test_native_half_lag_on_a_float32_clock(simulation):
    forward = fs.TransientJob(
        "template",
        simulation,
        time=fs.TimeIntegration(
            0.0, 0.5, dt=np.float32(0.001), f_max=20.0, scheme="gauss", order=4
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    migration(forward, shifts=im.HalfShifts(time=0.2005))
    with pytest.raises(ValueError):
        migration(forward, shifts=im.HalfShifts(time=0.2006))


def test_invalid_templates_and_shifts(simulation):
    f = template(simulation, True)
    for opts in [
        dict(backpropagate="invalid"),
        dict(backpropagate="residual"),
        dict(weights=[1]),
        dict(shifts=im.HalfShifts(time=[0.001])),
        dict(shifts=im.HalfShifts(y=0)),
        dict(shifts=im.HalfShifts(x=[1])),
        dict(images={"e": "energy:acoustic"}),
        dict(midpoints={"y": 0}),
    ]:
        with pytest.raises(ValueError):
            migration(f, **opts)
    with pytest.raises(TypeError):
        im.ExtendedImageJob.from_forward(f, coords={}, shifts=im.HalfShifts(x=[0]))


def definition(job):
    value = {"grid": job.grid.to_fs(), "backpropagate": job.backpropagate}
    if isinstance(job.native_job, im.ImageKernelJob):
        value["images"] = job.native_job.to_fs()["Imaging"]["images"]
    return json.dumps(value)


@pytest.mark.parametrize("transient", [True, False])
@pytest.mark.parametrize("labelled", [False, True])
def test_only_fetches_completed_image_and_restores_tuple_order(
    transient, simulation, monkeypatch, tmp_path, labelled
):
    options = {}
    if labelled:
        labels = ["left", "origin", "right", "early", "late"]
        x = xr.DataArray([-25, 0, 25, 0, 0], dims="offset", coords={"offset": labels})
        t = xr.DataArray(
            [0, 0, 0, -2, 2],
            dims="offset",
            coords={"offset": labels},
            attrs={"units": "ms"},
        )
        options["shifts"] = im.HalfShifts(x=x, time=t[::-1])
    job = migration(template(simulation, transient), midpoints={"x": 0.025}, **options)
    path = tmp_path / "image.h5"
    operation = "transient" if transient else "pack"
    with h5py.File(path, "w") as h:
        h["extended/definition"] = definition(job)
        h["extended/values"] = np.arange(10).reshape(5, 2)
        h["extended/layout"] = [3, 2, 1, 3, -1, 0, 0, 0, 1, 0, 1, 3, 1, 2, 5]
        h["extended/half_times"] = [0.0, 0.0, -0.002, 0.002, 0.0]
        if not transient:
            h["extended/frequency"] = [5.0]
            h["extended/laplace"] = [0.0]
            h["extended/weights"] = [1.0]
    record = SimpleNamespace(
        successful=True,
        artifacts=[SimpleNamespace(role="image", path=path, bytes=path.stat().st_size)],
    )

    def load(root, name):
        assert name == operation
        return record

    monkeypatch.setattr(kernels, "load_operation_result", load)

    class Site:
        success = True
        reads = 0

        def fetch_artifacts(self, native, *, requests, include_defaults, operations):
            assert native is job.native_job and operations == (operation,)
            assert not include_defaults and len(requests) == 1
            assert requests[0].role == "image" and requests[0].retention == "durable"
            self.reads += 1

        def run(self, j, **kwargs):
            assert j is job.native_job
            return RunResult(
                j, JobStatus(state="completed" if self.success else "failed")
            )

    site = Site()
    with pytest.raises(RuntimeError):
        job.images.open()
    result = BaseSite.run(site, job, check=True)
    assert result.job is job
    assert site.reads == 0
    g = job.images.open().image.sel(x=0.025, z=0)
    np.testing.assert_array_equal(g, [0, 2, 8, 4, 6])
    if labelled:
        np.testing.assert_array_equal(g.offset, labels)
        assert g.sel(offset="early").offset_time == pytest.approx(-0.002)
    assert g.x.attrs["units"] == "km"
    assert result.images() is job.images.open()
    assert site.reads == 1
    site.success = False
    assert not BaseSite.run(site, job).successful
    with pytest.raises(RuntimeError):
        job.images.open()


def test_pack_uses_compact_dense_axes_and_signed_weights(
    simulation, monkeypatch, tmp_path
):
    job = migration(
        template(simulation, False),
        shifts=im.HalfShifts(time=[-0.005, 0.005], x=[-25, 0, 25]),
        midpoints={"z": 0.025, "x": [0.05, 0.0]},
        weights=[-0.5],
    )
    assert job.native_job.to_fs()["Imaging"]["extended_image"] == {
        "half_steps": [-1, 0, 0, 0, 1, 0],
        "half_times": [-0.005, 0.005],
        "weights": [-0.5],
        "midpoints": [6, 4],
    }
    path = tmp_path / "packed.h5"
    with h5py.File(path, "w") as h:
        h["extended/definition"] = definition(job)
        h["extended/values"] = np.arange(12).reshape(6, 2)
        h["extended/layout"] = [3, 2, 1, 3, -1, 0, 0, 0, 1, 0, 2, 2, 2, 6, 4]
        h["extended/half_times"] = [-0.005, 0.005]
        h["extended/frequency"] = [5.0]
        h["extended/laplace"] = [0.0]
        h["extended/weights"] = [-0.5]
    item = SimpleNamespace(role="image", path=path, bytes=path.stat().st_size)
    record = SimpleNamespace(successful=True, artifacts=[item])
    monkeypatch.setattr(kernels, "load_operation_result", lambda *args: record)
    image = kernels.open_image(job, None).image
    assert image.dims == ("z", "x", "offset_time", "offset_x")
    np.testing.assert_array_equal(image.sel(x=0.05).values, [[[0, 4, 8], [2, 6, 10]]])
    with h5py.File(path, "r+") as h:
        h["extended/layout"][0] = 9
    with pytest.raises(ValueError, match="grid or shifts"):
        kernels.open_image(job, None)
    item.bytes += 1
    with pytest.raises(ValueError, match="intact"):
        kernels.open_image(job, None)
    with pytest.raises(ValueError, match="pack"):
        BaseSite.run(object(), job, pack=False)


@pytest.mark.parametrize(
    "physics,prop", [("acoustic", "vp"), ("elastic", "vs"), ("coupled", "rho")]
)
def test_extended_fwi_products(simulation, physics, prop, tmp_path, monkeypatch):
    simulation.physics = physics
    ic = f"fwi:{physics}"
    energy = "energy:acoustic" if physics == "acoustic" else "energy:elastic"
    job = migration(
        template(simulation, False),
        images={
            "a": (ic, prop),
            "b": energy,
            "other": im.ImageSpec(ic.upper(), prop.capitalize()),
        },
        shifts=im.HalfShifts(x=[0]),
        observed="observations.h5",
    )
    imaging = job.native_job.to_fs()["Imaging"]
    assert imaging["backpropagate"] == "residual"
    assert imaging["images"] == [
        {"name": energy.split(":")[1], "IC": energy},
        {"name": f"fwi_{physics}_{prop}", "IC": ic, "property": prop},
    ]
    path = tmp_path / "packed.h5"
    with h5py.File(path, "w") as h:
        h["extended/definition"] = definition(job)
        h["extended/values"] = np.arange(12).reshape(2, 6)
        h["extended/layout"] = [3, 2, 2, 1, 0, 0, 1]
        h["extended/half_times"] = [0.0]
        h["extended/frequency"] = [5.0]
        h["extended/laplace"] = [0.0]
        h["extended/weights"] = [1.0]
    item = SimpleNamespace(role="image", path=path, bytes=path.stat().st_size)
    record = SimpleNamespace(successful=True, artifacts=[item])
    monkeypatch.setattr(kernels, "load_operation_result", lambda *args: record)
    ds = kernels.open_image(job, None)
    assert ds.a.attrs == {"condition": ic, "property": prop}
    np.testing.assert_array_equal(ds.a.values.ravel(), np.arange(6, 12))
    np.testing.assert_array_equal(ds.other, ds.a)
    np.testing.assert_array_equal(ds.b.values.ravel(), np.arange(6))
    job.native_job.images[f"fwi_{physics}_{prop}"].property = "different"
    with pytest.raises(ValueError, match="different imaging conditions"):
        kernels.open_image(job, None)


def test_extended_fwi_validation(simulation):
    f = template(simulation, False)
    for spec in (
        "fwi:acoustic",
        ("fwi:acoustic", "vs"),
        ("fwi:elastic", "vp"),
        ("energy:acoustic", "vp"),
        im.ImageSpec("fwi:acoustic", "vp", sources=[1]),
    ):
        with pytest.raises(ValueError):
            migration(f, images={"bad": spec})
    with pytest.raises(ValueError, match="per-image extension"):
        migration(
            f,
            images={
                "vp": im.ImageSpec(
                    "fwi:acoustic", "vp", extension={"kind": "half_lag", "values": [0]}
                )
            },
        )
    with pytest.raises(ValueError, match="FrequencyDomainJob"):
        migration(template(simulation, True), images={"vp": ("fwi:acoustic", "vp")})


def test_coupled_fwi_separates_medium_contributions(simulation):
    simulation.physics = "coupled"
    f = template(simulation, False)
    job = migration(
        f,
        images={
            "all": ("fwi:coupled", "vp"),
            "water": ("fwi:acoustic", "vp"),
            "rock": ("fwi:elastic", "vp"),
            "shear": ("fwi:elastic", "vs"),
        },
    )
    assert [(v.condition, v.property) for v in job.native_job.images.values()] == [
        ("fwi:coupled:acoustic", "vp"),
        ("fwi:coupled", "vp"),
        ("fwi:coupled:elastic", "vp"),
        ("fwi:coupled:elastic", "vs"),
    ]
    with pytest.raises(ValueError, match="property"):
        migration(f, images={"water": ("fwi:acoustic", "vs")})


def test_float32_grid_in_kilometres_preserves_spacing():
    x = (np.arange(2001) * 0.01).astype("f4")
    grid = fs.CartesianGrid(x=x, z=[0.5, 1.0], units="km")
    assert grid.dx[0] == pytest.approx(0.01)
    x[500] += 0.001
    with pytest.raises(ValueError, match="uniform"):
        fs.CartesianGrid(x=x, z=[0.5, 1.0], units="km")
