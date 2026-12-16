"""Image-domain requests use the ordinary transient template and mesh controls."""

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve import imaging as im
from tests.imaging_fakes import layered_simulation
from tests.test_transient_fwi import TransientFWISite, _store

u = fs.ureg


@pytest.fixture
def base(tmp_path):
    return transient_problem(tmp_path, "central_difference")


def transient_problem(tmp_path, scheme, *, physics="acoustic", **kw):
    simulation = layered_simulation(tmp_path / "case", save=False)
    simulation.physics = physics
    simulation.save()
    job = fs.TransientJob(
        "template",
        simulation,
        time=fs.TimeIntegration(0.0, 0.4, dt=0.004, f_max=20.0, scheme=scheme, **kw),
        point_source="dirac",
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    return im.ImagingProblem.from_forward(
        job,
        controls=im.MeshParameters("vp", "sediment", frequency=10 * u.Hz, epw=4),
        site=TransientFWISite(
            [
                "imaging.transient.waveform",
                "imaging.transient.fwi.explicit.acoustic",
                f"imaging.transient.fwi.implicit.{physics}",
            ]
        ),
        observed=_store(tmp_path / "observed.h5", dt=0.004),
    )


def definition(base, shifts, **midpoints):
    grid = fs.CartesianGrid(x=np.arange(0, 101, 25) * u.m, z=np.arange(0, 76, 25) * u.m)
    return im.ImageDomainProblem(base, grid=grid, shifts=shifts, midpoints=midpoints)


def test_paired_midpoints_and_time_fast_weights(base):
    x = xr.DataArray([0.05, 0.075, 0.05], dims="cip", attrs={"units": "km"})
    z = xr.DataArray([25, 50, 25], dims="cip", attrs={"units": "m"})
    shifts = im.HalfShifts(time=[-2, 0, 4] * u.ms, x=[0, 25] * u.m)
    p = definition(base, shifts, x=x, z=z)
    assert p.shape == (3, 3, 2)
    op = p.dso([1, 2, 3] * u.km / u.s)
    np.testing.assert_allclose(op[:, 0, 0], [2.0, 4.0, 6.0])
    obj = p.objective(op, weights=[1.0, 2.0, 3.0], maximize=True, normalize=True)
    with h5py.File(obj.weights) as f:
        np.testing.assert_array_equal(f["layout"][-3:], [8, 14, 8])
        np.testing.assert_array_equal(f["weights"][0], [1, 2, 3])
        np.testing.assert_allclose(
            f["coefficient"][()], -(op.transpose(2, 1, 0).reshape(6, 3) ** 2)
        )
    with pytest.raises(ValueError, match="imaging.transient.tomography"):
        obj.value()
    assert not base.site.jobs


def test_sparse_tuples_preserve_repeats(base):
    shifts = im.HalfShifts.offsets(
        [[0, 0], [25, 0.002], [0, -0.002], [25, 0.002]], dims=["x", "time"]
    )
    p = definition(base, shifts)
    assert p.shape == (4, 5, 4)
    obj = p.objective([1.0, 2.0, 3.0, 4.0])
    with h5py.File(obj.weights) as f:
        np.testing.assert_array_equal(f["coefficient"][:, 0], [1, 9, 4, 16])
    with pytest.raises(ValueError, match="nonnegative"):
        p.objective(1.0, weights=-1)
    with pytest.raises(ValueError, match="product grid"):
        p.illumination()
    with pytest.raises(ValueError, match="gather shape"):
        p.adjoint(None, np.zeros(4))


def test_reject_incomplete_paired_selection(base):
    with pytest.raises(ValueError, match="cip"):
        definition(base, im.HalfShifts(x=[0]), x=xr.DataArray([0, 25], dims="cip"))


def test_reject_non_velocity_controls(base, tmp_path):
    density = im.ImagingProblem.from_forward(
        base.template,
        controls=im.MeshParameters("rho", "sediment", frequency=10 * u.Hz, epw=4),
        observed=base.observed_store,
        site=base.site,
        workdir=tmp_path / "density",
    )
    with pytest.raises(ValueError, match="MeshParameters for Vp"):
        definition(density, im.HalfShifts(x=[0]))


def test_illumination_ratio_uses_zero_shift_and_signed_reflectivity(base, monkeypatch):
    p = definition(base, im.HalfShifts(time=[-2, 0, 2] * u.ms, x=[0] * u.m))
    data = np.zeros(p.shape)
    r = np.linspace(-1, 1, 20).reshape(4, 5)
    r[0, 0] = 0
    data[..., 1, 0] = r
    monkeypatch.setattr(p, "image", lambda v: xr.DataArray(data))

    def response(v, *, reflectivity):
        np.testing.assert_allclose(reflectivity, r)
        return xr.DataArray(data * 2)

    monkeypatch.setattr(p, "point_spread", response)
    ratio = r**2 / (r**2 + 0.1**2)
    np.testing.assert_allclose(
        p.illumination_gain(stabilization=0.1), ratio / ratio.max()
    )
    with pytest.raises(ValueError, match="positive finite"):
        p.illumination_gain(stabilization=0)


def test_frequency_endpoints_exclude_wrapped_grid_indices():
    from frequensolve.imaging._frequency_tomography import endpoints

    axes = dict(
        x=xr.DataArray(np.arange(5) * 0.025, attrs={"units": "km"}),
        z=xr.DataArray(np.arange(4) * 10, attrs={"units": "m"}),
    )
    # First point is on the left edge. Horizontal offsets there are invalid.
    spec = dict(midpoints=[6, 8, 8], half_steps=[1, 0, 0, 1])
    np.testing.assert_allclose(
        endpoints(axes, spec), [[0, 0], [50, 0], [25, 10], [75, 10], [0, 20], [50, 20]]
    )
    with pytest.raises(ValueError, match="No requested endpoint"):
        endpoints(axes, dict(midpoints=[1], half_steps=[1, 0]))


@pytest.mark.parametrize("n_tasks,layout", [(1, "rank"), (2, "shared")])
def test_frequency_background_task_paths(tmp_path, n_tasks, layout):
    from frequensolve.imaging.jobs import ControlGradientJob

    sim = layered_simulation(tmp_path / "case")

    def job(name, **spec):
        return ControlGradientJob(
            name,
            sim,
            [6.0 - 0.1j, 9.0 - 0.1j][:n_tasks],
            kind="rtm",
            tomography=dict(spec, backpropagate="data"),
            misfit=dict(receiver_groups=[dict(name="surface")]),
            gradient="gradient.h5",
        )

    image = job("paired", background="fields.json", background_layout=layout)
    assert image.requires_pack
    assert (
        image.background_file(n_tasks) == image._result_path / f"fields_{n_tasks}.json"
    )
    capture = ControlGradientJob.from_fs(image.to_fs())
    assert capture.background == image.background
    assert capture.background_layout == layout
    manifest = image.background_file(1 if n_tasks == 1 else None)
    gradient = job("gradient", weights=str(tmp_path / "dual.h5"), background=manifest)
    assert not gradient.requires_pack
    assert ControlGradientJob.from_fs(gradient.to_fs()).background == manifest
    with pytest.raises(ValueError, match="background_layout"):
        job("missing", background_layout=layout)
    with pytest.raises(ValueError, match="background_layout"):
        job("bad", weights="dual.h5", background=manifest, background_layout=layout)


def test_invalid_image_operators(base):
    p = definition(base, im.HalfShifts(x=[0] * u.m))
    with pytest.raises(ValueError, match="finite"):
        p.dso(np.nan * u.m / u.s)
    with pytest.raises(ValueError, match="finite"):
        p.objective(np.inf)
    with pytest.raises(ValueError, match="finite reflectivity"):
        p.point_spread(reflectivity=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="exactly one"):
        definition(base, im.HalfShifts(x=[25] * u.m)).illumination_gain()


@pytest.mark.parametrize("branch", ["reflections", "backscattering"])
def test_directional_contribution_declaration(base, branch):
    grid = fs.CartesianGrid(x=np.arange(5) * 25 * u.m, z=np.arange(6) * 20 * u.m)
    shifts = im.HalfShifts(x=[-25, 0, 25] * u.m)
    p = im.ImageDomainProblem(base, grid=grid, shifts=shifts, contributions=branch)
    assert p.contributions == branch
    assert p._options["contributions"] == branch
    with pytest.raises(ValueError, match="contributions"):
        im.ImageDomainProblem(base, grid=grid, shifts=shifts, contributions="P/S")
    assert not base.site.jobs


def test_directional_endpoints_expand_only_touched_columns():
    from frequensolve.imaging._frequency_tomography import endpoints

    axes = {
        d: xr.DataArray(np.arange(n) * 10, attrs={"units": "m"})
        for d, n in zip("xyz", [5, 3, 4])
    }
    spec = dict(midpoints=[23, 23], half_steps=[1, 0, 1])
    got = endpoints(axes, spec, columns=True)
    np.testing.assert_array_equal(
        got, [[x, 10, z] for z in range(0, 40, 10) for x in (10, 30)]
    )


@pytest.mark.parametrize("physics", ["acoustic", "elastic", "coupled"])
def test_frequency_receiver_source_transpose(physics):
    from frequensolve.imaging._frequency_tomography import _reciprocal_sources

    f = np.array([4.0, 8.0, 10.0])
    observed = np.broadcast_to(np.array([1 + 2j, 3 - 4j]), (3, 2, 2))
    rhs = _reciprocal_sources(observed, f, physics)
    for k, hz in enumerate(f):
        scale = (2 * np.pi * hz) ** 2 if physics == "coupled" else 1.0
        np.testing.assert_allclose(rhs[k], observed[k].conj() * scale)


def test_imaging_stride_and_checkpoint_interval(base):
    grid = fs.CartesianGrid(x=np.arange(0, 101, 25) * u.m, z=np.arange(0, 76, 25) * u.m)

    def request(lag=8, **options):
        return im.ImageDomainProblem(
            base, grid=grid, shifts=im.HalfShifts(time=[0, lag] * u.ms), **options
        )

    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            request(procs_per_job=bad)
    original = base.backend.submit_options.copy()
    assert request(procs_per_job=3).procs_per_job == 3
    assert request().procs_per_job == 1
    assert base.backend.submit_options == original
    p = request(imaging_stride=4, checkpoint_interval=13)
    assert p._options["imaging_stride"] == 4
    assert p.checkpoint_interval == 13
    assert p.shape == (4, 5, 2)
    with pytest.raises(ValueError, match="divide"):
        request(imaging_stride=3)
    with pytest.raises(ValueError, match="2.time"):
        request(lag=2, imaging_stride=4)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="checkpoint_interval"):
            request(checkpoint_interval=invalid)
        with pytest.raises(ValueError, match="imaging_stride"):
            request(imaging_stride=invalid)


def test_checkpoint_request_requires_native_support(base):
    base.site.operations.append("imaging.transient.tomography")
    grid = fs.CartesianGrid(x=np.arange(0, 101, 25) * u.m, z=np.arange(0, 76, 25) * u.m)
    for options in (dict(imaging_stride=5), dict(checkpoint_interval=15)):
        p = im.ImageDomainProblem(
            base, grid=grid, shifts=im.HalfShifts(x=[0] * u.m), **options
        )
        with pytest.raises(ValueError, match="tomography.replay"):
            p.objective(1.0).linearize()
    assert not base.site.jobs


@pytest.mark.parametrize("order", [3, 7])
def test_radau_native_image_contract(tmp_path, order):
    base = transient_problem(tmp_path, "radau", order=order)
    base.site.operations.append("imaging.transient.tomography")
    grid = fs.CartesianGrid(x=np.arange(5) * 25 * u.m, z=np.arange(4) * 25 * u.m)
    shifts = im.HalfShifts(x=[-25, 0, 25] * u.m, time=[-2, 0, 2] * u.ms)
    p = im.ImageDomainProblem(base, grid=grid, shifts=shifts)
    assert p.shape == (4, 5, 3, 3)
    with pytest.raises(ValueError, match="tomography.radau"):
        p.image()
    for kw in [{"imaging_stride": 2}, {"checkpoint_interval": 8}]:
        with pytest.raises(ValueError, match="full storage"):
            im.ImageDomainProblem(base, grid=grid, shifts=shifts, **kw)
    assert not base.site.jobs


@pytest.mark.parametrize("physics", ["elastic", "coupled"])
@pytest.mark.parametrize("order", [3, 7])
def test_radau_vector_contract(tmp_path, physics, order):
    # Only test the client contract here. The native cases supply physical surveys.
    base = transient_problem(tmp_path, "radau", physics=physics, order=order)
    base.site.operations.extend(
        [
            "imaging.transient.tomography",
            "imaging.transient.tomography.radau",
            "imaging.transient.tomography.vector",
        ]
    )
    grid = fs.CartesianGrid(x=np.arange(5) * 25 * u.m, z=np.arange(4) * 25 * u.m)
    shifts = im.HalfShifts(
        x=[-25, 0, 25] * u.m, z=[0, 25] * u.m, time=[-2, 0, 2] * u.ms
    )
    p = im.ImageDomainProblem(base, grid=grid, shifts=shifts)
    assert p.shape == (4, 5, 3, 2, 3)
    assert p._migration.conditions["image"] == "displacement_correlation"
    with pytest.raises(ValueError, match=r"tomography\.radau\.vector"):
        p.image()
    assert not base.site.jobs
