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


@pytest.mark.parametrize("source", ["auto", "dirac"])
def test_migration_reuses_incident_load(simulation, source):
    forward = fs.FrequencyDomainJob(
        "template",
        simulation,
        [5.0],
        point_source=source,
        gaussian_amplitude_ratio=0.98,
    )
    native = migration(forward).native_job
    payload = native.to_fs()
    assert payload.get("point_source") == forward.to_fs().get("point_source")
    restored = type(native).from_fs(payload)
    assert restored.to_fs().get("point_source") == payload.get("point_source")
    if source == "auto":
        assert payload["point_source"] == {"type": "gaussian", "amplitude_ratio": 0.98}
        changed = dict(payload, point_source={"type": "dirac"})
        assert native._fingerprint_job_payload(
            payload
        ) != native._fingerprint_job_payload(changed)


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


@pytest.mark.parametrize("pair", ["PP", "PS", "SP", "SS"])
def test_modal_images(simulation, pair):
    simulation.physics = "elastic"
    product = f"mode:{pair.lower()}:energy:complement"
    job = migration(
        template(simulation, False),
        images={"first": pair, "duplicate": product},
        shifts=im.HalfShifts(x=[-12.5, 0, 12.5] * fs.ureg.m),
        angles=np.array([-30, 0, 30]) * fs.ureg.degree,
        angle_reduction="mean",
    )
    config = job.native_job.to_fs()["Imaging"]
    assert config["field_retention"] == "none"
    assert config["extended_image"]["linear_half_steps"] == [-0.5, 0, 0, 0, 0.5, 0]
    assert config["extended_image"]["angles_deg"] == [-30, 0, 30]
    assert config["extended_image"]["angle_reduction"] == "mean"
    assert [i["IC"] for i in config["images"]] == [
        f"mode:{pair.lower()}:energy:complement"
    ]
    assert im.ImageSpec(pair.lower()).condition == product
    assert im.ImageSpec.from_value({"IC": pair}).to_fs("label") == {
        "name": "label",
        "IC": product,
    }


@pytest.mark.parametrize(
    "condition",
    [
        "mode:ps",
        "mode:tt:energy:complement",
        "mode:ps:energy:unknown",
        "mode:pp:unknown:complement",
    ],
)
def test_invalid_mode_condition(condition):
    with pytest.raises(ValueError):
        im.ImageSpec(condition)


def test_modal_rejections(simulation):
    with pytest.raises(ValueError, match="Potentials"):
        im.ImageSpec("mode:ss:potential:complement")
    with pytest.raises(ValueError, match="stress"):
        im.ImageSpec("mode:sp:stress:complement")
    with pytest.raises(ValueError):
        migration(template(simulation, False), images={"pp": "PP"})
    simulation.physics = "coupled"
    with pytest.raises(ValueError):
        migration(template(simulation, True), images={"ps": "PS"})
    with pytest.raises(ValueError, match="positive real"):
        migration(
            fs.FrequencyDomainJob("template", simulation, [4 - 0.1j]),
            images={"ps": "PS"},
            shifts=im.HalfShifts(x=[0]),
        )
    with pytest.raises(ValueError, match="distinct angles"):
        migration(
            template(simulation, False),
            images={"ps": "PS"},
            shifts=im.HalfShifts(x=[0, 25]),
            angles=[30, 30],
        )


def test_converted_angle_coordinates(simulation, tmp_path, monkeypatch):
    simulation.physics = "elastic"
    job = migration(
        template(simulation, False),
        images={"PS": "PS"},
        shifts=im.HalfShifts(x=[-25, 0, 25]),
        angles=[-30, 0, 30],
    )
    path = tmp_path / "angles.h5"
    with h5py.File(path, "w") as h:
        h["extended/definition"] = json.dumps(
            {
                **json.loads(definition(job)),
                "angles_deg": [-30, 0, 30],
                "angle_reduction": "sum",
            }
        )
        h["extended/values"] = np.ones((3, 6))
        h["extended/layout"] = [3, 2, 1, 3, -1, 0, 0, 0, 1, 0, 1, 1, 1]
        h["extended/half_times"] = [0.0]
        h["extended/frequency"] = [5.0]
        h["extended/laplace"] = [0.0]
        h["extended/weights"] = [1.0]
        h["angle/degrees"] = [-30, 0, 30]
        h["angle/reduction"] = np.bytes_("sum")
        h["angle/values"] = np.ones((3, 6))
        h["angle/fold"] = np.ones((3, 6), dtype=int)
        h["angle/mode_speeds"] = np.tile([3000.0, 1500.0], (6, 1))
        h["extended/modal_gauge"] = 1.0e-10
        h["angle/fold"][0, 0] = 0
        h["angle/values"][0, 0] = np.nan
    item = SimpleNamespace(role="image", path=path, bytes=path.stat().st_size)
    monkeypatch.setattr(
        kernels,
        "load_operation_result",
        lambda *args: SimpleNamespace(successful=True, artifacts=[item]),
    )
    job.images._job = job
    result = job.images.angles("PS")
    assert result.PS.dims == ("angle", "z", "x")
    assert np.isnan(result.horizontal_slowness[0, 0, 0])
    np.testing.assert_allclose(
        result.horizontal_slowness[:, 1, 1], [-1 / 6000, 0, 1 / 6000]
    )
    np.testing.assert_allclose(
        result.reflected_angle[:, 1, 1], [-14.47751219, 0, 14.47751219]
    )
    with pytest.raises(ValueError, match="native angle"):
        im.angle_gather(job.images.open().PS, axis="x", angles=[0])
    with h5py.File(path, "r+") as h:
        h["angle/fold"][0, 0] = 1
    with pytest.raises(ValueError, match="support"):
        job.images.angles()


@pytest.mark.parametrize("pair", ["PP", "PS", "SP", "SS"])
@pytest.mark.parametrize(
    "label,native",
    [
        ("energy", "energy"),
        ("velocity", "dot"),
        ("kinetic", "velocity"),
        ("strain_energy", "strain_energy"),
    ],
)
def test_named_elastic_metrics(pair, label, native):
    wire = f"mode:{pair.lower()}:{native}:complement"
    assert im.ImageSpec(f"{label}:{pair}").condition == wire
    assert im.ImageSpec(wire).condition == wire


@pytest.mark.parametrize("order", [3, 7])
def test_elastic_radau_products(simulation, order):
    simulation.physics = "elastic"
    forward = fs.TransientJob(
        "template",
        simulation,
        time=fs.TimeIntegration(
            0.0, 0.04, dt=0.004, f_max=20.0, scheme="radau", order=order
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    images = {
        "shear": "velocity:SS",
        "converted": "energy:PS",
        "alias": "velocity:SS",
        "scalar": ("fwi:elastic", "vs"),
    }
    shifts = im.HalfShifts(x=[0] * fs.ureg.m)
    job = migration(forward, images=images, shifts=shifts)
    opts = job.native_job.simulation_overrides["Solver"]["transient_rtm"]
    assert opts["condition"] == "energy:elastic"
    assert [q["IC"] for q in opts["images"]] == [
        "fwi:elastic",
        "mode:ps:energy:complement",
        "mode:ss:dot:complement",
    ]
    assert opts["images"][0]["property"] == "vs"
    with pytest.raises(ValueError, match="zero space"):
        migration(
            forward, images=images, shifts=im.HalfShifts(x=[-25, 0, 25] * fs.ureg.m)
        )
    with pytest.raises(ValueError, match="complementary"):
        migration(forward, images={"s": "mode:ss:energy:solenoidal"}, shifts=shifts)


@pytest.mark.parametrize("pair", ["PP", "PS", "SP", "SS"])
@pytest.mark.parametrize("prop", ["vp", "vs"])
def test_waveform_split_metric(pair, prop):
    spec = im.ImageSpec.from_value(("fwi:" + pair, prop))
    assert spec.condition == f"mode:{pair.lower()}:fwi_{prop}:complement"
    assert spec.property is None
    with pytest.raises(ValueError):
        im.ImageSpec.from_value(("fwi:" + pair, "rho"))
    with pytest.raises(ValueError):
        im.ImageSpec.from_value(spec.condition.replace("complement", "solenoidal"))


def test_elastic_image_gradient_layout(simulation, monkeypatch, tmp_path):
    simulation.physics = "elastic"
    f = fs.TransientJob(
        "template",
        simulation,
        time=fs.TimeIntegration(
            0.0, 0.04, dt=0.004, f_max=20.0, scheme="radau", order=7
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    options = dict(
        observed="obs.h5",
        images={"v": "velocity:SS", "total": "energy:elastic", "alias": "velocity:SS"},
        shifts=im.HalfShifts(x=[0] * fs.ureg.m),
    )
    w = xr.DataArray(
        np.arange(6).reshape(2, 3),
        dims=("z", "x"),
        coords={"x": ("x", [0.0, 25.0, 50.0], {"units": "m"})},
    )
    job = migration(f, image_weights=w.T, **options)
    opts = job.native_job.simulation_overrides["Solver"]["transient_rtm"]
    assert opts["image_weights"] == list(range(6))
    for weights in (
        w.values.T,
        -w,
        w * 0,
        w.isel(x=slice(None, None, -1)),
        w.where(w > 0),
    ):
        with pytest.raises(ValueError):
            migration(f, image_weights=weights, **options)
    for wrong in (
        {"observed": None},
        {"images": {"v": ("fwi:PS", "vp")}},
        {"midpoints": {"x": 0.0}},
    ):
        with pytest.raises(ValueError):
            migration(f, image_weights=w, **(options | wrong))
    path = tmp_path / "image.h5"
    raw = np.arange(24.0).reshape(2, 6, 2)
    with h5py.File(path, "w") as h:
        h["extended/definition"] = json.dumps(
            {**json.loads(definition(job)), "images": opts["images"]}
        )
        h["extended/values"] = np.ones((2, 6))
        h["extended/layout"] = kernels.image_layout(
            job.coords, opts["extended_image"], 2
        )[0]
        h["extended/half_times"] = [0.0]
        h["extended/log_gradient"] = raw
        h["extended/image_weights"] = w.values.ravel()
        h["extended/objective"] = [4.0, 8.0]

    def load(root, name):
        return SimpleNamespace(
            successful=True,
            artifacts=[
                SimpleNamespace(role="image", path=path, bytes=path.stat().st_size)
            ],
        )

    monkeypatch.setattr(kernels, "load_operation_result", load)
    ds = kernels.open_image(job, None, gradients=True)
    assert ds.gradient.dims == ("image", "property", "z", "x")
    np.testing.assert_array_equal(ds.objective, [8.0, 4.0, 8.0])
    np.testing.assert_array_equal(
        ds.gradient.sel(image="alias", property="vs"), raw[1, :, 1].reshape(2, 3)
    )
    with h5py.File(path, "r+") as h:
        h["extended/image_weights"][1] = 9
    with pytest.raises(ValueError, match="weights"):
        kernels.open_image(job, None, gradients=True)


def test_volume_mode_request(simulation):
    simulation.dimension = 3
    simulation.physics = "elastic"
    grid = fs.CartesianGrid(
        x=np.arange(3) * fs.ureg.m,
        y=np.arange(4) * fs.ureg.m,
        z=np.arange(2) * fs.ureg.m,
    )
    shifts = im.HalfShifts(y=[0] * fs.ureg.m)
    forward = fs.TransientJob(
        "template",
        simulation,
        time=fs.TimeIntegration(
            0.0, 0.04, dt=0.004, f_max=20.0, scheme="radau", order=7
        ),
        source=fs.TimeFunction.ricker(10.0, delay=0.2),
    )
    weights = xr.DataArray(np.arange(24).reshape(2, 4, 3), dims=("z", "y", "x"))
    options = dict(
        grid=grid,
        shifts=shifts,
        observed="observations.h5",
        images={"p": "energy:PS", "s": "velocity:SS"},
    )
    job = im.ExtendedImageJob.from_forward(
        forward, image_weights=weights.transpose("x", "z", "y"), **options
    )
    opts = job.native_job.simulation_overrides["Solver"]["transient_rtm"]
    assert opts["image_weights"] == list(range(24))
    assert opts["extended_image"]["half_steps"] == [0, 0, 0]
    for w in (weights.values[0], weights.values.T):
        with pytest.raises(ValueError):
            im.ExtendedImageJob.from_forward(forward, image_weights=w, **options)

    options["images"] = {"ss": ("fwi:SS", "vs")}
    im.ExtendedImageJob.from_forward(forward, **options)
    frequency = template(simulation, False)
    im.ExtendedImageJob.from_forward(frequency, **options)
    options["images"] = {"s": "mode:ss:energy:solenoidal"}
    with pytest.raises(ValueError, match="complementary"):
        im.ExtendedImageJob.from_forward(frequency, **options)
