"""Spatial supports preserve one source identity and serialize physical parameters."""

import math

import pytest

from frequensolve.seismic.sources import GaussianSupport, PointSource, SourceGeometry
from frequensolve.units import ureg


def test_round_trip_and_single_source():
    source = PointSource(
        "shot",
        coordinates=[0, 0] * ureg.m,
        kind="vector",
        direction=[0, 1],
        amplitude=1e6 * ureg.N,
        domain=2,
        support=GaussianSupport(2 * ureg.m),
    )
    payload = source.to_fs()
    assert PointSource.from_fs(payload).to_fs() == payload
    assert payload["support"]["sigma"] == {"value": 2, "units": "m"}
    geometry = SourceGeometry.inline(kind="vector", sources=[source], domain=2)
    data = geometry.to_fs()
    assert len(data["sources"]) == 1
    assert data["domain"] == 2
    assert data["sources"][0]["name"] == "shot"
    assert "domain" not in data["sources"][0]


def test_surface_and_width_units():
    support = GaussianSupport(200 * ureg.cm, surface="seabed")
    assert support.to_fs()["surface"] == "seabed"
    assert GaussianSupport.from_fs(support.to_fs()).to_fs() == support.to_fs()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma": 2},
        {"sigma": 0 * ureg.m},
        {"sigma": -1 * ureg.m},
        {"sigma": math.nan * ureg.m},
        {"sigma": [1, 2] * ureg.m},
        {"sigma": 1 * ureg.s},
        {"sigma": 1 * ureg.m, "cutoff": 4},
        {"sigma": 1 * ureg.m, "cutoff": math.inf},
        {"sigma": 1 * ureg.m, "boundary": "drop"},
        {"sigma": 1 * ureg.m, "surface": ""},
        {"sigma": 1 * ureg.m, "surface": "top", "boundary": "reject"},
        {"sigma": 1 * ureg.m, "tolerance": 1e-8},
    ],
)
def test_reject_invalid_support(kwargs):
    with pytest.raises((ValueError, TypeError)):
        GaussianSupport(**kwargs)


def test_dirac_unchanged_and_ambiguous_support_rejected():
    source = PointSource([0, 0] * ureg.m, kind="vector")
    assert "support" not in source.to_fs()
    source.support = GaussianSupport(2 * ureg.m)
    source.extra["footprint"] = {"surface": "seabed"}
    with pytest.raises(ValueError, match="support or footprint"):
        source.to_fs()


def test_bulk_convenience_preserves_source_names_and_defaults():
    geometry = SourceGeometry.points(
        kind="vector",
        coords=[[0, 0], [1, 1]],
        units="m",
        names=["a", "b"],
        direction=[0, 1],
        amplitude=1e6 * ureg.N,
        support=GaussianSupport(2 * ureg.m),
    )
    data = geometry.to_fs()
    assert [p["name"] for p in data["sources"]] == ["a", "b"]
    assert all(p["support"]["sigma"]["value"] == 2 for p in data["sources"])
    assert data["defaults"]["amplitude"]["value"] == 1e6


def test_add_sources_applies_support_only_to_new_points():
    import frequensolve as fs

    acquisition = fs.Acquisition()
    force = dict(kind="force", units="km", direction=[0, 1], amplitude=1e6 * ureg.N)
    acquisition.add_sources(**force, coords=[[0, 0]])
    support = fs.GaussianSupport(sigma=2 * ureg.km)
    names = acquisition.add_sources(**force, coords=[[1, 0], [2, 0]], support=support)
    points = acquisition.source_geometry.to_fs()["sources"]
    assert names == ["source_000002", "source_000003"]
    assert "support" not in points[0]
    assert [p["support"] for p in points[1:]] == [support.to_fs()] * 2


def test_transient_auto_bandwidth_and_dirac_optout(tmp_path):
    import frequensolve as fs

    project = fs.Project(name="auto", path=tmp_path / "auto")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=40)
    sim.acquisition.set_sources(
        fs.SourceGeometry.points(
            kind="vector", coords=[[0, 0]], units="m", direction=[0, 1]
        )
    )
    original_sources = sim.acquisition.sources.to_fs()
    source = fs.TimeFunction.ricker(15, delay=0.2)
    job = fs.TransientJob(
        "auto", sim, time=fs.TimeIntegration(0, 2, 0.004), source=source
    )
    assert job._time_payload()["point_source"] == dict(
        type="gaussian", f_max=45, amplitude_ratio=0.98
    )
    job.time = fs.TimeIntegration(0, 2, 0.004, f_max=60)
    assert job._time_payload()["point_source"]["f_max"] == 60
    job.point_source = "dirac"
    assert job._time_payload()["point_source"] == {"type": "dirac"}
    assert sim.acquisition.sources.to_fs() == original_sources


def test_sampled_auto_bandwidth_preserves_samples(tmp_path):
    import numpy as np

    import frequensolve as fs

    project = fs.Project(name="sampled", path=tmp_path / "sampled")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.mesh.set_adapt(elems_per_wave=1, f_adapt=10)
    t = np.arange(2001) * 0.001
    samples = np.sin(2 * np.pi * 30 * t) * np.exp(-(((t - 1) / 0.2) ** 2))
    wavelet = fs.SampledWavelet(samples=samples, dt=0.001)
    job = fs.TransientJob(
        "auto",
        sim,
        time=fs.TimeIntegration(0, 2, 0.004),
        source=fs.TimeFunction.sampled(wavelet),
    )
    frequency = job._time_payload()["point_source"]["f_max"]
    assert 30 < frequency < 40
    np.testing.assert_array_equal(job.source.wavelet.samples, samples)


def test_one_sigma_default_preserves_normalized_support_contract():
    support = GaussianSupport(2 * ureg.m)
    assert support.cutoff == 1
    assert support.to_fs()["cutoff"] == 1
    assert support.boundary == "truncate_renormalize"


def test_lightweight_sampling_default_and_explicit_adaptive_tolerance():
    default = GaussianSupport(2 * ureg.m)
    assert default.tolerance is None
    assert "tolerance" not in default.to_fs()
    accurate = GaussianSupport(2 * ureg.m, tolerance=1e-4)
    assert accurate.to_fs()["tolerance"] == 1e-4
    assert GaussianSupport.from_fs(accurate.to_fs()).to_fs() == accurate.to_fs()


@pytest.mark.parametrize("sweep", [False, True], ids=["frequencies", "time_sweep"])
def test_frequency_width_policy_round_trip_and_task_identity(tmp_path, sweep):
    import frequensolve as fs

    project = fs.Project(name="forward", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="elastic", dimension=2)
    sim.acquisition.add_sources(kind="vector", coords=[[0.5, 0.5]])
    sim.save()
    original = sim.acquisition.sources.to_fs()
    job = (
        fs.TimeDomainJob("sweep", sim, f_max=12, df=3)
        if sweep
        else fs.FrequencyDomainJob("harmonic", sim, [5, 12])
    )
    job.save()
    data = job.to_fs()
    assert data["point_source"] == {"type": "gaussian", "amplitude_ratio": 0.99}
    fingerprint = job.task_fingerprint(1)
    restored = fs.BaseJob.load(job.job_file)
    assert type(restored) is type(job)
    assert restored.point_source == "auto"
    assert restored.to_fs() == data
    assert restored.task_fingerprint(1) == fingerprint
    job.gaussian_amplitude_ratio = 0.995
    assert job.task_fingerprint(1) != fingerprint
    assert job.to_fs()["point_source"]["amplitude_ratio"] == 0.995
    assert fs.BaseJob.load(job.save()).to_fs() == job.to_fs()
    job.point_source = "dirac"
    assert "point_source" not in job.to_fs()
    assert job.task_fingerprint(1) != fingerprint
    job.save()
    legacy = fs.BaseJob.load(job.job_file)
    assert legacy.point_source == "dirac"
    assert legacy.to_fs() == job.to_fs()
    assert sim.acquisition.sources.to_fs() == original


@pytest.mark.parametrize(
    ("physics", "dimension", "derivatives", "automatic"),
    [
        ("acoustic", 2, 0, True),
        ("anisotropic_acoustic", 2, 0, True),
        ("elastic", 3, 0, True),
        ("coupled", 2, 0, True),
        ("coupled_aep", 2, 0, True),
        ("poroelastic", 2, 0, True),
        ("acoustic_axisym", 2, 0, False),
        ("elastic", 2.5, 0, False),
        ("em", 3, 0, False),
        ("elastic", 2, 1, False),
    ],
)
def test_frequency_automatic_source_scope(
    tmp_path, physics, dimension, derivatives, automatic
):
    import frequensolve as fs

    project = fs.Project(name="scope", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics=physics, dimension=dimension)
    sim.save()
    job = fs.FrequencyDomainJob("freq", sim, [8], phase_derivatives=derivatives)
    assert ("point_source" in job.to_fs()) is automatic
    sweep = fs.TimeDomainJob("sweep", sim, f_max=8, df=2, phase_derivatives=derivatives)
    assert sweep.to_fs().get("point_source") == job.to_fs().get("point_source")


def test_time_sweep_microseismic_support_is_job_owned(tmp_path):
    import frequensolve as fs

    project = fs.Project(name="global", path=tmp_path / "global")
    earth = fs.EarthModel.prem()
    sim = project.new_simulation("globe", dimension=3, physics=earth.physics)
    sim += earth
    sim += earth.mesh_generator()
    band = 0.0044 * ureg.Hz
    sim.mesh.set_adapt(order=4, epw=1, f_adapt=band)
    for lon, support in [(145, None), (150, GaussianSupport(150 * ureg.km))]:
        sim.acquisition.add_sources(
            kind="tensor",
            coords=earth.cartesian(latitude=[0], longitude=lon, depth=550 * ureg.km),
            mechanism={"type": "microseismic", "iso": {"weight": 1.0}},
            amplitude=1e20 * ureg.N * ureg.m,
            support=support,
        )
    sim.save()
    geometry = sim.acquisition.source_geometry.to_fs()
    assert "support" not in geometry["sources"][0]
    assert geometry["sources"][1]["support"]["sigma"] == {"value": 150, "units": "km"}
    sweep = fs.TimeDomainJob("sweep", sim, f_max=band, df=0.0011 * ureg.Hz)
    assert sweep.to_fs()["point_source"]["type"] == "gaussian"
    transient = fs.TransientJob(
        "pulse",
        sim,
        time=fs.TimeIntegration.explicit(0 * ureg.s, 2280 * ureg.s, f_max=band),
        source=fs.TimeFunction.ricker(0.002 * ureg.Hz),
    )
    assert transient.to_fs()["Time"]["point_source"] == {
        "type": "gaussian",
        "f_max": 0.0044,
        "amplitude_ratio": 0.98,
    }
    assert sim.acquisition.source_geometry.to_fs() == geometry


def test_time_sweep_source_policy_validation_and_exclusions(tmp_path):
    import frequensolve as fs

    project = fs.Project(name="policy", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.save()
    with pytest.raises(ValueError, match="point_source"):
        fs.TimeDomainJob("invalid", sim, f_max=10, df=1, point_source="invalid")
    with pytest.raises(ValueError, match="amplitude_ratio"):
        fs.TimeDomainJob("invalid", sim, f_max=10, df=1, gaussian_amplitude_ratio=1)
    for options in (
        {"reconstruction": "hermite"},
        {"high_frequency_taper": True},
        {"simulation_overrides": {"axisymmetric": True}},
    ):
        sweep = fs.TimeDomainJob("sweep", sim, f_max=10, df=1, **options)
        assert "point_source" not in sweep.to_fs()


def test_frequency_point_source_validation_and_overrides(tmp_path):
    import frequensolve as fs

    project = fs.Project(name="policy", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.save()
    with pytest.raises(ValueError, match="point_source"):
        fs.FrequencyDomainJob("freq", sim, [10], point_source="unknown")
    for ratio in [0, 1, math.nan, -0.5, 1.1]:
        with pytest.raises(ValueError, match="amplitude_ratio"):
            fs.FrequencyDomainJob("freq", sim, [10], gaussian_amplitude_ratio=ratio)
    job = fs.FrequencyDomainJob(
        "freq", sim, [8], simulation_overrides={"axisymmetric": True}
    )
    assert "point_source" not in job.to_fs()
