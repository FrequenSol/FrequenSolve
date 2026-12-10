"""Fourier/Laplace encoding of moving, rotating physical source mechanisms."""

import numpy as np
import pytest

import frequensolve as fs
from frequensolve.util.mixins import ExportContext
from frequensolve.util.store import SimulationStore


def acquisition(**options):
    return fs.Acquisition(
        source_geometry=fs.SourceGeometry(
            kind="pressure_monopole",
            domain=2,
            sources=[
                fs.PointSource(
                    name="emitter",
                    coordinates=[0.4, 0.5],
                    direction=[1],
                    amplitude={"value": 3, "units": "m^3/s^2"},
                    **options,
                )
            ],
        )
    )


def test_stationary_transform_and_laplace_sign():
    frequencies = np.array([0, 0.7 - 0.4j, 2 - 0.3j])
    motion = fs.SourceMotion([0.2, 0.9], [[400, 500], [400, 500]])
    original = acquisition()
    result = motion.frequency_acquisition(
        original, source=fs.TimeFunction.constant(), frequencies=frequencies, dt=0.002
    )
    s = 2j * np.pi * frequencies[1:]
    expected = np.r_[0.7, (np.exp(-s * 0.2) - np.exp(-s * 0.9)) / s]
    assert result.source_geometry.point_count == 1
    np.testing.assert_allclose(
        result.source_encoding.weights[:, 0, 0], expected, rtol=1e-6
    )
    assert original.source_encoding is None
    point = result.source_geometry.to_fs()["sources"][0]
    assert point["coordinates"] == {"value": [400, 500], "units": "m"}
    assert point["amplitude"] == {"value": 3, "units": "m^3/s^2"}
    assert result.source_geometry.domain == 2
    assert result.source_encoding.field_names() == ["emitter"]


def test_moving_spatial_moment_and_one_rhs():
    motion = fs.SourceMotion([0, 0.4, 1], [[0, 100], [200, 100], [800, 100]])
    frequencies = np.array([0, 1 - 0.2j])
    result = motion.frequency_acquisition(
        acquisition(),
        source=fs.TimeFunction.constant(),
        frequencies=frequencies,
        dt=0.01,
    )
    x = np.array(
        [
            (
                p.coordinates["value"]
                if isinstance(p.coordinates, dict)
                else p.coordinates.value
            )
            for p in result.source_geometry.sources
        ]
    )
    weights = result.source_encoding.weights[:, 0]
    nodes, values = np.polynomial.legendre.leggauss(48)
    expected = np.zeros((2, 2), complex)
    for a, b, x0, x1 in [
        (0, 0.4, [0, 100], [200, 100]),
        (0.4, 1, [200, 100], [800, 100]),
    ]:
        times = (a + b) / 2 + (b - a) * nodes / 2
        positions = np.array(x0) + ((times - a) / (b - a))[:, None] * (
            np.array(x1) - x0
        )
        expected += (
            np.exp(-2j * np.pi * frequencies[:, None] * times) * values * (b - a) / 2
        ) @ positions
    assert result.source_encoding.field_count == 1
    np.testing.assert_allclose(weights @ x, expected, rtol=1e-6, atol=1e-6)


def test_quadrature_converges_without_phase_or_amplitude_fit():
    motion = fs.SourceMotion([0, 1], [[0, 0], [1, 0]])
    f = 1.3 - 0.2j
    expected = -np.expm1(-2j * np.pi * f) / (2j * np.pi * f)
    errors = []
    for dt in [0.2, 0.1]:
        result = motion.frequency_acquisition(
            acquisition(), source=fs.TimeFunction.constant(), frequencies=[f], dt=dt
        )
        errors.append(abs(result.source_encoding.weights.sum() - expected))
    assert errors[1] < errors[0] / 12


@pytest.mark.parametrize("frequencies", [None, [0]])
def test_sampled_knots_are_integrated_even_with_large_dt(frequencies):
    source = fs.TimeFunction.sampled(fs.SampledWavelet([0, 1, 0], dt=0.1))
    result = fs.SourceMotion([0, 1], [[0, 0], [1, 0]]).frequency_acquisition(
        acquisition(), source=source, frequencies=frequencies, dt=1
    )
    encoding = result.source_encoding
    amplitude = (
        sum(encoding.to_fs()["amplitudes"])
        if frequencies is None
        else encoding.weights.sum()
    )
    np.testing.assert_allclose(amplitude, 4 / 45, rtol=1e-6)
    assert result.source_geometry.point_count == 6


def test_equal_sampling_intervals_do_not_subdivide_on_roundoff():
    source = fs.TimeFunction.sampled(
        fs.SampledWavelet(np.ones(101), dt=0.002), taper=False
    )
    result = fs.SourceMotion([0, 0.2], [[0, 0], [1, 0]]).frequency_acquisition(
        acquisition(), source=source, frequencies=[0], dt=0.002
    )
    assert result.source_geometry.point_count == 300
    np.testing.assert_allclose(result.source_encoding.weights.sum(), 0.2, rtol=1e-6)


def test_three_dimensional_closed_path_combines_positions():
    motion = fs.SourceMotion([0, 1, 2], [[0, 0, 0], [0, 0, 1], [0, 0, 0]])
    result = motion.frequency_acquisition(
        acquisition(), source=fs.TimeFunction.constant(), frequencies=[0], dt=0.5
    )
    positions = np.array(
        [p["coordinates"]["value"] for p in result.source_geometry.to_fs()["sources"]]
    )
    np.testing.assert_allclose(
        result.source_encoding.weights[0, 0] @ positions, [0, 0, 1], atol=1e-7
    )


def test_empty_emission_and_rotating_monopole_are_rejected():
    for directions, source, message in [
        (None, fs.TimeFunction.constant(amplitude=0), "zero throughout"),
        ([[1, 0], [0, 1]], fs.TimeFunction.constant(), "directions"),
    ]:
        with pytest.raises(ValueError, match=message):
            fs.SourceMotion(
                [0, 1], [[0, 0], [1, 0]], directions=directions
            ).frequency_acquisition(
                acquisition(), source=source, frequencies=[0], dt=0.1
            )


def test_encoding_hdf5_roundtrip(tmp_path):
    a = fs.SourceMotion([0, 1], [[0, 0], [1, 0]]).frequency_acquisition(
        acquisition(support=fs.GaussianSupport(sigma=10 * fs.ureg.m)),
        source=fs.TimeFunction.ricker(5, delay=0.4),
        frequencies=[0, 2 - 0.1j],
        dt=0.01,
    )
    ctx = ExportContext(
        store=SimulationStore(tmp_path / "sources.h5"), physics="acoustic", dimension=2
    )
    payload = a.to_fs(ctx)
    assert payload["source_encoding"]["_type"] == "HDF5Dense"
    restored = fs.Acquisition.from_fs(payload)
    assert restored.source_geometry.point_count == a.source_geometry.point_count
    assert restored.source_encoding.field_count == 1
    assert payload["source_geometry"]["sources"][0]["support"]["sigma"] == {
        "value": 10,
        "units": "m",
    }


@pytest.mark.parametrize(
    "frequencies", [[], [-1], [1 + 0.1j], [np.nan], [[1]], [1, 1 - 0.1j]]
)
def test_invalid_frequencies(frequencies):
    with pytest.raises(ValueError, match="Frequencies"):
        fs.SourceMotion([0, 1], [[0, 0], [1, 0]]).frequency_acquisition(
            acquisition(),
            source=fs.TimeFunction.constant(),
            frequencies=frequencies,
            dt=0.1,
        )


@pytest.mark.parametrize("dt", [0, -1, np.nan, np.inf, True, 1e-20])
def test_invalid_quadrature(dt):
    with pytest.raises(ValueError, match="quadrature"):
        fs.SourceMotion([0, 1], [[0, 0], [1, 0]]).frequency_acquisition(
            acquisition(), source=fs.TimeFunction.constant(), frequencies=[1], dt=dt
        )


def test_rejects_double_encoding_and_other_mechanisms():
    motion = fs.SourceMotion([0, 1], [[0, 0], [1, 0]])
    a = acquisition()
    a.source_encoding = fs.SourceEncoding.dense([[1]])
    with pytest.raises(ValueError, match="unencoded"):
        motion.frequency_acquisition(
            a, source=fs.TimeFunction.constant(), frequencies=[1], dt=0.1
        )
    a = acquisition()
    a.source_geometry.kind = "tensor"
    with pytest.raises(ValueError, match="Unsupported acoustic"):
        motion.frequency_acquisition(
            a, source=fs.TimeFunction.constant(), frequencies=[1], dt=0.1
        )


def test_compact_quadrature_matches_explicit_transform():
    motion = fs.SourceMotion([0, 0.5, 1], [[0, 0], [10, 0], [0, 0]], quadrature_dt=0.02)
    signal = fs.TimeFunction.ricker(3, delay=0.4)
    f = np.array([0, 2 - 0.3j, 7 - 0.7j])
    compact = motion.frequency_acquisition(acquisition(), source=signal)
    dense = motion.frequency_acquisition(acquisition(), source=signal, frequencies=f)
    payload = compact.source_encoding.to_fs()
    restored = fs.SourceEncoding.from_fs(payload)
    assert restored.to_fs() == payload
    assert restored.field_count == 1
    ids = np.asarray(payload["source_ids"]) - 1
    expected = np.zeros_like(dense.source_encoding.weights, dtype=complex)
    for k, frequency in enumerate(f):
        values = np.asarray(payload["amplitudes"]) * np.exp(
            -2j * np.pi * frequency * np.asarray(payload["times"])
        )
        np.add.at(expected[k, 0], ids, values)
    np.testing.assert_allclose(
        dense.source_encoding.weights, expected, rtol=1e-6, atol=1e-9
    )
    assert "frequencies" not in payload


@pytest.mark.parametrize(
    "physics,kind",
    [
        *[
            ("acoustic", k)
            for k in [
                "pressure_monopole",
                "scalar",
                "dipole",
                "vector",
                "volume_injection",
                "isotropic_moment",
                "monopole",
            ]
        ],
        *[
            ("elastic", k)
            for k in [
                "vector",
                "scalar",
                "isotropic_moment",
                "monopole",
                "tensor",
                "gradient",
            ]
        ],
        *[
            ("poroelastic", k)
            for k in ["vector", "scalar", "isotropic_moment", "monopole", "tensor"]
        ],
    ],
)
def test_frequency_source_families_preserve_mechanism(physics, kind):
    a = acquisition()
    a.source_geometry.kind = kind
    motion = fs.SourceMotion([0, 1], [[0, 0], [10, 20]], quadrature_dt=0.1)
    result = motion.frequency_acquisition(
        a, source=fs.TimeFunction.constant(), physics=physics
    )
    assert result.source_geometry.kind == kind
    assert result.to_fs()["source_geometry"]["kind"] == kind
    assert result.source_encoding.field_count == 1
    assert (
        result.source_geometry.to_fs()["sources"][0]["amplitude"]
        == a.source_geometry.to_fs()["sources"][0]["amplitude"]
    )


def test_revisited_position_keeps_rotating_tensor_loads():
    a = acquisition()
    a.source_geometry.kind = "tensor"
    a.source_geometry.sources[0].direction = [1, -1, 0]
    motion = fs.SourceMotion(
        [0, 1], [[0, 0], [0, 0]], quadrature_dt=0.5, rotation_angles=[0, 2 * np.pi]
    )
    result = motion.frequency_acquisition(
        a, source=fs.TimeFunction.constant(), physics="elastic"
    )
    assert result.source_geometry.point_count == 4
    matrices = np.asarray(
        [p["rotation"] for p in result.source_geometry.to_fs()["sources"]]
    )
    np.testing.assert_allclose(
        matrices @ np.swapaxes(matrices, -1, -2),
        np.broadcast_to(np.eye(2), matrices.shape),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        motion.rotation_matrices([0.25])[0] @ [1, 0], [0, 1], atol=1e-14
    )


def test_three_dimensional_shortest_arc_rotation():
    motion = fs.SourceMotion(
        [0, 1],
        [[0, 0, 0], [0, 0, 1]],
        rotations=[[1, 0, 0, 0], [-np.sqrt(0.5), 0, 0, -np.sqrt(0.5)]],
    )
    r = motion.rotation_matrices([0.5])[0]
    np.testing.assert_allclose(
        r @ [1, 0, 0], [np.sqrt(0.5), np.sqrt(0.5), 0], atol=1e-14
    )
    np.testing.assert_allclose(np.linalg.det(r), 1)
    assert fs.SourceMotion.from_fs(motion.to_fs()).to_fs() == motion.to_fs()


@pytest.mark.parametrize(
    "options",
    [
        {"quadrature_dt": 0},
        {"quadrature_dt": True},
        {"quadrature_dt": np.inf},
        {"rotation_angles": [0]},
        {"rotations": [[1, 0, 0, 0], [1, 0, 0, 0]]},
        {"rotation_angles": [0, 1], "directions": [[1, 0], [0, 1]]},
    ],
)
def test_invalid_motion_controls(options):
    with pytest.raises(ValueError):
        fs.SourceMotion([0, 1], [[0, 0], [0, 0]], **options)


def test_frequency_job_owns_compilation_roundtrip_and_invalidation(tmp_path):
    project = fs.Project(name="moving", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition = acquisition()
    motion = fs.SourceMotion([0, 1], [[0, 0], [1, 0]], quadrature_dt=0.05)
    job = fs.FrequencyDomainJob(
        "moving",
        sim,
        [1 - 0.2j, 2 - 0.2j],
        source=fs.TimeFunction.ricker(3, delay=0.4),
        source_motion=motion,
    )
    job.save()
    original = job.fingerprint()
    restored = fs.FrequencyDomainJob.load(job.job_file)
    assert restored.fingerprint() == original
    assert sim.acquisition.source_geometry.point_count == 1
    assert sim.acquisition.source_encoding is None
    assert restored.source_motion.to_fs() == motion.to_fs()
    compiled = job._motion_compilation
    job.f_list = [3 - 0.4j, 3 - 0.5j]
    job.save()
    assert job._motion_compilation is compiled  # native phases need no frequency table
    job.source = fs.TimeFunction.ricker(5, delay=0.3)
    job.save()
    assert job._motion_compilation is not compiled
    assert job.fingerprint() != original
    job.source = job.source_motion = None
    job.save()
    assert "source_motion" not in job.to_fs()
    assert "Acquisition" not in job._simulation_overrides_payload()


@pytest.mark.parametrize(
    "change",
    [
        {"source_ids": [0]},
        {"source_ids": [1.5]},
        {"source_ids": [2**31]},
        {"times": [np.nan]},
        {"amplitudes": [np.inf]},
        {"amplitudes": [1, 2]},
        {"frequencies": [1]},
        {"unused": 1},
    ],
)
def test_invalid_time_quadrature_encoding(change):
    values = dict(times=[0.1], amplitudes=[0.5], source_ids=[1])
    values.update(change)
    with pytest.raises(ValueError):
        fs.SourceEncoding(encoding_type="TimeQuadrature", **values)


def test_large_path_job_keeps_portable_geometry(tmp_path):
    project = fs.Project(name="moving", path=tmp_path / "project")
    sim = project.new_simulation(name="wave", physics="acoustic", dimension=2)
    sim.acquisition = acquisition()
    job = fs.FrequencyDomainJob(
        "moving",
        sim,
        [1 - 0.2j],
        source=fs.TimeFunction.constant(),
        source_motion=fs.SourceMotion([0, 1], [[0, 0], [100, 0]], quadrature_dt=0.001),
    )
    job.save()
    payload = job._simulation_overrides_payload()["Acquisition"]
    assert payload["source_geometry"]["_type"] == "Inline"
    assert len(payload["source_geometry"]["sources"]) == 2000
    assert payload["source_encoding"]["_type"] == "TimeQuadrature"
    restored = fs.FrequencyDomainJob.load(job.job_file)
    assert restored.fingerprint() == job.fingerprint()
    job.source = None
    with pytest.raises(ValueError, match="supplied together"):
        job.save()
