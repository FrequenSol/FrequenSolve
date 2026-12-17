"""Observed data read in Python at complex frequencies and from trace stores."""

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.imaging import DataVector, DepthProfile, ImagingProblem, TraceStoreRef
from frequensolve.imaging._observed_store import observed_vector_values
from frequensolve.imaging.data import DataSpace, ObservedGroup, _DataSegment
from frequensolve.seismic.traces import TraceDataset
from tests.imaging_fakes import FakeImagingSite, layered_simulation

pytestmark = pytest.mark.unit

DAMPED = [4.0 - 0.2j, 8.0 - 0.2j, 12.0 - 0.2j]


class _Traces(TraceDataset):
    """A TraceDataset whose one-source gathers are ``frequency * (1 + receiver)``."""

    def __init__(self, frequencies):
        self.values = np.asarray(frequencies, dtype=complex)

    def fd(self, group, component, source=1, **kwargs):
        data = self.values[:, None] * (1.0 + np.arange(3))[None, :]
        return xr.DataArray(
            data,
            dims=("frequency", "receiver"),
            coords={
                "frequency": self.values.real,
                "laplace": ("frequency", self.values.imag),
                "receiver": [1, 2, 3],
            },
        )


def _space(frequencies):
    segment = _DataSegment(
        group="line", components=("p",), sources=(1,), receivers=(1, 2, 3)
    )
    return DataSpace(frequencies, [segment])


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0], [1]])
def test_trace_datasets_pack_at_damped_frequencies_in_problem_order(order):
    frequencies = [DAMPED[i] for i in order]
    packed = _space(frequencies).pack(_Traces(DAMPED))

    expected = np.asarray(frequencies)[:, None] * (1.0 + np.arange(3))[None, :]
    np.testing.assert_allclose(packed, expected.reshape(-1))


def test_damped_frequencies_absent_from_the_traces_are_reported():
    with pytest.raises(ValueError, match="no samples at frequencies"):
        _space([4.0 - 0.5j]).pack(_Traces(DAMPED))
    # Real frequencies of undamped data keep the interpolation.
    packed = _space([6.0]).pack(_Traces([4.0, 8.0]))
    np.testing.assert_allclose(packed, 6.0 * (1.0 + np.arange(3)))


def _frequency_store(path, frequencies, values):
    """A convert_traces store of (source, receiver, frequency) samples."""

    data = xr.DataArray(
        values,
        dims=("source", "receiver", "frequency"),
        coords={
            "source": [1, 2],
            "receiver": [1, 2, 3],
            "frequency": np.real(frequencies),
            "laplace": ("frequency", np.imag(frequencies)),
        },
    )
    return fs.convert_traces(data, path, component="p")


def test_frequency_store_reads_by_source_receiver_and_complex_frequency(tmp_path):
    rng = np.random.default_rng(3)
    values = rng.standard_normal((2, 3, 3)) + 1j * rng.standard_normal((2, 3, 3))
    store = _frequency_store(tmp_path / "observed.h5", DAMPED, values)
    segment = _DataSegment(
        group="line", components=("p",), sources=(1, 2), receivers=(1, 2, 3)
    )
    space = DataSpace([DAMPED[2], DAMPED[0]], [segment])

    vector = observed_vector_values(
        space, [ObservedGroup("line", TraceStoreRef(store))]
    )

    expected = values[:, :, [2, 0]].transpose(2, 0, 1)  # (frequency, source, receiver)
    np.testing.assert_allclose(vector, expected.reshape(-1), rtol=1e-6)


def test_time_store_is_transformed_like_sauce(tmp_path):
    dt, t0 = 0.004, 0.0021
    rng = np.random.default_rng(4)
    samples = rng.standard_normal((3, 250))  # (receiver, time)
    store = fs.convert_traces(
        samples,
        tmp_path / "time.h5",
        dt=dt,
        t0=t0,
        source_ids=1,
        component="p",
    )
    space = _space([7.0 - 0.3j, 3.0])

    vector = observed_vector_values(
        space, [ObservedGroup("line", TraceStoreRef(store))]
    )

    times = t0 + dt * np.arange(250)
    kernel = np.exp(-2j * np.pi * np.outer([7.0 - 0.3j, 3.0], times))
    expected = kernel @ samples.astype(np.float32).astype(float).T
    np.testing.assert_allclose(vector, expected.reshape(-1), rtol=1e-10)


def test_missing_store_traces_follow_the_missing_policy(tmp_path):
    store = fs.convert_traces(
        np.ones((2, 10)), tmp_path / "partial.h5", dt=0.01, source_ids=1, component="p"
    )
    space = _space([5.0])
    with pytest.raises(ValueError, match="lacks 1 of 3 traces"):
        observed_vector_values(space, [ObservedGroup("line", TraceStoreRef(store))])
    vector = observed_vector_values(
        space, [ObservedGroup("line", TraceStoreRef(store, missing="zero"))]
    )
    assert vector[2] == 0 and vector[0] != 0


def test_problem_observed_vector_and_residual_read_a_trace_store(tmp_path):
    fake = FakeImagingSite(seed=7)
    sim = layered_simulation(tmp_path / "project")
    problem = ImagingProblem(
        sim,
        controls=DepthProfile("vp", "sediment", count=5),
        observed=TraceStoreRef(tmp_path / "observed.h5"),
        frequencies=[DAMPED[1], DAMPED[0]],
        site=fake,
        name="fwi",
    )
    space = problem.data_space
    (segment,) = space.segments
    n_src, _, n_rcv = segment.shape
    rng = np.random.default_rng(5)
    values = rng.standard_normal((n_src, n_rcv, 3)) + 0j
    data = xr.DataArray(
        values,
        dims=("source", "receiver", "frequency"),
        coords={
            "source": np.arange(1, n_src + 1),
            "receiver": np.arange(1, n_rcv + 1),
            "frequency": np.real(DAMPED),
            "laplace": ("frequency", np.imag(DAMPED)),
        },
    )
    fs.convert_traces(data, tmp_path / "observed.h5", component=segment.components[0])
    fake.observed = None  # no test hook: read the store like a real site

    observed = problem.observed_vector()

    assert isinstance(observed, DataVector) and observed.space == space
    expected = values[:, :, [1, 0]].transpose(2, 0, 1)
    np.testing.assert_allclose(observed.values, expected.reshape(-1), rtol=1e-6)


def test_observed_data_of_a_forward_job_reads_its_packed_traces(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import h5py

    from frequensolve.imaging import ObservedData

    packed = tmp_path / "traces" / "generations" / "run" / "segment.h5"
    packed.parent.mkdir(parents=True)
    h5py.File(packed, "w").close()
    job = SimpleNamespace(
        trace_path=tmp_path / "traces",
        f_list=list(DAMPED),
        trace_outputs=SimpleNamespace(groups=("line",)),
        trace_manifest=SimpleNamespace(packed_file=packed),
    )
    opened = []

    def open_traces(path):
        opened.append(path)
        traces = _Traces(DAMPED)
        traces.close = lambda: None
        return traces

    monkeypatch.setattr(TraceDataset, "open", staticmethod(open_traces))
    space = _space([DAMPED[2], DAMPED[0]])

    values = observed_vector_values(space, list(ObservedData(job).groups.values()))

    assert opened == [packed]
    expected = np.asarray([DAMPED[2], DAMPED[0]])[:, None] * (1.0 + np.arange(3))
    np.testing.assert_allclose(values, expected.reshape(-1))


@pytest.mark.parametrize("budget", [4096, 32 * 1024**2])
def test_mixed_cache_and_damped_bins_read_each_trace_once(
    tmp_path, monkeypatch, budget
):
    from frequensolve.imaging import _observed_store

    samples = np.random.default_rng(12).normal(size=(3, 128)).astype(np.float32)
    dt, t0 = 0.004, -0.003
    store = fs.convert_traces(
        samples,
        tmp_path / "time.h5",
        dt=dt,
        t0=t0,
        component="p",
        source_ids=1,
        receiver_ids=[3, 1, 2],
        frequencies=[7.0],
    )
    frequencies = np.asarray([8.0 - 0.1j, 7.0, 2.0, 4.0 - 0.4j, 2.0])
    with h5py.File(store, "r+") as h5:
        # A distinct value proves the stored frequency wins over a recomputed sum.
        h5["data/frequency/value"][:, 0, :] = [31.0, -4.0]
    original = h5py.Dataset.__getitem__
    reads = []

    def counted(dataset, key):
        data = original(dataset, key)
        if dataset.name == "/data/time/value":
            reads.append(data.nbytes)
        return data

    monkeypatch.setattr(_observed_store, "_TRANSFORM_BYTES", budget)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", counted)
    actual = observed_vector_values(
        _space(frequencies), [ObservedGroup("line", TraceStoreRef(store))]
    )
    expected = (
        np.exp(-2j * np.pi * frequencies[:, None] * (t0 + np.arange(128) * dt))
        @ samples[[1, 2, 0]].T
    )
    expected[1] = 31 - 4j
    np.testing.assert_allclose(actual, expected.ravel(), rtol=1e-12, atol=1e-11)
    assert sum(reads) == samples.nbytes
    assert len(reads) == (3 if budget == 4096 else 1)


@pytest.mark.parametrize("offset", [0.0, 1e-8])
def test_observed_unstored_bins_keep_phase_at_nonzero_origin(tmp_path, offset):
    samples = np.random.default_rng(6).normal(size=(3, 256)).astype(np.float32)
    dt, t0 = 1 / 256, -0.123
    store = fs.convert_traces(
        samples,
        tmp_path / "samples.h5",
        dt=dt,
        t0=t0,
        component="p",
        source_ids=1,
        receiver_ids=[1, 2, 3],
    )
    frequencies = np.array([7.0 + offset, 3.0, 9.0, 4.0])
    actual = observed_vector_values(
        _space(frequencies), [ObservedGroup("line", TraceStoreRef(store))]
    )
    phase = np.exp(-2j * np.pi * frequencies[:, None] * (t0 + np.arange(256) * dt))
    np.testing.assert_allclose(
        actual, (phase @ samples.T).ravel(), rtol=1e-12, atol=1e-11
    )


def test_named_channels_take_precedence_without_renumbering_inactive_rows(tmp_path):
    values = np.array([[1, 2], [10j, 20j]])
    samples = xr.DataArray(
        values[..., None],
        dims=("component", "receiver", "frequency"),
        coords={"frequency": [4.0], "component": ["vz", "vx"]},
    )
    path = fs.convert_traces(samples, tmp_path / "velocity.h5")
    segment = _DataSegment(
        group="line", components=("vz", "vx"), sources=(1,), receivers=(1, 2)
    )
    space = DataSpace([4.0], [segment])
    group = ObservedGroup("line", TraceStoreRef(path, missing="zero"))
    with h5py.File(path, "r+") as h5:
        h5["survey/traces/active"][1] = 0
    with pytest.warns(UserWarning, match="conflicting numeric IDs") as caught:
        vector = observed_vector_values(space, [group])
    assert len(caught) == 1
    np.testing.assert_allclose(vector, [1, 0, 10j, 20j])
    with h5py.File(path, "r+") as h5:
        del h5["survey/components"]
        del h5["survey/traces/active"]
    np.testing.assert_allclose(observed_vector_values(space, [group]), [10j, 20j, 1, 2])


@pytest.mark.parametrize("damping", [0.0, 0.2])
def test_compensated_tomography_matches_signed_time_sum(tmp_path, damping):
    from frequensolve.imaging._observed_store import read_store_segment

    # Real, compact signals with guard samples. The odd DFT has no Nyquist bin.
    n = 127
    dt = 0.01
    t = np.arange(n) * dt
    rng = np.random.default_rng(22)
    data = np.zeros((3, n), dtype=np.float32)
    data[:, 20:90] = rng.normal(size=(3, 70))
    a = np.zeros(n)
    b = np.zeros(n)
    a[7:28], b[15:45] = rng.normal(size=21), rng.normal(size=30)
    path = fs.convert_traces(
        data[:, 2:], tmp_path / "data.h5", source_ids=1, component="p", dt=dt, t0=2 * dt
    )
    f = np.arange(n // 2 + 1) / (n * dt) - 1j * damping
    space = _space(f)
    measured = read_store_segment(
        TraceStoreRef(path), space, space.segments[0], reciprocal=True
    ).reshape(len(f), 3)
    kernel = np.exp(-2j * np.pi * f[:, None] * t)
    reflected = np.convolve(a, b)[:n]
    pair = ((kernel @ a) * (kernel @ b))[:, None] * measured.conj()
    weights = np.full(len(f), 2.0 / n)
    weights[0] *= 0.5
    for offset in (-11, 0, 15):
        tau = offset * dt / 2
        stack = weights @ (pair * np.exp(-4j * np.pi * f[:, None] * tau)).real
        reference = np.roll(data, -offset, axis=1) @ reflected
        np.testing.assert_allclose(stack, reference, rtol=1e-11, atol=1e-11)


def test_damped_tomography_requires_time_samples(tmp_path):
    from frequensolve.imaging._observed_store import read_store_segment

    path = _frequency_store(
        tmp_path / "observed.h5", DAMPED, np.ones((2, 3, 3), complex)
    )
    space = _space(DAMPED)
    with pytest.raises(ValueError, match="original time samples"):
        read_store_segment(
            TraceStoreRef(path), space, space.segments[0], reciprocal=True
        )


@pytest.mark.parametrize("kind", ["fft", "off_bin", "mixed"])
def test_compensated_blocks_preserve_clock_and_row_order(tmp_path, monkeypatch, kind):
    from frequensolve.imaging import _observed_store as store
    from frequensolve.seismic.trace_conversion import _FrequencyTransform

    nt, dt, t0 = 128, 0.003, 0.213
    signal = np.random.default_rng(91).normal(size=(5, nt))
    f = np.arange(1, 14) / (nt * dt) - 0.1j
    if kind == "off_bin":
        f += 0.03
    if kind == "mixed":
        f[::2] -= 0.021j
    rows = np.array([3, 1, 4])
    monkeypatch.setattr(store, "_TRANSFORM_BYTES", 2 * nt * 32 * 2)
    old_kernels = _FrequencyTransform._kernels

    def bounded(self, frequencies):
        assert kind != "fft"
        assert len(frequencies) <= 2
        return old_kernels(self, frequencies)

    monkeypatch.setattr(_FrequencyTransform, "_kernels", bounded)
    with h5py.File(tmp_path / "data.h5", "w") as h:
        h["data/time/value"] = signal
        h["data/time/dt"] = dt
        h["data/time/t0"] = t0
        result = store._reciprocal_values(h, rows, f)
    times = t0 + dt * np.arange(nt)
    ref = np.exp(-2j * np.pi * f.conj()[:, None] * times) @ signal[rows].T
    np.testing.assert_allclose(result, ref, atol=1e-11, rtol=1e-11)
