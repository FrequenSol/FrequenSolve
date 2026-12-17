"""Receiver offsets and phase-velocity transforms use physical receiver positions."""

import json

import h5py
import numpy as np
import pytest
import xarray as xr

import frequensolve as fs
from frequensolve.plotting.analysis import phase_velocity_transform
from frequensolve.seismic.trace_geometry import receiver_axis, receiver_offsets
from frequensolve.seismic.traces import TraceDataset
from frequensolve.simulation.jobs.artifacts import TraceManifest
from frequensolve.units import ureg as u
from frequensolve.util.mixins import ExportContext

X = 100.0 + 5.0 * np.arange(24)
SOURCE_X = 40.0


def _dataset(tmp_path, *, stored_positions):
    acquisition = fs.Acquisition()
    acquisition.add_sources(
        kind="vector",
        coords=[[SOURCE_X, 2.0]] * u.m,
        direction=[0, 1],
        amplitude=1 * u.kN,
    )
    geophone = fs.ReceiverNode(name="geophone")
    geophone.add_component(name="v_z", field="velocity", direction=[0, 1])
    acquisition.add_receiver_group(
        name="line",
        device=geophone,
        coords=np.column_stack([X, np.zeros_like(X)]) * u.m,
    )
    simulation = tmp_path / "simulation.json"
    simulation.write_text(
        json.dumps({"Acquisition": acquisition.to_fs(ExportContext(tmp_path))})
    )
    path = tmp_path / "traces.h5"
    frequency = np.arange(1.0, 9.0)
    with h5py.File(path, "w") as h5:
        strings = h5py.string_dtype()
        h5["frequency"] = frequency
        h5["laplace"] = np.zeros(frequency.size)
        h5["survey/packed_layout_kind"] = np.asarray(
            ["packed_frequency_trace_v1"], dtype=strings
        )
        # A 300 m/s wave travelling away from the source.
        phase = np.exp(-2j * np.pi * frequency[:, None] * (X - SOURCE_X) / 300.0)
        data = np.zeros((frequency.size, 1, 1, X.size, 2), dtype="f4")
        data[:, 0, 0, :, 0], data[:, 0, 0, :, 1] = phase.real, phase.imag
        ds = h5.create_dataset("line", data=data)
        ds.attrs["dims"] = ["shot", "component", "receiver", "frequency"]
        ds.attrs["component"] = ["v_z"]
        ds.attrs["shot"] = [1]
        if stored_positions:
            base = "survey/receiver_groups/line/receivers"
            h5[f"{base}/receiver_id"] = np.arange(1, X.size + 1)
            h5[f"{base}/coordinates"] = np.vstack([X, np.zeros_like(X)])
            h5[f"{base}/coordinates"].attrs["coord"] = np.asarray(
                ["x", "z"], dtype=strings
            )
            h5[f"{base}/coordinates"].attrs["units"] = np.asarray(["m"], dtype=strings)
    opened = TraceDataset.open(path).manifest
    manifest = TraceManifest(
        files=[path],
        frequencies=opened.frequencies,
        laplace=opened.laplace,
        groups=["line"],
        simulation=simulation,
        result_path=tmp_path,
        output_path=tmp_path,
        project_path=tmp_path,
        pack=opened.pack,
    )
    return TraceDataset.from_manifest(manifest)


@pytest.mark.parametrize("stored_positions", [True, False])
def test_offsets_are_metres_from_the_source(tmp_path, stored_positions):
    gather = _dataset(tmp_path, stored_positions=stored_positions).fd(
        "line", "v_z", source=1
    )
    offsets, axis = receiver_offsets(gather, units="m")
    np.testing.assert_allclose(offsets, X - SOURCE_X)
    assert axis.units == "m"
    kilometres, _ = receiver_offsets(gather, units="km")
    np.testing.assert_allclose(kilometres, (X - SOURCE_X) / 1000.0)
    assert receiver_axis(gather, units="m").label == "X [m]"

    transform = phase_velocity_transform(gather, c_min=100.0, c_max=600.0, units="m")
    ridge = transform.phase_velocity.values[transform.values.argmax(axis=1)]
    np.testing.assert_allclose(ridge[2:], 300.0, rtol=0.05)
    assert transform.phase_velocity.attrs["units"] == "m/s"


def test_offsets_without_positions_raise_instead_of_counting_receivers():
    gather = xr.DataArray(
        np.ones((3, X.size), dtype=complex),
        dims=("frequency", "receiver"),
        coords={"frequency": [1.0, 2.0, 3.0], "receiver": np.arange(1, X.size + 1)},
    )
    with pytest.raises(ValueError, match="only receiver numbers"):
        receiver_offsets(gather, units="m")
    with pytest.raises(ValueError, match="receiver positions"):
        phase_velocity_transform(gather)
    # Plots still fall back to receiver numbers.
    assert receiver_axis(gather).label == "Receiver"
    # Positions assigned by hand are enough.
    placed = gather.assign_coords(x=("receiver", X, {"units": "m"}))
    np.testing.assert_allclose(receiver_offsets(placed, units="m")[0], X - X[0])


@pytest.mark.parametrize("x_unit, f_unit", [("km", "Hz"), ("m", "kHz")])
def test_dispersion_compares_physical_spans_and_uses_hz(tmp_path, x_unit, f_unit):
    with _dataset(tmp_path, stored_positions=True) as traces:
        gather = traces.fd("line", "v_z", source=1).load()
    frequency = (gather.frequency.values * u.Hz).to(f_unit).magnitude
    gather = gather.assign_coords(
        x=("receiver", (X * u.m).to(x_unit).magnitude, {"units": x_unit}),
        z=("receiver", np.arange(len(X)) * 0.5, {"units": "m"}),
        frequency=("frequency", frequency, {"units": f_unit}),
    )
    offsets, _ = receiver_offsets(gather, units="m")
    np.testing.assert_allclose(offsets, X - SOURCE_X)
    image = phase_velocity_transform(gather, c_min=10.0, c_max=600.0, units="m")
    np.testing.assert_allclose(
        image.phase_velocity.values[image.values.argmax(axis=1)], 300, rtol=0.01
    )
    xr.testing.assert_identical(
        image.frequency, gather.frequency.reset_coords(drop=True)
    )


def test_stored_receiver_axes_keep_individual_units(tmp_path):
    with _dataset(tmp_path, stored_positions=True) as dataset:
        manifest = dataset.manifest
    with h5py.File(tmp_path / "traces.h5", "r+") as h:
        coords = h["survey/receiver_groups/line/receivers/coordinates"]
        coords[0] = X / 1000.0
        coords[1] = np.arange(X.size) * 0.5
        coords.attrs["units"] = np.asarray(["km", "m"], dtype=h5py.string_dtype())
    with TraceDataset.from_manifest(manifest) as traces:
        gather = traces.fd("line", "v_z", source=1)
        assert gather.x.attrs["units"] == "km"
        assert gather.z.attrs["units"] == "m"
        np.testing.assert_allclose(receiver_offsets(gather, units="m")[0], X - SOURCE_X)
