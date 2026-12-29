# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Compare receiver-only OpenMP and MPI Eikonal runs with the scalar solver."""

import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from frequensolve.mesh import BoundaryCondition
from frequensolve.model.layered import LayeredModel
from frequensolve.orchestrator.sites.local import LocalSite
from frequensolve.project import Project
from frequensolve.seismic import Acquisition, ReceiverNode
from frequensolve.simulation.artifact_contract import load_operation_result
from frequensolve.simulation.jobs import EikonalJob, EikonalReceivers, EikonalSources

pytestmark = pytest.mark.integration


def _layered_simulation(path):
    project = Project(
        name="parallel_eikonal",
        path=path,
        load_if_exists=False,
        units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
    )
    simulation = project.new_simulation(name="layered", physics="acoustic", dimension=2)
    model = LayeredModel(dimension=2, x_limits=[0.0, 1.0])
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="layer_1", properties={"vp": 1.5, "rho": 1.0})
    model.add_surface(name="interface", depth=0.25)
    model.add_layer(name="layer_2", properties={"vp": 2.5, "rho": 2.2})
    model.add_surface(name="bottom", depth=0.6)
    simulation += model
    simulation += model.hex_mesh_generator(n=[12, 8])
    simulation += BoundaryCondition(
        conditions=["free"], boundaries=["z_min", "z_max", "x_min", "x_max"]
    )
    simulation.mesh.set_parallel(distribute=True, partitioner="simple")
    simulation.mesh.set_adapt(elems_per_wave=1.0, order=2, f_low=6.0, adapt_order=False)
    simulation.save()
    return simulation


def _points(prefix, coordinates):
    return [
        {"name": f"{prefix}_{index}", "coordinates": point}
        for index, point in enumerate(coordinates)
    ]


@pytest.mark.parametrize(
    "use_acquisition", [False, True], ids=["explicit", "acquisition"]
)
def test_receiver_only_eikonal_matches_serial_on_two_mpi_ranks(
    tmp_path, use_acquisition
):
    solver = os.environ.get("FS_SAUCE_EXECUTABLE")
    if not solver or not Path(solver).is_file() or not shutil.which("mpirun"):
        pytest.skip("Set FS_SAUCE_EXECUTABLE and provide an MPI launcher")

    simulation = _layered_simulation(tmp_path / "project")
    # Place shot/receiver pairs on both sides of the velocity jump and on it.
    shot_coords = [[0.14, 0.12], [0.38, 0.25], [0.82, 0.45], [0.93, 0.16], [0.20, 0.42]]
    receiver_coords = [
        [0.10, 0.45],
        [0.20, 0.10],
        [0.50, 0.25],
        [0.77, 0.16],
        [0.93, 0.54],
    ]
    if use_acquisition:
        acquisition = Acquisition()
        acquisition.add_sources(kind="scalar", coords=shot_coords)
        hydrophone = ReceiverNode(name="hydrophone")
        hydrophone.add_component(name="p", field="pressure")
        acquisition.add_receiver_group("survey", hydrophone, coords=receiver_coords)
        simulation += acquisition
        simulation.save()
        sources = EikonalSources.acquisition()
        receivers = EikonalReceivers.acquisition(["survey"])
    else:
        sources = EikonalSources.explicit(_points("shot", shot_coords))
        receivers = EikonalReceivers.explicit(_points("receiver", receiver_coords))
    results = {}
    variants = (
        ("serial", 1, {}),
        ("threaded", 1, {"batch_size": 4}),
        ("mpi", 2, {"batch_size": 4}),
        ("mpi_input", 2, {"batch_size": 2, "source_order": "input"}),
    )
    with LocalSite(
        solver=solver,
        n_workers=1,
        threads_per_worker=4,
        shutdown_on_completion=False,
        solver_policy="off",
    ) as site:
        for name, ranks, batching in variants:
            controls = {"abs_tolerance": 1.0e-10, "rel_tolerance": 1.0e-9, **batching}
            job = EikonalJob(
                name,
                simulation,
                sources=sources,
                receivers=receivers,
                solver=controls,
                products={"field": False, "characteristics": False},
            )
            assert site.run(job, check=True, procs_per_job=ranks).successful
            operation = load_operation_result(
                job.result_hdf5_file.parent.parent, "eikonal"
            )
            assert operation.successful
            assert operation.metadata["execution"]["mpi_ranks"] == ranks
            # Profiling builds additionally report the halo exchange size.
            halo = operation.metadata.get("misc", {}).get("eikonal_halo_send_columns")
            if ranks == 2 and halo is not None:
                assert halo > 0
            with h5py.File(job.result_hdf5_file, "r") as data:
                results[name] = {
                    key: data[key][()]
                    for key in (
                        "sources/id",
                        "sources/name",
                        "receivers/name",
                        "receiver_times/status",
                        "receiver_times/ambiguous",
                        "receiver_times/travel_time",
                        "diagnostics/reachable_vertices",
                    )
                }

            # Shot 3 and receiver 1 are 720 m apart at the same depth in
            # the faster layer, so the first arrival follows the direct path.
            np.testing.assert_array_equal(results[name]["receiver_times/status"], 0)
            assert results[name]["receiver_times/travel_time"][2, 0] == pytest.approx(
                (0.82 - 0.10) / 2.5
            )

    for name, _, _ in variants[1:]:
        for key, expected in results["serial"].items():
            if key == "receiver_times/travel_time":
                assert np.isfinite(expected).all()
                np.testing.assert_allclose(
                    results[name][key], expected, rtol=2.0e-8, atol=1.0e-9
                )
            else:
                np.testing.assert_array_equal(results[name][key], expected)
