"""Local SDK-to-Sauce propagation; opt in with FS_TEST_TRANSIENT_EXECUTABLE."""

import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest

import frequensolve as fs
from frequensolve.orchestrator.sites.local import LocalSite

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("FS_TEST_TRANSIENT_EXECUTABLE"),
        reason="requires a local Sauce fs2d executable",
    ),
]


def simulation(root, physics):
    acoustic = {"Vp": {"value": 1.5}, "Rho": {"value": 1}}
    elastic = {"Vp": {"value": 2.5}, "Vs": {"value": 1.2}, "Rho": {"value": 2}}
    properties = (
        [acoustic, elastic]
        if physics == "coupled"
        else [elastic if physics == "elastic" else acoustic]
    )

    depths = [0, 0.25, 0.5] if physics == "coupled" else [0, 0.5]
    sim = fs.SeismicSimulation.from_fs(
        {
            "name": physics,
            "physics": physics,
            "dimension": 2,
            "f0": 8,
            "project_path": str(root),
            "Model": {
                "_type": "LayeredModel",
                "name": "layers",
                "dimension": 2,
                "attenuation": {"model": "none"},
                "x_limits": [0, 1],
                "ordering": "top_down",
                "subdomains": [
                    {"mesh_block_id": i + 1, "name": f"layer{i}", "properties": p}
                    for i, p in enumerate(properties)
                ],
                "surfaces": [
                    {"name": f"surface{i}", "interface": True, "depth": {"value": z}}
                    for i, z in enumerate(depths)
                ],
            },
            "Mesh": {
                "generator": {
                    "_type": "LayeredMeshGenerator",
                    "n": [6, 6],
                    "l_bound": [0, 0],
                    "u_bound": [1, 0.5],
                },
                "adapt": {
                    "order": 1,
                    "elems_per_wave": 0.5,
                    "f_adapt": 8,
                    "adapt_sources": 0,
                },
            },
            "BCs": [
                {
                    "name": "fixed",
                    "boundaries": ["x_min", "x_max", "z_min", "z_max"],
                    "conditions": ["fixed"],
                }
            ],
            "Solver": {
                "grids": 1,
                "solver": "mumps",
                "tolerance": 1e-4,
                "max_iter": 200,
            },
            "Discretization": {"method": "Galerkin"},
            "Acquisition": {
                "source_geometry": {
                    "_type": "Inline",
                    "kind": "scalar",
                    "sources": [
                        {"name": "source", "coordinates": [0.487, 0.213]},
                        *(
                            [{"name": "source2", "coordinates": [0.617, 0.223]}]
                            if physics == "acoustic"
                            else []
                        ),
                    ],
                }
            },
        }
    )
    # The fixtures are written in km, km/s and g/cm^3.
    sim.units.defaults.update({"length": "km", "velocity": "km/s", "density": "g/cm^3"})
    return sim


@pytest.mark.parametrize("scheme", ["central_difference", "imex4", None])
def test_independent_outputs_on_resolved_grid(tmp_path, scheme):
    sim = simulation(tmp_path / "project", "acoustic")
    for name, interval in (("fine", 0.02), ("coarse", 0.05)):
        sim.acquisition.add_receiver_group(
            name,
            fs.ReceiverNode(
                components=[fs.ReceiverComponent(name="p", field="pressure")],
                sampling_interval=interval,
            ),
            coords=[[0.45, 0.23]],
        )
    time = (
        fs.TimeIntegration.explicit(0, 0.1435, scheme=scheme, cfl=0.12)
        if scheme is not None
        else fs.TimeIntegration.implicit(0, 0.1435, dt=0.001)
    )
    job = fs.TransientJob(
        "centered",
        sim,
        time=time,
        source=fs.TimeFunction.ricker(20, delay=0.1),
        outputs=[
            fs.VtkOutput(
                name="slices",
                fields=["pressure"],
                schedule=fs.TimeOutput(times=[0.07, 0.12]),
            ),
            fs.WavefieldOutput(
                name="pressure",
                field="pressure",
                schedule=fs.TimeOutput(stride=7),
                grid=fs.CartesianGrid(
                    x0=[0.2, 0.1], x1=[0.8, 0.4], n=[5, 5], dims=["x", "z"], units="km"
                ),
            ),
        ],
    )
    job.save()
    command = [
        os.environ["FS_TEST_TRANSIENT_EXECUTABLE"],
        "-nthreads",
        "1",
        "--job",
        str(job.job_file),
        "--result-dir",
        str(job._result_path),
        "--tmp-directory",
        str(tmp_path / "solver-tmp"),
    ]
    environment = {**os.environ, "OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"}
    for args in (["--init-no-size"], ["--task", "1"]):
        run = subprocess.run(
            command + args,
            env=environment,
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        assert run.returncode == 0, run.stdout + run.stderr
    resolved = job.result_time()
    assert 0 < resolved.dt and resolved.actual_end <= job.time.end
    if scheme is not None:
        assert resolved.scheme == scheme
        assert resolved.dt <= 0.12 * resolved.stability_bound
    else:
        assert resolved.actual_end == pytest.approx(0.143)
    traces = job.traces.open()
    for name, interval in (("fine", 0.02), ("coarse", 0.05)):
        data = traces.read(name)
        np.testing.assert_array_equal(
            data.step, fs.TimeOutput(interval=interval).steps(resolved)
        )
        assert np.isfinite(data).all() and np.max(np.abs(data)) > 0
    assert traces.read("fine").sizes["time"] > traces.read("coarse").sizes["time"]
    np.testing.assert_array_equal(
        job.wavefields.open().read("pressure").step,
        fs.TimeOutput(stride=7).steps(resolved),
    )
    collection = ET.parse(job._result_path / "ParaView" / "slices.pvd")
    vtk_times = [
        float(entry.attrib["timestep"]) for entry in collection.findall(".//DataSet")
    ]
    step_ids = fs.TimeOutput(times=[0.07, 0.12]).steps(resolved)
    np.testing.assert_allclose(vtk_times, resolved.start + step_ids * resolved.dt)


@pytest.mark.parametrize(
    "physics,schedule",
    [
        ("acoustic", fs.TimeOutput(stride=10)),
        ("elastic", fs.TimeOutput(interval=0.025)),
        ("coupled", fs.TimeOutput(times=[-0.1, 0, 0.035])),
    ],
)
def test_local_native_wave_output_and_restart(tmp_path, physics, schedule):
    sim = simulation(tmp_path / "project", physics)
    field = "displacement" if physics == "elastic" else "pressure"
    sim.acquisition.add_receiver_group(
        "receivers",
        fs.ReceiverNode(
            name="sensor",
            components=[
                fs.ReceiverComponent(
                    name="value",
                    field=field,
                    direction=[1, 0] if physics == "elastic" else None,
                )
            ],
        ),
        coords=[[0.4, 0.2], [0.6, 0.2]],
    )
    with pytest.warns(
        DeprecationWarning, match="(?:TransientJob|TimeOutput) scheduling arguments"
    ):
        job = fs.TransientJob(
            "wave",
            sim,
            time=fs.TimeIntegration(-0.2, 0.05, 0.005),
            source=fs.TimeFunction.ricker(8, delay=0.125),
            output_schedule=schedule,
            checkpoint=fs.CheckpointSchedule(stride=20),
        )
    job += fs.WavefieldOutput(
        name="field",
        field=field,
        grid=fs.CartesianGrid(
            x0=[0, 0], x1=[1, 0.5], n=[11, 7], dims=["x", "z"], units="km"
        ),
    )
    for name, format, encoding in [
        ("binary", "vtu", "appended"),
        ("ascii", "vtu", "ascii"),
        ("shared", "xdmf", "hdf5"),
    ]:
        job += fs.VtkOutput(
            name=name,
            fields=[field],
            format=format,
            encoding=encoding,
            sources=[2] if physics == "acoustic" and name == "ascii" else None,
        )
    site = LocalSite(
        solver=os.environ["FS_TEST_TRANSIENT_EXECUTABLE"],
        solver_policy="off",
        n_workers=1,
        threads_per_worker=1,
        shutdown_on_completion=True,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    result = site.run(job, check=True)
    assert result.successful
    # The job-level schedule also writes the first and final steps.
    steps = np.union1d(schedule.steps(job.time), [0, job.time.steps])
    traces = job.traces.open().read("receivers")
    assert traces.sizes["receiver"] == 2
    np.testing.assert_array_equal(traces.step, steps)
    data = job.wavefields.open()
    np.testing.assert_array_equal(data.steps, steps)
    values = data.read("field")
    assert np.isfinite(values).all() and np.max(np.abs(values)) > 0
    assert_paraview(job, steps, field)
    assert job.is_run_current()
    # Authoritative registration must not also advertise a harmonic shard.
    assert all(
        a.schema != "fs_trace_payload_shard_v1"
        for a in job.operation_result().artifacts
    )
    assert job.plan_tasks()["pending_indices"] == []
    cp = tmp_path / "checkpoint-copy"
    shutil.copytree(job._result_path / "checkpoints", cp)
    restarted = job.with_restart(cp, name="restart")
    result = site.run(restarted, check=True)
    assert result.successful
    resumed = restarted.wavefields.open().read("field")
    assert list(resumed.step.values) == [job.time.steps]
    assert_paraview(restarted, [job.time.steps], field)
    np.testing.assert_allclose(resumed.values[0], values.values[-1], rtol=1e-4, atol=0)
    if physics == "acoustic":
        assert_backend_paraview_validation(job, tmp_path)


def assert_backend_paraview_validation(job, root):
    """Exercise native validation independently of SDK preflight."""
    invalid = [
        (
            {"fields": ["pressure", "nonexistent_field"]},
            "Unsupported transient ParaView field",
        ),
        ({"fields": ["pressure"], "properties": ["Vp"]}, None),
        ({"fields": ["pressure"], "post_process": True}, "do not support post_process"),
        (
            {"items": [{"kind": "field", "field": "pressure", "parts": ["im"]}]},
            "fields are real",
        ),
    ]
    for index, (request, message) in enumerate(invalid):
        payload = json.loads(job.job_file.read_text())
        payload["simulation"]["relative_path"] = str(
            (job.job_file.parent / payload["simulation"]["relative_path"]).resolve()
        )
        payload["Outputs"]["ParaView"] = [{"name": "invalid", **request}]
        config = root / f"invalid_{index}.json"
        config.write_text(json.dumps(payload))
        run = subprocess.run(
            [
                os.environ["FS_TEST_TRANSIENT_EXECUTABLE"],
                "-j",
                str(config),
                "-i",
                "1",
                "-nthreads",
                "1",
                "--result-dir",
                str(root / f"invalid_results_{index}"),
                "--tmp-directory",
                str(root / "native-tmp"),
            ],
            env={**os.environ, "OMPI_MCA_btl": "self"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        if message is not None:
            assert run.returncode != 0
            assert message in run.stdout + run.stderr
        else:
            assert run.returncode == 0, run.stdout + run.stderr
            vtk = pytest.importorskip("vtk")
            reader = vtk.vtkXMLUnstructuredGridReader()
            reader.SetFileName(
                str(root / f"invalid_results_{index}/ParaView/invalid_000000000000.vtu")
            )
            reader.Update()
            assert reader.GetOutput().GetPointData().GetArray("vp") is not None


def assert_paraview(job, steps, field):
    """Read native XML/binary snapshots and verify shared HDF5 geometry."""
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    times = job.time.start + np.asarray(steps) * job.time.dt
    sources = 2 if job.simulation.physics == "acoustic" else 1
    root = job._result_path / "ParaView"
    for name in ("binary", "ascii"):
        entries = ET.parse(root / f"{name}.pvd").findall("./Collection/DataSet")
        np.testing.assert_allclose(
            [float(e.attrib["timestep"]) for e in entries], times, atol=1e-15
        )
        assert len(list(root.glob(f"{name}_*.vtu"))) == len(times)
        nonzero = False
        for entry, time in zip(entries, times):
            reader = vtk.vtkXMLUnstructuredGridReader()
            reader.SetFileName(str(root / entry.attrib["file"]))
            reader.Update()
            grid = reader.GetOutput()
            assert grid.GetNumberOfCells() > 0
            assert grid.GetCellData().GetNumberOfArrays() == 0
            selected = (
                [2] if sources == 2 and name == "ascii" else range(1, sources + 1)
            )
            assert {
                grid.GetPointData().GetArrayName(i)
                for i in range(grid.GetPointData().GetNumberOfArrays())
            } == {f"{field}_{source}" for source in selected}
            np.testing.assert_allclose(
                grid.GetFieldData().GetArray("TimeValue").GetValue(0), time, atol=1e-15
            )
            values = vtk_to_numpy(grid.GetPointData().GetArray(0))
            assert np.isfinite(values).all()
            nonzero |= bool(np.max(np.abs(values)) > 0)
            assert reader.GetOutputInformation(0).Get(
                vtk.vtkStreamingDemandDrivenPipeline.TIME_STEPS()
            )[0] == pytest.approx(time)
        assert nonzero
    collection = ET.parse(root / "shared.xmf")
    includes = collection.findall(".//{http://www.w3.org/2003/XInclude}include")
    assert len(includes) == len(times)
    with h5py.File(root / "shared.h5") as h5:
        assert len(h5) == len(times)
        # Each frame links the same datasets; group names alone do not prove reuse.
        geometry = h5["000000000000/geometry"]
        for index, (entry, time) in enumerate(zip(includes, times)):
            step = h5[f"{index:012d}"]
            assert set(step) == {"geometry", "fields"}
            for dataset in ("Coords", "Objects"):
                assert step[f"geometry/{dataset}"].id == geometry[dataset].id
            assert set(step["fields"]) == {
                f"{field}_{source}" for source in range(1, sources + 1)
            }
            xml = ET.parse(root / entry.attrib["href"])
            assert float(xml.find(".//Time").attrib["Value"]) == pytest.approx(time)
            geometry_refs = xml.findall(".//Geometry/DataItem") + xml.findall(
                ".//Topology/DataItem"
            )
            assert all(
                f"/{index:012d}/geometry/" in item.text for item in geometry_refs
            )
    reader = vtk.vtkXdmfReader()
    reader.SetFileName(str(root / "shared.xmf"))
    reader.UpdateInformation()
    np.testing.assert_allclose(
        reader.GetOutputInformation(0).Get(
            vtk.vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        ),
        times,
        atol=1e-15,
    )
    reader.UpdateTimeStep(times[-1])
    assert reader.GetOutputDataObject(0).GetNumberOfCells() > 0
    artifacts = {a.id: a for a in job.operation_result().artifacts}
    for name in ("binary", "ascii", "shared"):
        assert len(artifacts[f"visualization-series:{name}"].dependencies) == len(times)


def test_native_helmholtz_vtu_uses_current_time(tmp_path):
    """Native velocity/P/S snapshots must be evaluated after the scheduled projection."""
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    sim = simulation(tmp_path / "project", "elastic")
    sim.extra["helmholtz_projection"] = {
        "enabled": True,
        "field": "velocity",
        "parts": ["p", "s"],
    }
    with pytest.warns(
        DeprecationWarning, match="(?:TransientJob|TimeOutput) scheduling arguments"
    ):
        job = fs.TransientJob(
            "helmholtz",
            sim,
            time=fs.TimeIntegration(-0.2, 0.05, 0.005),
            source=fs.TimeFunction.ricker(8, delay=0.125),
            output_schedule=fs.TimeOutput(stride=10),
        )
    fields = ("velocity", "p_velocity", "s_velocity")
    job += fs.VtkOutput(name="decomposition", fields=fields)
    site = LocalSite(
        solver=os.environ["FS_TEST_TRANSIENT_EXECUTABLE"],
        solver_policy="off",
        n_workers=1,
        threads_per_worker=1,
        shutdown_on_completion=True,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    assert site.run(job, check=True).successful
    root = job._result_path / "ParaView"
    entries = ET.parse(root / "decomposition.pvd").findall("./Collection/DataSet")
    with pytest.warns(
        DeprecationWarning, match="(?:TransientJob|TimeOutput) scheduling arguments"
    ):
        assert len(entries) == len(job.output_schedule.steps(job.time))
    energy = np.zeros(3)
    for entry in entries:
        reader = vtk.vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(root / entry.attrib["file"]))
        reader.Update()
        grid = reader.GetOutput()
        assert grid.GetPointData().GetNumberOfArrays() == 3
        values = [
            vtk_to_numpy(grid.GetPointData().GetArray(f"{field}_1")) for field in fields
        ]
        assert all(np.isfinite(value).all() for value in values)
        error = np.linalg.norm(values[0] - values[1] - values[2])
        assert error <= 1e-5 * np.linalg.norm(values[0]) + 1e-30
        energy += np.array([np.linalg.norm(value) for value in values]) ** 2
    assert np.all(energy > 0)
    assert job.is_run_current()


def test_local_angular_tasks_loading_and_restart(tmp_path):
    """One saved simulation drives independent modes, loading, retries and restart."""
    payload = simulation(tmp_path / "project", "acoustic").to_fs()
    payload.update(physics="acoustic_axisym", axisymmetric=True)
    payload["BCs"][0]["boundaries"].remove("x_min")
    payload["BCs"].append(dict(name="axis", boundaries=["x_min"], conditions=["axis"]))
    sim = fs.SeismicSimulation.from_fs(payload)
    with pytest.warns(
        DeprecationWarning, match="(?:TransientJob|TimeOutput) scheduling arguments"
    ):
        job = fs.TransientJob(
            "angular",
            sim,
            n_modes=3,
            time=fs.TimeIntegration(0, 0.6, 0.005),
            source=fs.TimeFunction.ricker(8, delay=0.2),
            output_schedule=fs.TimeOutput(stride=10),
            checkpoint=fs.CheckpointSchedule(stride=60),
        )
    job += fs.WavefieldOutput(
        name="pressure",
        field="pressure",
        grid=fs.CartesianGrid(
            x0=[0.1, 0.1], x1=[0.9, 0.4], n=[5, 3], dims=["r", "z"], units="km"
        ),
    )
    job += fs.VtkOutput(name="frames", fields=["pressure"], format="xdmf")
    site = LocalSite(
        solver=os.environ["FS_TEST_TRANSIENT_EXECUTABLE"],
        solver_policy="off",
        n_workers=2,
        threads_per_worker=1,
        shutdown_on_completion=True,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    result = site.run(job, check=True)
    assert result.successful and job.is_run_current()
    loaded = fs.BaseJob.load(job.job_file)
    assert loaded.n_tasks == 3
    data = loaded.wavefields.open()
    modes = data.read_modes("pressure")
    assert modes.sizes["mode"] == 3 and np.isfinite(modes).all()
    assert not np.allclose(modes.sel(mode=0), modes.sel(mode=1), rtol=1e-3, atol=0)
    expected = fs.reconstruct_azimuthal_pressure(
        {m: modes.sel(mode=m, drop=True) for m in range(3)}, 0.7
    )
    np.testing.assert_allclose(data.read("pressure", delta_theta=0.7), expected)
    for task in (1, 2, 3):
        record = loaded.operation_result(task=task)
        assert record.partition.azimuthal_mode == task - 1
        assert record.partition.frequency is None
        assert any(a.id == "visualization-series:frames" for a in record.artifacts)
        mode = job._result_path / "checkpoints" / "modes" / f"mode_{task-1:06d}"
        assert any(mode.glob("*_manifest_R00000.h5"))
    # Retry one missing commit while retaining the other modes' exact publications.
    retained = [job.task_manifest_file(i).read_bytes() for i in (1, 3)]
    job.task_manifest_file(2).unlink()
    assert job.plan_tasks()["pending_indices"] == [1]
    assert site.run(job, check=True).successful
    assert retained == [job.task_manifest_file(i).read_bytes() for i in (1, 3)]
    cp = tmp_path / "checkpoint-copy"
    shutil.copytree(job._result_path / "checkpoints", cp)
    restarted = job.with_restart(cp, name="resumed_modes")
    assert site.run(restarted, check=True).successful
    resumed = restarted.wavefields.open().read_modes("pressure")
    assert list(resumed.step.values) == [job.time.steps]
    np.testing.assert_allclose(
        resumed.values[:, 0], modes.values[:, -1], rtol=1e-4, atol=0
    )


def test_coupled_pml_fwi_gradient(tmp_path):
    """Coupled Newmark FWI with PML on every side, through the imaging API.

    Runs only on a solver that advertises the catalog entry. The observed
    source is 10 % stronger than the modeled one, so the misfit is nonzero.
    """
    from frequensolve import imaging as im
    from frequensolve.solver import query_local_solver_capabilities

    executable = os.environ["FS_TEST_TRANSIENT_EXECUTABLE"]
    needed = "imaging.transient.fwi.implicit.coupled.pml"
    if not query_local_solver_capabilities(executable).supports(needed):
        pytest.skip(f"the solver does not advertise {needed}")
    sim = simulation(tmp_path / "project", "coupled")
    sim.BCs = fs.BoundaryConditions(
        [
            fs.BoundaryCondition(
                name="pml",
                boundaries=["x_min", "x_max", "z_min", "z_max"],
                conditions=["pml:fixed"],
            )
        ]
    )
    sim.acquisition.add_receiver_group(
        "water",
        fs.ReceiverNode(components=[fs.ReceiverComponent(name="p", field="pressure")]),
        coords=[[0.3, 0.1], [0.7, 0.1]],
    )
    time = fs.TimeIntegration(0, 0.5, dt=0.004, scheme="newmark", pml_frequency=8)
    observed = fs.TransientJob(
        "observed",
        sim,
        time=time,
        source=fs.TimeFunction.ricker(8, delay=0.2, amplitude=1.1),
        point_source="dirac",
    )
    site = LocalSite(
        solver=executable,
        solver_policy="off",
        n_workers=1,
        threads_per_worker=1,
        shutdown_on_completion=True,
        environment={"OMPI_MCA_btl": "self", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    assert site.run(observed, check=True).successful
    problem = im.ImagingProblem(
        sim,
        controls=im.DepthProfile("vp", "layer1", count=3),
        observed=observed,
        source=fs.TimeFunction.ricker(8, delay=0.2),
        site=site,
    )
    assert problem.capabilities()["ok"]
    evaluation = problem.linearize()
    assert evaluation.value > 0
    gradient = evaluation.gradient.values
    assert np.isfinite(gradient).all() and np.abs(gradient).max() > 0
