"""Exercise survey staging and the device checks without a solver installation."""

import json
import runpy
from pathlib import Path

import h5py
import numpy as np
import pytest

demo = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/em_survey.py")
)


@pytest.mark.parametrize("mode", ["mt", "csem"])
@pytest.mark.parametrize("dim", [2, 3])
def test_stage_em_survey(tmp_path, mode, dim, monkeypatch):
    # The 2D experimental Born fixture exercises the internal tensor basis.
    if dim == 2:
        monkeypatch.setenv("FS_INTERNAL_GRID_CONTROLS", "1")
    remote = Path("/remote/survey") / mode / "background"
    root = tmp_path / "local"
    demo["prepare_remote"](
        root,
        remote,
        mode,
        np.zeros(6),
        dimension=dim,
        nx=32,
        ranks=2,
        backend="sycl",
        tolerance=1e-5,
        linearize=dim == 2,
    )
    upload = root / "upload"
    for path in upload.rglob("*.json"):
        document = json.loads(path.read_text())
        assert document["project_path"] == str(remote)
        assert str(tmp_path) not in path.read_text()
    sim = upload / "simulations" / mode
    simulation = json.loads((sim / f"{mode}.json").read_text())
    assert simulation["Mesh"]["generator"]["n"] == ([4, 1] if dim == 2 else [2, 2, 1])
    solver = simulation["Solver"]
    assert solver["mode"] == "fast" and solver["precision"] == "single"
    assert solver["execution"] == "gpu"
    assert solver["forms_precision"] == "fast"
    assert solver["forms_contraction_precision"] == "fp32"
    assert solver["schur_precision"] == "fp32"
    assert solver["iterative_refinement"] is True
    assert (
        not {"patch_precision", "coarse_precision", "solve_precision"} & solver.keys()
    )
    assert solver["gpu_backend"] == "sycl:fp32"
    assert solver["forms_backend"] == "sycl"
    assert solver["coarse_solver"] == "pcg"
    assert solver["tolerance"] == 1e-5
    if dim == 3:
        assert (sim / f"{mode}.h5").is_file()
    else:
        for j in range(6):
            job = upload / "jobs" / mode / f"born{j}" / f"born{j}.json"
            controls = json.loads(job.read_text())["control_sensitivities"]
            assert controls["direction"] == str(remote / f"direction{j}.h5")
            assert controls["gram_derivative"] == "total"
            with h5py.File(upload / f"direction{j}.h5") as direction:
                grid = direction["controls/sigma"][:].reshape((5, 4), order="F")
                assert np.count_nonzero(grid) == 1
                assert grid[1 + j % 3, 1 + j // 3] == 1


@pytest.mark.parametrize("mode", ["mt", "csem"])
def test_survey_tensor_born_is_rejected_by_default(tmp_path, mode, monkeypatch):
    monkeypatch.delenv("FS_INTERNAL_GRID_CONTROLS", raising=False)
    with pytest.raises(ValueError, match="GridParameters are disabled.*sigma"):
        demo["prepare_remote"](
            tmp_path / "local",
            Path("/remote/survey") / mode,
            mode,
            np.zeros(6),
            dimension=2,
            nx=32,
            ranks=2,
            backend="sycl",
            tolerance=1e-5,
            linearize=True,
        )
    assert not list((tmp_path / "local" / "upload").rglob("born*.json"))


def test_residency_checks(tmp_path):
    counters = {
        "solve/resident_calls": {"max": 1, "sum": 2},
        "solve/resident_iterations": {"max": 9, "sum": 18},
        "forms/device": {"sum": 160},
        "forms/elements": {"sum": 160},
        "patches/resident": {"sum": 12},
    }
    task = {
        "status": {"state": "success"},
        "resources": {
            "mpi_ranks": 2,
            "assembly_phases": {
                "ranks": 2,
                "reduced": True,
                "counters": counters,
            },
        },
        "solver": {
            "convergence": {
                "converged": True,
                "solves": [
                    {
                        "converged": True,
                        "iterations": 9,
                        "residual": 4.8e-5,
                        "tolerance": 1.0e-4,
                    }
                ],
            }
        },
    }
    check = demo["verify_residency"]
    check(task, 2)
    with pytest.raises(RuntimeError, match="refinement"):
        check(task, 2, require_refinement=True)
    for key in [
        "forms/host_sampled",
        "patches/cpu",
        "recover/cpu_macros",
        "solve/resident_failures",
    ]:
        counters[key] = {"sum": 1}
        with pytest.raises(RuntimeError, match="fallback"):
            check(task, 2)
        del counters[key]
    counters["solve/resident_failures"] = {"sum": 2}
    task["misc"] = dict(
        refinement_resident_rank0=1,
        refinement_device_peak_bytes_rank0=4096,
        refinement_device_nanoseconds_rank0=6400,
    )
    counters["solve/resident_calls"] = {"max": 2, "sum": 4}
    check(task, 2, require_refinement=True)
    task["solver"]["convergence"]["solves"][0]["residual"] = 2.0e-3
    with pytest.raises(RuntimeError, match="refinement"):
        check(task, 2)
    del counters["solve/resident_failures"]
    task["solver"]["convergence"]["solves"][0]["residual"] = 4.8e-5
    counters["solve/resident_iterations"]["sum"] = 9
    with pytest.raises(RuntimeError, match="Incomplete"):
        check(task, 2)
    counters["solve/resident_iterations"] = {"max": 8, "sum": 16}
    with pytest.raises(RuntimeError, match="device evidence"):
        check(task, 2)
    log = tmp_path / "task.log"
    log.write_text("FS_MG backend: sycl  assembly: sycl  comm: device MPI\n")
    demo["check_log"](log, 2)
    log.write_text("FS_MG backend: sycl  assembly: sycl  comm: host MPI\n")
    with pytest.raises(RuntimeError, match="device MPI"):
        demo["check_log"](log, 2)


def test_paired_csem_grading(tmp_path):
    sizing = []
    for key, model in [("background", np.zeros(6)), ("target", demo["TRUTH"])]:
        sim, job = demo["build"](
            tmp_path / key,
            "csem",
            model,
            nx=16,
            order=2,
            dimension=3,
            backend="mg",
            fixed_grid=True,
        )
        job.save()
        path = tmp_path / key / "simulations/csem/csem.json"
        payload = json.loads(path.read_text())
        assert payload["Solver"]["precision"] == "single"
        assert payload["Solver"]["schur_precision"] == "fp32"
        assert "vadapt" not in payload["Model"]["subdomains"][0]["properties"]
        adapt = payload["Mesh"]["adapt"]
        assert adapt["f_adapt"] == 16 and adapt["elems_per_wave"] == 2
        assert "src_grading" not in adapt and "adapt_sources" not in adapt
        sizing.append(adapt)
    assert sizing[0] == sizing[1]


@pytest.mark.parametrize(
    "changed", ["fine_grid_elements", "fine_grid_dofs", "active_solve_dofs"]
)
def test_csem_grid_mismatch(tmp_path, changed):
    for key in ("background", "target"):
        for i in range(1, 5):
            root = tmp_path / key / f"result{i}/_fs_run/tasks/task_{i:06d}"
            root.mkdir(parents=True)
            record = {
                "misc": {
                    "fine_grid_elements": 200,
                    "fine_grid_dofs": 400,
                    "active_solve_dofs": 10,
                }
            }
            if key == "target" and i == 2:
                record["misc"][changed] -= 1
            (root / "result.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="Different CSEM grids at 4 Hz"):
        demo["check_grids"](tmp_path, True)
    with pytest.warns(UserWarning, match="--fixed-grid"):
        demo["check_grids"](tmp_path, False)
