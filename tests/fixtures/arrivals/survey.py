import subprocess
import time
from pathlib import Path

import numpy as np

from frequensolve.mesh import BoundaryCondition
from frequensolve.model.layered import LayeredModel
from frequensolve.project import Project
from frequensolve.seismic import Acquisition, ReceiverNode
from frequensolve.simulation.jobs import EikonalReceivers, EikonalSources


def points(prefix, xyz):
    return [
        {"name": f"{prefix}_{index:04d}", "coordinates": list(coords)}
        for index, coords in enumerate(xyz)
    ]


def catalog(shots, stations):
    return dict(
        sources=EikonalSources.explicit(points("shot", shots)),
        receivers=EikonalReceivers.explicit(points("station", stations)),
    )


def survey(path, *, dim=2, vp=2000.0, depth=620.0, acquisition=None, frequency=12):
    """Inputs in m, m/s, kg/m³ and Hz."""
    project = Project(name="arrivals", path=Path(path), load_if_exists=False)
    sim = project.new_simulation(name="earth", physics="acoustic", dimension=dim)
    model = LayeredModel(
        dimension=dim,
        x_limits=[0.0, 2400.0],
        **({"y_limits": [0.0, 1600.0]} if dim == 3 else {}),
    )
    model.add_surface(name="top", depth=0.0)
    model.add_layer(name="overburden", properties={"vp": vp, "rho": 1900.0})
    if depth is not None:
        if isinstance(depth, tuple):
            model.add_surface(
                name="horizon",
                x=np.array([0.0, 2400.0]),
                depth=np.asarray(depth),
                units="m",
            )
        else:
            model.add_surface(name="horizon", depth=depth)
        model.add_layer(name="base", properties={"vp": 3200.0, "rho": 2250.0})
    model.add_surface(name="bottom", depth=1300.0)
    sim += model
    sim += model.hex_mesh_generator(n=[1] * dim)
    sim += BoundaryCondition(
        conditions=["free"],
        boundaries=[
            f"{axis}_{edge}"
            for axis in ("xz" if dim == 2 else "xyz")
            for edge in ("min", "max")
        ],
    )
    sim.mesh.set_parallel(distribute=True, partitioner="simple")
    sim.mesh.set_adapt(
        elems_per_wave=1.0,
        order=2,
        f_low=frequency,
        adapt_order=False,
    )
    if acquisition is not None:
        shots, stations = acquisition
        acq = Acquisition()
        acq.add_sources(kind="scalar", coords=np.asarray(shots).tolist())
        pressure = ReceiverNode(name="hydrophone")
        pressure.add_component(name="pressure", field="pressure")
        acq.add_receiver_group("line", pressure, coords=np.asarray(stations).tolist())
        sim += acq
    sim.save()
    return sim


def run(job, solver_dir, threads):
    """Use a single local process, with logs and temporary files inside the test directory."""
    job.save()
    root = Path(job.job_file).parent
    tmp = root / "tmp"
    tmp.mkdir(exist_ok=True)
    solver = Path(solver_dir).resolve() / f"fs{job.simulation.dimension}d"
    args = [str(solver), "-nthreads", str(threads), "-j", str(job.job_file)]
    paths = [
        "--result-dir",
        str(job._result_path),
        "--tmp-directory",
        str(tmp),
        "--fresh",
    ]
    init = (
        "--mesh" if getattr(job, "frequency_independent", False) else "--init-no-size"
    )
    start = time.perf_counter()
    with (root / "solver.log").open("w") as log:
        process = subprocess.run(
            [*args, init, *paths], cwd=root, stdout=log, stderr=subprocess.STDOUT
        )
        if process.returncode == 0:
            process = subprocess.run(
                [*args, "-i", "1", *paths],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    if process.returncode:
        raise RuntimeError((root / "solver.log").read_text()[-2000:])
    return time.perf_counter() - start
