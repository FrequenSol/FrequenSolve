"""Recompute dense Marmousi gathers on Sauce and audit the native Vp basis."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.sparse.linalg import spsolve

# The source checkout keeps the pilot in the preceding tutorial directory.
if not Path(__file__).with_name("marmousi.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_marmousi"))
from marmousi import FC, survey, velocity_update
from survey_site import local_site

import frequensolve as fs
from frequensolve import imaging as im

u = fs.ureg
start = time.time()


def log(*text):
    print(round(time.time() - start, 1), *text, flush=True)


class Run:
    def __init__(self, root, case, site, old, epw=4):
        self.work = root / case
        self.work.mkdir(parents=True, exist_ok=True)
        self.old = old
        project = fs.Project(
            name=case,
            path=self.work,
            units={"length": "km", "velocity": "km/s", "density": "g/cm^3"},
            missing_units="assume",
        )
        kw = dict(procs_per_job=1, timeout=2400)
        store = root / "data.h5"
        if not store.is_file():

            def traces(name, v):
                job = survey(project, name, v, old["sx"])
                log(name)
                site.run(job, check=True, **kw)
                return job.traces.open().read("pressure").load()

            data = traces("plus", old["truth"] + 0.05 * old["perturbation"])
            data.data = (
                data.values
                - traces("minus", old["truth"] - 0.05 * old["perturbation"]).values
            ) / 0.1
            shot = (
                data.isel(source=len(old["sx"]) // 2, component=0)
                .transpose("time", "receiver")
                .values[::4, ::2]
            )
            log(
                "central shot relative difference",
                np.linalg.norm(shot - old["shot"]) / np.linalg.norm(shot),
            )
            fs.convert_traces(data, store, component="p", overwrite=True)
        self.base = im.ImagingProblem.from_forward(
            survey(project, "migration", old["initial"], old["sx"]),
            controls=im.MeshParameters("vp", "layer0", frequency=FC * u.Hz, epw=epw),
            observed=store,
            site=site,
            submit_options=kw,
        )

    def geometry(self):
        mesh = im.PropertyMesh.read(self.work / "vp.h5", material=1)
        b = mesh.basis
        points = spsolve((b.T @ b).tocsc(), b.T @ mesh.points)
        np.testing.assert_allclose(b @ points, mesh.points, atol=1e-6)
        xy = points[:, [0, 2]].clip([0, 0], [8000, 3000])
        cells = mesh.cells.reshape(-1, 5)[:, 1:]
        corners = mesh.points[cells][:, :, [0, 2]]
        area = np.ptp(corners[:, :, 0], axis=1) * np.ptp(corners[:, :, 1], axis=1)
        support = b.T @ np.bincount(
            cells.ravel(), np.repeat(area / 4, 4), minlength=b.shape[0]
        )
        import h5py

        with h5py.File(self.work / "vp.h5") as f:
            mass = f["property_space/lumped_mass"][()].reshape(-1) * 1.0e6
        np.testing.assert_allclose(mass, support, rtol=1.0e-8)
        log("controls, minimum area, total area", len(xy), support.min(), support.sum())
        assert np.all(support > 0)
        np.testing.assert_allclose(support.sum(), 24e6, rtol=1e-7)
        return mesh, points, xy, support

    def picks(self, ids):
        return {
            d: xr.DataArray(
                self.old["cip_" + d][ids], dims="cip", attrs=dict(units="m")
            )
            for d in ("x", "z")
        }

    def run(self):
        old = self.old
        ids = np.array([149, 143, 319])
        hx = np.arange(-300, 301, 5)
        tau = np.arange(-100, 101, 2)
        grid = fs.CartesianGrid(
            x=np.arange(2100, 5751, 5) * u.m, z=np.arange(500, 2751, 25) * u.m
        )
        p = im.ImageDomainProblem(
            self.base,
            grid=grid,
            shifts=im.HalfShifts(x=hx * u.m, time=tau * u.ms),
            midpoints=self.picks(ids),
        )
        a = dict(ids=ids, hx=hx, tau=tau)
        for k in [0, 1]:
            log("Dense gather", k)
            image = p.image(None if k == 0 else old["v1"]).values
            if k == 0:
                mesh, points, xy, support = self.geometry()
                np.testing.assert_allclose(xy, old["points"], atol=1.0e-6)
                g = old["g0"]
                v = old["v1"] - old["v0"]
                a.update(
                    points=xy,
                    support=support,
                    g=g,
                    gradient_grid=velocity_update(mesh, g / support) / 1000,
                    update=velocity_update(mesh, v),
                    cells=mesh.cells.reshape(-1, 5)[:, 1:],
                    nodes=mesh.points[:, [0, 2]],
                    raw=mesh.basis @ g,
                )
                np.testing.assert_allclose(a["update"], old["update1"], atol=1e-7)
            coarse = old["image" + str(k)][ids]
            delta = np.linalg.norm(image[:, ::10, ::10] - coarse) / np.linalg.norm(
                coarse
            )
            log(
                "shared samples relative discrepancy",
                k,
                delta,
                "peak",
                abs(image).max(),
            )
            a["image" + str(k)] = image
            a["common" + str(k)] = delta
            np.savez_compressed(self.work / "dense.npz", **a)
            assert delta < 1.0e-5
        # Interleave exactly the missing columns on either side of the old 50 m sampling.
        x = np.arange(0, 8001, 25)
        z = np.arange(0, 3001, 25)
        full = im.ImageDomainProblem(
            self.base,
            grid=fs.CartesianGrid(x=x * u.m, z=z * u.m),
            shifts=im.HalfShifts(x=[0] * u.m),
            midpoints={"x": x[1::2]},
        )
        for k, name in enumerate(["rtm", "rtm_updated"]):
            log("additional 25 m migration columns", k)
            r = np.empty((len(z), len(x)))
            r[:, ::2] = old[name]
            r[:, 1::2] = full.image(old["v" + str(k)]).values[:, :, 0]
            a[name] = r
            a.update(x=x, z=z)
            np.savez_compressed(self.work / "dense.npz", **a)
        log("Finished dense audit")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("solver", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("work", type=Path)
    opt = p.parse_args()
    with local_site(opt.solver.resolve(), opt.work.resolve()) as site:
        Run(opt.work.resolve(), "dense", site, dict(np.load(opt.old))).run()
