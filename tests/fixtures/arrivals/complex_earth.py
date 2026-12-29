from dataclasses import dataclass

import numpy as np
import xarray as xr

import frequensolve as fs
from frequensolve.model.property import Property

from .survey import catalog, run


@dataclass(frozen=True)
class AcousticSurvey:
    name: str
    limits: tuple
    shot: tuple
    frequency: float
    delay: float
    end: float

    @property
    def dim(self):
        return len(self.shot)

    def setup(self, root, model, order, epw):
        project = fs.Project(name=self.name, path=root, load_if_exists=False)
        sim = project.new_simulation(
            name="section", physics="acoustic", dimension=self.dim
        )
        sim += fs.SolverConfig(
            grids=1, solver="mumps", gpu_backend="none", forms_backend="cpu"
        )
        sim += model
        sim += model.hex_mesh_generator(n=[1] * self.dim)
        sim.mesh.set_adapt(
            elems_per_wave=epw,
            order=order,
            f_adapt=2 * self.frequency,
            adapt_sources=0,
            adapt_order=False,
        )
        sim += fs.BoundaryCondition(
            name="outer",
            boundaries=[
                a + "_" + b
                for a in ("xz" if self.dim == 2 else "xyz")
                for b in ("min", "max")
            ],
            conditions=["impedance"],
        )
        acq = fs.Acquisition()
        acq.add_sources(kind="scalar", coords=[list(self.shot)])
        node = fs.ReceiverNode(name="hydrophone")
        node.add_component(name="pressure", field="pressure")
        acq.add_receiver_group("array", node, coords=self.stations.tolist())
        sim += acq
        sim.save()
        return sim


class Survey(AcousticSurvey):
    @property
    def stations(self):
        if self.dim == 2:
            x = np.arange(-900.0, 901.0, 10.0)
            return np.column_stack((x, np.full_like(x, 60.0)))
        return np.array(
            [
                [x, y, 42.0]
                for y in np.arange(-180.0, 181.0, 60.0)
                for x in np.arange(-540.0, 541.0, 30.0)
            ]
        )

    def horizons(self, x, y=0.0):
        if self.dim == 2:
            # Drape above an asymmetric incision with a low terrace to the east.
            seal = (
                227
                + 0.021 * x
                + 27 * np.sin((x + 70) / 284)
                - 18 * np.exp(-(((x + 220) / 170) ** 2))
            )
            base = (
                558
                + 0.034 * x
                + 307 * np.exp(-(((x - 52) / 421) ** 2))
                + 54 * np.exp(-(((x - 675) / 196) ** 2))
                - 15 * np.sin(x / 153)
            )
        else:
            # Plunge, obliquity and a curved hinge line take the rays out of plane.
            u = (x - 0.36 * y) / np.hypot(1, 0.36) - 0.00016 * y * y
            v = (0.36 * x + y) / np.hypot(1, 0.36)
            seal = 136 + 17 * np.sin((x + 0.55 * y) / 176) - 0.022 * y
            base = (
                315
                + 0.062 * v
                + 281 * np.exp(-((u / (300 + 0.05 * v)) ** 2) - (v / 1010) ** 2)
                + 24 * np.exp(-(((x - 490) / 174) ** 2) - ((y + 90) / 290) ** 2)
            )
        return seal, base

    def speed(self, x, z, y=0.0):
        """Compaction trend, slow fill and a faster flank, in metres per second."""
        if self.dim == 2:
            return (
                2170
                + 0.42 * (z - 230)
                - 305
                * np.exp(-(((x + 134 - 0.23 * z) / 224) ** 2) - ((z - 439) / 170) ** 2)
                + 203 * np.exp(-(((x - 405) / 305) ** 2) - ((z - 412) / 217) ** 2)
                + 50 * np.sin((x + 0.5 * z) / 221)
            )
        return (
            2130
            + 0.52 * (z - 130)
            - 230
            * np.exp(
                -(((x + 100) / 213) ** 2)
                - ((y - 80) / 243) ** 2
                - ((z - 293) / 146) ** 2
            )
            + 172
            * np.exp(
                -(((x - 305) / 252) ** 2)
                - ((y + 120) / 298) ** 2
                - ((z - 275) / 187) ** 2
            )
        )

    def field(self):
        axes = "xz" if self.dim == 2 else "xyz"
        spacing = 45 if self.dim == 2 else 65
        coords = {
            a: np.linspace(lo, hi, 1 + int(np.ceil((hi - lo) / spacing)))
            for a, (lo, hi) in zip(axes, self.limits)
        }
        grid = np.meshgrid(*coords.values(), indexing="ij", sparse=True)
        data = self.speed(grid[0], grid[-1], 0 if self.dim == 2 else grid[1])
        values = xr.DataArray(data, dims=list(axes), coords=coords)
        for a in axes:
            values[a].attrs["units"] = "m"
        return Property(values, units="m/s", interpolation="bezier")

    def earth(self, root, order=3, epw=0.8):
        kwargs = {"y_limits": list(self.limits[1])} if self.dim == 3 else {}
        model = fs.LayeredModel(
            dimension=self.dim, x_limits=list(self.limits[0]), **kwargs
        )
        model.attenuation_model = "none"
        model.add_surface(name="top", depth=self.limits[-1][0])
        model.add_layer(name="mud", properties=dict(Vp=1870.0, Rho=1880.0))
        axes = {"x": np.linspace(*self.limits[0], 401 if self.dim == 2 else 151)}
        if self.dim == 3:
            axes["y"] = np.linspace(*self.limits[1], 97)
        seal, base = self.horizons(*np.meshgrid(*axes.values(), indexing="ij"))
        for name, surface, layer, vp, density in (
            ("seal", seal, "sand", self.field(), 2060.0),
            ("target", base, "basement", 3290.0, 2480.0),
        ):
            model.add_surface(name=name, **axes, depth=surface, units="m")
            model.surfaces[-1].depth.extra["interpolation"] = "bezier"
            model.add_layer(name=layer, properties=dict(Vp=vp, Rho=density))
        model.add_surface(name="bottom", depth=self.limits[-1][1])
        return self.setup(root, model, order, epw)

    def rays(self, sim, solver, threads, policy, name, receivers=None):
        seal, base = self.horizons(0.0)
        phase = (
            fs.RayPhase("deep", leg_speeds_m_s=(1870.0, 2200.0, 2200.0, 1870.0))
            .transmit(fs.RayInterface("seal", seal, 1, 2))
            .reflect(fs.RayInterface("target", base, 2, 3))
            .transmit(fs.RayInterface("seal", seal, 2, 1))
        )
        cfg = fs.RayTargets(
            **catalog(
                [list(self.shot)], self.stations if receivers is None else receivers
            ),
            phases=[phase],
            discovery=policy,
            tolerance_m=0.005,
            max_time_s=self.end,
            max_iterations=16,
        )
        job = fs.RayJob(name, sim, cfg)
        wall = run(job, solver, threads)
        if not job.results_exist():
            raise ValueError(job.result_manifest_file)
        return job, wall


CHANNEL = Survey(
    "channel", ((-1730.0, 1730.0), (-1110.0, 1520.0)), (-96.0, 0.0), 28.0, 0.065, 1.18
)
