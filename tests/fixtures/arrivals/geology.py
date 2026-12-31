from dataclasses import dataclass, replace

import numpy as np
import xarray as xr

import frequensolve as fs
from frequensolve.model.property import Property

from .complex_earth import AcousticSurvey
from .survey import catalog, run


@dataclass(frozen=True)
class Section(AcousticSurvey):
    stations: np.ndarray
    vp: np.ndarray
    input_hash: str = ""
    sigma_m: float = 0

    def earth(self, root, order=3, epw=0.8):
        axes = list("xz" if self.dim == 2 else "xyz")
        coords = {
            a: np.linspace(*bounds, n)
            for a, bounds, n in zip(axes, self.limits, self.vp.shape)
        }
        values = xr.DataArray(self.vp, dims=axes, coords=coords)
        for a in axes:
            values[a].attrs["units"] = "m"
        kwargs = {"y_limits": list(self.limits[1])} if self.dim == 3 else {}
        model = fs.LayeredModel(
            dimension=self.dim, x_limits=list(self.limits[0]), **kwargs
        )
        model.attenuation_model = "none"
        model.add_surface(name="top", depth=self.limits[-1][0])
        model.add_layer(
            name="earth",
            properties=dict(
                Vp=Property(values, units="m/s", interpolation="bezier"), Rho=2150.0
            ),
        )
        model.add_surface(name="bottom", depth=self.limits[-1][1])
        return self.setup(root, model, order, epw)

    def rays(self, sim, solver, threads, policy, name):
        cfg = fs.RayTargets(
            **catalog([list(self.shot)], self.stations),
            phases=[fs.RayPhase("direct")],
            discovery=policy,
            step_variation=0.005 if self.name == "salt" else 0.05,
            tolerance_m={"salt": 1.0, "flank": 0.5, "arid": 0.5, "guide": 0.02}[
                self.name
            ],
            max_time_s=self.end - self.delay,
            max_iterations=16,
        )
        job = fs.RayJob(name, sim, cfg)
        wall = run(job, solver, threads)
        if not job.results_exist():
            raise ValueError(job.result_manifest_file)
        return job, wall


def line(x, z):
    return np.column_stack((x, np.full_like(x, z)))


def guide(dim):
    a = 200.0
    c = 2000.0
    z = np.linspace(-0.88 * a, 0.88 * a, 161)
    profile = c / np.sqrt(1 - (z / a) ** 2)
    limits = (
        ((-200.0, 3700.0),)
        + (((-700.0, 700.0),) if dim == 3 else ())
        + ((z[0], z[-1]),)
    )
    alpha = np.radians(29.0)
    radius = np.arange(1, 6) * np.pi * a * np.cos(alpha)
    if dim == 2:
        stations = line(radius, 0.0)
    else:
        az = np.radians(6.0)
        stations = np.column_stack(
            (radius * np.cos(az), radius * np.sin(az), np.zeros_like(radius))
        )
    vp = np.broadcast_to(profile, (5,) * (dim - 1) + (len(z),)).copy()
    return Section("guide", limits, (0.0,) * dim, 6.0, 0.2, 1.86, stations, vp)


def guide_policy(dim, returns):
    options = dict(
        max_crossings=returns,
        initial_intervals=12,
        max_levels=2,
        max_gap_m=100.0,
        max_arrivals=6,
    )
    if dim == 2:
        return fs.RayDiscovery(min_angle_deg=55.0, max_angle_deg=67.0, **options)
    return fs.RayDiscovery3D(
        launch_axis=1,
        min_angle_deg=-10.0,
        max_angle_deg=10.0,
        min_cross_angle_deg=23.0,
        max_cross_angle_deg=35.0,
        cross_intervals=9,
        **options,
    )


def packets():
    """A 2D graded guide with both early and late packets resolvable in pressure."""
    return replace(
        guide(2),
        frequency=60.0,
        delay=1.75 / 60.0,
        end=1.62,
        stations=line(np.arange(350.0, 2651.0, 10.0), 0.0),
    )
