"""Physical fields and profiles for use alone or in model presets."""

import numpy as np
import xarray as xr

from frequensolve.units import Q_
from frequensolve.util.arrays import DataArray

from ._assets import Asset

__all__ = ["folded_layers_vp", "marmousi_vp", "puthe2015"]


def puthe2015() -> xr.DataArray:
    """Ocean-corrected conductivity in S/m at the top of each depth interval.

    Püthe et al. (2015), Table 2, https://doi.org/10.1093/gji/ggv407.
    The final sample applies throughout the core from 2890 km down.
    """
    # fmt: off
    depths = [
        0, 10, 60, 110, 160, 210, 260, 310, 360, 410, 460, 520, 560, 610,
        660, 700, 750, 800, 850, 900, 950, *range(1000, 2900, 100), 2890,
    ]
    conductivity = [
        .001814, .001829, .001918, .002085, .002348, .002737, .003304, .004136,
        .005378, .007290, .01034, .01559, .02460, .04158, .07604, .1497, .3248,
        .7490, 1.596, 2.412, 2.344, 1.815, 1.401, 1.232, 1.206, 1.269, 1.388,
        1.542, 1.710, 1.874, 2.019, 2.136, 2.224, 2.284, 2.322, 2.344, 2.356,
        2.360, 2.362, 2.362, 1e5,
    ]
    # fmt: on
    return DataArray(
        Q_(conductivity, "S/m"),
        dims="depth",
        coords={"depth": Q_(depths, "km")},
        name="conductivity",
        attrs={
            "preset": "puthe2015",
            "revision": "1",
            "source": "https://doi.org/10.1093/gji/ggv407",
            "interpolation": "floor",
        },
    )


def folded_layers_vp() -> xr.DataArray:
    """Return the unsmoothed sediment velocity before adding the water layer.

    The section spans 2.4 km by 0.9 km at 5 m spacing. Velocity is in km/s
    with dimensions (z, x) in km and depth increasing downwards. Filter the
    full section before assigning the sediment to avoid smoothing across water.
    """
    x = np.linspace(0.0, 2.4, 481)
    z = np.linspace(0.0, 0.9, 181)
    Z, X = np.meshgrid(z, x, indexing="ij")
    rng = np.random.default_rng(7)
    fold = -0.18 * (Z / 0.9) * np.exp(-(((X - 1.6) / 0.45) ** 2))
    throw = np.zeros_like(Z)
    for x_top, drop in [(0.35, 0.05), (0.75, 0.07), (1.05, 0.04)]:
        throw += drop * (X > x_top + 0.25 * Z + 0.6 * Z**2)
    s = Z - fold - throw
    bed_tops = -0.2 + np.cumsum(rng.uniform(0.025, 0.08, 40))
    bed_contrast = rng.normal(0.0, 0.15, bed_tops.size + 1)
    vp = (
        1.65
        + 1.2 * np.clip(s - 0.1, 0.0, None) / 0.8
        + bed_contrast[np.searchsorted(bed_tops, s)]
    )
    vp[((X - 1.6) / 0.25) ** 2 + ((s - 0.6) / 0.03) ** 2 < 1.0] = 1.8
    basement = Z > 0.80 - 0.025 * X
    vp[basement] = (
        3.4 + 0.2 * np.sign(np.sin(2 * np.pi * (Z - 0.3 * X) / 0.09))[basement]
    )
    return DataArray(
        Q_(np.clip(vp, 1.5, 4.0), "km/s"),
        dims=("z", "x"),
        coords={"z": Q_(z, "km"), "x": Q_(x, "km")},
        name="vp",
        attrs={"preset": "folded_layers_vp", "revision": "1"},
    )


_MARMOUSI = Asset(
    url="https://ahay.org/data/marm/marmvel.hh",
    size=6_913_301,
    sha256="644597dd0789f16b832c61e3f7c35fc64633e54a54ac26419970b6daa92c99b0",
)


def marmousi_vp(*, download: bool = False) -> xr.DataArray:
    """Original IFP Marmousi P velocity in m/s, on a 4 m grid in metres.

    Use ``download=True`` once to retrieve Madagascar's ``marmvel.hh``.
    Later calls verify and reuse the local copy. Returns all 751 depths
    and 2301 horizontal positions, with depth increasing downwards.
    """
    data = _MARMOUSI.read(download=download)
    # This pinned RSF file stores XDR floats with the depth axis varying fastest.
    nx, nz = 2301, 751
    values = np.frombuffer(data, dtype=">f4", offset=len(data) - nx * nz * 4)
    return DataArray(
        Q_(values.reshape(nx, nz).T.astype(np.float32), "m/s"),
        dims=("z", "x"),
        coords={"z": Q_(4.0 * np.arange(nz), "m"), "x": Q_(4.0 * np.arange(nx), "m")},
        name="vp",
        attrs={
            "preset": "marmousi_vp",
            "source": _MARMOUSI.url,
            "revision": _MARMOUSI.sha256,
        },
    )
