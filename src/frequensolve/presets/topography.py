"""Geographic surfaces for Earth models."""

import numpy as np

from frequensolve.model.topography import Topography

__all__ = ["earth_relief", "volcanic_island"]

earth_relief = Topography.earth_relief


def volcanic_island() -> Topography:
    """Synthetic relief of a volcanic island straddling the equatorial date line.

    The grid spans half a degree in each direction. A summit caldera
    sits on an elongated shield cut by radial valleys. Heights are relative
    to the reference sphere, including the surrounding seafloor.
    """
    axis = np.linspace(-0.25, 0.25, 301)
    east, north = np.meshgrid(axis, axis)
    x, y = (east + 0.33 * north) / 0.1, (north - 0.28 * east) / 0.08
    radius = np.hypot(x, y)
    azimuth = np.arctan2(y, x) + 0.32 * radius
    valleys = np.sin(9 * azimuth) + 0.6 * np.cos(15 * azimuth + 1)
    flank = radius * (1 + 0.09 * np.sin(3 * azimuth) + 0.04 * valleys)
    shield = 4100 * np.exp(-0.66 * flank**2)
    cone = 870 * np.exp(-5 * flank**2)
    caldera = 960 * np.exp(-((x - 0.06) ** 2 + y**2) / 0.042)
    return Topography(
        latitude=axis, longitude=180 + axis, elevation=shield + cone - caldera - 1800
    )
