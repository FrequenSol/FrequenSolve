"""Geographic relief grids, independent of mesh resolution."""

from __future__ import annotations

from importlib.resources import files
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from frequensolve.units import Q_, is_quantity

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["Topography"]


def _values(value: Any, units: str) -> NDArray[np.float64]:
    if is_quantity(value):
        value = value.to(units).magnitude
    elif isinstance(value, Mapping):
        value = Q_(value["value"], value.get("units") or units).to(units).magnitude
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"Expected finite values in {units}")
    return array


def _axis(value: Any, name: str) -> NDArray[np.float64]:
    axis = _values(value, "degree")
    if axis.ndim != 1 or len(axis) < 2:
        raise ValueError(f"{name} needs at least two samples on a 1D axis")
    if not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0)):
        raise ValueError(f"{name} must be strictly monotone")
    return axis


class Topography:
    """Positive-up elevations on a rectilinear geographic grid.

    Give ``latitude`` and ``longitude`` in degrees and ``elevation`` in
    metres (or specify ``units`` or use Pint). Rows follow latitude, columns
    longitude. Either axis may descend. Across the date line use continuous
    longitudes such as 170 to 190. A callable receives broadcast latitude
    and longitude in degrees and is sampled once, at construction.

    A grid spanning 360 degrees must have matching endpoint columns. Set
    ``periodic=True`` for a global grid without its repeated last column.
    Values outside a regional grid raise an error instead of extrapolating.
    """

    def __init__(
        self,
        *,
        latitude: Any,
        longitude: Any,
        elevation: Any,
        units: str = "m",
        periodic: bool = False,
    ) -> None:
        lat = _axis(latitude, "latitude")
        lon = _axis(longitude, "longitude")
        if np.max(np.abs(lat)) > 90 or np.ptp(lon) > 360:
            raise ValueError(
                "Latitude must lie in [-90, 90] and longitude span at most 360°"
            )
        if callable(elevation):
            elevation = elevation(*np.meshgrid(lat, lon, indexing="ij"))
        z = _values(elevation if is_quantity(elevation) else Q_(elevation, units), "m")
        if z.ndim == 0:
            z = np.full((len(lat), len(lon)), z.item())
        if z.shape != (len(lat), len(lon)):
            raise ValueError("elevation shape must be (latitude, longitude)")
        if lat[0] > lat[-1]:
            lat, z = lat[::-1], z[::-1]
        if lon[0] > lon[-1]:
            lon, z = lon[::-1], z[:, ::-1]
        if np.ptp(lon) == 360:
            if not np.allclose(z[:, 0], z[:, -1], rtol=0, atol=1e-8):
                raise ValueError("Elevations must match at the longitude seam")
        elif periodic:
            lon = np.append(lon, lon[0] + 360)
            z = np.column_stack([z, z[:, 0]])
        for i in (0, -1):
            if abs(lat[i]) == 90 and np.ptp(z[i]) > 1e-8:
                raise ValueError("Each pole needs one elevation for all longitudes")
        self.latitude, self.longitude, self.elevation = lat.copy(), lon.copy(), z.copy()
        for array in (self.latitude, self.longitude, self.elevation):
            array.setflags(write=False)

    @classmethod
    def earth_relief(cls) -> Topography:
        """Load the bundled one-degree GMT grid, including seafloor relief.

        GMT earth_relief_01d_g, SRTM15+ v2.7, Tozer et al. (2019),
        https://doi.org/10.1029/2019EA000658. The unmodified grid from
        https://oceania.generic-mapping-tools.org/server/earth/earth_relief/earth_relief_01d_g.grd
        has a 314.5 km full-width Gaussian filter. No network access is needed.
        """
        import h5py

        resource = files("frequensolve.model").joinpath("earth_relief_01d_g.grd")
        with resource.open("rb") as stream, h5py.File(stream, "r") as grid:
            z = grid["z"]
            result = cls(
                latitude=grid["lat"][:],
                longitude=grid["lon"][:],
                elevation=z[:] * z.attrs["scale_factor"],
            )
        return result

    @classmethod
    def from_dataarray(
        cls, data: xr.DataArray, *, units: str | None = None
    ) -> Topography:
        """Read an elevation DataArray with lat/lon or latitude/longitude dimensions."""
        lat = "latitude" if "latitude" in data.dims else "lat"
        lon = "longitude" if "longitude" in data.dims else "lon"
        if (
            set(data.dims) != {lat, lon}
            or lat not in data.coords
            or lon not in data.coords
        ):
            raise ValueError("Expected latitude and longitude dimensions")
        return cls(
            latitude=data[lat].values,
            longitude=data[lon].values,
            elevation=data.transpose(lat, lon).values,
            units=units or data.attrs.get("units", "m"),
        )

    def __call__(self, *, latitude: Any, longitude: Any) -> Any:
        """Bilinearly interpolate elevation at broadcast points, as a Pint length."""
        from scipy.interpolate import RegularGridInterpolator

        y, x = np.broadcast_arrays(
            _values(latitude, "degree"), _values(longitude, "degree")
        )
        west, east = self.longitude[[0, -1]]
        x = west + (x - west) % 360
        x = np.where(x > west + 360 - 1e-10, west, x)
        south, north = self.latitude[[0, -1]]
        if np.any((x > east + 1e-10) | (y < south - 1e-10) | (y > north + 1e-10)):
            raise ValueError(
                "Topography grid does not cover the requested latitude/longitude"
            )
        grid = RegularGridInterpolator((self.latitude, self.longitude), self.elevation)
        return Q_(grid((y.clip(south, north), x.clip(west, east))), "m")

    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Show shaded elevations in metres on the grid's latitude and longitude axes."""
        from frequensolve.plotting.earth import plot_topography

        return plot_topography(self, ax=ax)
