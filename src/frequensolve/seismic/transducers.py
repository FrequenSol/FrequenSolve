"""Experimental finite-aperture acoustic Huygens sources."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from frequensolve.units import Q_, _angle_in
from frequensolve.util.mixins import ExportContext

if TYPE_CHECKING:
    from pint import Quantity

    from frequensolve.seismic.acquisition import Acquisition

__all__ = ["CircularTransducerArray"]


def _quantity(value: Any, units: str, name: str) -> np.ndarray:
    if not hasattr(value, "to"):
        raise TypeError(f"{name} must carry physical units")
    result = np.asarray(value.to(units).magnitude, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class CircularTransducerArray:
    """Independent inward 2D Huygens apertures on a circular mesh interface.

    ``width`` is the active arc length. ``taper_fraction`` is the fraction of
    each half-aperture occupied by a raised-cosine edge taper. Phase follows a
    plane wave along the inward normal at each element center. The circle must
    coincide with an internal acoustic/acoustic mesh interface; the injection
    remains transparent to returning waves. This experimental provider supports
    frequency-domain DPG only, not Galerkin or physical-time jobs.

    Pressure is a reference incident amplitude, not a piezoelectric calibration.
    A 2D aperture represents an infinitely extended axial strip.
    ``start_angle`` is the first element's center angle, as an angular
    quantity or a bare number in the default angle unit in scope when the
    angles are used: degrees, or a project's inside
    ``with fs.using_unit_defaults(project):``. :meth:`acquisition` places the
    apertures when called, so wrap that call to use a project's angle unit.
    """

    radius: Any
    width: Any
    count: int
    sound_speed: Any
    center: Any = None
    start_angle: Any = Q_(-90.0, "deg")
    pressure: Any = None
    taper_fraction: float = 0.2

    def __post_init__(self) -> None:
        if (
            isinstance(self.count, bool)
            or not isinstance(self.count, Integral)
            or self.count < 1
        ):
            raise ValueError("count must be a positive integer")
        radius = _quantity(self.radius, "m", "radius")
        width = _quantity(self.width, "m", "width")
        speed = _quantity(self.sound_speed, "m/s", "sound_speed")
        if any(v.ndim != 0 or v <= 0 for v in (radius, width, speed)):
            raise ValueError("radius, width, and sound_speed must be positive scalars")
        if width >= np.pi * radius or width > 2 * np.pi * radius / self.count:
            raise ValueError(
                "Aperture width must be below a semicircle and cannot exceed element pitch"
            )
        if not np.isfinite(self._start_angle_deg):
            raise ValueError("start_angle must be finite")
        if not 0 < self.taper_fraction <= 1:
            raise ValueError("taper_fraction must lie in (0, 1]")
        center = Q_([0.0, 0.0], "m") if self.center is None else self.center
        if _quantity(center, "m", "center").shape != (2,):
            raise ValueError("CircularTransducerArray requires a 2D center")
        pressure = Q_(1.0, "Pa") if self.pressure is None else self.pressure
        if _quantity(pressure, "Pa", "pressure").ndim != 0:
            raise ValueError("pressure must be a scalar")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "pressure", pressure)

    @property
    def _start_angle_deg(self) -> float:
        return _angle_in(self.start_angle, "deg", "start_angle")

    @property
    def angles_deg(self) -> np.ndarray:
        """Element-center angles in degrees, measured from the first coordinate axis."""
        return self._start_angle_deg + np.arange(self.count) * 360.0 / self.count

    @property
    def centers(self) -> Quantity:
        """Physical aperture centers on the circular sheet, in metres."""
        angles = np.deg2rad(self.angles_deg)
        normal = np.column_stack((np.cos(angles), np.sin(angles)))
        return self.center.to("m") + self.radius.to("m") * normal

    def to_fs(self, ctx: ExportContext | None = None) -> dict:
        """Serialize the experimental equivalent-source contract in explicit units."""
        return {
            "surface": {
                "kind": "internal_circle",
                "center": {
                    "value": self.center.to("m").magnitude.tolist(),
                    "units": "m",
                },
                "radius": {"value": float(self.radius.to("m").magnitude), "units": "m"},
            },
            "incident_field": {
                "kind": "circular_transducer_array",
                "angles_deg": self.angles_deg.tolist(),
                "width": {"value": float(self.width.to("m").magnitude), "units": "m"},
                "speed_m_s": float(self.sound_speed.to("m/s").magnitude),
                "pressure_pa": float(self.pressure.to("Pa").magnitude),
                "taper_fraction": float(self.taper_fraction),
            },
        }

    def acquisition(self) -> Acquisition:
        """Create one independent RHS per aperture; add receiver groups as usual."""
        from frequensolve.seismic.acquisition import Acquisition

        acquisition = Acquisition(
            max_batch=int(self.count), extra={"equivalent_sources": self.to_fs()}
        )
        # The apertures are placed now: check_units reports a bare start angle
        # on the acquisition, and export checks the angle unit it was read in.
        acquisition._record_bare_inputs(
            [("equivalent_sources.start_angle", "angle", self.start_angle)],
            "call CircularTransducerArray.acquisition()",
        )
        # Zero-strength catalog points provide stable RHS identities, not point loads.
        catalog = self.center + 0.99 * (self.centers - self.center)
        acquisition.add_sources(
            kind="scalar",
            coords=catalog,
            amplitude=0.0,
            names=[f"transducer_{i:02d}" for i in range(1, self.count + 1)],
        )
        return acquisition
