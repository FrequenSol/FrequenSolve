"""Physical trajectories for transient loads and frequency-domain source encoding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from frequensolve.seismic.acquisition import Acquisition
    from frequensolve.simulation.time import TimeFunction

from frequensolve.units import (
    UnitInputs,
    _assumed_inputs,
    _scalar_in_units,
    contract_quantity,
    contract_values,
    default_units,
    is_quantity,
    unit_expression,
    ureg,
)

__all__ = ["Motion", "SourceMotion"]

_MOTION_CONTRACT_UNITS = {
    "times": "s",
    "positions": "m",
    "rotation_angles": "rad",
    "quadrature_dt": "s",
}


def _motion_array(value: Any, units: str) -> NDArray[np.float64]:
    if is_quantity(value):
        value = value.to(units).magnitude
    return np.array(value, dtype=float, copy=True)


class Motion(UnitInputs):
    """Piecewise linear Cartesian path at times in seconds.

    ``directions`` gives normalized, linearly interpolated absolute directions
    for forces/dipoles. Alternatively, ``rotation_angles`` gives unwrapped 2D
    angles, or ``rotations`` gives 3D quaternions in (w,x,y,z) order
    with shortest-arc spherical interpolation. Rotations act on the authored
    vector or moment tensor; tensors transform as R M R.T. Positions interpolate
    linearly. Transient paths cover the integration interval.
    Times, positions and planar angles accept Pint arrays. Bare times are
    seconds. Bare positions and planar angles are read in the simulation's
    default length and angle (metres and degrees unless the project or
    simulation sets others) when the path is used; ``positions`` always
    returns metres and ``rotation_angles`` radians. ``check_units`` reports
    bare times, positions, planar angles and ``quadrature_dt``.

    ``quadrature_dt`` is the maximum Fourier source quadrature interval in
    seconds, required for frequency compilation. Transient jobs ignore it and
    use their integrator's load nodes. Supports one Cartesian source with point
    or explicit volume Gaussian support; available kinds depend on the physics
    and job type.
    """

    def __init__(
        self,
        times: Any,
        positions: Any,
        *,
        directions: Any = None,
        rotation_angles: Any = None,
        rotations: Any = None,
        quadrature_dt: float | None = None,
    ) -> None:
        if isinstance(rotation_angles, Mapping):
            if rotation_angles.get("units"):
                rotation_angles = ureg.Quantity(
                    np.asarray(rotation_angles["value"], dtype=float),
                    rotation_angles["units"],
                )
            else:
                rotation_angles = rotation_angles["value"]
        self._assumed_units = _assumed_inputs(
            ("times", "time", times),
            ("positions", "length", positions),
            ("rotation_angles", "angle", rotation_angles),
            ("quadrature_dt", "time", quadrature_dt),
        )
        t = _motion_array(times, "s")
        if is_quantity(positions):
            if not positions.check("[length]"):
                raise ValueError("SourceMotion positions must be lengths")
            self.position_units: str | None = unit_expression(positions.units)
            x = np.array(positions.magnitude, dtype=float, copy=True)
        else:
            self.position_units = None
            x = np.array(positions, dtype=float, copy=True)
        if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
            raise ValueError("SourceMotion times require at least two finite samples")
        if not np.all(np.diff(t) > 0):
            raise ValueError("SourceMotion times must be strictly increasing")
        if x.shape not in {(len(t), 2), (len(t), 3)} or not np.isfinite(x).all():
            raise ValueError(
                "SourceMotion positions must have shape (times, 2 or 3) and be finite"
            )
        if sum(v is not None for v in (directions, rotation_angles, rotations)) > 1:
            raise ValueError(
                "Use directions, rotation_angles or rotations, not together"
            )
        if quadrature_dt is not None:
            quadrature_dt = _scalar_in_units(quadrature_dt, "s", "quadrature_dt")
            if quadrature_dt <= 0:
                raise ValueError("quadrature_dt must be finite positive seconds")
        angles = None
        self.rotation_angle_units = None
        if rotation_angles is not None:
            if is_quantity(rotation_angles):
                try:
                    ureg.Quantity(1.0, rotation_angles.units).to("rad")
                except Exception as exc:
                    raise ValueError("rotation_angles must be angles") from exc
                self.rotation_angle_units = unit_expression(rotation_angles.units)
                angles = np.array(rotation_angles.magnitude, dtype=float, copy=True)
            else:
                # Bare angles keep their numbers and are read in the default
                # angle unit in scope when the path is used, like positions.
                angles = np.array(rotation_angles, dtype=float, copy=True)
            if (
                x.shape[1] != 2
                or angles.shape != t.shape
                or not np.isfinite(angles).all()
            ):
                raise ValueError("rotation_angles require one finite angle per 2D knot")
            angles.flags.writeable = False
        q = None
        if rotations is not None:
            q = _motion_array(rotations, "dimensionless")
            if x.shape[1] != 3 or q.shape != (len(t), 4) or not np.isfinite(q).all():
                raise ValueError(
                    "rotations require one finite (w,x,y,z) quaternion per 3D knot"
                )
            norms = np.linalg.norm(q, axis=1)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError(
                    "Rotation quaternions must be nonzero and representable"
                )
            q /= norms[:, None]
            for i in range(1, len(q)):
                if np.dot(q[i - 1], q[i]) < 0:
                    q[i] *= -1
            q.flags.writeable = False
        d = None
        if directions is not None:
            d = _motion_array(directions, "dimensionless")
            if d.shape != x.shape or not np.isfinite(d).all():
                raise ValueError(
                    "SourceMotion directions must match positions and be finite"
                )
            norms = np.linalg.norm(d, axis=1)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError(
                    "SourceMotion directions must be nonzero and representable"
                )
            d /= norms[:, None]
            if np.any(np.sum(d[:-1] * d[1:], axis=1) < -1 + 1e-10):
                raise ValueError(
                    "Antipodal directions require an intermediate direction"
                )
            d.flags.writeable = False
        t.flags.writeable = x.flags.writeable = False
        self.times, self._position_values, self.directions = t, x, d
        self._rotation_angle_values, self.rotations = angles, q
        self.quadrature_dt = None if quadrature_dt is None else float(quadrature_dt)

    @property
    def positions(self) -> NDArray[np.float64]:
        """Path knots in metres; bare authored positions use the default length."""

        units = self.position_units or default_units("length")
        scale = float(ureg.Quantity(1.0, units).to("m").magnitude)
        values = (
            self._position_values if scale == 1.0 else self._position_values * scale
        )
        values = np.array(values, copy=True)
        values.flags.writeable = False
        return values

    @property
    def rotation_angles(self) -> NDArray[np.float64] | None:
        """Planar angles in radians; bare authored angles use the default angle."""

        if self._rotation_angle_values is None:
            return None
        units = self.rotation_angle_units or default_units("angle")
        scale = float(ureg.Quantity(1.0, units).to("rad").magnitude)
        values = np.array(self._rotation_angle_values * scale, copy=True)
        values.flags.writeable = False
        return values

    def rotation_matrices(self, times: Any) -> NDArray[np.float64] | None:
        """Evaluate active Cartesian rotations: planar angles or shortest-arc SLERP."""
        times = _motion_array(times, "s")
        if self.rotation_angles is not None:
            angle = np.interp(times, self.times, self.rotation_angles)
            c, s = np.cos(angle), np.sin(angle)
            return np.stack((c, -s, s, c), axis=-1).reshape(*times.shape, 2, 2)
        if self.rotations is not None:
            from scipy.spatial.transform import Rotation, Slerp

            rotations = Rotation.from_quat(self.rotations[:, [1, 2, 3, 0]])
            return Slerp(self.times, rotations)(times).as_matrix()
        return None

    def frequency_acquisition(
        self,
        acquisition: Acquisition,
        *,
        source: TimeFunction,
        frequencies: Any = None,
        dt: Any = None,
        physics: str = "acoustic",
    ) -> Acquisition:
        """Compile one physical source into an independent frequency acquisition.

        With no ``frequencies``, return compact TimeQuadrature encoding: Sauce
        evaluates phases at each actual complex solve frequency. Storage is
        linear in trajectory quadrature size. Supplying ``frequencies`` retains
        the explicit HDF5 frequency-table compatibility path; use that exact
        schedule and one Laplace value per unique real frequency.

        Gauss quadrature splits at path/waveform knots and uses three points
        for sampled splines and two for other waveforms. ``dt`` overrides
        ``quadrature_dt`` for this call. Emission is zero outside the motion time
        interval. Repeated positions combine only when their orientations match.
        ``physics`` selects acoustic, elastic or poroelastic source conventions.
        No second source wavelet should be applied during reconstruction. Check
        quadrature, bandwidth and frequency-spacing convergence. FrequencyDomainJob
        accepts source/source_motion directly and manages this compilation.

        Bare positions, planar angles and source mechanism angles are read in
        the default units in scope when this is called: the job's simulation
        inside a job, else the built-in table; wrap a direct call in
        ``fs.using_unit_defaults(project)`` to use a project's. The returned
        acquisition reports them to ``check_units`` and refuses export under
        other defaults.
        """
        from frequensolve.simulation._frequency_motion import (
            bare_template_angles,
            frequency_acquisition,
        )

        result = frequency_acquisition(
            self,
            acquisition,
            source=source,
            frequencies=frequencies,
            dt=(
                self.quadrature_dt
                if dt is None
                else _scalar_in_units(dt, "s", "quadrature dt")
            ),
            physics=physics,
        )
        result._record_bare_inputs(
            [
                *(
                    (f"source_motion.{name}", dimension, value)
                    for name, dimension, value in self._assumed_units
                ),
                ("source_motion.dt", "time", dt),
                ("source_motion.frequencies", "frequency", frequencies),
                *bare_template_angles(acquisition),
            ],
            "call Motion.frequency_acquisition()",
        )
        return result

    def to_fs(self) -> dict:
        # fs-time-domain-1 holds source_motion times in seconds, positions in
        # metres and rotation angles in radians.
        payload: dict[str, Any] = {
            "times": contract_quantity(self.times, "s"),
            "positions": contract_quantity(self.positions, "m"),
        }
        if self.directions is not None:
            payload["directions"] = self.directions.tolist()
        if self._rotation_angle_values is not None:
            payload["rotation_angles"] = contract_quantity(self.rotation_angles, "rad")
        if self.rotations is not None:
            payload["rotations"] = self.rotations.tolist()
        if self.quadrature_dt is not None:
            payload["quadrature_dt"] = contract_quantity(self.quadrature_dt, "s")
        return payload

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> Motion:
        unknown = set(data) - {
            "times",
            "positions",
            "directions",
            "rotation_angles",
            "rotations",
            "quadrature_dt",
        }
        if unknown:
            raise ValueError(f"Unknown SourceMotion fields: {sorted(unknown)}")
        payload = contract_values(data, _MOTION_CONTRACT_UNITS)
        # Saved paths are seconds, metres and radians.
        payload["times"] = ureg.Quantity(np.asarray(payload["times"], float), "s")
        payload["positions"] = ureg.Quantity(
            np.asarray(payload["positions"], float), "m"
        )
        if payload.get("quadrature_dt") is not None:
            payload["quadrature_dt"] = ureg.Quantity(payload["quadrature_dt"], "s")
        if payload.get("rotation_angles") is not None:
            payload["rotation_angles"] = ureg.Quantity(
                np.asarray(payload["rotation_angles"], float), "rad"
            )
        return cls(**payload)


# The original source-only name remains a backward-compatible alias.
SourceMotion = Motion
