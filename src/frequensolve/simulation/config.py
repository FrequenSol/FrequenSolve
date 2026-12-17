"""Simulation-level metadata shared by jobs, signals, and solver contracts."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from frequensolve.units import (
    Q_,
    _units_known,
    is_quantity,
    quantity_to_fs,
    reading_solver_input,
)
from frequensolve.util.physics import (
    _AXISYMMETRIC_DEFAULTS,
    canonical_dimension,
    canonical_physics,
    normalize_simulation_physics,
)

__all__ = ["SimulationConfig"]


@dataclass(kw_only=True)
class SimulationConfig:
    """Container for simulator configuration.

    Args:
       name (str):       Name of the simulator.
       physics (str):    Physics type for the simulator.
       dimension (int | float | str): Dimension of the simulator (2D, 2.5D, or 3D).
       axisymmetric (bool): Whether a 2D/2.5D simulation uses axisymmetric geometry.
       line_length (pint.Quantity | dict | None): Out-of-plane length L of a
          plain 2D simulation, such as ``Q_(1, "km")`` or
          ``{"value": 1, "units": "km"}``. ``None`` keeps the solver default
          of 1 km. Each 2D point source of strength A is a line source of
          density A/L along the omitted axis, for every source kind. 2.5D,
          axisymmetric and 3D simulations reject it.
    """

    name: str
    physics: str
    dimension: int | float | str
    axisymmetric: InitVar[bool] = False
    azimuthal_mode: Optional[int] = None
    line_length: Any = None
    _axisymmetric: bool = field(default=False, init=False, repr=False)
    _file: Optional[Path] = None

    _AXISYMMETRIC_BASE_PHYSICS = {
        axisymmetric: base for base, axisymmetric in _AXISYMMETRIC_DEFAULTS.items()
    }

    def __post_init__(self, axisymmetric: bool) -> None:
        """Normalize physics and dimension aliases after dataclass initialization."""

        self.dimension = canonical_dimension(self.dimension)
        self.physics, self._axisymmetric = normalize_simulation_physics(
            self.physics,
            axisymmetric=axisymmetric,
            dimension=self.dimension,
        )

        self._validate_azimuthal_mode()
        self._validate_line_length()

    def _validate_line_length(self) -> None:
        """Validate the plain 2D line length and keep it as a Pint length quantity."""
        value = self.line_length
        if value is None:
            return
        if isinstance(value, Mapping):
            if set(value) != {"value", "units"}:
                raise ValueError("line_length requires a value/units mapping")
            value = Q_(value["value"], value["units"])
        elif not is_quantity(value):
            # Saved solver inputs keep the solver's bare-number unit for lengths, km.
            if not (isinstance(value, Real) and _units_known(value)):
                raise ValueError(
                    "line_length needs length units, for example Q_(1, 'km')"
                )
            value = Q_(float(value), "km")
        try:
            metres = value.to("m").magnitude
        except (TypeError, ValueError) as exc:
            raise ValueError("line_length must be a length") from exc
        if (
            np.ndim(metres) != 0
            or isinstance(metres, (bool, np.bool_))
            or not np.isfinite(float(metres))
            or float(metres) <= 0.0
        ):
            raise ValueError("line_length must be a finite positive length")
        if self.dimension != 2 or self._axisymmetric:
            raise ValueError(
                "line_length applies only to plain 2D simulations; "
                "2.5D, axisymmetric and 3D simulations reject it"
            )
        self.line_length = value

    def _validate_azimuthal_mode(self) -> None:
        """Validate a discrete real acoustic angular order independently of the job domain."""
        mode = self.azimuthal_mode
        if mode is None:
            return
        if isinstance(mode, bool) or not isinstance(mode, Integral) or mode < 0:
            raise ValueError("azimuthal_mode must be a nonnegative integer")
        if self.dimension != 2 or self.physics != "acoustic_axisym":
            raise ValueError("azimuthal_mode requires axisymmetric 2D acoustic physics")
        self.azimuthal_mode = int(mode)

    def _set_axisymmetric(self, axisymmetric: bool) -> None:
        axisymmetric = bool(axisymmetric)
        if axisymmetric:
            self.physics, self._axisymmetric = normalize_simulation_physics(
                self.physics,
                axisymmetric=True,
                dimension=self.dimension,
            )
            return

        canonical = canonical_physics(self.physics)
        if canonical in self._AXISYMMETRIC_BASE_PHYSICS:
            self.physics = self._AXISYMMETRIC_BASE_PHYSICS[canonical]
            self._axisymmetric = False
            return
        if canonical.endswith("_axisym_torsion"):
            raise ValueError(
                f"Cannot disable axisymmetric mode for {canonical!r}; "
                "choose a non-axisymmetric physics formulation explicitly."
            )
        self.physics = canonical
        self._axisymmetric = False

    def to_fs(self, ctx=None) -> Dict:
        """Serialize the simulation identity block for solver input.

        Args:
            ctx: Optional export context. When present, ``ctx.project_path`` is
                used as the project path written into the payload.

        Returns:
            JSON-compatible simulation configuration with canonical physics and
            dimension values.
        """

        self._validate_azimuthal_mode()
        self._validate_line_length()
        project_path = getattr(ctx, "project_path", None)
        if project_path is None:
            project_path = getattr(self, "project_path", None)
        return {
            "name": self.name,
            "physics": self.physics,
            "dimension": self.dimension,
            "project_path": str(project_path),
            **({"axisymmetric": True} if self.axisymmetric else {}),
            **(
                {"azimuthal_mode": self.azimuthal_mode}
                if self.azimuthal_mode is not None
                else {}
            ),
            **(
                {"line_length": quantity_to_fs(self.line_length)}
                if self.line_length is not None
                else {}
            ),
        }

    @classmethod
    @reading_solver_input()
    def from_fs(cls, data: Dict[str, Any]) -> "SimulationConfig":
        """Build a configuration from a solver payload.

        Args:
            data: Serialized simulation configuration mapping.

        Returns:
            ``SimulationConfig`` with physics and dimension normalized through
            the public constructor.
        """

        return cls(
            name=data.get("name"),
            physics=data.get("physics"),
            dimension=data.get("dimension"),
            axisymmetric=data.get("axisymmetric", False),
            azimuthal_mode=data.get("azimuthal_mode"),
            line_length=data.get("line_length"),
        )


def _get_axisymmetric(self: SimulationConfig) -> bool:
    return self._axisymmetric


def _set_axisymmetric(self: SimulationConfig, value: bool) -> None:
    self._set_axisymmetric(value)


SimulationConfig.axisymmetric = property(_get_axisymmetric, _set_axisymmetric)
