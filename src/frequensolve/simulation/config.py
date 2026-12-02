"""Simulation-level metadata shared by jobs, signals, and solver contracts."""

from dataclasses import InitVar, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Optional

from frequensolve.util.physics import (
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
    """

    name: str
    physics: str
    dimension: int | float | str
    axisymmetric: InitVar[bool] = False
    azimuthal_mode: Optional[int] = None
    _axisymmetric: bool = field(default=False, init=False, repr=False)
    _file: Optional[Path] = None

    _AXISYMMETRIC_BASE_PHYSICS = {
        "acoustic_axisym": "acoustic",
        "elastic_axisym": "elastic",
        "poroelastic_axisym": "poroelastic",
        "coupled_axisym": "coupled",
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
        }

    @classmethod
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
        )


def _get_axisymmetric(self: SimulationConfig) -> bool:
    return self._axisymmetric


def _set_axisymmetric(self: SimulationConfig, value: bool) -> None:
    self._set_axisymmetric(value)


SimulationConfig.axisymmetric = property(_get_axisymmetric, _set_axisymmetric)
