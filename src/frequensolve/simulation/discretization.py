"""Finite-element discretization settings for simulations."""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from frequensolve.util.mixins import ExportContext, ExtraFieldsMixin, merge_extra

__all__ = ["Discretization"]


def _check_discretization_fields(settings: Mapping[str, Any]) -> None:
    if "method" in settings:
        raise ValueError(
            "The job selects the default discretization automatically. "
            "Remove 'method' from the discretization settings."
        )
    if "order" in settings:
        raise ValueError(
            "'order' has moved from Discretization to mesh adaptivity; "
            "use mesh.set_adapt(..., order=...) instead."
        )


def _imported_method(simulation: Any) -> str:
    """Return the formulation pinned by an imported native document, if any."""
    settings = getattr(simulation, "discretization", None)
    return (getattr(settings, "_native_method", None) or "").strip().lower()


@dataclass
class Discretization(ExtraFieldsMixin):
    """Finite-element discretization settings for a simulation.

    Args:
        **kwargs: Optional solver-facing discretization settings. The default
            discretization requires no explicit fields.

    The solver chooses the formulation for each job. A single simulation
    can be shared by frequency-domain and transient jobs.
    ``Discretization(quadrature="ainsworth")`` selects Ainsworth-Wajid
    volume quadrature on supported quadrilaterals and hexahedra.
    Other element shapes and boundary integrals retain
    their existing rules. The default is ``quadrature="gauss"``.

    With meshed material properties, frequency-domain Gauss integration
    splits volume integrals at material cell boundaries by default for CPU
    or automatic assembly. Use ``material_quadrature="wavefield"`` to keep
    the original wavefield points. This setting is separate from the
    sampling grid of a Cartesian image.

    Raises:
        ValueError: If a job-owned formulation or mesh order is supplied.
    """

    extra: Dict[str, Any] = field(default_factory=dict)
    _native_method: Optional[str] = field(default=None, init=False, repr=False)

    def __init__(
        self,
        **kwargs: Any,
    ) -> None:
        """Create settings shared across jobs."""
        _check_discretization_fields(kwargs)
        self._init_extra(None, **kwargs)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "Discretization":
        """Deserialize discretization settings from solver JSON."""

        return cls(**copy.deepcopy(dict(data)))

    @classmethod
    def _from_native(cls, data: Mapping[str, Any]) -> "Discretization":
        """Preserve legacy choices when round-tripping a complete native document."""
        payload = copy.deepcopy(dict(data))
        method = payload.pop("method", None)
        settings = cls(**payload)
        settings._native_method = method
        return settings

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize discretization settings for solver input."""

        _check_discretization_fields(self.extra)
        payload = {} if self._native_method is None else {"method": self._native_method}
        return merge_extra(payload, self.extra, "Discretization")
