"""Material properties blended across a named implicit surface."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, NoReturn

import numpy as np

from frequensolve.model.property import Property
from frequensolve.units import (
    _with_units,
    is_quantity,
    quantity_to_fs,
    unit_expression,
    ureg,
)
from frequensolve.util.mixins import ExportContext, merge_extra

__all__ = ["BlendProperty"]


class BlendProperty(Property):
    """Two property providers separated by a Sauce implicit surface.

    Negative level-set values select ``inside``. ``width`` is the positive
    transition length, a Pint length or a bare number in the simulation's
    default length (written with its units).
    An optional ``upper_surface`` identifies a radial graph bounding the
    active material above. It supplies geometry for local property bounds.
    Both providers use the wrapper's property units. Geometry evaluation and
    its control derivatives are performed by Sauce; request VTK property
    output to plot the evaluated material.
    """

    def __init__(
        self,
        surface: str,
        *,
        width: Any,
        inside: Any,
        outside: Any,
        units: Any = None,
        upper_surface: str | None = None,
        **extra: Any,
    ):
        if upper_surface is not None:
            if not isinstance(upper_surface, str) or not upper_surface.strip():
                raise ValueError("blend upper_surface requires a surface name")
            upper_surface = upper_surface.strip()
        self.upper_surface = upper_surface
        self.surface = str(surface).strip()
        if not self.surface:
            raise ValueError("blend requires a non-empty surface name")
        if is_quantity(width):
            width.to("m")
            width = quantity_to_fs(width)
        if isinstance(width, Mapping):
            width = dict(width)
            if set(width) != {"value", "units"}:
                raise ValueError("blend width requires value and units")
            (float(width["value"]) * ureg(width["units"])).to("m")
            number = float(width["value"])
        else:
            number = float(width)
            width = number
        if not np.isfinite(number) or number <= 0:
            raise ValueError("blend width must be finite and positive")
        self.width = width
        self.inside = Property.from_value(inside)
        self.outside = Property.from_value(outside)
        resolved_units = units or self.inside.units or self.outside.units
        resolved_units = (
            None if resolved_units is None else unit_expression(resolved_units)
        )
        for provider in (self.inside, self.outside):
            if isinstance(provider, BlendProperty) or provider.expression is not None:
                raise ValueError(
                    "blend branches require ordinary or parameterized properties"
                )
            if provider.units is not None and provider.units != resolved_units:
                raise ValueError("blend branches must use the same property units")
        super().__init__(0.0, units=resolved_units, **extra)

    @property
    def is_constant(self) -> bool:
        return False

    def get(self, grid: Any = None) -> NoReturn:
        raise ValueError(
            "BlendProperty needs Sauce geometry evaluation; use VTK property output"
        )

    def to_fs(
        self,
        ctx: ExportContext | None = None,
        file: str | Path | None = None,
        dataset: str | None = None,
        preserve_inline_coordinates: bool = False,
    ) -> dict[str, Any]:
        providers = {}
        for name in ("inside", "outside"):
            # Each branch needs its own output location for gridded data.
            branch_file = None
            if file is not None:
                path = Path(file)
                branch_file = path.with_name(f"{path.stem}_{name}{path.suffix}")
            endpoint = getattr(self, name).to_fs(
                ctx=ctx,
                file=branch_file,
                dataset=f"{dataset}/{name}" if dataset else None,
                preserve_inline_coordinates=preserve_inline_coordinates,
            )
            endpoint.pop("units", None)
            providers[name] = endpoint
        payload: dict[str, Any] = {
            "blend": {
                "surface": self.surface,
                "width": _with_units(copy.deepcopy(self.width), "length"),
                **providers,
            }
        }
        if self.upper_surface is not None:
            payload["blend"]["upper_surface"] = self.upper_surface
        if self.units is not None:
            payload["units"] = self.units
        return merge_extra(payload, self.extra, "BlendProperty")

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> BlendProperty:
        payload = dict(data)
        config = dict(payload.pop("blend"))
        return cls(**config, **payload)
