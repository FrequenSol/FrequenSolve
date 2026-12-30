"""Rock laws evaluated by the same expression engine as ordinary materials.

Use quantities for dimensional inputs. Bare constants are in SI. Porosity and
saturation are fractions. Coefficients may themselves be MaterialFields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from frequensolve.model import MaterialField, PropertyExpression
from frequensolve.units import Q_, is_quantity

__all__ = [
    "Fluid",
    "Frame",
    "Elastic",
    "archie",
    "gardner",
    "castagna",
    "wood",
    "gassmann",
]


def _input(
    value: Any,
    name: str,
    units: str = "1",
    *,
    fraction: bool = False,
    zero: bool = False,
) -> PropertyExpression:
    """Check concrete inputs without loading files or sampling a solver mesh."""
    if isinstance(value, MaterialField):
        ref = value._reference
        if ref.units:
            Q_(1, ref.units).to(units)
        elif units != "1":
            raise ValueError(
                f"{name} field needs explicit units compatible with {units}"
            )
        if ref.darr is None:
            return value
        sample = Q_(ref.darr.values, ref.units or "1")
    elif isinstance(value, PropertyExpression):
        return value
    else:
        sample = value if is_quantity(value) else Q_(value, units)
        if np.ndim(sample.magnitude):
            raise TypeError(f"Wrap spatial {name} values in MaterialField")
        value = sample if units != "1" else sample.to("1").magnitude
    a = np.asarray(sample.to(units).magnitude)
    if not np.all(np.isfinite(a)) or np.any(a < 0 if zero else a <= 0):
        raise ValueError(
            f"{name} must be finite and {'nonnegative' if zero else 'positive'}"
        )
    if fraction and np.any(a > 1):
        raise ValueError(f"{name} cannot exceed one")
    return PropertyExpression.from_value(value)


def archie(
    porosity: Any,
    water_saturation: Any,
    *,
    brine_conductivity: Any,
    m: Any = 2,
    n: Any = 2,
    a: Any = 1,
) -> PropertyExpression:
    """Absolute Archie conductivity. Positive saturation permits varying n."""
    phi = _input(porosity, "porosity", fraction=True)
    sw = _input(water_saturation, "water_saturation", fraction=True)
    brine = _input(brine_conductivity, "brine_conductivity", "S/m")
    return brine * phi ** _input(m, "m") * sw ** _input(n, "n") / _input(a, "a")


def gardner(
    vp: Any,
    *,
    reference_velocity: Any = 1000.0,
    reference_density: Any = 1740.0,
    exponent: Any = 0.25,
) -> PropertyExpression:
    """Power-law density in kg/m³ at a calibrated reference velocity in m/s."""
    v = _input(vp, "vp", "m/s")
    v0 = _input(reference_velocity, "reference_velocity", "m/s")
    return _input(reference_density, "reference_density", "kg/m^3") * (
        v / v0
    ) ** _input(exponent, "exponent")


def castagna(
    vp: Any, *, slope: Any = 0.8621, intercept: Any = -1172.0
) -> PropertyExpression:
    """Linear mudrock trend. The intercept is a signed velocity in m/s."""
    if not isinstance(intercept, PropertyExpression) and not is_quantity(intercept):
        intercept = Q_(intercept, "m/s")
    if is_quantity(intercept):
        intercept = intercept.to("m/s")
        if not np.isfinite(intercept.magnitude):
            raise ValueError("intercept must be finite")
    return _input(slope, "slope") * _input(vp, "vp", "m/s") + intercept


@dataclass(frozen=True, eq=False)
class Fluid:
    """Single pore fluid, with bulk modulus in Pa and density in kg/m³."""

    bulk_modulus: Any
    density: Any


@dataclass(frozen=True, eq=False)
class Frame:
    """Isotropic dry frame and its mineral properties in Pa and kg/m³."""

    dry_bulk: Any
    shear: Any
    mineral_bulk: Any
    mineral_density: Any


@dataclass(frozen=True, eq=False)
class Elastic:
    """Saturated wave speeds, density and moduli."""

    vp: PropertyExpression
    vs: PropertyExpression
    rho: PropertyExpression
    bulk_modulus: PropertyExpression
    shear: PropertyExpression


def wood(water_saturation: Any, *, water: Fluid, other: Fluid) -> Fluid:
    """Two-phase pressure-equilibrium mixing. Other fills the remainder."""
    sw = _input(water_saturation, "water_saturation", fraction=True, zero=True)
    k1 = _input(water.bulk_modulus, "water.bulk_modulus", "Pa")
    k2 = _input(other.bulk_modulus, "other.bulk_modulus", "Pa")
    r1 = _input(water.density, "water.density", "kg/m^3")
    r2 = _input(other.density, "other.density", "kg/m^3")
    return Fluid(1 / (sw / k1 + (1 - sw) / k2), sw * r1 + (1 - sw) * r2)


def gassmann(
    porosity: Any, water_saturation: Any, *, frame: Frame, fluids: tuple[Fluid, Fluid]
) -> Elastic:
    """Low-frequency isotropic substitution. Supply (water, other) in that order."""
    water, other = fluids
    fluid = wood(water_saturation, water=water, other=other)
    phi = _input(porosity, "porosity", fraction=True)
    dry = _input(frame.dry_bulk, "dry_bulk", "Pa")
    mu = _input(frame.shear, "shear", "Pa")
    grain = _input(frame.mineral_bulk, "mineral_bulk", "Pa")
    density = _input(frame.mineral_density, "mineral_density", "kg/m^3")
    if not (
        grain.field_names()
        or dry.field_names()
        or grain.depends_on()
        or dry.depends_on()
    ):
        if dry.evaluate({}) > grain.evaluate({}):
            raise ValueError("dry_bulk cannot exceed mineral_bulk")
    alpha = 1 - dry / grain
    bulk = dry + alpha**2 / (phi / fluid.bulk_modulus + (alpha - phi) / grain)
    rho = (1 - phi) * density + phi * fluid.density
    return Elastic(
        ((bulk + (4 / 3) * mu) / rho) ** 0.5, (mu / rho) ** 0.5, rho, bulk, mu
    )
