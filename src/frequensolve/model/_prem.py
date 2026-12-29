"""Elastic/acoustic PREM at the one-second reference period.

Dziewonski & Anderson (1981), Table I and its isotropic approximation,
https://doi.org/10.1016/0031-9201(81)90046-7. Radii in km. Coefficients
are in ascending powers of r / 6371 for density (g/cm³) and speeds (km/s).
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np
from numpy.polynomial import Polynomial

from frequensolve.model.property import Property, PropertyExpression, coord, var
from frequensolve.units import Q_

_RADIUS = 6371.0
_OCEAN_RHO = 1.02  # g/cm³
_OCEAN_VP = 1.45  # km/s
_MANTLE = (7.9565, -6.4761, 5.5283, -3.0807)

# Bottom radius, name, density, P speed and S speed (absent for a fluid).
# fmt: off
_LAYERS = (
    (6368.0, "ocean", (_OCEAN_RHO,), (_OCEAN_VP,), ()),
    (6356.0, "upper_crust", (2.6,), (5.8,), (3.2,)),
    (6346.6, "lower_crust", (2.9,), (6.8,), (3.9,)),
    (6151.0, "upper_mantle", (2.6910, 0.6924), (4.1875, 3.9382), (2.1519, 2.3481)),
    (5971.0, "transition_220", (7.1089, -3.8045), (20.3926, -12.2569), (8.9496, -4.4597)),
    (5771.0, "transition_400", (11.2494, -8.0298), (39.7027, -32.6166), (22.3512, -18.5856)),
    (5701.0, "transition_600", (5.3197, -1.4836), (19.0957, -9.8672), (9.9839, -4.9324)),
    (5600.0, "lower_mantle_670", _MANTLE,
     (29.2766, -23.6027, 5.5242, -2.5514), (22.3459, -17.2473, -2.0834, 0.9783)),
    (3630.0, "lower_mantle", _MANTLE,
     (24.9520, -40.4673, 51.4832, -26.6419), (11.1671, -13.7818, 17.4575, -9.2777)),
    (3480.0, "lowermost_mantle", _MANTLE,
     (15.3891, -5.3181, 5.5242, -2.5514), (6.9254, 1.4672, -2.0834, 0.9783)),
    (1221.5, "outer_core", (12.5815, -1.2638, -3.6426, -5.5281),
     (11.0487, -4.0362, 4.8023, -13.5732), ()),
    (0.0, "inner_core", (13.0885, 0, -8.8381), (11.2622, 0, -6.3640), (3.6678, 0, -4.4475)),
)
# fmt: on


def _polynomial(
    coefficients: tuple[float, ...],
    units: str,
    lo: float,
    hi: float,
    flattening: float = 0,
) -> Any:
    if len(coefficients) == 1:
        return Q_(coefficients[0], units)
    symbols = {a: coord("global", a, units="km") for a in "xyz"}
    z = var("z")
    if flattening:
        z = z / (1 - flattening)
    r2 = (var("x") ** 2 + var("y") ** 2 + z**2) / (
        _RADIUS / (1 - flattening) ** (1 / 3)
    ) ** 2
    # Material interval checks can visit the whole Cartesian bounding box.
    # Only evaluate the radial fit within its published shell.
    r2 = PropertyExpression(
        {
            "op": "clamp",
            "args": [
                r2.to_fs(),
                {"value": (lo / _RADIUS) ** 2},
                {"value": (hi / _RADIUS) ** 2},
            ],
        }
    )
    value: Any
    if len(coefficients) == 3 and coefficients[1] == 0:
        # The inner core needs no square root (also regular at the origin).
        value = coefficients[0] + coefficients[2] * r2
    else:
        x = r2**0.5
        # Centre the cubic so even conservative interval bounds remain tight.
        if len(coefficients) == 4:
            mid = (hi + lo) / (2 * _RADIUS)
            coefficients = tuple(
                Polynomial(coefficients)(Polynomial([mid, 1])).coef.tolist()
            )
            x = x - mid
        value = coefficients[-1]
        for c in reversed(coefficients[:-1]):
            value = c + value * x
    return Property.expr(value, symbols=symbols, units=units)


def _derived(value: Any) -> Any:
    if isinstance(value, PropertyExpression):
        return Property.expr(
            value, symbols={a: coord("global", a, units="km") for a in "xyz"}
        )
    return value


def _speed(prop: Any) -> Any:
    return prop.expression if isinstance(prop, Property) else prop.magnitude


def prem_water() -> dict[str, Any]:
    """Return the constant acoustic properties for PREM water."""
    return {"rho": Q_(_OCEAN_RHO, "g/cm^3"), "vp": Q_(_OCEAN_VP, "km/s")}


def prem_layers(
    max_depth: float,
    ocean: bool,
    *,
    anisotropy: bool = False,
    attenuation: bool = False,
    flattening: float = 0,
) -> Iterator[dict[str, Any]]:
    """Clip the final material at the requested depth, retaining its gradient."""
    top = _RADIUS
    for base, label, density, vp, vs in _LAYERS:
        if label == "ocean" and not ocean:
            continue
        ti = anisotropy and label == "upper_mantle"
        if ti:
            vp, vs = (0.8317, 7.2180), (5.8582, -1.4678)
        # At 80 km only Q changes. Keep lossless model topology unchanged.
        intervals = [(base, label)]
        if attenuation and label == "upper_mantle":
            intervals = [(6291.0, label), (base, "low_velocity_zone")]
        for radius, name in intervals:
            p = _polynomial(vp, "km/s", radius, top, flattening)
            properties = {
                "Rho": _polynomial(density, "g/cm^3", radius, top, flattening),
                "Vp": p,
            }
            if vs:
                properties["Vs"] = _polynomial(vs, "km/s", radius, top, flattening)
            if ti:
                a = (
                    _speed(
                        _polynomial((3.5908, 4.6172), "km/s", radius, top, flattening)
                    )
                    ** 2
                )
                n = (
                    _speed(
                        _polynomial((-1.0839, 5.7176), "km/s", radius, top, flattening)
                    )
                    ** 2
                )
                eta = _speed(
                    _polynomial(
                        (3.3687, -2.4778), "dimensionless", radius, top, flattening
                    )
                )
                c, l44 = _speed(p) ** 2, _speed(properties["Vs"]) ** 2
                f = eta * (a - 2 * l44)
                properties.update(
                    epsilon=_derived((a / c - 1) / 2),
                    gamma=_derived((n / l44 - 1) / 2),
                    delta=_derived(
                        ((f + l44) ** 2 - (c - l44) ** 2) / (2 * c * (c - l44))
                    ),
                )
            if attenuation:
                qk = 1327.7 if name == "inner_core" else 57823.0
                if vs:
                    qs = (
                        84.6
                        if name == "inner_core"
                        else (
                            312
                            if radius < 5701
                            else 143 if radius < 6151 else 80 if radius < 6291 else 600
                        )
                    )
                    # The TI reference speeds are vertical, as are the solver's Qp, Qs.
                    w = (4 / 3) * (_speed(properties["Vs"]) / _speed(p)) ** 2
                    properties.update(qs=qs, qp=_derived(1 / ((1 - w) / qk + w / qs)))
                else:
                    properties["qp"] = qk
            bottom = round(_RADIUS - radius, 6)
            layer = dict(
                name=name,
                bottom=min(bottom, max_depth),
                properties=properties,
                physics="elastic" if vs else "acoustic",
            )
            if ti:
                layer.update(physics="elastic:tti", orientation="radial")
            yield layer
            top = radius
            if bottom >= max_depth:
                return


def gravity_profile(
    radius: float, shells: list[tuple[float, tuple[float, ...]]]
) -> dict[str, list[float]]:
    """Integrate radial density polynomials exactly for a fixed monopole field.

    Shells are ordered from the outside in. Their lower radii are in km,
    densities in g/cm³, and polynomial arguments are fractional radii.
    """
    edges = np.array([r for r, _ in reversed(shells)] + [radius]) / radius
    x = np.unique(np.concatenate((edges, np.linspace(0.0, 1.0, 513))))
    mass = np.zeros_like(x)
    for lo, hi, (_, coeff) in zip(edges, edges[1:], reversed(shells)):
        integral = Polynomial([0, 0, *coeff]).integ()
        mass += integral(x.clip(lo, hi)) - integral(lo)
    g = 4 * np.pi * 6.67430e-11 * 1e6 * radius * mass
    g[1:] /= x[1:] ** 2
    return dict(radius_km=(x * radius).tolist(), acceleration_m_s2=g.tolist())


def prem_gravity(ocean: bool) -> dict[str, list[float]]:
    """Use the full interior even for a clipped PREM window."""
    return gravity_profile(
        _RADIUS, [(r, d) for r, name, d, _, _ in _LAYERS if ocean or name != "ocean"]
    )
