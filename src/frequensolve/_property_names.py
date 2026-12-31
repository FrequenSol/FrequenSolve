"""Dependency-free material-property name normalization."""

from typing import Any

PROPERTY_ALIASES = {
    "vp": "vp",
    "vs": "vs",
    "rho": "rho",
    "density": "rho",
    "qp": "qp",
    "qs": "qs",
    "vadapt": "vadapt",
    "epsilon": "epsilon",
    "gamma": "gamma",
    "delta": "delta",
    "phi": "phi",
    "theta": "theta",
}


def canonical_property_name(name: Any) -> str:
    """Return the canonical lowercase name for a material-property alias."""

    key = str(name).strip()
    normalized = key.lower()
    return PROPERTY_ALIASES.get(normalized, normalized)


# The solver's registered unit for each dimensional material property, by
# canonical name. The SDK reads a bare value in the default unit of the
# property's dimension (see ``property_default_units``) and always writes the
# units, so these registrations only name the dimension. Dimensionless
# properties (Q, Thomsen parameters, porosity, ...) are absent.
PROPERTY_UNITS = {
    **{f"c{i}{j}": "GPa" for i in range(1, 7) for j in range(i, 7)},
    "roll": "rad",
    "beta": "1/GPa",
    "biot_frequency": "Hz",
    "biot_modulus": "GPa",
    "bulk_viscosity": "cP",
    "compressibility": "1/GPa",
    "conductivity": "S/m",
    "conductivity_xx": "S/m",
    "conductivity_xy": "S/m",
    "conductivity_xz": "S/m",
    "conductivity_yy": "S/m",
    "conductivity_yz": "S/m",
    "conductivity_zz": "S/m",
    "crack_band_energy": "J/m^2",
    "crack_band_width": "m",
    "cubic_susceptibility": "F*m/V^2",
    "ek_coupling": "m^2/V/s",
    "ek_relaxation": "s",
    "electron_collision": "1/s",
    "electron_density": "1/m^3",
    "hardening_modulus": "GPa",
    "heat_capacity": "J/m^3/K",
    "heat_source": "W/m^3",
    "hmax": "m",
    "hmin": "m",
    "initial_pore_pressure": "GPa",
    "ion_collision": "1/s",
    "ip_time_constant": "s",
    "k": "GPa",
    "k_dry": "GPa",
    "k_fluid": "GPa",
    "k_solid": "GPa",
    "kappa": "darcy",
    "kp": "GPa",
    "ks": "GPa",
    "lambda": "GPa",
    "mag_x": "T",
    "mag_y": "T",
    "mag_z": "T",
    "mass_damping": "Hz",
    "mu": "GPa",
    "mu_dry": "GPa",
    "permeability": "H/m",
    "permittivity": "F/m",
    "phi": "rad",
    "polymer_viscosity": "cP",
    "prestress_xx": "GPa",
    "prestress_xy": "GPa",
    "prestress_xz": "GPa",
    "prestress_yy": "GPa",
    "prestress_yz": "GPa",
    "prestress_zz": "GPa",
    "relaxation_time": "s",
    "residual_yield_stress": "GPa",
    "resistivity": "ohm*m",
    "rho": "g/cm^3",
    "rho_fluid": "g/cm^3",
    "rho_solid": "g/cm^3",
    "solvent_viscosity": "cP",
    "sp": "s/km",
    "specific_heat": "J/kg/K",
    "specific_storage": "1/GPa",
    "ss": "s/km",
    "temperature": "K",
    "thermal_conductivity": "W/m/K",
    "thermal_expansion": "1/K",
    "theta": "rad",
    "vadapt": "km/s",
    "viscosity": "cP",
    "viscous_length": "m",
    "vp": "km/s",
    "vs": "km/s",
    "yield_stress": "GPa",
}


def property_default_units(name: Any, defaults: Any = None) -> Any:
    """Return the units a bare value of a registered property is read in.

    The default unit of the property's dimension (velocity, density,
    pressure, ...) from ``defaults`` (a ``UnitDefaults``) or the defaults in
    effect, e.g. ``m/s`` for ``vp`` with the built-in SI table. Properties
    whose dimension has no named default keep their registered (SI) unit.

    Args:
        name: Property name or alias.
        defaults: Optional ``frequensolve.units.UnitDefaults``.

    Returns:
        Unit expression, or ``None`` for unregistered or dimensionless
        properties.
    """

    registered = PROPERTY_UNITS.get(canonical_property_name(name))
    if registered is None:
        return None
    from frequensolve.units import _dimension_key, active_unit_defaults

    if _dimension_key(registered) is None:
        return registered
    return (defaults or active_unit_defaults()).unit_for(registered)
