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


# Units the solver reads a bare material-property value in, by canonical name.
# Mirrors the solver's property registrations; dimensionless properties
# (Q, Thomsen parameters, porosity, ...) are absent.
PROPERTY_UNITS = {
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
