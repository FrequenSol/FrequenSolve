"""Load simulations saved before bare numbers used the default-units table.

Files written before that change hold bare numbers in the units the SDK and
the solver read them in at the time. The SDK's own declarations
(``_unit_inputs`` and the bare-input reports of that version) and the
solver's readers give those units:

* lengths in km: layered-model limits, surface depths, coordinates and
  fracture gaps, RBF surfaces, borehole axes and radii, mesh-generator
  limits, bounds and spacing, gradings, source and receiver coordinates,
  receiver-array offsets, fiber lengths, and control and blend lengths;
* material properties in the solver's registered units (``vp`` km/s,
  ``rho`` g/cm^3, moduli GPa, ``phi``/``theta`` radians, ...);
* bare authored angles in degrees (fiber ``angle``, borehole sector and
  crack angles).

Such a simulation reads its bare numbers in :data:`LEGACY_DEFAULT_UNITS`
before any simulation or project default, and material properties without
units take their registered units. A few fields were read in SI then, and
they are rewritten with explicit units on load: coordinate-system origins,
Earth radii and fixed values (metres), borehole fluid-interface apertures and
constants, linear-slip stiffnesses and borehole wall sizes. Receiver
coordinates the SDK wrote in the simulation's then default length already
carry those units. Bare coordinates in an angular coordinate system mixed
the solver's metres and radians with the SDK's default length, so loading
one raises instead of guessing.

Every simulation file the SDK writes since has an SDK metadata file
``<name>.fsmeta`` next to it holding :data:`UNITS_CONVENTION`; the simulation
JSON, which the solver reads, is unchanged. A simulation file without it is
read as described above, which is also how the solver reads bare numbers.
"""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping

from frequensolve.units import LEGACY_DEFAULT_UNITS

__all__ = [
    "LEGACY_DEFAULT_UNITS",
    "UNITS_CONVENTION",
    "LegacyUnitsError",
    "is_legacy_simulation_file",
    "migrate_legacy_simulation",
    "metadata_path",
    "reading_legacy_input",
    "write_metadata",
]

# Version of the bare-number convention a saved simulation follows. Files
# without it were written before bare numbers used the default-units table.
UNITS_CONVENTION = 2
# Not ``.json``: project tools treat every ``simulations/<name>/*.json`` as a
# simulation or job input.
_METADATA_SUFFIX = ".fsmeta"

_READING_LEGACY: ContextVar[bool] = ContextVar(
    "frequensolve_reading_legacy_units", default=False
)

# Coordinate-system types whose coordinates mix lengths and angles.
_ANGULAR_TYPES = {"cylindrical", "spherical", "geographic"}

# Borehole interface values the SDK wrote in SI before default units.
_FLUID_CONSTITUTIVE_SI = {
    "fluid_density": "kg/m^3",
    "fluid_bulk_modulus": "Pa",
    "dynamic_viscosity": "Pa*s",
}
_LINEAR_SLIP_SI = {"normal_stiffness": "Pa/m", "tangential_stiffness": "Pa/m"}


class LegacyUnitsError(ValueError):
    """A file saved before default units holds a value of unknown units."""


def metadata_path(simulation_file: Path) -> Path:
    """Return the SDK metadata file kept next to a simulation JSON file."""

    simulation_file = Path(simulation_file)
    return simulation_file.with_name(simulation_file.stem + _METADATA_SUFFIX)


def write_metadata(simulation_file: Path) -> None:
    """Record the units convention and quantity form a simulation file was saved with."""

    from frequensolve.units import tagged_quantities_enabled
    from frequensolve.util.atomic import atomic_write_json

    path = metadata_path(simulation_file)
    payload = {"units_convention": UNITS_CONVENTION}
    if tagged_quantities_enabled():
        payload["tagged_quantities"] = True
    try:
        if json.loads(path.read_text()) == payload:
            return
    except (OSError, ValueError):
        pass
    atomic_write_json(path, payload, indent=2)


def saved_with_tagged_quantities(simulation_file: Path) -> bool:
    """Return whether a simulation was last saved with ``{value, units}`` entries."""

    try:
        metadata = json.loads(metadata_path(simulation_file).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(metadata, dict) and metadata.get("tagged_quantities") is True


def is_legacy_simulation_file(simulation_file: Path) -> bool:
    """Return whether a simulation file was saved before default units."""

    path = metadata_path(simulation_file)
    try:
        convention = json.loads(path.read_text()).get("units_convention")
    except (OSError, ValueError, AttributeError):
        return True
    return not isinstance(convention, int) or convention < UNITS_CONVENTION


@contextmanager
def reading_legacy_input() -> Iterator[None]:
    """Mark payloads being loaded as saved before default units."""

    token = _READING_LEGACY.set(True)
    try:
        yield
    finally:
        _READING_LEGACY.reset(token)


def _reading_legacy_input() -> bool:
    return _READING_LEGACY.get()


def _is_bare(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, list):
        return all(_is_bare(item) for item in value) and bool(value)
    return False


def _with_si(node: Dict[str, Any], key: str, units: str) -> None:
    """Give ``node[key]`` explicit ``units`` when it is a bare number."""

    value = node.get(key)
    if _is_bare(value):
        node[key] = {"value": value, "units": units}
    elif isinstance(value, dict) and "value" in value and not value.get("units"):
        value["units"] = units


def _coordinate_systems(data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    systems = []
    if isinstance(data.get("global_coordinate_system"), dict):
        systems.append(data["global_coordinate_system"])
    for system in data.get("coordinate_systems") or []:
        if isinstance(system, dict):
            systems.append(system)
    return systems


def _has_bare_coordinate(value: Any) -> bool:
    if _is_bare(value):
        return True
    return isinstance(value, dict) and "value" in value and not value.get("units")


def _migrate_coordinate_system(system: Dict[str, Any]) -> None:
    """The solver read bare coordinate-system lengths in metres."""

    kind = str(system.get("type", "cartesian")).lower()
    name = system.get("name", kind)
    if kind in _ANGULAR_TYPES:
        if any(
            _has_bare_coordinate(system.get(key)) for key in ("origin", "fixed_value")
        ):
            raise LegacyUnitsError(
                f"Coordinate system {name!r} ({kind}) was saved before default "
                "units with a bare origin or fixed value; its lengths and angles "
                "cannot be told apart. Add units to it in the simulation file "
                '(for example "origin": {"value": [...], "units": ["m", "rad", '
                '"m"]}) and load it again.'
            )
    else:
        _with_si(system, "origin", "m")
        _with_si(system, "fixed_value", "m")
    _with_si(system, "earth_radius", "m")
    for axis in system.get("axes") or []:
        if isinstance(axis, dict):
            _with_si(axis, "origin", "m")


def _migrate_interface(interface: Any) -> None:
    if not isinstance(interface, dict):
        return
    model = str(interface.get("model", ""))
    if model.startswith("lower_dimensional"):
        _with_si(interface, "aperture", "m")
        constitutive = interface.get("constitutive")
        if isinstance(constitutive, dict):
            for key, units in _FLUID_CONSTITUTIVE_SI.items():
                _with_si(constitutive, key, units)
    elif model in ("", "linear_slip"):
        for key, units in _LINEAR_SLIP_SI.items():
            _with_si(interface, key, units)


def _migrate_borehole(borehole: Dict[str, Any]) -> None:
    """Borehole interfaces and wall sizes were SI; the rest was in km."""

    for surface in borehole.get("surfaces") or []:
        if isinstance(surface, dict):
            _migrate_interface(surface.get("interface"))
    for crack in borehole.get("radial_cracks") or []:
        if isinstance(crack, dict):
            _migrate_interface(crack.get("interface"))
    if isinstance(borehole.get("nearfield"), dict):
        _with_si(borehole["nearfield"], "h0", "m")
    _with_si(borehole, "near_h0", "m")


def _angular_system_names(data: Mapping[str, Any]) -> set:
    return {
        system.get("name")
        for system in _coordinate_systems(data)
        if str(system.get("type", "cartesian")).lower() in _ANGULAR_TYPES
    }


def _check_receiver_coordinates(data: Mapping[str, Any]) -> None:
    angular = _angular_system_names(data)
    acquisition = data.get("Acquisition")
    if not isinstance(acquisition, dict) or not angular:
        return
    for group in acquisition.get("receiver_groups") or []:
        coordinates = group.get("coordinates") if isinstance(group, dict) else None
        if (
            isinstance(coordinates, dict)
            and coordinates.get("system") in angular
            and not coordinates.get("units")
        ):
            raise LegacyUnitsError(
                f"Receiver group {group.get('name')!r} was saved before default "
                f"units with bare coordinates in the angular system "
                f"{coordinates['system']!r}; their lengths and angles cannot be "
                "told apart. Add units to them in the simulation file and load "
                "it again."
            )


def migrate_legacy_simulation(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a copy of a pre-default-units payload with its SI fields tagged.

    Raises:
        LegacyUnitsError: If a bare value's units cannot be determined.
    """

    migrated = copy.deepcopy(dict(data))
    for system in _coordinate_systems(migrated):
        _migrate_coordinate_system(system)
    _check_receiver_coordinates(migrated)
    model = migrated.get("Model")
    if isinstance(model, dict):
        for borehole in model.get("boreholes") or []:
            if isinstance(borehole, dict):
                _migrate_borehole(borehole)
    return migrated


def legacy_unit_defaults() -> Dict[str, str]:
    """Return the defaults a simulation saved before default units reads in."""

    return dict(LEGACY_DEFAULT_UNITS)
