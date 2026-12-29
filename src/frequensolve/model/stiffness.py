"""Elastic stiffness and material frames for layered and Earth models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from frequensolve._property_names import canonical_property_name
from frequensolve.units import Q_

_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_INDEX = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
_FULL = {f"c{i + 1}{j + 1}" for i in range(6) for j in range(i, 6)}
_ORTHO = {name for name in _FULL if name[1] == name[2] or name[2] <= "3"}


@dataclass(frozen=True)
class Orientation:
    """Material orientation, using the solver's azimuth convention.

    Tilt takes local +z towards +x. Azimuth rotates about global +z
    (clockwise by default). Roll is right-handed about the tilted axis.
    Bare angles use project units. Use angle quantities for explicit units
    or supply spatial properties.
    """

    azimuth: Any = 0
    tilt: Any = 0
    roll: Any = 0


class Stiffness:
    """Convert an elastic tensor to named coefficients for a properties mapping.

    Matrices use engineering shear strains and order xx, yy, zz, yz, xz, xy.
    Bare tensors without explicit units use the normal SDK pressure default.
    """

    @staticmethod
    def from_voigt(C: Any, *, units: str | None = None) -> dict[str, Any]:
        """Unpack a symmetric positive definite 6 by 6 stiffness matrix."""
        values, units = _array(C, units)
        if values.shape != (6, 6):
            raise ValueError("Expected a 6 by 6 Voigt matrix")
        if not np.allclose(values, values.T, rtol=1e-10, atol=0):
            raise ValueError("Voigt matrix must be symmetric")
        try:
            np.linalg.cholesky(values)
        except np.linalg.LinAlgError as error:
            raise ValueError("Stiffness must be positive definite") from error
        return {
            f"c{i + 1}{j + 1}": (
                float(values[i, j]) if units is None else Q_(float(values[i, j]), units)
            )
            for i in range(6)
            for j in range(i, 6)
        }

    @staticmethod
    def from_tensor(C: Any, *, units: str | None = None) -> dict[str, Any]:
        """Unpack C[i,j,k,l] with both minor symmetries and major symmetry."""
        values, units = _array(C, units)
        if values.shape != (3, 3, 3, 3):
            raise ValueError("Expected a 3 by 3 by 3 by 3 stiffness tensor")
        matrix = np.array([[values[i, j, k, l] for k, l in _PAIRS] for i, j in _PAIRS])
        if not np.allclose(
            values, matrix[_INDEX[:, :, None, None], _INDEX], rtol=1e-10, atol=0
        ):
            raise ValueError("Stiffness tensor must have both minor symmetries")
        return Stiffness.from_voigt(matrix, units=units)


def _array(C: Any, units: str | None) -> tuple[np.ndarray, str | None]:
    if hasattr(C, "magnitude"):
        if units is not None:
            C = C.to(units)
        units, C = str(C.units), C.magnitude
    if units is not None:
        Q_(1, units).to("Pa")
    if np.iscomplexobj(C):
        raise ValueError("Use real elastic stiffnesses")
    array = np.asarray(C, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError("Stiffness must be finite")
    return array, units


def material_properties(
    physics: str | None,
    properties: Mapping[str, Any] | None,
    orientation: Orientation | str | None,
) -> dict[str, Any]:
    """Expand convenience inputs before the normal property and units handling."""
    props = dict(properties or {})
    kind = (physics or "").lower()
    direct = kind in {"elastic:orthorhombic", "elastic:anisotropic"}
    if "stiffness" in props and direct:
        tensor = props.pop("stiffness")
        if {k.lower() for k in props} & _FULL:
            raise ValueError("Use either stiffness or named cIJ coefficients")
        if isinstance(tensor, Mapping) and "value" in tensor:
            tensor = Q_(tensor["value"], tensor.get("units", "GPa"))
        if isinstance(tensor, Mapping):
            props.update(tensor)
        elif np.shape(tensor) == (6, 6):
            props.update(Stiffness.from_voigt(tensor))
        else:
            props.update(Stiffness.from_tensor(tensor))
    if kind == "elastic:orthorhombic":
        # Direct arrays and unpacked Stiffness mappings both include structural zeros.
        for key in _FULL - _ORTHO:
            if (
                key in props
                and np.isscalar(getattr(props[key], "magnitude", props[key]))
                and props[key] == 0
            ):
                del props[key]
    names = {canonical_property_name(k) for k in props}
    if direct:
        required = _ORTHO if kind.endswith(":orthorhombic") else _FULL
        missing = (required | {"rho"}) - names
        if missing:
            raise ValueError(f"{physics} requires {', '.join(sorted(missing))}")
        extra = names & (
            {
                "vp",
                "vs",
                "sp",
                "ss",
                "k",
                "kp",
                "ks",
                "lambda",
                "mu",
                "epsilon",
                "delta",
                "gamma",
                "qp",
                "qs",
            }
            | (_FULL - required)
        )
        if extra:
            raise ValueError(f"{physics} cannot use {', '.join(sorted(extra))}")
    if orientation is None:
        return props
    if not direct and not (
        kind in {"elastic:tti", "elastic", ""} and "epsilon" in names
    ):
        raise ValueError(
            "Orientation requires a stiffness tensor or tilted TI properties"
        )
    if names & {"theta", "phi", "roll", "radial_axis"}:
        raise ValueError("Use orientation or individual angle properties, not both")
    if isinstance(orientation, Orientation):
        props.update(theta=orientation.tilt, phi=orientation.azimuth)
        if direct:
            props["roll"] = orientation.roll
        elif not isinstance(orientation.roll, (int, float)) or orientation.roll != 0:
            raise ValueError("Roll is redundant for transverse isotropy")
    elif isinstance(orientation, str) and orientation == "radial":
        props["radial_axis"] = 1
    else:
        raise ValueError("Expected an Orientation or 'radial'")
    return props


def pack_stiffness(properties: dict[str, Any], rank: int, physics: str) -> None:
    """Preserve tensor inputs on the wire, unless a component became a field or control."""
    matrix = np.zeros((6, 6))
    keys = _ORTHO if physics.endswith(":orthorhombic") else _FULL
    if any(k in properties for k in _FULL - keys):
        return
    for name in keys:
        prop = properties.get(name)
        if (
            not isinstance(prop, dict)
            or set(prop) != {"units", "value"}
            or not np.isscalar(prop["value"])
        ):
            return
        i, j = int(name[1]) - 1, int(name[2]) - 1
        matrix[i, j] = matrix[j, i] = (
            Q_(prop["value"], prop["units"]).to("Pa").magnitude
        )
    for name in keys:
        del properties[name]
    value = matrix if rank == 2 else matrix[_INDEX[:, :, None, None], _INDEX]
    properties["stiffness"] = dict(value=value.tolist(), units="Pa")
