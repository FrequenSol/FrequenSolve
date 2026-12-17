"""Transient FWI support by route, physics and boundary, keyed off the solver catalog.

Sauce builds list ``imaging.transient.fwi.<route>.<physics>`` (route
``implicit`` or ``explicit``; physics ``acoustic``, ``elastic`` or ``coupled``)
for fixed and free boundaries, and the same ID with suffix ``.pml`` for PML
layers. The entries do not list time schemes; with a PML the solver supports
``central_difference`` and RK4 on explicit clocks (coupled:
``central_difference`` only), Newmark or generalized-alpha with
``rho_infinity=1`` on implicit clocks, and acoustic Gauss and Radau. Builds that
list none of these entries keep the earlier limits: acoustic or elastic physics,
and a PML only on implicit acoustic Newmark, Gauss or Radau clocks. Every PML
needs a fixed outer termination (``"pml:fixed"``).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

FWI_CAPABILITY = "imaging.transient.fwi"
#: Catalog IDs of native misfit settings beyond the waveform comparison.
MISFIT_CAPABILITIES = {
    ("comparison", "wasserstein"): "imaging.transient.wasserstein",
    ("comparison", "focusing"): "imaging.transient.focusing",
    (
        "transport_density",
        "signed_energy",
    ): "imaging.transient.wasserstein.signed_energy",
}
ROUTES = ("implicit", "explicit")
PHYSICS = ("acoustic", "elastic", "coupled")
_WALLS = "'fixed' walls far enough away that their reflections miss the record"
_EXAMPLE = {"implicit": "newmark", "explicit": "central_difference"}


def fwi_capability(route: str, physics: str, pml: bool = False) -> str:
    """Return the catalog ID of transient FWI on ``route`` for ``physics``."""

    return f"{FWI_CAPABILITY}.{route}.{physics}" + (".pml" if pml else "")


def lists_fwi_support(report: Any) -> bool:
    """Return whether ``report`` lists any ``imaging.transient.fwi.*`` entry."""

    return report is not None and any(
        report.supports(fwi_capability(route, physics, pml))
        for route in ROUTES
        for physics in PHYSICS
        for pml in (False, True)
    )


def transient_fwi_support(
    simulation: Any, time: Any, report: Any
) -> Tuple[List[str], List[str]]:
    """Return the errors and warnings of the physics, boundaries and clock.

    ``report`` is the solver catalog (a ``SolverCapabilities``), or ``None``
    when it is unknown: the solver is then assumed to list the entries, and a
    warning names the entry that a setup beyond the earlier limits needs.
    """

    from frequensolve.simulation.time import _EXPLICIT_SCHEMES

    physics = str(getattr(simulation, "physics", "") or "")
    axisymmetric = bool(getattr(simulation, "axisymmetric", False))
    if physics not in PHYSICS or axisymmetric:
        name = getattr(simulation, "name", None)
        owner = f"simulation {name!r} uses" if name else "the simulation uses"
        return [
            "transient FWI requires Cartesian acoustic, elastic or coupled physics "
            f"({owner} {physics!r}{', axisymmetric' if axisymmetric else ''})"
        ], []
    route = "explicit" if time.scheme in _EXPLICIT_SCHEMES else "implicit"
    entries = _entries(simulation)
    pml = any(
        condition.split(":", 1)[0] == "pml"
        for _, conditions in entries
        for condition in conditions
    )
    legacy = report is not None and not lists_fwi_support(report)
    errors = _errors(entries, time, physics, route, pml, report, legacy)
    warnings: List[str] = []
    solver = getattr(simulation, "solver", None)
    if getattr(solver, "execution", "auto") == "gpu":
        operation = f"{FWI_CAPABILITY}.{route}.gpu"
        if time.scheme in {"gauss", "radau"}:
            operation += ".collocation"
        message = f"GPU {route} transient FWI needs a solver advertising {operation}"
        if route == "explicit" and time.scheme not in {
            "central_difference",
            "central_difference4",
        }:
            errors.append(
                "Explicit GPU transient FWI requires central_difference or central_difference4"
            )
        elif report is None:
            warnings.append(message)
        elif not report.supports(operation):
            errors.append(message)
    if (
        report is None
        and not errors
        and _errors(entries, time, physics, route, pml, None, True)
    ):
        warnings.append(
            f"{_setup(route, physics, pml)} needs a Sauce build that advertises "
            f"{fwi_capability(route, physics, pml)}"
        )
    return errors, warnings


def transient_misfit_support(misfit: Any, report: Any) -> List[str]:
    """Return why the solver catalog ``report`` cannot evaluate ``misfit``."""

    if report is None or not misfit:
        return []
    return [
        f"misfit {key}={value!r} needs a Sauce build that advertises "
        f"{capability}; update Sauce"
        for (key, value), capability in MISFIT_CAPABILITIES.items()
        if misfit.get(key) == value and not report.supports(capability)
    ]


def _entries(simulation: Any) -> List[Tuple[str, List[str]]]:
    entries = []
    for bc in getattr(simulation, "BCs", None) or []:
        label = (
            f"boundary condition {bc.name!r}"
            if getattr(bc, "name", None)
            else f"boundaries {list(bc.boundaries)}"
        )
        conditions = [str(c).strip().lower() for c in (bc.conditions or [])]
        entries.append((label, conditions))
    return entries


def _setup(route: str, physics: str, pml: bool) -> str:
    return f"{route} {physics} transient FWI" + (" with a PML" if pml else "")


def _errors(
    entries: List[Tuple[str, List[str]]],
    time: Any,
    physics: str,
    route: str,
    pml: bool,
    report: Any,
    legacy: bool,
) -> List[str]:
    capability = fwi_capability(route, physics, pml)
    if legacy and physics == "coupled":
        return [
            f"{_setup(route, physics, pml)} needs a Sauce build that advertises "
            f"{capability}; update Sauce"
        ]
    errors: List[str] = []
    if (
        report is not None
        and not legacy
        and not pml
        and not report.supports(capability)
    ):
        errors.append(
            f"{_setup(route, physics, pml)} needs a Sauce build that advertises "
            f"{capability}; {_alternatives(report, route, physics, pml)}"
        )
    blocked = _pml_obstacle(time, physics, route, report, legacy)
    for label, conditions in entries:
        if len(conditions) != 1:
            errors.append(
                f"transient FWI needs one condition per boundary entry; {label} "
                f"combines {conditions}"
            )
            continue
        condition = conditions[0]
        kind = condition.split(":", 1)[0]
        if condition in {"fixed", "free"}:
            continue
        if kind == "pml" and blocked is not None:
            what, fix = blocked
            errors.append(f"{what}; {label} uses {condition!r}: {fix}")
        elif kind == "pml" and condition != "pml:fixed":
            errors.append(
                f"transient FWI needs a PML with a fixed outer termination; {label} "
                f"uses {condition!r} (impedance by default): use "
                "fs.BoundaryCondition(boundaries=..., conditions=['pml:fixed'])"
            )
        elif kind == "sponge":
            errors.append(
                f"transient FWI does not support sponge layers; {label} uses "
                f"{condition!r}: use "
                + ("conditions=['pml:fixed']" if blocked is None else _WALLS)
            )
        elif kind != "pml":
            errors.append(
                "transient FWI supports fixed, free"
                + (" and 'pml:fixed'" if blocked is None else "")
                + f" boundaries; {label} uses {condition!r}"
            )
    return errors


def _pml_obstacle(
    time: Any, physics: str, route: str, report: Any, legacy: bool
) -> Optional[Tuple[str, str]]:
    """Return why this clock takes no PML (and what works instead), else ``None``."""

    scheme = time.scheme
    capability = fwi_capability(route, physics, True)
    needs = f"needs a Sauce build that advertises {capability}"
    if legacy:
        if route == "explicit":
            fix = f"update Sauce or replace it by {_WALLS}"
            if physics == "acoustic":
                fix += (
                    ", or use an implicit clock (e.g. scheme='newmark') with "
                    "conditions=['pml:fixed']"
                )
            return f"{_setup(route, physics, True)} {needs}", fix
        if physics == "elastic":
            return (
                f"{_setup(route, physics, True)} {needs}",
                f"update Sauce or replace it by {_WALLS}",
            )
        if scheme == "generalized_alpha":
            return (
                f"{_setup(route, physics, True)} and scheme='generalized_alpha' "
                f"{needs}",
                "use scheme='newmark' (or a Gauss/Radau scheme) with the PML, or "
                "update Sauce",
            )
        return None
    if scheme == "central_difference4":
        return (
            "transient FWI with a PML runs scheme='central_difference' on centered "
            "clocks, not 'central_difference4'",
            "use scheme='central_difference'",
        )
    if scheme == "imex4":
        return (
            "transient FWI has no PML adjoint for scheme='imex4'",
            "use scheme='rk4' or 'central_difference'",
        )
    if scheme == "rk4" and physics == "coupled":
        return (
            "coupled transient FWI has no PML adjoint for scheme='rk4'",
            "use scheme='central_difference'",
        )
    if scheme == "generalized_alpha" and float(time.rho_infinity) < 1:
        return (
            "transient FWI with a PML needs rho_infinity=1 for "
            f"scheme='generalized_alpha' (it is {float(time.rho_infinity):g})",
            "set rho_infinity=1.0 or use scheme='newmark'",
        )
    if scheme in {"gauss", "radau"} and physics != "acoustic":
        return (
            f"{physics} transient FWI has no PML adjoint for scheme={scheme!r}",
            "use scheme='newmark'",
        )
    if report is not None and not report.supports(capability):
        return (
            f"{_setup(route, physics, True)} {needs}",
            _alternatives(report, route, physics, True),
        )
    return None


def _alternatives(report: Any, route: str, physics: str, pml: bool) -> str:
    options = []
    if pml and report.supports(fwi_capability(route, physics)):
        options.append(f"replace the PML by {_WALLS}")
    other = "explicit" if route == "implicit" else "implicit"
    if report.supports(fwi_capability(other, physics, pml)):
        options.append(f"use an {other} clock (e.g. scheme={_EXAMPLE[other]!r})")
    options.append("update Sauce")
    return ", ".join(options[:-1]) + (" or " if len(options) > 1 else "") + options[-1]
