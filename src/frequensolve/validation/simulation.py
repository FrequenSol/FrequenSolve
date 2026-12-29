"""Simulation, model, mesh, and acquisition validation helpers."""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import h5py
import numpy as np

from frequensolve.mesh.mesh_generators import BaseMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.model.property import Property, canonical_property_name
from frequensolve.seismic.receivers import (
    CoordsArray,
    CoordsFromFile,
    CoordsGrid,
    CoordsSurfaceCarpet,
    EncodedReceiver,
    ReceiverArray,
    ReceiverGroup,
)
from frequensolve.seismic.sources import _EM_SOURCE_KINDS
from frequensolve.units import unit_expression
from frequensolve.util.physics import canonical_dimension, canonical_physics

from .geometry import (
    _coordinate_units_and_system,
    _coordinates_to_array,
    _coords_array_axes,
    _coords_file,
    _default_coordinate_axes,
    _default_length_units,
    _validate_bounds,
    _validate_coordinate_systems,
    _validate_coordinate_value_metadata,
    _validate_direction,
    _validate_points,
    _validate_system_reference,
    _validate_unit_config,
    _validate_units,
    _ValidationContext,
)
from .outputs import _validate_field
from .report import ValidationReport

_SOURCE_KINDS = {
    "scalar",
    "force",
    "vector",
    "tensor",
    "monopole",
    "dipole",
    "volume_injection",
    "pressure_monopole",
    "isotropic_moment",
}
_PROPERTY_SPACE_SCHEMA = "fs-property-space-3"


def _length_units(ctx: Any) -> str:
    """Return the simulation's default length, resolved like an export."""

    from frequensolve.units import default_units

    return _default_length_units(ctx) or default_units("length")


def _validate_simulation(ctx: _ValidationContext) -> None:
    simulation = ctx.simulation
    _validate_simulation_identity(simulation, ctx.report)
    _validate_formulation(simulation, ctx.report, workflow=ctx.workflow)
    _validate_helmholtz_projection(simulation, ctx.report)
    _validate_coordinate_systems(ctx)
    _validate_unit_config(getattr(simulation, "units", None), ctx.report)
    _validate_model(getattr(simulation, "model", None), ctx)
    _validate_mesh(getattr(simulation, "mesh", None), ctx)
    _validate_axisymmetric_boundary_conditions(simulation, ctx)
    _validate_acquisition(getattr(simulation, "acquisition", None), ctx)


def _validate_simulation_identity(simulation: Any, report: ValidationReport) -> None:
    name = getattr(simulation, "name", None)
    if not name:
        report.error("simulation.name.missing", "Simulation requires a non-empty name.")

    physics = getattr(simulation, "physics", None)
    if physics is None:
        report.error("simulation.physics.missing", "Simulation requires physics.")
    else:
        try:
            canonical_physics(str(physics))
        except ValueError as exc:
            report.error(
                "simulation.physics.unsupported",
                str(exc),
                path="physics",
            )

    dimension = getattr(simulation, "dimension", None)
    if dimension is None:
        report.error("simulation.dimension.missing", "Simulation requires dimension.")
    else:
        try:
            canonical_dimension(dimension)
        except ValueError as exc:
            report.error(
                "simulation.dimension.unsupported",
                str(exc),
                path="dimension",
            )


def _validate_formulation(
    simulation: Any, report: ValidationReport, *, workflow: Optional[str] = None
) -> None:
    discretization = getattr(simulation, "discretization", None)
    settings = getattr(discretization, "extra", {}) or {}
    method = str(settings.get("method", "DPG")).strip().lower()
    if method != "galerkin":
        return

    physics = str(getattr(simulation, "physics", ""))
    supported = {
        "acoustic",
        "acoustic_axisym",
        "elastic",
        "elastic_axisym",
        "coupled",
        "coupled_axisym",
    }
    if workflow in {None, "mesh", "transient", "forward"}:
        supported.add("anisotropic_acoustic")
    if workflow in {None, "mesh", "transient"}:
        supported |= {
            "poroelastic",
            "poroelastic_axisym",
            "coupled_aep",
            "coupled_aep_axisym",
        }
    if physics not in supported:
        report.error(
            "discretization.incompatible",
            f"The discretization override is incompatible with physics {physics!r}.",
            path="discretization",
            hint="Remove the override to use the default discretization.",
        )

    # With the default Solver/solver "auto" the backend selects MUMPS and a
    # single grid for frequency-domain Galerkin. Authoring a Galerkin job
    # therefore needs no grid-count override.


def _validate_helmholtz_projection(simulation: Any, report: ValidationReport) -> None:
    """Reject Cartesian stream-potential projection for cylindrical physics."""
    physics = str(getattr(simulation, "physics", ""))
    axisymmetric = getattr(simulation, "axisymmetric", False) or "axisym" in physics
    projection = (getattr(simulation, "extra", {}) or {}).get(
        "helmholtz_projection", {}
    )
    if not axisymmetric or not isinstance(projection, Mapping):
        return
    if str(projection.get("s_projection", "complement")).lower() != "complement":
        report.error(
            "helmholtz.axisymmetric.s_projection.unsupported",
            "Axisymmetric Helmholtz decomposition requires s_projection='complement'.",
            path="helmholtz_projection.s_projection",
        )


def _validate_model(model: Any, ctx: _ValidationContext) -> None:
    if model is None:
        ctx.report.warning(
            "model.missing",
            "Simulation has no model attached.",
            path="model",
        )
        return

    model_dim = getattr(model, "dimension", 0)
    if model_dim not in {0, ctx.dimension}:
        ctx.report.error(
            "model.dimension.mismatch",
            f"Model dimension {model_dim!r} does not match simulation model "
            f"dimension {ctx.dimension}.",
            path="model.dimension",
        )

    for index, surface in enumerate(getattr(model, "surfaces", []) or []):
        if not getattr(surface, "is_reduced", False):
            continue
        path = f"model.surfaces[{index}].fracture_model"
        if ctx.workflow not in {None, "mesh", "transient"}:
            ctx.report.error(
                "model.fracture.solve.unsupported",
                "Reduced fracture seismic solves require the transient workflow.",
                path=path,
            )

    attenuation = getattr(model, "attenuation_model", None)
    if (
        isinstance(attenuation, str)
        and attenuation.strip().casefold() == "gsls"
        and ctx.workflow not in {None, "mesh", "transient"}
        and not (
            ctx.workflow == "forward"
            and getattr(ctx.simulation, "physics", None) == "anisotropic_acoustic"
        )
    ):
        ctx.report.error(
            "model.attenuation.gsls.unsupported",
            "For this workflow and physics, gsls is transient-only; use kjartansson "
            "for frequency-domain workflows.",
            path="model.attenuation_model",
            hint="Use TransientJob for gsls, or set attenuation_model='kjartansson'.",
        )
    law = attenuation.strip().casefold() if isinstance(attenuation, str) else None
    if ctx.workflow == "transient" and (
        law == "kjartansson"
        or (
            # An unset law with attenuation settings selects the solver default.
            law is None
            and (
                getattr(model, "reference_frequency", None) is not None
                or getattr(model, "_attenuation_extra", None)
            )
        )
    ):
        ctx.report.warning(
            "model.attenuation.ignored",
            "Kjartansson attenuation applies to frequency-domain jobs; this "
            "transient job runs without attenuation.",
            path="model.attenuation_model",
            hint="For transient attenuation, set model.attenuation = "
            "fs.AttenuationConfig('gsls', f_min=..., f_max=...) "
            "with a band containing the reference frequency (10 Hz unless "
            "f_ref is set). Set attenuation_model='none' to "
            "silence this notice.",
        )

    seen_ids: set[int] = set()
    for index, subdomain in enumerate(getattr(model, "subdomains", []) or []):
        sub_path = f"model.subdomains[{index}]"
        mesh_block_id = getattr(subdomain, "mesh_block_id", None)
        if mesh_block_id is not None and mesh_block_id >= 0:
            if mesh_block_id in seen_ids:
                ctx.report.error(
                    "model.subdomain.mesh_block_id.duplicate",
                    f"Mesh block id {mesh_block_id} is used more than once.",
                    path=f"{sub_path}.mesh_block_id",
                )
            seen_ids.add(mesh_block_id)
        _validate_property_map(getattr(subdomain, "properties", {}), sub_path, ctx)
        _validate_parameter_space(subdomain, sub_path, ctx)
        _validate_anisotropy_set(subdomain, sub_path, ctx)
    _validate_property_space_artifacts(model, ctx)


# Moduli/velocity spaces of Sauce's acoustic and isotropic elastic
# parameterizations (problems/Physics/{Acoustic,Elastic}/physics.f90). Every
# accepted set takes its names from one space and forbids the other spaces'.
_PARAMETER_SPACES = {
    "acoustic": ({"vp"}, {"sp"}, {"k"}, {"beta"}),
    "elastic": (
        {"vp", "vs"},
        {"sp", "ss"},
        {"k", "ks"},
        {"kp", "ks"},
        {"lambda", "mu"},
    ),
}


def _parameter_family(physics: Any) -> Optional[str]:
    name = str(physics or "").casefold()
    if name in {"acoustic", "acoustic_axisym"}:
        return "acoustic"
    if name == "elastic" or name.startswith("elastic_"):
        return "elastic"
    return None


def _validate_parameter_space(
    subdomain: Any, path: str, ctx: _ValidationContext
) -> None:
    """Reject material properties that mix parameter spaces, which no solver set accepts."""

    family = _parameter_family(
        getattr(subdomain, "physics", None) or getattr(ctx.simulation, "physics", None)
    )
    if family is None:
        return
    spaces = _PARAMETER_SPACES[family]
    known = set().union(*spaces)
    names = {
        canonical_property_name(name)
        for name in (getattr(subdomain, "properties", None) or {})
    }
    used = names & known
    if used and not any(used <= space for space in spaces):
        accepted = ", ".join("+".join(sorted(space)) + "+rho" for space in spaces)
        ctx.report.error(
            "model.property_set.mixed",
            f"{family.capitalize()} material properties {sorted(used)} mix "
            "parameterizations; the solver accepts one of: "
            f"{accepted}.",
            path=f"{path}.properties",
            hint="Give the material in a single parameterization, for example "
            "vp, vs and rho.",
        )


# Sauce's transversely isotropic material sets. Elastic VTI/TTI/HTI require
# epsilon (gamma, delta optional; phi with TTI/HTI, theta with TTI); a layer
# without epsilon matches elastic:iso, which drops the other keys, and the
# axisymmetric elastic families register no anisotropic set at all
# (problems/Physics/Elastic/physics.f90). Anisotropic acoustics requires
# epsilon and delta together with epsilon > delta >= -0.5; both zero is an
# isotropic layer (problems/Physics/Acoustic/Transient/ti_physics.f90).
_ELASTIC_ANISOTROPY_KEYS = ("epsilon", "gamma", "delta", "phi", "theta")


def _scalar_property(value: Any) -> Optional[float]:
    """Return a constant property's value, or None for fields and expressions."""

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if getattr(value, "expression", None) is not None:
        return None
    if getattr(value, "file_path", None) is not None:
        return None
    data = getattr(value, "darr", None)
    if data is None or getattr(data, "ndim", None) != 0:
        return None
    try:
        return float(data) * float(getattr(value, "scale", 1.0))
    except (TypeError, ValueError):
        return None


def _validate_anisotropy_set(
    subdomain: Any, path: str, ctx: _ValidationContext
) -> None:
    """Check Thomsen and tilt keys against the anisotropic sets the solver accepts.

    Keys the selected physics merely ignores stay valid, so one model file
    serves acoustic and elastic runs; a notice names keys that would make an
    elastic layer look anisotropic while it runs isotropic.
    """

    simulation_physics = str(getattr(ctx.simulation, "physics", None) or "")
    physics = str(getattr(subdomain, "physics", None) or simulation_physics).casefold()
    properties = {
        canonical_property_name(name): value
        for name, value in (getattr(subdomain, "properties", None) or {}).items()
    }
    prop_path = f"{path}.properties"
    if physics == "anisotropic_acoustic":
        _validate_ti_acoustic_set(properties, prop_path, ctx)
        return
    if _parameter_family(physics) != "elastic":
        return
    given = [name for name in _ELASTIC_ANISOTROPY_KEYS if name in properties]
    if not given:
        return
    if "axisym" in physics or "axisym" in simulation_physics.casefold():
        ctx.report.warning(
            "model.anisotropy.ignored",
            f"Axisymmetric elastic physics is isotropic; {given} are ignored.",
            path=prop_path,
            hint="Use a 2D or 3D elastic simulation for anisotropic layers.",
        )
    elif "epsilon" not in properties:
        ctx.report.warning(
            "model.anisotropy.ignored",
            f"Elastic layer gives {given} without epsilon, so it runs isotropic "
            "and ignores them; VTI, TTI and HTI layers require epsilon.",
            path=prop_path,
            hint="Add epsilon (0 for no P anisotropy) to make the layer "
            "transversely isotropic.",
        )


def _validate_ti_acoustic_set(
    properties: Mapping[str, Any], path: str, ctx: _ValidationContext
) -> None:
    has_epsilon, has_delta = "epsilon" in properties, "delta" in properties
    if has_epsilon != has_delta:
        given, missing = ("epsilon", "delta") if has_epsilon else ("delta", "epsilon")
        ctx.report.error(
            "model.anisotropy.incomplete",
            f"Anisotropic acoustic layer gives {given} without {missing}; the "
            "solver requires both.",
            path=f"{path}.{missing}",
            hint="Give epsilon and delta together (epsilon > delta), or omit "
            "both for an isotropic layer.",
        )
        return
    if not has_epsilon:
        return
    epsilon = _scalar_property(properties["epsilon"])
    delta = _scalar_property(properties["delta"])
    if epsilon is None or delta is None or epsilon == delta == 0.0:
        return
    if not epsilon > delta >= -0.5:
        kind = "elliptic" if epsilon == delta else "not transversely isotropic"
        ctx.report.error(
            "model.anisotropy.invalid",
            f"Anisotropic acoustic layer with epsilon = {epsilon:g} and delta = "
            f"{delta:g} is {kind}; the solver requires epsilon > delta >= -0.5.",
            path=path,
            hint="Use epsilon > delta, or set both to 0 (or omit both) for an "
            "isotropic layer.",
        )


def _validate_property_space_artifacts(model: Any, ctx: _ValidationContext) -> None:
    """Reject existing artifacts that Sauce cannot stage, before queue wait."""

    for name, space in (getattr(model, "property_spaces", None) or {}).items():
        declared = _resolve_project_file(getattr(space, "artifact", None), ctx)
        if declared is None:
            continue
        # Sauce reuses the declared file; otherwise a job-sized generated mesh
        # selects the mesh-keyed sibling <stem>.<16 hex digits>.h5.
        if declared.is_file():
            candidates = [declared]
        else:
            keyed = re.compile(rf"{re.escape(declared.stem)}\.[0-9a-f]{{16}}\.h5")
            try:
                siblings = declared.parent.glob(f"{glob.escape(declared.stem)}.*.h5")
                candidates = sorted(p for p in siblings if keyed.fullmatch(p.name))
            except OSError:
                candidates = []
        for file in candidates:
            schema = _property_space_schema(file)
            if schema == _PROPERTY_SPACE_SCHEMA:
                continue
            found = "no readable schema" if schema is None else f"schema {schema!r}"
            ctx.report.error(
                "model.property_space.artifact.unsupported",
                f"Property space {name!r} artifact {file} has {found}; solver jobs "
                f"stage only {_PROPERTY_SPACE_SCHEMA} artifacts.",
                path=f"model.property_spaces.{name}.artifact",
                hint="Move the artifact aside so the job regenerates the space. "
                "The regenerated basis has a new identity, so control states "
                "saved for the old basis no longer match it. PropertyMesh.read "
                "still reads fs-property-space-1 offline.",
            )


def _property_space_schema(file: Path) -> Optional[str]:
    try:
        with h5py.File(file, "r") as h5:
            value = h5["property_space/schema"][()]
    except (OSError, KeyError):
        return None
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return str(value).rstrip(" \0")


def _validate_property_map(
    properties: Mapping[str, Property],
    path: str,
    ctx: _ValidationContext,
) -> None:
    for name, prop in properties.items():
        prop_path = f"{path}.properties.{canonical_property_name(name)}"
        units = getattr(prop, "units", None)
        if units:
            _validate_units(
                units,
                prop_path,
                ctx.report,
                code="model.property.units.invalid",
            )
        system = getattr(prop, "system", None)
        if system is not None:
            _validate_system_reference(system, f"{prop_path}.system", ctx)
        data = getattr(prop, "darr", None)
        if data is not None:
            for dim in getattr(data, "dims", ()):
                coord = data.coords.get(dim)
                if coord is not None:
                    coord_units = getattr(coord, "attrs", {}).get("units")
                    if coord_units:
                        _validate_units(
                            coord_units,
                            f"{prop_path}.coords.{dim}.units",
                            ctx.report,
                            code="model.property.coordinate_units.invalid",
                        )


def _validate_mesh(mesh: Any, ctx: _ValidationContext) -> None:
    if mesh is None:
        ctx.report.warning("mesh.missing", "Simulation has no mesh attached.")
        return
    if isinstance(mesh, MeshManager):
        generator = mesh.mesh
        if mesh.file is not None and mesh.format is None:
            ctx.report.error(
                "mesh.file.format_missing",
                "Mesh file input requires a format.",
                path="mesh.format",
            )
    elif isinstance(mesh, BaseMeshGenerator):
        generator = mesh
    else:
        ctx.report.error(
            "mesh.type.invalid",
            f"Expected MeshManager or mesh generator, got {type(mesh).__name__}.",
            path="mesh",
        )
        return

    if isinstance(mesh, MeshManager):
        _validate_surface_grading_references(mesh, ctx)
    if generator is None:
        return
    system = getattr(generator, "system", None)
    if system is not None:
        _validate_system_reference(system, "mesh.generator.system", ctx)
        if str(system) not in {"", "None", "global"}:
            ctx.report.error(
                "mesh.generator.system.non_global",
                f"Mesh generator bounds are in coordinate system {str(system)!r}; "
                "the solver reads them as a box in the global frame.",
                path="mesh.generator.system",
                hint="Give l_bound/u_bound in the global system.",
            )
    units = getattr(generator, "units", None)
    if units is not None:
        _validate_units(
            units,
            "mesh.generator.units",
            ctx.report,
            code="mesh.generator.units.invalid",
        )
    lower = getattr(generator, "l_bound", None)
    upper = getattr(generator, "u_bound", None)
    if (lower is None) ^ (upper is None):
        ctx.report.error(
            "mesh.generator.bounds.incomplete",
            "Mesh generator requires both l_bound and u_bound.",
            path="mesh.generator",
        )


def _validate_surface_grading_references(
    mesh: MeshManager, ctx: _ValidationContext
) -> None:
    """Reject a bare borehole surface name that several boreholes share."""

    from frequensolve.model.layered.borehole import resolve_surface_reference

    adapt = getattr(mesh, "adapt", None)
    model = getattr(ctx.simulation, "model", None)
    for index, grading in enumerate(getattr(adapt, "surface_gradings", None) or []):
        surface = getattr(grading, "surface", None)
        if not isinstance(surface, str):
            continue
        resolved, candidates = resolve_surface_reference(model, surface)
        if len(candidates) > 1 and resolved == surface:
            ctx.report.error(
                "mesh.surface_grading.surface.ambiguous",
                f"Surface grading {surface!r} names a surface of more than one "
                "borehole.",
                path=f"mesh.adapt.surface_gradings[{index}].surface",
                hint=f"Grade one of {', '.join(candidates)}.",
            )


def _validate_axisymmetric_boundary_conditions(
    simulation: Any,
    ctx: _ValidationContext,
) -> None:
    if not getattr(simulation, "axisymmetric", False):
        return

    generic_symmetry_path = None
    has_axis_condition = False
    for bc_index, boundary_condition in enumerate(getattr(simulation, "BCs", []) or []):
        if "x_min" not in (getattr(boundary_condition, "boundaries", []) or []):
            continue
        for condition_index, condition in enumerate(
            getattr(boundary_condition, "conditions", []) or []
        ):
            condition = str(condition).strip().lower()
            if condition in {"axis", "symmetric_r"}:
                has_axis_condition = True
            elif condition == "symmetric" and generic_symmetry_path is None:
                generic_symmetry_path = f"BCs[{bc_index}].conditions[{condition_index}]"

    if generic_symmetry_path is None or has_axis_condition:
        return

    domain = ctx.domain
    if domain is None or not domain.axes or domain.lower.size == 0:
        return
    if domain.axes[0] not in {"r", "x"} or float(domain.lower[0]) != 0.0:
        return

    ctx.report.error(
        "boundary.axisymmetric.symmetric.invalid",
        "The 'symmetric' condition does not impose full axis regularity "
        "at r = 0 for an axisymmetric simulation.",
        path=generic_symmetry_path,
        hint="Use 'symmetric_r' (or the equivalent 'axis') on x_min.",
    )


def _validate_acquisition(acquisition: Any, ctx: _ValidationContext) -> None:
    if acquisition is None:
        ctx.report.warning(
            "acquisition.missing",
            "Simulation has no acquisition attached.",
            path="acquisition",
        )
        return

    source_geometry = getattr(acquisition, "source_geometry", None)
    receiver_groups = list(getattr(acquisition, "receiver_groups", []) or [])
    receiver_names = [getattr(group, "name", None) for group in receiver_groups]
    if len(receiver_names) != len(set(receiver_names)):
        ctx.report.error(
            "acquisition.receiver_groups.names.duplicate",
            "Receiver group names must be unique.",
            path="acquisition.receiver_groups",
        )
    surveys = list(getattr(acquisition, "surveys", []) or [])
    survey_names = [getattr(survey, "name", None) for survey in surveys]
    if len(survey_names) != len(set(survey_names)):
        ctx.report.error(
            "acquisition.surveys.names.duplicate",
            "Survey names must be unique.",
            path="acquisition.surveys",
        )
    known_surveys = {name for name in survey_names if name}
    for index, group in enumerate(receiver_groups):
        survey = getattr(group, "survey", None)
        if survey is not None and survey not in known_surveys:
            ctx.report.error(
                "acquisition.receiver_group.survey.unknown",
                f"Receiver group references unknown survey {survey!r}.",
                path=f"acquisition.receiver_groups[{index}].sampling.survey",
            )
    if ctx.simulation.physics == "gravity":
        if (
            source_geometry is not None
            or getattr(acquisition, "boundary_loadings", None)
            or any(
                key in acquisition.extra
                for key in ("impedance_sources", "equivalent_sources")
            )
            or ctx.simulation.BCs
        ):
            ctx.report.error(
                "gravity.loading",
                "Free-space gravity uses density alone. Remove sources and boundary conditions.",
            )
    elif source_geometry is None:
        if not getattr(acquisition, "boundary_loadings", None) and not getattr(
            acquisition, "extra", {}
        ).get("impedance_sources"):
            ctx.report.warning(
                "acquisition.sources.missing",
                "Acquisition has no source geometry.",
                path="acquisition.source_geometry",
            )
    else:
        _validate_source_geometry(source_geometry, ctx)
        _validate_source_encoding(
            getattr(acquisition, "source_encoding", None),
            source_geometry,
            ctx,
        )
    for index, group in enumerate(receiver_groups):
        _validate_receiver_group(group, index, ctx)


def _validate_source_geometry(
    geometry: Any,
    ctx: _ValidationContext,
) -> None:
    path = "acquisition.source_geometry"
    kind = getattr(geometry, "kind", None)
    if kind is None:
        ctx.report.error(
            "acquisition.source.kind.missing",
            "Source geometry requires a source kind.",
            path=f"{path}.kind",
        )
    else:
        _validate_source_kind(
            kind, f"{path}.kind", ctx.report, physics=ctx.simulation.physics
        )
        if kind in _EM_SOURCE_KINDS and ctx.simulation.dimension not in (2, 3):
            ctx.report.error(
                "acquisition.source.dimension.unsupported",
                "Maxwell point sources require Cartesian dimension 2 or 3.",
                path=f"{path}.kind",
            )

    _validate_domain_id(getattr(geometry, "domain", None), f"{path}.domain", ctx)

    if getattr(geometry, "units", None) is not None:
        _validate_units(
            geometry.units,
            f"{path}.units",
            ctx.report,
            code="acquisition.source_geometry.units.invalid",
        )
    if getattr(geometry, "system", None) is not None:
        _validate_system_reference(geometry.system, f"{path}.system", ctx)

    defaults = getattr(geometry, "defaults", {}) or {}
    _validate_direction(defaults.get("direction"), f"{path}.defaults.direction", ctx)

    geometry_type = getattr(geometry, "geometry_type", None)
    if geometry_type == "HDF5":
        _validate_hdf5_source_geometry(geometry, path, ctx)
        return
    if geometry_type == "SPSFiles":
        _validate_sps_source_geometry(geometry, path, ctx)
        return
    if geometry_type != "Inline":
        return

    sources = list(getattr(geometry, "sources", []) or [])
    if not sources:
        ctx.report.error(
            "acquisition.sources.empty",
            "Inline source geometry requires at least one source point.",
            path=f"{path}.sources",
        )
        return
    names = (
        geometry.point_names()
        if hasattr(geometry, "point_names")
        else [source.name for source in sources if getattr(source, "name", None)]
    )
    if len(names) != len(set(names)):
        ctx.report.error(
            "acquisition.sources.names.duplicate",
            "Inline source names must be unique.",
            path=f"{path}.sources",
        )
    for index, source in enumerate(sources):
        _validate_source_point(
            source,
            f"{path}.sources[{index}]",
            ctx,
            geometry_kind=kind,
        )


def _validate_source_point(
    source: Any,
    path: str,
    ctx: _ValidationContext,
    *,
    geometry_kind: Any,
) -> None:
    kind = getattr(source, "kind", None)
    if kind is not None:
        _validate_source_kind(
            kind, f"{path}.kind", ctx.report, physics=ctx.simulation.physics
        )

    coordinates = getattr(source, "coordinates", None)
    if coordinates is None:
        ctx.report.error(
            "acquisition.source.coordinates.missing",
            "Source points require coordinates.",
            path=f"{path}.coordinates",
        )
        return

    units, system = _coordinate_units_and_system(coordinates)
    _validate_coordinate_value_metadata(coordinates, f"{path}.coordinates", ctx)
    values = _coordinates_to_array(coordinates)
    _validate_points(
        values,
        path=f"{path}.coordinates",
        ctx=ctx,
        units=units or _length_units(ctx),
        system=system,
    )
    _validate_direction(
        getattr(source, "direction", None),
        f"{path}.direction",
        ctx,
    )


def _validate_source_encoding(
    encoding: Any,
    geometry: Any,
    ctx: _ValidationContext,
) -> None:
    if encoding is None:
        return
    path = "acquisition.source_encoding"
    encoding_type = getattr(encoding, "encoding_type", None)
    if encoding_type not in {
        "Named",
        "JsonDense",
        "FrequencyDense",
        "HDF5Dense",
        "TimeQuadrature",
    }:
        ctx.report.error(
            "acquisition.source_encoding.type.unsupported",
            f"Unsupported source encoding type {encoding_type!r}.",
            path=path,
        )
        return

    point_names = (
        set(geometry.point_names()) if hasattr(geometry, "point_names") else set()
    )
    point_count = getattr(geometry, "point_count", None)
    if encoding_type == "TimeQuadrature":
        _validate_time_quadrature_source_encoding(encoding, point_count, path, ctx)
        return
    fields = list(getattr(encoding, "fields", []) or [])
    if encoding_type == "HDF5Dense":
        _validate_hdf5_source_encoding(encoding, geometry, path, ctx)
        return
    if not fields:
        ctx.report.error(
            "acquisition.source_encoding.fields.empty",
            "Explicit source encoding requires at least one field.",
            path=f"{path}.fields",
        )
        return
    if (
        encoding_type == "Named"
        and getattr(geometry, "geometry_type", None) == "Inline"
    ):
        unnamed = [
            index
            for index, source in enumerate(getattr(geometry, "sources", []) or [])
            if getattr(source, "name", None) is None
        ]
        if unnamed:
            ctx.report.error(
                "acquisition.source_encoding.names.required",
                "Named source encoding requires explicit names for every inline "
                f"physical source point; missing at indices {unnamed}.",
                path="acquisition.source_geometry.sources",
            )
    for index, field_obj in enumerate(fields):
        field_path = f"{path}.fields[{index}]"
        reference_coordinates = getattr(field_obj, "reference_coordinates", None)
        if reference_coordinates is not None:
            _validate_source_reference_coordinates(
                reference_coordinates,
                f"{field_path}.reference_coordinates",
                ctx,
            )
        if encoding_type == "Named":
            for source_name in getattr(field_obj, "terms", {}) or {}:
                if point_names and source_name not in point_names:
                    ctx.report.error(
                        "acquisition.source_encoding.source.unknown",
                        f"Source encoding references unknown source {source_name!r}.",
                        path=f"{field_path}.terms",
                    )
        elif encoding_type == "JsonDense" and point_count is not None:
            authored = getattr(field_obj, "coefficients", None)
            coefficients = [] if authored is None else authored
            if len(coefficients) != point_count:
                ctx.report.error(
                    "acquisition.source_encoding.coefficients.length",
                    "Dense source encoding coefficient count must match the "
                    "number of physical source points.",
                    path=f"{field_path}.coefficients",
                )


def _validate_time_quadrature_source_encoding(
    encoding: Any,
    point_count: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    """Check a compiled moving-load quadrature against Sauce's input contract.

    The constructor already enforces matching finite samples. Sauce evaluates
    the quadrature at each frequency task, so it rejects transient workflows
    and source ids outside the physical source catalog.
    """
    if ctx.workflow == "transient":
        ctx.report.error(
            "acquisition.source_encoding.time_quadrature.workflow",
            "TimeQuadrature source encoding requires a frequency-domain workflow.",
            path=path,
            hint="Transient jobs read source motion from the acquisition directly.",
        )
    if point_count is None:
        return
    try:
        encoding.validate_dense_shape(int(point_count))
    except ValueError as exc:
        ctx.report.error(
            "acquisition.source_encoding.source_ids.out_of_range",
            str(exc),
            path=f"{path}.source_ids",
        )


def _validate_hdf5_source_geometry(
    geometry: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    file_reference = getattr(geometry, "file", None)
    file = _resolve_project_file(file_reference, ctx)
    if not _validate_local_file(
        file,
        authored_absolute=_is_absolute_file_reference(file_reference),
        path=f"{path}.file",
        missing_code="acquisition.source_geometry.file_missing",
        invalid_code="acquisition.source_geometry.file_invalid",
        label="Source-geometry HDF5",
        ctx=ctx,
    ):
        return

    dataset_name = str(getattr(geometry, "dataset", "") or "")
    try:
        with h5py.File(file, "r") as h5:
            dataset = h5.get(dataset_name)
            if not isinstance(dataset, h5py.Dataset):
                ctx.report.error(
                    "acquisition.source_geometry.dataset_missing",
                    "Source-geometry HDF5 dataset does not exist.",
                    path=f"{path}.dataset",
                    hint="Choose an existing coordinate dataset.",
                )
                return
            if dataset.ndim != 2 or dataset.shape[0] < 1:
                ctx.report.error(
                    "acquisition.source_geometry.dataset_shape",
                    "Source-geometry HDF5 dataset must be a non-empty "
                    "two-dimensional coordinate array.",
                    path=f"{path}.dataset",
                    hint="Use shape (source_count, coordinate_dimension).",
                )
                return
            if ctx.dimension and dataset.shape[1] != ctx.dimension:
                ctx.report.error(
                    "acquisition.source_geometry.dimension_mismatch",
                    f"Source-geometry coordinates have dimension "
                    f"{dataset.shape[1]}, but the simulation expects "
                    f"{ctx.dimension}.",
                    path=f"{path}.dataset",
                )
            count = getattr(geometry, "count", None)
            if count is not None and int(count) != dataset.shape[0]:
                ctx.report.error(
                    "acquisition.source_geometry.count_mismatch",
                    "Source-geometry count does not match its HDF5 dataset.",
                    path=f"{path}.count",
                    hint=f"Use count={dataset.shape[0]} or omit count.",
                )
            _validate_hdf5_coordinate_values(
                dataset,
                path=f"{path}.dataset",
                ctx=ctx,
                units=(
                    unit_expression(geometry.units)
                    if getattr(geometry, "units", None) is not None
                    else _length_units(ctx)
                ),
                system=getattr(geometry, "system", None),
                code_prefix="acquisition.source_geometry",
            )
            _validate_optional_hdf5_names(
                h5,
                getattr(geometry, "names_dataset", None),
                expected_length=dataset.shape[0],
                path=f"{path}.names_dataset",
                code_prefix="acquisition.source_geometry.names",
                label="Source names",
                ctx=ctx,
            )
    except OSError:
        ctx.report.error(
            "acquisition.source_geometry.file_unreadable",
            "Source-geometry HDF5 file could not be read.",
            path=f"{path}.file",
            hint="Provide a valid, readable HDF5 file.",
        )


def _validate_sps_source_geometry(
    geometry: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    file_reference = getattr(geometry, "source_file", None)
    file = _resolve_project_file(file_reference, ctx)
    _validate_local_file(
        file,
        authored_absolute=_is_absolute_file_reference(file_reference),
        path=f"{path}.source_file",
        missing_code="acquisition.source_geometry.source_file_missing",
        invalid_code="acquisition.source_geometry.source_file_invalid",
        label="SPS source",
        ctx=ctx,
    )


def _validate_hdf5_source_encoding(
    encoding: Any,
    geometry: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    file_reference = getattr(encoding, "file", None)
    file = _resolve_project_file(file_reference, ctx)
    if not _validate_local_file(
        file,
        authored_absolute=_is_absolute_file_reference(file_reference),
        path=f"{path}.file",
        missing_code="acquisition.source_encoding.file_missing",
        invalid_code="acquisition.source_encoding.file_invalid",
        label="Source-encoding HDF5",
        ctx=ctx,
    ):
        return

    dataset_name = str(getattr(encoding, "dataset", "") or "")
    try:
        with h5py.File(file, "r") as h5:
            matrix = h5.get(dataset_name)
            if not isinstance(matrix, h5py.Dataset):
                ctx.report.error(
                    "acquisition.source_encoding.dataset_missing",
                    "Source-encoding HDF5 dataset does not exist.",
                    path=f"{path}.dataset",
                    hint="Choose an existing coefficient dataset.",
                )
                return
            if (
                matrix.ndim not in {3, 4}
                or matrix.shape[-1] != 2
                or min(matrix.shape, default=0) < 1
            ):
                ctx.report.error(
                    "acquisition.source_encoding.dataset_shape",
                    "Source-encoding HDF5 dataset must use non-empty paired "
                    "real/imaginary coefficient storage.",
                    path=f"{path}.dataset",
                    hint=(
                        "Use shape (field, source, 2), or "
                        "(frequency, field, source, 2)."
                    ),
                )
                return
            _validate_hdf5_numeric_values(
                matrix,
                path=f"{path}.dataset",
                code_prefix="acquisition.source_encoding",
                label="Source-encoding coefficient",
                ctx=ctx,
            )

            frequency_dependent = matrix.ndim == 4
            field_axis = 1 if frequency_dependent else 0
            source_axis = 2 if frequency_dependent else 1
            frequency_dataset_name = getattr(
                encoding,
                "frequencies_dataset",
                None,
            )
            if frequency_dependent:
                frequencies = h5.get(str(frequency_dataset_name or ""))
                if not isinstance(frequencies, h5py.Dataset):
                    ctx.report.error(
                        "acquisition.source_encoding.frequencies.dataset_missing",
                        "Frequency-dependent source encoding requires a frequency "
                        "dataset.",
                        path=f"{path}.frequencies_dataset",
                    )
                elif frequencies.ndim != 1 or frequencies.shape[0] != matrix.shape[0]:
                    ctx.report.error(
                        "acquisition.source_encoding.frequencies.length_mismatch",
                        "Source-encoding frequencies must contain one value per "
                        "coefficient slice.",
                        path=f"{path}.frequencies_dataset",
                    )
                else:
                    _validate_hdf5_numeric_values(
                        frequencies,
                        path=f"{path}.frequencies_dataset",
                        code_prefix="acquisition.source_encoding.frequencies",
                        label="Source-encoding frequency",
                        ctx=ctx,
                    )
            elif frequency_dataset_name is not None:
                ctx.report.error(
                    "acquisition.source_encoding.frequencies.unexpected",
                    "Static source encoding cannot define frequencies_dataset.",
                    path=f"{path}.frequencies_dataset",
                )

            point_count = getattr(geometry, "point_count", None)
            sources, fields = matrix.shape[source_axis], matrix.shape[field_axis]
            if getattr(encoding, "reciprocal_pairs", False):
                if not frequency_dependent or sources < 2:
                    ctx.report.error(
                        "acquisition.source_encoding.dataset_shape",
                        "Reciprocal pairs require shot and receiver weights at each frequency.",
                        path=f"{path}.dataset",
                    )
                    return
                sources, fields = fields + sources - 1, 2 * fields
            if point_count is not None and int(point_count) != sources:
                ctx.report.error(
                    "acquisition.source_encoding.source_count_mismatch",
                    "Source-encoding coefficient source count does not match "
                    "the source geometry count.",
                    path=f"{path}.dataset",
                )
            field_count = getattr(encoding, "count", None)
            if field_count is not None and int(field_count) != fields:
                ctx.report.error(
                    "acquisition.source_encoding.field_count_mismatch",
                    "Source-encoding count does not match its HDF5 dataset.",
                    path=f"{path}.count",
                    hint=f"Use count={fields} or omit count.",
                )

            _validate_optional_hdf5_names(
                h5,
                getattr(encoding, "field_names_dataset", None),
                expected_length=fields,
                path=f"{path}.field_names_dataset",
                code_prefix="acquisition.source_encoding.field_names",
                label="Source-encoding field names",
                ctx=ctx,
            )
    except OSError:
        ctx.report.error(
            "acquisition.source_encoding.file_unreadable",
            "Source-encoding HDF5 file could not be read.",
            path=f"{path}.file",
            hint="Provide a valid, readable HDF5 file.",
        )


def _validate_optional_hdf5_names(
    h5: h5py.File,
    dataset_name: Any,
    *,
    expected_length: int,
    path: str,
    code_prefix: str,
    label: str,
    ctx: _ValidationContext,
) -> None:
    if dataset_name is None:
        return
    dataset = h5.get(str(dataset_name))
    if not isinstance(dataset, h5py.Dataset):
        ctx.report.error(
            f"{code_prefix}.dataset_missing",
            "Referenced HDF5 metadata dataset does not exist.",
            path=path,
        )
        return
    if dataset.ndim != 1 or dataset.shape[0] != expected_length:
        ctx.report.error(
            f"{code_prefix}.length_mismatch",
            f"{label} must contain one value per referenced row.",
            path=path,
        )
        return

    seen: set[str] = set()
    for start in range(0, expected_length, 65_536):
        try:
            values = np.asarray(dataset[start : start + 65_536]).reshape(-1)
        except OSError:
            ctx.report.error(
                f"{code_prefix}.dataset_unreadable",
                f"{label} could not be read.",
                path=path,
            )
            return
        for value in values:
            if isinstance(value, bytes):
                try:
                    name = value.decode("utf-8").strip()
                except UnicodeDecodeError:
                    name = ""
            elif isinstance(value, str):
                name = value.strip()
            else:
                name = ""
            if not name:
                ctx.report.error(
                    f"{code_prefix}.value_invalid",
                    f"{label} must be non-empty UTF-8 strings.",
                    path=path,
                )
                return
            if name in seen:
                ctx.report.error(
                    f"{code_prefix}.duplicate",
                    f"{label} must be unique.",
                    path=path,
                )
                return
            seen.add(name)


def _validate_hdf5_coordinate_values(
    dataset: h5py.Dataset,
    *,
    path: str,
    ctx: _ValidationContext,
    units: Optional[str],
    system: Optional[str],
    code_prefix: str,
) -> None:
    if not (
        np.issubdtype(dataset.dtype, np.integer)
        or np.issubdtype(dataset.dtype, np.floating)
    ):
        ctx.report.error(
            f"{code_prefix}.dataset_numeric",
            "Coordinate dataset values must be numeric and readable.",
            path=path,
        )
        return
    lower: Optional[np.ndarray] = None
    upper: Optional[np.ndarray] = None
    row_count = int(dataset.shape[0])
    for start in range(0, row_count, 65_536):
        try:
            values = np.asarray(dataset[start : start + 65_536])
        except OSError:
            ctx.report.error(
                f"{code_prefix}.dataset_numeric",
                "Coordinate dataset values must be numeric and readable.",
                path=path,
            )
            return
        if not np.all(np.isfinite(values)):
            ctx.report.error(
                f"{code_prefix}.dataset_nonfinite",
                "Coordinate dataset contains non-finite values.",
                path=path,
            )
            return
        chunk_lower = np.min(values, axis=0)
        chunk_upper = np.max(values, axis=0)
        lower = chunk_lower if lower is None else np.minimum(lower, chunk_lower)
        upper = chunk_upper if upper is None else np.maximum(upper, chunk_upper)
    if lower is not None and upper is not None:
        _validate_bounds(
            lower,
            upper,
            path=path,
            ctx=ctx,
            units=units,
            system=system,
        )


def _validate_hdf5_numeric_values(
    dataset: h5py.Dataset,
    *,
    path: str,
    code_prefix: str,
    label: str,
    ctx: _ValidationContext,
) -> None:
    if not (
        np.issubdtype(dataset.dtype, np.integer)
        or np.issubdtype(dataset.dtype, np.floating)
    ):
        ctx.report.error(
            f"{code_prefix}.dataset_numeric",
            f"{label} values must be numeric and readable.",
            path=path,
        )
        return
    row_count = int(dataset.shape[0])
    for start in range(0, row_count, 65_536):
        try:
            values = np.asarray(dataset[start : start + 65_536])
        except OSError:
            ctx.report.error(
                f"{code_prefix}.dataset_numeric",
                f"{label} values must be numeric and readable.",
                path=path,
            )
            return
        if not np.all(np.isfinite(values)):
            ctx.report.error(
                f"{code_prefix}.dataset_nonfinite",
                f"{label} dataset contains non-finite values.",
                path=path,
            )
            return


def _validate_source_reference_coordinates(
    coordinates: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    _validate_coordinate_value_metadata(coordinates, path, ctx)
    units, system = _coordinate_units_and_system(coordinates)
    try:
        values = _coordinates_to_array(coordinates)
    except (TypeError, ValueError):
        ctx.report.error(
            "acquisition.source_encoding.reference_coordinates.invalid",
            "Source-field reference coordinates must be numeric.",
            path=path,
        )
        return
    if values.ndim == 1:
        values = values.reshape(1, -1)
    _validate_points(
        values,
        path=path,
        ctx=ctx,
        units=units or _length_units(ctx),
        system=system,
    )


def _resolve_project_file(value: Any, ctx: _ValidationContext) -> Optional[Path]:
    if value is None:
        return None
    file = Path(value).expanduser()
    if file.is_absolute():
        return file
    project_path = getattr(ctx.simulation, "project_path", None)
    if project_path is None:
        return file
    return Path(project_path).expanduser() / file


def _is_absolute_file_reference(value: Any) -> bool:
    if value is None:
        return False
    try:
        return Path(value).expanduser().is_absolute()
    except TypeError:
        return False


def _validate_local_file(
    file: Optional[Path],
    *,
    authored_absolute: bool,
    path: str,
    missing_code: str,
    invalid_code: str,
    label: str,
    ctx: _ValidationContext,
) -> bool:
    if _is_unverified_remote_file(
        file,
        authored_absolute=authored_absolute,
        ctx=ctx,
    ):
        ctx.report.warning(
            "files.remote_unverified",
            f"{label} uses an absolute target-site path that cannot be "
            "verified locally.",
            path=path,
            hint="Confirm that the file exists and is readable on the target site.",
        )
        return False
    if file is None or not file.exists():
        ctx.report.error(
            missing_code,
            f"{label} file does not exist.",
            path=path,
            hint="Create or copy the referenced file before saving or submitting.",
        )
        return False
    if not file.is_file():
        ctx.report.error(
            invalid_code,
            f"{label} reference must identify a regular file.",
            path=path,
        )
        return False
    return True


def _is_unverified_remote_file(
    file: Optional[Path],
    *,
    authored_absolute: bool,
    ctx: _ValidationContext,
) -> bool:
    if (
        file is None
        or not authored_absolute
        or not file.is_absolute()
        or not ctx.allow_unverified_remote_files
    ):
        return False
    try:
        if file.exists():
            return False
    except OSError:
        pass

    project_path = getattr(ctx.simulation, "project_path", None)
    if project_path is None:
        return True

    try:
        file = file.resolve(strict=False)
        project = Path(project_path).expanduser().resolve(strict=False)
    except OSError:
        project = Path(project_path).expanduser()
    try:
        file.relative_to(project)
        return False
    except ValueError:
        pass
    return True


def _validate_source_kind(
    kind: Any, path: str, report: ValidationReport, *, physics: Any
) -> None:
    value = str(kind).strip().lower()
    if physics == "em" or value in _EM_SOURCE_KINDS:
        if physics != "em" or value not in _EM_SOURCE_KINDS:
            report.error(
                "acquisition.source.kind.unsupported",
                "Maxwell point sources require EM physics and one of "
                + ", ".join(sorted(_EM_SOURCE_KINDS))
                + ".",
                path=path,
            )
        return
    if physics == "anisotropic_acoustic":
        if value not in {"pressure_monopole", "volume_injection", "scalar"}:
            report.error(
                "acquisition.source.kind.unsupported",
                "Anisotropic acoustics accepts pressure_monopole and volume_injection sources.",
                path=path,
            )
        return
    if value in {"volume_injection", "pressure_monopole"} and physics not in {
        "acoustic",
        "coupled",
        "coupled2",
        "coupled_aep",
        "coupled_aep_axisym",
        "acoustic_axisym",
        "coupled_axisym",
    }:
        report.error(
            "acquisition.source.kind.unsupported",
            f"{value} requires acoustic or coupled physics.",
            path=path,
        )
        return
    if value in _SOURCE_KINDS:
        return
    hint = None
    if value == "moment":
        hint = "Use 'tensor' for moment-tensor point sources."
    choices = ", ".join(sorted(_SOURCE_KINDS))
    report.error(
        "acquisition.source.kind.unsupported",
        f"Unsupported source kind {kind!r}.",
        path=path,
        hint=hint or f"Use one of: {choices}.",
    )


def _validate_receiver_group(
    group: ReceiverGroup,
    index: int,
    ctx: _ValidationContext,
) -> None:
    path = f"acquisition.receiver_groups[{index}]"
    if not getattr(group, "name", None):
        ctx.report.error(
            "acquisition.receiver_group.name.missing",
            "Receiver groups must have a non-empty name.",
            path=f"{path}.name",
        )
    _validate_domain_id(getattr(group, "domain", None), f"{path}.domain", ctx)

    device = getattr(group, "device", None)
    components = list(getattr(device, "components", []) or [])
    if not components:
        ctx.report.error(
            "acquisition.receiver_group.components.missing",
            "Receiver device must define at least one component.",
            path=f"{path}.device.components",
        )
    component_names = [getattr(component, "name", None) for component in components]
    if len(component_names) != len(set(component_names)):
        ctx.report.error(
            "acquisition.receiver_group.components.names.duplicate",
            "Receiver component names must be unique within a device.",
            path=f"{path}.device.components",
        )
    if getattr(device, "response", None) is not None:
        ctx.report.error(
            "acquisition.receiver.response.unsupported",
            "Receiver spectral response is reserved but is not yet implemented.",
            path=f"{path}.device.response",
        )
    for component_index, component in enumerate(components):
        component_path = f"{path}.device.components[{component_index}]"
        _validate_field(
            getattr(component, "field", None),
            component_path,
            ctx,
            receiver=True,
        )
        units = getattr(component, "units", None)
        if units is not None:
            _validate_units(
                units,
                f"{component_path}.units",
                ctx.report,
                code="acquisition.receiver_component.units.invalid",
            )
        _validate_direction(
            getattr(component, "direction", None),
            f"{component_path}.direction",
            ctx,
        )

    coords = getattr(group, "coordinates", None)
    if coords is None:
        ctx.report.error(
            "acquisition.receiver_group.coordinates.missing",
            "Receiver group has no coordinates.",
            path=f"{path}.coordinates",
        )
        return
    _validate_receiver_coordinates(coords, f"{path}.coordinates", ctx)
    if isinstance(device, ReceiverArray) and device.offset_units is not None:
        _validate_units(
            device.offset_units,
            f"{path}.device.offset_units",
            ctx.report,
            code="acquisition.receiver_array.offset_units.invalid",
        )
    if isinstance(device, EncodedReceiver) and device.weight_table is not None:
        _validate_receiver_weight_table(
            device,
            coords,
            path=f"{path}.device.weights",
            ctx=ctx,
        )


def _validate_receiver_weight_table(
    device: EncodedReceiver,
    coords: Any,
    *,
    path: str,
    ctx: _ValidationContext,
) -> None:
    table = device.weight_table
    assert table is not None
    file_reference = table.file
    file = _resolve_project_file(file_reference, ctx)
    if not _validate_local_file(
        file,
        authored_absolute=_is_absolute_file_reference(file_reference),
        path=f"{path}.file",
        missing_code="acquisition.receiver.weights.file_missing",
        invalid_code="acquisition.receiver.weights.file_invalid",
        label="Receiver weight",
        ctx=ctx,
    ):
        return
    try:
        with h5py.File(file, "r") as h5:
            weights = h5.get(table.dataset)
            if not isinstance(weights, h5py.Dataset):
                ctx.report.error(
                    "acquisition.receiver.weights.dataset_missing",
                    "Receiver weight HDF5 dataset does not exist.",
                    path=f"{path}.dataset",
                )
                return
            try:
                receiver_count = int(coords.size)
            except (OSError, ValueError, TypeError):
                receiver_count = -1
            expected = (
                (device.encoding_count or 0) * len(device.components),
                receiver_count,
                2,
            )
            if (
                weights.ndim != 3
                or weights.shape[2] != 2
                or (receiver_count >= 0 and weights.shape != expected)
            ):
                ctx.report.error(
                    "acquisition.receiver.weights.shape",
                    "Encoded receiver weights must use shape "
                    "(encoding_count * component_count, receiver_count, 2).",
                    path=f"{path}.dataset",
                )
                return
            _validate_hdf5_numeric_values(
                weights,
                path=f"{path}.dataset",
                code_prefix="acquisition.receiver.weights",
                label="Receiver weight",
                ctx=ctx,
            )
            if table.names_dataset is not None:
                names = h5.get(table.names_dataset)
                if not isinstance(names, h5py.Dataset):
                    ctx.report.error(
                        "acquisition.receiver.weights.names_dataset_missing",
                        "Encoded receiver name HDF5 dataset does not exist.",
                        path=f"{path}.names_dataset",
                    )
                elif names.ndim != 1 or names.shape[0] != device.encoding_count:
                    ctx.report.error(
                        "acquisition.receiver.weights.names_shape",
                        "Encoded receiver names must match encoding_count.",
                        path=f"{path}.names_dataset",
                    )
    except OSError:
        ctx.report.error(
            "acquisition.receiver.weights.file_unreadable",
            "Receiver weight HDF5 file could not be read.",
            path=f"{path}.file",
        )


def _validate_receiver_coordinates(
    coords: Any,
    path: str,
    ctx: _ValidationContext,
) -> None:
    if isinstance(coords, CoordsArray):
        units = coords.units
        system = coords.system
        if units is not None:
            _validate_units(
                units,
                f"{path}.units",
                ctx.report,
                code="acquisition.receiver_coordinates.units.invalid",
            )
        if system is not None:
            _validate_system_reference(system, f"{path}.system", ctx)
        values = coords.get()
        axes = _coords_array_axes(coords)
        _validate_points(
            values,
            path=path,
            ctx=ctx,
            units=units or _length_units(ctx),
            system=system,
            axes=axes,
        )
        return

    if isinstance(coords, CoordsGrid):
        units = coords.units or getattr(coords.grid, "units", None)
        system = coords.system or getattr(coords.grid, "system", None)
        if units is not None:
            _validate_units(
                units,
                f"{path}.units",
                ctx.report,
                code="acquisition.receiver_coordinates.units.invalid",
            )
        if system is not None:
            _validate_system_reference(system, f"{path}.system", ctx)
        lower, upper = coords.bounds
        axes = list(getattr(coords.grid, "dims", []) or [])
        _validate_bounds(
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            path=path,
            ctx=ctx,
            units=units or _length_units(ctx),
            system=system,
            axes=axes or None,
        )
        return

    if isinstance(coords, CoordsSurfaceCarpet):
        units = coords.units
        system = coords.system
        if units is not None:
            _validate_units(
                units,
                f"{path}.units",
                ctx.report,
                code="acquisition.receiver_coordinates.units.invalid",
            )
        if system is not None:
            _validate_system_reference(system, f"{path}.system", ctx)
        lower, upper = coords.bounds
        _validate_bounds(
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            path=path,
            ctx=ctx,
            units=units or _length_units(ctx),
            system=system,
            axes=coords.axes,
        )
        return

    if isinstance(coords, CoordsFromFile):
        if coords.units is not None:
            _validate_units(
                coords.units,
                f"{path}.units",
                ctx.report,
                code="acquisition.receiver_coordinates.units.invalid",
            )
        if coords.system is not None:
            _validate_system_reference(coords.system, f"{path}.system", ctx)
        file_reference = _coords_file(coords)
        file = _resolve_project_file(file_reference, ctx)
        if not _validate_local_file(
            file,
            authored_absolute=_is_absolute_file_reference(file_reference),
            path=f"{path}.file",
            missing_code="acquisition.receiver_coordinates.file_missing",
            invalid_code="acquisition.receiver_coordinates.file_invalid",
            label="Receiver coordinate",
            ctx=ctx,
        ):
            return
        try:
            if coords.format == "HDF5":
                with h5py.File(file, "r") as h5:
                    values = h5.get(coords.dset or "coords")
                    if not isinstance(values, h5py.Dataset):
                        raise KeyError(coords.dset or "coords")
                    if values.ndim != 2 or values.shape[0] < 1:
                        ctx.report.error(
                            "acquisition.receiver_coordinates.dataset_shape",
                            "Receiver coordinates must be a non-empty "
                            "two-dimensional array.",
                            path=path,
                        )
                        return
                    if ctx.dimension and values.shape[1] != ctx.dimension:
                        ctx.report.error(
                            "acquisition.receiver_coordinates.dimension_mismatch",
                            "Receiver coordinate dimension does not match the "
                            "simulation dimension.",
                            path=path,
                        )
                    _validate_hdf5_coordinate_values(
                        values,
                        path=path,
                        ctx=ctx,
                        units=coords.units or _length_units(ctx),
                        system=coords.system,
                        code_prefix="acquisition.receiver_coordinates",
                    )
                    return
            else:
                lower, upper = coords.bounds
        except Exception as exc:
            ctx.report.error(
                "acquisition.receiver_coordinates.unreadable",
                f"Could not read receiver coordinate bounds: {exc}",
                path=path,
            )
            return
        axes = _default_coordinate_axes(len(lower), ctx)
        _validate_bounds(
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
            path=path,
            ctx=ctx,
            units=coords.units or _length_units(ctx),
            system=coords.system,
            axes=axes,
        )
        return

    ctx.report.error(
        "acquisition.receiver_coordinates.type.invalid",
        f"Unsupported receiver coordinate type {type(coords).__name__}.",
        path=path,
    )


def _validate_domain_id(
    domain: Optional[Union[int, str]],
    path: str,
    ctx: _ValidationContext,
) -> None:
    if domain is None:
        return
    if isinstance(domain, str) and domain.strip() and not domain.strip().isdigit():
        # A receiver or source domain may name a material layer exactly.
        names = _model_domain_names(ctx.simulation)
        if names and domain not in names:
            ctx.report.error(
                "domain.name.unknown",
                f"Domain {domain!r} does not name a model layer or subdomain.",
                path=path,
                hint=f"Known names are: {sorted(names)}.",
            )
        return
    try:
        value = int(domain)
    except (TypeError, ValueError):
        ctx.report.error(
            "domain.id.invalid",
            f"Domain id must be an integer, got {domain!r}.",
            path=path,
        )
        return
    subdomains = _model_subdomain_ids(ctx.simulation)
    if subdomains and value not in subdomains:
        ctx.report.error(
            "domain.id.unknown",
            f"Domain id {value} does not match any model subdomain.",
            path=path,
            hint=f"Known subdomain ids are: {sorted(subdomains)}.",
        )


def _model_domain_names(simulation: Any) -> set[str]:
    model = getattr(simulation, "model", None)
    names = set()
    for item in [
        *(getattr(model, "layers", None) or []),
        *(getattr(model, "subdomains", None) or []),
    ]:
        name = getattr(item, "name", None)
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _model_subdomain_ids(simulation: Any) -> set[int]:
    model = getattr(simulation, "model", None)
    ids = set()
    for subdomain in getattr(model, "subdomains", []) or []:
        value = getattr(subdomain, "mesh_block_id", None)
        if value is not None and value >= 0:
            ids.add(int(value))
    return ids
