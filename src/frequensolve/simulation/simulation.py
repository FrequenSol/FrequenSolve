"""Simulation authoring containers and solver-contract serialization."""

import copy
import hashlib
import json
import logging
import pickle
import types
from dataclasses import dataclass, field
from numbers import Number
from pathlib import Path, PurePath
from typing import (
    TYPE_CHECKING,
    Any,
    ContextManager,
    Dict,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from frequensolve.geometry.frame import CoordinateSystem, Direction, _frames_in_scope
from frequensolve.mesh.boundary_conditions import (
    BoundaryCondition,
    BoundaryConditions,
    GravitySurfaceBC,
)
from frequensolve.mesh.mesh_generators import BaseMeshGenerator, EarthMeshGenerator
from frequensolve.mesh.mesh_manager import MeshManager
from frequensolve.model.earth import EarthModel
from frequensolve.model.model import ModelBase
from frequensolve.seismic.acquisition import Acquisition
from frequensolve.seismic.receivers import CoordsArray
from frequensolve.simulation._legacy_units import (
    is_legacy_simulation_file,
    legacy_unit_defaults,
    migrate_legacy_simulation,
    reading_legacy_input,
    saved_with_tagged_quantities,
    write_metadata,
)
from frequensolve.simulation.config import SimulationConfig
from frequensolve.simulation.discretization import Discretization
from frequensolve.simulation.solver import SolverConfig
from frequensolve.units import (
    UnitConfig,
    UnitDefaults,
    UnitReport,
    _keeping_tagged_quantities,
    check_units,
    reading_solver_input,
    using_unit_defaults,
)
from frequensolve.util.atomic import atomic_write_json
from frequensolve.util.class_registry import class_registry, register_class
from frequensolve.util.encoders import CustomJSONEncoder
from frequensolve.util.mixins import (
    ExportContext,
    ExtraFieldsMixin,
    merge_extra,
)
from frequensolve.util.named_list import NamedList
from frequensolve.util.physics import (
    canonical_dimension,
    model_dimension,
    normalize_simulation_physics,
)
from frequensolve.util.store import SimulationStore, compact_hdf5_file

if TYPE_CHECKING:
    from frequensolve.project.project import Project

__all__ = [
    "BaseSimulation",
    "SeismicSimulation",
]


class _NoIdentity(Exception):
    """A payload object whose pickle need not determine its JSON."""


class _IdentityPickler(pickle.Pickler):
    """Pickle a JSON-like payload, rejecting objects that may encode otherwise.

    Exact JSON types never reach ``reducer_override``; paths and NumPy scalars,
    with the classes and constructors their reductions name, pickle their
    whole value. Any other object makes the payload unidentified.
    """

    _VALUES = (type, types.BuiltinFunctionType, PurePath, np.generic, np.dtype)

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, self._VALUES):
            return NotImplemented
        raise _NoIdentity


class _Digest:
    """Write-only file object hashing what it receives."""

    def __init__(self) -> None:
        self.hash = hashlib.sha256()

    def write(self, data: Any) -> None:
        self.hash.update(data)


def _payload_identity(payload: Any, options: Any) -> Optional[str]:
    """Return a SHA-256 identifying a payload and its JSON options, or ``None``.

    Equal identities imply equal JSON documents. Pickling streams into the
    hash in C, so identifying ``n`` inline coefficients costs a fraction of
    encoding them as indented JSON.
    """

    digest = _Digest()
    try:
        _IdentityPickler(digest, protocol=5).dump((payload, options))
    except Exception:
        return None
    return digest.hash.hexdigest()


def _file_status(path: Path) -> Optional[Tuple[int, ...]]:
    try:
        status = path.stat()
    except OSError:
        return None
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


@register_class
class BaseSimulation(SimulationConfig):
    """Shared simulation container behavior.

    ``BaseSimulation`` provides type-dispatched loading and the common
    solver-facing payload for model, mesh, boundary conditions, solver settings,
    and discretization. Concrete user-facing simulations should normally use
    :class:`SeismicSimulation`.
    """

    if TYPE_CHECKING:
        # SimulationConfig installs a property over its constructor-only InitVar.
        axisymmetric: bool

    model: Optional[ModelBase] = None
    mesh: Optional[MeshManager] = None
    BCs: BoundaryConditions = field(default_factory=BoundaryConditions)
    solver: SolverConfig = field(default_factory=SolverConfig)
    discretization: Discretization = field(default_factory=Discretization)
    _project: Optional["Project"] = None

    def __deepcopy__(self, memo: Dict[int, Any]) -> "BaseSimulation":
        """Copy the simulation; the copy stays in the same project.

        ``_project`` is a back-reference to the owning project, not part of
        the simulation, so it is shared rather than cloned.
        """

        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        project = self.__dict__.get("_project")
        if project is not None:
            memo.setdefault(id(project), project)
        for key, value in self.__dict__.items():
            clone.__dict__[key] = copy.deepcopy(value, memo)
        return clone

    def __post_init__(self):
        """Normalize member objects supplied as mappings or generators."""

        from frequensolve.util.printing import print_note

        if isinstance(self.mesh, BaseMeshGenerator):
            print_note(
                "Simulation was initialized with a MeshGenerator; specifying the mesh via a\n"
                "the 'MeshManager' class is recommended as it specifies mesh parallelism and adaptivity parameters.\n"
                "We've specified a default MeshManager for you but for fine grained control you'll want to specify\n"
                "your own."
            )
        self.model = _coerce_model(self.model)
        self.mesh = _coerce_mesh(self.mesh)
        self.BCs = _coerce_boundary_conditions(self.BCs)
        if isinstance(self.solver, Mapping):
            self.solver = SolverConfig.from_fs(self.solver)
        if isinstance(self.discretization, Mapping):
            self.discretization = Discretization.from_fs(self.discretization)

    @classmethod
    @reading_solver_input()
    def from_fs(cls, data: Dict) -> "BaseSimulation":
        """Dispatch a solver simulation payload to its registered Python class.

        Args:
            data: Serialized simulation mapping containing ``_type``.

        Returns:
            Concrete simulation instance.
        """

        class_name = data["_type"]
        if class_name in class_registry:
            simulation_class = class_registry[class_name]
            return simulation_class.from_fs(data)
        raise ValueError(f"Unknown simulation class: {class_name}")

    @classmethod
    @reading_solver_input()
    def load(cls, path: Union[str, Path], **kwargs) -> "SeismicSimulation":
        """Load a simulation JSON file and dispatch by its ``_type`` field.

        Args:
            path: Simulation JSON path.
            **kwargs: Optional load controls, including ``project_path``.

        Returns:
            Loaded ``SeismicSimulation`` or other registered subclass.
        """

        path = Path(path).resolve()
        project_path = kwargs.pop("project_path", None)
        with open(path, "r") as f:
            data = json.load(f)
        class_name = data["_type"]
        if class_name in class_registry:
            sim_class = class_registry[class_name]
            if is_legacy_simulation_file(path):
                # Saved before default units: bare numbers keep the units the
                # SDK and solver read them in then.
                data = migrate_legacy_simulation(data)
                with reading_legacy_input():
                    sim = sim_class.from_fs(data)
                sim._legacy_unit_defaults = legacy_unit_defaults()
            else:
                sim = sim_class.from_fs(data)
            sim._file = path
            project = (
                Path(project_path).expanduser().resolve()
                if project_path is not None
                else _project_path_from_simulation_file(path)
            )
            if project is not None:
                sim.relocate(project)
            return sim
        else:
            raise Exception(f"Unknown simulation class: {class_name}")

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        """Serialize common simulation blocks to the FrequenSolve JSON contract.

        Args:
            ctx: Optional export context used by nested model, mesh, and
                acquisition serializers.

        Returns:
            JSON-compatible base simulation payload.
        """

        from frequensolve.util.printing import print_note

        if isinstance(self.mesh, BaseMeshGenerator):
            print_note(
                "Simulation was initialized with a MeshGenerator; specifying the mesh via a\n"
                "the 'MeshManager' class is recommended as it specifies mesh parallelism and adaptivity parameters.\n"
                "We've specified a default MeshManager for you but for fine grained control you'll want to specify\n"
                "your own."
            )
            self.mesh = MeshManager(self.mesh)
        ctx = ctx or ExportContext()
        payload = {
            "_type": self.__class__.__name__,
            **super().to_fs(ctx),
            **(
                {"Model": self.model.to_fs(ctx.child(self.model.name))}
                if self.model
                else {}
            ),
            **({"Mesh": self.mesh.to_fs(ctx)} if self.mesh else {}),
            **({"BCs": self.BCs.to_fs(ctx)} if self.BCs else {}),
            **({"Solver": self.solver.to_fs(ctx)} if self.solver else {}),
            **(
                {"Discretization": self.discretization.to_fs(ctx)}
                if self.discretization
                else {}
            ),
        }
        mesh = payload.get("Mesh")
        if (
            getattr(self, "physics", None) == "gravity"
            and mesh
            and ctx.path is not None
        ):
            if str(mesh.get("format", "")).lower() in {
                "vtk",
                "vtu",
                "pvtu",
                "gmsh",
                "msh",
            }:
                from frequensolve.mesh._volume import read_volume, stage_volume

                source = ctx.project_path / mesh["file"]
                if self.model is None:
                    raise ValueError(
                        "A volume mesh requires a model with material subdomains"
                    )
                grid = read_volume(source)
                domains = {s.mesh_block_id for s in self.model.subdomains}
                filename, _ = stage_volume(
                    grid,
                    ctx,
                    "volume",
                    domains=domains,
                    units=ctx.default_length_units or "m",
                )
                mesh.update(file=filename, format="gmp")
        if isinstance(self.model, EarthModel):
            # Resolve at export so choosing a model never replaces user mesh settings.
            if mesh is None:
                mesh = payload["Mesh"] = MeshManager().to_fs(ctx)
            if "generator" not in mesh and "file" not in mesh:
                mesh["generator"] = EarthMeshGenerator().to_fs(ctx)
        adapt_hp = None
        if isinstance(mesh, dict) and isinstance(mesh.get("adapt"), dict):
            adapt_hp = mesh["adapt"].pop("hp", None)
        if adapt_hp is not None:
            # Sauce reads adaptive hp p-order rules only from Solver/hp, so
            # MeshManager.set_adapt(hp=...) is written there.
            solver = payload.setdefault("Solver", {})
            if "hp" in solver and solver["hp"] != adapt_hp:
                raise ValueError(
                    "hp is set both by mesh.set_adapt(hp=...) and by the solver "
                    "settings with different values; set it in one place"
                )
            solver["hp"] = adapt_hp
        if mesh is not None and self.model:
            _resolve_surface_grading_names(mesh.get("adapt"), self.model)
        if mesh is not None and self.BCs:
            adapt = mesh["adapt"]
            if "absorbing_resolution" not in adapt:
                resolution = self.BCs._preset_absorbing_resolution()
                if resolution is not None:
                    adapt["absorbing_resolution"] = resolution
                    adapt["_pml_preset_resolution"] = True
        return payload


@register_class
@dataclass(kw_only=True)
class SeismicSimulation(ExtraFieldsMixin, BaseSimulation):
    """Authoring container for a seismic simulation.

    A seismic simulation owns the model, mesh, flat named boundary-condition
    list, solver/discretization settings, acquisition geometry, units, and
    coordinate systems that are exported to the solver JSON contract. Member
    fields may be supplied either as Python objects or as solver-style mappings;
    construction normalizes them to the current Python classes.

    Boundary conditions are stored in ``BCs`` as a flat
    :class:`BoundaryConditions` list. Named boundary conditions can be accessed
    directly, e.g. ``simulation.BCs["free_surface"]``.
    """

    name: str
    physics: str
    dimension: int | float | str
    project_path: Union[str, Path] = None
    model: ModelBase = field(default_factory=ModelBase)
    mesh: MeshManager = field(default_factory=MeshManager)
    BCs: BoundaryConditions = field(default_factory=BoundaryConditions)
    solver: SolverConfig = field(default_factory=SolverConfig)
    discretization: Discretization = field(default_factory=Discretization)
    acquisition: Acquisition = field(default_factory=Acquisition)
    units: UnitConfig = field(default_factory=UnitConfig)
    global_coordinate_system: Optional[CoordinateSystem] = None
    coordinate_systems: NamedList = field(default_factory=NamedList)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self, axisymmetric: bool):
        """Normalize inputs and derive canonical physics/dimension metadata."""

        self.model = _coerce_model(self.model)
        self.mesh = _coerce_mesh(self.mesh)
        self.BCs = _coerce_boundary_conditions(self.BCs)
        if isinstance(self.solver, Mapping):
            self.solver = SolverConfig.from_fs(self.solver)
        if isinstance(self.discretization, Mapping):
            self.discretization = Discretization.from_fs(self.discretization)
        if isinstance(self.acquisition, Mapping):
            self.acquisition = Acquisition.from_fs(self.acquisition)
        if isinstance(self.units, Mapping):
            self.units = UnitConfig.from_fs(self.units)
        if isinstance(self.global_coordinate_system, Mapping):
            self.global_coordinate_system = CoordinateSystem.from_fs(
                self.global_coordinate_system
            )
        self.coordinate_systems = _coerce_named_coordinate_systems(
            self.coordinate_systems
        )
        self.dimension = canonical_dimension(self.dimension)
        self.physics, self._axisymmetric = normalize_simulation_physics(
            self.physics,
            axisymmetric=axisymmetric,
            dimension=self.dimension,
        )
        self._validate_azimuthal_mode()
        self._validate_line_length()
        if self.project_path is None:
            raise ValueError(
                "When initializing a simulation, you now must either call project.new_simulation() "
                "(recommended), or specify the project_path as an argument to the constructor."
            )
        else:
            self.project_path = Path(self.project_path)
        if self.model.dimension == 0:
            self.model.dimension = model_dimension(self.dimension)
        self._synchronize_gravity_surface_loadings()

    def _synchronize_gravity_surface_loadings(self) -> None:
        """Expose BC pressure shortcuts through the Acquisition source catalog."""

        shortcut_attribute = "_gravity_surface_bc_shortcut"
        explicit_loadings = [
            loading
            for loading in self.acquisition.boundary_loadings
            if not getattr(loading, shortcut_attribute, False)
        ]
        shortcut_loadings = []
        for bc in self.BCs:
            if not isinstance(bc, GravitySurfaceBC):
                continue
            loading = bc.boundary_loading()
            if loading is None:
                continue
            setattr(loading, shortcut_attribute, True)
            shortcut_loadings.append(loading)
        self.acquisition.boundary_loadings = [
            *explicit_loadings,
            *shortcut_loadings,
        ]

    @classmethod
    @reading_solver_input()
    def from_fs(cls, data: Dict) -> "SeismicSimulation":
        """Build a seismic simulation from an ``fs-simulation-1`` payload.

        Args:
            data: Serialized seismic simulation mapping.

        Returns:
            ``SeismicSimulation`` instance with nested objects deserialized.
        """

        data = copy.deepcopy(data)
        data.pop("schema", None)
        data.pop("_type", None)
        name = data.pop("name")
        physics = data.pop("physics")
        dimension = data.pop("dimension")
        axisymmetric = data.pop("axisymmetric", False)
        project_path = Path(data.pop("project_path"))
        sim = cls(
            name=name,
            physics=physics,
            dimension=dimension,
            axisymmetric=axisymmetric,
            azimuthal_mode=data.pop("azimuthal_mode", None),
            line_length=data.pop("line_length", None),
            project_path=project_path,
        )

        unit_payload = {}
        for key in [
            "disable_scaling",
            "f0",
            "length_scale",
            "time_scale",
            "mass_scale",
            "Units",
            "units",
        ]:
            if key in data:
                unit_payload[key] = data.pop(key)
        sim.units = UnitConfig.from_fs(unit_payload)

        if "global_coordinate_system" in data:
            sim.global_coordinate_system = CoordinateSystem.from_fs(
                data.pop("global_coordinate_system")
            )
        if "coordinate_systems" in data:
            sim.coordinate_systems = NamedList(
                CoordinateSystem.from_fs(item)
                for item in data.pop("coordinate_systems")
            )

        if "Model" in data:
            sim.model = ModelBase.from_fs(data.pop("Model"))
            sim._bind_model_coordinate_systems()
        if "Mesh" in data:
            sim.mesh = MeshManager.from_fs(data.pop("Mesh"))
        if "BCs" in data:
            sim.BCs = BoundaryConditions.from_fs(data.pop("BCs"))
        if sim.mesh and sim.mesh.adapt:
            adapt_extra = sim.mesh.adapt.extra
            if adapt_extra.pop("_pml_preset_resolution", False) and (
                adapt_extra.get("absorbing_resolution")
                == sim.BCs._preset_absorbing_resolution()
            ):
                adapt_extra.pop("absorbing_resolution", None)
        if "Solver" in data:
            sim.solver = SolverConfig.from_fs(data.pop("Solver"))
        if "Discretization" in data:
            sim.discretization = Discretization._from_native(data.pop("Discretization"))
        data.pop("Outputs", None)
        if "Acquisition" in data:
            sim.acquisition = Acquisition.from_fs(data.pop("Acquisition"))

        sim.extra = data
        sim.relocate(project_path)
        return sim

    def _bind_model_coordinate_systems(self) -> None:
        """Expose this simulation's coordinate systems to coordinate-aware models."""

        if self.model is not None:
            self.model._coordinate_systems = self.coordinate_systems

    @property
    def coordinate_system(self) -> NamedList:
        """Alias for ``coordinate_systems`` for concise notebook use."""

        return self.coordinate_systems

    def copy(self, name, **kwargs) -> "SeismicSimulation":
        """Persist, reload, and rename this simulation with optional overrides.

        Args:
            name: Name for the copied simulation.
            **kwargs: Attribute overrides applied to the copied simulation.

        Returns:
            Copied simulation instance.
        """

        file = self.save()
        sim_copy = self.__class__.load(file)
        sim_copy.name = name
        # Reloading drops the project binding; the copy stays in this project
        # so its jobs follow the project's settings, such as missing_units.
        sim_copy._project = self._project

        for key, value in kwargs.items():
            setattr(sim_copy, key, value)

        # Load coords as array so they can be saved where they need to be
        for grp in sim_copy.acquisition.receiver_groups:
            if grp.coordinates.__class__.__name__ == "CoordsFromFile":
                coord_ref = grp.coordinates
                coords = coord_ref.get()
                units = coord_ref.units or sim_copy.unit_defaults().unit_for("length")
                grp.coordinates = CoordsArray(
                    coordinates=coords,
                    units=units,
                    system=coord_ref.system,
                )

        # Change file path
        sim_copy._file = file.parent.parent / name / name
        sim_copy.relocate(self.project_path)
        return sim_copy

    def add_coordinate_system(
        self, system: Union[CoordinateSystem, Mapping[str, Any]]
    ) -> CoordinateSystem:
        """Add a coordinate system, replacing an existing one with the same name.

        Args:
            system: Coordinate system instance or serialized mapping.

        Returns:
            Stored coordinate system.
        """

        if isinstance(system, Mapping):
            system = CoordinateSystem.from_fs(system)
        if not isinstance(system, CoordinateSystem):
            raise TypeError(
                f"Expected CoordinateSystem or mapping, got {type(system).__name__}"
            )
        if not system.name:
            raise ValueError("Coordinate systems added to a simulation must be named")
        for index, existing in enumerate(self.coordinate_systems):
            if existing.name == system.name:
                self.coordinate_systems[index] = system
                self._bind_model_coordinate_systems()
                return system
        self.coordinate_systems.append(system)
        self._bind_model_coordinate_systems()
        return system

    def add_surface_coordinate_system(
        self,
        name: str,
        surface: Union[str, int],
        *,
        normal: str = "up",
        offset: Optional[Any] = None,
        offset_units: Optional[Any] = None,
        **kwargs,
    ) -> CoordinateSystem:
        """Create and register a coordinate system tied to a model surface.

        Args:
            name: Coordinate-system name.
            surface: Model surface name or index.
            normal: Surface-normal direction convention.
            offset: Optional surface offset.
            offset_units: Units for ``offset`` when it is not a quantity.
            **kwargs: Additional coordinate-system fields.
        """

        system = CoordinateSystem.surface(
            name,
            surface,
            normal=normal,
            offset=offset,
            offset_units=offset_units,
            **kwargs,
        )
        return self.add_coordinate_system(system)

    def model_surface(
        self,
        surface: Union[str, int],
        *,
        name: Optional[str] = None,
        normal: str = "up",
        **kwargs,
    ) -> "_SimulationSurface":
        """Return a registered model surface for points and receiver directions.

        Use ``ground.normal`` for the oriented normal and ``ground.tangent`` for
        motion along the surface in the local x direction. Both follow the
        surface at each receiver. In 3D, ``ground.tangent_x`` and
        ``ground.tangent_y`` select the two tangents.

        Args:
            surface: Model surface name or index.
            name: Optional coordinate-system name.
            normal: Surface-normal direction convention.
            **kwargs: Additional surface coordinate-system fields.
        """

        system = self.add_surface_coordinate_system(
            name or _model_surface_name(surface),
            surface,
            normal=normal,
            **kwargs,
        )
        return _SimulationSurface(self, system)

    def unit_defaults(self) -> UnitDefaults:
        """Return the default units bare numbers of this simulation are read in.

        ``units.defaults`` overrides the project's ``Project(units=...)``,
        which overrides the built-in SI table.

        Returns:
            :class:`frequensolve.units.UnitDefaults`; ``.table()`` lists every
            dimension with its units and where they come from.
        """

        project = getattr(self, "_project", None)
        return UnitDefaults(
            simulation=dict(self.units.defaults),
            project=dict(getattr(project, "units", None) or {}),
            legacy=dict(getattr(self, "_legacy_unit_defaults", None) or {}),
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        """Serialize the complete seismic simulation to solver JSON.

        Bare dimensional numbers are written with the units of
        :meth:`unit_defaults`.

        Args:
            ctx: Optional export context.

        Returns:
            JSON-compatible ``fs-simulation-1`` payload.
        """

        with using_unit_defaults(self.unit_defaults()), _frames_in_scope(self):
            return self._to_fs(ctx)

    def _to_fs(self, ctx: Optional[ExportContext] = None) -> Dict:
        self._synchronize_gravity_surface_loadings()
        ctx = copy.copy(ctx or self.export_context())
        ctx.physics = self.physics
        ctx.dimension = self.dimension
        if getattr(ctx, "default_length_units", None) is None:
            ctx.default_length_units = self.unit_defaults().unit_for("length")
        payload = super().to_fs(ctx)
        payload["schema"] = "fs-simulation-1"
        payload["_type"] = self.__class__.__name__
        payload.update(self.units.to_fs(ctx))
        if self.global_coordinate_system is not None:
            payload["global_coordinate_system"] = self.global_coordinate_system.to_fs()
        if self.coordinate_systems:
            payload["coordinate_systems"] = [
                cs.to_fs() for cs in self.coordinate_systems
            ]
        gravity_bcs = [bc for bc in self.BCs if bc.has_condition("gravity_surface")]
        gravity_names = [bc.name for bc in gravity_bcs if bc.name is not None]
        if len(gravity_names) != len(set(gravity_names)):
            raise ValueError("GravitySurfaceBC assignments require unique names")

        explicit_loadings = list(self.acquisition.boundary_loadings)
        loading_targets = [
            (
                loading.boundary_condition
                if hasattr(loading, "boundary_condition")
                else loading.get("boundary_condition")
            )
            for loading in explicit_loadings
        ]
        unknown_targets = sorted(
            {str(target) for target in loading_targets if target not in gravity_names}
        )
        if unknown_targets:
            unknown = ", ".join(repr(name) for name in unknown_targets)
            raise ValueError(
                "Surface-pressure loading targets must name a boundary with gravity_surface; "
                f"unknown target(s): {unknown}"
            )
        missing_loadings = [
            bc.name
            for bc in gravity_bcs
            if isinstance(bc, GravitySurfaceBC)
            and not bc.unforced
            and bc.name not in loading_targets
        ]
        if missing_loadings:
            missing = ", ".join(repr(name) for name in missing_loadings)
            raise ValueError(
                "Every forced GravitySurfaceBC requires a surface-pressure loading; "
                f"missing loading for: {missing}. Supply pressure on the boundary, "
                "add a SurfacePressureLoading to Acquisition, or set unforced=True."
            )
        if self.acquisition:
            payload["Acquisition"] = self.acquisition.to_fs(ctx)
        return merge_extra(payload, self.extra, "Simulation")

    def __iadd__(self, other):
        """Add or replace simulation member objects with ``simulation += obj``.

        Args:
            other: Model, mesh, coordinate system, boundary condition, solver,
                discretization, or acquisition object.

        Returns:
            This simulation instance.
        """

        if isinstance(other, ModelBase):
            self.model = other
            self._bind_model_coordinate_systems()
        elif isinstance(other, MeshManager):
            self.mesh = other
        elif isinstance(other, BaseMeshGenerator):
            self.mesh = MeshManager(other)
        elif isinstance(other, CoordinateSystem):
            self.add_coordinate_system(other)
        elif isinstance(other, BoundaryCondition):
            self.BCs.append(other)
        elif isinstance(other, BoundaryConditions):
            self.BCs = other
        elif isinstance(other, SolverConfig):
            self.solver = other
        elif isinstance(other, Discretization):
            self.discretization = other
        elif isinstance(other, Acquisition):
            self.acquisition = other
        else:
            raise ValueError(f"Cannot add {type(other)} to simulation")
        self._synchronize_gravity_surface_loadings()
        return self

    def export_context(
        self,
        *,
        project_path: Optional[Union[str, Path]] = None,
        rel_path: Optional[Union[str, Path]] = None,
    ) -> ExportContext:
        """Return an export context and backing HDF5 store.

        Args:
            project_path: Optional export root. Defaults to this simulation's
                public ``project_path`` without changing it.
            rel_path: Optional artifact directory relative to the export root.
                Defaults to ``simulations/<simulation name>``.

        Returns:
            Export context rooted at the requested location. Supplying an
            alternate location does not relocate the simulation.
        """

        selected_project_path = (
            self.project_path if project_path is None else project_path
        )
        proj_path = Path(selected_project_path).expanduser().resolve()
        rel_path = (
            Path(rel_path) if rel_path is not None else Path("simulations") / self.name
        )
        store = SimulationStore(
            proj_path / rel_path / f"{self.name}.h5",
            project_path=proj_path,
        )
        return ExportContext(proj_path, rel_path, store=store)

    def as_json(self, **kwargs) -> str:
        """Return the solver JSON payload as a formatted string.

        Args:
            **kwargs: Keyword arguments forwarded to ``json.dumps``.
        """

        indent = kwargs.get("indent", 3)
        return json.dumps(self.to_fs(), cls=CustomJSONEncoder, indent=indent, **kwargs)

    def _save_path(self) -> Path:
        """Return the JSON path :meth:`save` writes in the project layout."""

        file = self.project_path / "simulations" / f"{self.name}" / f"{self.name}"
        return file.with_suffix(".json").resolve()

    def save(self, **json_kwargs) -> Path:
        """Write the simulation JSON file under this simulation's project path.

        Every job saves its simulation before it runs. When the serialized
        content equals what this object last wrote to that file and the file
        is unchanged since, nothing is written again: inline control
        coefficients make the JSON grow with the number of controls.

        A simulation that ran keeps the quantity form its solver was given, so
        saving it again unchanged leaves its results current.

        Args:
            **json_kwargs: Keyword arguments forwarded to ``json.dump``.

        Returns:
            Path to the written simulation JSON file.
        """

        self.relocate(self.project_path)
        with self._keeping_saved_form():
            return self._write(self._save_path(), **json_kwargs)

    def _keeping_saved_form(self) -> ContextManager[bool]:
        """Write contract-unit values in the form of the saved simulation file."""

        return _keeping_tagged_quantities(
            saved_with_tagged_quantities(self._save_path())
        )

    def _write(self, file: Path, **json_kwargs) -> Path:
        """Write the simulation JSON to ``file`` unless it is already current."""

        if not file.parent.exists():
            file.parent.mkdir(parents=True, exist_ok=True)

        self._file = file
        indent = json_kwargs.pop("indent", 3)
        ctx = self.export_context()
        payload = self.to_fs(ctx)
        identity = _payload_identity(payload, (indent, sorted(json_kwargs.items())))
        if identity is not None and getattr(self, "_saved_identity", None) == (
            identity,
            file,
            _file_status(file),
        ):
            write_metadata(file)
            return file
        self._saved_identity = None
        atomic_write_json(
            file,
            payload,
            cls=CustomJSONEncoder,
            indent=indent,
            **json_kwargs,
        )
        removed = ctx.store.prune_unreferenced(payload)
        if removed:
            logging.getLogger(__name__).debug(
                "Removed %d unreferenced datasets from %s: %s",
                len(removed),
                ctx.store.path,
                ", ".join(removed),
            )
        if ctx.store.path.exists():
            reclaimed = compact_hdf5_file(ctx.store.path)
            if reclaimed:
                logging.getLogger(__name__).info(
                    "Compacted %s; removed %.2f GiB of dead HDF5 space",
                    ctx.store.path,
                    reclaimed / (1024**3),
                )
        write_metadata(file)
        if identity is not None:
            self._saved_identity = (identity, file, _file_status(file))
        return file

    def check(self) -> bool:
        """Return whether the simulation passes SDK validation."""

        return self.validate().ok

    def check_units(self) -> UnitReport:
        """Find dimensional inputs of this simulation given as bare numbers.

        Returns:
            Report of each input without units, the units assumed for it and
            where they come from. Print it to see a table.
        """

        with using_unit_defaults(self.unit_defaults()), _frames_in_scope(self):
            return check_units(self)

    def validate(
        self,
        *,
        raise_errors: bool = False,
        allow_unverified_remote_files: bool = False,
    ):
        """Validate this simulation for common authoring mistakes.

        Args:
            raise_errors: If ``True``, raise ``ValidationError`` when blocking
                issues are found.
            allow_unverified_remote_files: Treat absolute file references
                outside this local project as target-site files that cannot be
                checked locally.

        Returns:
            ``ValidationReport`` with errors and warnings.
        """

        from frequensolve.validation import validate_simulation

        with using_unit_defaults(self.unit_defaults()), _frames_in_scope(self):
            return validate_simulation(
                self,
                raise_errors=raise_errors,
                allow_unverified_remote_files=allow_unverified_remote_files,
            )

    def relocate(
        self,
        project_path: Union[str, Path],
        *,
        source_project_path: Optional[Union[str, Path]] = None,
    ) -> "SeismicSimulation":
        """Relocate the simulation and its project-local file references.

        Args:
            project_path: New project root.
            source_project_path: Optional former project root. Normally this is
                inferred from the current public root. It can be supplied when
                ``project_path`` was reassigned before calling ``relocate``.

        Returns:
            This simulation after relocation.

        Notes:
            This updates path references but does not copy project files. Use
            :meth:`frequensolve.project.Project.copy` to copy a project tree.
        """

        target_project_path = Path(project_path).expanduser().resolve()
        current_project_path = (
            Path(self.project_path).expanduser().resolve()
            if self.project_path is not None
            else None
        )
        if source_project_path is not None:
            previous_project_path = Path(source_project_path).expanduser().resolve()
        elif (
            current_project_path is not None
            and current_project_path != target_project_path
        ):
            previous_project_path = current_project_path
        else:
            previous_project_path = (
                _project_path_from_simulation_file(self._file)
                if self._file is not None
                else current_project_path
            )

        self.project_path = target_project_path
        self._resolve_project_references(source_project_path=previous_project_path)
        return self

    def _resolve_project_references(
        self, *, source_project_path: Optional[Path] = None
    ) -> None:
        """Normalize loaded file references that need project context at runtime."""

        from frequensolve.seismic.receivers import (
            CoordsFromFile,
            _is_remote_file_reference,
        )

        target_project_path = Path(self.project_path).expanduser().resolve()
        if source_project_path is not None:
            source_project_path = Path(source_project_path).expanduser().resolve()
            if source_project_path != target_project_path:
                for owner in (self.model, self.mesh, self.acquisition):
                    _relocate_owned_file_references(
                        owner,
                        source_project_path=source_project_path,
                        target_project_path=target_project_path,
                    )
        _bind_property_project_root(self.model, target_project_path)

        if not self.acquisition:
            return
        ctx = self.export_context()
        geometry = self.acquisition.source_geometry
        if geometry is not None:
            geometry._resolve_project_reference(target_project_path)
        encoding = self.acquisition.source_encoding
        if encoding is not None:
            encoding._resolve_project_reference(target_project_path)
        references = (
            getattr(group.device, "weight_table", None)
            for group in self.acquisition.receiver_groups
        )
        for reference in references:
            if reference is None:
                continue
            file = getattr(reference, "file", None)
            if file is not None and not _is_remote_file_reference(file):
                path = Path(file).expanduser()
                if not path.is_absolute():
                    reference.file = target_project_path / path
        for group in self.acquisition.receiver_groups:
            filters = getattr(group.device, "filters", None)
            if filters is not None:
                filters.resolve(target_project_path)
            coords = getattr(group, "coordinates", None)
            if isinstance(coords, CoordsFromFile):
                coords.file = coords._contextual_file(
                    ctx, source_project_path=source_project_path
                )
                coords._fill_metadata_from_file(ctx)


class _SimulationSurface:
    """Model-surface coordinate helper bound to one simulation."""

    def __init__(
        self, simulation: "SeismicSimulation", system: CoordinateSystem
    ) -> None:
        self._simulation = simulation
        self._system = system

    @property
    def coordinate_system(self) -> CoordinateSystem:
        """Registered coordinate system used by this helper."""

        return self._system

    @property
    def normal(self) -> Direction:
        """Surface normal oriented by the positive depth axis of this frame."""
        return self._system._receiver_axis(2)

    @property
    def tangent(self) -> Direction:
        """Local x direction projected onto the tangent plane at each receiver."""
        return self._system._receiver_axis(0)

    tangent_x = tangent

    @property
    def tangent_y(self) -> Direction:
        """Second 3D tangent, the cross product of the normal and first tangent."""
        return self._system._receiver_axis(1)

    def points(
        self,
        values: Any,
        *,
        units: Optional[Any] = None,
        offset: Optional[Any] = None,
    ):
        """Return points on this model surface."""

        if (
            offset is None
            and self._simulation.dimension == 3
            and self._surface_lateral_dimension(values) == 2
        ):
            offset = 0.0
        return self._system.points(values, units=units, offset=offset)

    on = points

    def points_grid(
        self,
        x: Any,
        y: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
        above: Optional[Any] = None,
        below: Optional[Any] = None,
    ):
        """Return points on a lateral tensor grid tied to this surface."""

        if self._simulation.dimension == 3 and y is None:
            raise ValueError("3D surface points_grid requires x and y axes")
        return self._system.points_grid(
            x,
            y,
            units=units,
            above=above,
            below=below,
        )

    def above(
        self,
        values: Any,
        distance: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
    ):
        """Return points offset above this model surface."""

        return self._system.above(values, distance=distance, units=units)

    def below(
        self,
        values: Any,
        distance: Optional[Any] = None,
        *,
        units: Optional[Any] = None,
    ):
        """Return points offset below this model surface."""

        return self._system.below(values, distance=distance, units=units)

    @staticmethod
    def _surface_lateral_dimension(values: Any) -> Optional[int]:
        if hasattr(values, "magnitude"):
            values = values.magnitude
        try:
            array = np.asarray(values)
        except Exception:
            return None
        if array.ndim == 2:
            return int(array.shape[1])
        return None


def _resolve_surface_grading_names(adapt: Any, model: Any) -> None:
    """Write each surface grading with the surface name the solver registers.

    A borehole surface is graded by its bare name, such as ``"casing_wall"``,
    when one borehole owns it; the solver knows it as ``<borehole>_<name>``.
    """

    from frequensolve.model.layered.borehole import resolve_surface_reference

    if not isinstance(adapt, dict):
        return
    for grading in adapt.get("surface_gradings") or []:
        if isinstance(grading, dict) and isinstance(grading.get("surface"), str):
            resolved, _ = resolve_surface_reference(model, grading["surface"])
            grading["surface"] = resolved


def _model_surface_name(surface: Union[str, int]) -> str:
    if isinstance(surface, int):
        return f"surface_{surface}"
    return str(surface)


def _coerce_model(model: Optional[Union[ModelBase, Mapping[str, Any]]]) -> ModelBase:
    if model is None:
        return ModelBase()
    if isinstance(model, Mapping):
        return ModelBase.from_fs(model)
    if not isinstance(model, ModelBase):
        raise TypeError(f"Expected ModelBase or mapping, got {type(model).__name__}")
    return model


def _coerce_mesh(
    mesh: Optional[Union[MeshManager, BaseMeshGenerator, Mapping[str, Any]]],
) -> MeshManager:
    if mesh is None:
        return MeshManager()
    if isinstance(mesh, MeshManager):
        return mesh
    if isinstance(mesh, BaseMeshGenerator):
        return MeshManager(mesh)
    if isinstance(mesh, Mapping):
        return MeshManager.from_fs(mesh)
    raise TypeError(
        f"Expected MeshManager, mesh generator, or mapping, got {type(mesh).__name__}"
    )


def _coerce_boundary_conditions(bcs: Any) -> BoundaryConditions:
    if bcs is None:
        return BoundaryConditions()
    if isinstance(bcs, BoundaryConditions):
        return bcs
    if isinstance(bcs, BoundaryCondition):
        return BoundaryConditions([bcs])
    if isinstance(bcs, Mapping):
        raise TypeError("BCs must be a list of boundary condition payloads")
    return BoundaryConditions(bcs)


def _coerce_named_coordinate_systems(systems: Any) -> NamedList:
    if systems is None:
        return NamedList()
    if isinstance(systems, Mapping):
        systems = [systems]
    return NamedList(
        CoordinateSystem.from_fs(system) if isinstance(system, Mapping) else system
        for system in systems
    )


def _project_path_from_simulation_file(path: Path) -> Optional[Path]:
    path = Path(path).expanduser().resolve()
    if path.parent.parent.name == "simulations":
        return path.parent.parent.parent.resolve()
    return None


_PROJECT_FILE_ATTRIBUTES = {
    "file",
    "file_path",
    "layout_file",
    "receiver_file",
    "relation_file",
    "source_file",
}


def _relocate_owned_file_references(
    owner: Any,
    *,
    source_project_path: Path,
    target_project_path: Path,
) -> None:
    """Remap absolute project-local paths within a simulation-owned object."""

    seen = set()

    def visit(value: Any) -> None:
        if value is None or isinstance(value, (str, bytes, Path, Number)):
            return
        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)

        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
            return
        if not type(value).__module__.startswith("frequensolve."):
            return

        for name, item in vars(value).items():
            if name in _PROJECT_FILE_ATTRIBUTES:
                if name == "file_path" and getattr(value, "is_remote", False):
                    continue
                setattr(
                    value,
                    name,
                    _relocated_project_path(
                        item,
                        source_project_path=source_project_path,
                        target_project_path=target_project_path,
                    ),
                )
            elif (not name.startswith("_") or name == "_storage") and name != "extra":
                visit(item)

    visit(owner)


def _bind_property_project_root(owner: Any, project_path: Path) -> None:
    """Let the model's lazy file properties read project-relative paths.

    Saved gridded properties load as references relative to the project root
    (``simulations/<name>/<name>.h5``); sampling them, e.g. to plot the model,
    reads the file from this root without changing their serialization.
    """

    from frequensolve.model.property import Property

    seen = set()

    def visit(value: Any) -> None:
        if value is None or isinstance(value, (str, bytes, Path)):
            return
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
            return
        if not type(value).__module__.startswith("frequensolve."):
            return
        if isinstance(value, Property):
            value._project_root = project_path
            value.__dict__.pop("_file_data", None)
        for name, item in vars(value).items():
            if not name.startswith("_") and name != "extra":
                visit(item)

    visit(owner)


def _relocated_project_path(
    value: Any,
    *,
    source_project_path: Path,
    target_project_path: Path,
) -> Any:
    """Return a project-local path remapped to another root."""

    if value is None or not isinstance(value, (str, Path)):
        return value
    text = str(value)
    if text.startswith("remote:") or "://" in text:
        return value

    path_text = text
    locator_suffix = ""
    if isinstance(value, str) and ":" in text:
        candidate, separator, dataset = text.rpartition(":")
        if Path(candidate).is_absolute():
            path_text = candidate
            locator_suffix = f"{separator}{dataset}"

    path = Path(path_text).expanduser()
    if not path.is_absolute():
        return value
    try:
        relative = path.resolve().relative_to(source_project_path)
    except ValueError:
        return value

    relocated = target_project_path / relative
    if isinstance(value, Path):
        return relocated
    return f"{relocated}{locator_suffix}"
