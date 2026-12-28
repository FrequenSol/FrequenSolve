"""Local mass-lumped field views and cached exact native grid sampling."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import xarray as xr

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.units import simulation_default_units, ureg

from ._artifacts import ControlVectorFile, unqualified_block_name


@dataclass(frozen=True)
class StageFieldSource:
    """Keep the geometry of a solved stage without retaining its wavefields."""

    problem: Any
    job: Any

    def __call__(self, vector: Any) -> NativeControlField:
        return NativeControlField(self, vector, input_role="primal")


class NativeControlField:
    """Local field view using persisted mass and a disk-backed native sampling map.

    Never calls a site's submit/run methods. Only a missing grid map launches a
    local executable; mesh rendering and subsequent grid samples are local array
    operations. Large CSR maps are read and applied in bounded row packets.
    """

    def __init__(
        self,
        linearization: Any,
        vector: Any,
        *,
        input_role: Any = "dual",
        local_solver: Any = None,
    ) -> None:
        self.linearization, self.vector, self.input_role = (
            linearization,
            vector,
            input_role,
        )
        self.local_solver = local_solver

    def _coefficients(self, key: Any) -> Any:
        from .statistics import mesh_descriptor

        vector = self.vector
        block = vector.space.block(key)
        if block.kind != "mesh":
            raise ValueError(
                "Native field conversion currently requires a mesh material control"
            )
        descriptor = mesh_descriptor(vector.space, block)
        values = np.zeros(block.size)
        values[vector.space._mask_of(block)] = vector.values[
            vector.space.slices[block.name]
        ]
        if self.input_role == "dual":
            from .property_mesh import read_lumped_mass

            cache = self._cache()
            key = ("mass", descriptor["identity"], descriptor["material"])
            if key not in cache:
                cache[key] = read_lumped_mass(
                    descriptor["path"],
                    material=descriptor["material"],
                    identity=descriptor["identity"],
                )
            values /= cache[key]
        return block, descriptor, values

    def _cache(self) -> Any:
        owner = self.linearization.problem._shared
        if not hasattr(owner, "_field_export_cache"):
            owner._field_export_cache = {}
        return owner._field_export_cache

    def _sampling_map(self, block: Any, descriptor: Any, grid: Any) -> Any:
        from frequensolve.orchestrator.sites.local.site import LocalSite

        signature = (
            descriptor["identity"],
            descriptor["material"],
            tuple(grid.x0),
            tuple(grid.x1),
            tuple(grid.n),
            tuple(grid.dims),
            tuple(self._grid_units(grid).items()),
            grid.system,
        )
        key = ("map", hashlib.sha256(repr(signature).encode()).hexdigest())
        cache = self._cache()
        if key in cache and cache[key].is_file():
            return cache[key]
        lin = self.linearization
        solver = self.local_solver or os.environ.get("FS_LOCAL_SOLVER")
        site = lin.problem.backend.site
        if solver is None and isinstance(site, LocalSite):
            solver = site.executable or site.solver
        solver = (
            shutil.which(str(solver))
            if solver
            else shutil.which(f"fs{len(grid.dims)}d_s")
        )
        if solver is None:
            raise ValueError(
                "Exact grid mapping needs a local Sauce executable; use lin.field(local_solver=...) "
                "or FS_LOCAL_SOLVER. No HPC job is submitted."
            )
        # Private local scratch avoids writing into a remote project's result layout.
        owner = lin.problem._shared
        if not hasattr(owner, "_field_export_workspace"):
            owner._field_export_workspace = tempfile.TemporaryDirectory(
                prefix="fs-field-map-"
            )
        work = Path(owner._field_export_workspace.name) / key[1]
        work.mkdir(exist_ok=True)
        # The saved job already owns exported HDF5 inputs (including large
        # trace-weight tables); reserializing live arrays lacks that context.
        saved_job = (
            type(lin.job).load(lin.job.job_file)
            if Path(lin.job.job_file).is_file()
            else lin.job
        )
        payload = saved_job.to_fs()
        payload.pop("Outputs", None)
        payload.pop("kernel_derivative", None)
        # Author directly in local scratch, never in an HPC job's result layout.
        input_path = work / "input.h5"
        name = unqualified_block_name(block.name)
        ControlVectorFile(
            {name: np.zeros(block.size)},
            native=True,
            control_spaces={name: block.basis_identity},
        ).write(input_path)
        output = work / "map.h5"
        units = self._grid_units(grid)
        km = np.asarray(
            [ureg.Quantity(1, units[d]).to("km").magnitude for d in grid.dims]
        )
        payload["control_sensitivities"] = dict(
            active=[name],
            input=str(input_path),
            gradient=str(work / "field.h5"),
            FieldExport=dict(
                control=name,
                input_role="primal",
                sampling_map=True,
                output=str(output),
                grid=dict(
                    origin_km=(np.asarray(grid.x0) * km).tolist(),
                    spacing_km=[
                        (b - a) * scale / (n - 1) if n > 1 else 0.0
                        for a, b, n, scale in zip(grid.x0, grid.x1, grid.n, km)
                    ],
                    counts=list(map(int, grid.n)),
                ),
            ),
        )
        payload["result_path"] = str(work)
        path = work / "request.json"
        path.write_text(json.dumps(payload, default=str))
        with (work / "mapping.log").open("w") as log:
            result = subprocess.run(
                [
                    solver,
                    "-nthreads",
                    "1",
                    "-j",
                    str(path),
                    "--smooth",
                    "--result-dir",
                    str(work),
                    "--tmp-directory",
                    str(work / "tmp"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(
                f"Local field mapping failed; see {work / 'mapping.log'}. "
                "The simulation geometry and property artifacts must be available locally."
            )
        with h5py.File(output) as h5:
            if "offsets" not in h5:
                raise RuntimeError(
                    "Local solver lacks field sampling-map support; rebuild it"
                )
        cache[key] = output
        return output

    def to_grid(
        self, grid: Any, key: Any, *, frozen: Any = np.nan, context: Any = None
    ) -> Any:
        if context is not None:
            raise ValueError(
                "Native field sampling uses the simulation geometry, not a Python EvaluationContext"
            )
        from scipy.sparse import csr_matrix

        if not isinstance(grid, CartesianGrid):
            raise ValueError("Field sampling requires a CartesianGrid")
        axes = ["x", "z"] if len(grid.dims) == 2 else ["x", "y", "z"]
        if list(grid.dims) != axes or (grid.system or "global") != "global":
            raise ValueError(
                "Field grids require ordered global Cartesian x/z or x/y/z axes"
            )
        block, descriptor, values = self._coefficients(key)
        path = self._sampling_map(block, descriptor, grid)
        total = int(np.prod(grid.n))
        image = np.full(total, frozen, dtype=float)
        mask = self.vector.space._mask_of(block)
        inactive = None if mask.all() else (~mask).astype(float)
        with h5py.File(path) as h5:
            for first in range(0, total, 32768):
                last = min(total, first + 32768)
                offsets = np.asarray(h5["offsets"][first : last + 1], dtype=np.int64)
                start, end = int(offsets[0]), int(offsets[-1])
                indices = np.asarray(h5["indices"][start:end])
                weights = np.asarray(h5["weights"][start:end])
                operator = csr_matrix(
                    (weights, indices, offsets - start),
                    shape=(last - first, block.size),
                )
                valid = np.asarray(h5["valid"][first:last], dtype=bool)
                if inactive is not None:
                    valid &= np.asarray(abs(operator) @ inactive) == 0
                image[first:last] = np.where(valid, operator @ values, frozen)
        field = xr.DataArray(
            image.reshape(grid.shape),
            dims=grid.dims[::-1],
            coords={
                d: np.linspace(a, b, n)
                for d, a, b, n in zip(grid.dims, grid.x0, grid.x1, grid.n)
            },
            name=block.prop or block.address,
        )
        field.attrs["representation"] = (
            "lumped_mass_gradient"
            if self.input_role == "dual"
            else "primal_control_field"
        )
        for dim, unit in self._grid_units(grid).items():
            field.coords[dim].attrs["units"] = unit
        return field

    def plot(
        self, key: str, *, grid: CartesianGrid, ax: Any = None, **kwargs: Any
    ) -> Any:
        """Plot a 2D mesh field using the same grid options as ControlVector.plot.

        Use ``lin.field(update, input_role="primal").plot("vp", grid=grid)``
        for an update that should be sampled without mass scaling.
        """
        from .controls import _plot_sampled_field

        return _plot_sampled_field(self.to_grid(grid, key), ax, **kwargs)

    def _grid_units(self, grid: CartesianGrid) -> dict[str, str]:
        """Resolve explicit and default coordinate units per axis."""
        return grid._units_by_axis(
            getattr(self.linearization.problem, "simulation", None)
        )

    def to_mesh(
        self,
        mesh: Any = None,
        key: Any = None,
        *,
        material: Any = None,
        units: Any = None,
    ) -> Any:
        from .property_mesh import PropertyMesh

        if units is None:
            simulation = getattr(self.linearization.problem, "simulation", None)
            units = simulation_default_units(simulation, "length")

        if key is None:
            if len(self.vector.space.blocks) != 1:
                raise ValueError("Select one control for native field conversion")
            key = self.vector.space.blocks[0]
        block, descriptor, values = self._coefficients(key)
        if mesh is None:
            mesh = descriptor["path"]
            material = descriptor["material"] if material is None else material
        if isinstance(mesh, (str, Path)) and Path(mesh).suffix.lower() in {
            ".h5",
            ".hdf5",
        }:
            mesh = PropertyMesh.read(mesh, material=material or descriptor["material"])
        if isinstance(mesh, PropertyMesh):
            if block.basis_identity != mesh.control_identity(block.transform):
                raise ValueError(
                    "PropertyMesh identity does not match the control basis"
                )
            values[~self.vector.space._mask_of(block)] = np.nan
            return mesh.to_mesh(values, name=block.prop or block.address, units=units)
        full = self.vector.space.to_sauce_vector(self.vector)
        full[self.vector.space.full_slices[block.name]] = values
        primal = self.vector.space.from_sauce_vector(full)
        return primal.to_mesh(mesh, key, material=material, units=units)

    def to_property(self, grid: Any, key: Any, *, frozen: Any = np.nan) -> Any:
        from frequensolve.model.property import Property

        return Property(self.to_grid(grid, key, frozen=frozen))
