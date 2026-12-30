"""Import external volume files into GMP. Sauce constructs all mesh topology."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from frequensolve.units import Q_, default_units

_SECTIONS = {4: "Tetras", 5: "Pyramids", 6: "Prisms", 8: "Hexas"}
_LABELS = (
    "mesh_block_id",
    "gmsh:physical",
    "block_id",
    "material_id",
    "MaterialID",
    "RegionId",
    "domain",
)


def read_volume(source: Any) -> Any:
    import pyvista as pv

    if source.suffix.lower() == ".msh":
        import meshio  # type: ignore[import-untyped]

        return pv.from_meshio(meshio.read(source))
    return pv.read(source)


def stage_volume(
    grid: Any,
    ctx: Any,
    name: str,
    *,
    blocks: Any = None,
    width: Any = None,
    units: Any = "m",
    domains: Any = None,
) -> tuple[Any, ...]:
    """Translate connectivity and quadratic edge data, retaining one native root per cell."""
    from pyvista import CellType

    points = np.asarray(grid.points, dtype=float)
    if width is not None:
        plane = points[:, [0, 2, 1]]
        points = np.vstack([plane + [0, width / 2, 0], plane - [0, width / 2, 0]])
    if not np.isfinite(points).all():
        raise ValueError("Expected finite volume coordinates")
    if blocks is None:
        blocks = next((grid.cell_data[k] for k in _LABELS if k in grid.cell_data), None)
        if blocks is None:
            if domains is not None and len(domains) != 1:
                raise ValueError("An untagged mesh requires a single material block")
            blocks = np.full(grid.n_cells, next(iter(domains)) if domains else 1)
    tags = np.asarray(blocks).reshape(-1)
    if (
        tags.size != grid.n_cells
        or not np.isfinite(tags).all()
        or (tags != np.floor(tags)).any()
    ):
        raise ValueError("Expected one integer material block per cell")
    sections: dict[str, list[tuple[int, np.ndarray]]] = {}
    curves = {}
    quadratic = {
        CellType.QUADRATIC_TETRA: 4,
        CellType.QUADRATIC_PYRAMID: 5,
        CellType.QUADRATIC_WEDGE: 6,
        CellType.QUADRATIC_HEXAHEDRON: 8,
        CellType.QUADRATIC_TRIANGLE: 3,
        CellType.QUADRATIC_QUAD: 4,
        CellType.BIQUADRATIC_QUAD: 4,
        CellType.TRIQUADRATIC_HEXAHEDRON: 8,
    }
    for i, cell in enumerate(grid.cell):
        if cell.dimension < (3 if width is None else 2):
            continue
        if (cell.dimension == 2) != (width is not None):
            raise ValueError("Specify width only for 2D reservoir sections")
        if domains is not None and tags[i] not in domains:
            raise ValueError(f"No material for mesh block {int(tags[i])}")
        ids = np.asarray(cell.point_ids, dtype=int)
        if cell.type == CellType.VOXEL:
            ids = ids[[0, 1, 3, 2, 4, 5, 7, 6]]
        if cell.type in quadratic:
            ids = ids[: quadratic[cell.type]]
            # Face/volume-interior nodes need an explicit GMP map unless affine.
            if cell.type in (
                CellType.BIQUADRATIC_QUAD,
                CellType.TRIQUADRATIC_HEXAHEDRON,
            ):
                for part in [*cell.faces, cell]:
                    if not np.allclose(
                        part.points[-1],
                        part.points[
                            : len(part.edges) if part.dimension == 2 else 8
                        ].mean(axis=0),
                    ):
                        raise ValueError(
                            "Supply native GMP geometry for curved face or volume interiors"
                        )
            for edge in cell.edges:
                a, b, mid = edge.point_ids
                a, b = sorted((a, b))
                chord = points[b] - points[a]
                bend = 4 * points[mid] - 2 * (points[a] + points[b])
                if np.any(bend):
                    curves[a, b] = np.r_[chord + bend, chord - bend]
                    if width is not None:
                        curves[a + grid.n_points, b + grid.n_points] = curves[a, b]
        elif cell.type not in {
            CellType.TRIANGLE,
            CellType.QUAD,
            CellType.TETRA,
            CellType.PYRAMID,
            CellType.WEDGE,
            CellType.HEXAHEDRON,
            CellType.VOXEL,
        }:
            raise ValueError(
                f"No lossless GMP import for {cell.type.name}. Supply native curved GMP geometry."
            )
        if width is not None:
            if np.any(grid.points[ids, 2]):
                raise ValueError(
                    "A Sauce section uses x and depth in the first two coordinates"
                )
            ids = np.r_[ids, ids + grid.n_points]
        sections.setdefault(_SECTIONS[len(ids)], []).append((int(tags[i]), ids))
    if not sections:
        raise ValueError("Expected volume cells or a reservoir section with width")
    used = np.unique(
        np.concatenate([ids for rows in sections.values() for _, ids in rows])
    )
    number = np.zeros(len(points), dtype=int)
    number[used] = np.arange(1, len(used) + 1)
    if ctx is None or ctx.path is None:
        return name + ".gmp", used
    path = ctx.path / (name + ".gmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:

        def section(key: Any, count: int, meta: Any = "") -> None:
            print(f"${key}\n@Count = {count}\n@TypePos = 1", file=out)
            if meta:
                print(meta, file=out)

        print(
            f'@Version = 2\n@Dimension = 3\n@Manifold = 3\n@Units = "{units}"', file=out
        )
        section("Points", len(used), "@IndexPos = 2")
        for j in used:
            print("Point", number[j], *points[j], file=out)
        print("$EndPoints", file=out)
        if curves:
            section("Curves", len(curves))
            for (a, b), tangents in curves.items():
                print("Herm", number[a], number[b], 0, 6, *tangents, file=out)
            print("$EndCurves", file=out)
        for section_name, rows in sections.items():
            section(section_name, len(rows), "@DomainPos = 2")
            for tag, ids in rows:
                print("TI" if curves else "Linear", tag, *number[ids], file=out)
            print(f"$End{section_name}", file=out)
    return str(path.relative_to(ctx.project_path)), used


def material_bounds(sim: Any, subdomain: str, units: Any) -> dict[str, Any]:
    """Infer profile extents from file coordinates only. Native mesh controls need no bounds."""
    source = Path(sim.project_path) / sim.mesh.file
    if source.suffix.lower() == ".gmp":
        points = []
        active = False
        scale = default_units("length")
        with source.open() as stream:
            for raw in stream:
                line = raw.strip()
                if line.startswith("@Units"):
                    scale = line.split("=", 1)[1].strip().strip('"')
                if line == "$EndPoints":
                    break
                if line == "$Points":
                    active = True
                elif active and line.startswith("Point "):
                    points.append([float(s) for s in line.split()[-3:]])
        xyz = np.asarray(points)
    else:
        grid = read_volume(source)
        if subdomain is not None:
            tag = next(
                s.mesh_block_id for s in sim.model.subdomains if s.name == subdomain
            )
            labels = next(
                (grid.cell_data[k] for k in _LABELS if k in grid.cell_data), None
            )
            if labels is not None:
                grid = grid.extract_cells(labels == tag)
        xyz = grid.points
        scale = default_units("length")
    if not len(xyz):
        raise ValueError(
            "No vertex coordinates for this profile. Supply explicit profile knots."
        )
    xyz = Q_(xyz, scale).to(units).magnitude
    return {axis: (float(x.min()), float(x.max())) for axis, x in zip("xyz", xyz.T)}
