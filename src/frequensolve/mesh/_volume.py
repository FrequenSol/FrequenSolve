"""Linear volume elements in cyclic (VTK/GMP) vertex order, with SI geometry."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from frequensolve.units import Q_, default_units

CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
)
TETS = np.array(
    [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
)
VTK = {10: 4, 14: 5, 13: 6, 12: 8, 11: 8}
VOLUME = {"tetra": 4, "pyramid": 5, "wedge": 6, "hexahedron": 8}
_LABELS = (
    "mesh_block_id",
    "gmsh:physical",
    "block_id",
    "material_id",
    "MaterialID",
    "RegionId",
    "domain",
)


def encode(points):
    """Pack one homogeneous batch into the shared mixed-cell wire layout."""
    points = np.asarray(points, dtype=float)
    count, n, dim = points.shape
    if dim != 3 or n not in (4, 5, 6, 8) or not np.isfinite(points).all():
        raise ValueError(
            "Expected finite tetrahedron, pyramid, prism or hexahedron vertices"
        )
    result = np.zeros((count, 25))
    result[:, 0] = n
    result[:, 1 : 1 + 3 * n] = points.reshape(count, 3 * n)
    return result


def elements(rows):
    if rows.shape[1] == 25:
        return rows
    return encode(np.where(CORNERS, rows[:, None, 1::2], rows[:, None, ::2]))


def combine(parts):
    return np.vstack(
        [elements(b) for b in parts] if any(b.shape[1] == 25 for b in parts) else parts
    )


def _gmp(path):
    """Read v2 vertex-defined elements using declared metadata positions."""
    vertices = {}
    cells = defaultdict(list)
    header = {}
    meta = {}
    count = 0
    section = None
    shapes = {"Tetras": 4, "Pyramids": 5, "Prisms": 6, "Hexas": 8}
    with path.open() as source:
        for line in source:
            line = line.split("!")[0].split("#")[0].strip()
            if not line:
                continue
            if line.startswith("$End"):
                if section != line[4:]:
                    raise ValueError("Mismatched GMP section terminator")
                if section in (*shapes, "Points") and count != int(
                    meta.get("Count", -1)
                ):
                    raise ValueError(f"Wrong number of GMP {section}")
                section = None
            elif line.startswith("$"):
                if section is not None:
                    raise ValueError(f"Unterminated GMP {section} section")
                section, meta, count = line[1:], {}, 0
            elif line.startswith("@"):
                key, value = line[1:].split("=", 1)
                (header if section is None else meta)[
                    key.strip()
                ] = value.strip().strip('"')
            elif section in ("Curves", "Triangles", "Quads", "Points", *shapes):
                row = line.split()
                count += 1

                def take(key, default):
                    if int(meta.get(key, 0)) > 0:
                        pos = int(meta[key]) - 1
                        if pos >= len(row) or row[pos] is None:
                            raise ValueError(f"Invalid GMP {key}")
                        value = row[pos]
                        row[pos] = None
                        return value
                    return default

                kind = take("TypePos", "Linear")
                index = int(take("IndexPos", count))
                tag = take("DomainPos", None)
                values = [a for a in row if a is not None]
                if kind.lower() in ("implicit", "arc", "spline", "bezier", "curved"):
                    raise ValueError(
                        "Tessellate curved GMP entities to a volume mesh before gravity integration"
                    )
                if section == "Points":
                    if index in vertices or len(values) != 3:
                        raise ValueError("Expected unique xyz GMP points")
                    vertices[index] = [float(a.replace("D", "E")) for a in values]
                elif section in shapes:
                    if len(values) != shapes[section]:
                        raise ValueError("Invalid GMP volume connectivity")
                    cells[
                        (int(tag) if tag is not None else None, shapes[section])
                    ].append(list(map(int, values)))
    if section is not None:
        raise ValueError(f"Unterminated GMP {section} section")
    if header.get("Dimension") != "3" or header.get("Version") != "2":
        raise ValueError("Expected a 3D GMP v2 mesh")
    scale = Q_(1, header.get("Units", default_units("length"))).to("m").magnitude
    for (tag, _), batch in cells.items():
        try:
            yield tag, np.array([[vertices[i] for i in row] for row in batch]) * scale
        except KeyError as exc:
            raise ValueError("Unknown GMP point id") from exc


def _blocks(points, ids, tags):
    if not len(ids):
        return
    if np.any(ids < 0) or np.any(ids >= len(points)):
        raise ValueError("Unknown volume mesh vertex")
    if tags is None:
        yield None, points[ids]
        return
    tags = np.asarray(tags).reshape(-1)
    if (
        len(tags) != len(ids)
        or not np.isfinite(tags).all()
        or not np.all(tags == np.floor(tags))
    ):
        raise ValueError("Expected one integer mesh block id per element")
    for tag in np.unique(tags):
        yield int(tag), points[ids[tags == tag]]


def linear_volume(grid):
    """Keep linear cells, tessellating higher-order volume maps when present."""
    import pyvista as pv

    if not isinstance(grid, pv.UnstructuredGrid):
        grid = grid.cast_to_unstructured_grid()
    kinds = set(grid.celltypes)
    if kinds - VTK.keys() - set(range(10)):
        grid = grid.tessellate(max_n_subdivide=2)
        if set(grid.celltypes) - VTK.keys() - set(range(10)):
            raise ValueError("Cannot tessellate these volume elements")
    return grid


def _read(path, fmt):
    scale = Q_(1, default_units("length")).to("m").magnitude
    if fmt == "gmp":
        yield from _gmp(path)
    elif fmt in {"vtu", "vtk", "pvtu"}:
        import pyvista as pv

        grid = linear_volume(pv.read(path))
        labels = next((grid.cell_data[k] for k in _LABELS if k in grid.cell_data), None)
        for kind, ids in grid.cells_dict.items():
            if kind not in VTK:
                continue
            if kind == 11:
                ids = ids[:, [0, 1, 3, 2, 4, 5, 7, 6]]
            yield from _blocks(
                np.asarray(grid.points, float) * scale,
                ids,
                None if labels is None else labels[grid.celltypes == kind],
            )
    else:
        try:
            import meshio
        except ImportError as exc:
            raise ImportError("Install meshio to read this volume mesh") from exc
        mesh = meshio.read(path, file_format="gmsh" if fmt in {"gmsh", "msh"} else None)
        labels = next((mesh.cell_data[k] for k in _LABELS if k in mesh.cell_data), None)
        if any(b.dim == 3 and b.type not in VOLUME for b in mesh.cells):
            import pyvista as pv

            grid = linear_volume(pv.from_meshio(mesh))
            tags = next(
                (grid.cell_data[k] for k in _LABELS if k in grid.cell_data), None
            )
            for kind, ids in grid.cells_dict.items():
                if kind in VTK:
                    yield from _blocks(
                        np.asarray(grid.points, float) * scale,
                        ids,
                        None if tags is None else tags[grid.celltypes == kind],
                    )
            return
        for i, b in enumerate(mesh.cells):
            if b.type in VOLUME:
                yield from _blocks(
                    np.asarray(mesh.points, float) * scale,
                    b.data,
                    None if labels is None else labels[i],
                )


def read_blocks(sim, model):
    """Group mixed cells by material, assigning implicit block IDs as in ModelBase."""
    path = Path(sim.mesh.file).expanduser()
    if (
        not path.is_absolute()
        and sim.project_path
        and (Path(sim.project_path) / path).is_file()
    ):
        path = Path(sim.project_path) / path
    if sim.mesh.root_patch is not None:
        raise ValueError("Supply the extracted volume mesh for a local gravity survey")
    if sim.mesh.mesh is not None or not sim.mesh.format:
        raise ValueError("Set mesh.file and mesh.format without a generator")
    used = {s.mesh_block_id for s in model.subdomains if s.mesh_block_id != -1}
    free = (i for i in range(1, len(model.subdomains) + len(used) + 1) if i not in used)
    labels = {
        next(free) if s.mesh_block_id == -1 else s.mesh_block_id: i
        for i, s in enumerate(model.subdomains)
    }
    if len(labels) != len(model.subdomains):
        raise ValueError("Repeated material block ID")
    grouped = defaultdict(list)
    for tag, p in _read(path, str(sim.mesh.format).lower()):
        if (
            tag is None
            or (tag == 0 and str(sim.mesh.format).lower() in {"msh", "gmsh"})
        ) and len(labels) == 1:
            tag = next(iter(labels))
        if tag not in labels:
            raise ValueError(f"Gravity mesh block {tag!r} has no matching material")
        if not np.all(np.isfinite(p)):
            raise ValueError("Nonfinite gravity mesh points")
        grouped[labels[tag]].append(p)
    if not grouped:
        raise ValueError("No volume elements in gravity mesh")
    return grouped


@lru_cache(None)
def subdivisions(n):
    """Child corners in parent shape functions. Preserve warped bilinear faces."""
    e = np.eye(n)
    if n == 4:
        a, b, c, d = e
        ab, ac, ad, bc, bd, cd = (
            (a + b) / 2,
            (a + c) / 2,
            (a + d) / 2,
            (b + c) / 2,
            (b + d) / 2,
            (c + d) / 2,
        )
        return (
            np.array(
                [
                    [a, ab, ac, ad],
                    [ab, b, bc, bd],
                    [ac, bc, c, cd],
                    [ad, bd, cd, d],
                    [ab, cd, ac, ad],
                    [ab, cd, ad, bd],
                    [ab, cd, bd, bc],
                    [ab, cd, bc, ac],
                ]
            ),
        )
    if n == 6:
        a, b, c = np.eye(3)
        ab, ac, bc = (a + b) / 2, (a + c) / 2, (b + c) / 2
        triangles = np.array([[a, ab, ac], [ab, b, bc], [ac, bc, c], [ab, bc, ac]])
        return (
            np.stack(
                [
                    np.kron(z, t)
                    for z in ([[1, 0], [0.5, 0.5]], [[0.5, 0.5], [0, 1]])
                    for t in triangles
                ]
            ),
        )
    local = (CORNERS[:, None, :] + CORNERS[None, :, :]) / 2
    basis = np.prod(
        np.where(CORNERS, local[:, :, None, :], 1 - local[:, :, None, :]), axis=3
    )
    if n == 8:
        return (basis,)
    if n == 5:
        # Four triangular subfaces on each side match a neighboring wedge
        # or tetrahedron. The four base quads match a neighboring brick.
        base, apex = e[:4], e[4]
        mid = (base + np.roll(base, -1, axis=0)) / 2
        upper = (base + apex) / 2
        center = base.mean(axis=0)
        pyramids = [[base[k], mid[k], center, mid[k - 1], upper[k]] for k in range(4)]
        pyramids.extend([[*upper, apex], [*upper, center]])
        tets = [[mid[k], center, upper[k], upper[(k + 1) % 4]] for k in range(4)]
        return np.array(pyramids), np.array(tets)
    raise ValueError("Unsupported volume topology")


@lru_cache(None)
def volume_rule(n):
    """Shape values, derivatives and reference weights at volume quadrature points."""
    if n == 4:
        return [(np.full(4, 0.25), np.vstack([-np.ones(3), np.eye(3)]), 1 / 6)]
    gauss = 0.5 + np.array([-1, 1]) / np.sqrt(12.0)
    if n == 6:
        face = [
            (v, np.vstack([-np.ones(2), np.eye(2)]), 1 / 6)
            for v in np.eye(3) / 2 + 1 / 6
        ]
    else:
        face = []
        for a in gauss:
            for b in gauss:
                u, v = np.where(CORNERS[:4, :2], [a, b], [1 - a, 1 - b]).T
                face.append(
                    (u * v, (2 * CORNERS[:4, :2] - 1) * np.column_stack([v, u]), 0.25)
                )
    result = []
    for z in gauss:
        for q, d, w in face:
            lower = np.column_stack([(1 - z) * d, -q])
            upper = np.column_stack([z * d, q])
            if n == 5:
                upper = np.array([[0.0, 0.0, 1.0]])
            result.append(
                (
                    np.r_[(1 - z) * q, z if n == 5 else z * q],
                    np.vstack([lower, upper]),
                    w / 2,
                )
            )
    return result


def volume_weights(vertices):
    """Average nodal shape functions with the physical volume measure."""
    weights = np.zeros(vertices.shape[:2])
    sign = None
    for values, grad, w in volume_rule(vertices.shape[1]):
        jac = np.linalg.det((vertices - vertices[:, :1]).transpose(0, 2, 1) @ grad)
        if sign is None:
            sign = np.sign(jac)
        if np.any(jac * sign <= 0) or not np.isfinite(jac).all():
            raise ValueError("Folded or degenerate gravity element")
        weights += w * np.abs(jac[:, None]) * values
    return weights / weights.sum(axis=1, keepdims=True)


def gradient_matrix(control):
    """Assemble the physical first-derivative map, including quadrature weights in km."""
    from scipy.sparse import csr_matrix, vstack

    blocks = []
    for ids in control.connectivity:
        vertices = control.nodes[ids] * 0.001
        rows = np.broadcast_to(
            np.arange(3 * len(ids)).reshape(-1, 3, 1), (len(ids), 3, ids.shape[1])
        )
        cols = np.broadcast_to(ids[:, None, :], rows.shape)
        for _, grad, w in volume_rule(ids.shape[1]):
            jac = (vertices - vertices[:, :1]).transpose(0, 2, 1) @ grad
            g = (grad @ np.linalg.inv(jac)).transpose(0, 2, 1)
            g *= np.sqrt(w * np.abs(np.linalg.det(jac)))[:, None, None]
            blocks.append(
                csr_matrix(
                    (g.ravel(), (rows.ravel(), cols.ravel())),
                    shape=(len(ids) * 3, len(control.nodes)),
                )
            )
    return vstack(blocks, format="csr") @ control.prolongation()
