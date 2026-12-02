"""Conforming radial-model meshing and native GMP export (optional Gmsh)."""

from __future__ import annotations

import threading
import uuid
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from frequensolve.model.radial import RadialModel

_GMSH_LOCK = threading.RLock()


def build_radial_mesh(
    model: RadialModel, path: Path, size: float, curvature_points: int
) -> None:
    """Mesh disjoint CAD material regions, preserving native boundary labels."""
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError("RadialModel.mesh requires frequensolve[meshing]") from exc

    with _GMSH_LOCK, ExitStack() as cleanup:
        if not gmsh.isInitialized():

            def finalize_session() -> None:
                if gmsh.isInitialized():
                    gmsh.finalize()

            cleanup.callback(finalize_session)
            # Leave the Python process's signal handlers alone, including in
            # worker threads where installing a signal handler raises.
            gmsh.initialize(interruptible=False)
        previous = gmsh.model.getCurrent()
        if previous:
            cleanup.callback(gmsh.model.setCurrent, previous)
        # A coarse global target must not clamp the geometry resolution of
        # small inclusions below the requested points around their circles.
        feature_radii = [min(layer["radii"]) for layer in model.layers]
        feature_radii.extend(
            item["radius"]
            for item in [item for item in model.inclusions if item.get("fitted", True)]
        )
        minimum_size = min(size / 20, 2 * np.pi * min(feature_radii) / curvature_points)
        options = {
            "General.Terminal": 0,
            "General.NumThreads": 1,
            "Mesh.MeshSizeMin": minimum_size,
            "Mesh.MeshSizeMax": size,
            "Mesh.MeshSizeFromCurvature": curvature_points,
            "Mesh.MeshSizeExtendFromBoundary": 0,
            "Mesh.ElementOrder": 1,
        }
        saved = {key: gmsh.option.getNumber(key) for key in options}
        name = "frequensolve_radial_" + uuid.uuid4().hex
        gmsh.model.add(name)
        cleanup.callback(gmsh.model.remove)
        cleanup.callback(gmsh.model.setCurrent, name)
        for key, value in options.items():
            cleanup.callback(gmsh.option.setNumber, key, saved[key])
            gmsh.option.setNumber(key, value)
        _generate(gmsh, model, path, size, curvature_points)


def _generate(
    gmsh: Any, model: RadialModel, path: Path, size: float, curvature_points: int
) -> None:
    """Fragment nested volumes and map each resulting entity to one material."""
    occ = gmsh.model.occ
    dim = model.dimension
    cx, cy = model.center
    objects = []
    for layer in model.layers:
        a, b = layer["radii"]
        if dim == 2:
            tag = occ.addDisk(cx, cy, 0, max(a, b), min(a, b))
            if b > a:
                occ.rotate([(2, tag)], cx, cy, 0, 0, 0, 1, np.pi / 2)
        else:
            assert model.z_limits is not None
            z0, z1 = model.z_limits
            tag = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, 1)
            occ.dilate([(3, tag)], cx, cy, z0, a, b, 1)
        objects.append((dim, tag))
    for item in [item for item in model.inclusions if item.get("fitted", True)]:
        c, r = item["center"], item["radius"]
        tag = occ.addDisk(*c, 0, r, r) if dim == 2 else occ.addSphere(*c, r)
        objects.append((dim, tag))
    if len(objects) > 1:
        _, mapping = occ.fragment(objects[:1], objects[1:])
    else:
        mapping = [objects]
    occ.synchronize()
    owner = {}
    # The outer region contains all inner regions in the Boolean map. Assign
    # outer first, then inner, then particles so no material volumes overlap.
    for i in reversed(range(len(model.layers))):
        for d, tag in mapping[i]:
            if d == dim:
                owner[tag] = model.layers[i]["mesh_block_id"]
    for i, item in enumerate(
        [item for item in model.inclusions if item.get("fitted", True)],
        len(model.layers),
    ):
        for d, tag in mapping[i]:
            if d == dim:
                owner[tag] = item["mesh_block_id"]
    exterior = gmsh.model.getBoundary(
        [(dim, t) for t in owner], combined=True, oriented=False
    )
    groups = defaultdict(list)
    for d, tag in exterior:
        label = "radial_outer"
        if dim == 3:
            bounds = gmsh.model.getBoundingBox(d, tag)
            tolerance = max(size * 1e-5, 1e-6)
            assert model.z_limits is not None
            for end, z in zip(("z_min", "z_max"), model.z_limits):
                if abs(bounds[2] - z) < tolerance and abs(bounds[5] - z) < tolerance:
                    label = end
                    break
        groups[label].append(tag)
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), size)
    if dim == 2:
        circular = [
            layer["radii"][0]
            for layer in model.layers
            if layer["radii"][0] == layer["radii"][1]
        ]
        if circular:
            # Match angular nodes across concentric interfaces. Independent
            # circle discretizations can create nearly tangential triangles
            # that invert when their straight chords become exact GMP arcs.
            sectors = max(
                curvature_points, int(np.ceil(2 * np.pi * max(circular) / size))
            )
            for _, curve in gmsh.model.getEntities(1):
                if gmsh.model.getType(1, curve) not in {"Circle", "Ellipse"}:
                    continue
                bounds = gmsh.model.getBoundingBox(1, curve)
                center = np.array(
                    [(bounds[0] + bounds[3]) / 2, (bounds[1] + bounds[4]) / 2]
                )
                radius = (bounds[3] - bounds[0]) / 2
                if (
                    np.allclose(center, model.center, rtol=0, atol=size * 1e-6)
                    and np.isclose(
                        radius, (bounds[4] - bounds[1]) / 2, rtol=0, atol=size * 1e-6
                    )
                    and any(
                        np.isclose(radius, r, rtol=0, atol=size * 1e-6)
                        for r in circular
                    )
                ):
                    gmsh.model.mesh.setTransfiniteCurve(curve, sectors + 1)
    if [item for item in model.inclusions if item.get("fitted", True)]:
        # Keep curved particle cells well shaped without spreading their small
        # boundary sizes through the whole domain. Physical refinement remains
        # the native adaptor's responsibility.
        inclusion_domains = {
            item["mesh_block_id"]
            for item in [item for item in model.inclusions if item.get("fitted", True)]
        }
        particle_boundaries = gmsh.model.getBoundary(
            [
                (dim, tag)
                for tag, domain in owner.items()
                if domain in inclusion_domains
            ],
            combined=False,
            oriented=False,
        )
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(
            distance,
            "CurvesList" if dim == 2 else "SurfacesList",
            sorted({tag for _, tag in particle_boundaries}),
        )
        gmsh.model.mesh.field.setNumber(
            distance, "Sampling", max(100, curvature_points)
        )
        transition = gmsh.model.mesh.field.add("MathEval")
        boundary_size = (
            2
            * np.pi
            * min(
                item["radius"]
                for item in [
                    item for item in model.inclusions if item.get("fitted", True)
                ]
            )
            / curvature_points
        )
        gmsh.model.mesh.field.setString(
            transition, "F", f"{boundary_size:.17g} + 0.5 * F{distance}"
        )
        gmsh.model.mesh.field.setAsBackgroundMesh(transition)
    gmsh.model.mesh.generate(dim)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(coords).reshape(-1, 3)[:, :dim]
    lookup = {int(tag): i + 1 for i, tag in enumerate(tags)}
    cells, domains = [], []
    element_type = 2 if dim == 2 else 4  # first-order triangles/tetrahedra
    for tag, domain in sorted(owner.items()):
        _, nodes = gmsh.model.mesh.getElementsByType(element_type, tag)
        block = np.asarray(nodes).reshape(-1, dim + 1)
        cells.extend([[lookup[int(n)] for n in row] for row in block])
        domains.extend([domain] * len(block))
    if not cells:
        raise RuntimeError("Radial mesh contains no volume elements")
    boundaries = {}
    for label, entities in groups.items():
        boundary = []
        for tag in entities:
            _, nodes = gmsh.model.mesh.getElementsByType(1 if dim == 2 else 2, tag)
            boundary.extend(
                [
                    [lookup[int(n)] for n in row]
                    for row in np.asarray(nodes).reshape(-1, dim)
                ]
            )
        boundaries[label] = boundary
    _write_gmp(model, path, points, np.array(cells), domains, boundaries)


def _write_gmp(
    model: RadialModel,
    path: Path,
    points: NDArray[np.float64],
    cells: NDArray[np.integer],
    domains: Sequence[int],
    boundaries: Mapping[str, Sequence[Sequence[int]]],
    quads: Sequence[Sequence[int]] = (),
    quad_domains: Sequence[int] = (),
    mesh_circles: Sequence[tuple[Sequence[float] | NDArray[np.float64], float]] = (),
) -> None:
    """Write GMP v2 with shared topology and exact circular edges in 2D."""
    dim = model.dimension
    # Normalize volume orientation independently of the external mesher.
    for row in cells:
        v = points[row - 1]
        determinant = np.linalg.det((v[1:] - v[0]).T)
        if abs(determinant) < np.finfo(float).tiny:
            raise ValueError("Degenerate radial mesh element")
        if determinant < 0:
            row[1], row[2] = row[2], row[1]
    lines = [
        "@Version = 2",
        "@SubVersion = 0",
        "@Patch = 0",
        f"@Dimension = {dim}",
        f"@Manifold = {dim}",
        f'@Units = "{model.units}"',
    ]

    def section(
        name: str, records: Sequence[str], domain: bool = False, indexed: bool = False
    ) -> None:
        lines.extend([f"${name}", f"@Count = {len(records)}", "@TypePos = 1"])
        if domain:
            lines.append("@DomainPos = 2")
        if indexed:
            lines.append("@IndexPos = 2")
        lines.extend(records)
        lines.append(f"$End{name}")

    def numbers(values: Iterable[float]) -> str:
        return " ".join(format(float(v), ".17g") for v in values)

    section(
        "Points",
        [f"Point {i} {numbers(p)}" for i, p in enumerate(points, 1)],
        indexed=True,
    )
    curved_edges = set()
    if dim == 2:
        edges: dict[tuple[int, ...], int] = {}
        for row in [*cells, *quads]:
            for a, b in zip(row, np.roll(row, -1)):
                edges.setdefault(tuple(sorted((a, b))), len(edges) + 1)
        circles: list[tuple[Sequence[float] | NDArray[np.float64], float]] = [
            (model.center, layer["radii"][0])
            for layer in model.layers
            if layer["radii"][0] == layer["radii"][1]
        ]
        circles.extend(
            (item["center"], item["radius"])
            for item in [item for item in model.inclusions if item.get("fitted", True)]
        )
        circles.extend(mesh_circles)
        records = []
        for edge in edges:
            a, b = edge
            record = f"Seg {a} {b}"
            for center, radius in circles:
                distance = np.linalg.norm(points[np.array(edge) - 1] - center, axis=1)
                if np.allclose(distance, radius, rtol=1e-9, atol=radius * 1e-10):
                    record = f"Arc {a} {b} {numbers(center)}"
                    curved_edges.add(edge)
                    break
            records.append(record)
        section("Curves", records)
        records = []
        for row, domain in zip(cells, domains):
            curved = any(
                tuple(sorted(edge)) in curved_edges
                for edge in ((row[0], row[1]), (row[1], row[2]), (row[2], row[0]))
            )
            records.append(f"{'TI' if curved else 'Linear'} {domain} " + numbers(row))
        section("Triangles", records, domain=True)
        if len(quads):
            section(
                "Quads",
                [
                    f"TI {domain} " + numbers(row)
                    for row, domain in zip(quads, quad_domains)
                ],
                domain=True,
            )
        boundary_ids = {
            label: [edges[tuple(sorted(edge))] for edge in rows]
            for label, rows in boundaries.items()
        }
    else:
        faces: dict[tuple[int, ...], int] = {}
        for rows in boundaries.values():
            for row in rows:
                faces.setdefault(tuple(sorted(row)), len(faces) + 1)
        section("Triangles", ["Linear " + numbers(row) for row in faces])
        section(
            "Tetras",
            [f"Linear {domain} " + numbers(row) for row, domain in zip(cells, domains)],
            domain=True,
        )
        boundary_ids = {
            label: [faces[tuple(sorted(row))] for row in rows]
            for label, rows in boundaries.items()
        }
    lines.extend(["$BoundarySets", f"@Count = {len(boundaries)}"])
    for i, (label, rows) in enumerate(boundaries.items(), 1):
        vertices = sorted({node for row in rows for node in row})
        ids = boundary_ids[label]
        lines.extend(
            [
                f"Set({i},{dim - 1},{label}){{",
                f"Point {len(vertices)}",
                numbers(vertices),
                f"Tri {len(ids) if dim == 3 else 0}",
            ]
        )
        if dim == 3:
            lines.append(numbers(ids))
        lines.extend(["Quad 0", f"Edge {len(ids) if dim == 2 else 0}"])
        if dim == 2:
            lines.append(numbers(ids))
        lines.append("}")
    lines.append("$EndBoundarySets")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def build_sector_mesh(
    model: RadialModel,
    path: Path,
    sectors: int,
    *,
    core: str = "triangles",
    core_radius: float | NDArray[np.float64] | None = None,
) -> None:
    """Create an exact circular seed with a triangular core and annular quads."""
    if model.dimension != 2:
        raise ValueError("Sector seeds currently require a 2D model")
    if (
        isinstance(sectors, bool)
        or not isinstance(sectors, (int, np.integer))
        or sectors < 4
    ):
        raise ValueError("sectors must be an integer >= 4")
    if not model.layers or any(
        a != b for a, b in (layer["radii"] for layer in model.layers)
    ):
        raise ValueError("Sector seeds require concentric circular layers")
    if any(item.get("fitted", True) for item in model.inclusions):
        raise ValueError("Sector seeds require material-only inclusions (fitted=False)")
    if core not in {"triangles", "ogrid"} or (core == "ogrid" and sectors != 4):
        raise ValueError("core must be triangles or ogrid (four sectors only)")
    if core_radius is not None:
        if core != "triangles":
            raise ValueError("core_radius requires core='triangles'")
        if (
            np.ndim(core_radius) != 0
            or not 0 < core_radius < model.layers[0]["radii"][0]
        ):
            raise ValueError(
                "core_radius must be positive and smaller than the innermost layer radius"
            )
        core_radius = float(core_radius)
    angle = np.arange(sectors) * (2 * np.pi / sectors)
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    points = np.vstack(
        [
            model.center,
            *[model.center + layer["radii"][0] * unit for layer in model.layers],
        ]
    )
    triangles, quads, quad_domains = [], [], []
    for j in range(sectors):
        k = (j + 1) % sectors
        triangles.append([1, 2 + j, 2 + k])
        for i, layer in enumerate(model.layers[1:], 1):
            inner, outer = 2 + (i - 1) * sectors, 2 + i * sectors
            quads.append([inner + j, outer + j, outer + k, inner + k])
            quad_domains.append(layer["mesh_block_id"])
    outer = 2 + (len(model.layers) - 1) * sectors
    boundary = [[outer + j, outer + (j + 1) % sectors] for j in range(sectors)]
    mesh_circles = []
    if core_radius is not None:
        inner = len(points) + 1
        points = np.vstack([points, model.center + core_radius * unit])
        triangles = []
        for j in range(sectors):
            k = (j + 1) % sectors
            triangles.append([1, inner + j, inner + k])
            quads.append([inner + j, 2 + j, 2 + k, inner + k])
            quad_domains.append(model.layers[0]["mesh_block_id"])
        mesh_circles.append((model.center, core_radius))
    if core == "ogrid":
        inner = len(points) + 1
        points = np.vstack(
            [points, model.center + 0.5 * model.layers[0]["radii"][0] * unit]
        )
        core_domain = model.layers[0]["mesh_block_id"]
        quads.append([inner + j for j in range(4)])
        quad_domains.append(core_domain)
        for j in range(4):
            k = (j + 1) % 4
            quads.append([inner + j, 2 + j, 2 + k, inner + k])
            quad_domains.append(core_domain)
        triangles = []
    _write_gmp(
        model,
        path,
        points,
        np.asarray(triangles),
        [model.layers[0]["mesh_block_id"]] * len(triangles),
        {"radial_outer": boundary},
        quads,
        quad_domains,
        mesh_circles=mesh_circles,
    )
