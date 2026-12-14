"""Native curved seed meshes for 2D radial models, written as GMP."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from frequensolve.model.radial import RadialModel


def _write_gmp(
    model: RadialModel,
    path: Path,
    points: NDArray[np.float64],
    triangles: NDArray[np.integer],
    triangle_domains: Sequence[int],
    boundaries: Mapping[str, Sequence[Sequence[int]]],
    quads: Sequence[Sequence[int]] = (),
    quad_domains: Sequence[int] = (),
    mesh_circles: Sequence[tuple[Sequence[float] | NDArray[np.float64], float]] = (),
) -> None:
    """Write a 2D GMP v2 mesh whose circular edges are exact arcs."""
    for row in triangles:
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
        "@Dimension = 2",
        "@Manifold = 2",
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
    edges: dict[tuple[int, ...], int] = {}
    for row in [*triangles, *quads]:
        for a, b in zip(row, np.roll(row, -1)):
            edges.setdefault(tuple(sorted((a, b))), len(edges) + 1)
    circles: list[tuple[Sequence[float] | NDArray[np.float64], float]] = [
        (model.center, layer["radii"][0]) for layer in model.layers
    ]
    circles.extend(mesh_circles)
    curved_edges = set()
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
    for row, domain in zip(triangles, triangle_domains):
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
    lines.extend(["$BoundarySets", f"@Count = {len(boundaries)}"])
    for i, (label, rows) in enumerate(boundaries.items(), 1):
        vertices = sorted({node for row in rows for node in row})
        ids = [edges[tuple(sorted(edge))] for edge in rows]
        lines.extend(
            [
                f"Set({i},1,{label}){{",
                f"Point {len(vertices)}",
                numbers(vertices),
                "Tri 0",
                "Quad 0",
                f"Edge {len(ids)}",
                numbers(ids),
                "}",
            ]
        )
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
    attach = "author that mesh elsewhere and attach it with MeshManager(file=...)"
    if model.dimension != 2:
        raise ValueError(f"RadialModel.mesh seeds 2D models; for a 3D pipe, {attach}")
    if (
        isinstance(sectors, bool)
        or not isinstance(sectors, (int, np.integer))
        or sectors < 4
    ):
        raise ValueError("sectors must be an integer >= 4")
    if not model.layers:
        raise ValueError("Add at least one layer before meshing")
    if any(a != b for a, b in (layer["radii"] for layer in model.layers)):
        raise ValueError(
            f"RadialModel.mesh seeds concentric circular layers; for elliptical "
            f"layers, {attach}"
        )
    fitted = [item["name"] for item in model.inclusions if item.get("fitted", True)]
    if fitted:
        raise ValueError(
            f"RadialModel.mesh does not fit inclusion surfaces ({', '.join(fitted)}); "
            f"add them without fitted=True to make them material-only, or {attach}"
        )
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
