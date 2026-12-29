"""Build integration leaves and retain their map to the initial material nodes."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree

from frequensolve.mesh._volume import (
    CORNERS,
    TETS,
    combine,
    encode,
    read_blocks,
    subdivisions,
    volume_weights,
)
from frequensolve.mesh.mesh_generators import HexMeshGenerator, TetMeshGenerator
from frequensolve.model.layered._utils import _surface_units
from frequensolve.model.layered.model import LayeredModel
from frequensolve.units import Q_, default_units, is_quantity


def counts(sim):
    mesh = sim.mesh.mesh
    if sim.mesh.file or (mesh is not None and not isinstance(mesh, HexMeshGenerator)):
        raise ValueError("Expected a layered generator for the initial gravity mesh")
    n = getattr(mesh, "n", None)
    if n is None:
        return (8, 8, 1)
    if len(n) != 3 or any(int(i) != i or i < 1 for i in n):
        raise ValueError("Expected three positive initial element counts")
    return tuple(map(int, n))


def _layer(sim, model, layer):
    from ._gravity import _points

    nx, ny, nz = counts(sim)
    x, y = [
        np.linspace(*bounds, n + 1)
        for bounds, n in ((model.x_limits_in("m"), nx), (model.y_limits_in("m"), ny))
    ]
    a, b = np.meshgrid(x, y, indexing="ij")
    xy = _points(x=a, y=b)
    horizons = []
    for s in (model.upper_surface(layer), model.lower_surface(layer)):
        z = model._property_on_samples(s.depth, xy)
        z = Q_(np.asarray(z), _surface_units(s)).to("m").magnitude
        horizons.append(np.broadcast_to(z, a.size).reshape(a.shape))
    top, bottom = horizons
    if (
        not np.isfinite(horizons).all()
        or np.any(top == bottom)
        or np.any(top > bottom)
        and np.any(top < bottom)
    ):
        raise ValueError(f"Invalid gravity geometry in layer {layer.name!r}")
    ids = np.indices((nx, ny, nz)).reshape(3, -1).T[:, None] + CORNERS
    i, j, k = ids.transpose(2, 0, 1)
    z = top[i, j] + (bottom[i, j] - top[i, j]) * (k / nz)
    corners = np.stack([x[i], y[j], z], axis=-1)
    if isinstance(sim.mesh.mesh, TetMeshGenerator):
        return [corners[:, TETS].reshape(-1, 4, 3)]
    return [corners]


def roots(sim, model):
    """Use the original mesh and its material domains, independent of observation values."""
    if sim.mesh.file is not None:
        blocks = read_blocks(sim, model)
        for index, domain in enumerate(model.subdomains):
            if blocks.get(index):
                yield domain, blocks[index]
        return
    if not isinstance(model, LayeredModel) or not model.layers:
        raise ValueError(
            "Supply a 3D volume mesh with material block IDs or a layered model"
        )
    if model.boreholes or model.regions or model.implicit_surfaces:
        raise ValueError(
            "Supply a conforming volume mesh with material block IDs for embedded geometry"
        )
    for layer in model.layers:
        yield layer, _layer(sim, model, layer)


def nodes(batches):
    """Number material nodes once within a subdomain, including shared mixed faces."""
    xyz = np.concatenate([p.reshape(-1, 3) for p in batches])
    points, ids = np.unique(xyz, axis=0, return_inverse=True)
    ids = ids.ravel()
    cuts = np.cumsum([len(p) * p.shape[1] for p in batches])[:-1]
    return points, [
        idx.reshape(p.shape[:2]) for idx, p in zip(np.split(ids, cuts), batches)
    ]


def _metres(value):
    if isinstance(value, dict):
        value = Q_(
            value["value"], value.get("units", default_units("length"))
        ) * value.get("scale", 1.0)
    return float(
        (value if is_quantity(value) else Q_(value, default_units("length")))
        .to("m")
        .magnitude
    )


def _grading(grading, distance):
    d0, d1 = _metres(grading.d0), _metres(grading.d1)
    if not 0 <= d0 < d1:
        raise ValueError("Receiver grading requires 0 <= d0 < d1")
    factor = grading.factor
    if factor is None:
        factor = grading.extra.get("factor_max", grading.extra.get("factor_min", 1))

    def axis(value, key):
        return value.get(key, 1) if isinstance(value, dict) else value

    t = np.clip((d1 - distance) / (d1 - d0), 0.0, 1.0)
    return np.maximum.reduce(
        [1 + (axis(factor, k) - 1) * t ** axis(grading.power, k) for k in "xyz"]
    )


def _resolution(layer):
    """Estimate material bandwidth from fixed input samples and basis supports."""
    from ._gravity import _density_sources

    varying = False
    spacing = np.full(3, np.inf)
    for source in _density_sources(layer):
        control = getattr(source, "control", None)
        if control is not None:
            varying = True
            axes = getattr(control, "axes", (getattr(control, "axis", None),))
            coordinates = (
                control.axis_coordinates
                if hasattr(control, "axes")
                else (getattr(control, "coordinates", ()),)
            )
            for key, values, unit in zip(
                axes, coordinates, getattr(control, "axis_units", ())
            ):
                if key in ("x", "y", "z", "depth") and len(values) > 1:
                    i = "xyz".index("z" if key == "depth" else key)
                    dx = (
                        Q_(
                            np.min(np.abs(np.diff(values))),
                            unit or default_units("length"),
                        )
                        .to("m")
                        .magnitude
                    )
                    spacing[i] = min(spacing[i], dx)
            source = source.reference
        data = source._loaded_data()
        if data is not None:
            for k in set(data.dims) & {"x", "y", "z", "depth"}:
                if data.sizes[k] < 2:
                    continue
                varying = True
                i = "xyz".index("z" if k == "depth" else k)
                values = data.coords[k]
                dx = (
                    Q_(
                        np.min(np.abs(np.diff(values.values))),
                        values.attrs.get("units") or default_units("length"),
                    )
                    .to("m")
                    .magnitude
                )
                spacing[i] = min(spacing[i], dx)
        varying |= bool(source.expression_symbols)
    return varying, spacing


def _receiver_split(p, tree, grading, level):
    """Use the distance to each element box, pruning remote stations with a tree."""
    lo, hi = p.min(axis=1), p.max(axis=1)
    center = (lo + hi) / 2
    d1 = _metres(grading.d1)
    distance = np.full(len(p), d1)
    radius = np.linalg.norm(hi - lo, axis=1) / 2 + d1
    eligible = np.flatnonzero(tree.query(center)[0] < radius)
    for i in eligible:
        candidates = tree.data[tree.query_ball_point(center[i], radius[i])]
        gap = np.maximum(np.maximum(lo[i] - candidates, candidates - hi[i]), 0.0)
        distance[i] = np.min(np.linalg.norm(gap, axis=1), initial=d1)
    return _grading(grading, distance) > 2**level


def _leaves(points, ids, tree, grading, varying, spacing):
    """Refine recursively in parent coordinates, independent of the trial coefficients."""
    weights = (
        np.broadcast_to(
            np.eye(points.shape[1]), (len(points), points.shape[1], points.shape[1])
        )
        if ids is not None
        else None
    )
    pending = [(points, ids, weights, 0)]
    total = len(points)
    while pending:
        p, index, w, level = pending.pop()
        center = p.mean(axis=1)
        split = np.zeros(len(p), bool)
        if varying or grading:
            radius = np.linalg.norm(p - center[:, None], axis=2).max(axis=1)
            distance = tree.query(center)[0]
            if varying:
                # Resolve spatial data and sample the fastest-changing part of the
                # kernel preferentially. Constant density is integrated analytically.
                split |= (level < 3) & (
                    (level == 0)
                    | (distance < 2.5 * radius)
                    | np.any(np.ptp(p, axis=1) > spacing * 1.001, axis=1)
                )
            if grading:
                split |= _receiver_split(p, tree, grading, level)
        if np.any(~split):
            kept = p[~split]
            op = None
            averages = volume_weights(kept)
            if index is not None:
                op = (index[~split], np.einsum("ij,ijk->ik", averages, w[~split]))
            yield kept, op, np.einsum("ij,ijk->ik", averages, kept)
        if np.any(split):
            total += (9 if p.shape[1] == 5 else 7) * int(np.sum(split))
            if total > 2_000_000 or level >= 10:
                raise ValueError(
                    "Gravity refinement exceeds the local integration budget. Reduce receiver grading."
                )
            for rule in subdivisions(p.shape[1]):
                children = (rule[None] @ p[split, None]).reshape(-1, rule.shape[1], 3)
                idx = child_w = None
                if w is not None:
                    idx = np.repeat(index[split], len(rule), axis=0)
                    child_w = (rule[None] @ w[split, None]).reshape(
                        -1, rule.shape[1], w.shape[2]
                    )
                pending.append((children, idx, child_w, level + 1))


def _pack(p):
    if p.shape[1] == 8:
        lo, hi = p.min(axis=1), p.max(axis=1)
        code = np.sum((p == hi[:, None, :]) * np.array([1, 2, 4]), axis=2)
        if np.all((p == lo[:, None, :]) | (p == hi[:, None, :])) and np.all(
            np.sort(code, axis=1) == np.arange(8)
        ):
            # Reordering is harmless only if every reference edge is a box edge.
            flip = code ^ code[:, [0]]
            if (
                np.all(np.isin(flip[:, [1, 3, 4]], [1, 2, 4]))
                and np.all(flip[:, 2] == (flip[:, 1] ^ flip[:, 3]))
                and np.all((flip[:, 4:] ^ flip[:, :4]) == flip[:, 4, None])
            ):
                return np.stack([lo, hi], axis=2).reshape(len(p), 6)
    return encode(p)


def integration(sim, model):
    """Yield the cell geometry and sample locations in exactly the native covector order."""
    from ._gravity import _density_sources, _points, stations

    tree = cKDTree(stations(sim)[0])
    grading = getattr(sim.mesh.adapt, "receiver_grading", None)
    for layer, batches in roots(sim, model):
        if "rho" not in layer.properties:
            raise ValueError(f"Layer {layer.name!r} needs density for gravity")
        varying, spacing = _resolution(layer)
        controls = [
            v.control
            for v in _density_sources(layer)
            if getattr(getattr(v, "control", None), "kind", None) == "volume_nodes"
        ]
        ids = [None] * len(batches)
        if controls:
            xyz, ids, constraints = material_tree(sim, batches)
            batches = [xyz[b] for b in ids]
            if any(
                c.constraints != constraints
                or not np.array_equal(c.nodes, xyz)
                or len(c.connectivity) != len(ids)
                or any(not np.array_equal(a, b) for a, b in zip(c.connectivity, ids))
                for c in controls
            ):
                raise ValueError(
                    "The initial gravity mesh has changed since binding the control"
                )
        geometry = []
        centers = []
        operators = []
        for batch, index in zip(batches, ids):
            for p, op, centroid in _leaves(
                batch, index, tree, None if controls else grading, varying, spacing
            ):
                geometry.append(_pack(p))
                centers.append(centroid)
                if op is not None:
                    columns, values = op
                    rows = np.broadcast_to(np.arange(len(p))[:, None], columns.shape)
                    operators.append(
                        csr_matrix(
                            (values.ravel(), (rows.ravel(), columns.ravel())),
                            shape=(len(p), len(xyz)),
                        )
                    )
        samples = _points(**dict(zip("xyz", np.vstack(centers).T)))
        if operators:
            samples.attrs["_volume_basis"] = (
                vstack(operators, format="csr") @ controls[0].prolongation()
            )
        yield layer, combine(geometry), samples


def material_tree(sim, batches):
    """Refine nodal controls once. Constrain new trace nodes to coarser neighbors."""
    from ._gravity import stations

    xyz, connectivity = nodes(batches)
    grading = getattr(sim.mesh.adapt, "receiver_grading", None)
    if grading is None:
        return xyz, connectivity, []
    tree = cKDTree(stations(sim)[0])
    vertices = list(xyz)
    # Each vertex knows which accepted coarse elements contain it, including
    # those on which it is a hanging node. Children inherit the intersection.
    coarse = [set() for _ in vertices]
    accepted = []
    constraints = []
    serial = 0
    for level in range(11):
        pending = []
        for ids in connectivity:
            mark = _receiver_split(xyz[ids], tree, grading, level)
            if not mark.all():
                final = ids[~mark]
                accepted.append(final)
                for row in final:
                    for node in row:
                        coarse[node].add(serial)
                    serial += 1
            if mark.any():
                pending.append(ids[mark])
        if not pending:
            return xyz, accepted, constraints
        if (
            serial + sum((10 if b.shape[1] == 5 else 8) * len(b) for b in pending)
            > 2_000_000
            or level == 10
        ):
            raise ValueError(
                "Material mesh exceeds the local refinement budget. Reduce receiver grading."
            )
        created = {}
        connectivity = []
        for ids in pending:
            for rule in subdivisions(ids.shape[1]):
                # Reuse repeated corners within siblings and across mixed faces.
                shape, reverse = np.unique(
                    rule.reshape(-1, rule.shape[-1]), axis=0, return_inverse=True
                )
                local = np.empty((len(ids), len(shape)), dtype=np.int64)
                for j, weights in enumerate(shape):
                    nonzero = np.flatnonzero(weights)
                    if len(nonzero) == 1:
                        local[:, j] = ids[:, nonzero[0]]
                        continue
                    for i, row in enumerate(ids[:, nonzero]):
                        key = tuple(
                            sorted(zip(row.tolist(), weights[nonzero].tolist()))
                        )
                        if key not in created:
                            index = len(vertices)
                            created[key] = index
                            vertices.append(weights[nonzero] @ xyz[row])
                            owners = set.intersection(*(coarse[node] for node in row))
                            coarse.append(owners)
                            if owners:
                                constraints.append((index, key))
                        local[i, j] = created[key]
                connectivity.append(
                    local[:, reverse.ravel()].reshape(-1, rule.shape[1])
                )
        xyz = np.asarray(vertices)
