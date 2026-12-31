"""Physical-space quadrature for local, sparse geological priors.

The reference implementation integrates on a linear subdivision of a frozen
property artifact. It never interpolates from the wavefield or joins DOF indices.
"""

from __future__ import annotations

from math import factorial
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from .property_mesh import PropertyMesh


class Quadrature:
    """Lumped nodal means and piecewise linear spatial gradients in metres."""

    def __init__(self, mesh: PropertyMesh):
        import pyvista as pv

        self.mesh = mesh
        grid = pv.UnstructuredGrid(mesh.cells, mesh.cell_types, mesh.points)
        self.grid = grid.triangulate()
        d = mesh.dimension
        if not np.array_equal(self.grid.points, mesh.points) or np.any(
            self.grid.celltypes != (10 if d == 3 else 5)
        ):
            raise ValueError(
                "Cannot subdivide property cells while preserving their vertex map"
            )
        self.axes = [0, 1, 2] if d == 3 else [0, 2]
        self.vertices = np.asarray(self.grid.cells).reshape(-1, d + 2)[:, 1:]
        xyz = mesh.points[self.vertices][:, :, self.axes]
        edges = xyz[:, 1:] - xyz[:, :1]
        volumes = abs(np.linalg.det(edges)) / factorial(d)
        if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0):
            raise ValueError("Degenerate cells in geological quadrature")
        self.weights = volumes / volumes.sum()
        self.nodal = np.bincount(
            self.vertices.ravel(),
            np.repeat(self.weights / (d + 1), d + 1),
            minlength=len(mesh.points),
        )
        self.inverse = np.linalg.inv(edges)
        coeffs = np.concatenate(
            (-self.inverse.sum(axis=2, keepdims=True), self.inverse), axis=2
        )
        self.gradients = tuple(
            self._operator(coeffs[:, k, :], self.vertices) for k in range(d)
        )

    def _operator(self, weights: Any, vertices: Any) -> csr_matrix:
        rows = np.repeat(np.arange(len(vertices)), vertices.shape[1])
        return csr_matrix(
            (weights.ravel(), (rows, vertices.ravel())),
            shape=(len(vertices), len(self.mesh.points)),
        )

    def sample(self, target: Quadrature) -> csr_matrix:
        """Interpolate constrained coefficients to another mesh's physical vertices."""
        if self is target:
            return self.mesh.basis
        if self.axes != target.axes:
            raise ValueError("Geological constraints require equal physical dimensions")
        points = target.mesh.points
        cells = np.asarray(self.grid.find_containing_cell(points))
        if np.any(cells < 0):
            raise ValueError(
                "Geological constraint meshes must cover the same physical support"
            )
        vertices = self.vertices[cells]
        delta = (points - self.mesh.points[vertices[:, 0]])[:, self.axes]
        rest = np.einsum("ni,nij->nj", delta, self.inverse[cells])
        weights = np.column_stack([1 - rest.sum(axis=1), rest])
        if not np.isfinite(weights).all() or np.min(weights) < -1.0e-7:
            raise ValueError("Invalid geometric transfer between geological meshes")
        return self._operator(weights, vertices) @ self.mesh.basis
