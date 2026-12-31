"""Soft petrophysical and structural relationships on shared material fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit, logit

from frequensolve.model.property import PropertyExpression
from frequensolve.units import Q_, is_quantity

from ._geological_mesh import Quadrature
from .controls import _constant_value
from .property_mesh import PropertyMesh


def _scale(matrix: Any, factor: Any) -> csr_matrix:
    """Scale local rows without allocating a diagonal operator."""
    return matrix.multiply(np.asarray(factor).reshape(-1, 1)).tocsr()


@dataclass
class _Sample:
    """Sampled physical quantity and sparse derivative of its magnitude."""

    q: Any
    jac: csr_matrix

    def to(self, units: Any) -> _Sample:
        factor = Q_(1, self.q.units).to(units).magnitude
        return _Sample(self.q.to(units), self.jac * factor)


def _evaluate(node: Any, fields: dict[str, _Sample], zeros: csr_matrix) -> _Sample:
    """Differentiate smooth material arithmetic in the operands' physical units."""
    if "field" in node:
        return fields[node["field"]]
    if "value" in node:
        return _Sample(Q_(node["value"], node.get("units") or "1"), zeros)
    op = node.get("op")
    if op in ("convert", "magnitude", "neg", "log", "exp", "sqrt"):
        a = _evaluate(node["arg"], fields, zeros)
        if op == "neg":
            return _Sample(-a.q, -a.jac)
        if op in ("convert", "magnitude"):
            value = a.to(node["units"])
            return (
                value if op == "convert" else _Sample(Q_(value.q.magnitude), value.jac)
            )
        if op == "sqrt":
            q = a.q**0.5
            return _Sample(q, _scale(a.jac, 0.5 / q.magnitude))
        a = a.to("1")
        if op == "log":
            return _Sample(np.log(a.q), _scale(a.jac, 1 / a.q.magnitude))
        return _Sample(np.exp(a.q), _scale(a.jac, np.exp(a.q.magnitude)))
    if op not in ("add", "sub", "mul", "div", "pow"):
        raise ValueError(
            f"Unsupported geological expression {node}. Use smooth MaterialField arithmetic."
        )
    a, b = (_evaluate(arg, fields, zeros) for arg in node["args"])
    if op in ("add", "sub"):
        b = b.to(a.q.units)
        sign = 1 if op == "add" else -1
        return _Sample(a.q + sign * b.q, a.jac + sign * b.jac)
    if op == "mul":
        return _Sample(
            a.q * b.q, _scale(a.jac, b.q.magnitude) + _scale(b.jac, a.q.magnitude)
        )
    if op == "div":
        q = a.q / b.q
        return _Sample(q, _scale(a.jac - _scale(b.jac, q.magnitude), 1 / b.q.magnitude))
    b = b.to("1")
    power = b.q.magnitude
    if b.jac.nnz:
        a = a.to("1")
        if np.any(a.q.magnitude <= 0):
            raise ValueError("A controlled exponent requires a positive base")
    q = a.q**power
    jac = _scale(a.jac, power * np.power(a.q.magnitude, power - 1.0))
    if b.jac.nnz:
        jac += _scale(b.jac, q.magnitude * np.log(a.q.magnitude))
    return _Sample(q, jac)


def _transform(reference: float, coeff: np.ndarray, transform: str) -> tuple[Any, Any]:
    if transform == "identity":
        return reference + coeff, 1.0
    if transform == "log":
        result = reference * np.exp(coeff)
        return result, result
    if transform == "logit":
        result = expit(logit(reference) + coeff)
        return result, result * (1.0 - result)
    if transform == "inverse":
        result = 1 / (1 / reference + coeff)
        return result, -(result**2)
    raise ValueError(f"Unsupported geological control transform {transform}")


class _Constraint:
    def __init__(self, first: Any, second: Any, *, std: Any, weight: float):
        self.first = PropertyExpression.from_value(first)
        self.second = PropertyExpression.from_value(second)
        self.inputs = (self.first - self.second)._inputs
        if not self.inputs:
            raise ValueError("A geological constraint requires a MaterialField")
        self.std = std
        self.weight = float(weight)
        value = std.magnitude if is_quantity(std) else std
        if np.ndim(value) or not np.isfinite(value) or value <= 0:
            raise ValueError("std must be a finite positive scalar")
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and nonnegative")

    def identity(self) -> dict[str, Any]:
        return dict(
            kind=type(self).__name__,
            first=self.first.to_fs(),
            second=self.second.to_fs(),
            fields={k: f.identity for k, f in self.inputs.items()},
            std=str(self.std),
            weight=self.weight,
        )

    def bind(self, problem: Any) -> _BoundConstraint:
        return _BoundConstraint(self, problem)


class Match(_Constraint):
    """Penalize the volume mean of half the squared standardized mismatch.

    Both operands may be expressions. A bare std uses the left operand's units.
    """

    def __init__(self, first: Any, second: Any, *, std: Any, weight: float = 1.0):
        super().__init__(first, second, std=std, weight=weight)


class CrossGradient(_Constraint):
    """Penalize nonparallel gradients of interpolated physical values.

    A bare std uses the product of operand units per square metre.
    """

    def __init__(self, first: Any, second: Any, *, std: Any = 1.0, weight: float = 1.0):
        super().__init__(first, second, std=std, weight=weight)


class _BoundConstraint:
    """Keep geometry immutable and share it across trial points and stages."""

    def __init__(self, term: _Constraint, problem: Any):
        self.term = term
        space = problem.full_space
        by_id = {
            getattr(space.specs[b.key], "_field_id", None): b
            for b in space.resolved_blocks
        }
        self.blocks = {}
        meshes = {}
        by_basis = {}
        for name, field in term.inputs.items():
            block = by_id.get(field.identity)
            if block is None:
                raise ValueError(
                    f"Constraint field {name!r} is missing from the control space. Pass a quantity for a fixed value."
                )
            if _constant_value(field._reference) is None:
                raise ValueError(
                    f"Geological priors require a constant reference for {name!r}"
                )
            self.blocks[name] = block
            if block.kind == "scalar":
                continue
            if block.kind != "mesh":
                raise ValueError("Geological priors support mesh and scalar inputs")
            owner = next(p for p in problem.problems if block.name in p.space.blocks)
            labels = [s.name for s in owner.simulation.model.subdomains]
            material = labels.index(block.subdomain) + 1
            spec = space.specs[block.key]
            from pathlib import Path

            path = Path(spec.property_space(block.key).artifact)
            if not path.is_absolute():
                path = Path(owner.simulation.project_path) / path
            key = (path, material)
            if key not in by_basis:
                mesh = PropertyMesh.read(path, material=material)
                by_basis[key] = Quadrature(mesh)
            mesh = by_basis[key].mesh
            if (
                block.basis_identity != mesh.control_identity(block.transform)
                or mesh.basis.shape[1] != block.size
            ):
                raise ValueError(f"Geological mesh does not match control {name!r}")
            meshes[name] = by_basis[key]
        self.rule = max(meshes.values(), key=lambda r: len(r.vertices), default=None)
        if self.rule is None and isinstance(term, CrossGradient):
            raise ValueError("CrossGradient requires spatial controls")
        self.rows = 1 if self.rule is None else len(self.rule.mesh.points)
        self.maps = {}
        for name, block in self.blocks.items():
            if name in meshes:
                assert self.rule is not None
                basis = meshes[name].sample(self.rule)
            else:
                basis = csr_matrix(np.ones((self.rows, 1)))
            start = space.full_slices[block.name].start
            self.maps[name] = csr_matrix(
                (basis.data, basis.indices + start, basis.indptr),
                shape=(self.rows, space.full_size),
            )

    def linearize(self, state: Any, gradient: bool) -> _PenaltyLinearization:
        fields = {}
        coeff = state.values
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            for name, block in self.blocks.items():
                field = self.term.inputs[name]
                basis = self.maps[name]
                ref = _constant_value(field._reference)
                assert ref is not None
                values, derivative = _transform(ref, basis @ coeff, block.transform)
                fields[name] = _Sample(
                    Q_(values, field.units or "1"), _scale(basis, derivative)
                )
            zero = csr_matrix((self.rows, state.space.full_size))
            a, b = (
                _evaluate(expr.node, fields, zero)
                for expr in (self.term.first, self.term.second)
            )
            if isinstance(self.term, Match):
                b = b.to(a.q.units)
                weights = self.rule.nodal if self.rule else np.ones(1)
                scale = self._factor(weights, a.q.units)
                residual = scale * (a.q.magnitude - b.q.magnitude)
                jac = _scale(a.jac - b.jac, scale)
            else:
                residual, jac = self._cross(a, b)
        return _PenaltyLinearization(state.space, residual, jac, gradient)

    def _factor(self, weights: Any, units: Any) -> Any:
        std = self.term.std
        divisor = std.to(units).magnitude if is_quantity(std) else std
        return np.sqrt(self.term.weight * weights) / divisor

    def _cross(self, a: _Sample, b: _Sample) -> tuple[Any, Any]:
        assert self.rule is not None
        ops = self.rule.gradients
        factor = self._factor(
            self.rule.weights, a.q.units * b.q.units / Q_(1, "m**2").units
        )

        def spatial(sample: _Sample) -> list[_Sample]:
            values = np.broadcast_to(sample.q.magnitude, (self.rows,))
            return [_Sample(op @ values, op @ sample.jac) for op in ops]

        g, h = spatial(a), spatial(b)
        residual = []
        jac = []
        for i, j in [(0, 1)] if len(ops) == 2 else [(1, 2), (2, 0), (0, 1)]:
            residual.append(factor * (g[i].q * h[j].q - g[j].q * h[i].q))
            jac.append(
                _scale(
                    _scale(g[i].jac, h[j].q)
                    + _scale(h[j].jac, g[i].q)
                    - _scale(g[j].jac, h[i].q)
                    - _scale(h[i].jac, g[j].q),
                    factor,
                )
            )
        return np.concatenate(residual), vstack(jac, format="csr")


class _PenaltyLinearization:
    """Sparse local residual derivative. Normal actions reuse the same stencil."""

    jobs: tuple[Any, ...] = ()

    def __init__(self, space: Any, residual: Any, jac: Any, gradient: bool):
        if not np.isfinite(residual).all() or not np.isfinite(jac.data).all():
            raise ValueError("Nonfinite geological residual or derivative")
        self.space = space
        self.value = 0.5 * float(residual @ residual)
        self.jac = jac
        self.gradient = (
            space.from_sauce_vector(jac.T @ residual)._as_gradient()
            if gradient
            else None
        )

    def apply_normal_batch(self, directions: Any, *, cache: bool = True) -> list[Any]:
        x = np.column_stack([self.space.to_sauce_vector(d) for d in directions])
        y = self.jac.T @ (self.jac @ x)
        return [self.space.from_sauce_vector(row) for row in y.T]
