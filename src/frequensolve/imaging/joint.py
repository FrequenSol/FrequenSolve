"""Composition of survey objectives over an ordered union of physical controls."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .controls import ControlSpace, ControlState, ControlVector, _same_basis
from .operators import Normal


class Composable:
    """Algebra shared by configured surveys, deferred surveys and sums."""

    def __add__(self, other: Any) -> JointProblem:
        if not isinstance(other, Composable):
            return NotImplemented
        return JointProblem((*self._terms(), *other._terms()))

    def __mul__(self, weight: Any) -> JointProblem:
        if isinstance(weight, bool) or not isinstance(weight, Real):
            return NotImplemented
        return JointProblem(tuple((float(weight) * w, p) for w, p in self._terms()))

    __rmul__ = __mul__

    def __radd__(self, other: Any) -> Composable:
        if isinstance(other, int) and other == 0:
            return self
        return NotImplemented

    def _terms(self) -> tuple[tuple[float, Any], ...]:
        return ((1.0, self),)

    def with_penalties(self, *penalties: Any) -> JointProblem:
        """Add geological residuals once, outside all survey and frequency sums."""
        from .geology import _Constraint

        if not penalties or not all(isinstance(p, _Constraint) for p in penalties):
            raise TypeError("Expected Match or CrossGradient constraints")
        result = (
            copy.copy(self)
            if isinstance(self, JointProblem)
            else JointProblem(self._terms())
        )
        result._penalties += tuple(penalties)
        result._bound = None
        return result


class ImagingSurvey(Composable):
    """An ImagingProblem declaration awaiting its shared control space."""

    def __init__(self, simulation: Any, *, observed: Any, **options: Any) -> None:
        self.simulation = simulation
        self.options = dict(options, observed=observed)

    def with_controls(self, controls: Any, *, name: str | None = None) -> Any:
        from .problem import ImagingProblem

        options = self.options.copy()
        if name:
            options.setdefault("name", name)
        return ImagingProblem(self.simulation, controls=controls, **options)

    def parameterized(self, *, subdomain: str, **properties: Any) -> ImagingSurvey:
        """Return a separate survey with exact physical relationships on one layer."""
        result = copy.copy(self)
        result.simulation = copy.deepcopy(self.simulation)
        layers = [s for s in result.simulation.model.subdomains if s.name == subdomain]
        if len(layers) != 1:
            raise ValueError(f"Expected one subdomain named {subdomain!r}")
        for key, value in properties.items():
            layers[0].set_property(key, value)
        return result

    def _uses(self, spec: Any) -> bool:
        identity = getattr(spec, "_field_id", None)
        if not identity:
            raise TypeError(
                "Shared survey binding requires controls defined with MaterialField"
            )
        for layer in self.simulation.model.subdomains:
            if spec.subdomain and spec.subdomain != layer.name:
                continue
            if any(
                item["id"] == identity for item in layer.properties.bindings.values()
            ):
                return True
        return False


class JointProblem(Composable):
    """A weighted sum with one physical state and survey-specific forward maps."""

    name = "joint"
    smoothing = None
    patches = None
    propagation_domain = "joint"

    def __init__(
        self,
        terms: tuple[tuple[float, Any], ...],
        *,
        names: tuple[str, ...] | None = None,
        binding: Any = None,
        scales: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if not terms or any(not np.isfinite(w) or w < 0 for w, p in terms):
            raise ValueError("Objective weights must be finite and nonnegative")
        self.terms = tuple((w, p) for w, p in terms if w)
        if not self.terms:
            raise ValueError("An objective needs at least one positive weight")
        self._names = names or tuple(f"survey_{i}" for i in range(len(self.terms)))
        self._binding = binding
        self._scales = scales or {}
        self._active: tuple[str, ...] | None = None
        self._state: ControlState | None = None if binding is None else binding.state
        self._order: tuple[str, ...] = ()
        self._penalties: tuple[Any, ...] = ()
        self._bound: tuple[Any, ...] | None = None

    def _terms(self) -> tuple[tuple[float, Any], ...]:
        if self._binding is not None:
            raise ValueError(
                "Add surveys to the named forward mapping before binding controls"
            )
        if self._penalties or self._active:
            raise ValueError(
                "Combine surveys before applying joint restrictions or penalties"
            )
        return self.terms

    @property
    def problems(self) -> tuple[Any, ...]:
        return tuple(p for w, p in self.terms)

    @property
    def datasets(self) -> dict[str, Any]:
        """Survey problems in the active stage, keyed by their data names."""
        return dict(zip(self._names, self.problems, strict=True))

    @property
    def simulation(self) -> Any:
        return (
            self._binding.simulation
            if self._binding is not None
            else self.problems[0].simulation
        )

    @property
    def backend(self) -> Any:
        return (
            self._binding.backend
            if self._binding is not None
            else self.problems[0].backend
        )

    @property
    def workdir(self) -> Any:
        if self._binding is not None:
            return self._binding.workdir
        return self.problems[0].workdir / "joint"

    @property
    def site(self) -> Any:
        if self._binding is not None:
            return self._binding.site
        sites = [p.site for p in self.problems]
        if any(s is not sites[0] for s in sites):
            raise ValueError("Persistent execution requires a common site")
        return sites[0]

    def with_controls(self, controls: Any) -> JointProblem:
        """Select each survey's reachable fields without cloning shared unknowns."""
        if self._binding is not None:
            from .problem import _control_layout, _rebind_surveys

            result = _rebind_surveys(
                self._binding, _control_layout(controls, self.full_space), self.state
            )
            result._penalties = self._penalties
            return result
        if not all(isinstance(p, ImagingSurvey) for p in self.problems):
            raise ValueError("Bind shared controls to a sum of unbound surveys")
        if not isinstance(controls, ControlSpace):
            controls = ControlSpace(controls)
        from .controls import MeshParameters
        from .problem import _project_path

        # Relative paths belong to the first project in the sum. All surveys
        # use that file, including surveys based in different projects.
        base = _project_path(self.problems[0].simulation)
        specs = controls.specs.copy()
        for key, spec in list(specs.items()):
            if isinstance(spec, MeshParameters):
                path = Path(spec.property_space(key).artifact)
                if not path.is_absolute():
                    specs[key] = replace(spec, artifact=str(base / path))
        used: set[str] = set()
        selections = []
        for p in self.problems:
            selected = {k: s for k, s in specs.items() if p._uses(s)}
            if not selected:
                raise ValueError(f"No controls reach survey {p.simulation.name!r}")
            used.update(selected)
            selections.append(ControlSpace(**selected))
        if used != set(controls.keys):
            raise ValueError(f"Unused controls: {sorted(set(controls.keys) - used)}")
        joined = JointProblem(
            tuple(
                (w, p.with_controls(space, name=f"survey_{i}"))
                for i, ((w, p), space) in enumerate(zip(self.terms, selections))
            )
        )
        joined._order = controls.keys
        joined._penalties = self._penalties
        return joined

    def _initialize(self) -> ControlState:
        """Validate shared identities, support and accepted states after discovery."""
        if any(isinstance(p, ImagingSurvey) for p in self.problems):
            raise ValueError("Bind controls with .with_controls(...) before solving")
        blocks: dict[str, Any] = {}
        specs: dict[str, Any] = {}
        identities: dict[str, str] = {}
        vectors: dict[str, Any] = {}
        from ._backend import fingerprint

        references: dict[str, str] = {}
        for p in self.problems:
            state = p.state
            if state is None:
                raise ValueError(f"Survey {p.name!r} did not resolve its controls")
            if state.scaling:
                raise ValueError("Source scaling is not supported by joint objectives")
            for b in p.space.resolved_blocks:
                spec = p.space.specs[b.key]
                fid = getattr(spec, "_field_id", None)
                if fid and identities.setdefault(fid, b.name) != b.name:
                    raise ValueError(
                        f"A shared field needs one control name for {b.name}"
                    )
                if fid:
                    layers = [
                        s
                        for s in p.simulation.model.subdomains
                        if s.name == b.subdomain
                    ]
                    layer = layers[0]
                    descriptor = next(
                        item
                        for item in layer.properties.bindings.values()
                        if item["id"] == fid
                    )
                    data = (
                        layer.fields
                        if descriptor["kind"] == "field"
                        else layer.properties
                    )
                    ref = data[descriptor["key"]].reference
                    if ref.darr is not None:
                        signature = fingerprint(
                            data=ref.darr.values,
                            coords={
                                str(k): v.values for k, v in ref.darr.coords.items()
                            },
                            dims=ref.darr.dims,
                            units=ref.units,
                        )
                    else:
                        signature = fingerprint(reference=ref)
                    if references.setdefault(fid, signature) != signature:
                        raise ValueError(
                            f"Different reference values for shared field {b.name!r}"
                        )
                # One specification may resolve several qualified properties.
                # A second spec cannot silently extend that group by key.
                if b.key in specs and spec is not specs[b.key] and b.name not in blocks:
                    raise ValueError(f"Ambiguous control key {b.key!r}")
                if b.name in blocks:
                    old = blocks[b.name]
                    original = specs[old.key]
                    if (
                        spec is not original
                        and (not fid or fid != getattr(original, "_field_id", None))
                    ) or b.key != old.key:
                        raise ValueError(
                            f"Distinct controls named {b.name!r}. Reuse the same field or give each control a unique id."
                        )
                    if (
                        b.size != old.size
                        or not _same_basis(b, old)
                        or b.value_units != old.value_units
                        or not np.array_equal(b.lower, old.lower)
                        or not np.array_equal(b.upper, old.upper)
                        or not np.array_equal(vectors[b.name], state[b.name])
                    ):
                        raise ValueError(
                            f"Incompatible shared control {b.name!r}: verify reference, basis, bounds and current values"
                        )
                    if b.kind == "mesh" and (
                        not b.basis_identity or not old.basis_identity
                    ):
                        raise ValueError(
                            f"Cannot verify shared mesh identity for {b.name!r}"
                        )
                    continue
                blocks[b.name] = b
                specs[b.key] = spec
                vectors[b.name] = state[b.name]
                if b.kind not in ("scalar", "mesh", "profile", "grid"):
                    raise ValueError(f"Unsupported joint control {b.name!r} ({b.kind})")
        order = self._order or tuple(specs)
        space = ControlSpace(**{key: specs[key] for key in order})
        space._set_blocks(
            [block for key in order for block in blocks.values() if block.key == key]
        )
        return ControlState(
            space, np.concatenate([vectors[name] for name in space.blocks])
        )

    @property
    def state(self) -> ControlState:
        if self._state is None:
            self._state = self._initialize()
        return self._state

    @state.setter
    def state(self, value: ControlState) -> None:
        if not self.full_space.equivalent(value.space):
            raise ValueError("Joint state does not match this model")
        self._state = value

    @property
    def full_space(self) -> ControlSpace:
        return self.state.space

    @property
    def space(self) -> ControlSpace:
        space = self.full_space
        if self._active is not None:
            space = space.restrict(self._active)
        # A shared coefficient remains visible if any experiment observes it.
        masks: dict[str, Any] = {}
        for p in self.problems:
            for b in p.space.resolved_blocks:
                if b.name in space.blocks:
                    mask = p.space._mask_of(b)
                    if b.name in masks:
                        masks[b.name] |= mask
                    else:
                        masks[b.name] = mask.copy()
        return (
            space.with_support(masks)
            if any(not m.all() for m in masks.values())
            else space
        )

    def vector(self, state: ControlState | None = None) -> ControlVector:
        return (self.state if state is None else state).vector(self.space)

    def state_from(self, vector: Any) -> ControlState:
        if isinstance(vector, ControlState):
            if not self.full_space.equivalent(vector.space):
                raise ValueError("Joint state does not match this model")
            return vector
        return self.state.with_update(self.space, vector)

    def restrict(
        self,
        *,
        active: Any = None,
        frequencies: Any = None,
        datasets: Any = None,
        band: Any = None,
        **options: Any,
    ) -> JointProblem:
        names = (
            self._names
            if datasets is None
            else ((datasets,) if isinstance(datasets, str) else tuple(datasets))
        )
        if not names or len(set(names)) != len(names) or set(names) - set(self._names):
            raise ValueError("Unknown, duplicate or empty joint dataset selection")
        if isinstance(frequencies, Mapping):
            if set(frequencies) - set(names):
                raise ValueError("Frequency selection refers to an inactive survey")
            bands = frequencies
        else:
            bands = dict.fromkeys(
                names,
                frequencies if frequencies is not None and len(frequencies) else None,
            )
        by_name = dict(zip(self._names, self.terms, strict=True))
        result = copy.copy(self)
        result._state = self.state
        result._bound = None
        result._names = names
        selected = []
        for name in names:
            weight, child = by_name[name]
            domain = getattr(child, "propagation_domain", "frequency")
            kwargs = dict(options)
            if domain == "frequency":
                kwargs["frequencies"] = bands.get(name)
            elif bands.get(name) is not None:
                raise ValueError(f"{name} does not solve frequencies")
            if domain == "time":
                kwargs["band"] = band
            selected.append((weight, child.restrict(**kwargs)))
        result.terms = tuple(selected)
        if active is not None:
            result._active = self.space.restrict(active).blocks
        return result

    def _child_state(self, state: ControlState, name: str, child: Any) -> ControlState:
        """Restrict the full physical state, including coefficients frozen in this stage."""
        scales = self._scales.get(name, {})
        target = child.full_space
        return ControlState(
            target,
            np.concatenate(
                [
                    state.values[state.space.full_slices[block]]
                    * scales.get(block, 1.0)
                    for block in target.blocks
                ]
            ),
        )

    def forward(self, v: Any = None) -> dict[str, Any]:
        state = self.state if v is None else self.state_from(v)
        return {
            k: p.forward(self._child_state(state, k, p))
            for k, p in self.datasets.items()
        }

    def observed_vector(self) -> dict[str, Any]:
        return {k: p.observed_vector() for k, p in self.datasets.items()}

    def residual(self, v: Any = None) -> dict[str, Any]:
        state = self.state if v is None else self.state_from(v)
        return {
            k: p.residual(self._child_state(state, k, p))
            for k, p in self.datasets.items()
        }

    def identity(self) -> dict[str, Any]:
        return {
            "surveys": [
                (k, w, p.identity())
                for k, (w, p) in zip(self._names, self.terms, strict=True)
            ],
            "active": self._active,
            "order": self._order,
            "penalties": [term.identity() for term in self._penalties],
        }

    def linearize(
        self, v: Any = None, *, gradient: bool = True, receiver_diagonal: Any = None
    ) -> JointLinearization:
        state = self.state if v is None else self.state_from(v)
        if self._bound is None:
            self._bound = tuple(term.bind(self) for term in self._penalties)
        penalties = [(1.0, term.linearize(state, gradient)) for term in self._bound]
        parts = []
        for name, (w, p) in zip(self._names, self.terms, strict=True):
            child = self._child_state(state, name, p)
            kwargs = (
                {}
                if receiver_diagonal is None
                else {"receiver_diagonal": receiver_diagonal}
            )
            part = p.linearize(
                child if self._binding is not None else child.vector(p.space),
                gradient=gradient,
                **kwargs,
            )
            parts.append((w, part))
        return JointLinearization(self, state, parts + penalties)

    def value(self, v: Any = None) -> float:
        return self.linearize(v, gradient=False).value

    def gradient(self, v: Any = None) -> ControlVector:
        result = self.linearize(v).gradient
        assert result is not None
        return result

    def normal(self, v: Any = None) -> Normal:
        return self.linearize(v, gradient=False).normal


class JointLinearization:
    """A sum of survey actions. All vector transfers use named physical blocks."""

    def __init__(
        self, problem: JointProblem, state: ControlState, parts: list[tuple[float, Any]]
    ) -> None:
        self.problem = problem
        self.state = state
        self.space = problem.space
        self.point = state.vector(self.space)
        self.parts = tuple(parts)
        self.value = sum(w * part.value for w, part in parts)
        count = len(problem.terms)
        named = dict(zip(problem._names, parts[:count], strict=True))
        self.report = {key: w * p.value for key, (w, p) in named.items()}
        self.job = {key: getattr(p, "job", None) for key, (_, p) in named.items()}
        self.predicted = {
            key: p.predicted for key, (_, p) in named.items() if hasattr(p, "predicted")
        }
        self._units = tuple(problem._scales.get(key, {}) for key in named) + ({},) * (
            len(parts) - count
        )
        self.report.update(
            {f"penalty_{i}": w * p.value for i, (w, p) in enumerate(parts[count:])}
        )
        self.gradient = (
            None
            if any(part.gradient is None for _, part in parts)
            else self._sum([part.gradient for _, part in parts])._as_gradient()
        )

    def _sum(
        self, values: list[ControlVector], *, diagonal: bool = False
    ) -> ControlVector:
        """Apply the transpose of each block restriction, respecting support."""
        out = np.zeros(self.space.full_size)
        target = self.space.full_slices
        for (w, part), v, scale in zip(self.parts, values, self._units):
            local = v.space.to_sauce_vector(v)
            for name, sl in v.space.full_slices.items():
                if name in target:
                    # The diagonal of Sᵀ H S needs both factors. A gradient
                    # is a covector, so it needs only the transpose.
                    factor = scale.get(name, 1.0)
                    out[target[name]] += (
                        w * (factor**2 if diagonal else factor) * local[sl]
                    )
        return self.space.from_sauce_vector(out)

    @property
    def jobs(self) -> tuple[Any, ...]:
        return tuple(
            job
            for w, p in self.parts
            for job in getattr(p, "jobs", (getattr(p, "job", None),))
            if job is not None
        )

    @property
    def receiver_diagonal(self) -> ControlVector:
        return self._sum(
            [p.receiver_diagonal for w, p in self.parts[: len(self.problem.terms)]],
            diagonal=True,
        )

    @property
    def normal(self) -> Normal:
        return Normal(self)

    def apply_normal(self, direction: Any) -> ControlVector:
        return self.apply_normal_batch([direction])[0]

    def apply_normal_batch(
        self, directions: Any, *, cache: bool = True
    ) -> list[ControlVector]:
        """Apply survey normals, retaining only one child's products at a time.

        Pass cache=False for one-use probe directions. A projection that
        vanishes on a survey's active support needs no native solve.
        """
        full = [self.space.to_sauce_vector(d) for d in directions]
        if not full:
            return []
        source = self.space.full_slices
        out = np.zeros((len(full), self.space.full_size))
        for (weight, part), scale in zip(self.parts, self._units, strict=True):
            slices = [
                (source[name], sl, scale.get(name, 1.0))
                for name, sl in part.space.full_slices.items()
                if name in source
            ]
            batch, rows = [], []
            for row, direction in enumerate(full):
                local = np.zeros(part.space.full_size)
                for joint, child, factor in slices:
                    local[child] = factor * direction[joint]
                projected = part.space.from_sauce_vector(local)
                if np.any(projected.values):
                    batch.append(projected)
                    rows.append(row)
            if not batch:
                continue
            if not hasattr(part, "apply_normal_batch"):
                raise NotImplementedError(
                    "This survey has no normal operator. Use a first-order optimizer such as LBFGS."
                )
            products = part.apply_normal_batch(batch, cache=cache)
            for row, product in zip(rows, products, strict=True):
                image = part.space.to_sauce_vector(product)
                for joint, child, factor in slices:
                    out[row, joint] += weight * factor * image[child]
            del products
        return [self.space.from_sauce_vector(v) for v in out]

    def trial(self, v: Any, *, gradient: bool = False) -> JointLinearization:
        return self.problem.linearize(v, gradient=gradient)
