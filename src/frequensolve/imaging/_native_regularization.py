"""Sauce-owned model energies and proximal callbacks for imaging workflows."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np

from frequensolve._property_names import property_default_units
from frequensolve.inversion.optimization import _shares_arrays
from frequensolve.units import (
    Q_,
    UnitDefaults,
    _assumed_inputs,
    is_quantity,
    simulation_unit_defaults,
)

from ._artifacts import (
    ControlVectorFile,
    SmoothingConfig,
    _fractional_scales,
    control_smoothing,
    unqualified_block_name,
)
from ._block_digest import block_digest
from .controls import ControlSpace, ControlState, ControlVector
from .jobs import RegularizationJob
from .regularization import (
    TGV,
    TV,
    BoundRegularization,
    Regularization,
    Scaled,
    Sum,
    Tikhonov,
    _BoundScaled,
    _BoundSum,
    _SymmetricModelOperator,
)


@dataclass(frozen=True)
class NativeRegularization(Regularization):
    """Native Tikhonov, TV or TGV on the full material control field.

    Sauce evaluates the energy and solves constrained proximal problems using
    native control bases, including mesh controls. TV/TGV use split-Bregman
    shrinkage; epsilon controls splitting, not smoothing of the norm. Weights
    and amplitude normalization are resolved once at the stage's first model;
    wavelength weights use the local length ``L(x) = lambda*v(x)/f`` (sizing
    wavespeed of that model, largest frequency, no ``2*pi``).
    ``reference`` is an optional complete ControlState; fixed DOFs contribute
    their actual values to the energy. Without it, the model itself is regularized.
    ``fractional_scales={"ss": Q_(800, "m/s"), "rho": Q_(2000, "kg/m**3")}``
    optionally evaluates each named block's energy on its coefficients
    divided by that fixed positive reference scale. A scale has the units of
    the block's coefficients: the property's for ``identity`` blocks, their
    reciprocal for ``inverse`` ones, none for ``log`` and ``logit`` ones. A
    quantity is converted into the block's units when the regularization
    binds; a bare number is read in the simulation's default units of the
    property (SI unless ``Project(units=...)`` says otherwise, so the bare
    density above is ``2000.0``). This overrides amplitude normalization for
    named blocks and is frozen in the native context. Unlisted blocks retain
    their existing scaling; log controls already represent relative changes
    and normally need no extra scale.
    """

    smoothing: Any = None
    reference: Optional[ControlState] = None
    iterations: int = 1000
    relative_tolerance: float = 1e-4
    absolute_tolerance: float = 1e-8
    fractional_scales: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        config = control_smoothing(self.smoothing or SmoothingConfig())
        object.__setattr__(self, "smoothing", config)
        object.__setattr__(
            self,
            "fractional_scales",
            _fractional_scales(self.fractional_scales, quantities=True),
        )
        if self.reference is not None and not isinstance(self.reference, ControlState):
            raise TypeError(
                "native regularization reference must be a complete ControlState"
            )
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if any(
            not np.isfinite(t) or t <= 0
            for t in (self.relative_tolerance, self.absolute_tolerance)
        ):
            raise ValueError(
                "native regularization tolerances must be finite and positive"
            )

    def bind(
        self, space: ControlSpace, *, problem: Any = None, linearization: Any = None
    ) -> BoundNativeRegularization:
        if problem is None or linearization is None:
            raise ValueError(
                "native regularization binds to a problem and its stage linearization"
            )
        return BoundNativeRegularization(self, space, problem, linearization)


def _scale_dimension(block: Any) -> Optional[str]:
    """Return the dimension (as an SI unit) of a bare fractional scale.

    That of the block's coefficients: the property's for ``identity``
    blocks, its reciprocal for ``inverse`` ones; ``None`` when they have no
    units (``log``, ``logit``, unregistered properties).
    """

    transform = getattr(block, "transform", "identity")
    prop = getattr(block, "prop", None)
    if transform in ("log", "logit") or prop is None or not block.value_units:
        return None
    units = property_default_units(prop, UnitDefaults())
    if not units:
        return None
    return f"1/({units})" if transform == "inverse" else units


def _material_blocks(space: Any) -> dict[str, Any]:
    return {
        unqualified_block_name(block.name): block
        for block in getattr(space, "resolved_blocks", ())
        if block.name.startswith("model.")
    }


def _scale_in(
    name: str,
    scale: Any,
    block: Any,
    defaults: UnitDefaults,
    what: str = "fractional scale",
) -> float:
    """Return one material scale in the units of its block's coefficients."""

    target = getattr(block, "value_units", None)
    if not is_quantity(scale):
        dimension = _scale_dimension(block)
        if dimension is None:
            return float(scale)
        scale = Q_(float(scale), defaults.unit_for(dimension))
    if not target:
        raise ValueError(
            f"{what} of {name!r} has units but its block's " "coefficients have none"
        )
    try:
        return float(scale.to(target).magnitude)
    except Exception as exc:
        raise ValueError(f"{what} of {name!r} must be in units of {target}") from exc


def resolve_native_units(
    specification: NativeRegularization, space: ControlSpace, simulation: Any
) -> NativeRegularization:
    """Return ``specification`` with its dimensional inputs in contract units.

    A bare ``reference_wavelength`` becomes a length in the simulation's
    default length, and each fractional scale a number in its block's
    coefficient units (bare ones read in the default units of the block's
    property, or of its reciprocal for ``inverse`` blocks).
    """

    defaults = simulation_unit_defaults(simulation)
    blocks = _material_blocks(space)
    scales = {
        name: _scale_in(name, scale, blocks.get(name), defaults)
        for name, scale in (specification.fractional_scales or {}).items()
    }
    return replace(
        specification,
        smoothing=specification.smoothing.with_default_length(
            defaults.unit_for("length")
        ),
        fractional_scales=scales,
    )


def bare_native_inputs(
    specification: NativeRegularization, space: ControlSpace
) -> Tuple[Tuple[str, str, Any], ...]:
    """Return the ``(path, dimension, value)`` bare inputs of ``specification``.

    Jobs carry the resolved values (:func:`resolve_native_units`), so they
    report these with their own (see :func:`~frequensolve.units._assumed_inputs`).
    """

    blocks = _material_blocks(space)
    rows = [
        (
            "regularization.smoothing.reference_wavelength",
            "length",
            specification.smoothing.reference_wavelength,
        )
    ]
    for name, scale in (specification.fractional_scales or {}).items():
        dimension = _scale_dimension(blocks.get(name))
        if dimension is not None:
            rows.append(
                (f"regularization.fractional_scales[{name!r}]", dimension, scale)
            )
    return _assumed_inputs(*rows)


class BoundNativeRegularization(BoundRegularization):
    """Fixed native context and explicit full-state value/proximal requests."""

    regularization: NativeRegularization

    def __init__(
        self,
        specification: NativeRegularization,
        space: ControlSpace,
        problem: Any,
        linearization: Any,
    ) -> None:
        known = {
            unqualified_block_name(n) for n in space.blocks if n.startswith("model.")
        }
        unknown = set(specification.fractional_scales or {}) - known
        if unknown:
            raise ValueError(
                f"fractional scales refer to inactive material blocks: {sorted(unknown)}"
            )
        # Requests are built outside a job's serialization: fix the bare
        # lengths and scales in the simulation's units once, here.
        self.regularization = resolve_native_units(
            specification, space, problem.simulation
        )
        self._assumed_units = bare_native_inputs(specification, space)
        self.space = space
        self.problem = problem
        self.baseline: ControlState = linearization.state
        self.factor = 1.0
        self.reference = np.zeros_like(self.baseline.values)
        if specification.reference is not None:
            reference = specification.reference
            if not reference.space.without_support().equivalent(
                self.baseline.space.without_support()
            ):
                raise ValueError("native reference has a different full control layout")
            self.reference = reference.values.copy()
        source = getattr(linearization, "regularization_job", None)
        if source is None:
            source = linearization.job
        # A joint fit supplies survey jobs keyed by dataset. Regularize the
        # combined material model once in the joint control units.
        joint = isinstance(source, Mapping)
        if joint:
            # A frequency job supplies the length scale for wavelength weights.
            source = next(
                (
                    job
                    for job in source.values()
                    if not getattr(job, "frequency_independent", False)
                ),
                next(iter(source.values())),
            )
        self.joint_materials = joint and not getattr(
            source, "frequency_independent", False
        )
        self.source = copy.copy(source)
        # The native basis and the stage wavespeed v(x) behind the local
        # smoothing length L(x) = lambda*v(x)/f belong to this stage, not the
        # mutable simulation last installed by a rejected PDE trial.
        self.source.simulation = copy.deepcopy(source.simulation)
        if self.joint_materials:
            self.source.simulation.model = copy.deepcopy(problem.simulation.model)
            self.source.simulation.coordinate_systems = copy.deepcopy(
                problem.simulation.coordinate_systems
            )
        self.source.simulation.name = problem.backend.job_name("regularization_model")
        self.source.simulation.save()
        self._value_cache: dict[tuple, float] = {}
        self._gradient_cache: dict[tuple, np.ndarray] = {}
        # Staged prox metric/bounds: (weak references to read-only sources,
        # their digests, the published files).
        self._proximal: Optional[tuple] = None
        job = self._run("prepare", self.baseline.values, context=None)
        self.context = job.context
        self.context_identity = json.loads(self.context.read_text())

    def checkpoint(self) -> dict[str, Any]:
        return {
            "config": self.regularization.smoothing.to_control_fs(),
            "fractional_scales": dict(self.regularization.fractional_scales or {}),
            "factor": self.factor,
            # Same digest as hashing tobytes(), without copying the vector.
            "reference": hashlib.sha256(
                np.ascontiguousarray(self.reference).data
            ).hexdigest(),
            "context": self.context_identity,
        }

    def restore(self, recorded: Mapping[str, Any]) -> None:
        current = self.checkpoint()
        if recorded.get("fractional_scales", {}) != current["fractional_scales"]:
            raise ValueError("checkpoint fractional reference scales changed")
        if any(recorded[k] != current[k] for k in ("config", "factor", "reference")):
            raise ValueError(
                "checkpoint regularization configuration or reference changed"
            )
        # Material weights can change with the new model; reuse the weights
        # frozen at the beginning of the interrupted stage.
        previous = recorded["context"]
        for name, block in self.context_identity.items():
            if block.get("identity") != previous.get(name, {}).get("identity"):
                raise ValueError("checkpoint regularization control basis changed")
        self.context_identity = previous
        self.context.write_text(json.dumps(previous))
        self._value_cache.clear()
        self._gradient_cache.clear()

    def _model_file(self, full: np.ndarray) -> ControlVectorFile:
        space = self.baseline.space
        return ControlVectorFile(
            {
                block.name: np.asarray(full[sl], dtype=float)
                for block, sl in zip(space.resolved_blocks, space.full_slices.values())
                if block.name.startswith("model.") and block.name in self.space.blocks
            },
            control_spaces={
                block.name: block.basis_identity
                for block in space.resolved_blocks
                if block.name.startswith("model.")
                and block.name in self.space.blocks
                and block.basis_identity
            },
        )

    def _full(self, v: Any) -> np.ndarray:
        vector = v if isinstance(v, ControlVector) else ControlVector(v, self.space)
        return self.baseline.with_update(vector).values.copy()

    @functools.cached_property
    def _model_layout(self) -> tuple:
        """``(block, state slice, active slice, support mask)`` of each native block.

        In :meth:`_model_file` order; the baseline, reference and space are
        fixed for this binding, so the layout is resolved once.
        """
        space = self.baseline.space
        active = self.space.slices
        blocks = {block.name: block for block in self.space.resolved_blocks}
        return tuple(
            (
                block.name,
                full,
                active[block.name],
                self.space._mask_of(blocks[block.name]),
            )
            for block, full in zip(space.resolved_blocks, space.full_slices.values())
            if block.name.startswith("model.") and block.name in blocks
        )

    @functools.cached_property
    def _tangent_origin(self) -> np.ndarray:
        """The full model at zero active coordinates (fixed values elsewhere)."""
        origin = self._full(np.zeros(self.space.size))
        origin.flags.writeable = False
        return origin

    def _at_reference(self, offset: np.ndarray) -> bool:
        """Whether every regularized coefficient equals its reference.

        The native energies vanish there with a zero Tikhonov gradient, so no
        job is needed (e.g. an LS-RTM image at zero without a reference).
        """
        space = self.baseline.space
        return not any(
            np.any(offset[space.full_slices[block.name]])
            for block in space.resolved_blocks
            if block.name.startswith("model.") and block.name in self.space.blocks
        )

    def _key(self, v: Any) -> tuple:
        """Cache key of an input, computed without forming the full model.

        A vector on this space is identified by its own coordinates: the
        baseline, reference and space expanding it to Sauce's model are fixed
        for this instance (rebinding them resets the caches), so equal keys
        mean equal native inputs within a run. The zero-copy
        ``fs-block-sha256-1`` digest hashes the caller's buffer in parallel; a
        cache hit therefore costs one pass over the vector, no copies.
        """
        if isinstance(v, ControlVector):
            if v.space is not self.space and not v.space.equivalent(self.space):
                return ("model", block_digest(self._full(v) - self.reference))
            v = v.values
        values = np.asarray(v)
        if np.iscomplexobj(values):
            raise ValueError("control vectors are real; complex blocks interleave")
        return ("active", block_digest(values.reshape(-1)))

    def _run(
        self,
        operation: str,
        full: Union[np.ndarray, ControlVectorFile],
        *,
        context: Optional[Path],
        tau: float = 1.0,
        metric: Optional[Union[Path, ControlVectorFile]] = None,
        lower: Optional[Union[Path, ControlVectorFile]] = None,
        upper: Optional[Union[Path, ControlVectorFile]] = None,
    ) -> RegularizationJob:
        spec = self.regularization
        job = RegularizationJob(
            self.source,
            smoothing=spec.smoothing,
            fractional_scales=spec.fractional_scales,
            input_vector=(
                full if isinstance(full, ControlVectorFile) else self._model_file(full)
            ),
            operation=operation,
            context=context,
            tau=tau,
            metric=metric,
            lower=lower,
            upper=upper,
            iterations=spec.iterations,
            relative_tolerance=spec.relative_tolerance,
            absolute_tolerance=spec.absolute_tolerance,
            name=self.problem.backend.job_name("regularization_" + operation),
        )
        job._joint_materials = self.joint_materials
        job._assumed_units = (*job._assumed_units, *self._assumed_units)
        self.problem.backend.run(job, postprocess_only=True)
        return job

    @staticmethod
    def _read_value(job: RegularizationJob) -> float:
        report = json.loads(job.result.read_text())
        if report.get(
            "schema"
        ) != "fs-control-regularization-result-1" or not report.get("converged"):
            raise RuntimeError("Sauce returned an incomplete regularization result")
        value = float(report["value"])
        if not np.isfinite(value) or value < 0:
            raise ValueError("Sauce returned an invalid regularization value")
        return value

    @_shares_arrays
    def value(self, v: Any) -> float:
        key = self._key(v)
        if key not in self._value_cache:
            full = self._full(v) - self.reference
            if self._at_reference(full):
                if self.is_smooth:
                    self._gradient_cache = {key: np.zeros(self.space.size)}
                self._value_cache[key] = 0.0
            else:
                job = self._run(
                    "gradient" if self.is_smooth else "value",
                    full,
                    context=self.context,
                )
                if self.is_smooth:
                    self._gradient_cache = {key: self._read_gradient(job)}
                self._value_cache[key] = self._read_value(job)
        return self.factor * self._value_cache[key]

    @property
    def is_smooth(self) -> bool:
        """Tikhonov has an exact native quadratic gradient; TV/TGV use prox."""
        return self.regularization.smoothing.kind == "tikhonov"

    def _read_gradient(self, job: RegularizationJob) -> np.ndarray:
        result = ControlVectorFile.read(job.gradient_file(), native=True)
        gradient = np.zeros(self.space.size)
        for block in self.space.resolved_blocks:
            if block.name.startswith("model."):
                gradient[self.space.slices[block.name]] = result[block.name][
                    self.space._mask_of(block)
                ]
        return gradient

    def gradient(self, v: Any) -> ControlVector:
        if not self.is_smooth:
            raise ValueError("TV/TGV require their proximal callback")
        key = self._key(v)
        if key not in self._gradient_cache:
            full = self._full(v) - self.reference
            if self._at_reference(full):
                self._value_cache[key] = 0.0
                self._gradient_cache = {key: np.zeros(self.space.size)}
            else:
                job = self._run("gradient", full, context=self.context)
                self._value_cache[key] = self._read_value(job)
                self._gradient_cache = {key: self._read_gradient(job)}
        return self._wrap(self.factor * self._gradient_cache[key])

    def hessian_operator(self, v: Any = None) -> Any:
        if not self.is_smooth:
            raise ValueError("TV/TGV require their proximal callback")

        def action(direction: np.ndarray) -> np.ndarray:
            # Tangents have zero fixed entries, unlike full model values.
            full = self._full(direction) - self._tangent_origin
            job = self._run("gradient", full, context=self.context)
            self._read_value(job)
            return self.factor * self._read_gradient(job)

        return _SymmetricModelOperator(action, self.space)

    def curvature_diagonal(self, v: Any = None) -> np.ndarray:
        if not self.is_smooth:
            raise ValueError("TV/TGV require their proximal callback")
        job = self._run(
            "diagonal", np.zeros_like(self.baseline.values), context=self.context
        )
        self._read_value(job)
        return self.factor * self._read_gradient(job)

    @functools.cached_property
    def _model_spaces(self) -> dict:
        """Basis identities of the native blocks, as :meth:`_model_file` records them."""
        return {
            block.name: block.basis_identity
            for block in self.baseline.space.resolved_blocks
            if block.name.startswith("model.")
            and block.name in self.space.blocks
            and block.basis_identity
        }

    def _proximal_inputs(
        self, metric: Any, bounds: tuple[np.ndarray, np.ndarray]
    ) -> dict[str, Path]:
        """Return the metric and bound files of :meth:`prox`, staged once per content.

        They depend only on ``metric`` and ``bounds`` (baseline, reference and
        space are fixed for this binding), so each distinct content is written
        once beside the stage's native context and every later prox job
        references it in place (a remote site receives one stable path).
        Read-only arrays are immutable inputs: passing the same ones again is
        free; other arrays are identified by their ``fs-block-sha256-1``
        digests (one parallel pass each).
        """
        arrays = tuple(np.asarray(a, dtype=float) for a in (metric, *bounds))
        if any(a.shape != (self.space.size,) for a in arrays):
            raise ValueError("proximal metric and bounds must match the control space")
        staged = self._proximal
        if staged is not None and not all(p.is_file() for p in staged[2].values()):
            staged = None
        if staged is not None and all(
            ref is not None and ref() is array for ref, array in zip(staged[0], arrays)
        ):
            return staged[2]
        digests = tuple(block_digest(array) for array in arrays)
        paths = (
            staged[2]
            if staged is not None and staged[1] == digests
            else self._stage_proximal(arrays, digests)
        )
        # Weak references never keep a caller's arrays alive.
        refs = tuple(
            None if array.flags.writeable else weakref.ref(array) for array in arrays
        )
        self._proximal = (refs, digests, paths)
        return paths

    def _stage_proximal(self, arrays: tuple, digests: tuple) -> dict[str, Path]:
        directory = self.context.parent
        paths = {
            label: directory / f"regularization_{label}_{digest.split(':')[-1][:16]}.h5"
            for label, digest in zip(("metric", "lower", "upper"), digests)
        }
        # Names address the content within this binding: a file this process
        # staged and nothing changed since is current (e.g. the bounds when
        # only the metric changes), so it is neither rewritten nor uploaded.
        limit = np.finfo(float).max / 100
        baseline = self.baseline.values
        for (label, path), array in zip(paths.items(), arrays):
            if RegularizationJob._is_staged(path):
                continue
            blocks: dict[str, np.ndarray] = {}
            for name, full, active, mask in self._model_layout:
                if label == "metric":
                    blocks[name] = np.ones(mask.size)
                    blocks[name][mask] = array[active]
                    continue
                # Bounds are finite in the native files; inactive DOFs inside
                # each included block keep equal fixed bounds (baseline values).
                segment = baseline[full].copy()
                segment[mask] = np.clip(array[active], -limit, limit)
                blocks[name] = np.clip(segment - self.reference[full], -limit, limit)
            RegularizationJob.stage_input(
                ControlVectorFile(blocks, control_spaces=self._model_spaces), path
            )
        return paths

    @_shares_arrays
    def prox(
        self,
        v: np.ndarray,
        tau: float,
        metric: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Solve Sauce's constrained proximal problem around ``v``.

        Only the target changes between calls: each call writes the native
        target, while the metric and bound files are staged once per content
        (:meth:`_proximal_inputs`).
        """
        values = np.asarray(v, dtype=float).reshape(-1)
        if values.size != self.space.size:
            raise ValueError(
                f"vector has {values.size} entries; the space has {self.space.size}"
            )
        # Fidelity targets may lie outside the box; only non-material coordinates
        # are projected here. Native material targets retain their full values.
        model = np.clip(values, bounds[0], bounds[1])
        baseline = self.baseline.values
        target = {}
        for name, full, active, mask in self._model_layout:
            segment = baseline[full].copy()
            segment[mask] = values[active]
            segment -= self.reference[full]
            target[name] = segment
        job = self._run(
            "proximal",
            ControlVectorFile(target, control_spaces=self._model_spaces),
            context=self.context,
            tau=tau * self.factor,
            **self._proximal_inputs(metric, bounds),
        )
        del target
        energy = self._read_value(job)
        result = ControlVectorFile.read(job.gradient_file(), native=True)
        for name, full, active, mask in self._model_layout:
            block = result[name] + self.reference[full]
            if not (np.isfinite(block.min()) and np.isfinite(block.max())):
                raise ValueError("control state values must be finite")
            model[active] = block[mask]
        # Sauce reports the energy of the returned model: the composite line
        # search's value() of this trial needs no separate value job.
        self._value_cache[self._key(model)] = energy
        return model


def bind_workflow_regularization(
    specification: Any, space: ControlSpace, problem: Any, linearization: Any
) -> tuple[Optional[BoundRegularization], Optional[BoundNativeRegularization]]:
    """Separate smooth user terms from one native proximal model term."""
    from .statistics import GaussianPrior

    if isinstance(specification, GaussianPrior):
        return (
            specification.bind(space, problem=problem, linearization=linearization),
            None,
        )
    native: Optional[BoundNativeRegularization] = None
    smooth: list[BoundRegularization] = []

    def add(spec: Any, factor: float = 1.0) -> None:
        nonlocal native
        if spec is None or spec is False or factor == 0:
            return
        if isinstance(spec, Scaled):
            add(spec.regularization, factor * spec.factor)
            return
        if isinstance(spec, Sum):
            for term in spec.regularizations:
                add(term, factor)
            return
        if isinstance(spec, (SmoothingConfig, Mapping)):
            spec = NativeRegularization(spec)
        if isinstance(spec, (Tikhonov, TV)) and spec.alpha == 0:
            return
        if isinstance(spec, (Tikhonov, TV, TGV)):
            reference = getattr(spec, "reference", None)
            if reference is not None and not isinstance(reference, ControlState):
                reference = linearization.state.with_update(
                    ControlVector(np.asarray(reference), space)
                )
            config = (
                SmoothingConfig(
                    kind="tgv",
                    alpha1=spec.alpha1,
                    alpha2=spec.alpha2,
                    epsilon=spec.epsilon,
                )
                if isinstance(spec, TGV)
                else SmoothingConfig(
                    kind="tv" if isinstance(spec, TV) else "tikhonov",
                    alpha=spec.alpha,
                    derivative_order=spec.order,
                    epsilon=getattr(spec, "epsilon", 1e-3),
                )
            )
            spec = NativeRegularization(config, reference=reference)
        if isinstance(spec, NativeRegularization):
            if spec.smoothing.kind == "none" or not any(
                n.startswith("model.") for n in space.blocks
            ):
                return
            if native is not None:
                raise ValueError(
                    "one native model regularizer may be combined with smooth custom terms"
                )
            native = spec.bind(space, problem=problem, linearization=linearization)
            native.factor = factor
        else:
            bound = (
                spec.bind(space, problem=problem, linearization=linearization)
                if isinstance(spec, GaussianPrior)
                else spec.bind(space)
            )
            smooth.append(
                bound
                if factor == 1
                else _BoundScaled(Scaled(spec, factor), space, bound, factor)
            )

    add(specification)
    smooth_bound = (
        None
        if not smooth
        else smooth[0] if len(smooth) == 1 else _BoundSum(specification, space, smooth)
    )
    return smooth_bound, native
