"""Linear/nonlinear solver settings for simulations."""

import copy
import math
import re
import warnings
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Dict, List, Literal, Mapping, Optional, Union

from frequensolve.util.mixins import ExportContext, ExtraFieldsMixin, merge_extra

__all__ = ["SolverConfig", "SuperPatch"]


def _serialize_solver_extra(
    extra: Dict[str, Any],
    ctx: Optional[ExportContext] = None,
) -> Dict[str, Any]:
    from frequensolve.mesh.mesh_manager import (
        _serialize_adapt_value,
        _serialize_hp_payload,
    )

    payload = {}
    for key, value in extra.items():
        if key == "hp":
            payload[key] = _serialize_hp_payload(value, ctx)
        else:
            payload[key] = _serialize_adapt_value(value, ctx)
    return payload


@dataclass
class SuperPatch(ExtraFieldsMixin):
    """*** ADVANCED FEATURE ***

    Class grouping elements in a domain into a single patch.

    Super patches use sparse direct or ILU solvers; they are extremely slow
    compared to the default solver (can be >100x slower, even on a single node);
    but they can be useful for very challenging localized features (e.g. fractures).
    The size of the super patch should be smaller than size of the full problem.

    If you are going to use this feature (especially in workflows that will be
    run repeatedly) we recommend contacting FrequenSol for help setting it up
    correctly and optimizing performance.

    Args:
       grid (int): Grid the patch is defined on.
       domain (Union[int, List[int]]): The domain of the patch.
    """

    grid: int = 0
    domain: List[int] = field(default_factory=list)
    warning_acknowledged: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        grid: int,
        domain: Union[int, List[int]],
        warning_acknowledged: bool = False,
        **kwargs: Any,
    ) -> None:
        """Create an advanced super-patch definition.

        ``warning_acknowledged`` must be set explicitly to avoid accidental use
        of a very expensive solver mode.
        """

        if not warning_acknowledged:
            raise ValueError(
                "Super patches are an advanced feature that can slow down your simulation by > 100x; they "
                "are typically not beneficial in all but the most challenging cases. If you are confident, "
                "simply set warning_acknowledged = True.\n\n "
                "We recommend contacting FrequenSol for help setting this up correctly and optimizing performance."
            )
        if isinstance(domain, int):
            domain = [domain]
        self.grid = grid
        self.domain = domain
        self.warning_acknowledged = bool(warning_acknowledged)
        self._init_extra(None, **kwargs)

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SuperPatch":
        """Deserialize a super-patch solver payload.

        Args:
            data: Serialized super-patch mapping.

        Returns:
            ``SuperPatch`` instance.
        """

        payload = copy.deepcopy(dict(data))
        return cls(
            grid=payload.pop("grid"),
            domain=payload.pop("domain"),
            warning_acknowledged=payload.pop("warning_acknowledged", True),
            **payload,
        )

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize this super patch for solver input.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible super-patch payload.
        """

        payload = {
            "grid": self.grid,
            "domain": self.domain,
        }
        return merge_extra(payload, self.extra, "SuperPatch")


_SOLVER_SELECTORS = ("auto", "mumps", "pcg", "gmres", "shifted_laplace", "mr")
_GMRES_RESTART = re.compile(r"gmres\(([1-9][0-9]*)\)")
DEFAULT_SOLVER_MODE = "fast"
_SOLVER_MODES = ("fast", "robust", "memory")
# Device selections Sauce accepts for Solver/execution.
_EXECUTIONS = ("auto", "cpu", "gpu")
# Sauce's default Solver/acceptance_residual: the final relative residual
# ceiling of every iterative solve (fs-simulation-1, FS_MG options).
_DEFAULT_ACCEPTANCE_RESIDUAL = 1e-3
_LEGACY_SOLVE_ON = ("final", "all")
_SOLVE_ON_DEPRECATION = (
    "SolverConfig solve_on is deprecated and ignored: the solver never read it "
    "and it is no longer serialized."
)


def _validate_solver_selector(value: Any) -> str:
    """Return a valid ``Solver/solver`` selector or raise ``ValueError``."""

    if isinstance(value, str) and (
        value in _SOLVER_SELECTORS or _GMRES_RESTART.fullmatch(value)
    ):
        return value
    allowed = ", ".join(repr(name) for name in _SOLVER_SELECTORS)
    raise ValueError(
        f"SolverConfig solver must be one of {allowed} or 'gmres(N)' with "
        f"integer N >= 1; got {value!r}"
    )


def _positive_or_none(value: Any, name: str) -> Optional[float]:
    """Return a positive finite number or None, or raise ``ValueError``."""

    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"SolverConfig {name} must be None or a positive finite number; "
            f"got {value!r}"
        )
    return float(value)


@dataclass
class SolverConfig(ExtraFieldsMixin):
    """Linear/nonlinear solver settings for one simulation.

    Only fields that were set are written to solver JSON, so unset fields use
    the backend defaults.

    Args:
        solver: Linear solver selector. ``"auto"`` (default) lets the backend
            choose and is omitted from solver JSON. Other values are
            ``"mumps"``, ``"pcg"``, ``"gmres"`` (restart 5), ``"gmres(N)"``
            with restart ``N >= 1``, ``"shifted_laplace"`` (pass backend
            options such as ``laplace_shift`` as extras), and ``"mr"``
            (transient).
        mode: Solver preset. New configurations use ``"fast"`` (regularized
            Gram assembly). Other presets are ``"robust"`` and ``"memory"``.
            Pass None to omit the field and defer to the installed backend.
            An explicit ``relaxed_assembly`` overrides the preset.
        tolerance: Solver convergence tolerance. None uses the backend default
            (1e-3 for transient solves, 1e-4 for frequency-domain solves). It
            may not exceed ``acceptance_residual``.
        acceptance_residual: Final relative residual ceiling of every
            iterative solve, separate from the convergence ``tolerance``: a
            solve that stops above it fails with ``residual_limit``. None uses
            the backend default (1e-3). Raise it together with ``tolerance``
            to accept looser solves, e.g.
            ``SolverConfig(tolerance=1e-2, acceptance_residual=1e-2)``.
        max_iter: Maximum iterations. None uses the backend default.
        precision: Floating-point precision used by the solver executable;
            always serialized.
        hierarchy: FS_MG level construction. ``"tree"`` coarsens the
            adapted mesh, with ``grids`` as a level budget (default 3).
            ``"live"`` builds levels during refinement. ``"recorded"``
            reconstructs the refinement stages afterwards. None preserves
            the backend default and legacy ``late_hierarchy`` inputs.
        cycle: Multigrid traversal or custom visits/anchor/coarse schedule.
        pre_smooth: Smoothing sweeps before descending to the coarser grid.
        post_smooth: Smoothing sweeps after applying the coarse correction.
        execution: Device that runs the solve: ``"auto"`` (default, the
            solver's own choice, omitted from solver JSON), ``"cpu"`` or
            ``"gpu"``. ``"gpu"`` requires a GPU build and iterative fine and
            coarse solvers (MUMPS runs on the CPU).
        **extra: Additional solver-facing fields passed through unchanged,
            for example ``grids`` or ``relaxed_assembly``.

    ``solve_on`` is deprecated: passing it, or the legacy first positional
    ``"final"``/``"all"``, emits a ``DeprecationWarning`` and the value is
    discarded. ``max_iter``, ``tolerance`` and ``precision`` are keyword-only;
    the retired positional form ``SolverConfig(solve_on, max_iter, ...)``
    raises ``TypeError``.
    """

    solver: str = "auto"
    mode: Optional[str] = DEFAULT_SOLVER_MODE
    tolerance: Optional[float] = None
    max_iter: Optional[int] = None
    precision: Literal["single", "double"] = "single"
    hierarchy: Optional[Literal["live", "recorded", "tree"]] = None
    cycle: Union[str, int, Mapping[str, Any]] = "auto"
    pre_smooth: int = 1
    post_smooth: int = 1
    execution: str = "auto"
    acceptance_residual: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        solver: str = "auto",
        *legacy_positional: Any,
        mode: Optional[str] = DEFAULT_SOLVER_MODE,
        tolerance: Optional[float] = None,
        max_iter: Optional[int] = None,
        precision: Literal["single", "double"] = "single",
        hierarchy: Optional[Literal["live", "recorded", "tree"]] = None,
        cycle: Union[str, int, Mapping[str, Any]] = "auto",
        pre_smooth: int = 1,
        post_smooth: int = 1,
        execution: str = "auto",
        acceptance_residual: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Create solver settings."""

        if legacy_positional:
            raise TypeError(
                "SolverConfig accepts only the solver selector positionally; "
                "pass max_iter, tolerance and precision as keywords, e.g. "
                "SolverConfig(max_iter=300, tolerance=1e-4). The positional "
                "SolverConfig(solve_on, max_iter, tolerance, precision) form "
                "was removed."
            )
        if "solve_on" in kwargs:
            kwargs.pop("solve_on")
            warnings.warn(_SOLVE_ON_DEPRECATION, DeprecationWarning, stacklevel=2)
        if isinstance(solver, str) and solver in _LEGACY_SOLVE_ON:
            warnings.warn(_SOLVE_ON_DEPRECATION, DeprecationWarning, stacklevel=2)
            solver = "auto"
        self.solver = solver
        self.mode = mode
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.precision = precision
        self.hierarchy = hierarchy
        self.cycle = copy.deepcopy(dict(cycle)) if isinstance(cycle, Mapping) else cycle
        self.pre_smooth = pre_smooth
        self.post_smooth = post_smooth
        self.execution = execution.lower() if isinstance(execution, str) else execution
        self.acceptance_residual = acceptance_residual
        self._init_extra(None, **kwargs)
        self._validate()
        self._multigrid_fields()

    def _validate(self) -> None:
        """Validate named fields and combinations that affect mesh construction."""

        _validate_solver_selector(self.solver)
        if self.hierarchy is not None:
            if self.hierarchy not in ("live", "recorded", "tree"):
                raise ValueError("hierarchy must be live, recorded or tree")
            if "late_hierarchy" in self.extra:
                raise ValueError("Choose hierarchy or legacy late_hierarchy")
        if "hierarchy" in self.extra:
            raise ValueError("Set hierarchy on SolverConfig directly")
        if self.hierarchy == "tree":
            if self.solver == "mumps":
                raise ValueError("Tree coarsening requires an iterative solver")
            if "refinements" in self.extra:
                raise ValueError("Tree coarsening uses grids and excludes refinements")
            budget = self.extra.get("grids", 3)
            if (
                isinstance(budget, bool)
                or not isinstance(budget, Integral)
                or not 1 <= int(budget) <= 30
            ):
                raise ValueError("Tree hierarchy grids must be an integer from 1 to 30")
        if self.mode is not None and self.mode not in _SOLVER_MODES:
            raise ValueError(
                "SolverConfig mode must be None, 'fast', 'robust' or 'memory'; "
                f"got {self.mode!r}"
            )
        tolerance = _positive_or_none(self.tolerance, "tolerance")
        acceptance = _positive_or_none(self.acceptance_residual, "acceptance_residual")
        ceiling = _DEFAULT_ACCEPTANCE_RESIDUAL if acceptance is None else acceptance
        if tolerance is not None and tolerance > ceiling:
            source = "the solver default" if acceptance is None else "the configured"
            raise ValueError(
                f"SolverConfig tolerance {tolerance:g} exceeds {source} "
                f"acceptance_residual {ceiling:g}, the final residual ceiling "
                "of every iterative solve, so solves stopping at the tolerance "
                "would fail with residual_limit. Lower the tolerance or raise "
                f"the ceiling with it: SolverConfig(tolerance={tolerance:g}, "
                f"acceptance_residual={tolerance:g})."
            )
        max_iter = self.max_iter
        if max_iter is not None and (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, Integral)
            or max_iter < 1
        ):
            raise ValueError(
                f"SolverConfig max_iter must be None or a positive integer; "
                f"got {max_iter!r}"
            )
        if self.precision not in {"single", "double"}:
            raise ValueError("Solver precision must be 'single' or 'double'")
        if self.execution not in _EXECUTIONS:
            raise ValueError(
                f"SolverConfig execution must be 'auto', 'cpu' or 'gpu'; "
                f"got {self.execution!r}"
            )

    @classmethod
    def from_fs(cls, data: Mapping[str, Any]) -> "SolverConfig":
        """Deserialize solver settings from solver JSON.

        A legacy ``solve_on`` entry, written by earlier SDK versions and never
        read by the solver, is dropped silently.

        Args:
            data: Serialized solver configuration mapping.

        Returns:
            ``SolverConfig`` instance.
        """

        payload = copy.deepcopy(dict(data))
        payload.pop("solve_on", None)
        obj = cls(
            solver=payload.pop("solver", "auto"),
            # Preserve an omitted preset when round-tripping existing inputs.
            mode=payload.pop("mode", None),
            tolerance=payload.pop("tolerance", None),
            max_iter=payload.pop("max_iter", None),
            precision=payload.pop("precision", "single"),
            hierarchy=payload.pop("hierarchy", None),
            cycle=payload.pop("cycle", "auto"),
            pre_smooth=payload.pop("pre_smooth", 1),
            post_smooth=payload.pop("post_smooth", 1),
            execution=payload.pop("execution", "auto"),
            acceptance_residual=payload.pop("acceptance_residual", None),
        )
        obj._init_extra(payload)
        obj._validate()
        return obj

    def __iadd__(self, other: SuperPatch) -> "SolverConfig":
        """Append an advanced super patch to the solver configuration.

        Args:
            other: Super patch to add.

        Returns:
            This solver configuration.
        """

        if isinstance(other, SuperPatch):
            if "super_patches" not in self.extra:
                self.extra["super_patches"] = []
            self.extra["super_patches"].append(other.to_fs())
        return self

    def to_fs(self, ctx: Optional[ExportContext] = None) -> Dict[str, Any]:
        """Serialize solver settings for solver input.

        ``solver`` is omitted when ``"auto"``; ``mode``, ``tolerance``,
        ``max_iter`` and ``acceptance_residual`` are omitted when None; ``precision`` is always written.
        Extras follow unchanged.

        Args:
            ctx: Optional export context accepted for API consistency.

        Returns:
            JSON-compatible solver configuration.
        """

        self._validate()
        payload: Dict[str, Any] = {}
        if self.solver != "auto":
            payload["solver"] = self.solver
        if self.mode is not None:
            payload["mode"] = self.mode
        if self.tolerance is not None:
            payload["tolerance"] = self.tolerance
        if self.max_iter is not None:
            payload["max_iter"] = int(self.max_iter)
        payload["precision"] = self.precision
        if self.hierarchy is not None:
            payload["hierarchy"] = self.hierarchy
        if self.execution != "auto":
            payload["execution"] = self.execution
        if self.acceptance_residual is not None:
            payload["acceptance_residual"] = self.acceptance_residual
        payload.update(self._multigrid_fields())
        return merge_extra(
            payload,
            _serialize_solver_extra(self.extra, ctx),
            "SolverConfig",
        )

    def _multigrid_fields(self) -> Dict[str, Any]:
        """Validate and serialize cycle controls, leaving automatic defaults unset."""
        payload: Dict[str, Any] = {}
        for name in ("pre_smooth", "post_smooth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
            if value != 1:
                payload[name] = int(value)
        cycle = self.cycle
        if isinstance(cycle, str):
            if cycle.lower() not in {"auto", "v", "w", "log"}:
                raise ValueError(
                    "cycle must be auto, V, W, log, a visit count or a schedule"
                )
            if cycle.lower() != "auto":
                payload["cycle"] = (
                    cycle.upper() if cycle.lower() in {"v", "w"} else "log"
                )
        elif (
            isinstance(cycle, Integral)
            and not isinstance(cycle, bool)
            and int(cycle) > 0
        ):
            payload["cycle"] = int(cycle)
        elif isinstance(cycle, Mapping):
            schedule = copy.deepcopy(dict(cycle))
            if set(schedule) - {"visits", "anchor", "coarse"}:
                raise ValueError(
                    "cycle schedule accepts only visits, anchor and coarse"
                )
            if schedule.get("anchor", "fine") not in {"fine", "coarse"}:
                raise ValueError("cycle anchor must be fine or coarse")
            visits = schedule.get("visits", [1])
            if not isinstance(visits, (list, tuple)) or not visits:
                raise ValueError(
                    "cycle visits must be a nonempty sequence of positive integers"
                )
            for value in [*visits, schedule.get("coarse", 1)]:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or value < 1
                ):
                    raise ValueError(
                        "cycle visits and coarse must be positive integers"
                    )
            if "visits" in schedule:
                schedule["visits"] = [int(value) for value in visits]
            if "coarse" in schedule:
                schedule["coarse"] = int(schedule["coarse"])
            payload["cycle"] = schedule
        else:
            raise ValueError(
                "cycle must be auto, V, W, log, a visit count or a schedule"
            )
        return payload
