"""Low-level Sauce imaging jobs.

Four job classes cover every Sauce imaging workflow:

- :class:`FWIOperatorJob` — ``fwi_operator`` actions over the shared control
  registry (calibrate, linearize, jvp, vjp, normal, wri, solve and receiver actions), including
  auxiliary model extension and joint reflectivity.
- :class:`ControlGradientJob` — native ``rtm`` / ``born`` control
  sensitivities.
- :class:`ImageKernelJob` — Cartesian image kernels (``rtm`` / ``born`` /
  ``lsrtm_gradient`` with ``Imaging.grid``).
- :class:`SmoothJob` — Sauce's ``--smooth`` postprocess run on its own over an
  existing job's per-task gradient parts or one explicit vector
  (``control_sensitivities.input``).

Path conventions: input files (directions, duals, baselines) resolve relative
to the project root; output files resolve relative to the job result directory.
Task-suffixed outputs follow Sauce's ``<stem>_<task><ext>`` rule.
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
import math
import os
import warnings
from dataclasses import replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from frequensolve.geometry.grids import CartesianGrid
from frequensolve.imaging._artifacts import (
    WORKSPACE_DEPRECATION,
    ControlVectorFile,
    ImageSet,
    SmoothingConfig,
    _fractional_scales,
    control_smoothing,
    qualified_block_name,
    unqualified_block_name,
)
from frequensolve.seismic.trace_conversion import _ordered_weights
from frequensolve.simulation.jobs.artifacts import TraceOutputSpec
from frequensolve.simulation.jobs.base import BaseJob
from frequensolve.simulation.jobs.serialization import _control_settings_fs
from frequensolve.simulation.outputs import JobOutputs, Output
from frequensolve.simulation.simulation import BaseSimulation
from frequensolve.units import (
    Q_,
    _assumed_inputs,
    _solver_frequencies_in_hz,
    default_units,
    is_quantity,
    unit_expression,
)
from frequensolve.util.atomic import atomic_output_path
from frequensolve.util.class_registry import register_class
from frequensolve.util.mixins import ExportContext

if TYPE_CHECKING:
    from frequensolve.mesh._stage_mesh import PatchStageMesh
    from frequensolve.mesh._stage_snapshot import PatchStageSnapshot
    from frequensolve.simulation.artifact_catalog import CombinedArtifactCatalog

__all__ = [
    "FWIOperatorJob",
    "ControlGradientJob",
    "ImageKernelJob",
    "ImageSpec",
    "SmoothJob",
    "RegularizationJob",
    "FWI_ACTIONS",
]

FWI_ACTIONS: Tuple[str, ...] = (
    "calibrate",
    "linearize",
    "jvp",
    "vjp",
    "normal",
    "wri",
    "solve",
    "receiver_linearize",
    "receiver_jvp",
    "receiver_vjp",
)
_RECEIVER_ACTIONS = frozenset({"receiver_linearize", "receiver_jvp", "receiver_vjp"})
_STATE_ACTIONS = frozenset({"linearize", "jvp", "vjp", "normal", "solve"})
_SOURCE_CONTROL_ACTIONS = frozenset({"linearize", "jvp", "vjp", "normal"})
_KERNEL_RESIDUALS_FWI = ("derivative", "window")
_KERNEL_RESIDUALS_CONTROL = ("derivative", "window", "jet")
# Cartesian image kernels also accept the frozen base-data dual of the physical kernel.
_KERNEL_RESIDUALS_IMAGE = ("base", "derivative", "window", "jet")
_REFLECTIVITY_PARAMETERIZATIONS = ("vp_ip", "vp_vs_ip", "ip_is_rho")
_FIELD_RETENTION = ("none", "forward", "adjoint", "all")
_IMAGE_WORKFLOWS = ("rtm", "born", "lsrtm_gradient")
_CONTROL_KINDS = ("rtm", "born", "lsrtm_gradient")
_DEFAULT_MISFIT: Dict[str, Any] = {"objective": {"kind": "l2"}}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _normalized_frequencies(
    values: Union[Sequence[Union[float, complex]], np.ndarray],
) -> list:
    """Normalize Laplace samples to the solver's negative-imaginary convention.

    Values may be Pint quantities; bare numbers are hertz.
    """

    frequencies = _solver_frequencies_in_hz(values)
    if not frequencies:
        raise ValueError("imaging jobs require at least one frequency")
    return frequencies


def _job_path(
    value: Optional[Union[str, Path]],
    ctx: Optional[ExportContext],
    project_relative: bool,
) -> Optional[str]:
    """Serialize one optional job input/output path."""

    if value is None:
        return None
    path = Path(value)
    if ctx is not None and project_relative:
        return str(ctx.relative_to_project(path))
    return str(path)


def _resolve_saved_job_path(
    value: Optional[Union[str, Path]],
    *,
    base_path: Optional[Union[str, Path]],
    project_path: Optional[Union[str, Path]],
    source_project: Optional[Union[str, Path]],
) -> Optional[Path]:
    """Resolve a saved project-relative workflow path."""

    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        if source_project is not None and project_path is not None:
            try:
                relative = path.relative_to(Path(source_project).expanduser())
            except ValueError:
                pass
            else:
                return Path(project_path).expanduser().resolve() / relative
        return path
    if project_path is not None:
        return Path(project_path).expanduser().resolve() / path
    if base_path is not None:
        project_root = BaseJob._project_root_from_job_path(Path(base_path))
        if project_root is not None:
            return project_root / path
        return Path(base_path).expanduser().resolve() / path
    return path


def _input_path(
    value: Optional[Union[str, Path]], simulation: BaseSimulation
) -> Optional[Path]:
    """Resolve an input path relative to the simulation's project root."""

    return _resolve_saved_job_path(
        value,
        base_path=None,
        project_path=getattr(simulation, "project_path", None),
        source_project=None,
    )


def _output_path(value: Optional[Union[str, Path]], result_dir: Path) -> Optional[Path]:
    """Resolve an output path relative to the job result directory."""

    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(result_dir) / path


def _task_path(path: Path, task: Optional[int]) -> Path:
    """Return Sauce's ``<stem>_<task><ext>`` sibling of ``path``."""

    if task is None:
        return path
    if int(task) < 1:
        raise ValueError("task numbers are one-based and positive")
    return path.with_name(f"{path.stem}_{int(task)}{path.suffix}")


def _paths(
    values: Iterable[Union[str, Path]], resolve: Callable[[Any], Optional[Path]]
) -> List[Path]:
    """Resolve every entry of a path list; entries are never null."""

    paths = [resolve(value) for value in values]
    if any(path is None for path in paths):
        raise ValueError("path lists cannot contain null entries")
    return [Path(path) for path in paths if path is not None]


def _resolve_regularization(
    request: Mapping[str, Any], resolve: Callable[[Any], Optional[Path]]
) -> Dict[str, Any]:
    """Resolve the paths of a serialized native regularization request."""

    resolved = dict(request)
    for key in ("context", "result"):
        resolved[key] = _paths([resolved[key]], resolve)[0]
    for key in ("inputs", "outputs"):
        resolved[key] = _paths(resolved[key], resolve)
    return resolved


def _raw_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_raw{path.suffix}")


def _active_controls(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Validate one ordered unqualified material-control subspace."""

    if values is None:
        return None
    if isinstance(values, str):
        raise TypeError("active controls must be a sequence of names, not a string")
    active = [str(value).strip() for value in values]
    if not active or any(not value or "/" in value for value in active):
        raise ValueError("active controls must be non-empty HDF5-safe names")
    if len(set(active)) != len(active):
        raise ValueError("active controls must be unique")
    return active


def _qualified_active(values: Sequence[str]) -> List[str]:
    """Validate one ordered qualified registry subspace (may be empty)."""

    if isinstance(values, str):
        raise TypeError("active blocks must be a sequence of names, not a string")
    active = [qualified_block_name(value) for value in values]
    if len(set(active)) != len(active):
        raise ValueError("active blocks must be unique")
    return active


def _window_lengths(
    value: Mapping[str, Any], keys: Sequence[str], label: str
) -> Tuple[List[float], Optional[str]]:
    """Return lengths ``value[key]`` in one unit and that unit.

    Quantities share the first quantity's units, else ``value["units"]``;
    ``None`` units mean the simulation's default length, written with the
    job (see :func:`_with_window_units`).
    """

    units = value.get("units")
    units = None if units is None else unit_expression(units).strip()
    if units == "":
        raise ValueError(f"{label} units must be non-empty")
    lengths: List[Any] = [value.get(key) for key in keys]
    if units is None:
        units = next(
            (unit_expression(v.units) for v in lengths if is_quantity(v)), None
        )
    out: List[float] = []
    for key, length in zip(keys, lengths):
        if is_quantity(length):
            try:
                length = length.to(units).magnitude
            except Exception as exc:
                raise ValueError(f"{label} {key} must be a length") from exc
        out.append(float(length))
    return out, units


def _with_window_units(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a taper or window request with its units, the default if unset."""

    return {**value, "units": value.get("units") or default_units("length")}


def _bare_window_lengths(
    name: str, value: Optional[Mapping[str, Any]]
) -> Tuple[Tuple[str, str, Any], ...]:
    """Return the ``(path, "length", value)`` inputs of a validated taper or
    window without units, for :func:`~frequensolve.units._assumed_inputs`."""

    if value is None or value.get("units") is not None:
        return ()
    return tuple(
        (f"{name}[{key!r}]", "length", value[key])
        for key in ("d0", "d1", "minimum", "maximum", "taper")
        if key in value
    )


def _source_taper(value: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate one physical source-proximity sensitivity taper.

    ``d0`` and ``d1`` are length quantities or numbers in ``units`` (the
    simulation's default length when omitted).
    """

    if value is None:
        return None
    missing = {"d0", "d1"}.difference(value)
    if missing:
        raise ValueError("source taper requires d0 and d1")
    (d0, d1), units = _window_lengths(value, ("d0", "d1"), "source taper")
    if not np.isfinite(d0) or d0 < 0.0:
        raise ValueError("source taper d0 must be finite and nonnegative")
    if not np.isfinite(d1) or d1 <= d0:
        raise ValueError("source taper d1 must be finite and greater than d0")
    return {"d0": d0, "d1": d1, "units": units}


def _spatial_window(value: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate one axis-aligned physical sensitivity window.

    ``minimum``, ``maximum`` and ``taper`` are length quantities or numbers in
    ``units`` (the simulation's default length when omitted).
    """

    if value is None:
        return None
    missing = {"axis", "minimum", "maximum"}.difference(value)
    if missing:
        raise ValueError("spatial window requires axis, minimum, and maximum")
    axis = str(value["axis"]).strip().lower()
    (minimum, maximum, taper), units = _window_lengths(
        {"taper": 0.0, **value}, ("minimum", "maximum", "taper"), "spatial window"
    )
    if axis not in {"x", "y", "z"}:
        raise ValueError("spatial window axis must be x, y, or z")
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum <= minimum:
        raise ValueError(
            "spatial window bounds must be finite with maximum greater than minimum"
        )
    if not np.isfinite(taper) or taper < 0.0 or 2.0 * taper > maximum - minimum:
        raise ValueError(
            "spatial window taper must be finite, nonnegative, and no greater "
            "than half the window width"
        )
    return {
        "axis": axis,
        "minimum": minimum,
        "maximum": maximum,
        "taper": taper,
        "units": units,
    }


def _frequency_weights(
    values: Optional[Sequence[float]], frequencies: Sequence[complex], *, label: str
) -> Optional[List[float]]:
    """Validate one nonnegative per-frequency weight list."""

    if values is None:
        return None
    weights = np.asarray(_ordered_weights(values, frequencies))
    if np.iscomplexobj(weights):
        raise ValueError(f"{label} weights must be real")
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if (
        weights.size != len(frequencies)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise ValueError(
            f"{label} weights must contain one finite nonnegative value per frequency"
        )
    return weights.tolist()


def _misfit_to_fs(
    misfit: Any,
    ctx: Optional[ExportContext],
    *,
    project_relative: bool,
) -> Optional[Dict[str, Any]]:
    """Serialize a misfit mapping or an object exposing ``to_fs``."""

    if misfit is None:
        return None
    if isinstance(misfit, Mapping):
        return copy.deepcopy(dict(misfit))
    to_fs = getattr(misfit, "to_fs", None)
    if to_fs is None or not callable(to_fs):
        raise TypeError("misfit must be a mapping or an object with a to_fs method")
    kwargs: Dict[str, Any] = {}
    parameters: Mapping[str, inspect.Parameter]
    try:
        parameters = inspect.signature(to_fs).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "project_relative" in parameters:
        kwargs["project_relative"] = project_relative
    if "ctx" in parameters:
        kwargs["ctx"] = ctx
    return dict(to_fs(**kwargs))


def _misfit_object_kinds(misfit: Any) -> List[str]:
    """Return the comparison kinds of a misfit mapping or object without exporting its data."""

    if misfit is None or isinstance(misfit, Mapping):
        return _misfit_comparison_kinds(misfit)
    misfit = getattr(misfit, "misfit", misfit)  # ImagingProblem's payload adapter
    terms = getattr(misfit, "explicit_terms", None)
    comparisons = (
        [term.comparison for term in terms]
        if terms
        else [getattr(misfit, "comparison", None)]
    )
    return [str(c.kind) for c in comparisons if c is not None]


def _misfit_comparison_kinds(misfit: Optional[Mapping[str, Any]]) -> List[str]:
    """Return every comparison kind named by a serialized misfit."""

    if not misfit:
        return []
    kinds = []
    comparison = misfit.get("comparison")
    if isinstance(comparison, Mapping) and comparison.get("kind"):
        kinds.append(str(comparison["kind"]))
    for term in misfit.get("objective_terms") or ():
        comparison = term.get("comparison") if isinstance(term, Mapping) else None
        if isinstance(comparison, Mapping) and comparison.get("kind"):
            kinds.append(str(comparison["kind"]))
    return kinds


def _kernel_derivative(
    value: Optional[Mapping[str, Any]], *, residuals: Sequence[str]
) -> Optional[Dict[str, Any]]:
    """Validate a ``kernel_derivative`` request against the job-level contract."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("kernel_derivative must be a mapping")
    allowed = {
        "order",
        "axis",
        "residual",
        "window",
        "order_weights",
        "source_derivative",
        "export_lower_orders",
        "field_storage",
        "field_memory_fraction",
    }
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(
            f"unsupported kernel_derivative option(s): {', '.join(unknown)}"
        )
    payload: Dict[str, Any] = {}
    if "field_storage" in value:
        if value["field_storage"] not in ("auto", "memory", "disk"):
            raise ValueError(
                "kernel_derivative field_storage must be auto, memory or disk"
            )
        payload["field_storage"] = value["field_storage"]
    if "field_memory_fraction" in value:
        fraction = value["field_memory_fraction"]
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ValueError(
                "kernel_derivative field_memory_fraction must be a finite number in [0,1]"
            )
        payload["field_memory_fraction"] = float(fraction)

    if "order" in value:
        order = int(value["order"])
        if (
            isinstance(value["order"], bool)
            or order != value["order"]
            or order < 0
            or order > 4
        ):
            raise ValueError("kernel_derivative order must be between 0 and 4")
        payload["order"] = order
    if "axis" in value:
        axis = str(value["axis"]).strip().lower()
        if axis not in {"fourier", "laplace"}:
            raise ValueError("kernel_derivative axis must be 'fourier' or 'laplace'")
        payload["axis"] = axis
    residual = str(value.get("residual", "")).strip().lower()
    if not residual:
        raise ValueError(
            "kernel_derivative requires residual in "
            f"{{{', '.join(residuals)}}} for this workflow"
        )
    if residual not in residuals:
        raise ValueError(
            f"kernel_derivative residual {residual!r} is not allowed here; "
            f"choose one of {', '.join(residuals)}"
        )
    payload["residual"] = residual
    if "export_lower_orders" in value:
        if not isinstance(value["export_lower_orders"], bool):
            raise ValueError("export_lower_orders must be a boolean")
        if value["export_lower_orders"] and residual != "derivative":
            raise ValueError("export_lower_orders requires a derivative residual")
        payload["export_lower_orders"] = value["export_lower_orders"]
    if "window" in value:
        if isinstance(value["window"], Mapping):
            if residual != "window" or "order" not in payload:
                raise ValueError(
                    "receiver-dependent windows require residual=window and an explicit order"
                )
            if not value["window"] or any(
                not isinstance(name, str)
                or not name
                or not isinstance(path, (str, Path))
                or not str(path)
                for name, path in value["window"].items()
            ):
                raise ValueError(
                    "receiver-dependent window maps receiver-group names to HDF5 dataset paths"
                )
            payload["window"] = {
                name: str(path) for name, path in value["window"].items()
            }
        else:
            window = [float(v) for v in value["window"]]
            if (
                not 1 <= len(window) <= 5
                or not all(math.isfinite(v) for v in window)
                or window[-1] == 0.0
            ):
                raise ValueError(
                    "kernel_derivative window needs 1 to 5 coefficients with a nonzero last term"
                )
            payload["window"] = window
            if "order" in payload and payload["order"] != len(window) - 1:
                raise ValueError("kernel_derivative order must equal the window degree")
            if residual != "window":
                raise ValueError("kernel_derivative window requires residual = window")
    elif residual == "window":
        raise ValueError(
            "kernel_derivative residual 'window' requires window coefficients"
        )
    if "order_weights" in value:
        weights = [float(v) for v in value["order_weights"]]
        if (
            not 1 <= len(weights) <= 5
            or not all(math.isfinite(w) for w in weights)
            or any(w < 0 for w in weights)
            or weights[-1] <= 0
        ):
            raise ValueError(
                "kernel_derivative order_weights must be 1 to 5 nonnegative values "
                "with a positive last weight"
            )
        payload["order_weights"] = weights
        if residual != "jet" or len(weights) != payload.get("order", 1) + 1:
            raise ValueError(
                "kernel_derivative order_weights requires a jet with order+1 weights"
            )
    if "source_derivative" in value:
        policy = str(value["source_derivative"]).strip().lower()
        if policy not in {"frozen", "total"}:
            raise ValueError(
                "kernel_derivative source_derivative must be frozen or total"
            )
        payload["source_derivative"] = policy
    return payload


def _observed_groups(
    observed: Optional[Union[str, Path, Mapping[str, Union[str, Path]]]],
    simulation: BaseSimulation,
    *,
    fallback: str = "surface",
) -> Optional[Dict[str, Optional[Path]]]:
    """Normalize observed data into ``receiver group -> path`` (project-resolved)."""

    if observed is None:
        return None
    if isinstance(observed, Mapping):
        if not observed:
            raise ValueError("observed data mapping must not be empty")
        return {
            str(name): _input_path(path, simulation) for name, path in observed.items()
        }
    path = _input_path(observed, simulation)
    names = _receiver_group_names(simulation) or [fallback]
    return {name: path for name in names}


def _receiver_group_names(simulation: BaseSimulation) -> List[str]:
    acquisition = getattr(simulation, "acquisition", None)
    groups = getattr(acquisition, "receiver_groups", None) or ()
    return [str(group.name) for group in groups]


def _incremental_trace_outputs(
    baseline: TraceOutputSpec, *, keep_baseline: bool
) -> TraceOutputSpec:
    incremental_groups = [f"{group}_inc" for group in baseline.groups]
    incremental_components = []
    for component in baseline.components:
        group, separator, name = component.partition(":")
        incremental_components.append(f"{group}_inc:{name}" if separator else component)
    if keep_baseline:
        return replace(
            baseline,
            groups=[*baseline.groups, *incremental_groups],
            components=[*baseline.components, *incremental_components],
        )
    return replace(
        baseline, groups=incremental_groups, components=incremental_components
    )


def _min_support(value: Any) -> Optional[float]:
    """Validate ``fwi_operator.controls.min_support`` (a non-negative number)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("min_support must be a number")
    threshold = float(value)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("min_support must be a finite non-negative number")
    return threshold


def _postprocess_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return bool(value)


def _map_kernel_window(
    selection: Optional[Mapping[str, Any]], resolve: Callable[[str], Any]
) -> Optional[Dict[str, Any]]:
    """Transform window file paths while preserving their HDF5 dataset names."""
    if selection is None:
        return None
    result = copy.deepcopy(dict(selection))
    if isinstance(result.get("window"), Mapping):
        windows = {}
        for name, locator in result["window"].items():
            file, separator, dataset = str(locator).rpartition(":")
            if not separator or not file or not dataset:
                raise ValueError("receiver windows require file.h5:/dataset locators")
            windows[name] = f"{resolve(file)}:{dataset}"
        result["window"] = windows
    return result


def _kernel_window_fingerprint(
    selection: Optional[Mapping[str, Any]], project: Optional[Union[str, Path]]
) -> Dict[str, Any]:
    """Identify the live contents of all receiver-window inputs."""
    if selection is None or not isinstance(selection.get("window"), Mapping):
        return {}
    inputs = {}
    resolved = _map_kernel_window(
        selection, lambda path: Path(project or ".") / Path(path)
    )
    assert resolved is not None
    for name, locator in sorted(resolved["window"].items()):
        file, _, dataset = locator.rpartition(":")
        inputs[name] = {"dataset": dataset, **BaseJob._path_content_fingerprint(file)}
    return {"receiver_windows": inputs}


def _check_material_controls(
    simulation: Any, selected: Any, *, all_materials: Any = False
) -> None:
    """Validate active material bases for every domain before solver submission."""
    if os.environ.get("FS_INTERNAL_GRID_CONTROLS") == "1":
        return
    from frequensolve.model.parameterization import (
        ParameterizedProperty,
        TensorBSplineControl,
        TensorHatControl,
    )

    model = getattr(simulation, "model", None)
    for layer in getattr(model, "subdomains", ()):
        for prop in (
            *layer.properties.values(),
            *getattr(layer, "fields", {}).values(),
        ):
            if (
                isinstance(prop, ParameterizedProperty)
                and (all_materials or prop.id in selected)
                and isinstance(prop.control, (TensorHatControl, TensorBSplineControl))
            ):
                raise ValueError(
                    "GridParameters are disabled for extended imaging and inversion. "
                    "Use Cartesian RTM (ImageKernelJob) for sampled images or "
                    f"MeshParameters for derivatives. Control {prop.id!r}."
                )


class _ImagingJobBase(BaseJob):
    """Shared serialization behavior for the imaging job family."""

    # Point-load policy of the forward job that produced the observations.
    # ``None`` keeps singular loads.
    _incident_load: Optional[Dict[str, Any]] = None

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize the job with the point loads of its forward modelling."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        if self._incident_load is not None:
            payload["point_source"] = dict(self._incident_load)
        return payload

    def _unit_children(self) -> Iterator[Tuple[str, Any]]:
        """Yield the job's inputs, then the authored inputs it was built from.

        An imaging problem's backend records the problem's control space
        (``_unit_sources``), whose bare block lengths and limits no job
        field keeps, so :meth:`check_units` reports them on every job.
        """

        yield from super()._unit_children()
        yield from self.__dict__.get("_unit_sources", ())

    def _check_inversion_controls(self) -> None:
        """Keep active tensor bases out of solver jobs, including older solvers."""
        if isinstance(self, FWIOperatorJob):
            selected = {
                k.removeprefix("model.")
                for k in self.active or ()
                if k.startswith("model.")
            }
            selected.update(self.control_active or ())
            # An extension can borrow a material basis absent from the active view.
            for field in (self.extension or {}).get("fields", ()):
                selected.add(field["control"].removeprefix("model."))
            all_materials = False
        elif isinstance(self, ControlGradientJob):
            selected = set(self.active or ())
            all_materials = self.active is None
        else:
            return
        _check_material_controls(
            self.effective_simulation, selected, all_materials=all_materials
        )

    def save(self) -> Path:
        """Validate active material bases even when optional preflight is skipped."""
        self._check_inversion_controls()
        return super().save()

    def _external_input_fingerprint(self) -> Optional[Dict[str, str]]:
        """Refresh mutable window inputs even when the job has been saved."""
        selection = getattr(self, "kernel_derivative", None)
        if selection is not None and isinstance(selection.get("window"), Mapping):
            return self._refresh_external_input_fingerprint(require_inputs=True)
        return super()._external_input_fingerprint()

    _EXTRA_FINGERPRINT_FIELDS: ClassVar[Tuple[str, ...]] = (
        "Imaging",
        "point_source",
        "fwi_operator",
        "kernel_derivative",
    )

    @staticmethod
    def _fingerprint_job_payload(
        job_data: Dict[str, Any],
        *,
        include_frequencies: bool = False,
    ) -> Dict[str, Any]:
        """Select solver-relevant fields, including the new imaging blocks."""

        payload = BaseJob._fingerprint_job_payload(
            job_data, include_frequencies=include_frequencies
        )
        for field in _ImagingJobBase._EXTRA_FINGERPRINT_FIELDS:
            if field in job_data and field not in payload:
                payload[field] = job_data[field]
        return payload

    @staticmethod
    def effective_output_request_payload_from_fs(
        job_payload: Mapping[str, Any],
        *,
        simulation_payload: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extract the output request, including the new imaging blocks."""

        request = BaseJob.effective_output_request_payload_from_fs(
            job_payload, simulation_payload=simulation_payload
        )
        for field in _ImagingJobBase._EXTRA_FINGERPRINT_FIELDS:
            if field in job_payload and field not in request:
                request[field] = job_payload[field]
        return request

    @classmethod
    def _load_context(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]],
        project_path: Optional[Union[str, Path]],
    ) -> Tuple[BaseSimulation, Callable[[Optional[Union[str, Path]]], Optional[Path]]]:
        """Load the simulation and return ``(simulation, resolve)``."""

        source_project = data.get("project_path")
        resolved_project = project_path or source_project
        simulation = cls._load_simulation_for_job(
            data["simulation"],
            base_path=base_path,
            project_path=resolved_project,
            source_project=source_project,
        )

        def resolve(value: Optional[Union[str, Path]]) -> Optional[Path]:
            return _resolve_saved_job_path(
                value,
                base_path=base_path,
                project_path=resolved_project,
                source_project=source_project,
            )

        return simulation, resolve

    @staticmethod
    def _finish_load(job: "BaseJob", data: Mapping[str, Any]) -> None:
        job.preserve_task_outputs = data.get("preserve_task_outputs", False)
        if not isinstance(job.preserve_task_outputs, bool):
            raise TypeError("preserve_task_outputs must be a boolean")
        job._restore_simulation_overrides(data)
        job._job_id = data.get("job_id")
        if "point_source" in data:
            from frequensolve.simulation.jobs.forward import _SpectralForwardJob

            _SpectralForwardJob._read_point_source(dict(data))
            job.__dict__["_incident_load"] = dict(data["point_source"])


# ---------------------------------------------------------------------------
# FWIOperatorJob
# ---------------------------------------------------------------------------


def _validate_receiver_diagonal(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate probe count, seed and optional stratified shot sample count."""
    if not isinstance(value, Mapping):
        raise TypeError("receiver_diagonal must be a mapping")
    unknown = set(value) - {"probes", "seed", "output", "source_samples", "blocks"}
    if unknown:
        raise ValueError(f"unsupported receiver_diagonal options: {sorted(unknown)}")
    payload = dict(value)
    if "blocks" in payload:
        blocks = payload["blocks"]
        if not isinstance(blocks, Mapping) or set(blocks) - {"controls", "output"}:
            raise ValueError("receiver blocks require controls and an optional output")
        names = blocks.get("controls")
        if not isinstance(names, (list, tuple)) or len(names) < 2:
            raise ValueError("receiver blocks require at least two controls")
        if any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("receiver block controls must be nonempty names")
        names = [n.removeprefix("model.") for n in names]
        if len(set(names)) != len(names):
            raise ValueError("receiver block controls must be distinct")
        payload["blocks"] = {**blocks, "controls": names}
    for key in ("probes", "seed", "source_samples"):
        if key not in payload:
            continue
        number = payload[key]
        if isinstance(number, bool) or not isinstance(number, (int, np.integer)):
            raise ValueError(f"receiver_diagonal {key} must be an integer")
        if key in {"probes", "source_samples"} and number <= 0:
            raise ValueError(f"receiver_diagonal {key} must be positive")
        if not -(2**31) <= number < 2**31:
            raise ValueError(
                f"receiver_diagonal {key} exceeds the native integer range"
            )
        payload[key] = int(number)
    return payload


def _validate_wri(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("wri must be a mapping")
    allowed = {
        "penalty",
        "data_scale",
        "objective_normalization",
        "normalization_only",
        "correction_split",
        "local_correction_weight",
        "formulation",
        "receiver_group",
        "receiver_groups",
        "curvature",
        "diagonal",
    }
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unsupported wri option(s): {', '.join(unknown)}")
    if "penalty" not in value:
        raise ValueError("wri requires a positive penalty")
    penalty = float(value["penalty"])
    if not np.isfinite(penalty) or penalty <= 0.0:
        raise ValueError("wri penalty must be finite and positive")
    payload: Dict[str, Any] = {"penalty": penalty}
    if "formulation" in value:
        if value["formulation"] not in ("centered", "original"):
            raise ValueError("wri formulation must be centered or original")
        payload["formulation"] = value["formulation"]
    normalization = value.get("objective_normalization", "observed_energy")
    if isinstance(normalization, str):
        if normalization not in {"observed_energy", "none"}:
            raise ValueError(
                "wri objective_normalization must be observed_energy, none or a positive divisor"
            )
    else:
        normalization = float(normalization)
        if not np.isfinite(normalization) or normalization <= 0:
            raise ValueError(
                "wri objective_normalization divisor must be finite and positive"
            )
    if "objective_normalization" in value:
        payload["objective_normalization"] = normalization
    if "normalization_only" in value:
        if not isinstance(value["normalization_only"], bool):
            raise ValueError("wri normalization_only must be boolean")
        payload["normalization_only"] = value["normalization_only"]
        if value["normalization_only"] and "curvature" in value:
            raise ValueError("WRI normalization_only does not compute curvature")
    if "local_correction_weight" in value:
        weight = float(value["local_correction_weight"])
        if not np.isfinite(weight) or weight < 1.0:
            raise ValueError(
                "wri local_correction_weight must be finite and at least one"
            )
        payload["local_correction_weight"] = weight
    if "correction_split" in value:
        if not isinstance(value["correction_split"], bool):
            raise ValueError("wri correction_split must be boolean")
        payload["correction_split"] = value["correction_split"]
    if "data_scale" in value:
        scale = value["data_scale"]
        if isinstance(scale, str):
            if scale.strip().lower() != "auto":
                raise ValueError("wri data_scale must be 'auto' or a positive number")
            payload["data_scale"] = "auto"
        else:
            scale = float(scale)
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("wri data_scale must be 'auto' or a positive number")
            payload["data_scale"] = scale
    if "receiver_group" in value and "receiver_groups" in value:
        raise ValueError(
            "wri receiver_group and receiver_groups are mutually exclusive"
        )
    if "receiver_group" in value:
        group = str(value["receiver_group"]).strip()
        if not group:
            raise ValueError("wri receiver_group must be non-empty")
        payload["receiver_group"] = group
    if "receiver_groups" in value:
        groups = [str(g).strip() for g in value["receiver_groups"]]
        if not groups or any(not g for g in groups) or len(set(groups)) != len(groups):
            raise ValueError("wri receiver_groups must be unique non-empty names")
        payload["receiver_groups"] = groups
    if "curvature" in value:
        curvature = str(value["curvature"]).strip().lower()
        if curvature not in {
            "metric_frozen",
            "exact_gn",
            "fixed_wavefield",
            "joint_schur",
        }:
            raise ValueError(
                "wri curvature must be metric_frozen, exact_gn, fixed_wavefield or joint_schur"
            )
        if (
            curvature in {"metric_frozen", "exact_gn"}
            and value.get("formulation", "centered") != "centered"
        ):
            raise ValueError("centered WRI curvature requires formulation centered")
        payload["curvature"] = curvature
    if "diagonal" in value:
        if value.get("curvature") or value.get("normalization_only"):
            raise ValueError("wri diagonal requires a gradient job")
        if not isinstance(value["diagonal"], (str, Path)) or not str(value["diagonal"]):
            raise ValueError("wri diagonal must be an output path")
        payload["diagonal"] = value["diagonal"]
    return payload


def _validate_source_controls(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("source_controls must be a mapping")
    allowed = {"location_method", "reference_step"}
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unsupported source_controls option(s): {', '.join(unknown)}")
    payload: Dict[str, Any] = {}
    if "location_method" in value:
        method = str(value["location_method"]).strip().lower()
        if method not in {"analytic", "local_fd4"}:
            raise ValueError(
                "source_controls location_method must be analytic or local_fd4"
            )
        payload["location_method"] = method
    if "reference_step" in value:
        step = float(value["reference_step"])
        if not 1e-6 <= step <= 1e-2:
            raise ValueError(
                "source_controls reference_step must be within [1e-6, 1e-2]"
            )
        payload["reference_step"] = step
    return payload


def _validate_scale(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"value", "units"}:
        raise ValueError(f"{name} must be a {{value, units}} mapping")
    scale = float(value["value"])
    units = str(value["units"]).strip()
    if not np.isfinite(scale) or scale <= 0.0 or not units:
        raise ValueError(f"{name} requires a positive value and non-empty units")
    return {"value": scale, "units": units}


def _validate_extension_solver(
    value: Mapping[str, Any], result_dir: Path
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("extension solver must be a mapping")
    allowed = {
        "damping",
        "relative_damping",
        "lag_penalty",
        "lag_scale",
        "field_scales",
        "frequency_weights",
        "gradient_checkpoints",
        "gradient_checkpoint_interval",
        "relative_tolerance",
        "absolute_tolerance",
        "max_iterations",
        "cache_mb",
        "require_convergence",
        "solution",
        "report",
        "workspace_mb",
        "offset_penalty",
        "offset_scale",
        "max_outer_iterations",
        "max_line_search",
        "gradient_relative_tolerance",
        "gradient_absolute_tolerance",
    }
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(
            f"unsupported extension solver option(s): {', '.join(unknown)}"
        )
    missing = sorted({"solution", "report"}.difference(value))
    if missing:
        raise ValueError(f"extension solver requires {', '.join(missing)}")
    if ("damping" in value) == ("relative_damping" in value):
        raise ValueError("extension solver requires damping or relative_damping")
    payload: Dict[str, Any] = {}
    key = "damping" if "damping" in value else "relative_damping"
    damping = np.asarray(value[key], dtype=float)
    if (
        damping.ndim > (1 if key == "damping" else 0)
        or not damping.size
        or not np.all(np.isfinite(damping))
        or np.any(damping <= 0.0)
    ):
        raise ValueError(f"extension solver {key} must be finite and positive")
    payload[key] = damping.tolist()
    if "frequency_weights" in value:
        weights = np.asarray(value["frequency_weights"], dtype=float)
        if (
            weights.ndim != 1
            or not weights.size
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            raise ValueError(
                "shared extension frequency_weights must be finite, nonnegative and not all zero"
            )
        payload["frequency_weights"] = weights.tolist()
    for key in ("lag_penalty", "offset_penalty"):
        if key in value:
            penalty = float(value[key])
            if not np.isfinite(penalty) or penalty < 0.0:
                raise ValueError(
                    f"extension solver {key} must be finite and nonnegative"
                )
            payload[key] = penalty
            scale_key = key.replace("penalty", "scale")
            if penalty > 0.0 and scale_key not in value:
                raise ValueError(f"extension solver {key} > 0 requires {scale_key}")
    for key in ("lag_scale", "offset_scale"):
        if key in value:
            payload[key] = _validate_scale(value[key], f"extension solver {key}")
    if "field_scales" in value:
        scales = [float(v) for v in value["field_scales"]]
        if not scales or any(not np.isfinite(s) or s <= 0.0 for s in scales):
            raise ValueError("extension solver field_scales must be positive")
        payload["field_scales"] = scales
    if "workspace_mb" in value:
        warnings.warn(WORKSPACE_DEPRECATION, DeprecationWarning, stacklevel=3)
    for key in (
        "relative_tolerance",
        "absolute_tolerance",
        "cache_mb",
        "gradient_relative_tolerance",
        "gradient_absolute_tolerance",
    ):
        if key in value:
            number = float(value[key])
            if not np.isfinite(number) or number < 0.0:
                raise ValueError(
                    f"extension solver {key} must be finite and nonnegative"
                )
            payload[key] = number
    for key in ("max_iterations", "max_outer_iterations", "max_line_search"):
        if key in value:
            count = int(value[key])
            if count < 0:
                raise ValueError(f"extension solver {key} must be nonnegative")
            payload[key] = count
    if "require_convergence" in value:
        payload["require_convergence"] = bool(value["require_convergence"])
    payload["solution"] = _output_path(value["solution"], result_dir)
    payload["report"] = _output_path(value["report"], result_dir)
    if "gradient_checkpoints" in value:
        if not str(value["gradient_checkpoints"]).strip():
            raise ValueError("gradient_checkpoints must be a nonempty output prefix")
        payload["gradient_checkpoints"] = _output_path(
            value["gradient_checkpoints"], result_dir
        )
    if "gradient_checkpoint_interval" in value:
        interval = value["gradient_checkpoint_interval"]
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, np.integer))
            or interval < 1
        ):
            raise ValueError("gradient_checkpoint_interval must be a positive integer")
        payload["gradient_checkpoint_interval"] = int(interval)
    return payload


def _validate_extension(
    value: Mapping[str, Any], simulation: BaseSimulation, result_dir: Path
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("extension must be a mapping")
    allowed = {
        "fields",
        "direction",
        "covector",
        "manifest",
        "image",
        "solver",
        "stack_weights",
        "cache_solution",
    }
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unsupported extension option(s): {', '.join(unknown)}")
    fields = list(value.get("fields") or [])
    if not fields:
        raise ValueError("extension requires at least one field")
    payload_fields = []
    seen = set()
    for field in fields:
        if not isinstance(field, Mapping) or not field.get("control"):
            raise ValueError("every extension field requires a control ID")
        control = unqualified_block_name(field["control"])
        if control in seen:
            raise ValueError(f"duplicate extension control {control!r}")
        seen.add(control)
        # ``lags`` (full source delays) is only written for solvers without
        # ``imaging.extension.half_lags``; see HalfLags.to_fs.
        axes = [key for key in ("half_lags", "lags", "offsets") if key in field]
        if len(axes) != 1:
            raise ValueError(
                "extension fields need exactly one of half_lags or offsets"
            )
        entry: Dict[str, Any] = {"control": control}
        if axes[0] != "offsets":
            lags = field[axes[0]]
            missing = sorted({"count", "origin", "spacing", "units"}.difference(lags))
            if missing:
                raise ValueError(f"extension {axes[0]} require {', '.join(missing)}")
            count = int(lags["count"])
            spacing = float(lags["spacing"])
            units = str(lags["units"]).strip()
            if count < 1 or not np.isfinite(spacing) or spacing <= 0.0 or not units:
                raise ValueError(
                    f"extension {axes[0]} need count >= 1, positive spacing, units"
                )
            entry[axes[0]] = {
                "count": count,
                "origin": float(lags["origin"]),
                "spacing": spacing,
                "units": units,
            }
        else:
            offsets = field["offsets"]
            missing = sorted({"half_offsets", "units"}.difference(offsets))
            if missing:
                raise ValueError(f"extension offsets require {', '.join(missing)}")
            half_offsets = [
                [float(v) for v in vector] for vector in offsets["half_offsets"]
            ]
            if not half_offsets or any(not 2 <= len(v) <= 3 for v in half_offsets):
                raise ValueError("extension half_offsets must be 2D or 3D vectors")
            units = str(offsets["units"]).strip()
            if not units:
                raise ValueError("extension offsets require units")
            entry_offsets: Dict[str, Any] = {
                "half_offsets": half_offsets,
                "units": units,
            }
            if "packet_mb" in offsets:
                packet = float(offsets["packet_mb"])
                if not np.isfinite(packet) or packet <= 0.0:
                    raise ValueError("extension offsets packet_mb must be positive")
                entry_offsets["packet_mb"] = packet
            if "artifact" in offsets:
                entry_offsets["artifact"] = _input_path(offsets["artifact"], simulation)
            entry["offsets"] = entry_offsets
        payload_fields.append(entry)
    payload: Dict[str, Any] = {"fields": payload_fields}
    if "stack_weights" in value:
        weights = np.asarray(value["stack_weights"])
        if (
            weights.ndim != 1
            or not weights.size
            or weights.dtype.kind not in "iuf"
            or not np.isfinite(weights).all()
        ):
            raise ValueError(
                "extension.stack_weights requires finite real frequency weights"
            )
        payload["stack_weights"] = weights.astype(float).tolist()
    if "cache_solution" in value:
        if not isinstance(value["cache_solution"], bool):
            raise TypeError("extension.cache_solution must be boolean")
        payload["cache_solution"] = value["cache_solution"]
    if value.get("direction") is not None:
        payload["direction"] = _input_path(value["direction"], simulation)
    if value.get("covector") is not None:
        payload["covector"] = _output_path(value["covector"], result_dir)
    if value.get("manifest") is not None:
        payload["manifest"] = _output_path(value["manifest"], result_dir)
    if value.get("image") is not None:
        image = value["image"]
        if not isinstance(image, Mapping) or set(image).difference(
            {"path", "paraview"}
        ):
            raise ValueError("extension.image accepts path and paraview")
        path = image.get("path")
        if not isinstance(path, (str, Path)) or Path(path).suffix != ".h5":
            raise ValueError("extension.image.path must end in .h5")
        para = image.get("paraview", False)
        if not isinstance(para, bool):
            raise ValueError("extension.image.paraview must be a boolean")
        payload["image"] = {"path": _output_path(path, result_dir), "paraview": para}
    if value.get("solver") is not None:
        payload["solver"] = _validate_extension_solver(value["solver"], result_dir)
    return payload


def _validate_reflectivity(
    value: Mapping[str, Any], result_dir: Path
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("reflectivity must be a mapping")
    allowed = {"parameterization", "workspace_mb", "fields", "solver"}
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unsupported reflectivity option(s): {', '.join(unknown)}")
    parameterization = str(value.get("parameterization", "")).strip().lower()
    if parameterization not in _REFLECTIVITY_PARAMETERIZATIONS:
        raise ValueError(
            "reflectivity parameterization must be one of "
            + ", ".join(_REFLECTIVITY_PARAMETERIZATIONS)
        )
    fields = list(value.get("fields") or [])
    if not fields:
        raise ValueError("reflectivity requires at least one field")
    max_axis = 2 if parameterization == "vp_ip" else 3
    payload_fields = []
    names = set()
    for field in fields:
        if not isinstance(field, Mapping):
            raise TypeError("reflectivity fields must be mappings")
        missing = sorted({"name", "layer", "axis"}.difference(field))
        if missing:
            raise ValueError(f"reflectivity fields require {', '.join(missing)}")
        name = str(field["name"]).strip()
        if not name or not (name[0].isalpha() and name.replace("_", "").isalnum()):
            raise ValueError(
                f"reflectivity field name {name!r} must match [A-Za-z][A-Za-z0-9_]*"
            )
        if name in names:
            raise ValueError(f"duplicate reflectivity field {name!r}")
        names.add(name)
        layer = int(field["layer"])
        axis = int(field["axis"])
        if layer < 1:
            raise ValueError("reflectivity layer is one-based and positive")
        if not 1 <= axis <= max_axis:
            raise ValueError(
                f"reflectivity axis must be between 1 and {max_axis} for {parameterization}"
            )
        has_basis = field.get("basis") is not None
        has_control = field.get("control") is not None
        if has_basis == has_control:
            raise ValueError("reflectivity fields need exactly one of basis or control")
        entry: Dict[str, Any] = {"name": name, "layer": layer, "axis": axis}
        if has_basis:
            entry["basis"] = unqualified_block_name(field["basis"])
        else:
            control = field["control"]
            control_payload = (
                control.to_fs()
                if hasattr(control, "to_fs")
                else copy.deepcopy(dict(control))
            )
            entry["control"] = control_payload
        payload_fields.append(entry)
    payload: Dict[str, Any] = {
        "parameterization": parameterization,
        "fields": payload_fields,
    }
    if "workspace_mb" in value:
        warnings.warn(WORKSPACE_DEPRECATION, DeprecationWarning, stacklevel=3)
    if "solver" in value:
        from .rwi import _solver_options, _wire_solver

        payload["solver"] = _wire_solver(_solver_options(value["solver"]))
        for key, suffix in (("solution", ".h5"), ("report", ".json")):
            output = _output_path(payload["solver"][key], result_dir)
            if output is None or output.suffix != suffix:
                raise ValueError(
                    f"reflectivity solver {key} must have {suffix} extension"
                )
            payload["solver"][key] = output
    return payload


def _validate_reduced_normal(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("reduced_normal must be a mapping")
    allowed = {"relative_tolerance", "absolute_tolerance", "max_iterations"}
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise ValueError(f"unsupported reduced_normal option(s): {', '.join(unknown)}")
    payload: Dict[str, Any] = {}
    for key in ("relative_tolerance", "absolute_tolerance"):
        if key in value:
            number = float(value[key])
            if not np.isfinite(number) or number < 0.0:
                raise ValueError(f"reduced_normal {key} must be finite and nonnegative")
            payload[key] = number
    if "max_iterations" in value:
        count = int(value["max_iterations"])
        if count < 0:
            raise ValueError("reduced_normal max_iterations must be nonnegative")
        payload["max_iterations"] = count
    return payload


@register_class
class FWIOperatorJob(_ImagingJobBase):
    """One task-local ``fwi_operator`` action over the shared control registry.

    Args:
        name: Job name.
        simulation: Simulation whose model and acquisition define the registry.
        f_list: One frequency per task.
        action: One of ``calibrate``, ``linearize``, ``jvp``, ``vjp``,
            ``normal``, ``wri``, ``solve``, ``receiver_linearize``,
            ``receiver_jvp`` or ``receiver_vjp``.
        receiver_state: Receiver state or multi-group collection stem; output
            for ``receiver_linearize``, input for receiver JVP/VJP.
        receiver_vector: Receiver vector or collection stem; output for
            ``receiver_jvp``, dual input for ``receiver_vjp``.
        channel: Receiver linearization channel, ``base`` or ``base_df``.
        source_derivative: Explicit receiver frequency-derivative policy.
        field_retention: Receiver linearization retention, ``checkpoint`` or ``replay``.
        field_reuse: Receiver VJP field policy, ``checkpoint`` or ``replay``.
        active: Ordered qualified block names (``model.<id>``,
            ``source.<i>.<quantity>``, ``reflectivity.<name>``; bare material
            IDs are qualified as ``model.<id>``). Required (may be empty) for
            state actions; must be ``None`` for ``calibrate`` and ``wri``.
        state: ``fs-objective-linearization-5`` stem: an output for
            ``linearize`` and reflectivity ``solve`` (result-relative), an input otherwise.
        background: Optional native background checkpoint manifest; output
            for linearize, input for ordinary material JVP/VJP/normal.
        background_layout: Files of a linearize ``background`` capture,
            ``"rank"`` (one HDF5 file per MPI rank) or ``"shared"`` (one file
            per task); ``None`` keeps Sauce's default (``"rank"``).
        covector: ``fs-control-vector-1`` output stem (``model_covector`` for
            ``wri``).
        direction: ``fs-control-vector-1`` input (``model_direction`` for
            ``wri``).
        directions: Several ``fs-control-vector-1`` inputs of one material
            ``normal``; each task applies all of them after one background
            solve (or restore) per source batch.
        covectors: One ``fs-control-vector-1`` output stem per entry of
            ``directions``.
        direction_set: One ``fs-control-vector-set-1`` input holding every
            direction of a ``jvp`` (one row) or ``normal`` as rows; every
            frequency task reads it as is and checks its control identity.
        covector_set: ``fs-control-vector-set-1`` output stem of a
            ``direction_set`` normal: each task writes one file with a
            covector row per direction.
        regularization: Native ``control_sensitivities.Regularization``
            request with ``inputs``/``outputs`` lists that a ``normal`` job's
            postprocess applies after its tasks (requires ``control_active``).
        objective_vector: ``fs-objective-vector-5`` output (``jvp``) or input
            (``vjp``, optional ``solve`` target).
        objective: Optional scalar objective report output.
        control_state: ``fs-control-state-1`` baseline input.
        pml_stage: Experimental immutable patch stage bundle or its manifest/identity
            mapping. Requires an explicit candidate ``control_state`` and a
            simulation loaded from the bundle. Controlled patch PML remains gated.
        stage_mesh: Experimental frequency-mesh companion, or ``"capture"`` with
            ``action="linearize"`` and the canonical stage baseline. Capture stops
            after hierarchy construction; publish its task-local manifest through
            ``pml_stage.publish_mesh``. Uses one frequency per job.
        state_output: ``fs-control-state-1`` baseline output (exact name in a
            single-task job, ``<stem>_<task><ext>`` per task otherwise).
        manifest: ``fs-control-registry-1`` output (same naming rule).
        min_support: Optional ``fwi_operator.controls.min_support`` relative
            support threshold (Sauce default ``1e-2``) used for the
            ``/support/<block>`` bitmasks of ``state_output`` and covectors.
        support_measure: Also export the quantized ``/support_measure/<block>``
            diagnostic (``fwi_operator.controls.support_measure``).
        model_gradient: Request the reduced background covector after ``solve``.
        cache_receiver_state: Allow the state to cache receiver values.
        source_controls: ``fwi_operator.source_controls`` mapping.
        balance: ``fs-objective-balance-1`` output for ``calibrate``.
        wri: ``fwi_operator.wri`` mapping (``penalty`` required).
        extension: ``fwi_operator.extension`` mapping.
        reflectivity: ``fwi_operator.reflectivity`` mapping.
        reduced_normal: ``fwi_operator.reduced_normal`` mapping (may be empty).
        misfit: ``Imaging.misfit`` mapping or object with ``to_fs``.
        kernel_derivative: Optional total spectral kernel derivative request.
        smoothing: Optional :class:`SmoothingConfig` applied by the ``smooth``
            postprocess to the covector task parts.
        weights: Optional per-frequency weights for that postprocess.
        control_active: Unqualified names for ``control_sensitivities.active``.
        sensitivity_quadrature: Defaults to ``"wavefield"``: gradients, VJPs
            and receiver VJPs integrate with the quadrature of the JVP and
            normal actions, so pullbacks are the exact coefficient covectors of
            the discrete objective (``vjp`` is the transpose of ``jvp``).
            ``"auto"`` is equivalent: it keeps native quadrature for every
            ``fwi_operator`` action. Explicit ``"tensor_points"`` samples
            tensor-hat controls at their nodes without cell-volume weights;
            ``"material_intersections"`` changes only the pullback when
            assembly uses wavefield points alone. With meshed properties,
            the default already follows material cuts in assembly.
        gram_derivative: Optional ``control_sensitivities.gram_derivative``.
        outputs: Optional output requests.
    """

    supports_trace_packing: ClassVar[bool] = False

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        f_list: Union[Sequence[Union[float, complex]], np.ndarray],
        *,
        action: str,
        active: Optional[Sequence[str]] = None,
        receiver_state: Optional[Union[str, Path]] = None,
        receiver_vector: Optional[Union[str, Path]] = None,
        channel: Optional[str] = None,
        source_derivative: Optional[str] = None,
        field_retention: Optional[str] = None,
        field_reuse: Optional[str] = None,
        state: Optional[Union[str, Path]] = None,
        background: Optional[Union[str, Path]] = None,
        background_layout: Optional[str] = None,
        covector: Optional[Union[str, Path]] = None,
        direction: Optional[Union[str, Path]] = None,
        directions: Optional[Sequence[Union[str, Path]]] = None,
        covectors: Optional[Sequence[Union[str, Path]]] = None,
        direction_set: Optional[Union[str, Path]] = None,
        covector_set: Optional[Union[str, Path]] = None,
        regularization: Optional[Mapping[str, Any]] = None,
        objective_vector: Optional[Union[str, Path]] = None,
        objective: Optional[Union[str, Path]] = None,
        control_state: Optional[Union[str, Path]] = None,
        pml_stage: Optional[Union[PatchStageSnapshot, Mapping[str, Any]]] = None,
        stage_mesh: Optional[Union[str, PatchStageMesh, Mapping[str, Any]]] = None,
        state_output: Optional[Union[str, Path]] = None,
        manifest: Optional[Union[str, Path]] = None,
        min_support: Optional[float] = None,
        support_measure: bool = False,
        model_gradient: bool = False,
        cache_receiver_state: bool = True,
        source_controls: Optional[Mapping[str, Any]] = None,
        balance: Optional[Union[str, Path]] = None,
        wri: Optional[Mapping[str, Any]] = None,
        receiver_diagonal: Optional[Mapping[str, Any]] = None,
        extension: Optional[Mapping[str, Any]] = None,
        reflectivity: Optional[Mapping[str, Any]] = None,
        reduced_normal: Optional[Mapping[str, Any]] = None,
        misfit: Any = None,
        kernel_derivative: Optional[Mapping[str, Any]] = None,
        smoothing: Optional[Union[SmoothingConfig, Mapping[str, Any]]] = None,
        weights: Optional[Sequence[float]] = None,
        control_active: Optional[Sequence[str]] = None,
        gram_derivative: Optional[str] = None,
        sensitivity_quadrature: Optional[str] = None,
        outputs: Optional[Union[Output, Iterable[Output], JobOutputs]] = None,
        preserve_task_outputs: bool = False,
        k_list: Optional[Iterable[float]] = None,
        k_weights: Optional[Iterable[float]] = None,
        k_units: Optional[str] = None,
    ) -> None:
        super().__init__(
            name,
            simulation,
            "fwi_operator",
            _normalized_frequencies(f_list),
            JobOutputs(outputs),
            k_list=None if k_list is None else list(k_list),
            k_weights=None if k_weights is None else list(k_weights),
            k_units=k_units,
            preserve_task_outputs=preserve_task_outputs,
        )
        action = str(action).strip().lower()
        if action not in FWI_ACTIONS:
            raise ValueError(
                f"fwi_operator action must be one of {', '.join(FWI_ACTIONS)}"
            )
        self.action = action
        result_dir = self._result_path
        self.active = None if active is None else _qualified_active(active)
        self.receiver_state = (
            _output_path(receiver_state, result_dir)
            if action == "receiver_linearize"
            else _input_path(receiver_state, simulation)
        )
        self.receiver_vector = (
            _output_path(receiver_vector, result_dir)
            if action == "receiver_jvp"
            else _input_path(receiver_vector, simulation)
        )
        self.channel = channel
        self.source_derivative = source_derivative
        self.field_retention = field_retention
        self.field_reuse = field_reuse
        state_is_output = action == "linearize" or (
            action == "solve" and reflectivity is not None
        )
        self.background = (
            _output_path(background, result_dir)
            if state_is_output
            else _input_path(background, simulation)
        )
        if background_layout not in (None, "rank", "shared"):
            raise ValueError(
                f"background_layout must be 'rank' or 'shared', not {background_layout!r}"
            )
        self.background_layout = background_layout
        self.state = (
            _output_path(state, result_dir)
            if state_is_output
            else _input_path(state, simulation)
        )
        self.covector = _output_path(covector, result_dir)
        self.direction = _input_path(direction, simulation)
        input_path = functools.partial(_input_path, simulation=simulation)
        output_path = functools.partial(_output_path, result_dir=result_dir)
        self.directions = None if directions is None else _paths(directions, input_path)
        self.covectors = None if covectors is None else _paths(covectors, output_path)
        self.direction_set = _input_path(direction_set, simulation)
        self.covector_set = _output_path(covector_set, result_dir)
        self.regularization: Optional[Dict[str, Any]] = None
        if regularization is not None:
            request = dict(regularization)
            request.setdefault("result", "regularization_result.json")
            request["context"] = _paths([request["context"]], input_path)[0]
            request["result"] = _paths([request["result"]], output_path)[0]
            request["inputs"] = _paths(request["inputs"], input_path)
            request["outputs"] = _paths(request["outputs"], output_path)
            self.regularization = request
        self.objective_vector = (
            _output_path(objective_vector, result_dir)
            if action == "jvp"
            else _input_path(objective_vector, simulation)
        )
        self.objective = _output_path(objective, result_dir)
        self.control_state = _input_path(control_state, simulation)
        self.pml_stage = None
        if pml_stage is not None:
            from frequensolve.mesh._stage_snapshot import PatchStageSnapshot

            if self.control_state is None:
                raise ValueError(
                    "pml_stage requires an explicit candidate control_state"
                )
            if isinstance(pml_stage, PatchStageSnapshot):
                self.pml_stage = pml_stage.verify()
            else:
                if set(pml_stage) != {"manifest", "identity"}:
                    raise ValueError("pml_stage requires manifest and identity")
                manifest_path = _input_path(pml_stage["manifest"], simulation)
                if manifest_path is None:
                    raise ValueError("pml_stage requires a manifest path")
                self.pml_stage = PatchStageSnapshot.read(
                    manifest_path,
                    identity=pml_stage["identity"],
                )
        self.stage_mesh: Literal["capture"] | PatchStageMesh | None = None
        if stage_mesh is not None:
            from frequensolve.mesh._stage_mesh import PatchStageMesh

            if self.pml_stage is None:
                raise ValueError("stage_mesh requires pml_stage")
            if len(self.f_list) != 1:
                raise ValueError("stage_mesh requires one frequency per job")
            band = json.loads(self.pml_stage.manifest.read_text())["frequencies"]
            if complex(self.f_list[0]) not in {complex(*pair) for pair in band}:
                raise ValueError(
                    "Stage mesh frequency is outside the pinned stage band"
                )
            if isinstance(stage_mesh, str):
                if stage_mesh != "capture":
                    raise ValueError("stage_mesh string must be 'capture'")
                if action != "linearize":
                    raise ValueError("Stage mesh capture requires action='linearize'")
                from frequensolve.mesh._stage_snapshot import _digest

                assert self.control_state is not None
                if _digest(self.control_state) != _digest(self.pml_stage.control_state):
                    raise ValueError(
                        "Stage mesh capture requires the canonical stage baseline"
                    )
                self.stage_mesh = "capture"
            elif isinstance(stage_mesh, PatchStageMesh):
                self.stage_mesh = stage_mesh.verify(stage=self.pml_stage)
            else:
                if (
                    set(stage_mesh) != {"mode", "manifest", "identity"}
                    or stage_mesh["mode"] != "replay"
                ):
                    raise ValueError(
                        "Stage mesh replay requires mode, manifest and identity"
                    )
                mesh_manifest_path = _input_path(stage_mesh["manifest"], simulation)
                if mesh_manifest_path is None:
                    raise ValueError("stage_mesh requires a manifest path")
                self.stage_mesh = PatchStageMesh.read(
                    mesh_manifest_path,
                    identity=stage_mesh["identity"],
                    stage=self.pml_stage,
                )
        self.state_output = _output_path(state_output, result_dir)
        self.manifest = _output_path(manifest, result_dir)
        self.min_support = _min_support(min_support)
        self.support_measure = _postprocess_bool(support_measure, "support_measure")
        self.model_gradient = _postprocess_bool(model_gradient, "model_gradient")
        self.cache_receiver_state = _postprocess_bool(
            cache_receiver_state, "cache_receiver_state"
        )
        self.source_controls = (
            None
            if source_controls is None
            else _validate_source_controls(source_controls)
        )
        self.balance = _output_path(balance, result_dir)
        self.wri = None if wri is None else _validate_wri(wri)
        if self.wri is not None and "diagonal" in self.wri:
            self.wri["diagonal"] = _output_path(self.wri["diagonal"], result_dir)
        self.receiver_diagonal = (
            None
            if receiver_diagonal is None
            else _validate_receiver_diagonal(receiver_diagonal)
        )
        if self.receiver_diagonal is not None:
            self.receiver_diagonal["output"] = _output_path(
                self.receiver_diagonal.get("output", "receiver_diagonal.h5"), result_dir
            )
            if "blocks" in self.receiver_diagonal:
                blocks = self.receiver_diagonal["blocks"]
                blocks["output"] = _output_path(
                    blocks.get("output", "receiver_blocks.h5"), result_dir
                )
                if Path(blocks["output"]).suffix != ".h5":
                    raise ValueError("receiver blocks output must have .h5 extension")
        self.extension = (
            None
            if extension is None
            else _validate_extension(extension, simulation, result_dir)
        )
        self.reflectivity = (
            None
            if reflectivity is None
            else _validate_reflectivity(reflectivity, result_dir)
        )
        self.reduced_normal = (
            None if reduced_normal is None else _validate_reduced_normal(reduced_normal)
        )
        self.misfit = misfit
        self.kernel_derivative = _map_kernel_window(
            _kernel_derivative(kernel_derivative, residuals=_KERNEL_RESIDUALS_FWI),
            lambda path: _input_path(path, simulation),
        )
        self.smoothing = control_smoothing(smoothing)
        self.weights = _frequency_weights(
            weights, self.f_list, label="control-gradient"
        )
        self.control_active = _active_controls(control_active)
        if gram_derivative is not None and gram_derivative not in {"frozen", "total"}:
            raise ValueError("gram_derivative must be 'frozen' or 'total'")
        self.gram_derivative = gram_derivative
        # Sauce's own default ("auto") samples degree-one tensor lattices at
        # their nodes for pullbacks only, which is not the transpose of the JVP;
        # operator jobs request the shared discrete rule explicitly.
        self._sensitivity_quadrature_explicit = True
        if sensitivity_quadrature is None:
            sensitivity_quadrature = "wavefield"
        if sensitivity_quadrature not in {
            "auto",
            "wavefield",
            "material_intersections",
            "tensor_points",
        }:
            raise ValueError(
                "sensitivity_quadrature must be 'auto', 'wavefield', 'material_intersections' or 'tensor_points'"
            )
        self.sensitivity_quadrature = sensitivity_quadrature
        if sensitivity_quadrature in {"material_intersections", "tensor_points"}:
            if extension is not None:
                raise ValueError(
                    f"extension jobs cannot carry {sensitivity_quadrature}"
                )
            if action not in {"linearize", "vjp", "receiver_vjp", "wri"}:
                raise ValueError(
                    f"{sensitivity_quadrature} supports pullbacks, not JVP or normal actions"
                )
            if (wri and {"diagonal", "curvature"}.intersection(wri)) or (
                action == "wri" and direction is not None
            ):
                raise ValueError(
                    f"{sensitivity_quadrature} does not support curvature or diagonal export"
                )
        self._validate()

    # -- validation -----------------------------------------------------------

    def _validate(self) -> None:
        action = self.action
        if self.directions is not None or self.covectors is not None:
            self._validate_directions()
        if self.direction_set is not None or self.covector_set is not None:
            self._validate_direction_set()
        if self.regularization is not None:
            request = self.regularization
            if action != "normal" or self.control_active is None:
                raise ValueError(
                    "job regularization requires a normal with control_active"
                )
            if (
                request.get("operation") in {"prepare", "proximal"}
                or not request["inputs"]
                or len(request["inputs"]) != len(request["outputs"])
            ):
                raise ValueError(
                    "job regularization needs a prepared operation and one output per input"
                )
        if self.background is not None:
            if (
                action not in {"linearize", "jvp", "vjp", "normal"}
                or self.extension is not None
                or self.kernel_derivative is not None
            ):
                raise ValueError(
                    "background reuse requires ordinary material linearize/JVP/VJP/normal"
                )
            if self.source_controls is not None or self.reflectivity is not None:
                raise ValueError(
                    "background reuse currently requires material-only controls"
                )
        if self.background_layout is not None and (
            action != "linearize" or self.background is None
        ):
            raise ValueError("background_layout requires a linearize background")
        if action in _RECEIVER_ACTIONS:
            self._validate_receiver()
            return
        if any(
            getattr(self, name) is not None
            for name in (
                "receiver_state",
                "receiver_vector",
                "channel",
                "source_derivative",
                "field_retention",
                "field_reuse",
            )
        ):
            raise ValueError("receiver options require a receiver action")
        has_extension = self.extension is not None
        if self.kernel_derivative is not None:
            if self.kernel_derivative.get("export_lower_orders"):
                raise ValueError(
                    "export_lower_orders is available through ControlGradientJob"
                )
            if action not in {"linearize", "jvp", "vjp", "normal", "wri"}:
                raise ValueError(
                    "kernel_derivative supports linearize, jvp, vjp, normal and centered WRI"
                )
            if action == "wri" and self.wri is not None:
                if isinstance(self.kernel_derivative.get("window"), Mapping):
                    raise ValueError(
                        "receiver-dependent windows currently support FWI, not WRI"
                    )
                if self.wri.get("formulation", "centered") != "centered":
                    raise ValueError("spectral WRI requires formulation centered")
                if self.direction is not None or {"curvature", "diagonal"}.intersection(
                    self.wri
                ):
                    raise ValueError(
                        "windowed WRI curvature and diagonals are not implemented"
                    )
            if (
                has_extension
                or self.reflectivity is not None
                or self.source_controls is not None
            ):
                raise ValueError(
                    "kernel_derivative requires fixed sources and no extension or reflectivity"
                )
            if (
                self.receiver_diagonal is not None
                and self.kernel_derivative.get("residual") != "derivative"
            ):
                raise ValueError(
                    "spectral receiver_diagonal requires a derivative residual"
                )
            if self.gram_derivative == "total" and action != "wri":
                raise ValueError("kernel_derivative requires frozen Gram derivatives")
            window = self.kernel_derivative.get("window")
            spectral_order = self.kernel_derivative.get(
                "order", len(window) - 1 if isinstance(window, list) else 1
            )
            # A windowed phase mixes its total-source planes from frozen ones at
            # any order; a waveform series loads only the first source derivative.
            kinds = set(_misfit_object_kinds(self.misfit))
            if (
                action in {"jvp", "normal"}
                and self.kernel_derivative.get("source_derivative") == "total"
                and spectral_order > 1
                and not (
                    kinds
                    and kinds
                    <= {"phase_derivative", "spectral_derivative", "wavenumber"}
                )
            ):
                raise ValueError(
                    "higher-order spectral JVP/normal actions of a waveform series require "
                    "a frozen source spectrum (a windowed phase mixes a total source at any order)"
                )
        if self.receiver_diagonal is not None:
            if action != "linearize" or has_extension or self.reflectivity is not None:
                raise ValueError("receiver_diagonal requires material linearize")
            if self.gram_derivative == "total":
                raise ValueError("receiver_diagonal requires frozen Gram derivatives")
            if (
                "blocks" in self.receiver_diagonal
                and self.kernel_derivative is not None
            ):
                raise ValueError(
                    "receiver blocks currently support waveform and phase-derivative comparisons"
                )
        for path in (
            (
                None
                if self.receiver_diagonal is None
                else self.receiver_diagonal["output"]
            ),
            None if self.wri is None else self.wri.get("diagonal"),
        ):
            if path is not None and Path(path).suffix != ".h5":
                raise ValueError("curvature diagonal output must have .h5 extension")
        if self.extension is not None:
            if self.extension.get("cache_solution") and action != "solve":
                raise ValueError("extension.cache_solution requires a solve")
            if "stack_weights" in self.extension:
                if len(self.extension["stack_weights"]) != self.n_tasks:
                    raise ValueError("Expected one stack weight per frequency")
                if action == "solve":
                    if not self.model_gradient and self.reduced_normal is None:
                        raise ValueError("Fitted extension models cannot be stacked")
                elif (
                    action not in {"linearize", "normal", "vjp"}
                    or self.extension.get("covector") is None
                ):
                    raise ValueError("Extension stacking requires a covector output")
        if has_extension and self.reflectivity is not None:
            raise ValueError("extension and reflectivity are mutually exclusive")
        if self.reduced_normal is not None and not has_extension:
            raise ValueError("reduced_normal requires a model extension")
        if self.reduced_normal is not None and action != "solve":
            raise ValueError("reduced_normal requires action = solve")
        if self.model_gradient and action != "solve":
            raise ValueError("model_gradient requires action = solve with an extension")
        if self.model_gradient and self.reduced_normal is not None:
            raise ValueError("choose model_gradient or reduced_normal, not both")
        if self.source_controls is not None and action not in _SOURCE_CONTROL_ACTIONS:
            raise ValueError(
                "source_controls support linearize, jvp, vjp and normal only"
            )
        if has_extension and action not in _STATE_ACTIONS:
            raise ValueError(
                "extension supports linearize, jvp, vjp, normal and solve only"
            )
        if (
            self.min_support is not None or self.support_measure
        ) and action not in _STATE_ACTIONS:
            raise ValueError(
                "min_support and support_measure apply to fwi_operator.controls "
                "of linearize, jvp, vjp, normal and solve only"
            )
        if has_extension and self._uses_control_sensitivities():
            raise ValueError(
                "extension jobs cannot carry control_sensitivities "
                "(smoothing, weights, control_active, gram_derivative)"
            )
        if self.reflectivity is not None and action not in _STATE_ACTIONS:
            raise ValueError(
                "reflectivity supports linearize, jvp, vjp, normal and solve only"
            )

        if (
            self.reflectivity is not None
            and self.reflectivity.get("solver") is not None
            and action != "solve"
        ):
            raise ValueError("reflectivity.solver requires action = solve")

        if action in _STATE_ACTIONS:
            if self.active is None:
                raise ValueError(
                    f"action {action!r} requires active (ordered qualified blocks)"
                )
            if self.state is None:
                raise ValueError(f"action {action!r} requires a state path")
            if self.balance is not None:
                raise ValueError("balance is only written by calibrate")
            if self.wri is not None:
                raise ValueError("wri options are only used by action = wri")
        else:
            for label in (
                "active",
                "state",
                "control_state",
                "state_output",
                "manifest",
            ):
                if getattr(self, label) is not None:
                    raise ValueError(
                        f"{label} belongs to the joint control registry and is not "
                        f"accepted by action {action!r}"
                    )
            if self.objective_vector is not None:
                raise ValueError(
                    f"objective_vector is not accepted by action {action!r}"
                )

        if action == "calibrate":
            if self.balance is None:
                raise ValueError("calibrate requires a balance output path")
            if self.direction is not None or self.covector is not None:
                raise ValueError("calibrate does not take direction or covector")
            if self._uses_control_sensitivities():
                raise ValueError("calibrate does not compute control sensitivities")
        elif action == "wri":
            if self.wri is None:
                raise ValueError("action wri requires wri options with a penalty")
            if self.wri.get("normalization_only", False) and self.smoothing is not None:
                raise ValueError("WRI normalization_only has no covector to smooth")
            if "curvature" in self.wri:
                if self.direction is None:
                    raise ValueError(
                        "wri curvature requires a direction (model_direction)"
                    )
            elif self.direction is not None:
                if self.wri.get("normalization_only", False) or "diagonal" in self.wri:
                    raise ValueError(
                        "WRI direction excludes normalization_only and diagonal output"
                    )
                self.wri["curvature"] = (
                    "metric_frozen"
                    if self.wri.get("formulation", "centered") == "centered"
                    else "joint_schur"
                )
            if "curvature" in self.wri and self.covector is None:
                raise ValueError(
                    "wri curvature requires a covector (model_covector) output"
                )
            if "diagonal" in self.wri and self.covector is None:
                raise ValueError(
                    "wri diagonal requires a covector (model_covector) output"
                )
            if self.balance is not None:
                raise ValueError("balance is only written by calibrate")
        elif action == "linearize":
            if self.direction is not None:
                raise ValueError("linearize does not take a direction")
            if self.objective_vector is not None:
                raise ValueError("linearize does not take an objective_vector")
            if has_extension and self.covector is not None:
                raise ValueError(
                    "extension linearize returns extension.covector; a physical "
                    "covector requires solve with model_gradient or reduced_normal"
                )
        elif action == "jvp":
            if self.extension is not None and self.extension.get("image") is not None:
                raise ValueError(
                    "extension.image requires linearize, vjp, normal or solve"
                )
            if self.objective_vector is None:
                raise ValueError("jvp requires an objective_vector output")
            if self.covector is not None:
                raise ValueError("jvp does not write a covector")
            if has_extension:
                if self.extension.get("direction") is None:  # type: ignore[union-attr]
                    raise ValueError("extension jvp requires extension.direction")
                if self.direction is not None:
                    raise ValueError(
                        "extension jvp takes extension.direction, not direction"
                    )
            else:
                if self.direction is None and self.direction_set is None:
                    raise ValueError("jvp requires a direction input")
                if not self.active:
                    raise ValueError("jvp requires a nonempty active subspace")
        elif action == "vjp":
            if self.objective_vector is None:
                raise ValueError("vjp requires an objective_vector input")
            if self.direction is not None:
                raise ValueError("vjp does not take a direction")
            if self.extension is not None:
                if (
                    self.extension.get("covector") is None
                    and self.extension.get("image") is None
                ):
                    raise ValueError(
                        "extension vjp requires extension.covector or extension.image"
                    )
                if self.covector is not None:
                    raise ValueError(
                        "extension vjp writes extension.covector, not covector"
                    )
            elif self.covector is None:
                raise ValueError("vjp requires a covector output")
        elif action == "normal":
            if self.objective_vector is not None:
                raise ValueError("normal does not take an objective_vector")
            if self.extension is not None:
                missing = [
                    key
                    for key in ("direction", "covector")
                    if self.extension.get(key) is None
                    and (key != "covector" or self.extension.get("image") is None)
                ]
                if missing:
                    raise ValueError(
                        f"extension normal requires extension.{' and extension.'.join(missing)}"
                    )
                if self.direction is not None or self.covector is not None:
                    raise ValueError(
                        "extension normal uses extension.direction/covector"
                    )
            else:
                if (
                    (self.direction is None or self.covector is None)
                    and self.directions is None
                    and self.direction_set is None
                ):
                    raise ValueError("normal requires direction and covector")
                if not self.active:
                    raise ValueError("normal requires a nonempty active subspace")
        elif action == "solve" and self.reflectivity is not None:
            if self.reflectivity.get("solver") is None:
                raise ValueError("reflectivity solve requires reflectivity.solver")
            if self.reflectivity["parameterization"] != "vp_ip":
                raise ValueError("RWI currently supports acoustic vp_ip reflectivity")
            if self.covector is None or not self.active:
                raise ValueError("RWI requires active controls and a covector output")
            if self.direction is not None or self.objective_vector is not None:
                raise ValueError("RWI fits observed data without an external direction")
            if (
                self.reduced_normal is not None
                or self.source_controls is not None
                or self.model_gradient
            ):
                raise ValueError(
                    "RWI requires fixed sources and has no reduced normal or model_gradient flag"
                )
        elif action == "solve":
            if not has_extension:
                raise ValueError("solve requires an extension")
            if self.extension.get("solver") is None:  # type: ignore[union-attr]
                raise ValueError("solve requires extension.solver")
            if self.extension.get("covector") is not None:  # type: ignore[union-attr]
                raise ValueError(
                    "solve writes extension.solver.solution, not extension.covector"
                )
            reduced = self.model_gradient or self.reduced_normal is not None
            if reduced:
                if self.covector is None:
                    raise ValueError(
                        "solve with model_gradient or reduced_normal requires a covector output"
                    )
                if self.objective_vector is not None:
                    raise ValueError(
                        "reduced background actions require the observed-data target"
                    )
                if not self.active:
                    raise ValueError(
                        "reduced background actions require active material blocks"
                    )
            elif self.covector is not None:
                raise ValueError(
                    "physical extension covectors require model_gradient or reduced_normal"
                )
            if (
                self.reduced_normal is not None
                and self.direction is None
                and self.direction_set is None
            ):
                raise ValueError("reduced_normal requires a physical control direction")
            if self.reduced_normal is None and (
                self.direction is not None or self.direction_set is not None
            ):
                raise ValueError("solve takes a direction only with reduced_normal")

        if (
            self.extension is not None
            and action != "solve"
            and self.extension.get("solver") is not None
        ):
            raise ValueError("extension.solver requires action = solve")

        if self.smoothing is not None:
            if self.covector is None:
                raise ValueError("smoothing requires a covector output to postprocess")
            if self.control_active is None:
                model_blocks = [
                    name for name in self.active or () if name.startswith("model.")
                ]
                if len(model_blocks) != len(self.active or ()):
                    raise ValueError(
                        "smoothing applies to model.* blocks only; pass control_active "
                        "to select the smoothed material controls"
                    )
                self.control_active = [
                    unqualified_block_name(name) for name in model_blocks
                ] or None
        if (
            self.weights is not None
            and self.smoothing is None
            and self.covector is None
        ):
            raise ValueError("weights require a smoothed covector postprocess")

    def _validate_directions(self) -> None:
        """Check one covector output per direction of a multi-direction normal."""

        if self.action != "normal" or self.extension is not None:
            raise ValueError("directions and covectors require a material normal")
        if self.direction is not None or self.covector is not None:
            raise ValueError(
                "normal takes direction/covector or directions/covectors, not both"
            )
        if (
            not self.directions
            or self.covectors is None
            or len(self.covectors) != len(self.directions)
        ):
            raise ValueError("normal needs one covector output per direction")
        if len(set(self.covectors)) != len(self.covectors):
            raise ValueError("normal covector outputs must be distinct")
        if self.source_controls is not None or self.reflectivity is not None:
            raise ValueError(
                "several normal directions require material-only ordinary, phase or spectral-kernel normals"
            )

    def _validate_direction_set(self) -> None:
        """Check a direction set's action and that it replaces the per-task vector keys.

        Material and reflectivity jvp/normal take it, and so does an extension
        reduced-normal solve (one row, with its ``covector`` output).
        """

        reduced = self.action == "solve" and self.reduced_normal is not None
        if self.action not in {"jvp", "normal", "receiver_jvp"} and not reduced:
            raise ValueError(
                "direction_set requires jvp, normal or an extension reduced-normal solve"
            )
        if self.extension is not None and not reduced:
            raise ValueError(
                "extension actions take extension.direction, not direction_set"
            )
        if any(
            value is not None
            for value in (self.direction, self.directions, self.covectors)
        ):
            raise ValueError("direction_set replaces direction and directions")
        if self.direction_set is None:
            raise ValueError("covector_set requires direction_set")
        if self.action == "normal" and (
            self.covector_set is None or self.covector is not None
        ):
            raise ValueError("a direction-set normal writes covector_set, not covector")
        if self.action != "normal" and self.covector_set is not None:
            raise ValueError("only a direction-set normal writes covector_set")

    def _validate_receiver(self) -> None:
        """Validate the raw receiver actions independently of objective states."""
        if self.active is None or self.receiver_state is None:
            raise ValueError("receiver actions require active and receiver_state")
        if any(not name.startswith("model.") for name in self.active):
            raise ValueError("receiver actions require material-only controls")
        for name in (
            "state",
            "objective_vector",
            "objective",
            "balance",
            "wri",
            "extension",
            "reflectivity",
            "reduced_normal",
            "source_controls",
            "receiver_diagonal",
            "kernel_derivative",
            "smoothing",
            "weights",
        ):
            if getattr(self, name) is not None:
                raise ValueError(f"receiver actions do not support {name}")
        if (
            self.model_gradient
            or self.gram_derivative == "total"
            or self.k_list is not None
        ):
            raise ValueError(
                "receiver actions require full-dimensional frozen-Gram modeling"
            )
        if self.action == "receiver_linearize":
            if (
                self.direction is not None
                or self.covector is not None
                or self.receiver_vector is not None
            ):
                raise ValueError("receiver_linearize only exports receiver_state")
            if self.channel not in {"base", "base_df"}:
                raise ValueError("receiver_linearize requires channel base or base_df")
            policies = (
                {"total", "frozen"} if self.channel == "base_df" else {None, "none"}
            )
            if self.source_derivative not in policies:
                raise ValueError("source_derivative must match the receiver channel")
            if (
                self.field_retention not in {None, "checkpoint", "replay"}
                or self.field_reuse is not None
            ):
                raise ValueError(
                    "receiver_linearize takes field_retention checkpoint or replay"
                )
        else:
            if any(
                value is not None
                for value in (
                    self.channel,
                    self.source_derivative,
                    self.field_retention,
                )
            ):
                raise ValueError(
                    "receiver channel and retention are defined by receiver_linearize"
                )
            if self.receiver_vector is None:
                raise ValueError("receiver JVP/VJP requires receiver_vector")
            if self.action == "receiver_jvp":
                if (
                    self.direction is None
                    or self.covector is not None
                    or self.field_reuse is not None
                ):
                    raise ValueError(
                        "receiver_jvp requires direction and no covector or field_reuse"
                    )
            elif (
                self.covector is None
                or self.direction is not None
                or self.field_reuse not in {None, "checkpoint", "replay"}
            ):
                raise ValueError(
                    "receiver_vjp requires covector and field_reuse checkpoint or replay"
                )

    def receiver_state_file(self, task: Optional[int] = None) -> Path:
        """Return a raw receiver state stem or task-suffixed manifest."""
        if self.receiver_state is None:
            raise ValueError("this job has no receiver state")
        return _task_path(self.receiver_state, task)

    def receiver_vector_file(self, task: Optional[int] = None) -> Path:
        """Return a receiver dual/tangent stem or task-suffixed manifest."""
        if self.receiver_vector is None:
            raise ValueError("this job has no receiver vector")
        return _task_path(self.receiver_vector, task)

    def _uses_control_sensitivities(self) -> bool:
        pullbacks = {"linearize", "vjp", "receiver_vjp"}
        if self.sensitivity_quadrature != "wavefield":
            # WRI gradients follow an explicitly selected approximate rule too.
            pullbacks.add("wri")
        return (
            self._sensitivity_quadrature_explicit
            and self.action in pullbacks
            and self.extension is None
        ) or any(
            value is not None
            for value in (
                self.smoothing,
                self.weights,
                self.control_active,
                self.gram_derivative,
            )
        )

    # -- output paths ---------------------------------------------------------

    def state_file(self, task: Optional[int] = None) -> Path:
        """Return the objective-state manifest stem or one task's manifest."""

        if self.state is None:
            raise ValueError("this job has no objective state path")
        return _task_path(self.state, task)

    def background_file(self, task: Optional[int] = None) -> Path:
        """Return the immutable background manifest stem or one task's manifest."""
        if self.background is None:
            raise ValueError("this job has no background checkpoint path")
        return _task_path(self.background, task)

    def covector_file(
        self,
        task: Optional[int] = None,
        *,
        raw: bool = False,
        output: Optional[int] = None,
    ) -> Path:
        """Return the covector stem, one task part, or the raw smoothing aggregate.

        ``output`` selects the covector of one entry of ``directions``.
        """

        if output is not None:
            if self.covectors is None:
                raise ValueError("this job has no per-direction covector outputs")
            return _task_path(self.covectors[output], task)
        if self.covector is None:
            raise ValueError("this job has no covector output")
        if raw:
            if task is not None:
                raise ValueError("raw aggregate covectors do not have task parts")
            return _raw_path(self.covector)
        return _task_path(self.covector, task)

    def covector_set_file(self, task: Optional[int] = None) -> Path:
        """Return the covector-set stem or one task's file of a direction-set normal."""

        if self.covector_set is None:
            raise ValueError("this job has no covector_set output")
        return _task_path(self.covector_set, task)

    def diagonal_file(self, task: Optional[int] = None) -> Path:
        """Return one task's control-basis Gauss–Newton diagonal."""
        path = (
            self.receiver_diagonal["output"]
            if self.receiver_diagonal is not None
            else (self.wri or {}).get("diagonal")
        )
        if path is None:
            raise ValueError("this job has no curvature diagonal output")
        return _task_path(path, task)

    def receiver_blocks_file(self, task: Optional[int] = None) -> Path:
        """Return one task's collocated receiver-probe curvature blocks."""
        blocks = (self.receiver_diagonal or {}).get("blocks")
        if blocks is None:
            raise ValueError("this job has no receiver-block output")
        return _task_path(blocks["output"], task)

    def wri_reduction_weights(self, weights: Any = None) -> np.ndarray:
        """Combine task-normalized WRI products using one full-survey energy."""
        import h5py

        values = self.weights if weights is None else weights
        weights = (
            np.ones(self.n_tasks) if values is None else np.asarray(values, dtype=float)
        )
        if (
            weights.shape != (self.n_tasks,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError(
                "WRI frequency weights must be finite and nonnegative, one per task"
            )
        if (
            self.action != "wri"
            or self.wri is None
            or self.wri.get("objective_normalization", "observed_energy")
            != "observed_energy"
        ):
            return weights
        denominators = []
        for task in range(1, self.n_tasks + 1):
            with h5py.File(self.report_file(task), "r") as h5:
                policy = h5["objective_normalization"].attrs["policy"][0]
                if isinstance(policy, bytes):
                    policy = policy.decode()
                if policy != "observed_energy":
                    raise ValueError(
                        "WRI task has a different objective normalization policy"
                    )
                denominators.append(float(h5["objective_normalization"][()]))
        denominator_values = np.asarray(denominators)
        total = np.dot(weights, denominator_values)
        if (
            not np.isfinite(denominator_values).all()
            or np.any(denominator_values <= 0)
            or not np.isfinite(total)
            or total <= 0
        ):
            raise ValueError(
                "WRI observed-energy denominator must be finite and positive"
            )
        return weights * denominator_values / total

    def wri_normalization_divisor(self, weights: Any = None) -> float:
        """Read the fixed full-survey divisor from an observed-only calibration job.

        Reuse the returned number as ``wri.objective_normalization`` on all
        inversion jobs with this observation selection, penalty and data scales.
        Calibration uses ``wri.normalization_only=True`` and performs no solves.
        """
        import h5py

        if self.action != "wri":
            raise ValueError("Normalization calibration requires a WRI job")
        values = self.weights if weights is None else weights
        weights = (
            np.ones(self.n_tasks) if values is None else np.asarray(values, dtype=float)
        )
        if (
            weights.shape != (self.n_tasks,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError(
                "WRI frequency weights must be finite and nonnegative, one per task"
            )
        energies = []
        for task in range(1, self.n_tasks + 1):
            with h5py.File(self.report_file(task), "r") as h5:
                energies.append(
                    float(h5["penalty"][()]) * float(h5["observed_energy"][()])
                )
        result = float(np.dot(weights, energies))
        if (
            not np.isfinite(energies).all()
            or np.any(np.asarray(energies) < 0)
            or not np.isfinite(result)
            or result <= 0
        ):
            raise ValueError("WRI observed energy must be finite and positive")
        return result

    @property
    def requires_pack(self) -> bool:
        """The extension pack step reduces covectors, even on jobs without traces."""
        return self.extension is not None and "stack_weights" in self.extension

    def extension_stack_file(self) -> Path:
        """Resolve the committed band output without consulting the per-task files."""
        from frequensolve.simulation.artifact_contract import load_operation_result

        if not self.requires_pack:
            raise ValueError("This job did not request an extension stack")
        try:
            result = load_operation_result(self._result_read_path, "pack")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Missing completed extension pack result. Use Sauce with native extension packing."
            ) from exc
        if not result.successful:
            raise ValueError("Extension pack operation did not succeed")
        role = (
            "joint_control_covector"
            if self.action == "solve"
            else "model_extension_covector"
        )
        records = [
            r
            for r in result.artifacts
            if r.id == "extension:stack"
            and r.role == role
            and r.schema == "fs-extension-stack-1"
            and r.retention == "durable"
            and r.representation == "hdf5"
        ]
        if len(records) != 1 or records[0].path.stat().st_size != records[0].bytes:
            raise ValueError("Expected a single intact packed extension covector")
        return records[0].path

    @property
    def frequency_groups(self) -> int:
        """Number of retained frequency workers participating in one shared fit."""
        weights = (
            (self.extension or self.reflectivity or {})
            .get("solver", {})
            .get("frequency_weights")
        )
        if weights is None:
            return 1
        if self.action != "solve" or len(weights) != self.n_tasks:
            raise ValueError("shared solve weights must match every frequency")
        return self.n_tasks

    def objective_value(self) -> float:
        """Read the globally normalized WRI objective over all frequency tasks."""
        import h5py

        if self.action != "wri":
            raise ValueError("Use objective reports for non-WRI operator jobs")
        values = []
        for task in range(1, self.n_tasks + 1):
            with h5py.File(self.report_file(task), "r") as h5:
                values.append(float(h5["value"][()]))
        return float(np.dot(self.wri_reduction_weights(), values))

    def objective_vector_file(self, task: Optional[int] = None) -> Path:
        """Return the objective-vector manifest stem or one task's manifest."""

        if self.objective_vector is None:
            raise ValueError("this job has no objective vector path")
        return _task_path(self.objective_vector, task)

    def report_file(self, task: Optional[int] = None) -> Path:
        """Return the ``fs-objective-report-1`` stem or one task's report.

        State actions (``linearize``, ``jvp``, ``vjp``, ``normal``, ``solve``)
        receive their report beside the objective state manifest as
        ``<state stem>_<task>_report.json``; Sauce does not read
        ``fwi_operator.objective`` for them.  ``calibrate`` and ``wri`` use the
        ``objective`` path.
        """

        if self.action in _STATE_ACTIONS and self.state is not None:
            stem = _task_path(self.state, task)
            return stem.with_name(f"{stem.stem}_report.json")
        if self.objective is None:
            raise ValueError("this job has no objective report path")
        return _task_path(self.objective, task)

    def balance_file(self, task: Optional[int] = None) -> Path:
        """Return the balance artifact stem or one task's artifact."""

        if self.balance is None:
            raise ValueError("this job has no balance output")
        return _task_path(self.balance, task)

    def _multitask_output(self, path: Path, task: Optional[int]) -> Path:
        """Return a ``controls`` export of ``task``.

        Sauce keeps the exact configured path in a single-task job and adds
        the ``_<task>`` suffix when ``f_list`` has more than one entry.
        """

        if task is None or self.n_tasks <= 1:
            return path
        return _task_path(path, task)

    def state_output_file(self, task: Optional[int] = None) -> Path:
        """Return the ``fs-control-state-1`` export (configured path or one task's)."""

        if self.state_output is None:
            raise ValueError("this job has no state_output path")
        return self._multitask_output(self.state_output, task)

    def manifest_file(self, task: Optional[int] = None) -> Path:
        """Return the ``fs-control-registry-1`` export (configured path or one task's)."""

        if self.manifest is None:
            raise ValueError("this job has no manifest path")
        return self._multitask_output(self.manifest, task)

    def task_input(self, path: Union[str, Path], task: int) -> Path:
        """Return the file Sauce reads for per-task operator input ``path``.

        With more than one frequency task, the inputs ``state`` (jvp, vjp,
        normal, solve), ``direction``, ``objective_vector`` (vjp),
        ``extension.direction`` and ``model_direction`` resolve to the
        task-suffixed sibling ``<stem>_<task><ext>`` when it exists, and to
        the exact path otherwise; a single-task job uses the exact path.
        """

        path = Path(path)
        if self.n_tasks > 1:
            candidate = _task_path(path, task)
            if candidate.is_file():
                return candidate
        return path

    def _extension_path(self, *keys: str) -> Path:
        value: Any = self.extension
        for key in keys:
            value = None if value is None else value.get(key)
        if value is None:
            raise ValueError(f"this job has no extension.{'.'.join(keys)} path")
        return Path(value)

    def reflectivity_solution_file(self, task: Optional[int] = None) -> Path:
        """Return the complete fitted control state for one RWI task."""
        if self.reflectivity is None or "solver" not in self.reflectivity:
            raise ValueError("this job has no reflectivity solver")
        return _task_path(Path(self.reflectivity["solver"]["solution"]), task)

    def reflectivity_report_file(self, task: Optional[int] = None) -> Path:
        """Return the stationarity report for one RWI task."""
        if self.reflectivity is None or "solver" not in self.reflectivity:
            raise ValueError("this job has no reflectivity solver")
        return _task_path(Path(self.reflectivity["solver"]["report"]), task)

    def extension_solution_file(self, task: Optional[int] = None) -> Path:
        """Return the solved-taps stem or file. Task one owns a cached shared fit."""

        path = self._extension_path("solver", "solution")
        if (
            task is not None
            and task > 1
            and self.extension
            and self.extension.get("cache_solution")
            and "frequency_weights" in self.extension["solver"]
        ):
            task = 1
        return _task_path(path, task)

    def extension_report_file(self, task: Optional[int] = None) -> Path:
        """Return the inner-solve report stem or one task's ``fs-extension-solve-1``."""

        return _task_path(self._extension_path("solver", "report"), task)

    def extension_covector_file(self, task: Optional[int] = None) -> Path:
        """Return the extension covector stem or one task part."""

        return _task_path(self._extension_path("covector"), task)

    def extension_manifest_file(self) -> Path:
        """Return the exact ``fs-model-extension-1`` descriptor path."""

        return self._extension_path("manifest")

    # -- postprocess ----------------------------------------------------------

    def requires_postprocess(self) -> bool:
        """Return whether covectors are smoothed, or a regularization applied, after the tasks."""

        return self.smoothing is not None or self.regularization is not None

    def postprocess_file(self, part: Optional[int] = None) -> Path:
        """Return the aggregate or one task-local covector path.

        A regularization postprocess publishes its result report; its task
        parts are the (first) covector parts it follows.
        """

        if self.regularization is not None:
            if part is None:
                return Path(self.regularization["result"])
            return self.covector_file(
                part, output=None if self.covectors is None else 0
            )
        return self.covector_file(part)

    def postprocess_fetch_files(self) -> List[Path]:
        """Return both the exact aggregate covector and the smoothed result."""

        if self.regularization is not None:
            return [
                *map(Path, self.regularization["outputs"]),
                Path(self.regularization["result"]),
            ]
        return [self.covector_file(raw=True), self.covector_file()]

    def postprocess_output_exists(self) -> bool:
        """Return whether the smoothed covector exists locally."""

        if self.regularization is not None:
            return all(path.is_file() for path in self.postprocess_fetch_files())
        return self.covector_file().is_file()

    def postprocess_part_outputs_exist(self) -> bool:
        """Return whether every task covector part exists locally."""

        return all(
            self.postprocess_file(part).is_file() for part in range(1, self.n_tasks + 1)
        )

    def is_run_current(self) -> bool:
        """Return whether the run and, when smoothed, the aggregate are current."""

        current = super().is_run_current()
        if current and self.requires_pack:
            try:
                self.extension_stack_file()
            except (OSError, ValueError):
                return False
        if current and self.requires_postprocess():
            return self.postprocess_output_exists()
        return current

    # -- serialization --------------------------------------------------------

    def _imaging_payload(
        self, ctx: Optional[ExportContext], *, project_relative: bool
    ) -> Dict[str, Any]:
        imaging: Dict[str, Any] = {}
        misfit = _misfit_to_fs(self.misfit, ctx, project_relative=project_relative)
        if misfit is not None:
            imaging["misfit"] = misfit
        return imaging

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize the ``fwi_operator`` request."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        imaging = self._imaging_payload(ctx, project_relative=project_relative)
        payload["Imaging"] = imaging
        if self.kernel_derivative is not None:
            payload["kernel_derivative"] = _map_kernel_window(
                self.kernel_derivative,
                lambda path: _job_path(path, ctx, project_relative),
            )
            payload["Image"] = copy.deepcopy(imaging)

        op: Dict[str, Any] = {"action": self.action}
        if self.background is not None:
            op["background"] = _job_path(self.background, ctx, False)
        if self.background_layout is not None:
            op["background_layout"] = self.background_layout
        if self.action in _STATE_ACTIONS | _RECEIVER_ACTIONS:
            if self.action in _STATE_ACTIONS:
                op["state"] = _job_path(self.state, ctx, False)
            controls: Dict[str, Any] = {"active": list(self.active or [])}
            if self.control_state is not None:
                controls["state"] = _job_path(self.control_state, ctx, False)
            if self.pml_stage is not None:
                controls["pml_stage"] = self.pml_stage.to_fs()
                controls["pml_stage"]["manifest"] = _job_path(
                    self.pml_stage.manifest, ctx, False
                )
            if self.stage_mesh == "capture":
                controls["stage_mesh"] = {"mode": "capture"}
            elif self.stage_mesh is not None:
                controls["stage_mesh"] = self.stage_mesh.to_fs()
                controls["stage_mesh"]["manifest"] = _job_path(
                    self.stage_mesh.manifest, ctx, False
                )
            if self.state_output is not None:
                controls["state_output"] = _job_path(self.state_output, ctx, False)
            if self.manifest is not None:
                controls["manifest"] = _job_path(self.manifest, ctx, False)
            if self.min_support is not None:
                controls["min_support"] = self.min_support
            if self.support_measure:
                controls["support_measure"] = True
            op["controls"] = controls
        if self.action in _RECEIVER_ACTIONS:
            for name in ("receiver_state", "receiver_vector"):
                if getattr(self, name) is not None:
                    op[name] = _job_path(getattr(self, name), ctx, False)
            for name in (
                "channel",
                "source_derivative",
                "field_retention",
                "field_reuse",
            ):
                if getattr(self, name) is not None:
                    op[name] = getattr(self, name)
        if self.action == "wri":
            if self.covector is not None:
                op["model_covector"] = _job_path(self.covector, ctx, False)
            if self.direction is not None:
                op["model_direction"] = _job_path(self.direction, ctx, False)
            wri = copy.deepcopy(self.wri)
            if wri is None:
                raise ValueError("WRI action requires its configuration")
            if "diagonal" in wri:
                wri["diagonal"] = _job_path(wri["diagonal"], ctx, False)
            op["wri"] = wri
        else:
            if self.direction is not None:
                op["direction"] = _job_path(self.direction, ctx, False)
            if self.covector is not None:
                op["covector"] = _job_path(self.covector, ctx, False)
            if self.directions is not None:
                op["directions"] = [_job_path(p, ctx, False) for p in self.directions]
            if self.direction_set is not None:
                op["direction_set"] = _job_path(self.direction_set, ctx, False)
            if self.covector_set is not None:
                op["covector_set"] = _job_path(self.covector_set, ctx, False)
            if self.covectors is not None:
                op["covectors"] = [_job_path(p, ctx, False) for p in self.covectors]
            if self.objective_vector is not None:
                op["objective_vector"] = _job_path(self.objective_vector, ctx, False)
        if self.objective is not None:
            op["objective"] = _job_path(self.objective, ctx, False)
        if self.balance is not None:
            op["balance"] = _job_path(self.balance, ctx, False)
        if self.receiver_diagonal is not None:
            op["receiver_diagonal"] = dict(self.receiver_diagonal)
            op["receiver_diagonal"]["output"] = _job_path(
                self.receiver_diagonal["output"], ctx, False
            )
            if "blocks" in self.receiver_diagonal:
                blocks = dict(self.receiver_diagonal["blocks"])
                blocks["output"] = _job_path(blocks["output"], ctx, False)
                op["receiver_diagonal"]["blocks"] = blocks
        if self.model_gradient:
            op["model_gradient"] = True
        if not self.cache_receiver_state:
            op["cache_receiver_state"] = False
        if self.source_controls is not None:
            op["source_controls"] = dict(self.source_controls)
        if self.extension is not None:
            op["extension"] = self._extension_to_fs(ctx)
        if self.reflectivity is not None:
            op["reflectivity"] = copy.deepcopy(self.reflectivity)
            if "solver" in op["reflectivity"]:
                for key in ("solution", "report"):
                    op["reflectivity"]["solver"][key] = _job_path(
                        self.reflectivity["solver"][key], ctx, False
                    )
        if self.reduced_normal is not None:
            op["reduced_normal"] = dict(self.reduced_normal)
        payload["fwi_operator"] = op

        if self._uses_control_sensitivities() or (
            self.action == "wri" and self.covector is not None
        ):
            sensitivities: Dict[str, Any] = {}
            if self.control_active is not None:
                sensitivities["active"] = list(self.control_active)
            if self.gram_derivative is not None:
                sensitivities["gram_derivative"] = self.gram_derivative
            if self.smoothing is not None:
                # The --smooth postprocess aggregates <gradient>_<task>.h5
                # parts; bind it to the covector task parts.
                sensitivities["gradient"] = _job_path(self.covector, ctx, False)
                sensitivities["Smoothing"] = _control_settings_fs(
                    self.smoothing.to_control_fs()
                )
            if self.weights is not None:
                sensitivities["weights"] = list(self.weights)
            if self.regularization is not None:
                request = _control_settings_fs(self.regularization)
                for key in ("context", "result"):
                    request[key] = _job_path(request[key], ctx, False)
                for key in ("inputs", "outputs"):
                    request[key] = [_job_path(p, ctx, False) for p in request[key]]
                sensitivities["Regularization"] = request
            sensitivities["quadrature"] = self.sensitivity_quadrature
            payload["control_sensitivities"] = sensitivities
        return payload

    def _extension_to_fs(self, ctx: Optional[ExportContext]) -> Dict[str, Any]:
        extension = copy.deepcopy(self.extension or {})
        for field in extension["fields"]:
            offsets = field.get("offsets")
            if offsets and offsets.get("artifact") is not None:
                offsets["artifact"] = _job_path(offsets["artifact"], ctx, False)
        for key in ("direction", "covector", "manifest"):
            if extension.get(key) is not None:
                extension[key] = _job_path(extension[key], ctx, False)
        image = extension.get("image")
        if image:
            image["path"] = _job_path(image["path"], ctx, False)
        solver = extension.get("solver")
        if solver:
            solver["solution"] = _job_path(solver["solution"], ctx, False)
            solver["report"] = _job_path(solver["report"], ctx, False)
        return extension

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        """Hash the direction, objective dual, baseline and extension inputs."""

        inputs: Dict[str, Any] = _kernel_window_fingerprint(
            self.kernel_derivative, self.project_path
        )
        if self.background is not None and self.action != "linearize":
            inputs["background"] = self._resolved_input_fingerprint(self.background)
        if self.receiver_state is not None and self.action != "receiver_linearize":
            inputs["receiver_state"] = self._resolved_input_fingerprint(
                self.receiver_state
            )
        if self.receiver_vector is not None and self.action != "receiver_jvp":
            inputs["receiver_vector"] = self._resolved_input_fingerprint(
                self.receiver_vector
            )
        if self.direction is not None:
            inputs["direction"] = self._resolved_input_fingerprint(self.direction)
        if self.directions is not None:
            inputs["directions"] = [
                self._resolved_input_fingerprint(path) for path in self.directions
            ]
        if self.direction_set is not None:
            # Every task reads the one direction-set file as is.
            inputs["direction_set"] = self._path_content_fingerprint(self.direction_set)
        if self.regularization is not None:
            inputs["regularization"] = [
                self._path_content_fingerprint(path)
                for path in (
                    self.regularization["context"],
                    *self.regularization["inputs"],
                )
            ]
        if self.objective_vector is not None and self.action != "jvp":
            inputs["objective_vector"] = self._task_input_fingerprints(
                self.objective_vector
            )
        if self.control_state is not None:
            inputs["control_state"] = self._path_content_fingerprint(self.control_state)
        if self.pml_stage is not None:
            self.pml_stage.verify()
            inputs["pml_stage"] = self.pml_stage.identity
        if self.stage_mesh == "capture":
            inputs["stage_mesh"] = "capture"
        elif self.stage_mesh is not None:
            self.stage_mesh.verify(stage=self.pml_stage)
            inputs["stage_mesh"] = self.stage_mesh.identity
        if self.extension is not None and self.extension.get("direction") is not None:
            inputs["extension_direction"] = self._resolved_input_fingerprint(
                Path(self.extension["direction"])
            )
        return inputs

    def remote_input_files(self, remote_project: Any) -> Any:
        """Stage complete immutable patch bundles with their relative layout intact.

        Inputs the base staging already uploads (a control state outside the
        project goes below the job's ``inputs/external``) keep that location.
        """
        files = super().remote_input_files(remote_project)
        if self.pml_stage is None:
            return files
        inputs = list(self.pml_stage.input_files())
        assert self.control_state is not None
        inputs.append(Path(self.control_state))
        if self.stage_mesh is not None and self.stage_mesh != "capture":
            self.stage_mesh.verify(stage=self.pml_stage)
            inputs.extend(self.stage_mesh.input_files())
        project = Path(self.project_path).resolve()
        seen = {(Path(local).resolve(), Path(remote)) for local, remote in files}
        staged = {local for local, _ in seen}
        for path in inputs:
            local = Path(path).resolve(strict=True)
            if local in staged:
                continue
            if not local.is_relative_to(project):
                raise ValueError(
                    "Remote patch inputs must be inside the job project; "
                    f"relocate the verified bundle or candidate before staging: {local}"
                )
            pair = (local, Path(remote_project) / local.relative_to(project))
            if pair not in seen:
                files.append(pair)
                seen.add(pair)
        return files

    def _resolved_input_fingerprint(self, path: Path) -> Any:
        """Hash a per-task operator input as each task resolves it.

        One file when every task reads the exact path, otherwise one hash per
        task of the file :meth:`task_input` resolves.
        """

        resolved = [self.task_input(path, task) for task in range(1, self.n_tasks + 1)]
        if all(item == Path(path) for item in resolved):
            return self._path_content_fingerprint(path)
        return {
            str(task): self._path_content_fingerprint(item)
            for task, item in enumerate(resolved, start=1)
        }

    def _task_input_fingerprints(self, stem: Path) -> Dict[str, Any]:
        """Hash per-task manifests, falling back to one shared file."""

        if stem.exists() and not any(
            _task_path(stem, task).exists() for task in range(1, self.n_tasks + 1)
        ):
            return {"shared": self._path_content_fingerprint(stem)}
        return {
            str(task): self._path_content_fingerprint(_task_path(stem, task))
            for task in range(1, self.n_tasks + 1)
        }

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "FWIOperatorJob":
        """Deserialize an ``fwi_operator`` job."""

        simulation, resolve = cls._load_context(data, base_path, project_path)
        op = data["fwi_operator"]
        action = str(op["action"])
        controls = op.get("controls") or {}
        pml_stage = copy.deepcopy(controls.get("pml_stage"))
        if pml_stage is not None:
            pml_stage["manifest"] = resolve(pml_stage["manifest"])
        stage_mesh = copy.deepcopy(controls.get("stage_mesh"))
        if stage_mesh is not None:
            if stage_mesh.get("mode") == "capture":
                stage_mesh = "capture"
            else:
                stage_mesh["manifest"] = resolve(stage_mesh["manifest"])
        imaging = data.get("Imaging") or data.get("Image") or {}
        sensitivities = data.get("control_sensitivities") or {}
        extension = copy.deepcopy(op.get("extension"))
        if extension is not None:
            for key in ("direction", "covector", "manifest"):
                if extension.get(key) is not None:
                    extension[key] = resolve(extension[key])
            solver = extension.get("solver")
            if solver:
                solver["solution"] = resolve(solver["solution"])
                solver["report"] = resolve(solver["report"])
            for field in extension.get("fields", ()):
                offsets = field.get("offsets")
                if offsets and offsets.get("artifact") is not None:
                    offsets["artifact"] = resolve(offsets["artifact"])
        reflectivity = copy.deepcopy(op.get("reflectivity"))
        if reflectivity is not None and "solver" in reflectivity:
            for key in ("solution", "report"):
                reflectivity["solver"][key] = resolve(reflectivity["solver"][key])
        job = cls(
            data["name"],
            simulation,
            cls._decode_frequencies(data["f_list"]),
            action=action,
            receiver_state=resolve(op.get("receiver_state")),
            receiver_vector=resolve(op.get("receiver_vector")),
            channel=op.get("channel"),
            source_derivative=op.get("source_derivative"),
            field_retention=op.get("field_retention"),
            field_reuse=op.get("field_reuse"),
            background=(
                op.get("background")
                if op.get("action") == "linearize"
                else resolve(op.get("background"))
            ),
            background_layout=op.get("background_layout"),
            active=controls.get("active") if "controls" in op else None,
            state=resolve(op.get("state")),
            covector=resolve(
                op.get("model_covector") if action == "wri" else op.get("covector")
            ),
            direction=resolve(
                op.get("model_direction") if action == "wri" else op.get("direction")
            ),
            directions=(
                None
                if op.get("directions") is None
                else _paths(op["directions"], resolve)
            ),
            covectors=(
                None
                if op.get("covectors") is None
                else _paths(op["covectors"], resolve)
            ),
            direction_set=resolve(op.get("direction_set")),
            covector_set=resolve(op.get("covector_set")),
            regularization=(
                _resolve_regularization(sensitivities["Regularization"], resolve)
                if action == "normal" and "Regularization" in sensitivities
                else None
            ),
            objective_vector=resolve(op.get("objective_vector")),
            objective=resolve(op.get("objective")),
            control_state=resolve(controls.get("state")),
            pml_stage=pml_stage,
            stage_mesh=stage_mesh,
            state_output=resolve(controls.get("state_output")),
            manifest=resolve(controls.get("manifest")),
            min_support=controls.get("min_support"),
            support_measure=bool(controls.get("support_measure", False)),
            model_gradient=bool(op.get("model_gradient", False)),
            cache_receiver_state=bool(op.get("cache_receiver_state", True)),
            source_controls=op.get("source_controls"),
            balance=resolve(op.get("balance")),
            wri=op.get("wri"),
            receiver_diagonal=op.get("receiver_diagonal"),
            extension=extension,
            reflectivity=reflectivity,
            reduced_normal=op.get("reduced_normal"),
            misfit=imaging.get("misfit"),
            kernel_derivative=_map_kernel_window(
                data.get("kernel_derivative"), resolve
            ),
            smoothing=sensitivities.get("Smoothing"),
            weights=sensitivities.get("weights"),
            control_active=sensitivities.get("active"),
            gram_derivative=sensitivities.get("gram_derivative"),
            sensitivity_quadrature=sensitivities.get("quadrature"),
            outputs=JobOutputs.from_fs(data.get("Outputs")),
            k_list=data.get("k_list"),
            k_weights=data.get("k_weights"),
            k_units=data.get("k_units"),
        )
        if "quadrature" not in sensitivities and job._uses_control_sensitivities():
            # A pullback saved without a rule ran Sauce's default; keep it implicit.
            job.sensitivity_quadrature = "auto"
            job._sensitivity_quadrature_explicit = False
        cls._finish_load(job, data)
        return job


# ---------------------------------------------------------------------------
# ControlGradientJob
# ---------------------------------------------------------------------------


@register_class
class ControlGradientJob(_ImagingJobBase):
    """Native control sensitivities: ``rtm`` VJP, ``born`` JVP or spectral ``lsrtm_gradient``.

    Args:
        name: Job name.
        simulation: Simulation owning the parameterized material controls.
        f_list: One frequency per task.
        kind: ``"rtm"``, ``"born"`` or ``"lsrtm_gradient"``.
        observed: Observed data path (all receiver groups) or
            ``group -> path`` mapping. Required for ``rtm`` and
            ``lsrtm_gradient``.
        tomography: Internal paired wavefield image request from ImageDomainProblem.
            The optional background manifest is an output during migration and
            an input when weights supplies the stacked image dual.
        gradient: Aggregate control-gradient output (``rtm``,
            ``lsrtm_gradient``).
        direction: Native control direction input (``born``,
            ``lsrtm_gradient``).
        objective_file: Scalar objective output
            (``control_sensitivities.objective``; ``rtm`` and
            ``lsrtm_gradient``, where it is the linearized objective).
        sensitivity_quadrature: Defaults to ``"auto"``: ``rtm`` images sample
            tensor-hat controls at their nodes without cell-volume weights
            (including receiver-probe diagonals); other kinds keep native
            quadrature. Explicit ``"wavefield"`` keeps exact coefficient
            derivatives for ``rtm``; explicit ``"material_intersections"``
            selects approximate RTM pullbacks with wavefield-only
            assembly. Intersected assembly uses its own coefficient
            rule for both ``"auto"`` and ``"wavefield"``.
        gram_derivative: ``"frozen"`` or ``"total"`` DPG Gram dependence.
        current: Optional control-coefficient override file.
        active: Optional ordered unqualified control subspace.
        source_taper: Optional radial source-proximity taper
            ``{"d0", "d1", "units"}``.
        spatial_window: Optional axis-aligned sensitivity window
            ``{"axis", "minimum", "maximum", "taper", "units"}``. Lengths of
            both are quantities or numbers in ``units``, else in the
            simulation's default length (``m`` unless ``Project(units=...)``
            says otherwise).
        misfit: ``Imaging.misfit`` mapping or object with ``to_fs``; receiver
            groups are completed from ``observed``.
        weights: Optional per-frequency postprocess weights.
        smoothing: Optional :class:`SmoothingConfig` Riesz map.
        raw_gradient: Optional exact aggregate output before smoothing.
        kernel_derivative: Optional spectral kernel derivative. ``rtm`` takes
            ``derivative``, ``window`` or ``jet`` residuals;
            ``export_lower_orders=True`` with a derivative residual also exports
            every lower-order objective and gradient from the shared forward jet.
            ``born`` (Born traces of every nonzero series order) and
            ``lsrtm_gradient`` (required there: the exact gradient of the
            linearized series objective) take ``derivative`` or ``window``.
        receiver_diagonal: Shared receiver probes for spectral derivatives.
            Defaults to min(16, encoded source count); ``probes`` and ``seed``
            are configurable. Each exported order gets a matching GN diagonal.
        outputs: Optional output requests.
    """

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        f_list: Union[Sequence[Union[float, complex]], np.ndarray],
        *,
        kind: str,
        tomography: Optional[Mapping[str, Any]] = None,
        observed: Optional[Union[str, Path, Mapping[str, Union[str, Path]]]] = None,
        gradient: Optional[Union[str, Path]] = None,
        direction: Optional[Union[str, Path]] = None,
        objective_file: Optional[Union[str, Path]] = None,
        gram_derivative: str = "frozen",
        sensitivity_quadrature: Optional[str] = None,
        current: Optional[Union[str, Path]] = None,
        active: Optional[Sequence[str]] = None,
        source_taper: Optional[Mapping[str, Any]] = None,
        spatial_window: Optional[Mapping[str, Any]] = None,
        misfit: Any = None,
        weights: Optional[Sequence[float]] = None,
        smoothing: Optional[Union[SmoothingConfig, Mapping[str, Any]]] = None,
        raw_gradient: Optional[Union[str, Path]] = None,
        kernel_derivative: Optional[Mapping[str, Any]] = None,
        receiver_diagonal: Optional[Mapping[str, Any]] = None,
        outputs: Optional[Union[Output, Iterable[Output], JobOutputs]] = None,
        preserve_task_outputs: bool = False,
        k_list: Optional[Iterable[float]] = None,
        k_weights: Optional[Iterable[float]] = None,
        k_units: Optional[str] = None,
    ) -> None:
        kind = str(kind).strip().lower()
        if kind not in _CONTROL_KINDS:
            raise ValueError(f"kind must be one of {', '.join(_CONTROL_KINDS)}")
        super().__init__(
            name,
            simulation,
            kind,
            _normalized_frequencies(f_list),
            JobOutputs(outputs),
            k_list=None if k_list is None else list(k_list),
            k_weights=None if k_weights is None else list(k_weights),
            k_units=k_units,
            preserve_task_outputs=preserve_task_outputs,
        )
        self.kind = kind
        self.tomography = (
            None if tomography is None else copy.deepcopy(dict(tomography))
        )
        if tomography is not None and (
            kind != "rtm" or observed or kernel_derivative or objective_file is not None
        ):
            raise ValueError("Tomography requires a paired pressure RTM request")
        result_dir = self._result_path
        self.background = None
        self.background_layout = None
        if self.tomography is not None:
            background = self.tomography.pop("background", None)
            self.background_layout = self.tomography.pop("background_layout", None)
            self.background = (
                _output_path(background, result_dir)
                if self.requires_pack
                else _input_path(background, simulation)
            )
            if self.background_layout is not None and (
                not self.requires_pack
                or self.background is None
                or self.background_layout not in ("rank", "shared")
            ):
                raise ValueError(
                    "background_layout requires a tomography capture and 'rank' or 'shared'"
                )
        self.observed = _observed_groups(observed, simulation)
        self.gradient = _output_path(gradient, result_dir)
        self.direction = _input_path(direction, simulation)
        self._objective_file = _output_path(objective_file, result_dir)
        if gram_derivative not in {"frozen", "total"}:
            raise ValueError("gram_derivative must be 'frozen' or 'total'")
        self.gram_derivative = gram_derivative
        if sensitivity_quadrature is None:
            sensitivity_quadrature = "auto"
        if sensitivity_quadrature not in {
            "auto",
            "wavefield",
            "material_intersections",
            "tensor_points",
        }:
            raise ValueError(
                "sensitivity_quadrature must be 'auto', 'wavefield', 'material_intersections' or 'tensor_points'"
            )
        self.sensitivity_quadrature = sensitivity_quadrature
        if sensitivity_quadrature in {"material_intersections", "tensor_points"}:
            if kind != "rtm":
                raise ValueError(f"{sensitivity_quadrature} requires an RTM pullback")
        self.current = _input_path(current, simulation)
        self.active = _active_controls(active)
        self.source_taper = _source_taper(source_taper)
        self.spatial_window = _spatial_window(spatial_window)
        # Bare lengths are written in the simulation's default length.
        self._assumed_units = _assumed_inputs(
            *_bare_window_lengths("source_taper", self.source_taper),
            *_bare_window_lengths("spatial_window", self.spatial_window),
        )
        self.misfit = misfit
        self.weights = _frequency_weights(
            weights, self.f_list, label="control-gradient"
        )
        self.smoothing = control_smoothing(smoothing)
        self.raw_gradient = _output_path(raw_gradient, result_dir)
        self.kernel_derivative = _map_kernel_window(
            _kernel_derivative(
                kernel_derivative,
                # One Born trace set and one LSRTM residual represent one summed
                # trace; per-order jet objectives are an RTM gradient only.
                residuals=(
                    _KERNEL_RESIDUALS_CONTROL
                    if kind == "rtm"
                    else _KERNEL_RESIDUALS_FWI
                ),
            ),
            lambda path: _input_path(path, simulation),
        )
        self.receiver_diagonal = (
            None
            if receiver_diagonal is None
            else _validate_receiver_diagonal(receiver_diagonal)
        )
        if self.receiver_diagonal is not None:
            self.receiver_diagonal["output"] = _output_path(
                self.receiver_diagonal.get("output", "receiver_diagonal.h5"), result_dir
            )
            if Path(self.receiver_diagonal["output"]).suffix != ".h5":
                raise ValueError("curvature diagonal output must have .h5 extension")
            if "blocks" in self.receiver_diagonal:
                raise ValueError(
                    "receiver blocks require an FWIOperatorJob material linearize"
                )
        self._validate()

    def _validate(self) -> None:
        kind = self.kind
        if self.receiver_diagonal is not None:
            if (
                kind != "rtm"
                or not self.kernel_derivative
                or self.kernel_derivative.get("residual") != "derivative"
            ):
                raise ValueError(
                    "receiver_diagonal requires a spectral derivative RTM objective"
                )
            if (
                self.gram_derivative != "frozen"
                or self.source_taper is not None
                or self.spatial_window is not None
            ):
                raise ValueError(
                    "receiver_diagonal requires frozen Gram and unwindowed sensitivities"
                )
        if kind != "rtm" and self.kernel_derivative is not None:
            self._validate_spectral_born()
        if kind == "born":
            if self.direction is None:
                raise ValueError("born control sensitivities require a direction")
            forbidden = {
                "observed": self.observed,
                "gradient": self.gradient,
                "objective_file": self._objective_file,
                "weights": self.weights,
                "smoothing": self.smoothing,
                "raw_gradient": self.raw_gradient,
            }
            present = [key for key, value in forbidden.items() if value is not None]
            if present:
                raise ValueError(
                    f"born control sensitivities do not take {', '.join(present)}"
                )
        elif kind == "lsrtm_gradient":
            if self.kernel_derivative is None:
                raise ValueError(
                    "lsrtm_gradient control sensitivities require kernel_derivative; "
                    "use FWIOperatorJob linearize and normal for an ordinary waveform"
                )
            if self.direction is None:
                raise ValueError(
                    "lsrtm_gradient control sensitivities require a direction"
                )
            if not self.observed:
                raise ValueError(
                    "lsrtm_gradient control sensitivities require observed data"
                )
            if self.gradient is None:
                raise ValueError(
                    "lsrtm_gradient control sensitivities require a gradient output"
                )
        else:
            if self.direction is not None:
                raise ValueError(
                    f"{kind} control sensitivities do not take a direction"
                )
            if not self.observed and self.tomography is None:
                raise ValueError(f"{kind} control sensitivities require observed data")
            if self.gradient is None:
                raise ValueError(
                    f"{kind} control sensitivities require a gradient output"
                )
        if self.gram_derivative == "total":
            if self.source_taper is not None or self.spatial_window is not None:
                raise ValueError(
                    "total Gram derivatives do not support source_taper or spatial_window"
                )
            if {"phase_derivative", "spectral_derivative", "wavenumber"}.intersection(
                _misfit_comparison_kinds(
                    _misfit_to_fs(self.misfit, None, project_relative=False)
                )
            ):
                raise ValueError(
                    "total Gram derivatives do not support phase_derivative, spectral_derivative "
                    "or wavenumber comparisons"
                )

    def _validate_spectral_born(self) -> None:
        """Accept what the native spectral Born / LSRTM hierarchy supports."""
        kernel = self.kernel_derivative or {}
        if kernel.get("export_lower_orders"):
            raise ValueError("export_lower_orders requires an rtm control gradient")
        if self.gram_derivative != "frozen":
            raise ValueError(f"spectral {self.kind} requires frozen Gram derivatives")
        order = kernel.get("order", len(kernel.get("window") or [0, 0]) - 1)
        if kernel.get("source_derivative") == "total" and order > 1:
            raise ValueError(
                "total-source spectral Born jets currently support order one"
            )
        if {"phase_derivative", "spectral_derivative", "wavenumber"}.intersection(
            _misfit_comparison_kinds(
                _misfit_to_fs(self.misfit, None, project_relative=False)
            )
        ):
            raise ValueError(f"spectral {self.kind} requires waveform comparisons")

    def _spectral_planes(self) -> List[int]:
        """Return the trace orders the spectral Born series weights."""
        kernel = self.kernel_derivative or {}
        if kernel.get("residual") == "window" and isinstance(
            kernel.get("window"), list
        ):
            return [k for k, w in enumerate(kernel["window"]) if w != 0.0]
        order = kernel.get("order", 1)
        if kernel.get("residual") == "window":
            return list(range(order + 1))
        return [order]

    # -- output paths ---------------------------------------------------------

    def diagonal_file(
        self, task: Optional[int] = None, *, derivative_order: Optional[int] = None
    ) -> Path:
        """Return a task-local or frequency-aggregated spectral GN diagonal."""
        if self.receiver_diagonal is None:
            raise ValueError("this job does not request a receiver diagonal")
        return _task_path(
            self._derivative_path(self.receiver_diagonal["output"], derivative_order),
            task,
        )

    def gradient_file(
        self,
        task: Optional[int] = None,
        *,
        raw: bool = False,
        derivative_order: Optional[int] = None,
    ) -> Path:
        """Return the final, raw aggregate, or task-local gradient path."""

        if self.gradient is None:
            raise ValueError("born control sensitivities do not write a gradient")
        gradient = self._derivative_path(self.gradient, derivative_order)
        if raw:
            if task is not None:
                raise ValueError("raw aggregate gradients do not have task parts")
            return (
                self._derivative_path(self.raw_gradient, derivative_order)
                if self.raw_gradient is not None
                else _raw_path(gradient)
            )
        return _task_path(gradient, task)

    def objective_file(
        self, task: Optional[int] = None, *, derivative_order: Optional[int] = None
    ) -> Optional[Path]:
        """Return the aggregate or one task-local scalar-objective path."""

        if self._objective_file is None:
            return None
        return _task_path(
            self._derivative_path(self._objective_file, derivative_order), task
        )

    @property
    def derivative_orders(self) -> tuple[int, ...]:
        """Return independently exported spectral objective orders."""

        if (
            self.kernel_derivative is None
            or self.kernel_derivative.get("residual") != "derivative"
        ):
            return ()
        order = self.kernel_derivative.get("order", 1)
        if self.kernel_derivative.get("export_lower_orders"):
            return tuple(range(order + 1))
        return (order,)

    def _derivative_path(self, path: Path, order: Optional[int]) -> Path:
        """Select a separately exported order, leaving the primary output unchanged."""

        if order is None:
            return path
        if (
            isinstance(order, bool)
            or not isinstance(order, (int, np.integer))
            or order not in self.derivative_orders
        ):
            raise ValueError("derivative_order is not exported by this job")
        if order == self.derivative_orders[-1]:
            return path
        return path.with_name(f"{path.stem}_d{order}.h5")

    @property
    def objective_value(self) -> float:
        """Read the aggregated scalar objective written by Sauce."""

        import h5py

        path = self.objective_file()
        if path is None:
            raise ValueError("this job does not request a scalar objective")
        with h5py.File(path, "r") as h5:
            return float(h5["value"][()])

    @property
    def trace_outputs(self) -> TraceOutputSpec:
        """Describe receiver traces; Born jobs write incremental groups only."""

        baseline = super().trace_outputs
        if self.kind != "rtm" and self.kernel_derivative is not None:
            # Spectral Born planes are stored per order beside the base series.
            axis = "s" if self.kernel_derivative.get("axis") == "laplace" else "f"

            def suffix(k: int) -> str:
                return "" if k == 0 else f"_d{'' if k == 1 else k}{axis}"

            planes = self._spectral_planes()
            orders = [("_inc", k) for k in planes]
            if self.kind == "lsrtm_gradient":
                orders = [("", k) for k in sorted({0, *planes})] + orders
            return replace(
                baseline,
                groups=[
                    f"{group}{kind}{suffix(k)}"
                    for kind, k in orders
                    for group in baseline.groups
                ],
                components=[
                    f"{component.partition(':')[0]}{kind}{suffix(k)}:{component.partition(':')[2]}"
                    for kind, k in orders
                    for component in baseline.components
                ],
            )
        if self.kind == "born":
            return _incremental_trace_outputs(baseline, keep_baseline=False)
        if self.kernel_derivative and self.kernel_derivative.get("export_lower_orders"):
            axis = "s" if self.kernel_derivative.get("axis") == "laplace" else "f"
            suffixes = [
                "" if k == 0 else f"_d{'' if k == 1 else k}{axis}"
                for k in self.derivative_orders
            ]
            return replace(
                baseline,
                groups=[
                    f"{group}{suffix}"
                    for group in baseline.groups
                    for suffix in suffixes
                ],
                components=[
                    f"{component.partition(':')[0]}{suffix}:{component.partition(':')[2]}"
                    for component in baseline.components
                    for suffix in suffixes
                ],
            )
        return baseline

    # -- postprocess ----------------------------------------------------------

    def requires_postprocess(self) -> bool:
        """Return whether gradients are aggregated after the frequency tasks."""

        return self.kind != "born" and not self.requires_pack

    def background_file(self, task: Optional[int] = None) -> Path:
        """Return the paired field manifest stem or one task's manifest."""
        if self.background is None:
            raise ValueError("this job has no background checkpoint path")
        return _task_path(self.background, task)

    @property
    def requires_pack(self) -> bool:
        """Stack signed pressure partials before evaluating the objective."""
        return self.tomography is not None and "weights" not in self.tomography

    def postprocess_file(self, part: Optional[int] = None) -> Path:
        """Return the aggregate or task-local control-gradient path."""

        return self.gradient_file(part)

    def postprocess_fetch_files(self) -> List[Path]:
        """Return the raw aggregate, final gradient and any objective."""

        files = []
        for order in self.derivative_orders or (None,):
            files.extend(
                [
                    self.gradient_file(raw=True, derivative_order=order),
                    self.gradient_file(derivative_order=order),
                ]
            )
            if self.receiver_diagonal is not None:
                files.append(self.diagonal_file(derivative_order=order))
            objective = self.objective_file(derivative_order=order)
            if objective is not None:
                files.append(objective)
        return files

    def postprocess_output_exists(self) -> bool:
        """Return whether the final gradient (and objective) exist locally."""

        for order in self.derivative_orders or (None,):
            if not self.gradient_file(derivative_order=order).is_file():
                return False
            if (
                self.receiver_diagonal is not None
                and not self.diagonal_file(derivative_order=order).is_file()
            ):
                return False
            objective = self.objective_file(derivative_order=order)
            if objective is not None and not objective.is_file():
                return False
        return True

    def postprocess_part_outputs_exist(self) -> bool:
        """Return whether every gradient (and objective) shard exists locally."""

        for part in range(1, self.n_tasks + 1):
            for order in self.derivative_orders or (None,):
                if not self.gradient_file(part, derivative_order=order).is_file():
                    return False
                if (
                    self.receiver_diagonal is not None
                    and not self.diagonal_file(part, derivative_order=order).is_file()
                ):
                    return False
                objective = self.objective_file(part, derivative_order=order)
                if objective is not None and not objective.is_file():
                    return False
        return True

    def is_run_current(self) -> bool:
        """Return whether the run and the aggregated products are current."""

        current = super().is_run_current()
        if current and self.requires_postprocess():
            return self.postprocess_output_exists()
        return current

    # -- serialization --------------------------------------------------------

    def _misfit_payload(
        self, ctx: Optional[ExportContext], *, project_relative: bool
    ) -> Dict[str, Any]:
        misfit = _misfit_to_fs(self.misfit, ctx, project_relative=project_relative)
        if misfit is None:
            misfit = copy.deepcopy(_DEFAULT_MISFIT)
        if "objective_terms" not in misfit and "objective" not in misfit:
            misfit["objective"] = {"kind": "l2"}
        if "preprocess" not in misfit:
            # A native control VJP is the linear transpose used by matrix-free
            # products; it must not inherit image defaults such as
            # illumination normalization.
            misfit["preprocess"] = {"include_defaults": False, "hooks": []}
        groups = list(misfit.get("receiver_groups") or [])
        by_name = {str(group.get("name")): dict(group) for group in groups}
        ordered = []
        for name, path in (self.observed or {}).items():
            group = by_name.pop(name, {"name": name})
            if group.get("observed") is None:
                group["observed"] = _job_path(path, ctx, project_relative)
            ordered.append(group)
        ordered.extend(by_name.values())
        misfit["receiver_groups"] = ordered
        return misfit

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize the control-sensitivity request."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        sensitivities: Dict[str, Any] = {}
        if self.kind in ("born", "lsrtm_gradient"):
            sensitivities["direction"] = _job_path(self.direction, ctx, False)
        if self.kind != "born":
            sensitivities["gradient"] = _job_path(self.gradient, ctx, False)
        if self.gram_derivative != "frozen":
            sensitivities["gram_derivative"] = self.gram_derivative
        if self.kind != "born" and self._objective_file is not None:
            sensitivities["objective"] = _job_path(self._objective_file, ctx, False)
        if self.active is not None:
            sensitivities["active"] = list(self.active)
        if self.source_taper is not None:
            sensitivities["source_taper"] = _with_window_units(self.source_taper)
        if self.spatial_window is not None:
            sensitivities["spatial_window"] = _with_window_units(self.spatial_window)
        if self.current is not None:
            sensitivities["current"] = _job_path(self.current, ctx, False)
        if self.weights is not None:
            sensitivities["weights"] = list(self.weights)
        if self.smoothing is not None:
            sensitivities["Smoothing"] = _control_settings_fs(
                self.smoothing.to_control_fs()
            )
        if self.raw_gradient is not None:
            sensitivities["raw_gradient"] = _job_path(self.raw_gradient, ctx, False)
        if self.receiver_diagonal is not None:
            sensitivities["receiver_diagonal"] = dict(self.receiver_diagonal)
            sensitivities["receiver_diagonal"]["output"] = _job_path(
                self.receiver_diagonal["output"], ctx, False
            )
        sensitivities["quadrature"] = self.sensitivity_quadrature
        payload["control_sensitivities"] = sensitivities
        if self.kind != "born":
            imaging = {
                "schema": "fs-imaging-1",
                "name": self.name,
                "misfit": self._misfit_payload(ctx, project_relative=project_relative),
            }
            if self.tomography is not None:
                spec = copy.deepcopy(self.tomography)
                if "weights" in spec:
                    spec["weights"] = _job_path(Path(spec["weights"]), ctx, False)
                if self.background is not None:
                    spec["background"] = _job_path(self.background, ctx, False)
                    if self.background_layout is not None:
                        spec["background_layout"] = self.background_layout
                imaging["tomography"] = spec
            payload["Imaging"] = imaging
            if self.kernel_derivative is not None:
                payload["kernel_derivative"] = _map_kernel_window(
                    self.kernel_derivative,
                    lambda path: _job_path(path, ctx, project_relative),
                )
                payload["Image"] = copy.deepcopy(imaging)
        elif self.kernel_derivative is not None:
            # Material-control Born planes need no comparison block.
            payload["kernel_derivative"] = _map_kernel_window(
                self.kernel_derivative,
                lambda path: _job_path(path, ctx, project_relative),
            )
        return payload

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        """Hash the observed data, direction and current-control inputs."""

        inputs: Dict[str, Any] = _kernel_window_fingerprint(
            self.kernel_derivative, self.project_path
        )
        if self.observed:
            inputs["observed"] = {
                name: self._path_content_fingerprint(path)
                for name, path in sorted(self.observed.items())
                if path is not None
            }
        if self.direction is not None:
            inputs["direction"] = self._path_content_fingerprint(self.direction)
        if self.current is not None:
            inputs["current"] = self._path_content_fingerprint(self.current)
        if self.tomography is not None and "weights" in self.tomography:
            inputs["image_dual"] = self._path_content_fingerprint(
                Path(self.tomography["weights"])
            )
        return inputs

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "ControlGradientJob":
        """Deserialize a control-sensitivity job."""

        simulation, resolve = cls._load_context(data, base_path, project_path)
        kind = str(data["workflow"]).lower()
        sensitivities = data.get("control_sensitivities") or {}
        imaging = data.get("Imaging") or data.get("Image") or {}
        tomography = copy.deepcopy(imaging.get("tomography"))
        if tomography is not None and "weights" in tomography:
            tomography["weights"] = str(resolve(tomography["weights"]))
            if "background" in tomography:
                tomography["background"] = resolve(tomography["background"])
        misfit = copy.deepcopy(imaging.get("misfit"))
        observed = None
        if misfit and misfit.get("receiver_groups"):
            observed = {
                str(group["name"]): path
                for group in misfit["receiver_groups"]
                if (path := resolve(group.get("observed"))) is not None
            }
            for group in misfit["receiver_groups"]:
                group.pop("observed", None)
        job = cls(
            data["name"],
            simulation,
            cls._decode_frequencies(data["f_list"]),
            kind=kind,
            tomography=tomography,
            observed=observed or None,
            gradient=resolve(sensitivities.get("gradient")),
            direction=resolve(sensitivities.get("direction")),
            objective_file=resolve(sensitivities.get("objective")),
            gram_derivative=sensitivities.get("gram_derivative", "frozen"),
            sensitivity_quadrature=sensitivities.get("quadrature"),
            current=resolve(sensitivities.get("current")),
            active=sensitivities.get("active"),
            source_taper=sensitivities.get("source_taper"),
            spatial_window=sensitivities.get("spatial_window"),
            misfit=misfit,
            weights=sensitivities.get("weights"),
            smoothing=sensitivities.get("Smoothing"),
            raw_gradient=resolve(sensitivities.get("raw_gradient")),
            kernel_derivative=_map_kernel_window(
                data.get("kernel_derivative"), resolve
            ),
            receiver_diagonal=(
                {
                    **sensitivities["receiver_diagonal"],
                    "output": resolve(
                        sensitivities["receiver_diagonal"].get(
                            "output", "receiver_diagonal.h5"
                        )
                    ),
                }
                if "receiver_diagonal" in sensitivities
                else None
            ),
            outputs=JobOutputs.from_fs(data.get("Outputs")),
            k_list=data.get("k_list"),
            k_weights=data.get("k_weights"),
            k_units=data.get("k_units"),
        )
        cls._finish_load(job, data)
        return job


# ---------------------------------------------------------------------------
# ImageKernelJob
# ---------------------------------------------------------------------------


_ELASTIC_PAIRS = ("pp", "ps", "sp", "ss")
# Keep the original negative density-weighted native "velocity" product
# distinct from the unweighted dot product used by the velocity IC.
_PAIR_METRICS = {
    "energy": "energy",
    "velocity": "dot",
    "kinetic": "velocity",
    "strain_energy": "strain_energy",
}


def _image_condition(condition: str) -> str:
    """Use the same canonical name in ordinary jobs, packed jobs and cache keys."""
    key = condition.lower()
    if key in _ELASTIC_PAIRS:
        return f"mode:{key}:energy:complement"
    family, _, pair = key.partition(":")
    if family in _PAIR_METRICS and pair in _ELASTIC_PAIRS:
        return f"mode:{pair}:{_PAIR_METRICS[family]}:complement"
    if not key.startswith("mode:"):
        return condition
    fields = key.split(":")
    if len(fields) != 4 or fields[1] not in _ELASTIC_PAIRS:
        raise ValueError("Expected mode:<pp|ps|sp|ss>:<metric>:<separation>")
    _, pair, metric, separation = fields
    if separation not in ("complement", "solenoidal"):
        raise ValueError("Choose complement or solenoidal separation")
    if metric in ("potential", "scalar"):
        if (pair, separation) not in (("pp", "complement"), ("ss", "solenoidal")):
            raise ValueError("Potentials require complementary PP or solenoidal SS")
    elif metric == "stress":
        if (pair, separation) != ("pp", "complement"):
            raise ValueError("The native stress scalar requires complementary PP")
    elif metric in {"fwi_vp", "fwi_vs"}:
        if separation != "complement":
            raise ValueError(
                "Waveform sensitivities require complementary P/S separation"
            )
    elif metric not in _PAIR_METRICS.values():
        raise ValueError("Unknown elastic mode metric")
    return key


class ImageSpec:
    """A Cartesian imaging condition with optional source, property and tap selection.

    Use "energy:PP", "energy:PS", "energy:SP" or "energy:SS", incident mode first.
    "velocity:PS" selects the particle velocity dot product. The signed
    "kinetic:PS" and "strain_energy:PS" terms sum to "energy:PS".
    S includes SV in 2D and both shear polarizations in 3D.
    The complementary split uses the native remainder after P recovery.
    Use isotropic solids. Harmonic jobs need positive real
    frequencies and one host rank per frequency. ExtendedImageJob also
    supports zero-shift pairs on a 2D or 3D elastic Radau template on one MPI rank.

    Pass the solver's per-image ``extension`` mapping for a ``half_lag`` or
    ``half_offset`` gather. Tap order, units and weights are preserved.
    """

    __slots__ = ("condition", "property", "sources", "extension")

    def __init__(
        self,
        condition: str,
        property: Optional[str] = None,
        sources: Optional[Sequence[int]] = None,
        *,
        extension: Optional[Mapping[str, Any]] = None,
    ) -> None:
        name = str(condition).strip()
        family, _, pair = name.lower().partition(":")
        if family == "fwi" and pair in _ELASTIC_PAIRS:
            prop = str(property).strip().lower()
            if prop not in {"vp", "vs"}:
                raise ValueError("Use ('fwi:PP', 'vp') or 'vs' with PP, PS, SP or SS")
            name, property = f"mode:{pair}:fwi_{prop}:complement", None
        self.condition = _image_condition(name)
        if not self.condition:
            raise ValueError("image condition must be non-empty")
        self.property = None if property is None else str(property).strip() or None
        if sources is not None:
            ids = [int(s) for s in sources]
            if not ids or any(s < 1 for s in ids) or len(set(ids)) != len(ids):
                raise ValueError("image sources must be unique one-based ids")
            self.sources: Optional[List[int]] = ids
        else:
            self.sources = None
        self.extension: Optional[Dict[str, Any]] = None
        if extension is not None:
            if not isinstance(extension, Mapping):
                raise TypeError("image extension must be a mapping")
            kind = extension.get("kind")
            if kind not in ("half_lag", "half_offset"):
                raise ValueError("image extension kind must be half_lag or half_offset")
            if self.condition.replace("-", "_") in (
                "up_down",
                "k_split",
                "fwi:acoustic_up_down",
            ):
                raise ValueError("image extension requires a pointwise condition")
            self.extension = copy.deepcopy(dict(extension))

    @classmethod
    def from_value(cls, value: Any) -> "ImageSpec":
        """Normalize a string, tuple, mapping or spec-like object."""

        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, (tuple, list)):
            if not 1 <= len(value) <= 3:
                raise ValueError("image tuples are (IC[, property[, sources]])")
            return cls(*value)
        if isinstance(value, Mapping):
            condition = value.get("IC", value.get("condition"))
            if condition is None:
                raise ValueError("image mappings require an IC")
            return cls(
                condition,
                value.get("property"),
                value.get("sources"),
                extension=value.get("extension"),
            )
        to_fs = getattr(value, "to_fs", None)
        if callable(to_fs):
            return cls.from_value(to_fs())
        raise TypeError("images must be strings, tuples, mappings or ImageSpec objects")

    def to_fs(self, name: str) -> Dict[str, Any]:
        """Serialize this request as one ``Imaging.images`` entry."""

        return {
            "name": str(name),
            "IC": self.condition,
            **({"property": self.property} if self.property is not None else {}),
            **({"sources": list(self.sources)} if self.sources is not None else {}),
            **(
                {"extension": copy.deepcopy(self.extension)}
                if self.extension is not None
                else {}
            ),
        }

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ImageSpec)
            and self.condition == other.condition
            and self.property == other.property
            and self.sources == other.sources
            and self.extension == other.extension
        )

    def __repr__(self) -> str:
        extra = f", extension={self.extension!r}" if self.extension is not None else ""
        return f"ImageSpec({self.condition!r}, property={self.property!r}, sources={self.sources!r}{extra})"


def _image_file_from_catalog(
    catalog: CombinedArtifactCatalog, operation: str, task: Optional[int] = None
) -> Path:
    from frequensolve.simulation.artifact_contract import ArtifactRequest

    request = ArtifactRequest(
        role="image",
        retention="cache" if operation == "pack" and task is not None else "durable",
    )
    records = catalog.select(
        request, task=task, operation=operation if task is None else None
    )
    if len(records) != 1:
        raise FileNotFoundError(
            f"Expected one committed image for task {task}; found {len(records)}"
        )
    record = records[0]
    if record.path.stat().st_size != record.bytes:
        raise ValueError(f"Image size changed: {record.path}")
    return record.path


@register_class
class ImageKernelJob(_ImagingJobBase):
    """Cartesian image kernels on ``Imaging.grid``.

    Args:
        name: Job name.
        simulation: Seismic simulation used to model the data.
        f_list: One frequency per task.
        grid: Cartesian image grid (or its serialized mapping).
        images: ``image name -> ImageSpec`` (or string IC, ``(IC, property)``
            tuple, or mapping with ``IC``/``property``/``sources``/``extension``).
        observed: ``None`` for zero-data sensitivity kernels, one path for
            every receiver group, or a ``group -> path`` mapping.
        misfit: ``Imaging.misfit`` mapping or object with ``to_fs``.
        weights: Nonnegative per-frequency coefficients. Omit for the
            Cartesian frequency mean. Explicit weights give a weighted sum.
            Labelled arrays align to the physical frequency and damping bins.
        wavelet: Optional wavelet whose spectrum supplies ``weights``.
        smoothing: Optional :class:`SmoothingConfig` or ``Imaging.Smoothing``
            mapping applied while stacking shards.
        keep_forward, keep_adjoint, keep_unstacked: Legacy retention flags.
        field_retention: Explicit ``none``/``forward``/``adjoint``/``all``.
        direction: Cartesian direction file for incremental workflows.
        zero_direction: Use an explicit zero direction instead.
        gauss_newton: Drive the Born adjoint from the linearized residual.
        born_traces_only: Stop a Born workflow after incremental traces.
        workflow: ``"rtm"``, ``"born"`` or ``"lsrtm_gradient"``.
        save_path: Image output directory (default ``<results>/imaging``).
        kernel_derivative: Optional spectral kernel derivative (``rtm`` only,
            any residual including ``base``). Spectral Born traces and LSRTM
            gradients follow native material controls: use
            :class:`ControlGradientJob` with ``kind="born"`` or
            ``kind="lsrtm_gradient"``.
        outputs: Optional output requests.
        **extra: Additional ``Imaging`` fields passed through verbatim.
    """

    def __init__(
        self,
        name: str,
        simulation: BaseSimulation,
        f_list: Union[Sequence[Union[float, complex]], np.ndarray],
        *,
        grid: Union[CartesianGrid, Mapping[str, Any]],
        images: Mapping[str, Any],
        observed: Optional[Union[str, Path, Mapping[str, Union[str, Path]]]] = None,
        misfit: Any = None,
        weights: Optional[Sequence[float]] = None,
        wavelet: Any = None,
        smoothing: Optional[Union[SmoothingConfig, Mapping[str, Any]]] = None,
        keep_forward: bool = False,
        keep_adjoint: bool = False,
        keep_unstacked: bool = False,
        field_retention: Optional[str] = None,
        direction: Optional[Union[str, Path]] = None,
        zero_direction: bool = False,
        gauss_newton: bool = False,
        born_traces_only: bool = False,
        workflow: str = "rtm",
        save_path: Optional[Union[str, Path]] = None,
        kernel_derivative: Optional[Mapping[str, Any]] = None,
        outputs: Optional[Union[Output, Iterable[Output], JobOutputs]] = None,
        preserve_task_outputs: bool = False,
        k_list: Optional[Iterable[float]] = None,
        k_weights: Optional[Iterable[float]] = None,
        k_units: Optional[str] = None,
        **extra: Any,
    ) -> None:
        workflow = str(workflow).strip().lower()
        if workflow not in _IMAGE_WORKFLOWS:
            raise ValueError(f"workflow must be one of {', '.join(_IMAGE_WORKFLOWS)}")
        super().__init__(
            name,
            simulation,
            workflow,
            _normalized_frequencies(f_list),
            JobOutputs(outputs),
            k_list=None if k_list is None else list(k_list),
            k_weights=None if k_weights is None else list(k_weights),
            k_units=k_units,
            preserve_task_outputs=preserve_task_outputs,
        )
        if isinstance(grid, Mapping):
            grid = CartesianGrid.from_fs(grid)
        if not isinstance(grid, CartesianGrid):
            raise TypeError("image kernels require a CartesianGrid")
        self.grid = grid
        if not images:
            raise ValueError("image kernels require at least one image")
        self.images: Dict[str, ImageSpec] = {
            str(key): ImageSpec.from_value(value) for key, value in dict(images).items()
        }
        for spec in self.images.values():
            if not spec.condition.lower().startswith("mode:"):
                continue
            if simulation.dimension == 3 and (
                spec.condition.endswith(":solenoidal")
                or spec.condition.split(":")[2] in {"stress", "potential", "scalar"}
            ):
                raise ValueError("Use complementary vector modes in 3D")
            if (
                simulation.dimension not in (2, 3)
                or simulation.physics not in ("elastic", "coupled")
                or grid.dims
                != (["x", "y", "z"] if simulation.dimension == 3 else ["x", "z"])
                or grid.system not in (None, "global")
            ):
                raise ValueError(
                    "Elastic modes require Cartesian 2D or 3D elastic or coupled propagation"
                )
            if any(complex(f).imag or complex(f).real <= 0 for f in self.f_list):
                raise ValueError("Elastic modes require positive real frequencies")
            if spec.property or spec.extension or field_retention not in (None, "none"):
                raise ValueError(
                    "Use a mode product without a property or retained fields and ExtendedImageJob for offsets"
                )
            field_retention = "none"
        self.observed = _observed_groups(observed, simulation)
        self.misfit = misfit
        if wavelet is not None:
            if weights is not None:
                raise ValueError("provide either weights or wavelet, not both")
            frequencies = np.asarray(wavelet.frequencies)
            spectrum = np.abs(np.asarray(wavelet.spectrum))
            weights = [
                float(spectrum[int(np.abs(frequencies - np.real(f)).argmin())])
                for f in self.f_list
            ]
        self.weights = _frequency_weights(weights, self.f_list, label="imaging")
        if isinstance(smoothing, Mapping):
            self.smoothing: Optional[Union[SmoothingConfig, Dict[str, Any]]] = dict(
                smoothing
            )
        else:
            self.smoothing = SmoothingConfig.from_value(smoothing)
        self.keep_forward = _postprocess_bool(keep_forward, "keep_forward")
        self.keep_adjoint = _postprocess_bool(keep_adjoint, "keep_adjoint")
        self.keep_unstacked = _postprocess_bool(keep_unstacked, "keep_unstacked")
        if field_retention is not None:
            field_retention = str(field_retention).strip().lower()
            if field_retention not in _FIELD_RETENTION:
                raise ValueError(
                    f"field_retention must be one of {', '.join(_FIELD_RETENTION)}"
                )
        self.field_retention = field_retention
        self.direction = _input_path(direction, simulation)
        self.zero_direction = _postprocess_bool(zero_direction, "zero_direction")
        self.gauss_newton = _postprocess_bool(gauss_newton, "gauss_newton")
        self.born_traces_only = _postprocess_bool(born_traces_only, "born_traces_only")
        self.save_path = (
            Path(save_path).resolve()
            if save_path is not None
            else self._result_path / "imaging"
        )
        if kernel_derivative is not None and workflow != "rtm":
            raise ValueError(
                "Cartesian image kernels take kernel_derivative only with workflow = rtm; "
                "spectral born and lsrtm_gradient follow native material controls "
                "(ControlGradientJob kind='born' or 'lsrtm_gradient')"
            )
        self.kernel_derivative = _map_kernel_window(
            _kernel_derivative(kernel_derivative, residuals=_KERNEL_RESIDUALS_IMAGE),
            lambda path: _input_path(path, simulation),
        )
        self.extra = dict(extra)
        self._validate()

    def _validate(self) -> None:
        workflow = self.workflow
        if "extended_image" in self.extra and any(
            spec.extension is not None for spec in self.images.values()
        ):
            raise ValueError("Cannot combine extended_image with a per-image extension")
        if self.kernel_derivative and self.kernel_derivative.get("export_lower_orders"):
            raise ValueError(
                "export_lower_orders is available through ControlGradientJob"
            )
        has_direction = self.direction is not None
        if has_direction and self.zero_direction:
            raise ValueError("direction and zero_direction are mutually exclusive")
        if workflow == "rtm":
            if has_direction or self.zero_direction:
                raise ValueError("rtm image kernels do not take a direction")
            if self.gauss_newton or self.born_traces_only:
                raise ValueError(
                    "gauss_newton and born_traces_only apply to Born workflows"
                )
        else:
            if not has_direction and not self.zero_direction:
                raise ValueError(
                    f"{workflow} requires direction or zero_direction=True"
                )
        if workflow == "lsrtm_gradient":
            if self.born_traces_only:
                raise ValueError("lsrtm_gradient cannot be trace-only")
            self.gauss_newton = True
            if not self.observed or any(
                path is None for path in self.observed.values()
            ):
                raise ValueError("lsrtm_gradient requires observed data")
        if self.smoothing is not None and isinstance(self.smoothing, SmoothingConfig):
            if self.smoothing.derivative_order != 1:
                raise ValueError(
                    "Cartesian image smoothing uses mixed first-order FEM fields"
                )

    # -- image products -------------------------------------------------------

    def image_file(self, task: Optional[int] = None) -> Path:
        """Return the committed aggregate or per-task image file path."""

        from frequensolve.simulation.artifact_catalog import load_artifact_catalog

        extended = "extended_image" in self.extra
        operation = "pack" if extended else "smooth"
        catalog = load_artifact_catalog(
            self._result_path,
            tasks=() if task is None else (task,),
            operations=(operation,) if task is None else (),
        )
        return _image_file_from_catalog(catalog, operation, task)

    def load_images(self) -> ImageSet:
        """Open locally present imaging results as an :class:`ImageSet`."""

        from frequensolve.simulation.artifact_catalog import load_artifact_catalog

        operation = "pack" if "extended_image" in self.extra else "smooth"
        tasks = range(1, self.n_tasks + 1)
        catalog = load_artifact_catalog(
            self._result_path, tasks=tasks, operations=(operation,)
        )
        files: Dict[Optional[int], Path] = {
            None: _image_file_from_catalog(catalog, operation)
        }
        for task in tasks:
            try:
                files[task] = _image_file_from_catalog(catalog, operation, task)
            except FileNotFoundError:
                pass
        images = ImageSet(
            path=self.save_path,
            parts=self.n_tasks,
            shape=self.grid.shape,
            artifact_files=files,
            frequencies=tuple(self.f_list),
            length_units=self._image_length_units(),
        )
        images.require_aggregate()
        return images

    def _image_length_units(self) -> Optional[Union[str, Mapping[str, str]]]:
        """Return the coordinate units images are returned in.

        Those of the requested grid, else the simulation's default length
        (bare grid coordinates are read in it), as for
        :meth:`ControlVector.to_grid`, so images and control renderings on the
        same grid overlay without conversion.
        """

        if isinstance(self.grid.units, (list, tuple)):
            return self.grid._units_by_axis(self.simulation)
        if self.grid.units:
            return str(self.grid.units)
        from frequensolve.units import simulation_default_units

        return simulation_default_units(self.simulation, "length")

    @property
    def trace_outputs(self) -> TraceOutputSpec:
        """Return baseline and/or incremental receiver-trace products."""

        baseline = super().trace_outputs
        if self.workflow == "born":
            return _incremental_trace_outputs(baseline, keep_baseline=False)
        if self.workflow == "lsrtm_gradient":
            return _incremental_trace_outputs(baseline, keep_baseline=True)
        return baseline

    # -- postprocess ----------------------------------------------------------

    def requires_postprocess(self) -> bool:
        """Ordinary kernels use smoothing. Extended images are reduced during pack."""

        return not self.born_traces_only and "extended_image" not in self.extra

    def postprocess_file(self, part: Optional[int] = None) -> Path:
        """Return the aggregate or task-local image path."""

        return self.image_file(part)

    def image_output_exists(self) -> bool:
        """Return whether the aggregate image product exists locally."""

        try:
            return self.image_file().is_file()
        except (FileNotFoundError, ValueError):
            return False

    def postprocess_output_exists(self) -> bool:
        """Return whether the final stacked image exists locally."""

        return self.image_output_exists()

    def postprocess_part_outputs_exist(self) -> bool:
        """Return whether every per-frequency image shard exists locally."""

        try:
            return all(
                self.image_file(part).is_file() for part in range(1, self.n_tasks + 1)
            )
        except (FileNotFoundError, ValueError):
            return False

    def is_run_current(self) -> bool:
        """Return whether the imaging run and aggregate image are current."""

        return super().is_run_current() and self.image_output_exists()

    # -- serialization --------------------------------------------------------

    def _misfit_payload(
        self, ctx: Optional[ExportContext], *, project_relative: bool
    ) -> Dict[str, Any]:
        misfit = _misfit_to_fs(self.misfit, ctx, project_relative=project_relative)
        if misfit is None:
            misfit = copy.deepcopy(_DEFAULT_MISFIT)
        groups = list(misfit.get("receiver_groups") or [])
        by_name = {str(group.get("name")): dict(group) for group in groups}
        names = _receiver_group_names(self.simulation) or list(self.observed or {})
        ordered = []
        for name in names:
            group = by_name.pop(name, {"name": name})
            if "observed" not in group:
                path = (self.observed or {}).get(name)
                group["observed"] = self._export_path(
                    path, project_relative=project_relative
                )
            elif isinstance(group["observed"], Mapping):
                ref = dict(group["observed"])
                if ref.get("file") is not None:
                    ref["file"] = self._export_path(
                        ref["file"], project_relative=project_relative
                    )
                group["observed"] = ref
            ordered.append(group)
        ordered.extend(by_name.values())
        misfit["receiver_groups"] = ordered
        return misfit

    def _smoothing_payload(self) -> Optional[Dict[str, Any]]:
        if self.smoothing is None:
            return None
        if isinstance(self.smoothing, SmoothingConfig):
            return self.smoothing.to_image_fs()
        payload = dict(self.smoothing)
        if (
            "illumination_normalization" not in payload
            and "normalize_illumination" not in payload
        ):
            payload["illumination_normalization"] = "none"
        return payload

    def _data_path(self, *, project_relative: bool) -> Optional[Any]:
        paths = {path for path in (self.observed or {}).values() if path is not None}
        if len(paths) == 1:
            return self._export_path(
                next(iter(paths)), project_relative=project_relative
            )
        return None

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize the Cartesian image request."""

        payload = super().to_fs(ctx, project_relative=project_relative)
        imaging: Dict[str, Any] = {
            "schema": "fs-imaging-1",
            "name": self.name,
            "data_path": self._data_path(project_relative=project_relative),
            "save_path": self._export_path(
                self.save_path, project_relative=project_relative
            ),
            "misfit": self._misfit_payload(ctx, project_relative=project_relative),
            "grid": self.grid.to_fs(ctx),
            "keep_forward": self.keep_forward,
            "keep_adjoint": self.keep_adjoint,
            "keep_unstacked": self.keep_unstacked,
            "images": [spec.to_fs(name) for name, spec in self.images.items()],
        }
        if self.field_retention is not None:
            imaging["field_retention"] = self.field_retention
        if self.weights is not None:
            imaging["weights"] = list(self.weights)
        smoothing = self._smoothing_payload()
        if smoothing is not None:
            imaging["Smoothing"] = smoothing
        if self.workflow != "rtm":
            if self.direction is not None:
                imaging["direction"] = self._export_path(
                    self.direction, project_relative=project_relative
                )
            else:
                imaging["zero_direction"] = True
            imaging["gauss_newton"] = self.gauss_newton
            imaging["born_traces_only"] = self.born_traces_only
        imaging.update(copy.deepcopy(self.extra))
        payload["Imaging"] = imaging
        if self.kernel_derivative is not None:
            payload["kernel_derivative"] = _map_kernel_window(
                self.kernel_derivative,
                lambda path: _job_path(path, ctx, project_relative),
            )
            payload["Image"] = copy.deepcopy(imaging)
        return payload

    def _export_path(
        self, path: Optional[Union[str, Path]], *, project_relative: bool = False
    ) -> Optional[Any]:
        if path is None:
            return None
        path = Path(path)
        if not project_relative:
            return path
        try:
            return path.resolve().relative_to(self._project_path())
        except ValueError:
            return path

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        """Hash the explicit Cartesian direction consumed by incremental kernels."""

        inputs: Dict[str, Any] = {}
        if self.direction is not None:
            inputs["direction"] = self._path_content_fingerprint(self.direction)
        elif self.workflow != "rtm":
            inputs["direction"] = {"kind": "zero"}
        return inputs

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "ImageKernelJob":
        """Deserialize a Cartesian image job."""

        simulation, resolve = cls._load_context(data, base_path, project_path)
        imaging = copy.deepcopy(data.get("Imaging") or data.get("Image"))
        if imaging is None:
            raise KeyError("ImageKernelJob data must include an 'Imaging' section")
        misfit = imaging.pop("misfit", None) or {}
        groups = misfit.get("receiver_groups") or []
        observed = {}
        for group in groups:
            ref = group.get("observed")
            if isinstance(ref, Mapping):
                path = resolve(ref["file"])
                group["observed"] = {**ref, "file": str(path)}
            else:
                group.pop("observed", None)
                path = resolve(ref)
            if path is not None:
                observed[str(group["name"])] = path
        images = {
            image["name"]: ImageSpec.from_value({"IC": "up_down", **image})
            for image in imaging.pop("images", [])
        }
        for key in ("schema", "name", "data_path"):
            imaging.pop(key, None)
        direction = imaging.pop("direction", None)
        job = cls(
            data["name"],
            simulation,
            cls._decode_frequencies(data["f_list"]),
            grid=CartesianGrid.from_fs(imaging.pop("grid")),
            images=images,
            observed=observed or None,
            misfit=misfit,
            weights=imaging.pop("weights", None),
            smoothing=imaging.pop("Smoothing", None),
            keep_forward=imaging.pop("keep_forward", False),
            keep_adjoint=imaging.pop("keep_adjoint", False),
            keep_unstacked=imaging.pop("keep_unstacked", False),
            field_retention=imaging.pop("field_retention", None),
            direction=resolve(direction),
            zero_direction=imaging.pop("zero_direction", False),
            gauss_newton=imaging.pop("gauss_newton", False),
            born_traces_only=imaging.pop("born_traces_only", False),
            workflow=data["workflow"],
            save_path=resolve(imaging.pop("save_path", None)),
            kernel_derivative=_map_kernel_window(
                data.get("kernel_derivative"), resolve
            ),
            outputs=JobOutputs.from_fs(data.get("Outputs")),
            k_list=data.get("k_list"),
            k_weights=data.get("k_weights"),
            k_units=data.get("k_units"),
            **imaging,
        )
        cls._finish_load(job, data)
        return job


# ---------------------------------------------------------------------------
# SmoothJob
# ---------------------------------------------------------------------------


@register_class
class SmoothJob(_ImagingJobBase):
    """Run Sauce's ``--smooth`` postprocess on an existing job's task parts.

    The job carries the source job's payload with ``Smoothing`` and
    ``weights`` installed (``control_sensitivities`` for control gradients,
    ``Imaging`` for Cartesian images). Sites run it as a postprocess-only
    submission (``postprocess_only=True``): no frequency tasks are executed.

    ``input_vector`` smooths one explicit control vector instead of the source
    job's parts through ``control_sensitivities.input``: Sauce copies that file
    to ``raw_gradient``, writes the smoothed ``gradient`` and ignores
    ``weights`` and the scalar objective parts. ``f_list`` stays the source
    job's list because Sauce scales wavelength-relative smoothing by its
    largest frequency. A :class:`ControlVectorFile` is written once in native
    layout to ``<gradient>_input.h5``; a path is used in place (native
    ``/controls/<id>`` or joint ``/controls/model.<id>`` layouts). Blocks
    outside ``model.*`` are left out of ``active`` and ignored by Sauce.

    Args:
        source_job: :class:`FWIOperatorJob`, :class:`ControlGradientJob` or
            :class:`ImageKernelJob` whose parts are smoothed
            (:class:`RegularizationJob` also takes a transient job).
        smoothing: :class:`SmoothingConfig` or Sauce smoothing mapping.
        weights: Optional per-frequency weights (parts aggregation only).
        input_vector: Optional ``fs-control-vector-1`` (or native) file or
            :class:`ControlVectorFile` to smooth on its own.
        gradient: Output path for the smoothed vector when ``input_vector`` is
            given (default ``<results>/smoothed.h5``).
        name: Job name (default ``<source name>_smooth``).
    """

    postprocess_only: ClassVar[bool] = True
    supports_trace_packing: ClassVar[bool] = False
    #: Whether a frequency-independent material job may be the source.
    _frequency_independent_sources: ClassVar[bool] = False

    def __init__(
        self,
        source_job: BaseJob,
        *,
        smoothing: Union[SmoothingConfig, Mapping[str, Any]],
        weights: Optional[Sequence[float]] = None,
        input_vector: Optional[Union[str, Path, ControlVectorFile]] = None,
        gradient: Optional[Union[str, Path]] = None,
        name: Optional[str] = None,
    ) -> None:
        from frequensolve.simulation.jobs.steady import SteadyJob
        from frequensolve.simulation.jobs.transient import TransientJob

        frequency_independent = isinstance(source_job, (TransientJob, SteadyJob))
        if frequency_independent and not self._frequency_independent_sources:
            raise TypeError(
                "a frequency-independent source takes native regularization callbacks only "
                "(RegularizationJob)"
            )
        if isinstance(source_job, ImageKernelJob):
            mode = "image"
        elif frequency_independent or isinstance(
            source_job, (FWIOperatorJob, ControlGradientJob)
        ):
            mode = "control"
        else:
            raise TypeError(
                "SmoothJob requires an FWIOperatorJob, ControlGradientJob, "
                "ImageKernelJob, SteadyJob or TransientJob"
            )
        if frequency_independent and input_vector is None:
            raise ValueError(
                "Supply input_vector to smooth a frequency-independent covector"
            )
        if smoothing is None:
            raise ValueError("SmoothJob requires a smoothing configuration")
        if mode == "control":
            if isinstance(source_job, ControlGradientJob) and source_job.kind == "born":
                raise ValueError(
                    "born control sensitivities have no gradient parts to smooth"
                )
            if isinstance(source_job, FWIOperatorJob) and source_job.covector is None:
                raise ValueError(
                    "the source fwi_operator job writes no covector to smooth"
                )
        if input_vector is not None and mode != "control":
            raise ValueError("input_vector smoothing applies to control vectors only")
        if input_vector is not None and weights is not None:
            raise ValueError(
                "weights are ignored when input_vector is given; omit them"
            )
        if frequency_independent:
            self.frequency_independent = True
        super().__init__(
            name or f"{source_job.name}_smooth",
            source_job.simulation,
            source_job.workflow,
            (
                []
                if frequency_independent
                else _normalized_frequencies(list(source_job.f_list))
            ),
            source_job.outputs,
            k_list=source_job.k_list,
            k_weights=source_job.k_weights,
            k_units=source_job.k_units,
        )
        self.source_job = source_job
        self.mode = mode
        if mode == "image":
            config = (
                dict(smoothing)
                if isinstance(smoothing, Mapping)
                else SmoothingConfig.from_value(smoothing)
            )
            assert config is not None
            self.smoothing: Union[SmoothingConfig, Dict[str, Any]] = config
        else:
            config = control_smoothing(smoothing)
            assert config is not None
            self.smoothing = config
        self.weights = _frequency_weights(weights, self.f_list, label="smoothing")
        self.input_vector: Optional[Path] = None
        self.gradient: Optional[Path] = None
        self.control_active: Optional[List[str]] = None
        if input_vector is not None:
            self.gradient = _output_path(gradient or "smoothed.h5", self._result_path)
            self.input_vector = self._stage_input_vector(input_vector)
        elif gradient is not None:
            raise ValueError("gradient is only used with input_vector")

    def _stage_input_vector(self, vector: Union[str, Path, ControlVectorFile]) -> Path:
        """Return the ``control_sensitivities.input`` path, writing it if needed.

        A :class:`ControlVectorFile` is written once, in native layout, to
        ``<gradient>_input.h5`` under the result directory. A path is read to
        derive ``active`` and otherwise used as-is.
        """

        assert self.gradient is not None
        if isinstance(vector, ControlVectorFile):
            source = vector
            source_path = self.gradient.with_name(
                f"{self.gradient.stem}_input{self.gradient.suffix}"
            )
        else:
            source_path = Path(vector)
            if not source_path.is_absolute():
                resolved_path = _input_path(source_path, self.simulation)
                assert resolved_path is not None
                source_path = resolved_path
            source = ControlVectorFile.read(source_path)
        model_blocks = {
            unqualified_block_name(name): values
            for name, values in source.blocks.items()
            if source.native or name.startswith("model.")
        }
        if not model_blocks:
            raise ValueError("input_vector has no model.* control blocks to smooth")
        self.control_active = list(model_blocks)
        if isinstance(vector, ControlVectorFile):
            ControlVectorFile(
                model_blocks,
                native=True,
                control_spaces={
                    unqualified_block_name(k): v
                    for k, v in source.control_spaces.items()
                    if unqualified_block_name(k) in model_blocks
                },
            ).write(source_path)
        return source_path

    # -- output paths ---------------------------------------------------------

    def gradient_file(self, task: Optional[int] = None, *, raw: bool = False) -> Path:
        """Return the smoothed aggregate, raw aggregate, or one input part."""

        if self.gradient is not None:
            stem = self.gradient
            if task is not None:
                raise ValueError("an explicit input vector has no task parts")
            return _raw_path(stem) if raw else stem
        source = self.source_job
        if isinstance(source, FWIOperatorJob):
            return source.covector_file(task, raw=raw)
        if isinstance(source, ControlGradientJob):
            return source.gradient_file(task, raw=raw)
        raise ValueError("image smoothing has no control-gradient file")

    @property
    def n_tasks(self) -> int:
        """Return the source's frequency tasks (none for a transient source)."""

        return 0 if self.frequency_independent else len(self.f_list)

    # -- postprocess ----------------------------------------------------------

    def requires_postprocess(self) -> bool:
        """Return true: a smooth job is nothing but the postprocess."""

        return True

    def postprocess_file(self, part: Optional[int] = None) -> Path:
        """Return the aggregate, one task-local input part, or the explicit input."""

        if self.mode == "image":
            return self.source_job.postprocess_file(part)
        if part is not None and self.input_vector is not None:
            return self.input_vector
        return self.gradient_file(part)

    def postprocess_fetch_files(self) -> List[Path]:
        """Return the finalized smoothed products."""

        if self.mode == "image":
            return self.source_job.postprocess_fetch_files()
        return [self.gradient_file(raw=True), self.gradient_file()]

    def postprocess_output_exists(self) -> bool:
        """Return whether the smoothed product exists locally."""

        if self.mode == "image":
            return self.source_job.postprocess_output_exists()
        return self.gradient_file().is_file()

    def postprocess_part_outputs_exist(self) -> bool:
        """Return whether the explicit input or every input part exists locally."""

        if self.mode == "image":
            return self.source_job.postprocess_part_outputs_exist()
        if self.input_vector is not None:
            return self.input_vector.is_file()
        return all(
            self.gradient_file(part).is_file() for part in range(1, self.n_tasks + 1)
        )

    def is_run_current(self) -> bool:
        """Return whether the smoothed product is current."""

        return not self.needs_postprocess() and self.postprocess_output_exists()

    # -- serialization --------------------------------------------------------

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        """Serialize the source payload with the smoothing request installed."""

        source_payload = self.source_job.to_fs(ctx, project_relative=project_relative)
        for key in ("artifact_contract", "job_id"):
            source_payload.pop(key, None)
        base = super().to_fs(ctx, project_relative=project_relative)
        payload = {**copy.deepcopy(source_payload), **base}
        # Smoothing solves no waves; the source payload keeps its point loads.
        payload.pop("point_source", None)
        payload["smooth_source"] = source_payload
        if self.mode == "image":
            imaging = payload.setdefault("Imaging", {})
            imaging["Smoothing"] = (
                self.smoothing.to_image_fs()
                if isinstance(self.smoothing, SmoothingConfig)
                else dict(self.smoothing)
            )
            if self.weights is not None:
                imaging["weights"] = list(self.weights)
            if "Image" in payload:
                payload["Image"] = copy.deepcopy(imaging)
        else:
            sensitivities = payload.setdefault("control_sensitivities", {})
            assert isinstance(self.smoothing, SmoothingConfig)
            sensitivities["Smoothing"] = _control_settings_fs(
                self.smoothing.to_control_fs()
            )
            if self.weights is not None:
                sensitivities["weights"] = list(self.weights)
            if self.gradient is not None:
                sensitivities["input"] = _job_path(self.input_vector, ctx, False)
                sensitivities["gradient"] = _job_path(self.gradient, ctx, False)
                sensitivities.pop("raw_gradient", None)
                sensitivities.pop("weights", None)
                sensitivities["active"] = list(self.control_active or [])
            elif "gradient" not in sensitivities:
                sensitivities["gradient"] = _job_path(self.gradient_file(), ctx, False)
        return payload

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        """Hash the explicit input vector or the source task parts."""

        if self.input_vector is not None:
            return {"input_vector": self._path_content_fingerprint(self.input_vector)}
        if self.mode == "image":
            return {}
        return {
            "parts": {
                str(task): self._path_content_fingerprint(self.gradient_file(task))
                for task in range(1, self.n_tasks + 1)
            }
        }

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "SmoothJob":
        """Deserialize a smooth job together with its embedded source job."""

        source = BaseJob.from_fs(
            dict(data["smooth_source"]), base_path=base_path, project_path=project_path
        )
        if isinstance(source, ImageKernelJob):
            smoothing = (data.get("Imaging") or data.get("Image") or {}).get(
                "Smoothing"
            )
            weights = (data.get("Imaging") or {}).get("weights")
            if weights == source.weights:
                weights = None
            input_vector = None
            gradient = None
        else:
            sensitivities = data.get("control_sensitivities") or {}
            smoothing = sensitivities.get("Smoothing")
            input_vector = sensitivities.get("input")
            weights = None if input_vector is not None else sensitivities.get("weights")
            gradient = (
                sensitivities.get("gradient") if input_vector is not None else None
            )
        source_project = data.get("project_path")
        resolved_project = project_path or source_project

        def resolve(value: Optional[Union[str, Path]]) -> Optional[Path]:
            return _resolve_saved_job_path(
                value,
                base_path=base_path,
                project_path=resolved_project,
                source_project=source_project,
            )

        if smoothing is None:
            raise ValueError("Saved SmoothJob requires a smoothing configuration")
        job = cls(
            source,
            smoothing=smoothing,
            weights=weights,
            input_vector=resolve(input_vector),
            gradient=resolve(gradient),
            name=data["name"],
        )
        cls._finish_load(job, data)
        return job


@register_class
class MeshAdaptationJob(SmoothJob):
    """Build frozen control meshes and transfer accepted model coefficients.

    This is a single-rank setup operation; subsequent stage solves may use MPI.
    """

    @property
    def max_ranks_per_task(self) -> Optional[int]:
        """Build control meshes on one rank."""
        return 1

    def __init__(
        self,
        source_job: Any,
        *,
        input_vector: Any,
        property_spaces: Mapping[str, Any],
        source_identity: str,
        frequency: float,
        averaging_wavelengths: float = 0.5,
        transfer: str = "nodal",
        smoothing_length: Any = 0.0,
        smoothing_wavelengths: Optional[float] = None,
        smoothing_frequency: Optional[float] = None,
        gradient: Union[str, Path] = "transferred.h5",
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            source_job,
            smoothing=SmoothingConfig(),
            input_vector=input_vector,
            gradient=gradient,
            name=name,
        )
        self.property_spaces = copy.deepcopy(dict(property_spaces))
        self.source_identity = str(source_identity)
        self.frequency = float(frequency)
        self.averaging_wavelengths = float(averaging_wavelengths)
        if not self.property_spaces or not self.source_identity:
            raise ValueError("mesh adaptation requires spaces and a source identity")
        if any(
            not np.isfinite(v) or v <= 0
            for v in (self.frequency, self.averaging_wavelengths)
        ):
            raise ValueError(
                "adaptation frequency and averaging window must be positive"
            )
        from .transfer import Transfer

        # A bare smoothing length is in the simulation's default length; the
        # request carries metres (``smoothing_length_m``).
        self._assumed_units = _assumed_inputs(
            ("smoothing_length", "length", smoothing_length)
        )
        policy = Transfer(
            transfer, smoothing_length, smoothing_wavelengths, smoothing_frequency
        )
        self.transfer = policy.method
        self.smoothing_length = policy.smoothing_length_m(self.simulation)
        self.smoothing_wavelengths = policy.smoothing_wavelengths
        self.smoothing_frequency = policy.frequency
        self.result = self._result_path / "mesh_adaptation.json"

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        payload = super().to_fs(ctx, project_relative=project_relative)
        controls = payload["control_sensitivities"]
        controls.pop("Smoothing", None)
        controls["MeshAdaptation"] = {
            "source_identity": self.source_identity,
            "transfer": self.transfer,
            "smoothing_length_m": self.smoothing_length,
            "frequency": self.frequency,
            "averaging_wavelengths": self.averaging_wavelengths,
            "model": {"property_spaces": self.property_spaces},
            "result": _job_path(self.result, ctx, False),
        }
        if self.smoothing_wavelengths is not None:
            controls["MeshAdaptation"].update(
                smoothing_wavelengths=self.smoothing_wavelengths,
                smoothing_frequency_hz=self.smoothing_frequency or self.frequency,
            )
        payload.pop("kernel_derivative", None)
        return payload

    def postprocess_fetch_files(self) -> List[Path]:
        return [
            self.gradient_file(),
            self.result,
            *(Path(v["artifact"]) for v in self.property_spaces.values()),
        ]

    def postprocess_output_exists(self) -> bool:
        return all(path.is_file() for path in self.postprocess_fetch_files())

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> "MeshAdaptationJob":
        source = BaseJob.from_fs(
            dict(data["smooth_source"]), base_path=base_path, project_path=project_path
        )
        controls = data["control_sensitivities"]
        request = controls["MeshAdaptation"]

        def resolve(value: Any) -> Any:
            return _resolve_saved_job_path(
                value,
                base_path=base_path,
                project_path=project_path or data.get("project_path"),
                source_project=data.get("project_path"),
            )

        job = cls(
            source,
            input_vector=resolve(controls["input"]),
            property_spaces=request["model"]["property_spaces"],
            source_identity=request["source_identity"],
            transfer=request.get("transfer", "nodal"),
            smoothing_length=Q_(float(request.get("smoothing_length_m", 0.0)), "m"),
            smoothing_wavelengths=request.get("smoothing_wavelengths"),
            smoothing_frequency=request.get("smoothing_frequency_hz"),
            frequency=request["frequency"],
            averaging_wavelengths=request["averaging_wavelengths"],
            gradient=resolve(controls["gradient"]),
            name=data["name"],
        )
        cls._finish_load(job, data)
        return job


# Content fingerprints of stage-invariant regularization inputs, hashed once when
# staged: resolved path -> (file status when hashed, fingerprint). A changed
# status (rewrite, replacement) falls back to hashing the file again.
_STAGED_INPUTS: Dict[str, Tuple[Tuple[int, ...], Dict[str, Any]]] = {}


def _file_status(path: Path) -> Tuple[int, ...]:
    status = path.stat()
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


@register_class
class RegularizationJob(SmoothJob):
    """Evaluate Sauce's native model regularizer or solve its constrained prox.

    ``input_vector`` contains full model coefficients, including fixed values.
    A prepared context freezes native weights and amplitude scales for a stage.
    Stage-invariant ``metric``/``lower``/``upper`` files written once with
    :meth:`stage_input` are referenced in place by every job of the stage and
    hashed only when staged. A :class:`~frequensolve.TransientJob` source has
    no frequencies: Sauce weights wavelengths at the top of its trace passband,
    else at the simulation's fixed ``Mesh/adapt/f_adapt``.
    """

    _frequency_independent_sources: ClassVar[bool] = True

    _joint_materials: bool = False

    def __init__(
        self,
        source_job: Any,
        *,
        smoothing: Union[SmoothingConfig, Mapping[str, Any]],
        input_vector: Union[str, Path, ControlVectorFile],
        fractional_scales: Optional[Mapping[str, float]] = None,
        operation: str = "value",
        context: Optional[Union[str, Path]] = None,
        metric: Optional[Union[str, Path, ControlVectorFile]] = None,
        lower: Optional[Union[str, Path, ControlVectorFile]] = None,
        upper: Optional[Union[str, Path, ControlVectorFile]] = None,
        tau: float = 1.0,
        iterations: int = 1000,
        relative_tolerance: float = 1e-4,
        absolute_tolerance: float = 1e-8,
        gradient: Union[str, Path] = "regularized.h5",
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            source_job,
            smoothing=smoothing,
            input_vector=input_vector,
            gradient=gradient,
            name=name,
        )
        if operation not in {
            "prepare",
            "value",
            "gradient",
            "diagonal",
            "mass",
            "mass_inverse",
            "mass_diagonal",
            "proximal",
        }:
            raise ValueError(
                "regularization operation must be prepare, value, gradient, diagonal, mass, mass_inverse, mass_diagonal or proximal"
            )
        if operation != "prepare" and context is None:
            raise ValueError("regularization requires a prepared context")
        self.operation = operation
        self.fractional_scales = _fractional_scales(fractional_scales)
        self.context: Path = (
            self._result_path / "regularization_context.json"
            if context is None
            else Path(context)
        )
        self.result: Path = self._result_path / "regularization_result.json"
        assert self.context is not None and self.result is not None
        self.tau = float(tau)
        self.iterations = int(iterations)
        self.relative_tolerance = float(relative_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)
        if self.iterations < 1 or any(
            not np.isfinite(t) or t <= 0
            for t in (self.relative_tolerance, self.absolute_tolerance)
        ):
            raise ValueError(
                "regularization iterations and tolerances must be positive"
            )
        self.regularization_inputs: Dict[str, Path] = {}
        if not np.isfinite(self.tau) or self.tau < 0:
            raise ValueError("proximal tau must be finite and nonnegative")
        for label, vector in (("metric", metric), ("lower", lower), ("upper", upper)):
            if operation == "proximal" and vector is None:
                raise ValueError(f"proximal regularization requires {label}")
            if vector is not None:
                path = _output_path(f"regularization_{label}.h5", self._result_path)
                assert path is not None
                if isinstance(vector, ControlVectorFile):
                    self._native_input(vector).write(path)
                else:
                    path = Path(vector)
                self.regularization_inputs[label] = path

    @staticmethod
    def _native_input(vector: ControlVectorFile) -> ControlVectorFile:
        """Return ``vector`` in Sauce's native ``/controls/<id>`` layout."""

        return ControlVectorFile(
            {unqualified_block_name(k): v for k, v in vector.blocks.items()},
            native=True,
            control_spaces={
                unqualified_block_name(k): v for k, v in vector.control_spaces.items()
            },
        )

    @classmethod
    def stage_input(cls, vector: ControlVectorFile, path: Union[str, Path]) -> Path:
        """Publish a stage-invariant ``metric``/``lower``/``upper`` file once.

        The native file is written atomically and hashed once; jobs passing
        ``path`` reuse that fingerprint while the file's status is unchanged
        instead of rehashing the file per job. Remote sites receive a stable
        path that their transfer skips when the copy is current.
        """

        path = Path(path)
        with atomic_output_path(path) as temporary:
            cls._native_input(vector).write(temporary)
        _STAGED_INPUTS[str(path.resolve())] = (
            _file_status(path),
            cls._path_content_fingerprint(path),
        )
        return path

    @staticmethod
    def _is_staged(path: Union[str, Path]) -> bool:
        """Return whether ``path`` still holds what :meth:`stage_input` wrote there."""

        recorded = _STAGED_INPUTS.get(str(Path(path).resolve()))
        try:
            return recorded is not None and _file_status(Path(path)) == recorded[0]
        except OSError:
            return False

    @classmethod
    def _input_fingerprint(cls, path: Path) -> Dict[str, Any]:
        """Return a staged input's recorded fingerprint, else hash the file."""

        key = str(Path(path).resolve())
        recorded = _STAGED_INPUTS.get(key)
        if recorded is not None:
            try:
                if _file_status(Path(path)) == recorded[0]:
                    return dict(recorded[1])
            except OSError:
                pass
            _STAGED_INPUTS.pop(key, None)
        return cls._path_content_fingerprint(path)

    def to_fs(
        self, ctx: Optional[ExportContext] = None, *, project_relative: bool = False
    ) -> Dict[str, Any]:
        payload = super().to_fs(ctx, project_relative=project_relative)
        controls = payload["control_sensitivities"]
        request = controls.pop("Smoothing")
        request.update(
            operation=self.operation,
            context=_job_path(self.context, ctx, False),
            result=_job_path(self.result, ctx, False),
            tau=self.tau,
            iterations=self.iterations,
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
        )
        request.update(
            {k: _job_path(v, ctx, False) for k, v in self.regularization_inputs.items()}
        )
        if getattr(self, "_joint_materials", False):
            request["joint_materials"] = True
        controls["Regularization"] = request
        if self.fractional_scales:
            request["fractional_scales"] = dict(self.fractional_scales)
        return payload

    def postprocess_fetch_files(self) -> List[Path]:
        paths = [self.gradient_file(), self.result]
        if self.operation == "prepare":
            paths.append(self.context)
        return paths

    def postprocess_output_exists(self) -> bool:
        return all(path.is_file() for path in self.postprocess_fetch_files())

    def _input_fingerprint_payload(self) -> Dict[str, Any]:
        payload = super()._input_fingerprint_payload()
        paths = dict(self.regularization_inputs)
        if self.operation != "prepare":
            paths["context"] = self.context
        payload.update({k: self._input_fingerprint(v) for k, v in paths.items()})
        return payload

    @classmethod
    def from_fs(
        cls,
        data: Mapping[str, Any],
        base_path: Optional[Union[str, Path]] = None,
        project_path: Optional[Union[str, Path]] = None,
    ) -> RegularizationJob:
        source = BaseJob.from_fs(
            dict(data["smooth_source"]), base_path=base_path, project_path=project_path
        )
        controls = data["control_sensitivities"]
        request = dict(controls["Regularization"])
        fractional_scales = request.pop("fractional_scales", None)
        joint_materials = request.pop("joint_materials", False)

        def resolve(value: Union[str, Path]) -> Path:
            path = _resolve_saved_job_path(
                value,
                base_path=base_path,
                project_path=project_path or data.get("project_path"),
                source_project=data.get("project_path"),
            )
            assert path is not None
            return path

        options = {
            key: request.pop(key)
            for key in (
                "operation",
                "tau",
                "iterations",
                "relative_tolerance",
                "absolute_tolerance",
            )
        }
        for key in ("context", "metric", "lower", "upper"):
            if key in request:
                options[key] = resolve(request.pop(key))
        request.pop("result", None)
        job = cls(
            source,
            smoothing=request,
            fractional_scales=fractional_scales,
            input_vector=resolve(controls["input"]),
            gradient=resolve(controls["gradient"]),
            name=data["name"],
            **options,
        )
        job._joint_materials = joint_materials
        cls._finish_load(job, data)
        return job
