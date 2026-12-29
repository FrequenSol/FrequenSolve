"""Public package entrypoint for the FrequenSolve Python API.

The root namespace lazily re-exports the stable authoring API from the main
subpackages so users can continue to write ``import frequensolve as fs``.  A
submodule import such as ``frequensolve.mcp_server.server`` must not pay the
startup cost of unrelated plotting, orchestration, and IO modules.

Optional execution backends remain guarded in ``frequensolve.orchestrator.sites``:
their names are always available after the public facade is hydrated, while
missing extras fail with an install hint when used.
"""

from __future__ import annotations

import importlib
import threading
from typing import TYPE_CHECKING, Any

from frequensolve._exports import unique_exports
from frequensolve._version import get_versions

if TYPE_CHECKING:
    from frequensolve import presets as presets

_PUBLIC_MODULE_ORDER = (
    "_loading",
    "solver",
    "geometry",
    "imaging",
    "inversion",
    "knowledge",
    "mesh",
    "model",
    "orchestrator",
    "plotting",
    "project",
    "seismic",
    "simulation",
    "units",
    "util",
    "validation",
)
_PUBLIC_EXPORT_ORDER = (
    "project",
    "units",
    "geometry",
    "inversion",
    "knowledge",
    "solver",
    "model",
    "mesh",
    "seismic",
    "plotting",
    "simulation",
    "orchestrator",
    "imaging",
    "util",
    "validation",
    "_loading",
)
_COLORMAP_EXPORTS = ("get_colormap", "RdYlBu", "RdYlBu_r", "BuGrOr", "BuGrOr_r")
_PUBLIC_API_LOCK = threading.RLock()
_PUBLIC_API_LOADED = False

__version__ = get_versions()["version"]


def _load_public_api() -> None:
    """Hydrate the historical root exports exactly once on first use."""

    global _PUBLIC_API_LOADED, __all__
    if _PUBLIC_API_LOADED:
        return
    with _PUBLIC_API_LOCK:
        if _PUBLIC_API_LOADED:
            return
        exports = {}
        for module_name in _PUBLIC_MODULE_ORDER:
            module = importlib.import_module(f"frequensolve.{module_name}")
            exports[module_name] = (
                module._root_exports if module_name == "geometry" else module.__all__
            )
            for export_name in exports[module_name]:
                globals()[export_name] = getattr(module, export_name)

        __all__ = [
            "__version__",
            "physics",
            "presets",
            *unique_exports(
                *(exports[name] for name in _PUBLIC_EXPORT_ORDER),
                _COLORMAP_EXPORTS,
            ),
        ]
        _PUBLIC_API_LOADED = True


def __getattr__(name: str) -> Any:
    if name in ("physics", "presets"):
        return importlib.import_module(f"frequensolve.{name}")
    if name in _COLORMAP_EXPORTS:
        try:
            colormaps = importlib.import_module("frequensolve.util.colormaps")
        except ImportError as error:
            cause = error.__cause__
            if not (
                isinstance(cause, ModuleNotFoundError)
                and (cause.name or "").split(".")[0] == "matplotlib"
            ):
                raise
            from frequensolve._optional import MissingOptionalValue

            return MissingOptionalValue(name, error)

        return getattr(colormaps, name)
    _load_public_api()
    try:
        return globals()[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    _load_public_api()
    return sorted({*globals(), *__all__})
