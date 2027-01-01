"""Shared test environment and deterministic Hypothesis profiles."""

import os
import re
import sys
from pathlib import Path

import pytest

# Dask's local dashboard imports Jupyter in both the scheduler and worker processes.
os.environ.setdefault("JUPYTER_PLATFORM_DIRS", "1")


def _use_installed_solver():
    """Give every solver-backed test the installation the release image names.

    The image sets only FS_SOLVER_PATH and LOCAL_SOLVER_EXECUTABLE. Without the
    per-dimension variables, tests that need one of them would silently skip.
    """
    root = os.environ.get("FS_SOLVER_PATH")
    if not root:
        return
    for name, binary in {
        "FS_SAUCE_EXECUTABLE": "fs2d",
        "FS_SAUCE_EXECUTABLE_3D": "fs3d",
        "FS_TEST_TRANSIENT_EXECUTABLE": "fs2d",
        "FS_CURVATURE_SOLVER": "fs2d",
    }.items():
        path = Path(root).expanduser() / binary
        if path.is_file() and os.access(path, os.X_OK):
            os.environ.setdefault(name, str(path))


_use_installed_solver()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Run ``long`` tests only when the marker expression names them."""
    if re.search(r"\blong\b", config.option.markexpr or ""):
        return
    long = [item for item in items if item.get_closest_marker("long")]
    if long:
        config.hook.pytest_deselected(items=long)
        items[:] = [item for item in items if not item.get_closest_marker("long")]


@pytest.fixture
def rwi_enabled(monkeypatch):
    """Switch on the disabled RWI implementation so its tests keep running."""
    import frequensolve.imaging.rwi as rwi

    monkeypatch.setattr(rwi, "_ENABLED", True)


@pytest.fixture(autouse=True)
def close_test_figures():
    """Release figures created by this test without importing optional plotting."""
    pyplot = sys.modules.get("matplotlib.pyplot")
    original = set(pyplot.get_fignums()) if pyplot is not None else set()
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        for number in set(pyplot.get_fignums()) - original:
            pyplot.close(number)


try:
    from hypothesis import HealthCheck, settings
except ModuleNotFoundError:
    # Installed-package contracts intentionally omit development dependencies.
    pass
else:
    settings.register_profile(
        "pr",
        max_examples=50,
        deadline=500,
        derandomize=True,
        suppress_health_check=(HealthCheck.too_slow,),
    )
    settings.register_profile(
        "campaign",
        max_examples=500,
        deadline=1000,
        suppress_health_check=(HealthCheck.too_slow,),
    )
    settings.load_profile(os.environ.get("FREQUENSOLVE_HYPOTHESIS_PROFILE", "pr"))
