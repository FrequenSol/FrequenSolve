"""A progress group shows a workflow's runs in one notebook display."""

from types import SimpleNamespace

import pytest

import frequensolve.orchestrator.utils.progress as progress
from frequensolve.orchestrator.sites.base import JobStatus, RunHandle
from frequensolve.orchestrator.utils.progress import ProgressGroup, RunMonitor

display_module = pytest.importorskip("IPython.display")


class FakeDisplay:
    """Record notebook displays: each call is a new output, update replaces it."""

    def __init__(self):
        self.outputs = []

    def __call__(self, payload, display_id=False):
        self.outputs.append(payload)
        index = len(self.outputs) - 1
        outputs = self.outputs

        class Handle:
            def update(self, new_payload):
                outputs[index] = new_payload

        return Handle()


@pytest.fixture
def notebook(monkeypatch):
    shown = FakeDisplay()
    monkeypatch.setattr(display_module, "display", shown)
    monkeypatch.setattr(display_module, "HTML", lambda text: text)
    cell = SimpleNamespace(number=1)
    monkeypatch.setattr(progress, "_notebook_cell", lambda: cell.number)
    return SimpleNamespace(shown=shown, cell=cell)


def _run(name, state="completed"):
    return RunHandle(
        site=SimpleNamespace(),
        job=SimpleNamespace(name=name),
        id=name,
        poll_interval=0.0,
        check=False,
        _status_fn=lambda run: JobStatus(state=state, return_code=0),
    )


def _wait(name, state="completed"):
    RunMonitor([_run(name, state)], is_notebook=True).wait(
        poll_interval=0.0, check=False
    )


def test_each_wait_adds_a_display_without_a_group(notebook):
    _wait("first")
    _wait("second")

    assert len(notebook.shown.outputs) == 2


def test_waits_in_a_group_share_one_display_per_cell(notebook):
    group = ProgressGroup("FWI")
    for name in ["linearize_0001", "gradient_0002"]:
        with group:
            _wait(name)
    with group:
        _wait("linearize_0003", state="failed")

    (display,) = notebook.shown.outputs
    assert "FWI" in display and "linearize_0003" in display
    assert "gradient_0002" not in display
    assert "2 earlier runs: 2 completed" in display

    # A later cell gets its own display, counting only its own runs.
    notebook.cell.number = 2
    with group:
        _wait("gradient_0004")

    assert len(notebook.shown.outputs) == 2
    assert "earlier" not in notebook.shown.outputs[1]
    assert "gradient_0004" in notebook.shown.outputs[1]


def test_group_is_inactive_after_its_block(notebook):
    with ProgressGroup():
        _wait("inside")
    _wait("outside")

    assert len(notebook.shown.outputs) == 2


def test_imaging_backend_groups_its_jobs(tmp_path):
    from frequensolve.imaging._backend import Backend

    backend = Backend(SimpleNamespace(), tmp_path, prefix="fwi")

    assert isinstance(backend.progress, ProgressGroup)
    assert backend.progress.label == "FrequenSolve runs: fwi"
