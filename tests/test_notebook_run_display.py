"""Notebook runs always render in the HTML run table, whether they ran or were skipped."""

import builtins
import sys
import types

import pytest

from frequensolve.orchestrator.sites.base import JobStatus, RunHandle


class ZMQInteractiveShell:
    """Stand-in for the Jupyter kernel shell detected by class name."""


class _Display:
    def __init__(self, shown):
        self.shown = shown

    def update(self, obj):
        self.shown.append(("update", obj.data))


class _Site:
    def __init__(self):
        self.ansi = []

    def _emit_status(self, status, *, force=True):
        self.ansi.append(status.state)


class _Job:
    name = "pulse"
    trace_manifest = None
    _stdout_path = None
    run_metadata = None


@pytest.fixture
def notebook(monkeypatch):
    shown = []

    def display(obj, display_id=False):
        shown.append(("display", obj.data))
        return _Display(shown)

    module = types.ModuleType("IPython.display")
    module.display = display
    module.HTML = lambda data: types.SimpleNamespace(data=data)
    monkeypatch.setitem(sys.modules, "IPython.display", module)
    monkeypatch.setattr(builtins, "get_ipython", ZMQInteractiveShell, raising=False)
    return shown


def _run(site, states):
    sequence = iter(states)
    return RunHandle(
        site=site,
        job=_Job(),
        id="local:pulse",
        mode="local",
        poll_interval=0.0,
        _status_fn=lambda run: JobStatus(
            state=next(sequence), return_code=0, job_id="local:pulse"
        ),
    )


@pytest.mark.parametrize(
    "states", [["running", "completed"], ["completed"]], ids=["running", "finished"]
)
def test_notebook_shows_one_table_however_fast_the_run_finishes(notebook, states):
    site = _Site()
    _run(site, states).wait()
    assert [kind for kind, _ in notebook][:1] == ["display"]
    assert "FrequenSolve runs" in notebook[-1][1]
    assert ">completed<" in notebook[-1][1]
    assert site.ansi == []


def test_notebook_skip_renders_the_same_table_once(notebook):
    site = _Site()
    handle = RunHandle.skipped(site, _Job(), "Run is current")
    assert notebook == [] and site.ansi == []
    assert handle.wait().status.state == "skipped"
    assert len(notebook) == 1
    kind, payload = notebook[0]
    assert kind == "display" and "FrequenSolve runs" in payload
    assert ">skipped<" in payload
    handle.wait()
    assert len(notebook) == 1


def test_terminal_skip_still_reports_at_submit_and_waits_quietly(monkeypatch, capsys):
    monkeypatch.delattr(builtins, "get_ipython", raising=False)
    site = _Site()
    handle = RunHandle.skipped(site, _Job(), "Run is current")
    assert site.ansi == ["skipped"]
    handle.wait()
    assert site.ansi == ["skipped"]
    assert capsys.readouterr().out == ""
