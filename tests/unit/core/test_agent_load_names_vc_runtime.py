"""An agent that fails to load because the Visual C++ runtime is missing says so in one line.

On a clean Windows, Numba cannot load MSVCP140.dll, so the single-cell agents
fail with a long "DLL load failed" block, and the graph advised installing a
package that is already installed. The warning now names the runtime and its
link; the whole block stays at debug level.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import lobster.agents.graph as graph
from lobster.cli_internal import windows_runtime as wr
from lobster.core import component_registry as cr

NUMBA_BLOCK = (
    "Numba could not be imported. The original error was:\n"
    "DLL load failed while importing _typeconv: The specified module could not be found."
)


class Log:
    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda message, *args, **kwargs: self.records.append((level, message))

    def at(self, level):
        return [message for lvl, message in self.records if lvl == level]


@pytest.fixture
def windows_without_runtime(monkeypatch):
    def load(name):
        raise OSError("[WinError 126] The specified module could not be found")

    monkeypatch.setattr(wr.sys, "platform", "win32")
    monkeypatch.setattr(wr.ctypes, "CDLL", load)


def _registry_load(monkeypatch, error):
    log = Log()
    monkeypatch.setattr(cr, "logger", log)
    entry = SimpleNamespace(
        name="transcriptomics_expert",
        value="lobster.agents.transcriptomics.transcriptomics_expert:AGENT_CONFIG",
        dist=SimpleNamespace(name="lobster-ai"),
    )

    def fail():
        raise error

    entry.load = fail
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [entry] if group == "lobster.agents" else [],
    )
    registry = cr.ComponentRegistry()
    registry._load_entry_point_group("lobster.agents", {})
    return log, registry


def test_the_registry_names_the_runtime_instead_of_the_numba_block(
    monkeypatch, windows_without_runtime
):
    log, registry = _registry_load(monkeypatch, ImportError(NUMBA_BLOCK))
    assert log.at("warning") == [
        "Failed to load lobster.agents 'transcriptomics_expert': "
        + wr.vc_runtime_message()
    ]
    assert any("DLL load failed" in message for message in log.at("debug"))
    failed = registry.get_failed_entry_points()
    assert "DLL load failed" in failed[("lobster.agents", "transcriptomics_expert")]


def test_a_dll_failure_with_the_runtime_present_keeps_its_own_text(monkeypatch):
    monkeypatch.setattr(wr.sys, "platform", "win32")
    monkeypatch.setattr(wr.ctypes, "CDLL", lambda name: object())
    log, _ = _registry_load(monkeypatch, ImportError(NUMBA_BLOCK))
    assert log.at("warning") == [
        f"Failed to load lobster.agents 'transcriptomics_expert': {NUMBA_BLOCK}"
    ]


def _single_pass(monkeypatch, error):
    log = Log()
    monkeypatch.setattr(graph, "logger", log)

    def import_factory(_path):
        raise error

    monkeypatch.setattr(graph, "import_agent_factory", import_factory)
    config = SimpleNamespace(
        name="transcriptomics_expert",
        display_name="Transcriptomics Expert",
        description="",
        factory_function="unused.factory",
        child_agents=[],
    )
    left = graph._create_agents_single_pass(
        {"transcriptomics_expert": config},
        {},
        None,
        None,
        None,
        "free",
        None,
        None,
        None,
    )
    assert left == {}
    return log


def test_the_graph_names_the_runtime_and_gives_no_install_advice(
    monkeypatch, windows_without_runtime
):
    log = _single_pass(monkeypatch, ImportError(NUMBA_BLOCK))
    warnings = "\n".join(log.at("warning"))
    assert wr.vc_runtime_message() in warnings
    assert "DLL load failed" not in warnings
    assert "Install missing packages" not in warnings
    assert any("DLL load failed" in message for message in log.at("debug"))


def test_a_missing_package_still_gets_its_install_command(
    monkeypatch, windows_without_runtime
):
    log = _single_pass(monkeypatch, ModuleNotFoundError("No module named 'scanpy'"))
    warnings = "\n".join(log.at("warning"))
    assert "No module named 'scanpy'" in warnings
    assert "Install missing packages" in warnings
    assert "lobster-transcriptomics" in warnings
