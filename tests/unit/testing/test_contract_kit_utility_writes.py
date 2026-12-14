"""A Utility tool that writes a workspace file, a queue entry or the metadata store
records the write as one provenance step of its own; a success reply is never empty."""

import pytest
from langchain_core.tools import tool

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.testing import ToolCase
from tests.unit.testing.test_contract_kit_agents import (
    GoodToy,
    _cells,
    _failure,
    _has,
    _install,
    _run,
    _tagged,
    stores,
)


def _write_step(name):
    return AnalysisStep(
        operation=f"toy.{name}",
        tool_name=name,
        description="workspace write (not replayed)",
        library="lobster",
        code_template=f"# {name}: workspace write, not replayed",
        imports=[],
        parameters={},
        parameter_schema={},
        exportable=False,
        replayable=False,
    )


def _writing_tools(dm):
    @tool
    def write_toy_note(text: str) -> str:
        """Write a note into the workspace."""
        (dm.workspace_path / "note.txt").write_text(text)
        return "Wrote note.txt"

    @tool
    def write_toy_note_recorded(text: str) -> str:
        """Write a note into the workspace and record the write."""
        (dm.workspace_path / "note.txt").write_text(text)
        dm.log_tool_usage(
            "write_toy_note_recorded",
            {"name": "note.txt"},
            ir=_write_step("write_toy_note_recorded"),
        )
        return "Wrote note.txt"

    @tool
    def write_toy_note_hollow(text: str) -> str:
        """Write a note into the workspace and log the call without an IR."""
        (dm.workspace_path / "note.txt").write_text(text)
        dm.log_tool_usage("write_toy_note_hollow", {"name": "note.txt"})
        return "Wrote note.txt"

    @tool
    def store_toy_result(key: str) -> str:
        """Keep a result in the metadata store for later tools."""
        dm.metadata_store[key] = {"samples": 3}
        return f"Stored '{key}'"

    @tool
    def read_toy_note() -> str:
        """Read the loaded modalities; writes nothing."""
        return ", ".join(dm.list_modalities()) or "none"

    @tool
    def touch_toy_queue() -> str:
        """Open the queue, which creates its empty file on first access."""
        (dm.workspace_path / "queue.jsonl").touch()
        return "queue ready"

    @tool
    def answer_toy_nothing(modality_name: str) -> str:
        """Return nothing on success."""
        return None

    return [
        _tagged(write_toy_note, "UTILITY", False),
        _tagged(write_toy_note_recorded, "UTILITY", False),
        _tagged(write_toy_note_hollow, "UTILITY", False),
        _tagged(store_toy_result, "UTILITY", False),
        _tagged(read_toy_note, "UTILITY", False),
        _tagged(touch_toy_queue, "UTILITY", False),
        _tagged(answer_toy_nothing, "UTILITY", False),
    ]


@pytest.fixture(autouse=True)
def writing_agent(monkeypatch):
    _install(monkeypatch, "lobster_kit_toy_writes", _writing_tools, "Use the tools.")


def _kit(*cases):
    class Writes(GoodToy):
        agent_module = "lobster_kit_toy_writes"

        def tool_cases(self):
            return list(cases)

    return Writes()


def _case(name, args):
    return ToolCase(name, args, stores("cells", _cells()), _has(""))


def test_a_utility_write_without_a_record_fails(tmp_path):
    message = _failure(
        _kit(_case("write_toy_note", {"text": "hi"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )
    assert "write_toy_note · utility write: wrote note.txt" in message
    assert "without a provenance step for 'write_toy_note' with an IR" in message


def test_a_utility_write_with_its_own_step_passes(tmp_path):
    _run(
        _kit(_case("write_toy_note_recorded", {"text": "hi"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )


def test_a_utility_write_logged_without_an_ir_fails(tmp_path):
    message = _failure(
        _kit(_case("write_toy_note_hollow", {"text": "hi"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )
    assert "write_toy_note_hollow · utility write" in message


def test_a_metadata_store_write_without_a_record_fails(tmp_path):
    message = _failure(
        _kit(_case("store_toy_result", {"key": "harmonized"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )
    assert "store_toy_result · utility write: wrote metadata_store" in message


def test_a_read_only_utility_tool_needs_no_record(tmp_path):
    _run(_kit(_case("read_toy_note", {})), "test_figure_tool_cases_hold", tmp_path)


def test_a_new_empty_file_is_not_a_write(tmp_path):
    _run(_kit(_case("touch_toy_queue", {})), "test_figure_tool_cases_hold", tmp_path)


def test_a_pending_tool_may_write_until_it_records(monkeypatch, tmp_path):
    from lobster.testing import contract_kit

    monkeypatch.setattr(
        contract_kit,
        "_PENDING_WRITE_RECORDS",
        frozenset({"write_toy_note", "write_toy_note_recorded"}),
    )
    _run(
        _kit(_case("write_toy_note", {"text": "hi"})),
        "test_figure_tool_cases_hold",
        tmp_path / "pending",
    )
    message = _failure(
        _kit(_case("write_toy_note_recorded", {"text": "hi"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )
    assert "remove 'write_toy_note_recorded' from _PENDING_WRITE_RECORDS" in message


def test_an_empty_reply_on_a_success_path_fails(tmp_path):
    message = _failure(
        _kit(_case("answer_toy_nothing", {"modality_name": "cells"})),
        "test_figure_tool_cases_hold",
        tmp_path,
    )
    assert "answer_toy_nothing · success: returned no reply" in message
