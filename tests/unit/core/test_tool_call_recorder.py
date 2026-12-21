"""The opt-in tool-call log: one flushed JSON line at the start and one at the end
of every tool call of every agent, in the session's own folder."""

import asyncio
import json
import logging
import subprocess  # nosec B404 # the test runs fixed commands
import sys
import textwrap
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from lobster.core.export_scope import WorkspaceExportError
from lobster.core.governance.aquadif_monitor import AquadifMonitor
from lobster.testing.tool_call_recorder import (
    FILE_NAME,
    REDACTED,
    RESULT_HEAD_CHARS,
    open_tool_call_log,
)

ENV = "LOBSTER_TOOL_CALL_LOG"


class Model(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _call(name, args, call_id):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _log_path(workspace, session="s1"):
    return workspace / ".lobster" / "sessions" / session / FILE_NAME


@tool
def measure(modality_name: str, options: dict) -> str:
    """Measure a modality."""
    return f"measured {modality_name}"


measure.metadata = {"categories": ["ANALYZE"], "provenance": True}


def test_recorder_documents_clear_text_research_data_and_safe_sharing():
    from lobster.testing import tool_call_recorder

    documentation = " ".join(tool_call_recorder.__doc__.split())
    for phrase in (
        "research arguments and result heads in clear text",
        "New files use mode 0600",
        "Read the log before attaching it to a bug report",
    ):
        assert phrase in documentation


def test_start_and_end_lines_carry_the_call(tmp_path):
    recorder = open_tool_call_log(tmp_path, "s1")
    args = {"modality_name": "pbmc", "options": {"n": 3}}
    assert measure.invoke(args, config={"callbacks": [recorder]}) == "measured pbmc"
    recorder.close()

    start, end, summary = _lines(_log_path(tmp_path))
    assert start["event"] == "start" and end["event"] == "end"
    for line in (start, end):
        assert line["tool"] == "measure" and line["categories"] == ["ANALYZE"]
        assert line["agent"] == "supervisor"  # no handoff around the call
        assert line["run_id"] == start["run_id"]
    assert start["arguments"] == args
    assert end["result_head"] == "measured pbmc" and end["error"] is None
    assert end["result_chars"] == len("measured pbmc")
    assert not end["result_truncated"]
    assert isinstance(end["duration_seconds"], float) and end["duration_seconds"] >= 0
    assert summary["event"] == "session_summary" and summary["aquadif"] is None


def test_secrets_are_replaced_at_any_depth_by_key_name(tmp_path):
    @tool
    def connect(settings: dict, headers: list, keywords: str) -> dict:
        """Connect to a service."""
        return {"rows": 2, "session": {"Access_Token": "tok-out"}}  # nosec B105 # test value, not a credential

    recorder = open_tool_call_log(tmp_path, "s1")
    connect.invoke(
        {
            "settings": {
                "host": "db",
                "nested": {"API_KEY": "sk-1", "clientSecret": "c-2", "port": 5},
            },
            "headers": [{"Authorization": "Bearer b-3"}, {"user": "ann"}],
            "keywords": "single cell",
        },
        config={"callbacks": [recorder]},
    )
    recorder.close()

    text = _log_path(tmp_path).read_text()
    for secret in ("sk-1", "c-2", "Bearer b-3", "tok-out"):
        assert secret not in text
    start, end, _ = _lines(_log_path(tmp_path))
    arguments = start["arguments"]
    assert arguments["settings"]["nested"] == {
        "API_KEY": REDACTED,
        "clientSecret": REDACTED,
        "port": 5,
    }
    assert arguments["settings"]["host"] == "db"
    assert arguments["headers"] == [{"Authorization": REDACTED}, {"user": "ann"}]
    assert arguments["keywords"] == "single cell"  # a word, not a key
    assert json.loads(end["result_head"]) == {
        "rows": 2,
        "session": {"Access_Token": REDACTED},
    }


@pytest.mark.parametrize(
    "input_str, expected",
    [
        ('{"api_key":"SECRET"}', {"api_key": REDACTED}),
        (
            '{"items":[{"access_token":"SECRET"}],"n":2}',
            {"items": [{"access_token": REDACTED}], "n": 2},
        ),
    ],
)
def test_json_input_string_is_redacted_when_inputs_are_absent(
    tmp_path, input_str, expected
):
    recorder = open_tool_call_log(tmp_path, "s1")
    recorder.on_tool_start({"name": "fetch"}, input_str, run_id=uuid4(), inputs=None)
    recorder.close()
    path = _log_path(tmp_path)
    assert "SECRET" not in path.read_text()
    start, _ = _lines(path)
    assert start["arguments"] == expected


@pytest.mark.parametrize(
    "input_str", ["not JSON SECRET", "{'api_key':'SECRET'}", "SECRET" + "x" * 9000]
)
def test_unparseable_input_string_records_only_length_and_note(tmp_path, input_str):
    recorder = open_tool_call_log(tmp_path, "s1")
    recorder.on_tool_start({"name": "fetch"}, input_str, run_id=uuid4(), inputs=None)
    recorder.close()
    path = _log_path(tmp_path)
    assert "SECRET" not in path.read_text()
    start, _ = _lines(path)
    assert start["arguments"] is None
    assert start["arguments_chars"] == len(input_str)
    assert start["arguments_note"] == "Input is not valid JSON; text omitted."
    assert "arguments_head" not in start


def test_only_the_head_of_a_long_result_is_written(tmp_path):
    long = "x" * (RESULT_HEAD_CHARS * 10) + "TAIL"

    @tool
    def dump() -> str:
        """Return a long text."""
        return long

    recorder = open_tool_call_log(tmp_path, "s1")
    assert dump.invoke({}, config={"callbacks": [recorder]}) == long
    recorder.close()

    _, end, _ = _lines(_log_path(tmp_path))
    assert end["result_head"] == long[:RESULT_HEAD_CHARS]
    assert end["result_chars"] == len(long) and end["result_truncated"]
    assert "TAIL" not in _log_path(tmp_path).read_text()


def test_a_raised_error_is_recorded_on_the_end_line(tmp_path):
    @tool
    def explode() -> str:
        """Fail."""
        raise RuntimeError("disk is full")

    recorder = open_tool_call_log(tmp_path, "s1")
    with pytest.raises(RuntimeError):
        explode.invoke({}, config={"callbacks": [recorder]})
    recorder.close()

    _, end, _ = _lines(_log_path(tmp_path))
    assert end["event"] == "end" and end["result_head"] is None
    assert end["error"] == "RuntimeError: disk is full"


@pytest.mark.parametrize("channel", ["result", "error", "error_reply"])
@pytest.mark.parametrize("long", [False, True])
def test_query_credentials_are_masked_in_result_and_error_heads(
    tmp_path, channel, long
):
    text = "https://example.test/data?api_key="
    if long:
        text = "x" * (RESULT_HEAD_CHARS - len(text) - 40) + text
    text += "SECRET" * (20 if long else 1) + "&db=gds"
    run_id = uuid4()
    recorder = open_tool_call_log(tmp_path, "s1")
    recorder.on_tool_start({"name": "fetch"}, "{}", run_id=run_id, inputs={})
    if channel == "error":
        recorder.on_tool_error(RuntimeError(text), run_id=run_id)
    else:
        output = (
            ToolMessage(content=text, tool_call_id="call", status="error")
            if channel == "error_reply"
            else text
        )
        recorder.on_tool_end(output, run_id=run_id)
    recorder.close()
    path = _log_path(tmp_path)
    assert "SECRET" not in path.read_text()
    _, end, _ = _lines(path)
    field = "error" if channel == "error" else "result_head"
    assert "api_key=***&db=gds" in end[field]
    if channel == "error_reply":
        assert "api_key=***&db=gds" in end["error"]


def test_each_line_is_on_disk_when_the_process_is_killed_in_a_tool(tmp_path):
    script = textwrap.dedent("""
        import sys, time
        from langchain_core.tools import tool
        from lobster.testing.tool_call_recorder import open_tool_call_log

        @tool
        def wait_forever(minutes: int) -> str:
            \"\"\"Wait.\"\"\"
            print("in tool", flush=True)
            time.sleep(600)
            return "never"

        recorder = open_tool_call_log(sys.argv[1], "killed")
        wait_forever.invoke({"minutes": 9}, config={"callbacks": [recorder]})
        """)
    process = subprocess.Popen(  # nosec B603 # fixed argument list, no shell
        [sys.executable, "-c", script, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "in tool"
        process.kill()
        process.wait(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
    [start] = _lines(_log_path(tmp_path, "killed"))
    assert start["event"] == "start" and start["tool"] == "wait_forever"
    assert start["arguments"] == {"minutes": 9}


def test_a_child_agents_tool_call_is_in_the_file(tmp_path):
    from lobster.agents.graph import _create_agent_tool, _create_lazy_delegation_tool

    @tool
    def child_count(n: int) -> str:
        """Count in the child."""
        return f"counted {n}"

    child_count.metadata = {"categories": ["ANALYZE"], "provenance": True}
    agents = {}
    agents["child_expert"] = create_react_agent(
        Model(
            responses=[_call("child_count", {"n": 4}, "c1"), AIMessage("child done")]
        ),
        [child_count],
        name="child_expert",
    )
    delegate = _create_lazy_delegation_tool("child_expert", agents, "Counts.")
    parent = create_react_agent(
        Model(
            responses=[
                _call("handoff_to_child_expert", {"task_description": "count"}, "p1"),
                AIMessage("parent done"),
            ]
        ),
        [delegate],
        name="parent_expert",
    )
    handoff = _create_agent_tool(
        "parent_expert", parent, "handoff_to_parent_expert", "Parent."
    )
    supervisor = create_react_agent(
        Model(
            responses=[
                _call("handoff_to_parent_expert", {"task_description": "go"}, "s1"),
                AIMessage("all done"),
            ]
        ),
        [handoff],
    )
    recorder = open_tool_call_log(tmp_path, "s1")
    asyncio.run(
        supervisor.ainvoke(
            {"messages": [{"role": "user", "content": "count"}]},
            config={"callbacks": [recorder]},
        )
    )
    recorder.close()

    calls = [
        (line["event"], line["agent"], line["tool"])
        for line in _lines(_log_path(tmp_path))
        if line["event"] != "session_summary"
    ]
    assert calls == [
        ("start", "supervisor", "handoff_to_parent_expert"),
        ("start", "parent_expert", "handoff_to_child_expert"),
        ("start", "child_expert", "child_count"),
        ("end", "child_expert", "child_count"),
        ("end", "parent_expert", "handoff_to_child_expert"),
        ("end", "supervisor", "handoff_to_parent_expert"),
    ]
    [child_start] = [
        line
        for line in _lines(_log_path(tmp_path))
        if line.get("tool") == "child_count" and line["event"] == "start"
    ]
    assert child_start["categories"] == ["ANALYZE"]
    assert child_start["arguments"] == {"n": 4}


def test_session_end_writes_the_aquadif_summary_once(tmp_path):
    monitor = AquadifMonitor(
        tool_metadata_map={"measure": {"categories": ["ANALYZE"], "provenance": True}}
    )
    recorder = open_tool_call_log(tmp_path, "s1", monitor=monitor)
    monitor.record_tool_invocation(tool_name="measure", current_agent="supervisor")
    recorder.close()
    recorder.close()
    [summary] = _lines(_log_path(tmp_path))
    assert summary["event"] == "session_summary"
    assert summary["aquadif"] == json.loads(
        json.dumps(monitor.get_session_summary(), default=str)
    )
    assert summary["aquadif"]["category_distribution"] == {"ANALYZE": 1}


def test_a_failing_write_never_changes_the_tool_result(tmp_path, caplog):
    recorder = open_tool_call_log(tmp_path, "s1")

    class Broken:
        def write(self, text):
            raise OSError("no space left")

        def flush(self):
            pass

        def close(self):
            pass

    recorder._file = Broken()
    caplog.set_level(logging.WARNING)
    args = {"modality_name": "pbmc", "options": {}}
    assert measure.invoke(args, config={"callbacks": [recorder]}) == "measured pbmc"
    recorder.close()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "tool-call log" in warnings[0].getMessage()


@pytest.mark.parametrize(
    "session",
    ["../../outside", "../sibling", "..", ".", "a/b", "/abs/elsewhere", "bad\x00name"],
)
def test_a_session_name_cannot_lead_out_of_the_sessions_folder(tmp_path, session):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError):
        open_tool_call_log(workspace, session)
    assert not list(tmp_path.rglob(FILE_NAME))


def test_a_linked_session_folder_that_leads_out_is_refused(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    sessions = workspace / ".lobster" / "sessions"
    sessions.mkdir(parents=True)
    outside.mkdir()
    (sessions / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(WorkspaceExportError):
        open_tool_call_log(workspace, "linked")
    assert not list(outside.iterdir())


# The client attaches the recorder only when LOBSTER_TOOL_CALL_LOG=1.


@pytest.fixture
def builds(monkeypatch):
    from lobster.core import client as client_module

    seen = []

    def build(**options):
        seen.append(options)
        return object(), {}

    monkeypatch.setattr(client_module, "create_bioinformatics_graph", build)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-key")
    return seen


def _recorders(callbacks):
    from lobster.testing.tool_call_recorder import ToolCallRecorder

    return [c for c in callbacks if isinstance(c, ToolCallRecorder)]


@pytest.mark.parametrize("value", [None, "0", "true", ""])
def test_the_client_writes_nothing_unless_switched_on(
    builds, monkeypatch, tmp_path, value
):
    from lobster.core.client import AgentClient

    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    client = AgentClient(
        workspace_path=tmp_path, session_id="quiet", provider_override="bedrock"
    )
    assert client.tool_call_recorder is None
    assert not _recorders(builds[-1]["callback_handler"])
    assert not list(tmp_path.rglob(FILE_NAME))


def test_the_client_attaches_the_recorder_in_its_session_folder(
    builds, monkeypatch, tmp_path
):
    from lobster.core.client import AgentClient

    monkeypatch.setenv(ENV, "1")
    client = AgentClient(
        workspace_path=tmp_path, session_id="logged", provider_override="bedrock"
    )
    [recorder] = _recorders(builds[-1]["callback_handler"])
    assert recorder is client.tool_call_recorder
    assert recorder.monitor is client.aquadif_monitor
    measure.invoke(
        {"modality_name": "pbmc", "options": {}},
        config={"callbacks": builds[-1]["callback_handler"]},
    )
    path = _log_path(tmp_path.resolve(), "logged")
    assert recorder.path == path
    assert [line["event"] for line in _lines(path)] == ["start", "end"]
    recorder.close()


def test_a_refused_log_file_leaves_the_client_running(
    builds, monkeypatch, tmp_path, caplog
):
    from lobster.core.client import AgentClient

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    sessions = workspace / ".lobster" / "sessions"
    sessions.mkdir(parents=True)
    outside.mkdir()
    (sessions / "linked").mkdir()
    outside_file = outside / "existing.jsonl"
    outside_file.write_text("unchanged")
    (sessions / "linked" / FILE_NAME).symlink_to(outside_file)
    monkeypatch.setenv(ENV, "1")
    caplog.set_level(logging.WARNING)
    client = AgentClient(
        workspace_path=workspace, session_id="linked", provider_override="bedrock"
    )
    assert client.tool_call_recorder is None
    assert not _recorders(builds[-1]["callback_handler"])
    assert outside_file.read_text() == "unchanged"
    assert _log_path(workspace, "linked").is_symlink()
    assert any("tool-call log" in r.getMessage() for r in caplog.records)
