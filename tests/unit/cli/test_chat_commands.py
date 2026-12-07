from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from rich.console import Console

from lobster.cli_internal.commands.heavy import chat_commands
from lobster.core.client import AgentClient


class _QueryClient:
    def __init__(self):
        self.answers = []

    def query(self, text, stream=False):
        question = {
            "interrupt_id": "question-1",
            "data": {"component": "text_input", "fallback_prompt": "Name?"},
        }
        if stream:
            return iter(
                [
                    {"type": "content_delta", "delta": "Before question"},
                    {"type": "interrupt", **question},
                ]
            )
        return {"success": False, "interrupts": [question]}

    def resume_from_interrupt(self, response, stream=True):
        self.answers.append(response)
        yield {"type": "complete", "success": True, "response": "Finished"}


@pytest.mark.parametrize("stream", [True, False])
def test_classic_chat_prompts_and_resumes(stream):
    client = _QueryClient()
    console = Console(record=True)
    with patch("builtins.input", return_value="Alice") as prompt:
        if stream:
            result = chat_commands._display_streaming_response(client, "hello", console)
        else:
            result = chat_commands._query_classic(client, "hello")

    prompt.assert_called_once_with("\nName?: ")
    assert client.answers == [{"question-1": {"answer": "Alice"}}]
    assert result["success"] is True
    assert result["response"] == "Finished"

    if stream:
        assert "Before question" in console.export_text()


@pytest.mark.parametrize("stream", [True, False])
def test_classic_chat_cancellation_does_not_resume(stream):
    client = _QueryClient()
    with patch("builtins.input", side_effect=KeyboardInterrupt):
        if stream:
            result = chat_commands._display_streaming_response(
                client, "hello", Console()
            )
            assert result["error"] == "Interrupted by user"
        else:
            with pytest.raises(KeyboardInterrupt):
                chat_commands._query_classic(client, "hello")
    assert client.answers == []


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("questions", ["none", "one", "sequential", "parallel"])
def test_classic_chat_with_checkpointed_graph(tmp_path, stream, questions):
    """Exercise real client resume Commands and checkpoint IDs without an LLM."""
    answers = []

    def ask(question):
        answer = interrupt({"component": "text_input", "fallback_prompt": question})
        answers.append(answer)
        return {}

    builder = StateGraph(MessagesState)
    builder.add_node(
        "supervisor", lambda state: {"messages": [AIMessage(content="Finished")]}
    )
    if questions == "none":
        builder.add_edge(START, "supervisor")
    else:
        builder.add_node("first", lambda state: ask("First?"))
        builder.add_edge(START, "first")
        if questions in ("sequential", "parallel"):
            builder.add_node("second", lambda state: ask("Second?"))
            if questions == "parallel":
                builder.add_edge(START, "second")
                builder.add_edge(["first", "second"], "supervisor")
            else:
                builder.add_edge("first", "second")
                builder.add_edge("second", "supervisor")
        else:
            builder.add_edge("first", "supervisor")
    builder.add_edge("supervisor", END)
    # Production also wraps the supervisor graph in an outer StateGraph.
    outer = StateGraph(MessagesState)
    outer.add_node("supervisor", builder.compile())
    outer.add_edge(START, "supervisor")
    outer.add_edge("supervisor", END)
    graph = outer.compile(checkpointer=InMemorySaver())
    data_manager = Mock(profile_timings_enabled=False)
    data_manager.has_data.return_value = False
    with patch(
        "lobster.core.client.create_bioinformatics_graph", return_value=(graph, Mock())
    ):
        client = AgentClient(data_manager=data_manager, workspace_path=tmp_path)
    client._save_session_json = Mock(return_value=None)
    graph.stream = Mock(wraps=graph.stream)
    expected_responses = {}

    def answer_question(prompt):
        state = graph.get_state({"configurable": {"thread_id": client.session_id}})
        expected_responses.update(
            (intr.id, {"answer": intr.value["fallback_prompt"]})
            for task in state.tasks
            for intr in task.interrupts
        )
        return prompt.strip().removesuffix(":")

    with patch("builtins.input", side_effect=answer_question) as prompt:
        if stream:
            result = chat_commands._display_streaming_response(
                client, "hello", Console()
            )
        else:
            result = chat_commands._query_classic(client, "hello")

    count = {"none": 0, "one": 1, "sequential": 2, "parallel": 2}[questions]
    assert result["success"] is True, result
    assert result["response"] == "Finished"
    assert prompt.call_count == count
    assert (
        sorted(answer["answer"] for answer in answers) == ["First?", "Second?"][:count]
    )
    commands = [
        call.args[0] if call.args else call.kwargs["input"]
        for call in graph.stream.call_args_list
    ]
    resumes = [command.resume for command in commands if isinstance(command, Command)]
    assert {
        key: value for response in resumes for key, value in response.items()
    } == expected_responses
    if questions == "parallel":
        assert len(resumes) == 1
        assert len(resumes[0]) == 2
    assert not graph.get_state({"configurable": {"thread_id": client.session_id}}).next


def test_merged_helpers_are_the_shared_ones():
    """The chat loop uses the one body of each helper, as module globals."""
    from lobster.cli_internal.commands.heavy import (
        animations,
        display_helpers,
        modality_commands,
        slash_commands,
    )

    assert chat_commands._dna_helix_animation is animations._dna_helix_animation
    assert chat_commands._show_workspace_prompt is slash_commands._show_workspace_prompt
    assert chat_commands.handle_command is slash_commands.handle_command
    assert modality_commands._get_matrix_info is display_helpers._get_matrix_info


def test_workspace_prompt_prints_the_status_lines(monkeypatch, tmp_path):
    """The kept body still renders the four status lines in English."""
    from types import SimpleNamespace

    from lobster.cli_internal.commands.heavy import slash_commands

    console = Console(record=True, width=200)
    monkeypatch.setattr(slash_commands, "console", console)

    chat_commands._show_workspace_prompt(
        SimpleNamespace(workspace_path=tmp_path, provider_override=None)
    )

    printed = console.export_text()
    assert "lobster v" in printed
    assert "Compute:" in printed
    assert "Storage:" in printed
    assert "Provider:" in printed


def test_handle_command_routes_through_the_shared_executor(monkeypatch):
    """chat_commands.handle_command keeps calling the slash_commands executor."""
    from lobster.cli_internal.commands.heavy import slash_commands

    calls = []

    def fake_execute(cmd, client, original_command=None, output=None):
        calls.append((cmd, original_command))
        return None

    monkeypatch.setattr(slash_commands, "_execute_command", fake_execute)
    monkeypatch.setattr(slash_commands, "_maybe_print_timings", lambda *a, **k: None)

    chat_commands.handle_command("/help", object())

    assert calls == [("/help", "/help")]


def test_workspace_prompt_renders_the_chinese_line(monkeypatch, tmp_path):
    """The kept body keeps the whole-line zh phrase, so 'local' reads 本地."""
    from types import SimpleNamespace

    from lobster.cli_internal.commands.heavy import slash_commands
    from lobster.i18n import use_lang

    console = Console(record=True, width=200)
    monkeypatch.setattr(slash_commands, "console", console)

    with use_lang("zh"):
        chat_commands._show_workspace_prompt(
            SimpleNamespace(workspace_path=tmp_path, provider_override=None)
        )

    printed = console.export_text()
    assert "本地" in printed


def test_input_helper_is_the_slash_commands_one():
    """The classic loop uses the one get_user_input_with_editing body, as a module global."""
    from lobster.cli_internal.commands.heavy import slash_commands

    assert (
        chat_commands.get_user_input_with_editing
        is slash_commands.get_user_input_with_editing
    )


def test_input_helper_patch_in_chat_commands_namespace_is_used(monkeypatch):
    """Tests patch the name in the chat_commands namespace; the call must see it."""
    seen = []

    def fake_input(prompt_text, client=None):
        seen.append(prompt_text)
        return "hello"

    monkeypatch.setattr(chat_commands, "get_user_input_with_editing", fake_input)

    assert chat_commands.get_user_input_with_editing("Q> ", None) == "hello"
    assert seen == ["Q> "]


def test_release_floor_names_still_resolve(monkeypatch):
    """PUBLIC_SURFACE.tsv rows for this module keep resolving, warning on use."""
    from lobster.cli_internal.commands.heavy import slash_commands

    assert (
        chat_commands.PROMPT_TOOLKIT_AVAILABLE
        is slash_commands.PROMPT_TOOLKIT_AVAILABLE
    )

    # current_directory is read live from slash_commands, so a /cd shows up here.
    monkeypatch.setattr(slash_commands, "current_directory", "/tmp/after-cd")
    with pytest.warns(DeprecationWarning, match="current_directory"):
        assert chat_commands.current_directory == "/tmp/after-cd"

    # get_current_agent_name passes this module's client global through.
    seen = []

    def fake_name(client=None):
        seen.append(client)
        return "🦞 Fake"

    monkeypatch.setattr(slash_commands, "get_current_agent_name", fake_name)
    sentinel = object()
    monkeypatch.setattr(chat_commands, "client", sentinel)
    with pytest.warns(DeprecationWarning, match="get_current_agent_name"):
        assert chat_commands.get_current_agent_name() == "🦞 Fake"
    assert seen == [sentinel]

    with pytest.raises(AttributeError, match="has no attribute 'not_a_floor_name'"):
        chat_commands.not_a_floor_name
