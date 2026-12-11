"""apply_tool_contract: every way a tool call goes wrong ends in the one error reply."""

import asyncio
import logging
from typing import Annotated

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command

from lobster.core.exceptions import InferenceRefused
from lobster.core.tool_contract.apply import apply_tool_contract, has_tool_contract
from lobster.core.tool_contract.errors import require_modality
from lobster.core.tool_contract.protocol import (
    FAILED,
    FAILURE_NEXT_STEP,
    REFUSED,
    parse_tool_error,
)


def _call(tool_, args, call_id="call_1"):
    """Invoke as a graph tool call; returns the ToolMessage."""
    message = {"type": "tool_call", "id": call_id, "name": tool_.name, "args": args}
    if getattr(tool_, "coroutine", None) is not None:
        return asyncio.run(tool_.ainvoke(message))
    return tool_.invoke(message)


def _make_tools():
    loaded = {"cells": "adata"}

    class _DM:
        def list_modalities(self):
            return list(loaded)

        def get_modality(self, name):
            return loaded[name]

    @tool
    def guarded(modality_name: str) -> str:
        """Use a modality."""
        require_modality(_DM(), modality_name)
        return "ok"

    @tool
    def broken(modality_name: str, n: int = 1) -> str:
        """Raise an unexpected error."""
        raise KeyError("leiden")

    @tool
    async def broken_async(modality_name: str) -> str:
        """Raise an unexpected error in a coroutine."""
        raise RuntimeError("async boom")

    return guarded, broken, broken_async


def test_a_refusal_becomes_an_error_message_with_the_refused_shape():
    guarded, _, _ = _make_tools()
    apply_tool_contract(guarded)
    message = _call(guarded, {"modality_name": "nope"})
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    reply = parse_tool_error(message.content)
    assert reply.kind == REFUSED
    assert reply.valid_values == ("cells",)
    assert _call(guarded, {"modality_name": "cells"}).content == "ok"


def test_an_unexpected_exception_is_logged_and_becomes_a_failure(caplog):
    _, broken, _ = _make_tools()
    apply_tool_contract(broken)
    with caplog.at_level(logging.ERROR, logger="lobster.core.tool_contract.apply"):
        message = _call(broken, {"modality_name": "cells"})
    assert message.status == "error"
    reply = parse_tool_error(message.content)
    assert reply.kind == FAILED
    assert reply.what == "broken did not finish"
    assert reply.why == "KeyError: 'leiden'"
    assert reply.next_step == FAILURE_NEXT_STEP
    assert "Traceback" not in message.content
    records = [r for r in caplog.records if r.exc_info]
    assert records and isinstance(records[0].exc_info[1], KeyError)


def test_a_coroutine_tool_gets_the_same_reply():
    _, _, broken_async = _make_tools()
    apply_tool_contract(broken_async)
    message = _call(broken_async, {"modality_name": "cells"})
    assert message.status == "error"
    assert parse_tool_error(message.content).why == "RuntimeError: async boom"


def test_bad_arguments_become_a_refusal_that_names_the_fields():
    _, broken, _ = _make_tools()
    apply_tool_contract(broken)
    message = _call(broken, {"n": "many"})
    assert message.status == "error"
    reply = parse_tool_error(message.content)
    assert reply.kind == REFUSED
    assert reply.what == "invalid arguments for broken"
    assert "modality_name" in reply.why and "n:" in reply.why
    assert reply.next_step.endswith("modality_name, n.")


def test_inside_a_tool_node_the_error_is_a_message_not_an_exception():
    from langgraph.graph import START, MessagesState, StateGraph

    guarded, broken, _ = _make_tools()
    node = ToolNode([apply_tool_contract(guarded), apply_tool_contract(broken)])
    graph = StateGraph(MessagesState)
    graph.add_node("tools", node)
    graph.add_edge(START, "tools")
    calls = [
        {"name": "guarded", "args": {"modality_name": "nope"}, "id": "1"},
        {"name": "broken", "args": {"modality_name": "cells"}, "id": "2"},
        {"name": "broken", "args": {}, "id": "3"},
    ]
    out = graph.compile().invoke({"messages": [AIMessage("", tool_calls=calls)]})
    out = {"messages": out["messages"][1:]}
    kinds = [parse_tool_error(m.content).kind for m in out["messages"]]
    assert kinds == [REFUSED, FAILED, REFUSED]
    assert {m.status for m in out["messages"]} == {"error"}


def test_interrupts_and_inference_refusals_pass_through():
    @tool
    def interrupts(x: int) -> str:
        """Pause the graph."""
        raise GraphInterrupt(())

    @tool
    def refused(x: int) -> str:
        """Hit an inference refusal inside a wrapper."""
        try:
            raise InferenceRefused("budget")
        except InferenceRefused as error:
            raise RuntimeError("wrapped") from error

    apply_tool_contract(interrupts)
    apply_tool_contract(refused)
    with pytest.raises(GraphInterrupt):
        _call(interrupts, {"x": 1})
    with pytest.raises(InferenceRefused):
        _call(refused, {"x": 1})


def test_applying_twice_changes_nothing():
    _, broken, _ = _make_tools()
    apply_tool_contract(broken)
    func, handler = broken.func, broken.handle_validation_error
    assert has_tool_contract(broken)
    apply_tool_contract(broken)
    assert broken.func is func and broken.handle_validation_error is handler
    assert broken.func.__wrapped__.__name__ == "broken"
    assert not hasattr(broken.func.__wrapped__, "__wrapped__")


def test_the_argument_schema_is_kept():
    _, broken, _ = _make_tools()
    before = (broken.args, broken.tool_call_schema.model_json_schema())
    apply_tool_contract(broken)
    assert (broken.args, broken.tool_call_schema.model_json_schema()) == before


def test_injected_arguments_still_arrive():
    seen = {}

    @tool
    def injected(
        x: int,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
        config: RunnableConfig,
    ) -> str:
        """Record what was injected."""
        seen.update(call=tool_call_id, state=state, tags=config.get("tags"))
        return "ok"

    schema_before = injected.tool_call_schema.model_json_schema()
    apply_tool_contract(injected)
    assert injected.tool_call_schema.model_json_schema() == schema_before
    message = {
        "type": "tool_call",
        "id": "call_7",
        "name": "injected",
        "args": {"x": 1, "state": {"messages": []}},
    }
    assert injected.invoke(message, config={"tags": ["t"]}).content == "ok"
    assert seen == {"call": "call_7", "state": {"messages": []}, "tags": ["t"]}

    bad = dict(message, args={"x": "one", "state": {"messages": []}})
    reply = parse_tool_error(injected.invoke(bad).content)
    assert "x" in reply.why and "state" not in reply.why


def test_content_and_artifact_returns_are_kept():
    @tool(response_format="content_and_artifact")
    def with_artifact(x: int) -> tuple:
        """Return text and an artifact."""
        return f"x={x}", {"x": x}

    apply_tool_contract(with_artifact)
    message = _call(with_artifact, {"x": 2})
    assert (message.content, message.artifact, message.status) == (
        "x=2",
        {"x": 2},
        "success",
    )


def test_a_tool_that_returns_a_command_is_left_alone():
    @tool
    def commands(x: int, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Update the graph state."""
        return Command(update={"messages": []})

    func = commands.func
    apply_tool_contract(commands)
    assert commands.func is func
    assert commands.handle_tool_error is False
    assert not has_tool_contract(commands)
