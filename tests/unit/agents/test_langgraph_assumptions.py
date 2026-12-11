"""The LangGraph behaviours core depends on, pinned so that an upgrade changing
one of them fails here and not in a session.

- A tool exception other than bad arguments leaves the agent: the handoff turns
  it into a ``failed`` result. Bad arguments come back as an error message.
- At the step limit the agent ends with the text :data:`NEED_MORE_STEPS`: the
  handoff turns it into an ``out_of_steps`` result.
- A graph node holds its runnable in ``bound``, and the tool node lists its
  tools in ``tools_by_name``: the tool lock, the plan gate and the AQUADIF map
  find an agent's tools there.
"""

import asyncio
import itertools

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, create_react_agent

from lobster.agents.graph import NEED_MORE_STEPS, _tools_of


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, n=1):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}]
    )


@tool
def count_cells(n: int) -> str:
    """Count cells."""
    return str(n)


@tool
def break_down(modality_name: str) -> str:
    """Raise an error."""
    raise ValueError(f"cannot read {modality_name}")


def run(agent, **config):
    return asyncio.run(
        agent.ainvoke({"messages": [("user", "Your task is to go.")]}, config=config)
    )


def test_a_tool_exception_leaves_the_agent():
    model = ScriptedModel(messages=iter([call("break_down", {"modality_name": "x"})]))
    agent = create_react_agent(model, [break_down])

    with pytest.raises(ValueError, match="cannot read x"):
        run(agent)


def test_bad_arguments_come_back_as_an_error_message():
    model = ScriptedModel(
        messages=iter([call("count_cells", {"n": "many"}), AIMessage(content="Done.")])
    )
    agent = create_react_agent(model, [count_cells])

    messages = run(agent)["messages"]

    replies = [m for m in messages if isinstance(m, ToolMessage)]
    assert [r.status for r in replies] == ["error"]
    assert messages[-1].content == "Done."


def test_the_step_limit_ends_with_the_need_more_steps_text():
    endless = (call("count_cells", {"n": i}, i) for i in itertools.count())
    agent = create_react_agent(ScriptedModel(messages=endless), [count_cells])

    messages = run(agent, recursion_limit=6)["messages"]

    assert messages[-1].content == NEED_MORE_STEPS


def test_the_tool_node_is_bound_and_names_its_tools():
    agent = create_react_agent(ScriptedModel(messages=iter([])), [count_cells])

    node = agent.nodes["tools"].bound
    assert isinstance(node, ToolNode)
    assert node.tools_by_name == {"count_cells": count_cells}
    assert _tools_of(agent.with_config({"recursion_limit": 200})) == {
        "count_cells": count_cells
    }
