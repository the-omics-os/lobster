"""A handoff says how it ended, carries what Lobster knows of the data, and
reaches children through their routing description."""

import asyncio
import itertools

import anndata as ad
import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from lobster.agents import graph
from lobster.agents.artifact_manifest import MANIFEST_ENV_VAR, MANIFEST_OPEN
from lobster.agents.graph import (
    HANDOFF_FAILED,
    HANDOFF_NO_TEXT,
    HANDOFF_OK,
    HANDOFF_OUT_OF_STEPS,
    HANDOFF_STATUS_PREFIX,
    HandoffResult,
    _build_supervisor_tools,
    _create_agents_single_pass,
    _invoke_and_store,
    _one_tool_at_a_time,
    _run_handoff,
)
from lobster.agents.supervisor import _supervisor_accessible_agents
from lobster.config.agent_registry import (
    AgentRegistryConfig,
    get_valid_handoffs,
    get_worker_agents,
)
from lobster.config.aquadif import AquadifCategory
from lobster.core.runtime.data_manager import DataManagerV2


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
    raise ValueError(f"cannot read {modality_name}\nsecond line")


class RecordingAgent:
    """An agent that runs ``act`` and answers ``reply``."""

    def __init__(self, reply="Clustered.", act=None):
        self.reply, self.act, self.inputs = reply, act, []

    async def ainvoke(self, inputs, config=None):
        self.inputs.append(inputs["messages"][0]["content"])
        if self.act:
            self.act()
        return {"messages": [AIMessage(content=self.reply)]}


def handoff(agent, task="Your task is to go.", store=None, data_manager=None):
    return asyncio.run(_run_handoff(agent, "toy_expert", task, store, data_manager))


@pytest.fixture
def data_manager(tmp_path, monkeypatch):
    monkeypatch.setenv(MANIFEST_ENV_VAR, "1")
    return DataManagerV2(workspace_path=tmp_path)


def test_an_ok_reply_is_the_agent_text_and_is_stored():
    store = graph.InMemoryStore()

    result = handoff(RecordingAgent(), store=store)

    assert result.status == HANDOFF_OK
    assert result.text.startswith("Clustered.\n\n[store_key=")
    assert result.render() == result.text


def test_an_exception_in_a_tool_is_a_failed_result_naming_tool_and_type():
    model = ScriptedModel(messages=iter([call("break_down", {"modality_name": "x"})]))
    expert = create_react_agent(model, [break_down], name="toy_expert")
    _one_tool_at_a_time(expert)
    store = graph.InMemoryStore()

    result = handoff(expert, store=store)

    assert result.status == HANDOFF_FAILED
    assert "toy_expert stopped in its tool break_down" in result.text
    assert "ValueError: cannot read x" in result.text
    assert "second line" not in result.text
    assert result.render().startswith(f"{HANDOFF_STATUS_PREFIX}{HANDOFF_FAILED}\n")
    assert store.search(()) == []


def test_the_step_limit_is_an_out_of_steps_result():
    endless = (call("count_cells", {"n": i}, i) for i in itertools.count())
    expert = create_react_agent(ScriptedModel(messages=endless), [count_cells])

    result = handoff(expert.with_config({"recursion_limit": 6}))

    assert result.status == HANDOFF_OUT_OF_STEPS
    assert "step limit" in result.text


def test_no_text_still_reports_what_the_agent_wrote(data_manager):
    def write():
        data_manager.store_modality("pbmc_qc", ad.AnnData(np.ones((4, 3))))

    result = handoff(RecordingAgent(reply="", act=write), data_manager=data_manager)

    assert result.status == HANDOFF_NO_TEXT
    assert MANIFEST_OPEN in result.text and "pbmc_qc" in result.text
    rendered = asyncio.run(
        _invoke_and_store(RecordingAgent(reply=""), "toy_expert", "t", None)
    )
    assert rendered == (
        f"{HANDOFF_STATUS_PREFIX}{HANDOFF_NO_TEXT}\n"
        "Agent toy_expert returned no text response."
    )


def test_the_agent_gets_the_named_modality_and_its_steps(data_manager, monkeypatch):
    dm = data_manager
    dm.store_modality("pbmc", ad.AnnData(np.ones((5, 3))))
    dm.log_tool_usage(
        "load_modality", {"modality_name": "pbmc"}, agent="data_expert_agent"
    )
    dm.store_modality("pbmc_norm", ad.AnnData(np.ones((5, 3))), parent_name="pbmc")
    dm.log_tool_usage(
        "normalize", {"modality_name": "pbmc", "target_sum": 10000}, agent="expert"
    )
    dm.store_modality("other", ad.AnnData(np.ones((2, 2))))
    dm.log_tool_usage("assess_quality", {"modality_name": "other"}, agent="expert")
    monkeypatch.setattr(dm, "get_modality", lambda name: pytest.fail("loaded"))
    agent = RecordingAgent()

    handoff(agent, task="Your task is to cluster pbmc_norm.", data_manager=dm)

    message = agent.inputs[0]
    date_line, packet, task = message.split("\n\n")
    assert date_line.startswith("Today's date is")
    assert task == "Your task is to cluster pbmc_norm."
    assert packet.splitlines() == [
        "<Context from Lobster>",
        "Modality 'pbmc_norm': 5 obs x 3 vars.",
        "Steps already logged for it, oldest first:",
        "- load_modality(modality_name='pbmc') by data_expert_agent",
        "- normalize(modality_name='pbmc', target_sum='10000') by expert",
        "</Context from Lobster>",
    ]
    assert not any(c.value in packet for c in AquadifCategory)


def test_a_task_naming_no_modality_gets_no_packet(data_manager):
    data_manager.store_modality("pbmc", ad.AnnData(np.ones((5, 3))))
    agent = RecordingAgent()

    handoff(agent, task="Your task is to search PubMed.", data_manager=data_manager)

    assert "<Context from Lobster>" not in agent.inputs[0]


def _config(name, **kwargs):
    return AgentRegistryConfig(
        name=name,
        display_name=name.title(),
        description=f"{name} description",
        factory_function=f"toy.{name}",
        **kwargs,
    )


def test_children_get_their_routing_description_and_stay_reachable(
    data_manager, monkeypatch
):
    workers = {
        "toy_parent": _config(
            "toy_parent",
            handoff_tool_name="handoff_to_toy_parent",
            child_agents=["toy_child"],
        ),
        "toy_child": _config(
            "toy_child",
            handoff_tool_name="ask_toy_child",
            handoff_tool_description="Assign toy child tasks: counting.",
            supervisor_accessible=True,
        ),
    }
    seen = {}

    def factory(data_manager, callback_handler, agent_name, delegation_tools=None):
        seen[agent_name] = delegation_tools
        return create_react_agent(
            ScriptedModel(messages=iter([])), [count_cells], name=agent_name
        )

    monkeypatch.setattr(graph, "import_agent_factory", lambda path: factory)
    created = {}

    _create_agents_single_pass(
        workers, created, data_manager, None, None, "enterprise", None, None, None
    )
    tools, accessible = _build_supervisor_tools(
        workers, created, {"toy_child"}, data_manager, None, interactive=False
    )

    (child_tool,) = seen["toy_parent"]
    assert child_tool.name == "handoff_to_toy_child"
    assert child_tool.description == (
        "Delegate task to toy_child. Assign toy child tasks: counting."
    )
    assert accessible == ["toy_parent", "toy_child"]
    assert {"handoff_to_toy_parent", "ask_toy_child"} <= {t.name for t in tools}


def test_graph_prompt_and_handoff_check_agree_on_who_is_reachable(data_manager):
    workers = get_worker_agents()
    children = {c for config in workers.values() for c in config.child_agents or ()}

    _, in_graph = _build_supervisor_tools(
        workers, dict.fromkeys(workers), children, data_manager, None, interactive=False
    )
    in_prompt = {config.name for config in _supervisor_accessible_agents(list(workers))}

    assert in_graph
    assert set(in_graph) == in_prompt == get_valid_handoffs()["supervisor"]


def test_the_user_visible_handoff_lines_are_translated(monkeypatch):
    from lobster.i18n import use_lang

    model = ScriptedModel(messages=iter([call("break_down", {"modality_name": "x"})]))
    expert = create_react_agent(model, [break_down], name="toy_expert")
    _one_tool_at_a_time(expert)
    with use_lang("zh"):
        failed = handoff(expert).render()
        endless = (call("count_cells", {"n": i}, i) for i in itertools.count())
        limited = handoff(
            create_react_agent(
                ScriptedModel(messages=endless), [count_cells]
            ).with_config({"recursion_limit": 6})
        ).text
        plain = HandoffResult(HANDOFF_FAILED, "x").render()

    # the line the supervisor prompt rule reads stays English
    assert failed.startswith(f"{HANDOFF_STATUS_PREFIX}{HANDOFF_FAILED}\n")
    assert "专家 toy_expert 在它的工具 break_down 里停下了" in failed
    assert limited == "专家 toy_expert 还没做完就达到了步数上限。"
    assert plain == f"{HANDOFF_STATUS_PREFIX}{HANDOFF_FAILED}\nx"
    assert handoff(RecordingAgent()).render() == "Clustered."
