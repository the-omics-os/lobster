"""build_expert gives the same agent as the factories it replaces.

Each agent is built twice, by its factory and by a version that hands
build_expert its tools and prompt, and the two snapshots are compared. Tools
defined inside a factory cannot be built outside it, so those versions take
them from the factory with the code tool off and the model replaced by the one
build_expert made; build_expert does the rest.
"""

import importlib
import os
from datetime import datetime
from unittest.mock import patch

import pytest
from langchain_core.tools import tool

from lobster.agents import expert_builder
from lobster.agents.expert_builder import CODE_TOOL, build_expert
from lobster.config import subscription_tiers
from lobster.config.inference_context import INFERENCE_BINDING_VERSION, InferenceContext
from lobster.core.exceptions import InferenceRefused
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.agent_snapshot import snapshot_agent
from lobster.testing.contract_doubles import KitChatModel
from lobster.tools import custom_code_tool

METABOLOMICS = "lobster.agents.metabolomics.metabolomics_expert"
METADATA = "lobster.agents.metadata_assistant.metadata_assistant"
RESEARCH = "lobster.agents.research.research_agent"


@tool
def handoff_to_data_expert_agent(task: str) -> str:
    """Hand the task to the data expert."""
    return task


@tool
def handoff_to_metadata_assistant(task: str) -> str:
    """Hand the task to the metadata assistant."""
    return task


@pytest.fixture
def code_tool_calls(monkeypatch):
    """The agent name and post-processor of every code tool built."""
    for name in [n for n in os.environ if n.startswith("LOBSTER_CODE_TOOL")]:
        monkeypatch.delenv(name)
    calls = []
    real = custom_code_tool.create_execute_custom_code_tool

    def spy(data_manager, service, agent_name, post_processor=None):
        calls.append((agent_name, post_processor))
        return real(data_manager, service, agent_name, post_processor)

    monkeypatch.setattr(custom_code_tool, "create_execute_custom_code_tool", spy)
    return calls


def _factory_tools(module, factory_name, model, **kwargs):
    """The tools a factory passes to create_react_agent, built with ``model``
    and without the code tool."""
    module = importlib.import_module(module)
    with (
        patch.object(module, "create_llm", lambda *a, **k: model),
        patch.object(module, "create_react_agent", lambda **built: built),
        patch.object(
            module, "attach_code_tool", lambda tools, *a, **k: list(tools), create=True
        ),
    ):
        return getattr(module, factory_name)(**kwargs)["tools"]


def _both_ways(factory, by_builder, tmp_path, calls, **kwargs):
    snapshots, code_tools = [], []
    for build in (factory, by_builder):
        data_manager = DataManagerV2(workspace_path=tmp_path / build.__name__)
        calls.clear()
        snapshots.append(
            snapshot_agent(
                build,
                data_manager=data_manager,
                workspace_path=data_manager.workspace_path,
                **kwargs,
            )
        )
        code_tools.append(list(calls))
    return snapshots, code_tools


def metabolomics_by_builder(
    data_manager, agent_name, delegation_tools=None, workspace_path=None
):
    m = importlib.import_module(METABOLOMICS)
    from lobster.agents.metabolomics.prompts import create_metabolomics_expert_prompt

    tools = m.create_shared_tools(
        data_manager,
        m.MetabolomicsQualityService(),
        m.MetabolomicsPreprocessingService(),
        m.MetabolomicsAnalysisService(),
        m.MetabolomicsAnnotationService(),
        force_platform_type=None,
        agent_name=agent_name,
    )
    return build_expert(
        m.AGENT_CONFIG.name,
        data_manager,
        tools,
        create_metabolomics_expert_prompt(),
        agent_name=agent_name,
        state_schema=m.MetabolomicsExpertState,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        code_tool_default=m.AGENT_CONFIG.code_tool_default,
    )


def metadata_by_builder(
    data_manager, agent_name, delegation_tools=None, workspace_path=None
):
    m = importlib.import_module(METADATA)
    from lobster.agents.metadata_assistant import AGENT_CONFIG
    from lobster.agents.metadata_assistant.state import MetadataAssistantState

    def tools(model):
        built = _factory_tools(
            METADATA,
            "metadata_assistant",
            model,
            data_manager=data_manager,
            workspace_path=workspace_path,
        )
        slot = [t.name for t in built].index("write_to_workspace") + 1
        return built[:slot] + [CODE_TOOL] + built[slot:]

    prompt = m.create_metadata_assistant_prompt().format(
        current_date=datetime.today().isoformat()
    )
    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        tools,
        prompt,
        agent_name=agent_name,
        state_schema=MetadataAssistantState,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        capture_binding=True,
        code_tool_default=AGENT_CONFIG.code_tool_default,
        code_tool_post_processor=m.metadata_store_post_processor,
    )


def research_by_builder(
    data_manager,
    agent_name,
    delegation_tools=None,
    workspace_path=None,
    subscription_tier="free",
):
    m = importlib.import_module(RESEARCH)
    restricted = subscription_tiers.get_restricted_handoffs(
        subscription_tier, agent_name
    )
    handoffs = [
        t for t in delegation_tools or [] if not any(r in t.name for r in restricted)
    ]
    return build_expert(
        m.AGENT_CONFIG.name,
        data_manager,
        lambda model: _factory_tools(
            RESEARCH,
            "research_agent",
            model,
            data_manager=data_manager,
            workspace_path=workspace_path,
        ),
        m.create_research_agent_prompt(),
        agent_name=agent_name,
        state_schema=m.ResearchAgentState,
        delegation_tools=handoffs,
        workspace_path=workspace_path,
        capture_binding=True,
        code_tool=False,
    )


@pytest.mark.parametrize("switch", [None, "all"])
def test_metabolomics_expert_builds_the_same_both_ways(
    switch, monkeypatch, tmp_path, code_tool_calls
):
    if switch:
        monkeypatch.setenv("LOBSTER_CODE_TOOL", switch)
    factory = getattr(importlib.import_module(METABOLOMICS), "metabolomics_expert")

    (by_factory, by_builder), (code_a, code_b) = _both_ways(
        factory,
        metabolomics_by_builder,
        tmp_path,
        code_tool_calls,
        agent_name="metabolomics_expert",
        delegation_tools=[handoff_to_data_expert_agent],
    )

    assert by_builder == by_factory
    assert code_b == code_a
    assert ("execute_custom_code" in by_factory["tool_names"]) == bool(switch)
    assert by_factory["tool_names"][-1] == (
        "execute_custom_code" if switch else "handoff_to_data_expert_agent"
    )


@pytest.mark.parametrize("switch", [None, "none"])
def test_metadata_assistant_builds_the_same_both_ways(
    switch, monkeypatch, tmp_path, code_tool_calls
):
    if switch:
        monkeypatch.setenv("LOBSTER_CODE_TOOL", switch)
    factory = getattr(importlib.import_module(METADATA), "metadata_assistant")

    (by_factory, by_builder), (code_a, code_b) = _both_ways(
        factory,
        metadata_by_builder,
        tmp_path,
        code_tool_calls,
        agent_name="metadata_assistant",
        delegation_tools=[handoff_to_data_expert_agent],
    )

    assert by_builder == by_factory
    assert code_b == code_a
    if switch is None:
        post_processor = importlib.import_module(METADATA).metadata_store_post_processor
        assert code_a == [("metadata_assistant", post_processor)]
        assert "execute_custom_code" in by_factory["tool_names"][:-2]
    else:
        assert code_a == []


def test_research_agent_builds_the_same_both_ways(
    monkeypatch, tmp_path, code_tool_calls
):
    monkeypatch.setenv("LOBSTER_CODE_TOOL", "all")
    monkeypatch.setattr(
        subscription_tiers,
        "get_restricted_handoffs",
        lambda tier, agent: ["metadata_assistant"] if tier == "free" else [],
    )
    factory = getattr(importlib.import_module(RESEARCH), "research_agent")

    (by_factory, by_builder), (code_a, code_b) = _both_ways(
        factory,
        research_by_builder,
        tmp_path,
        code_tool_calls,
        agent_name="research_agent",
        delegation_tools=[handoff_to_data_expert_agent, handoff_to_metadata_assistant],
        subscription_tier="free",
    )

    assert by_builder == by_factory
    assert code_a == code_b == []
    assert by_factory["tool_names"][-1] == "handoff_to_data_expert_agent"
    assert "handoff_to_metadata_assistant" not in by_factory["tool_names"]


def test_the_registry_name_sets_the_model_and_the_code_tool(
    monkeypatch, tmp_path, code_tool_calls
):
    monkeypatch.setenv("LOBSTER_CODE_TOOL", "all")
    seen = {"settings": [], "llm": []}

    class Settings:
        def get_agent_llm_params(self, name):
            seen["settings"].append(name)
            return {"temperature": 0.5}

    def create_llm(name, params, **kwargs):
        seen["llm"].append((name, params))
        return KitChatModel(messages=iter([]))

    monkeypatch.setattr(expert_builder, "get_settings", Settings)
    monkeypatch.setattr(expert_builder, "create_llm", create_llm)
    monkeypatch.setattr(
        expert_builder,
        "capture_inference_binding",
        lambda *args, **kwargs: seen.setdefault("capture", (args, kwargs)),
    )
    data_manager = DataManagerV2(workspace_path=tmp_path)
    handler = object()

    def tools(model):
        seen["model"] = model
        return [handoff_to_data_expert_agent]

    graph = build_expert(
        "toy_registry_name",
        data_manager,
        tools,
        "You help.",
        agent_name="toy_graph_name",
        callback_handler=handler,
        capture_binding=True,
    )

    assert seen["settings"] == ["toy_registry_name"]
    assert seen["llm"] == [("toy_registry_name", {"temperature": 0.5})]
    assert seen["model"].config["callbacks"] == [handler]
    assert [c[0] for c in code_tool_calls] == ["toy_registry_name"]
    assert seen["capture"] == ((data_manager, None, None), {"inherit": False})
    assert graph.name == "toy_graph_name"


def test_store_is_forwarded_only_when_given(monkeypatch):
    calls = []
    monkeypatch.setattr(
        expert_builder, "create_react_agent", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(expert_builder, "create_llm", lambda *args, **kwargs: object())

    class Settings:
        def get_agent_llm_params(self, name):
            return {}

    monkeypatch.setattr(expert_builder, "get_settings", Settings)
    store = object()
    for value in (None, store):
        build_expert(
            "example_expert", None, [], "Example", code_tool=False, store=value
        )
    assert "store" not in calls[0]
    assert calls[1]["store"] is store


def test_a_partial_binding_refuses_before_any_tool_is_built():
    built = []

    with pytest.raises(InferenceRefused):
        build_expert(
            "toy_registry_name",
            None,
            lambda model: built.append(model) or [],
            "You help.",
            model_factory=object(),
        )
    assert built == []


def test_a_full_binding_creates_the_model_from_it_without_settings(monkeypatch):
    class Factory:
        capability_version = INFERENCE_BINDING_VERSION

        def create(self, *, component, context):
            raise AssertionError("building an agent must not create a model here")

    class Settings:
        def get_agent_llm_params(self, name):
            raise AssertionError("a bound agent must not read model settings")

    calls = []

    def create_llm(name, params, **kwargs):
        calls.append((name, params, kwargs))
        return KitChatModel(messages=iter([]))

    monkeypatch.setattr(expert_builder, "get_settings", Settings)
    monkeypatch.setattr(expert_builder, "create_llm", create_llm)
    context = InferenceContext(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        binding_id="synthetic-binding",
        binding_version="version-a",
        context_window=200_000,
        max_output_tokens=4096,
    )
    factory = Factory()

    build_expert(
        "toy_registry_name",
        None,
        [handoff_to_data_expert_agent],
        "You help.",
        inference_context=context,
        model_factory=factory,
        code_tool=False,
    )

    assert calls == [
        (
            "toy_registry_name",
            {},
            {
                "provider_override": None,
                "model_override": None,
                "workspace_path": None,
                "inference_context": context,
                "model_factory": factory,
            },
        )
    ]
