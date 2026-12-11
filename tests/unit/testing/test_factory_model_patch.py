"""factory_tools, AgentContractTestMixin and the figure case guard build an agent
whose factory goes through build_expert, whose module has no create_llm, with no
provider configured."""

import sys
import types

import pytest
from langchain_core.tools import tool

from lobster.agents.expert_builder import build_expert
from lobster.config.agent_registry import AgentRegistryConfig
from lobster.config.llm_factory import LLMFactory
from lobster.testing import AgentContractTestMixin
from lobster.testing.provenance_replay import RecordingDataManager, factory_tools

pytestmark = pytest.mark.no_auto_config

MODULE = "lobster_kit_toy_built_only"


@tool
def count_toy_cells(modality_name: str) -> str:
    """Count the cells of a modality."""
    return modality_name


def toy_expert(
    data_manager,
    callback_handler=None,
    agent_name=MODULE,
    delegation_tools=None,
    workspace_path=None,
):
    return build_expert(
        MODULE,
        data_manager,
        [count_toy_cells],
        "Use count_toy_cells.",
        agent_name=agent_name,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        code_tool=False,
    )


@pytest.fixture(autouse=True)
def toy_module(monkeypatch):
    def no_provider(cls, *args, **kwargs):
        raise RuntimeError("no provider configured")

    # A real model can't be made here: only the helpers' patch builds the agent.
    monkeypatch.setattr(LLMFactory, "create_llm", classmethod(no_provider))
    module = types.ModuleType(MODULE)
    module.AGENT_CONFIG = AgentRegistryConfig(
        name=MODULE,
        display_name=MODULE,
        description="toy agent",
        factory_function=f"{MODULE}.toy_expert",
    )
    module.toy_expert = toy_expert
    monkeypatch.setitem(sys.modules, MODULE, module)


def test_factory_tools_builds_an_agent_built_through_build_expert(tmp_path):
    dm = RecordingDataManager(workspace_path=tmp_path)

    tools = factory_tools(toy_expert, MODULE, dm)

    assert list(tools) == ["count_toy_cells"]


def test_the_contract_mixin_builds_an_agent_built_through_build_expert():
    class ToyContract(AgentContractTestMixin):
        agent_module = MODULE
        factory_name = "toy_expert"

    tools = ToyContract()._get_tools_from_factory()

    assert [t.name for t in tools] == ["count_toy_cells"]


def test_the_figure_case_guard_builds_an_agent_built_through_build_expert(tmp_path):
    from lobster.testing.contract_mixins import _fresh_case_context

    with _fresh_case_context(toy_expert, MODULE, tmp_path) as (_, _, tools):
        assert [t.name for t in tools] == ["count_toy_cells"]
