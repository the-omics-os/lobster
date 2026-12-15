"""
AQUADIF contract tests for the lobster-research package.

Validates that all tools in research_agent and data_expert
have correct AQUADIF metadata.

Run with: pytest -m contract tests/agents/test_aquadif_research.py -v
"""
import pytest
from lobster.testing.contract_mixins import AgentContractTestMixin


@pytest.mark.contract
class TestAquadifResearchAgent(AgentContractTestMixin):
    """AQUADIF contract tests for research_agent."""

    agent_module = "lobster.agents.research.research_agent"
    factory_name = "research_agent"
    # Parent of metadata_assistant. It searches and queues and never loads data, and
    # its DELEGATE tools come from the graph, which this contract does not build.
    is_parent_agent = True
    parent_minimum_waiver = (
        "literature and dataset discovery, loads no data; "
        "delegation is bound by the graph"
    )


@pytest.mark.contract
class TestAquadifDataExpert(AgentContractTestMixin):
    """AQUADIF contract tests for data_expert."""

    agent_module = "lobster.agents.data_expert.data_expert"
    factory_name = "data_expert"
    # Parent of metadata_assistant. It has IMPORT and QUALITY; its DELEGATE tools
    # come from the graph, which this contract does not build.
    is_parent_agent = True
    parent_minimum_waiver = "delegation tools are bound by the graph, not the factory"
