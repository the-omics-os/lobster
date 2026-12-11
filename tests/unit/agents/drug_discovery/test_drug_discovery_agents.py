"""Drug discovery topology and explicit compatibility aliases."""

import importlib

import pytest

from lobster.testing import AgentContractTestMixin

pytestmark = pytest.mark.unit


class TestDrugDiscoveryExpertContract(AgentContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "drug_discovery_expert"
    expected_tier = "free"
    is_parent_agent = False


class TestCheminformaticsExpertContract(AgentContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.cheminformatics_expert"
    factory_name = "cheminformatics_expert"
    expected_tier = "free"
    is_parent_agent = False


@pytest.mark.parametrize("name", ["drug_discovery_expert", "cheminformatics_expert"])
def test_active_config_and_factory(name):
    module = importlib.import_module(f"lobster.agents.drug_discovery.{name}")
    config = module.AGENT_CONFIG
    assert config.name == name
    assert config.display_name
    assert len(config.description) > 10
    assert config.factory_function == f"{module.__name__}.{name}"
    assert callable(getattr(module, name))
    assert config.tier_requirement == "free"
    assert config.supervisor_accessible is (name == "drug_discovery_expert")


def test_parent_keeps_only_the_chemical_specialist():
    from lobster.agents.drug_discovery.drug_discovery_expert import AGENT_CONFIG

    assert AGENT_CONFIG.child_agents == ["cheminformatics_expert"]
    assert AGENT_CONFIG.handoff_tool_name == "handoff_to_drug_discovery_expert"
    assert len(AGENT_CONFIG.handoff_tool_description) > 20


def test_chemical_child_has_no_children_or_supervisor_handoff():
    from lobster.agents.drug_discovery.cheminformatics_expert import AGENT_CONFIG

    assert AGENT_CONFIG.child_agents is None
    assert AGENT_CONFIG.handoff_tool_name is None
    assert AGENT_CONFIG.handoff_tool_description is None


@pytest.mark.parametrize(
    "name,state_name,tool_factory,prompt_factory",
    [
        (
            "clinical_dev_expert",
            "ClinicalDevExpertState",
            "create_clinical_tools",
            "create_clinical_dev_expert_prompt",
        ),
        (
            "pharmacogenomics_expert",
            "PharmacogenomicsExpertState",
            "create_pharmacogenomics_tools",
            "create_pharmacogenomics_expert_prompt",
        ),
    ],
)
def test_retired_imports_are_explicit_parent_aliases(
    name, state_name, tool_factory, prompt_factory
):
    from lobster.agents.drug_discovery.drug_discovery_expert import (
        AGENT_CONFIG,
        drug_discovery_expert,
    )

    module = importlib.import_module(f"lobster.agents.drug_discovery.{name}")
    states = importlib.import_module("lobster.agents.drug_discovery.state")
    assert module.AGENT_CONFIG is AGENT_CONFIG
    assert module.config is AGENT_CONFIG
    assert getattr(module, name) is drug_discovery_expert
    assert getattr(module, state_name) is getattr(states, state_name)
    assert callable(getattr(module, tool_factory))
    assert callable(getattr(module, prompt_factory))
    assert "__getattr__" not in vars(module)
