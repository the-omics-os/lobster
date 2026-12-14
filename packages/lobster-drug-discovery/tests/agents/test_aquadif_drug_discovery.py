"""
AQUADIF contract tests for the lobster-drug-discovery package.

Validates that all tools in drug_discovery_expert and cheminformatics_expert
have correct AQUADIF metadata.

Run with: pytest -m contract tests/agents/test_aquadif_drug_discovery.py -v
"""

import pytest
from lobster.testing.contract_mixins import AgentContractTestMixin


@pytest.mark.contract
class TestAquadifDrugDiscoveryExpert(AgentContractTestMixin):
    """AQUADIF contract tests for drug_discovery_expert."""

    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "drug_discovery_expert"
    expected_tier = "free"
    is_parent_agent = True  # Has child: cheminformatics_expert


@pytest.mark.contract
class TestAquadifCheminformaticsExpert(AgentContractTestMixin):
    """AQUADIF contract tests for cheminformatics_expert."""

    agent_module = "lobster.agents.drug_discovery.cheminformatics_expert"
    factory_name = "cheminformatics_expert"
    expected_tier = "free"
    is_parent_agent = False
