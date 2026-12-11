"""
AQUADIF contract tests for the lobster-metabolomics package.

Validates that all tools in metabolomics_expert have correct AQUADIF metadata.

Run with: pytest -m contract tests/agents/test_aquadif_metabolomics.py -v
"""

from unittest.mock import MagicMock

import pytest

from lobster.agents import expert_builder
from lobster.agents.metabolomics import metabolomics_expert as factory_module
from lobster.testing.contract_mixins import AgentContractTestMixin


@pytest.fixture(autouse=True)
def _model_through_the_builder(monkeypatch):
    """The factory builds through ``build_expert``, which creates the model; the
    mixin patches ``create_llm`` on the factory module, which no longer imports it."""
    monkeypatch.setattr(expert_builder, "create_llm", lambda *a, **k: MagicMock())
    monkeypatch.setattr(
        factory_module, "create_llm", lambda *a, **k: MagicMock(), raising=False
    )


@pytest.mark.contract
class TestAquadifMetabolomicsExpert(AgentContractTestMixin):
    """AQUADIF contract tests for metabolomics_expert."""

    agent_module = "lobster.agents.metabolomics.metabolomics_expert"
    factory_name = "metabolomics_expert"
    is_parent_agent = False  # No child agents
