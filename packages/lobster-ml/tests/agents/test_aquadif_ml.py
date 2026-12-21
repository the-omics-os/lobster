"""
AQUADIF contract tests for the lobster-ml package.

Validates that all tools in machine_learning_expert and survival_analysis_expert
have correct AQUADIF metadata.

Run with: pytest -m contract tests/agents/test_aquadif_ml.py -v
"""
import pytest
from lobster.testing.contract_mixins import AgentContractTestMixin


@pytest.mark.contract
class TestAquadifMachineLearningExpert(AgentContractTestMixin):
    """AQUADIF contract tests for machine_learning_expert (parent of
    survival_analysis_expert)."""

    agent_module = "lobster.agents.machine_learning.machine_learning_expert"
    factory_name = "machine_learning_expert"
    is_parent_agent = True
    parent_minimum_waiver = (
        "works on data another agent loaded and checked: owns no import or quality step"
    )


@pytest.mark.contract
class TestAquadifSurvivalAnalysisExpert(AgentContractTestMixin):
    """AQUADIF contract tests for survival_analysis_expert."""

    agent_module = "lobster.agents.machine_learning.survival_analysis_expert"
    factory_name = "survival_analysis_expert"
    is_parent_agent = False
