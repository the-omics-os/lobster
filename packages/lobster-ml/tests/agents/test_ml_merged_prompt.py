"""The ML parent after ST-1: feature selection is part of it, split before selection,
and the merged prompt stays within the 10,800-character ceiling (GATE_3.10)."""

import pytest

from lobster.agents.machine_learning.config import (
    FEATURE_SELECTION_EXPERT_CONFIG,
    ML_EXPERT_CONFIG,
)
from lobster.agents.machine_learning.prompts import create_ml_expert_prompt

PROMPT_CEILING = 10_800

SELECTION_TOOLS = [
    "run_stability_selection",
    "run_lasso_selection",
    "run_variance_filter",
    "get_feature_selection_results",
]
PARENT_TOOLS = [
    "check_ml_ready_modalities",
    "prepare_ml_features",
    "create_ml_splits",
    "export_for_ml_framework",
    "create_ml_analysis_summary",
    "check_scvi_availability",
    "train_scvi_embedding",
    "cross_validate_classifier",
    *SELECTION_TOOLS,
]


def test_prompt_within_ceiling():
    assert len(create_ml_expert_prompt()) <= PROMPT_CEILING


def test_every_bound_tool_named_in_prompt(dm, agent_tools):
    tools = agent_tools("machine_learning_expert", dm)
    missing = [name for name in tools if name not in create_ml_expert_prompt()]
    assert not missing, missing


@pytest.mark.parametrize("tool", PARENT_TOOLS)
def test_parent_binds_tool(dm, agent_tools, tool):
    assert tool in agent_tools("machine_learning_expert", dm)


def test_retired_feature_selection_handoff_gone():
    prompt = create_ml_expert_prompt()
    assert "handoff_to_feature_selection_expert" not in prompt
    assert "feature_selection_expert" not in ML_EXPERT_CONFIG.child_agents
    assert "feature_selection_expert" not in prompt


def test_survival_handoff_retained():
    prompt = create_ml_expert_prompt()
    assert "handoff_to_survival_analysis_expert" in prompt
    assert "survival_analysis_expert" in ML_EXPERT_CONFIG.child_agents
    assert FEATURE_SELECTION_EXPERT_CONFIG.name == "feature_selection_expert"


def test_split_before_selection_and_train_only():
    prompt = create_ml_expert_prompt()
    assert prompt.index("create_ml_splits") < prompt.index("run_stability_selection")
    assert prompt.index("2. **Split") < prompt.index("3. **Prepare")
    assert "_train" in prompt
    assert "test rows" in prompt.lower()


def test_prompt_has_no_tool_catalogue():
    """Tool signatures reach the model as the tool descriptions; the prompt
    names tools in its workflow and does not repeat them."""
    assert "<Your_Tools>" not in create_ml_expert_prompt()
