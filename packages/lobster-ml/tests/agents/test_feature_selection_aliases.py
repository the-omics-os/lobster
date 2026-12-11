"""Names the feature selection module exposed before ST-1 still import (STRUCTURE.md §4)."""

from lobster.agents.machine_learning import feature_selection_expert as fs
from lobster.agents.machine_learning.config import FEATURE_SELECTION_EXPERT_CONFIG
from lobster.agents.machine_learning.prompts import (
    create_feature_selection_expert_prompt,
)
from lobster.agents.machine_learning.shared_tools import create_feature_selection_tools
from lobster.agents.machine_learning.state import FeatureSelectionExpertState


def test_old_names_still_importable():
    assert fs.AGENT_CONFIG is FEATURE_SELECTION_EXPERT_CONFIG
    assert callable(fs.feature_selection_expert)
    assert fs.FeatureSelectionExpertState is FeatureSelectionExpertState
    assert callable(create_feature_selection_tools)
    assert callable(create_feature_selection_expert_prompt)


def test_old_factory_still_binds_its_tools(dm, agent_tools):
    tools = agent_tools("feature_selection_expert", dm)
    assert {"run_stability_selection", "run_lasso_selection", "run_variance_filter"} <= set(tools)
