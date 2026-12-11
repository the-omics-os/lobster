"""Two UTILITY tools that repeated what the supervisor and the data expert already answer
are gone from the expert tool lists (plan R4, R5)."""

import pytest

import lobster.agents.machine_learning.feature_selection_expert as fs_module
import lobster.agents.machine_learning.survival_analysis_expert as sa_module


@pytest.mark.parametrize(
    "agent, module, tool",
    [
        ("feature_selection_expert", fs_module, "list_available_modalities"),
        ("survival_analysis_expert", sa_module, "check_survival_availability"),
    ],
)
def test_utility_tool_not_bound(dm, agent_tools, agent, module, tool):
    assert tool not in agent_tools(agent, dm)
