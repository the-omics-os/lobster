"""
Feature Selection Expert Agent for biomarker discovery.

This sub-agent specializes in feature selection methods for high-dimensional
biological data, including stability-based selection, LASSO, and variance filtering.
"""

# Agent configuration for entry point discovery (must be at top)
from lobster.agents.machine_learning.config import FEATURE_SELECTION_EXPERT_CONFIG

AGENT_CONFIG = FEATURE_SELECTION_EXPERT_CONFIG

# === Heavy imports below ===
from pathlib import Path
from typing import List, Optional

from lobster.agents.machine_learning.machine_learning_expert import (
    create_feature_selection_results_tool,
    create_feature_selection_tools,
    with_tool_contract,
)
from lobster.agents.machine_learning.prompts import (
    create_feature_selection_expert_prompt,
)
from lobster.agents.machine_learning.state import FeatureSelectionExpertState

from lobster.agents.expert_builder import build_expert
from lobster.config.inference_context import BoundModelFactory, InferenceContext
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def feature_selection_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: Optional[str] = None,
    delegation_tools: List = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Create feature selection expert agent.

    This sub-agent handles biomarker discovery through various
    feature selection methods optimized for high-dimensional omics data.

    Args:
        data_manager: DataManagerV2 instance for data access
        callback_handler: Optional callback for LLM events
        agent_name: Name for this agent instance
        delegation_tools: List of delegation tools for handoffs
        workspace_path: Optional workspace path
    """
    agent_name = agent_name or AGENT_CONFIG.name

    # Get feature selection tools
    fs_tools = create_feature_selection_tools(data_manager, agent_name=agent_name)

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        with_tool_contract(
            fs_tools + [create_feature_selection_results_tool(data_manager)]
        ),
        create_feature_selection_expert_prompt(),
        agent_name=agent_name,
        state_schema=FeatureSelectionExpertState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
