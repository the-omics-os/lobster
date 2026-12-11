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

from langchain_core.tools import tool
from lobster.agents.machine_learning.prompts import (
    create_feature_selection_expert_prompt,
)
from lobster.agents.machine_learning.shared_tools import (
    create_feature_selection_tools,
    with_tool_contract,
)
from lobster.agents.machine_learning.state import FeatureSelectionExpertState

from lobster.agents.expert_builder import build_expert
from lobster.config.inference_context import BoundModelFactory, InferenceContext
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.tools.workspace_tool import create_list_modalities_tool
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

    # Use shared tool from workspace_tool.py (consistent with data_expert and supervisor)
    list_available_modalities = create_list_modalities_tool(
        data_manager, agent_name="feature_selection_expert"
    )
    list_available_modalities.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    list_available_modalities.tags = ["UTILITY"]

    @tool
    def get_feature_selection_results(modality_name: str) -> str:
        """Get feature selection results from a processed modality."""
        if modality_name not in data_manager.list_modalities():
            return f"Modality '{modality_name}' not found."

        adata = data_manager.get_modality(modality_name)

        response = f"Feature selection results for '{modality_name}':\n\n"

        # Check for selection results in var
        selection_cols = [
            col
            for col in adata.var.columns
            if "select" in col.lower() or "importance" in col.lower()
        ]

        if not selection_cols:
            return f"No feature selection results found in '{modality_name}'. Run selection first."

        for col in selection_cols:
            response += f"- {col}: {adata.var[col].dtype}\n"

        # Show top features if importance available
        if "feature_mean_importance" in adata.var.columns:
            top_features = adata.var.nlargest(10, "feature_mean_importance")
            response += "\n**Top 10 Features by Importance**:\n"
            for i, (feat, row) in enumerate(top_features.iterrows(), 1):
                response += f"  {i}. {feat}: {row['feature_mean_importance']:.4f}\n"

        return response

    get_feature_selection_results.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    get_feature_selection_results.tags = ["UTILITY"]

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        with_tool_contract(
            fs_tools + [list_available_modalities, get_feature_selection_results]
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
