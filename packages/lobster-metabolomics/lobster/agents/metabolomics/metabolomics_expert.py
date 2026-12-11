"""
Metabolomics Expert Agent for untargeted metabolomics analysis (LC-MS, GC-MS, NMR).

This agent handles quality assessment, preprocessing, multivariate statistics,
metabolite annotation and lipid classification for untargeted metabolomics
data. The tools take their defaults from their own arguments.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="metabolomics_expert",
    display_name="Metabolomics Expert",
    description="Metabolomics analysis: LC-MS/GC-MS/NMR feature table import (import_metabolomics_data), QC, preprocessing, multivariate statistics, metabolite annotation",
    factory_function="lobster.agents.metabolomics.metabolomics_expert.metabolomics_expert",
    handoff_tool_name="handoff_to_metabolomics_expert",
    handoff_tool_description="Assign metabolomics analysis tasks: LC-MS/GC-MS/NMR quality assessment, normalization (PQN/TIC), univariate/multivariate statistics (PCA/PLS-DA/OPLS-DA), metabolite annotation, lipid class analysis. Assign feature table imports (import_metabolomics_data) too",
    child_agents=None,  # No children in v1 (structured for future extraction)
    supervisor_accessible=True,
    tier_requirement="free",
)

# === Heavy imports below ===
from pathlib import Path
from typing import Optional

from lobster.agents.expert_builder import build_expert
from lobster.agents.metabolomics.shared_tools import create_shared_tools
from lobster.agents.metabolomics.state import MetabolomicsExpertState
from lobster.config.inference_context import BoundModelFactory, InferenceContext
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.analysis.metabolomics_analysis_service import (
    MetabolomicsAnalysisService,
)
from lobster.services.annotation.metabolomics_annotation_service import (
    MetabolomicsAnnotationService,
)
from lobster.services.quality.metabolomics_preprocessing_service import (
    MetabolomicsPreprocessingService,
)
from lobster.services.quality.metabolomics_quality_service import (
    MetabolomicsQualityService,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class MetabolomicsAgentError(Exception):
    """Base exception for metabolomics agent operations."""

    pass


class ModalityNotFoundError(MetabolomicsAgentError):
    """Raised when requested modality doesn't exist."""

    pass


def metabolomics_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "metabolomics_expert",
    delegation_tools: list = None,
    force_platform_type: Optional[str] = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Factory function for metabolomics expert agent.

    This agent handles LC-MS, GC-MS, and NMR untargeted metabolomics analysis.
    It auto-detects platform type from data characteristics and applies
    appropriate defaults for preprocessing, normalization, and analysis.

    Args:
        data_manager: DataManagerV2 instance for modality management
        callback_handler: Optional callback handler for LLM interactions
        agent_name: Name identifier for the agent instance
        delegation_tools: List of delegation tools (for future sub-agent support)
        force_platform_type: Override auto-detection ("lc_ms", "gc_ms", or "nmr")
            for direct callers; the agent graph does not pass it
        workspace_path: Optional workspace path for LLM operations
        provider_override: Optional LLM provider override
        model_override: Optional model override

    Returns:
        Configured ReAct agent with metabolomics analysis capabilities
    """
    # Lazy prompt import (D17 pattern - allows AGENT_CONFIG discovery before prompt exists)
    from lobster.agents.metabolomics.prompts import create_metabolomics_expert_prompt

    tools = create_shared_tools(
        data_manager,
        MetabolomicsQualityService(),
        MetabolomicsPreprocessingService(),
        MetabolomicsAnalysisService(),
        MetabolomicsAnnotationService(),
        force_platform_type=force_platform_type,
        agent_name=agent_name,
    )

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        tools,
        create_metabolomics_expert_prompt(),
        agent_name=agent_name,
        state_schema=MetabolomicsExpertState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
