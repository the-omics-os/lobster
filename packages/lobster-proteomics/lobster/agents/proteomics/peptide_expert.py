"""
Peptide Expert — child agent of Proteomics Expert.

Specialist in peptide sequence analysis, property calculation,
activity prediction (AMP/CPP/toxicity), enzymatic digestion, and SAR.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="peptide_expert",
    display_name="Peptide Expert",
    description="Peptide sequence analysis: property calculation, heuristic activity ranking, enzymatic digestion, variant generation",
    factory_function="lobster.agents.proteomics.peptide_expert.peptide_expert",
    handoff_tool_name="handoff_to_peptide_expert",
    handoff_tool_description="Assign peptide sequence tasks: import peptide sequences, calculate properties (MW, pI, charge, GRAVY), rank activity with a heuristic score, simulate enzymatic digestion, filter, generate variants, annotate bioactive peptides (DBAASP), and export a report. Use when the user asks about peptide sequences, not protein abundance.",
    supervisor_accessible=True,
    tier_requirement="free",
)

# === Heavy imports below ===
from pathlib import Path
from typing import Optional

from lobster.agents.expert_builder import build_expert

from lobster.agents.proteomics.peptide_prompts import create_peptide_expert_prompt
from lobster.agents.proteomics.peptide_tools import create_peptide_tools
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def peptide_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "peptide_expert",
    delegation_tools: list = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Factory function for peptide expert child agent.

    Args:
        data_manager: DataManagerV2 instance for modality management
        callback_handler: Optional callback handler for LLM interactions
        agent_name: Name identifier for the agent instance
        delegation_tools: List of delegation tools from parent agent
        workspace_path: Optional workspace path for file operations
        provider_override: Optional LLM provider override
        model_override: Optional model override

    Returns:
        Configured ReAct agent with peptide analysis capabilities
    """

    # Create domain tools (8 tools)
    domain_tools = create_peptide_tools(
        data_manager=data_manager,
        workspace_path=workspace_path,
        agent_name=agent_name,
    )

    # Add delegation tools from parent if provided
    tools = domain_tools

    # System prompt
    system_prompt = create_peptide_expert_prompt()

    # Import state
    from lobster.agents.proteomics.state import PeptideExpertState
    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        tools,
        system_prompt,
        agent_name=agent_name,
        state_schema=PeptideExpertState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
