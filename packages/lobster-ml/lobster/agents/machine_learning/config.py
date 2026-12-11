"""
Agent configuration for machine learning experts.

Defines AGENT_CONFIG for each ML agent for entry point discovery.
"""

from lobster.config.agent_registry import AgentRegistryConfig

__all__ = [
    "ML_EXPERT_CONFIG",
    "FEATURE_SELECTION_EXPERT_CONFIG",
    "SURVIVAL_ANALYSIS_EXPERT_CONFIG",
]

# Main ML expert agent configuration
ML_EXPERT_CONFIG = AgentRegistryConfig(
    name="machine_learning_expert",
    display_name="Machine Learning Expert",
    description="ML data preparation: feature selection, feature engineering, data splitting, cross-validation, framework export, scVI embeddings",
    factory_function="lobster.agents.machine_learning.machine_learning_expert.machine_learning_expert",
    handoff_tool_name="handoff_to_machine_learning_expert",
    handoff_tool_description="Assign ML tasks: feature selection, data splitting, cross-validation, PyTorch/TensorFlow export, scVI embeddings. Survival (Kaplan-Meier, Cox, risk groups) goes to the survival expert.",
    child_agents=["survival_analysis_expert"],
    supervisor_accessible=True,
    tier_requirement="free",  # All agents free — commercial value in Omics-OS Cloud
)

# Feature selection sub-agent configuration
FEATURE_SELECTION_EXPERT_CONFIG = AgentRegistryConfig(
    name="feature_selection_expert",
    display_name="Feature Selection Expert",
    description="Biomarker discovery: stability-based selection, LASSO/Elastic Net, importance ranking",
    factory_function="lobster.agents.machine_learning.feature_selection_expert.feature_selection_expert",
    handoff_tool_name="handoff_to_feature_selection_expert",
    handoff_tool_description="Assign biomarker discovery and feature selection tasks for high-dimensional omics data",
    supervisor_accessible=False,  # Sub-agent, accessed through ML expert
    tier_requirement="free",  # All agents free — commercial value in Omics-OS Cloud
)

# Survival analysis sub-agent configuration
SURVIVAL_ANALYSIS_EXPERT_CONFIG = AgentRegistryConfig(
    name="survival_analysis_expert",
    display_name="Survival Analysis Expert",
    description=(
        "Time-to-event analysis: Cox PH models, Kaplan-Meier, risk stratification. "
        "One Cox or log-rank test per protein with FDR on proteomics goes to biomarker_discovery_expert."
    ),
    factory_function="lobster.agents.machine_learning.survival_analysis_expert.survival_analysis_expert",
    handoff_tool_name="handoff_to_survival_analysis_expert",
    handoff_tool_description=(
        "Assign survival analysis tasks: Cox regression, hazard ratios, risk scoring, "
        "Kaplan-Meier of a defined group, risk groups, or any non-proteomics modality. "
        "One Cox or log-rank test per protein with FDR on a proteomics modality goes to "
        "biomarker_discovery_expert instead."
    ),
    supervisor_accessible=True,  # ST-4: routed directly; the ML parent edge stays
    tier_requirement="free",  # All agents free — commercial value in Omics-OS Cloud
)
