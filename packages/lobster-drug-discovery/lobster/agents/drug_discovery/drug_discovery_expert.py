"""Drug discovery, clinical evidence and protein-sequence analysis.

The parent binds shared, clinical and pharmacogenomics tools directly, and
keeps molecular chemistry in its cheminformatics child agent.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="drug_discovery_expert",
    display_name="Drug Discovery Expert",
    description=(
        "Drug target identification, compound profiling, clinical evidence, "
        "drug combination synergy, and protein mutation analysis"
    ),
    factory_function="lobster.agents.drug_discovery.drug_discovery_expert.drug_discovery_expert",
    handoff_tool_name="handoff_to_drug_discovery_expert",
    handoff_tool_description=(
        "Assign drug discovery tasks: target identification and scoring, "
        "compound search and bioactivity lookup (ChEMBL/PubChem), drug indication "
        "mapping, target-disease evidence (Open Targets), drug combination synergy "
        "scoring (Bliss/HSA models), safety profiling, clinical tractability, "
        "drug candidate comparison, protein mutation effect prediction and "
        "embedding extraction (ESM2), variant sequence comparison, "
        "resolve_biomedical_identifier for gene symbols, "
        "curate_target_bioactivity for comparable binding measurements, "
        "search_trial_registry for ClinicalTrials.gov studies, "
        "pharmacogenomic evidence lookup, mutation-list summaries, molecular descriptor calculation, "
        "Lipinski Rule of 5 assessment, ADMET prediction, and fingerprint "
        "similarity analysis. ALWAYS delegate here for any drug synergy computation, "
        "molecular property calculation, or target druggability scoring — even if "
        "the math seems simple — because these tools log provenance."
    ),
    child_agents=["cheminformatics_expert"],
    supervisor_accessible=True,
    tier_requirement="free",
)

# === Heavy imports below ===
from pathlib import Path
from typing import Optional

from lobster.agents.drug_discovery.clinical_tools import create_clinical_tools
from lobster.agents.drug_discovery.evidence_tools import create_evidence_tools
from lobster.agents.drug_discovery.pharmacogenomics_tools import (
    create_pharmacogenomics_tools,
)
from lobster.agents.drug_discovery.shared_tools import create_shared_tools
from lobster.agents.drug_discovery.state import DrugDiscoveryExpertState
from lobster.agents.expert_builder import build_expert
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.drug_discovery.biomedical_evidence_service import (
    BiomedicalEvidenceService,
)
from lobster.services.drug_discovery.chembl_service import ChEMBLService
from lobster.services.drug_discovery.opentargets_service import OpenTargetsService
from lobster.services.drug_discovery.pubchem_service import PubChemService
from lobster.services.drug_discovery.synergy_scoring_service import (
    SynergyScoringService,
)
from lobster.services.drug_discovery.target_scoring_service import TargetScoringService
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class DrugDiscoveryAgentError(Exception):
    """Base exception for drug discovery agent operations."""

    pass


def drug_discovery_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "drug_discovery_expert",
    delegation_tools: list = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Factory function for drug discovery expert parent agent.

    This agent handles target identification, compound profiling, clinical
    evidence, synergy and protein-sequence analysis directly. It delegates
    molecular chemistry to cheminformatics_expert.

    Args:
        data_manager: DataManagerV2 instance for modality management.
        callback_handler: Optional callback handler for LLM interactions.
        agent_name: Name identifier for the agent instance.
        delegation_tools: Delegation tools for cheminformatics_expert.
        workspace_path: Optional workspace path for LLM operations.
        provider_override: Optional LLM provider override.
        model_override: Optional model override.

    Returns:
        Configured ReAct agent with drug discovery capabilities.
    """
    from lobster.agents.drug_discovery.prompts import (
        create_drug_discovery_expert_prompt,
    )

    # Initialize stateless services
    chembl_service = ChEMBLService()
    opentargets_service = OpenTargetsService()
    pubchem_service = PubChemService()
    target_scoring_service = TargetScoringService()
    synergy_service = SynergyScoringService()

    shared_tools = create_shared_tools(
        data_manager,
        chembl_service,
        opentargets_service,
        pubchem_service,
        target_scoring_service,
        agent_name=agent_name,
    )

    clinical_tools = create_clinical_tools(
        data_manager=data_manager,
        opentargets_service=opentargets_service,
        synergy_service=synergy_service,
        chembl_service=chembl_service,
        target_scoring_service=target_scoring_service,
        agent_name=agent_name,
    )
    pharmacogenomics_tools = create_pharmacogenomics_tools(
        data_manager=data_manager,
        opentargets_service=opentargets_service,
        chembl_service=chembl_service,
        agent_name=agent_name,
    )
    evidence_tools = create_evidence_tools(
        data_manager, BiomedicalEvidenceService(), agent_name=agent_name
    )
    # Create system prompt
    system_prompt = create_drug_discovery_expert_prompt()

    return build_expert(
        registry_name=AGENT_CONFIG.name,
        data_manager=data_manager,
        tools=shared_tools + clinical_tools + pharmacogenomics_tools + evidence_tools,
        prompt=system_prompt,
        delegation_tools=delegation_tools,
        agent_name=agent_name,
        state_schema=DrugDiscoveryExpertState,
        callback_handler=callback_handler,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
