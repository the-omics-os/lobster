"""
State definitions for the genomics agents.

``GenomicsExpertState`` serves the parent (VCF/PLINK loading, QC, GWAS);
``VariantAnalysisExpertState`` serves its child for variant interpretation.
"""

from typing import Any, Dict

from langgraph.prebuilt.chat_agent_executor import AgentState

__all__ = [
    "GenomicsExpertState",
    "VariantAnalysisExpertState",
]


class GenomicsExpertState(AgentState):
    """State for the genomics expert (cohort genotypes, QC, association tests)."""

    next: str = ""
    task_description: str = ""
    intermediate_outputs: Dict[str, Any] = {}


class VariantAnalysisExpertState(AgentState):
    """State for the variant analysis expert (annotation and prioritization)."""

    next: str = ""
    task_description: str = ""
    intermediate_outputs: Dict[str, Any] = {}
