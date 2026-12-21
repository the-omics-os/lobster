"""Biomedical identifier, binding-assay and trial-registry tools."""

import json
from typing import Callable

from langchain_core.tools import tool

from lobster.agents.drug_discovery.guards import require_result
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.services.drug_discovery.biomedical_evidence_service import (
    BiomedicalEvidenceService,
)


def _store_new(data_manager, base, result):
    existing = set(data_manager.list_modalities())
    name = base
    suffix = 2
    while name in existing:
        name = f"{base}_{suffix}"
        suffix += 1
    data_manager.store_modality(name, result)
    return name


def create_evidence_tools(
    data_manager: DataManagerV2,
    evidence_service: BiomedicalEvidenceService,
    agent_name: str = "drug_discovery_expert",
) -> list[Callable]:
    """Create the three public-source evidence tools."""

    @tool
    def resolve_biomedical_identifier(gene_symbol: str, limit: int = 20) -> str:
        """Resolve a gene symbol via Open Targets. Return ENSG candidates and ambiguity; never select the first fuzzy or incomplete hit."""
        _, stats, ir = evidence_service.resolve_biomedical_identifier(
            gene_symbol, limit
        )
        require_result(stats)
        if not stats["candidates"]:
            raise ToolRefusal(
                "no gene candidates returned",
                "Open Targets returned no target hits for this symbol.",
                "Check the gene symbol or supply a known Ensembl gene ID to the evidence tools.",
            )
        data_manager.log_tool_usage(
            "resolve_biomedical_identifier",
            {"gene_symbol": gene_symbol, "limit": limit},
            description=f"Resolved candidate identifiers for {gene_symbol} using Open Targets.",
            ir=ir,
            agent=agent_name,
        )
        return json.dumps(stats)

    @tool
    def curate_target_bioactivity(
        target_chembl_id: str,
        activity_type: str = "IC50",
        limit: int = 50,
        offset: int = 0,
    ) -> str:
        """Store ChEMBL median/IQR/n per compound and target for exact nM binding assays. One endpoint, one page only; limit and offset expose coverage."""
        result, stats, ir = evidence_service.curate_target_bioactivity(
            target_chembl_id, activity_type, limit, offset
        )
        require_result(stats)
        if result is None:
            raise ToolRefusal(
                "no comparable binding measurements returned",
                "This page has no finite nonnegative exact nM binding values for the requested target and endpoint.",
                "Check the target ID, endpoint and offset; absence here is not absence of bioactivity.",
            )
        stats["stored_as"] = _store_new(
            data_manager, f"curated_bioactivity_{target_chembl_id}", result
        )
        data_manager.log_tool_usage(
            "curate_target_bioactivity",
            {
                "target_chembl_id": target_chembl_id,
                "activity_type": activity_type,
                "limit": limit,
                "offset": offset,
            },
            description=f"Curated one ChEMBL binding-assay page for {target_chembl_id}.",
            ir=ir,
            agent=agent_name,
        )
        return json.dumps(stats)

    @tool
    def search_trial_registry(  # nosec B107 # empty default, not a password
        condition: str = "",
        intervention: str = "",
        limit: int = 20,
        page_token: str = "",
    ) -> str:
        """Import ClinicalTrials.gov studies by condition/intervention. Return NCT ID, status, phases, conditions, interventions, total and next_page_token."""
        result, stats, ir = evidence_service.search_trial_registry(
            condition, intervention, limit, page_token
        )
        require_result(stats)
        if result is None:
            raise ToolRefusal(
                "no registry studies returned",
                "No studies were returned for this query and page token.",
                "Broaden the condition or intervention, or omit page_token to start again.",
            )
        stats["stored_as"] = _store_new(data_manager, "trial_registry", result)
        data_manager.log_tool_usage(
            "search_trial_registry",
            {
                "condition": condition,
                "intervention": intervention,
                "limit": limit,
                "page_token": page_token,
            },
            description="Imported a ClinicalTrials.gov registry page.",
            ir=ir,
            agent=agent_name,
        )
        return json.dumps(stats)

    tools = [
        resolve_biomedical_identifier,
        curate_target_bioactivity,
        search_trial_registry,
    ]
    for bound, category in zip(tools, ["UTILITY", "ANALYZE", "IMPORT"], strict=True):
        bound.metadata = {"categories": [category], "provenance": category != "UTILITY"}
        bound.tags = [category]
    return [apply_tool_contract(bound) for bound in tools]
