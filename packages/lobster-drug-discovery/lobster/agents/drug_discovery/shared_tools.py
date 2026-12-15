"""Target identification and compound evidence tools."""

import json
import math
from typing import Callable, List

import httpx
from langchain_core.tools import tool

from lobster.agents.drug_discovery.config import (
    CHEMBL_API_BASE,
    OPENTARGETS_GRAPHQL,
    PUBCHEM_API_BASE,
    TARGET_EVIDENCE_WEIGHTS,
)
from lobster.agents.drug_discovery.guards import require_ensembl, require_result
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolFailure, ToolRefusal
from lobster.services.drug_discovery.chembl_service import ChEMBLService
from lobster.services.drug_discovery.opentargets_service import OpenTargetsService
from lobster.services.drug_discovery.pubchem_service import PubChemService
from lobster.services.drug_discovery.target_scoring_service import TargetScoringService


def create_shared_tools(
    data_manager: DataManagerV2,
    chembl_service: ChEMBLService,
    opentargets_service: OpenTargetsService,
    pubchem_service: PubChemService,
    target_scoring_service: TargetScoringService,
    agent_name: str = "drug_discovery_expert",
) -> List[Callable]:
    """Create the ten shared tools, preserving their order."""

    @tool
    def search_drug_targets(
        query: str, disease_context: str = "", limit: int = 25
    ) -> str:
        """Read Open Targets disease associations for an ENSG gene ID, with datatype scores. Resolve symbols first. Optional disease_context is an EFO ID."""
        require_ensembl(query)
        if not 1 <= limit <= 1000:
            raise ToolRefusal(
                "invalid association limit",
                "Limit must be from 1 to 1000.",
                "Choose a smaller positive limit.",
            )
        _, stats, ir = opentargets_service.get_target_disease_evidence(
            ensembl_id=query,
            disease_id=disease_context or None,
            limit=limit,
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "search_drug_targets",
            {"query": query, "disease_context": disease_context, "limit": limit},
            description=f"Read disease associations for {query}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Target: {stats.get('approved_symbol', query)} ({stats.get('approved_name', '')})",
            f"Returned {stats.get('n_associations', 0)} of {stats.get('total_associated_diseases', 0)} associated diseases (page 0).",
        ]
        for row in stats.get("associations", [])[:10]:
            lines.append(
                f"  {row['disease_name']}: {row['overall_score']:.3f}; {row.get('datatype_scores', {})}"
            )
        return "\n".join(lines)

    @tool
    def score_drug_target(gene_symbol: str, evidence: str = "") -> str:
        """Score supplied evidence JSON with at least two of genetic_association, known_drug, expression_specificity, pathogenicity, literature (finite 0–1). Missing dimensions retain zero contribution."""
        try:
            values = json.loads(evidence)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ToolRefusal(
                "invalid evidence JSON",
                str(exc),
                "Supply an object with at least two measured evidence dimensions.",
            ) from exc
        if not isinstance(values, dict):
            raise ToolRefusal(
                "invalid evidence object",
                "Evidence must be a JSON object.",
                "Supply at least two measured evidence dimensions.",
            )
        measured = set(values) & set(TARGET_EVIDENCE_WEIGHTS)
        if len(measured) < 2:
            raise ToolRefusal(
                "too few evidence dimensions",
                "A composite needs at least two measured dimensions.",
                "Supply two or more supported dimensions, or read the per-dimension evidence table.",
                TARGET_EVIDENCE_WEIGHTS,
            )
        for key, value in values.items():
            if (
                key not in TARGET_EVIDENCE_WEIGHTS
                or isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ToolRefusal(
                    "invalid evidence dimension",
                    f"{key} must be a supported finite score from 0 to 1.",
                    "Correct the evidence object.",
                    TARGET_EVIDENCE_WEIGHTS,
                )
        _, stats, ir = target_scoring_service.score_target(values)
        require_result(stats)
        data_manager.log_tool_usage(
            "score_drug_target",
            {"gene_symbol": gene_symbol, "evidence": values},
            description=f"Scored supplied evidence for {gene_symbol}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Target Druggability Score for {gene_symbol}",
            f"Overall score: {stats['overall_score']:.3f} ({stats['classification']})",
        ]
        for name, row in stats.get("component_scores", {}).items():
            lines.append(
                f"  {name}: {row['raw_score']:.2f} x {row['weight']:.2f} = {row['weighted_score']:.3f}"
            )
        if stats.get("evidence_missing"):
            lines.append(
                f"Missing (zero contribution, not measured): {', '.join(stats['evidence_missing'])}"
            )
        return "\n".join(lines)

    @tool
    def rank_targets(gene_list: str, disease_context: str = "") -> str:
        """Rank comma-separated ENSG gene IDs using Open Targets evidence. disease_context labels the report only; it does not condition scores."""
        genes = [g.strip() for g in gene_list.split(",") if g.strip()]
        if not 1 <= len(genes) <= 50:
            raise ToolRefusal(
                "invalid target list",
                "Supply 1–50 Ensembl gene IDs.",
                "Use a smaller comma-separated list.",
            )
        for gene in genes:
            require_ensembl(gene)
        targets = []
        bases = []
        for gene in genes:
            _, stats, _ = opentargets_service.score_target(ensembl_id=gene)
            require_result(stats)
            targets.append(
                (stats.get("approved_symbol", gene), stats["component_scores"])
            )
            bases.append(
                (stats.get("approved_symbol", gene), stats.get("component_basis", {}))
            )
        _, stats, ir = target_scoring_service.rank_targets(targets)
        require_result(stats)
        data_manager.log_tool_usage(
            "rank_targets",
            {"gene_list": gene_list, "disease_context": disease_context},
            description=f"Ranked {len(targets)} targets by the existing weighted score.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            "Drug Target Ranking",
            f"Targets ranked: {len(targets)}",
            f"Disease context (label only): {disease_context or 'none'}",
        ]
        for row in stats.get("ranked_targets", []):
            lines.append(
                f"{row['rank']}. {row['gene_symbol']}: {row['overall_score']:.3f} ({row['classification']})"
            )
        for symbol, basis in bases:
            for dimension, explanation in basis.items():
                lines.append(f"  {symbol} / {dimension}: {explanation}")
        return "\n".join(lines)

    @tool
    def search_compounds(query: str, source: str = "chembl", limit: int = 20) -> str:
        """Search ChEMBL by compound name, synonym or SMILES fragment. Returns identifiers, molecular properties and maximum clinical phase."""
        if source.lower() != "chembl":
            raise ToolRefusal(
                "unsupported compound source",
                source,
                "Use ChEMBL, or get_compound_properties for PubChem.",
                ["chembl"],
            )
        _, stats, ir = chembl_service.search_compounds(query=query, limit=limit)
        require_result(stats)
        data_manager.log_tool_usage(
            "search_compounds",
            {"query": query, "source": source, "limit": limit},
            description=f"Searched ChEMBL for {query}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [f"ChEMBL Search Results: {stats.get('n_results', 0)} compounds"]
        for row in stats.get("compounds", [])[:15]:
            lines.append(
                f"  {row['chembl_id']}: {row.get('pref_name')}; phase {row.get('max_phase')}; MW {row.get('molecular_weight')}; LogP {row.get('alogp')}; SMILES {row.get('canonical_smiles')}"
            )
        if stats.get("has_more"):
            lines.append("More results exist beyond this page.")
        return "\n".join(lines)

    @tool
    def get_compound_bioactivity(chembl_id: str, target_chembl_id: str = "") -> str:
        """Read ChEMBL assay measurements for a compound, optionally one target. Values retain original units and censoring relations; no cross-unit potency ranking."""
        _, stats, ir = chembl_service.get_bioactivity(
            chembl_id=chembl_id, target_chembl_id=target_chembl_id or None
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "get_compound_bioactivity",
            {"chembl_id": chembl_id, "target_chembl_id": target_chembl_id},
            description=f"Read bioactivity for {chembl_id}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Bioactivity for {chembl_id}: {stats.get('n_activities', 0)} records; {stats.get('coverage', '')}"
        ]
        for row in stats.get("activities", [])[:15]:
            lines.append(
                f"  {row['standard_type']} {row.get('standard_relation') or '?'} {row.get('standard_value')} {row.get('standard_units')}; {row.get('target_pref_name')} ({row.get('target_organism')})"
            )
        return "\n".join(lines)

    @tool
    def get_target_compounds(
        target_chembl_id: str, activity_type: str = "IC50", limit: int = 50
    ) -> str:
        """Rank ChEMBL compounds by best uncensored molar potency, converted to nM. Mass concentration, doses and censored bounds are reported but not ranked."""
        _, stats, ir = chembl_service.get_target_compounds(
            target_chembl_id=target_chembl_id, activity_type=activity_type, limit=limit
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "get_target_compounds",
            {
                "target_chembl_id": target_chembl_id,
                "activity_type": activity_type,
                "limit": limit,
            },
            description=f"Ranked comparable compounds for {target_chembl_id}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Compounds for target {target_chembl_id}: {stats.get('n_unique_compounds', 0)} unique compounds from {stats.get('n_activities', 0)} measurements",
            f"Not ranked: {stats.get('n_censored', 0)} censored bounds; {stats.get('n_not_comparable', 0)} not comparable ({', '.join(stats.get('units_not_comparable', []))}).",
        ]
        for row in stats.get("compounds", [])[:20]:
            lines.append(
                f"  {row['molecule_chembl_id']}: Best {activity_type}: {row['best_value_nM']} nM; {row['n_comparable']} comparable measurements"
            )
        if stats.get("has_more"):
            lines.append(
                f"Partial data: more records exist beyond the {limit}-record limit."
            )
        return "\n".join(lines)

    @tool
    def get_compound_properties(identifier: str, id_type: str = "name") -> str:
        """Read PubChem properties and Lipinski checks. id_type is name, cid, smiles or inchikey."""
        if id_type not in {"name", "cid", "smiles", "inchikey"}:
            raise ToolRefusal(
                "invalid identifier type",
                id_type,
                "Choose a PubChem identifier type.",
                ["name", "cid", "smiles", "inchikey"],
            )
        _, stats, ir = pubchem_service.get_compound_properties(
            identifier=identifier, id_type=id_type
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "get_compound_properties",
            {"identifier": identifier, "id_type": id_type},
            description=f"Read PubChem properties for {identifier}.",
            ir=ir,
            agent=agent_name,
        )
        return f"PubChem Properties for {identifier}:\n" + "\n".join(
            f"  {key}: {value}"
            for key, value in stats.items()
            if key != "analysis_type"
        )

    @tool
    def get_drug_indications(chembl_id: str) -> str:
        """Read Open Targets therapeutic indications, clinical phases and mechanisms for a ChEMBL molecule ID. These are not registry trial records."""
        _, stats, ir = opentargets_service.get_drug_indications(chembl_id=chembl_id)
        require_result(stats)
        data_manager.log_tool_usage(
            "get_drug_indications",
            {"chembl_id": chembl_id},
            description=f"Read indications for {chembl_id}.",
            ir=ir,
            agent=agent_name,
        )
        return f"Drug indications for {chembl_id}:\n" + "\n".join(
            f"  {key}: {value}"
            for key, value in stats.items()
            if key != "analysis_type"
        )

    @tool
    def check_drug_discovery_status() -> str:
        """List drug discovery modalities and available workspace datasets."""
        names = data_manager.list_modalities()
        return "Drug discovery workspace modalities: " + (
            ", ".join(names) if names else "none"
        )

    @tool
    def list_available_databases() -> str:
        """Check ChEMBL, Open Targets and PubChem using small JSON requests."""
        databases = {
            "ChEMBL": f"{CHEMBL_API_BASE}/status.json",
            "Open Targets": OPENTARGETS_GRAPHQL,
            "PubChem": f"{PUBCHEM_API_BASE}/compound/name/aspirin/property/MolecularWeight/JSON",
        }
        lines = ["Drug Discovery Database Connectivity"]
        with httpx.Client(timeout=10) as client:
            for name, url in databases.items():
                response = (
                    client.post(url, json={"query": "{ __typename }"})
                    if name == "Open Targets"
                    else client.get(url)
                )
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict) or body.get("errors"):
                    raise ToolFailure(
                        "database connectivity check did not finish",
                        f"{name} did not return a valid JSON object.",
                    )
                lines.append(f"  {name}: Reachable (HTTP {response.status_code})")
        return "\n".join(lines)

    tools = [
        search_drug_targets,
        score_drug_target,
        rank_targets,
        search_compounds,
        get_compound_bioactivity,
        get_target_compounds,
        get_compound_properties,
        get_drug_indications,
        check_drug_discovery_status,
        list_available_databases,
    ]
    for bound in tools:
        category = (
            "UTILITY"
            if bound in (check_drug_discovery_status, list_available_databases)
            else "ANNOTATE"
            if bound is get_drug_indications
            else "ANALYZE"
        )
        bound.metadata = {"categories": [category], "provenance": category != "UTILITY"}
        bound.tags = [category]
    return [apply_tool_contract(bound) for bound in tools]
