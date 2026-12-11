"""Clinical evidence and combination-screen tools for drug discovery."""

import math
from typing import Callable, List

from langchain_core.tools import tool

from lobster.agents.drug_discovery.guards import require_ensembl, require_result
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal, require_modality


def create_clinical_tools(
    data_manager: DataManagerV2,
    opentargets_service,
    synergy_service,
    chembl_service,
    target_scoring_service,
    agent_name: str = "drug_discovery_expert",
) -> List[Callable]:
    """Create the five nonduplicated clinical tools."""

    @tool
    def score_drug_synergy(
        effect_a: float, effect_b: float, effect_ab: float, model: str = "bliss"
    ) -> str:
        """Score fractional inhibition (0–1) using Bliss or HSA. Loewe requires doses and IC50 values, not a single effect triplet."""
        if model == "loewe":
            raise ToolRefusal(
                "Loewe cannot score a single effect triplet",
                "Loewe additivity requires dose and IC50 values.",
                "Use combination_matrix with monotherapy dose-response arms for Bliss/HSA, or supply doses and IC50 values to a Loewe implementation.",
                valid_values=["bliss", "hsa"],
            )
        if model not in {"bliss", "hsa"}:
            raise ToolRefusal(
                "unknown synergy model",
                model,
                "Choose a supported model.",
                ["bliss", "hsa"],
            )
        if any(
            not math.isfinite(v) or not 0 <= v <= 1
            for v in (effect_a, effect_b, effect_ab)
        ):
            raise ToolRefusal(
                "invalid inhibition values",
                "Effects must be finite fractions from 0 to 1.",
                "Rescale the effects to fractional inhibition.",
            )
        method = (
            synergy_service.bliss_independence
            if model == "bliss"
            else synergy_service.hsa_model
        )
        _, stats, ir = method(effect_a, effect_b, effect_ab)
        require_result(stats)
        data_manager.log_tool_usage(
            "score_drug_synergy",
            {
                "effect_a": effect_a,
                "effect_b": effect_b,
                "effect_ab": effect_ab,
                "model": model,
            },
            description=f"Scored drug synergy using {model}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [f"Synergy scoring ({stats.get('model', model)}):"]
        for key, label in [
            ("excess", "Excess effect"),
            ("hsa_reference", "HSA reference"),
            ("effect_ab_expected", "Expected"),
            ("effect_ab_observed", "Observed"),
        ]:
            if key in stats:
                lines.append(f"  {label}: {stats[key]:.4f}")
        lines.append(
            f"  Classification: {stats.get('classification', 'unknown').upper()}"
        )
        return "\n".join(lines)

    @tool
    def combination_matrix(
        modality_name: str,
        drug_a_col: str,
        drug_b_col: str,
        response_col: str,
        model: str = "bliss",
    ) -> str:
        """Score a dose matrix with Bliss or HSA. Both drugs need zero-other-dose monotherapy arms; response must be fractional inhibition (0–1)."""
        adata = require_modality(data_manager, modality_name)
        result, stats, ir = synergy_service.score_combination_matrix(
            adata,
            drug_a_col=drug_a_col,
            drug_b_col=drug_b_col,
            response_col=response_col,
            model=model,
        )
        require_result(stats)
        name = f"{modality_name}_synergy_scored"
        data_manager.store_modality(name, result)
        data_manager.log_tool_usage(
            "combination_matrix",
            {
                "modality_name": modality_name,
                "drug_a_col": drug_a_col,
                "drug_b_col": drug_b_col,
                "response_col": response_col,
                "model": model,
            },
            description=f"Scored the combination matrix using {model}.",
            ir=ir,
            agent=agent_name,
        )
        return (
            f"Combination matrix scored ({model} model):\n"
            f"  Observations: {stats['n_observations']}\n"
            f"  Combination points: {stats['n_combination_points']}\n"
            f"  Monotherapy A: {stats['n_monotherapy_a']}\n"
            f"  Monotherapy B: {stats['n_monotherapy_b']}\n"
            f"  Synergistic: {stats['n_synergistic']}\n"
            f"  Additive: {stats['n_additive']}\n"
            f"  Antagonistic: {stats['n_antagonistic']}\n"
            f"  Mean synergy score: {stats.get('mean_synergy_score')}\n"
            f"  Stored as '{name}'"
        )

    @tool
    def get_drug_safety_profile(target_id: str) -> str:
        """Read curated Open Targets safety events for an Ensembl gene ID. No curated events does not establish safety."""
        require_ensembl(target_id)
        _, stats, ir = opentargets_service.get_safety_profile(target_id)
        require_result(stats)
        data_manager.log_tool_usage(
            "get_drug_safety_profile",
            {"target_id": target_id},
            description=f"Read curated safety events for {target_id}.",
            ir=ir,
            agent=agent_name,
        )
        return (
            f"Safety profile for {stats.get('approved_symbol', '')} ({target_id}):\n"
            f"  Risk level: {stats.get('risk_level', 'unknown').upper()}\n"
            f"  Safety events: {stats.get('n_safety_events', 0)}\n"
            f"  Categories: {stats.get('event_categories', {})}\n"
            f"  Affected tissues: {stats.get('affected_tissues', {})}\n"
            "  This count-based heuristic is not clinical safety evidence; no curated liability is absent evidence."
        )

    @tool
    def assess_clinical_tractability(target_id: str) -> str:
        """Read modality-specific Open Targets tractability buckets for an Ensembl gene ID."""
        require_ensembl(target_id)
        _, stats, ir = opentargets_service.assess_tractability(target_id)
        require_result(stats)
        data_manager.log_tool_usage(
            "assess_clinical_tractability",
            {"target_id": target_id},
            description=f"Read tractability buckets for {target_id}.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Tractability for {stats.get('approved_symbol', '')} ({target_id}):",
            f"  Overall: {'TRACTABLE' if stats.get('is_tractable') else 'NOT TRACTABLE'}",
            "  Bucket-presence heuristic only; antibody accessibility is not established by this verdict.",
        ]
        for modality, verdict in stats.get("modality_verdicts", {}).items():
            lines.append(
                f"  {modality}: {verdict['n_positive']}/{verdict['n_total']} positive assessments"
            )
            for assessment in verdict["assessments"]:
                lines.append(f"    {assessment['label']}: {assessment['value']}")
        return "\n".join(lines)

    @tool
    def compare_drug_candidates(candidates: str) -> str:
        """Compare ChEMBL compounds by their best uncensored molar IC50, converted to nM. Different targets and assays are not interchangeable."""
        ids = [c.strip() for c in candidates.split(",") if c.strip()]
        if len(ids) < 2:
            raise ToolRefusal(
                "too few drug candidates",
                "At least two ChEMBL IDs are needed.",
                "Supply comma-separated ChEMBL molecule IDs.",
            )
        rows = []
        records = []
        for identifier in ids:
            _, stats, ir = chembl_service.get_bioactivity(identifier)
            require_result(stats)
            records.append((identifier, ir))
            summary = stats.get("potency_summary", {}).get("IC50", {})
            best = summary.get("best_value_nM")
            value = f"{best:g}" if best is not None else "none in nM"
            rows.append(
                f"  {identifier}: Best IC50 (nM): {value}; "
                f"{summary.get('n_comparable', 0)} comparable; "
                f"{summary.get('n_censored', 0)} censored bounds; "
                f"{summary.get('n_not_comparable', 0)} not comparable "
                f"({', '.join(summary.get('units_not_comparable', []))}); "
                f"{stats.get('coverage', '')}"
            )
        # Validate every response before recording any member of the comparison.
        for identifier, ir in records:
            data_manager.log_tool_usage(
                "compare_drug_candidates",
                {"chembl_id": identifier},
                description=f"Read comparable potency for {identifier}.",
                ir=ir,
                agent=agent_name,
            )
        return "\n".join([f"Drug candidate comparison ({len(ids)} compounds):", *rows])

    tools = [
        score_drug_synergy,
        combination_matrix,
        get_drug_safety_profile,
        assess_clinical_tractability,
        compare_drug_candidates,
    ]
    for bound in tools:
        category = "QUALITY" if bound.name == "get_drug_safety_profile" else "ANALYZE"
        bound.metadata = {"categories": [category], "provenance": True}
        bound.tags = [category]
    return [apply_tool_contract(bound) for bound in tools]
