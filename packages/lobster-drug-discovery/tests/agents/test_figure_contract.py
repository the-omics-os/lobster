"""Executed contracts for the merged drug-discovery and chemistry tool surfaces.

No live APIs or model downloads: recorded cases exercise the real services and
must reject HTML, truncated JSON and rate limits without writing data or history.
"""

import pytest
from .kit_cases import (
    SCORE_ARGS,
    SYNERGY_ARGS,
    check_score,
    chem_local_cases,
    chem_recorded_cases,
    chem_skips,
    drug_local_cases,
    drug_recorded_cases,
    plm_cases,
    plm_skips,
    setup_reference,
    synergy_check,
)
from .kit_evidence_cases import evidence_recorded_cases

from lobster.testing.contract_kit import ChainCase, ChainStep, ToolContractTestMixin


@pytest.mark.contract
class TestDrugDiscoveryExpertToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "drug_discovery_expert"
    expected_tools = {
        "search_drug_targets",
        "score_drug_target",
        "rank_targets",
        "search_compounds",
        "get_compound_bioactivity",
        "get_target_compounds",
        "get_compound_properties",
        "get_drug_indications",
        "check_drug_discovery_status",
        "list_available_databases",
        "score_drug_synergy",
        "combination_matrix",
        "get_drug_safety_profile",
        "assess_clinical_tractability",
        "compare_drug_candidates",
        "predict_mutation_effect",
        "extract_protein_embedding",
        "compare_variant_sequences",
        "get_pharmacogenomic_evidence",
        "summarize_mutation_list",
        "resolve_biomedical_identifier",
        "curate_target_bioactivity",
        "search_trial_registry",
    }
    tool_contract_skips = plm_skips()

    def tool_cases(self):
        return drug_local_cases() + plm_cases()

    def recorded_response_cases(self):
        return drug_recorded_cases() + evidence_recorded_cases()

    def figure_tool_cases(self):
        # Legacy figure coverage inspects setups but does not see recorded cases.
        # Include their recipes without bypassing the kit's recorded execution.
        return self.tool_cases() + self.recorded_response_cases()

    def chain_cases(self):
        return [
            ChainCase(
                "supplied_evidence_then_synergy",
                setup_reference,
                [
                    ChainStep("score_drug_target", SCORE_ARGS, check_score),
                    ChainStep("score_drug_synergy", SYNERGY_ARGS, synergy_check()),
                ],
            )
        ]


@pytest.mark.contract
class TestCheminformaticsExpertToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.cheminformatics_expert"
    factory_name = "cheminformatics_expert"
    expected_tools = {
        "calculate_descriptors",
        "lipinski_check",
        "fingerprint_similarity",
        "predict_admet",
        "prepare_molecule_3d",
        "cas_to_smiles",
        "search_similar_compounds",
        "identify_binding_site",
        "compare_molecules",
    }
    tool_contract_skips = chem_skips()

    def tool_cases(self):
        return chem_local_cases()

    def recorded_response_cases(self):
        return chem_recorded_cases()

    def figure_tool_cases(self):
        return self.tool_cases() + self.recorded_response_cases()

    def test_prepare_molecule_3d_is_provenance_utility(self, tmp_path):
        with self._context(tmp_path / "metadata") as ctx:
            metadata = ctx.tools["prepare_molecule_3d"].metadata
            assert metadata["categories"] == ["UTILITY"]
            assert metadata["provenance"] is True
