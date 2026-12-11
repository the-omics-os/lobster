"""Executed transcriptomics tool contracts on real data and recorded responses."""

import pytest

from lobster.testing.contract_kit import Skip, SkipReason, ToolContractTestMixin

from .contract_cases import (
    de_recorded_cases,
    de_tool_cases,
    parent_recorded_cases,
    parent_tool_cases,
)


@pytest.mark.contract
class TestTranscriptomicsToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.transcriptomics_expert"
    factory_name = "transcriptomics_expert"
    expected_tools = {
        "check_data_status",
        "create_analysis_summary",
        "assess_data_quality",
        "filter_and_normalize",
        "select_variable_features",
        "run_pca",
        "compute_neighbors_and_embed",
        "cluster_cells",
        "subcluster_cells",
        "evaluate_clustering_quality",
        "find_marker_genes",
        "detect_doublets",
        "integrate_batches",
        "compute_trajectory",
        "import_bulk_counts",
        "merge_sample_metadata",
        "assess_bulk_sample_quality",
        "filter_bulk_genes",
        "normalize_bulk_counts",
        "detect_batch_effects",
        "convert_gene_identifiers",
        "prepare_bulk_for_de",
    }

    tool_contract_skips = {
        "convert_gene_identifiers": Skip(
            SkipReason.NETWORK, "Covered by the recorded-response contract case."
        )
    }

    def tool_cases(self):
        return parent_tool_cases()

    def recorded_response_cases(self):
        return parent_recorded_cases()


@pytest.mark.contract
class TestDEAnalysisToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.de_analysis_expert"
    factory_name = "de_analysis_expert"
    expected_tools = {
        "create_pseudobulk_matrix",
        "prepare_de_design",
        "validate_experimental_design",
        "suggest_de_formula",
        "run_differential_expression",
        "run_de_with_formula",
        "run_bulk_de_direct",
        "filter_de_results",
        "export_de_results",
        "run_gsea_analysis",
        "extract_and_export_de_results",
        "iterate_de_analysis",
        "compare_de_iterations",
        "run_pathway_enrichment",
    }

    tool_contract_skips = {
        name: Skip(
            SkipReason.NETWORK, "Covered by the recorded-response contract case."
        )
        for name in ("run_pathway_enrichment", "run_gsea_analysis")
    }

    def tool_cases(self):
        return de_tool_cases()

    def recorded_response_cases(self):
        return de_recorded_cases()
