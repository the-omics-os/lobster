"""Executed transcriptomics tool contracts on real data and recorded responses."""

import pytest

from lobster.testing.contract_kit import Skip, SkipReason, ToolContractTestMixin

from .contract_cases import (
    annotation_recorded_cases,
    annotation_tool_cases,
    de_recorded_cases,
    de_tool_cases,
    parent_chain_cases,
    parent_param_effect_cases,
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

    def chain_cases(self):
        return parent_chain_cases()

    def param_effect_cases(self):
        return parent_param_effect_cases()


@pytest.mark.contract
class TestAnnotationToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.annotation_expert"
    factory_name = "annotation_expert"
    expected_tools = {
        "annotate_cell_types_auto",
        "score_gene_set",
        "manually_annotate_clusters",
        "collapse_clusters_to_celltype",
        "mark_clusters_as_debris",
        "suggest_debris_clusters",
        "review_annotation_assignments",
        "apply_annotation_template",
        "export_annotation_mapping",
        "import_annotation_mapping",
        "annotate_cell_types_semantic",
    }
    optional_tools = {"annotate_cell_types_semantic": "lobster.vector.service"}
    tool_contract_skips = {
        "annotate_cell_types_semantic": Skip(
            SkipReason.NETWORK, "Covered by the recorded vector-backend response case."
        )
    }

    def tool_cases(self):
        return annotation_tool_cases()

    def recorded_response_cases(self):
        return annotation_recorded_cases()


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
