"""Executed transcriptomics tool contracts on real data and recorded responses."""

import pytest

from lobster.testing.contract_kit import Skip, SkipReason, ToolContractTestMixin

from .contract_cases import de_recorded_cases, de_tool_cases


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
