"""A library that fails leaves the other libraries' results; the reply names it.

The core service reports the failed libraries in its stats. The proteomics
service must pass them on, and the tool reply must say which libraries are
missing from the results.
"""

import importlib
from unittest.mock import MagicMock, patch

import anndata as ad
import numpy as np

from lobster.services.analysis.proteomics_pathway_service import (
    ProteomicsPathwayService,
)

FAILED = "KEGG_2021_Human"


def _de_adata():
    adata = ad.AnnData(np.zeros((2, 1)))
    adata.uns["differential_expression"] = {
        "significant_results": [
            {"protein": f"G{i}", "p_adjusted": 1e-4, "log2_fold_change": 2.0}
            for i in range(12)
        ]
    }
    return adata


def _core_with_one_failed_library(self, adata, gene_list, **_):
    """The core keeps the answered library and lists the one that failed."""
    adata.uns["pathway_enrichment"] = {
        "results": [
            {"Term": "Cell cycle", "Adjusted P-value": 0.001, "database": "GO"}
        ]
    }
    stats = {"failed_libraries": [FAILED], "n_genes_significant": 12}
    return adata, stats, None


def test_service_passes_the_failed_libraries_on():
    with patch(
        "lobster.services.analysis.pathway_enrichment_service."
        "PathwayEnrichmentService.over_representation_analysis",
        _core_with_one_failed_library,
    ):
        _, stats, _ = ProteomicsPathwayService().run_enrichment(
            _de_adata(), databases="go_reactome_kegg"
        )

    assert stats["failed_libraries"] == [FAILED]


def test_reply_names_the_failed_library_next_to_the_results(tmp_path):
    module = importlib.import_module("lobster.agents.proteomics.de_analysis_expert")
    adata = _de_adata()
    service = MagicMock()
    service.run_enrichment.return_value = (
        adata,
        {
            "n_genes_input": 12,
            "n_genes_significant": 12,
            "n_significant_terms": 1,
            "n_total_terms": 1,
            "top_terms": [{"term": "Cell cycle", "p_value": 0.001, "overlap": "4/30", "database": "GO"}],
            "databases_queried": ["GO_Biological_Process_2023", FAILED],
            "failed_libraries": [FAILED],
        },
        None,
    )
    manager = MagicMock()
    manager.list_modalities.return_value = ["proteins_de"]
    manager.get_modality.return_value = adata
    from lobster.agents import expert_builder

    assert hasattr(expert_builder, "create_llm")
    with (
        patch.object(expert_builder, "create_llm", return_value=MagicMock()),
        patch.object(expert_builder, "create_react_agent", side_effect=lambda **kw: kw),
        patch(
            "lobster.services.analysis.proteomics_pathway_service."
            "ProteomicsPathwayService",
            return_value=service,
        ),
    ):
        agent = module.de_analysis_expert(manager, workspace_path=tmp_path)
        tool = {t.name: t for t in agent["tools"]}["run_pathway_enrichment"]
        reply = tool.invoke({"modality_name": "proteins_de", "databases": "go_reactome_kegg"})

    assert "Warning" in reply, reply
    assert FAILED in reply.split("Warning", 1)[1].split("\n", 1)[0], reply
