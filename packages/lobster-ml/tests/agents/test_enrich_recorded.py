"""enrich_pathways_for_selected_features against a recorded INDRA Discovery reply.

The network call is replaced by the recorded result, so the tool's reply and its
failure path are asserted on data without the REST API (no skip)."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import FAILED_PREFIX
from lobster.services.analysis.pathway_enrichment_bridge_service import (
    PathwayEnrichmentBridgeService,
    PathwayEnrichmentError,
)

AGENT = "machine_learning_expert"
MOD = "sel"

# Recorded shape of PathwayEnrichmentBridgeService.enrich_selected_features.
RECORDED_STATS = {
    "selection_method": "stability",
    "n_genes_selected": 12,
    "sources": ["go", "reactome"],
    "n_pathways_tested": 340,
    "n_pathways_significant": 2,
    "fdr_threshold": 0.05,
    "top_pathways": [
        {
            "pathway_name": "Interferon signaling",
            "fdr": 0.0012,
            "overlap_count": 5,
            "gene_overlap": "ISG15,MX1,IFIT1,OAS1,STAT1",
        },
        {
            "pathway_name": "Innate immune system",
            "fdr": 0.0231,
            "overlap_count": 7,
            "gene_overlap": "TLR4,NFKB1,IL6",
        },
    ],
}


def _store(dm):
    dm.store_modality(
        MOD,
        ad.AnnData(
            X=np.zeros((4, 3)),
            obs=pd.DataFrame(index=[f"s{i}" for i in range(4)]),
            var=pd.DataFrame(
                {"stability_selected": [True, True, False]},
                index=["ISG15", "MX1", "GAPDH"],
            ),
        ),
    )


def test_recorded_reply_names_the_recorded_pathways(dm, run_tool, monkeypatch):
    _store(dm)

    def recorded(self, **kwargs):
        return kwargs["adata"], RECORDED_STATS, None

    monkeypatch.setattr(
        PathwayEnrichmentBridgeService, "enrich_selected_features", recorded
    )
    reply, status = run_tool(
        AGENT, dm, "enrich_pathways_for_selected_features", modality_name=MOD
    )
    assert status == "success", reply
    assert "Pathways found: 340" in reply
    assert "Significant (FDR < 0.05): 2" in reply
    assert "Interferon signaling" in reply


def test_unreachable_service_is_a_failure_not_an_error_text(dm, run_tool, monkeypatch):
    _store(dm)

    def unreachable(self, **kwargs):
        raise PathwayEnrichmentError("connection timed out")

    monkeypatch.setattr(
        PathwayEnrichmentBridgeService, "enrich_selected_features", unreachable
    )
    reply, status = run_tool(
        AGENT, dm, "enrich_pathways_for_selected_features", modality_name=MOD
    )
    assert status == "error"
    assert reply.startswith(FAILED_PREFIX), reply
    assert "connection timed out" in reply
