"""enrich_pathways_for_selected_features against a recorded INDRA Discovery reply.

The network call is replaced by the recorded result, so the tool's reply and its
failure path are asserted on data without the REST API (no skip)."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.protocol import FAILED_PREFIX
from lobster.services.analysis.pathway_enrichment_bridge_service import (
    PathwayEnrichmentBridgeService,
    PathwayEnrichmentError,
)
from lobster.testing.contract_kit import (
    RecordedResponse,
    RecordedResponseCase,
    ToolContractTestMixin,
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


def _assert_saved_enrichment(reply, dm):
    summary = dm.get_modality(MOD).uns["pathway_enrichment"]
    assert summary["selection_method"] == "stability_selected"
    assert summary["n_genes_selected"] == 2
    assert summary["n_pathways_significant"] == 2
    assert summary["top_pathways"][0]["pathway_name"] == "Interferon signaling"
    assert summary["top_pathways"][0]["fdr"] == 0.0012
    csv_path = Path(summary["csv_file"])
    assert csv_path == dm.workspace_path / f"{MOD}_pathway_enrichment.csv"
    rows = pd.read_csv(csv_path)
    assert len(rows) == 2
    assert rows["pathway_id"].tolist() == ["GO:0034340", "R-HSA-168249"]
    assert rows["source"].tolist() == ["go", "reactome"]
    assert rows["fdr"].tolist() == [0.0012, 0.0231]
    assert rows["gene_overlap"].tolist() == ["ISG15,MX1", "MX1"]
    assert rows["overlap_count"].tolist() == [2, 1]
    assert rows["source_modality"].tolist() == [MOD, MOD]
    assert "Pathways found: 2" in str(reply)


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


# HTTP fixture in INDRA's source -> pathway-list format. Unlike RECORDED_STATS,
# it runs the real bridge, including storage and provenance.
INDRA_RESPONSE = RecordedResponse(
    r"discovery\.indra\.bio/api/discrete_analysis",
    json.dumps(
        {
            "go": [
                {
                    "curie": "GO:0034340",
                    "name": "Interferon signaling",
                    "p_value": 0.0001,
                    "q_value": 0.0012,
                    "gene_overlap": ["ISG15", "MX1"],
                    "pathway_size": 100,
                }
            ],
            "reactome": [
                {
                    "curie": "R-HSA-168249",
                    "name": "Innate immune system",
                    "p_value": 0.002,
                    "q_value": 0.0231,
                    "gene_overlap": ["MX1"],
                    "pathway_size": 80,
                }
            ],
        }
    ).encode(),
)


def _store_http_input(dm, monkeypatch):
    _store(dm)


class _EnrichmentHTTPContract(ToolContractTestMixin):
    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "enrich_pathways_for_selected_features",
                {"modality_name": MOD},
                _store_http_input,
                _assert_saved_enrichment,
                [INDRA_RESPONSE],
                writes=("uns:pathway_enrichment",),
            )
        ]


@pytest.mark.parametrize("agent", [AGENT, "feature_selection_expert"])
def test_indra_http_recorded_case(agent, tmp_path):
    """Run the kit's recorded, HTML, truncated and 429 variants for both owners."""
    contract = _EnrichmentHTTPContract()
    contract.agent_module = f"lobster.agents.machine_learning.{agent}"
    contract.factory_name = agent
    contract.test_recorded_response_cases(tmp_path)
