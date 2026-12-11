"""Enrichment from a DE result says it ran one pooled list, and takes an organism."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.de_analysis_expert"
KEY = "de_results_ctrl_vs_treat"


def _session(tmp_path, monkeypatch, table):
    from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert

    calls = []

    def enrichment(self, gene_list, analysis_type="GO", **kwargs):
        calls.append({"genes": list(gene_list), **kwargs})
        stats = {
            "n_genes_input": len(gene_list),
            "enrichment_database": analysis_type,
            "n_terms_total": 0,
            "n_significant_terms": 0,
            "top_terms": [],
            "failed_gene_set_libraries": [],
        }
        ir = AnalysisStep(
            operation="enrichment",
            tool_name="run_pathway_enrichment",
            description="",
            library="gseapy",
            code_template="",
            imports=[],
            parameters={},
            parameter_schema={},
        )
        return pd.DataFrame(), stats, ir

    monkeypatch.setattr(BulkRNASeqService, "run_pathway_enrichment", enrichment)
    adata = ad.AnnData(np.ones((2, len(table))), var=pd.DataFrame(index=table.index))
    adata.uns[KEY] = {"results_df": table}
    adata.uns["de_current_results_key"] = KEY
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.modalities["de"] = adata
    return dm, factory_tools(de_analysis_expert, MODULE, dm), calls


def _table(lfc):
    genes = [f"GENE{i}" for i in range(len(lfc))]
    return pd.DataFrame({"padj": 0.01, "log2FoldChange": lfc}, index=genes)


def test_a_de_derived_list_is_named_as_one_pooled_list(tmp_path, monkeypatch):
    _, tools, calls = _session(tmp_path, monkeypatch, _table([2.0, 1.5, -1.0]))

    reply = tools["run_pathway_enrichment"].invoke(
        {"gene_list": [], "modality_name": "de"}
    )

    assert calls[0]["genes"] == ["GENE0", "GENE1", "GENE2"]
    assert (
        "- One pooled list: 2 up, 1 down (up and down are not tested separately)\n"
        in reply
    ), reply


def test_the_pooled_counts_are_of_the_genes_used_after_the_cap(tmp_path, monkeypatch):
    lfc = [1.0] * 450 + [-1.0] * 150
    table = _table(lfc)
    table["padj"] = np.linspace(0.001, 0.04, len(lfc))
    _, tools, calls = _session(tmp_path, monkeypatch, table)

    reply = tools["run_pathway_enrichment"].invoke(
        {"gene_list": [], "modality_name": "de"}
    )

    assert len(calls[0]["genes"]) == 500
    assert "- One pooled list: 450 up, 50 down" in reply, reply


@pytest.mark.parametrize("organism", [None, "human", "mouse"])
def test_organism_is_passed_with_human_as_default(tmp_path, monkeypatch, organism):
    dm, tools, calls = _session(tmp_path, monkeypatch, _table([1.0]))
    args = {"gene_list": ["TP53"]}
    if organism is not None:
        args["organism"] = organism

    reply = tools["run_pathway_enrichment"].invoke(args)

    assert parse_tool_error(reply) is None, reply
    assert calls[0]["organism"] == (organism or "human")
    activity = [
        a for a in dm.provenance.activities if a["type"] == "run_pathway_enrichment"
    ][-1]
    assert activity["parameters"]["organism"] == (organism or "human")
    assert f"- Organism: {organism or 'human'}\n" in reply


@pytest.mark.parametrize("organism", ["Human", "rat", "fly"])
def test_an_organism_without_these_libraries_is_refused(
    tmp_path, monkeypatch, organism
):
    dm, tools, calls = _session(tmp_path, monkeypatch, _table([1.0]))

    reply = tools["run_pathway_enrichment"].invoke(
        {"gene_list": ["TP53"], "organism": organism}
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert refusal.valid_values == ("human", "mouse")
    assert not calls
    assert not dm.provenance.activities


@pytest.mark.parametrize("gene_list", [[], ["TP53"]])
def test_a_named_unknown_modality_refuses_instead_of_ignoring_it(
    tmp_path, monkeypatch, gene_list
):
    dm, tools, calls = _session(tmp_path, monkeypatch, _table([1.0]))

    reply = tools["run_pathway_enrichment"].invoke(
        {"gene_list": gene_list, "modality_name": "missing"}
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "missing" in refusal.why
    assert "de" in refusal.valid_values
    assert not calls
    assert not dm.provenance.activities
    assert dm.list_modalities() == ["de"]
