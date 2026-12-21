"""Enrichr calls: the organism is passed as given, and a failed library is never
hidden.

Evidence for the organism: gseapy 1.3.2 `enrichr.py:61` lowercases the name
and validates it against its own list. In the package venv, with no request
sent, `enrichr(organism="Human")` raised "Invalid organism 'Human'" and
`organism="human"` was accepted. The tests below replace gseapy with a fake
that applies the same rule, so they run offline.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from lobster.core.exceptions import InferenceRefused
from lobster.services.analysis.bulk_rnaseq_service import (
    BulkRNASeqError,
    BulkRNASeqService,
)
from lobster.services.analysis.pathway_enrichment_service import (
    PathwayEnrichmentError,
    PathwayEnrichmentService,
)

GENES = ["TP53", "BRCA1", "EGFR", "MYC", "AKT1"]
ROW = {
    "Term": "pathway A",
    "Overlap": "3/10",
    "P-value": 0.001,
    "Adjusted P-value": 0.01,
    "Genes": "TP53;MYC",
}


class Raw:
    """A reply returned as it is, for replies that are not well formed."""

    def __init__(self, reply):
        self.reply = reply


class FakeEnrichr:
    """Stands in for gseapy.enrichr. ``outcome(library)`` decides each call."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def __call__(self, gene_list, gene_sets, organism, **kwargs):
        library = gene_sets[0]
        self.calls.append({"library": library, "organism": organism})
        if organism.lower().strip() != organism:
            raise ValueError(f"Invalid organism '{organism}'.")
        result = self.outcome(library)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, Raw):
            return result.reply
        return SimpleNamespace(results=result)


def _rows(library):
    return pd.DataFrame([ROW])


def _failure(library):
    return RuntimeError(f"<html>Enrichr said no for {library}</html>")


def _html(library):
    return Raw(SimpleNamespace(results="<html>service unavailable</html>"))


def _no_results_attribute(library):
    return Raw(object())


def _missing_p_value(library):
    return pd.DataFrame([{"Term": "pathway A", "Overlap": "3/10"}])


@pytest.fixture
def fake_gp():
    with patch("lobster.services.analysis.pathway_enrichment_service.gp") as gp:
        yield gp


@pytest.fixture
def fake_gseapy():
    import gseapy

    with patch.object(gseapy, "enrichr", create=True) as enrichr:
        yield enrichr


# --- organism -------------------------------------------------------------


def test_bulk_enrichr_gets_the_organism_unchanged(fake_gseapy, tmp_path):
    fake_gseapy.side_effect = FakeEnrichr(_rows)

    BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
        GENES, analysis_type="GO"
    )

    assert {c.kwargs["organism"] for c in fake_gseapy.call_args_list} == {"human"}


def test_ora_enrichr_gets_the_organism_unchanged(fake_gp):
    fake_gp.enrichr.side_effect = FakeEnrichr(_rows)
    adata = _adata()

    PathwayEnrichmentService().over_representation_analysis(
        adata, GENES, organism="mouse"
    )

    assert {c.kwargs["organism"] for c in fake_gp.enrichr.call_args_list} == {"mouse"}


# --- all libraries failed: no success, nothing written --------------------


def test_bulk_all_libraries_failing_raises_and_names_them(fake_gseapy, tmp_path):
    fake_gseapy.side_effect = FakeEnrichr(_failure)

    with pytest.raises(BulkRNASeqError) as info:
        BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
            GENES, analysis_type="GO"
        )

    message = str(info.value)
    assert "GO_Biological_Process_2023" in message
    assert "GO_Cellular_Component_2023" in message


def test_ora_all_libraries_failing_raises_before_anything_is_written(fake_gp):
    fake_gp.enrichr.side_effect = FakeEnrichr(_failure)
    adata = _adata()

    with pytest.raises(PathwayEnrichmentError):
        PathwayEnrichmentService().over_representation_analysis(
            adata, GENES, store_in_uns=True
        )

    assert "pathway_enrichment" not in adata.uns


# --- valid empty response is a success -----------------------------------


def test_bulk_valid_empty_response_is_a_success(fake_gseapy, tmp_path):
    fake_gseapy.side_effect = FakeEnrichr(lambda library: pd.DataFrame())

    df, stats, _ = BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
        GENES, analysis_type="GO"
    )

    assert df.empty
    assert stats["n_significant_terms"] == 0
    assert stats["failed_gene_set_libraries"] == []


def test_ora_valid_empty_response_is_a_success(fake_gp):
    fake_gp.enrichr.side_effect = FakeEnrichr(lambda library: pd.DataFrame())
    adata = _adata()

    _, stats, _ = PathwayEnrichmentService().over_representation_analysis(
        adata, GENES, store_in_uns=True
    )

    assert stats["n_terms_total"] == 0
    assert "pathway_enrichment" in adata.uns


# --- mixed: keep the successes, name the failures -------------------------


def _mixed(library):
    if library == "GO_Cellular_Component_2023":
        return _failure(library)
    return _rows(library)


def test_bulk_mixed_keeps_successes_and_names_the_failed_library(fake_gseapy, tmp_path):
    fake_gseapy.side_effect = FakeEnrichr(_mixed)

    df, stats, _ = BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
        GENES, analysis_type="GO"
    )

    assert set(df["gene_set_library"]) == {
        "GO_Biological_Process_2023",
        "GO_Molecular_Function_2023",
    }
    assert stats["failed_gene_set_libraries"] == ["GO_Cellular_Component_2023"]


def test_ora_mixed_keeps_successes_and_names_the_failed_library(fake_gp):
    fake_gp.enrichr.side_effect = FakeEnrichr(
        lambda library: (
            _failure(library) if library == "Reactome_2022" else _rows(library)
        )
    )
    adata = _adata()

    result, stats, _ = PathwayEnrichmentService().over_representation_analysis(
        adata,
        GENES,
        databases=["GO_Biological_Process_2023", "Reactome_2022"],
        store_in_uns=True,
    )

    stored = result.uns["pathway_enrichment"]["results"]
    assert {row["database"] for row in stored} == {"GO_Biological_Process_2023"}
    assert stats["failed_libraries"] == ["Reactome_2022"]


# --- terminal exceptions are not hidden ---------------------------------


def test_bulk_inference_refusal_passes_through(fake_gseapy, tmp_path):
    fake_gseapy.side_effect = FakeEnrichr(lambda library: InferenceRefused("policy"))

    with pytest.raises(InferenceRefused):
        BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
            GENES, analysis_type="GO"
        )


def _adata():
    import anndata as ad
    import numpy as np

    return ad.AnnData(
        X=np.zeros((2, 2)),
        obs=pd.DataFrame(index=["a", "b"]),
        var=pd.DataFrame(index=["g1", "g2"]),
    )


def test_tool_all_libraries_failing_is_a_failure_reply_not_a_result(
    fake_gseapy, tmp_path, monkeypatch
):
    from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    monkeypatch.chdir(tmp_path)
    fake_gseapy.side_effect = FakeEnrichr(_failure)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(
        de_analysis_expert, "lobster.agents.transcriptomics.de_analysis_expert", dm
    )

    reply = tools["run_pathway_enrichment"].invoke({"gene_list": GENES})

    assert reply.startswith(
        "Tool error (failed): run_pathway_enrichment did not finish"
    ), reply
    assert "Analysis Complete" not in reply
    assert not [
        a for a in dm.provenance.activities if a["type"] == "run_pathway_enrichment"
    ]


def test_tool_mixed_result_says_it_is_incomplete(fake_gseapy, tmp_path, monkeypatch):
    from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    monkeypatch.chdir(tmp_path)
    fake_gseapy.side_effect = FakeEnrichr(_mixed)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(
        de_analysis_expert, "lobster.agents.transcriptomics.de_analysis_expert", dm
    )

    reply = tools["run_pathway_enrichment"].invoke({"gene_list": GENES})

    assert "results are incomplete" in reply
    assert "GO_Cellular_Component_2023" in reply


# --- malformed replies count as failed, not completed -----------------------


@pytest.mark.parametrize("reply", [_html, _no_results_attribute, _missing_p_value])
def test_bulk_malformed_replies_only_is_an_error(fake_gseapy, tmp_path, reply):
    fake_gseapy.side_effect = FakeEnrichr(reply)

    with pytest.raises(BulkRNASeqError, match="Every enrichment library failed"):
        BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
            GENES, analysis_type="GO"
        )


@pytest.mark.parametrize("reply", [_html, _no_results_attribute, _missing_p_value])
def test_ora_malformed_replies_only_writes_nothing(fake_gp, reply):
    fake_gp.enrichr.side_effect = FakeEnrichr(reply)
    adata = _adata()

    with pytest.raises(PathwayEnrichmentError, match="Every enrichment library"):
        PathwayEnrichmentService().over_representation_analysis(
            adata, GENES, store_in_uns=True
        )

    assert "pathway_enrichment" not in adata.uns


def _malformed_plus_valid(library):
    if library == "GO_Cellular_Component_2023":
        return _html(library)
    return _rows(library)


def test_bulk_malformed_plus_valid_keeps_valid_and_names_the_bad_library(
    fake_gseapy, tmp_path
):
    fake_gseapy.side_effect = FakeEnrichr(_malformed_plus_valid)

    df, stats, _ = BulkRNASeqService(results_dir=tmp_path).run_pathway_enrichment(
        GENES, analysis_type="GO"
    )

    assert set(df["gene_set_library"]) == {
        "GO_Biological_Process_2023",
        "GO_Molecular_Function_2023",
    }
    assert stats["failed_gene_set_libraries"] == ["GO_Cellular_Component_2023"]


def test_ora_malformed_plus_valid_keeps_valid_and_names_the_bad_library(fake_gp):
    fake_gp.enrichr.side_effect = FakeEnrichr(
        lambda library: (
            _missing_p_value(library) if library == "Reactome_2022" else _rows(library)
        )
    )
    adata = _adata()

    result, stats, _ = PathwayEnrichmentService().over_representation_analysis(
        adata,
        GENES,
        databases=["GO_Biological_Process_2023", "Reactome_2022"],
        store_in_uns=True,
    )

    stored = result.uns["pathway_enrichment"]["results"]
    assert {row["database"] for row in stored} == {"GO_Biological_Process_2023"}
    assert stats["failed_libraries"] == ["Reactome_2022"]
