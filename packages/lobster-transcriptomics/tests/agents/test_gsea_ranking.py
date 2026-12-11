"""Signed p-value GSEA rankings use raw p-values, not adjusted p-values."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import lobster.services.analysis.pathway_enrichment_service as pathway
from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools


@pytest.fixture
def context(tmp_path, monkeypatch):
    genes = [f"G{i}" for i in range(30)]
    results = pd.DataFrame(
        {
            "log2FoldChange": [2.0] * 15 + [-2.0] * 15,
            "pvalue": [0.0, *np.geomspace(1e-8, 0.1, 29)],
            "padj": [0.2] * 30,
        },
        index=genes,
    )
    adata = ad.AnnData(
        np.ones((6, 30)),
        obs=pd.DataFrame(index=[f"S{i}" for i in range(6)]),
        var=pd.DataFrame(index=genes),
    )
    adata.uns["de_results_ctrl_vs_treat"] = {"results_df": results}
    adata.uns["de_current_results_key"] = "de_results_ctrl_vs_treat"
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("bulk", adata)
    calls = []

    def prerank(**kwargs):
        calls.append(kwargs["rnk"].copy())
        return SimpleNamespace(
            res2d=pd.DataFrame([{"Term": "set A", "NES": 1.5, "FDR q-val": 0.1}])
        )

    monkeypatch.setattr(pathway, "gp", SimpleNamespace(prerank=prerank))
    tools = factory_tools(
        de_analysis_expert,
        "lobster.agents.transcriptomics.de_analysis_expert",
        dm,
    )
    return dm, tools, calls, results


def _run(tools, **kwargs):
    return tools["run_gsea_analysis"].invoke(
        {"modality_name": "bulk", "databases": ["GO_Biological_Process_2023"], **kwargs}
    )


def test_signed_pvalue_uses_raw_p(context):
    dm, tools, calls, results = context

    reply = _run(tools, ranking_metric="signed_pvalue")

    assert parse_tool_error(reply) is None, reply
    scores = calls[0].set_index("gene")["score"].reindex(results.index)
    expected = -np.log10(results["pvalue"].clip(lower=1e-300)) * np.sign(
        results["log2FoldChange"]
    )
    np.testing.assert_allclose(scores, expected)
    assert np.isfinite(scores).all()
    assert scores.loc["G0"] == 300
    assert dm.get_modality("bulk_gsea").uns["gsea_results"]["results"][0]["Term"] == "set A"


def test_existing_default_rank_stays_log2fc(context):
    _, tools, calls, results = context

    reply = _run(tools)

    assert parse_tool_error(reply) is None, reply
    scores = calls[0].set_index("gene")["score"].reindex(results.index)
    np.testing.assert_array_equal(scores, results["log2FoldChange"])


def test_signed_pvalue_requires_raw_p(context):
    dm, tools, calls, _ = context
    source = dm.get_modality("bulk")
    stored = source.uns["de_results_ctrl_vs_treat"]
    stored["results_df"] = stored["results_df"].drop(columns="pvalue")

    reply = _run(tools, ranking_metric="signed_pvalue")

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "raw p-value" in refusal.why, reply
    assert calls == []
    assert list(dm.list_modalities()) == ["bulk"]


@pytest.mark.parametrize(
    "change, reason",
    [
        ("duplicate", "duplicate gene"),
        ("infinite", "not finite"),
    ],
)
def test_a_ranking_with_duplicates_or_infinite_scores_is_refused(
    context, change, reason
):
    dm, tools, calls, results = context
    table = results.copy()
    if change == "duplicate":
        table.index = ["G0", *table.index[:-1]]
    else:
        table.iloc[3, table.columns.get_loc("log2FoldChange")] = np.inf
    adata = dm.get_modality("bulk")
    adata.uns["de_results_ctrl_vs_treat"] = {"results_df": table}

    reply = _run(tools)

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert reason in refusal.why, reply
    assert not calls
    assert "bulk_gsea" not in dm.list_modalities()


@pytest.mark.parametrize(
    "metric, column",
    [
        ("log2fc", "log2FoldChange"),
        ("signed_pvalue", "log2FoldChange"),
        ("signed_pvalue", "pvalue"),
    ],
)
def test_missing_ranking_values_are_not_silently_replaced_by_zero(
    context, metric, column
):
    dm, tools, calls, results = context
    table = results.copy()
    table.loc["G3", column] = np.nan
    dm.get_modality("bulk").uns["de_results_ctrl_vs_treat"] = {"results_df": table}

    reply = _run(tools, ranking_metric=metric)

    error = parse_tool_error(reply)
    assert error is not None and error.refused, reply
    assert "not finite" in error.why
    assert "G3" in error.why
    assert not calls
    assert "bulk_gsea" not in dm.list_modalities()
