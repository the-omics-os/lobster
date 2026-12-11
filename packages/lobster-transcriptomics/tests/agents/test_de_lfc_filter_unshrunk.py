"""An |LFC| cut after the test is named as a post-hoc filter on the values it used."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.de_analysis_expert"
KEY = "de_results_ctrl_vs_treat"
NOTE = (
    "- Note: the |LFC| cut is a post-hoc filter on {values} log2 fold changes, "
    "not a threshold test (padj tests LFC = 0)\n"
)


def _filter_reply(tmp_path, stats, lfc_threshold):
    table = pd.DataFrame(
        {"padj": [0.01, 0.01, 0.2], "log2FoldChange": [2.0, -0.5, 3.0], "baseMean": 50.0},
        index=["A", "B", "C"],
    )
    adata = ad.AnnData(np.ones((2, 3)), var=pd.DataFrame(index=table.index))
    adata.uns[KEY] = {"results_df": table, **stats}
    adata.uns["de_current_results_key"] = KEY
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.modalities["de"] = adata
    tools = factory_tools(de_analysis_expert, MODULE, dm)
    return tools["filter_de_results"].invoke(
        {"modality_name": "de", "lfc_threshold": lfc_threshold}
    )


@pytest.mark.parametrize(
    "stats, values",
    [
        ({"analysis_stats": {"lfc_shrinkage_applied": True}}, "shrunk"),
        ({"analysis_stats": {"lfc_shrinkage_applied": False}}, "unshrunk"),
        ({}, "stored"),
    ],
)
def test_filter_names_the_cut_as_post_hoc(tmp_path, stats, values):
    reply = _filter_reply(tmp_path, stats, 1.0)

    assert NOTE.format(values=values) in reply, reply
    assert "- Passing filters: 1 " in reply


def test_filter_without_an_lfc_cut_has_no_note(tmp_path):
    reply = _filter_reply(tmp_path, {"analysis_stats": {"lfc_shrinkage_applied": True}}, 0.0)

    assert "post-hoc" not in reply


def _pseudobulk():
    rng = np.random.default_rng(0)
    counts = rng.negative_binomial(20, 0.3, size=(8, 60)).astype(float)
    counts[4:, :10] *= 4
    obs = pd.DataFrame(
        {"condition": pd.Categorical(["control"] * 4 + ["treated"] * 4)},
        index=[f"sample_{i}" for i in range(8)],
    )
    return ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=[f"gene_{i}" for i in range(60)]))


@pytest.mark.parametrize("lfc_threshold", [0.0, 1.0])
def test_formula_de_names_the_cut_as_post_hoc(tmp_path, monkeypatch, lfc_threshold):
    monkeypatch.chdir(tmp_path)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.modalities["pb"] = _pseudobulk()
    tools = factory_tools(de_analysis_expert, MODULE, dm)

    reply = tools["run_de_with_formula"].invoke(
        {
            "pseudobulk_modality": "pb",
            "formula": "~condition",
            "contrast": ["condition", "treated", "control"],
            "lfc_threshold": lfc_threshold,
        }
    )

    stats = dm.modalities["pb"].uns[
        "de_results_formula_condition_treated_vs_control"
    ]["analysis_stats"]
    values = "shrunk" if stats["lfc_shrinkage_applied"] else "unshrunk"
    if lfc_threshold:
        assert NOTE.format(values=values) in reply, reply
    else:
        assert "post-hoc" not in reply, reply
