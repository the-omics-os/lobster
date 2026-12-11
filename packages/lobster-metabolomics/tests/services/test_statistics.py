"""Group statistics: small n, the reference group, the data scale, missing groups."""

import anndata as ad
import numpy as np
import pandas as pd


def _log_data(groups, effect=None, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(20, 0.1, (len(groups), 5))
    for group, shift in (effect or {}).items():
        X[np.array(groups) == group, 0] += shift
    obs = pd.DataFrame({"group": groups}, index=[f"s{i}" for i in range(len(groups))])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"f{j}" for j in range(5)]))


def test_the_reply_warns_when_a_rank_test_cannot_reach_significance(dm, tools):
    dm.store_modality("m", _log_data(["a"] * 3 + ["b"] * 3, {"b": 3.0}))
    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "m", "group_column": "group"}
    )
    assert "- Method: wilcoxon" in reply
    assert "smallest possible p-value of the rank test is 0.1" in reply
    assert "method='ttest'" in reply


def test_every_group_is_compared_with_the_named_reference(dm, tools):
    groups = ["control"] * 3 + ["case"] * 3 + ["drugB"] * 3
    dm.store_modality("m", _log_data(groups, {"drugB": 2.0, "case": -1.0}))
    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "m", "group_column": "group", "reference_group": "control"}
    )
    assert not reply.startswith("Tool error"), reply
    var = dm.get_modality("m_statistics").var
    assert abs(var["log2_fold_change_drugB"].iloc[0] - 2.0) < 0.3
    assert abs(var["log2_fold_change_case"].iloc[0] + 1.0) < 0.3
    assert "drugB vs control" in reply and "case vs control" in reply


def test_raw_intensities_are_refused_on_the_log_scale(dm, tools):
    rng = np.random.default_rng(0)
    X = rng.lognormal(10, 0.05, (6, 3))
    X[3:, 0] *= 2.0  # true log2FC 1.0
    obs = pd.DataFrame({"group": ["a"] * 3 + ["b"] * 3}, index=list("uvwxyz"))
    dm.store_modality("raw", ad.AnnData(X=X, obs=obs))

    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "raw", "group_column": "group"}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "data_scale='raw'" in reply

    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "raw", "group_column": "group", "data_scale": "raw"}
    )
    assert not reply.startswith("Tool error"), reply
    fc = dm.get_modality("raw_statistics").var["log2_fold_change"].iloc[0]
    assert abs(fc - 1.0) < 0.15


def test_rows_without_a_group_are_left_out_and_counted(dm, tools):
    groups = [None] * 4 + ["a"] * 4 + ["b"] * 4
    adata = _log_data(groups, {"b": 1.0})
    adata.obs["sample_type"] = ["QC"] * 4 + ["sample"] * 8
    dm.store_modality("m", adata)
    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "m", "group_column": "group"}
    )
    assert not reply.startswith("Tool error"), reply
    assert "Rows without a group (left out): 4" in reply


def test_a_group_with_fewer_than_three_rows_is_refused(dm, tools):
    dm.store_modality("m", _log_data(["a"] * 2 + ["b"] * 4))
    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "m", "group_column": "group"}
    )
    assert reply.startswith("Tool error (refused)"), reply


def test_qc_rows_inside_the_compared_groups_are_refused(dm, tools):
    adata = _log_data(["a"] * 4 + ["b"] * 4)
    adata.obs["sample_type"] = ["QC"] + ["sample"] * 7
    dm.store_modality("m", adata)
    reply = tools["run_metabolomics_statistics"].invoke(
        {"modality_name": "m", "group_column": "group"}
    )
    assert reply.startswith("Tool error (refused)"), reply
