"""Supervised models: small classes, and a permutation test of the cross-validated Q2."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.analysis.metabolomics_analysis_service import (
    MetabolomicsAnalysisService,
)


def _design(signal, n_per_group=6, seed=0):
    """12 samples x 200 features; with signal, 10 features shift by 2.5 SD."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (2 * n_per_group, 200))
    if signal:
        X[n_per_group:, :10] += 2.5
    obs = pd.DataFrame(
        {"group": ["a"] * n_per_group + ["b"] * n_per_group},
        index=[f"s{i}" for i in range(2 * n_per_group)],
    )
    return ad.AnnData(X=X, obs=obs)


def test_plsda_runs_at_three_per_class(dm, tools):
    dm.store_modality("m", _design(True, n_per_group=3))
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": "plsda", "group_column": "group"}
    )
    assert not reply.startswith("Tool error"), reply
    assert "X_plsda" in dm.get_modality("m_plsda").obsm


@pytest.mark.parametrize("method", ["plsda", "oplsda"])
def test_a_class_below_three_is_refused(dm, tools, method):
    dm.store_modality("m", _design(True, n_per_group=2))
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": method, "group_column": "group"}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "pca" in reply.lower()


@pytest.mark.parametrize("method", ["run_pls_da", "run_opls_da"])
def test_the_permutation_test_separates_signal_from_noise(method):
    service = MetabolomicsAnalysisService()
    _, signal, _ = getattr(service, method)(_design(True), "group")
    _, noise, _ = getattr(service, method)(_design(False), "group")
    assert signal["permutation_p_value"] < 0.05
    assert noise["permutation_p_value"] > 0.2
    assert signal["permutation_statistic"] == "q2"


def test_plsda_leaves_out_rows_without_a_group(dm, tools):
    adata = _design(True, n_per_group=8)
    adata.obs["sample_type"] = "sample"
    adata.obs["group"] = list(adata.obs["group"])
    adata.obs.loc[adata.obs_names[-4:], "group"] = None
    adata.obs.loc[adata.obs_names[-4:], "sample_type"] = "QC"
    dm.store_modality("m", adata)
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": "plsda", "group_column": "group"}
    )
    assert not reply.startswith("Tool error"), reply
    scores = dm.get_modality("m_plsda").obsm["X_plsda"]
    assert np.isnan(scores[-4:]).all()
    assert np.isfinite(scores[:12]).all()


def test_the_plsda_reply_counts_rows_left_out(dm, tools):
    adata = _design(True, n_per_group=8)
    adata.obs["sample_type"] = "sample"
    adata.obs["group"] = list(adata.obs["group"])
    adata.obs.loc[adata.obs_names[-4:], "group"] = None
    dm.store_modality("m", adata)
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": "plsda", "group_column": "group"}
    )
    assert "- Rows without a group (left out): 4\n" in reply, reply


def test_an_unknown_method_is_refused(dm, tools):
    dm.store_modality("m", _design(True))
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": "umap"}
    )
    assert reply.startswith("Tool error (refused): "), reply
    assert "pca" in reply


def test_a_supervised_method_without_a_group_column_is_refused(dm, tools):
    dm.store_modality("m", _design(True))
    reply = tools["run_multivariate_analysis"].invoke(
        {"modality_name": "m", "method": "plsda"}
    )
    assert reply.startswith("Tool error (refused): "), reply
    assert "group_column" in reply
