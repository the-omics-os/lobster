"""Feature filters use the evidence they name, or refuse."""

import anndata as ad
import numpy as np
import pandas as pd


def _with_blanks(blank_label="Blank"):
    """6 study rows and 2 blank rows; f0 and f1 are as high in blanks as in samples."""
    rng = np.random.default_rng(0)
    X = rng.lognormal(10, 0.1, (8, 4))
    X[6:, 2:] = 1.0  # real features are near zero in blanks
    obs = pd.DataFrame(
        {"sample_type": ["sample"] * 6 + [blank_label] * 2},
        index=[f"s{i}" for i in range(8)],
    )
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["f0", "f1", "f2", "f3"]))


def _biology_with_tight_qc():
    """f0 differs 20-fold between groups; pooled QC rows are tight for every feature."""
    rng = np.random.default_rng(1)
    X = rng.lognormal(10, 0.05, (12, 3))
    X[4:8, 0] *= 20  # case group
    X[:4, 0] = np.exp(10) * np.sqrt(20) * rng.lognormal(0, 0.05, 4)  # pooled QC
    obs = pd.DataFrame(
        {
            "sample_type": ["QC"] * 4 + ["sample"] * 8,
            "group": ["QC"] * 4 + ["case"] * 4 + ["ctrl"] * 4,
        },
        index=[f"s{i}" for i in range(12)],
    )
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["f0", "f1", "f2"]))


def test_blank_rows_are_found_whatever_their_case(dm, tools):
    dm.store_modality("m", _with_blanks("Blank"))
    reply = tools["filter_metabolomics_features"].invoke(
        {"modality_name": "m", "min_prevalence": 0.0, "blank_ratio_threshold": 0.5}
    )
    assert not reply.startswith("Tool error"), reply
    assert list(dm.get_modality("m_filtered").var_names) == ["f2", "f3"]


def test_a_blank_filter_without_blank_rows_is_refused(dm, tools):
    adata = _with_blanks()
    adata.obs["sample_type"] = "sample"
    dm.store_modality("m", adata)
    reply = tools["filter_metabolomics_features"].invoke(
        {"modality_name": "m", "blank_ratio_threshold": 0.5}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "m_filtered" not in dm.list_modalities()


def test_the_rsd_filter_uses_qc_reproducibility(dm, tools):
    dm.store_modality("m", _biology_with_tight_qc())
    tools["assess_metabolomics_quality"].invoke({"modality_name": "m"})
    reply = tools["filter_metabolomics_features"].invoke(
        {"modality_name": "m_quality_assessed", "min_prevalence": 0.0, "max_rsd": 30}
    )
    assert not reply.startswith("Tool error"), reply
    assert "f0" in dm.get_modality("m_quality_assessed_filtered").var_names


def test_an_rsd_filter_without_qc_rsd_is_refused(dm, tools):
    adata = _biology_with_tight_qc()
    adata.var["rsd"] = 50.0
    dm.store_modality("m", adata)
    reply = tools["filter_metabolomics_features"].invoke(
        {"modality_name": "m", "max_rsd": 30}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "assess_metabolomics_quality" in reply


def test_imputing_a_mostly_missing_feature_is_refused(dm, tools):
    rng = np.random.default_rng(0)
    X = rng.lognormal(10, 0.1, (8, 3))
    X[:5, 1] = np.nan  # f1 is missing in more than half of the rows
    obs = pd.DataFrame(
        {"sample_type": ["sample"] * 8}, index=[f"s{i}" for i in range(8)]
    )
    dm.store_modality("m", ad.AnnData(X=X, obs=obs))
    reply = tools["handle_missing_values"].invoke({"modality_name": "m"})
    assert reply.startswith("Tool error (refused)"), reply
    assert "filter_metabolomics_features" in reply
    assert "m_imputed" not in dm.list_modalities()


def test_an_unknown_imputation_method_is_refused(dm, tools):
    adata = _with_blanks()
    dm.store_modality("m", adata)
    reply = tools["handle_missing_values"].invoke(
        {"modality_name": "m", "method": "magic"}
    )
    assert reply.startswith("Tool error (refused): "), reply
    assert "knn" in reply
