"""Imputation tool and service: a protein with no value (P-20, G-03), a recorded
seed (P-21) and a method list that matches the service (P-22)."""

import anndata as ad
import numpy as np
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.services.quality.proteomics_preprocessing_service import (
    ProteomicsPreprocessingService,
)


def _ms_matrix(all_missing=False):
    rng = np.random.default_rng(1)
    X = np.log2(rng.uniform(1e5, 1e7, (12, 40)))
    X[rng.random(X.shape) < 0.05] = np.nan
    if all_missing:
        X[:, 0] = np.nan
    return ad.AnnData(X=X)


def test_knn_with_all_missing_protein(agent_tools):
    """P-20 / G-03: kNN refuses on a protein with no observed value and names it."""
    def setup(dm):
        a = _ms_matrix(all_missing=True)
        a.var_names = ["EMPTY"] + [f"P{i}" for i in range(39)]
        dm.store_modality("ms", a)

    dm, call = agent_tools("proteomics", setup)
    text, status = call("impute_missing_values", modality_name="ms", method="knn")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "EMPTY" in text and "mixed" in text
    text, status = call("impute_missing_values", modality_name="ms", method="mixed")
    assert status == "success", text
    assert np.isnan(np.asarray(dm.get_modality("ms_imputed").X)[:, 0]).all()
    assert not np.isnan(np.asarray(dm.get_modality("ms_imputed").X)[:, 1:]).any()
    assert "Still missing: 12 values" in text


def test_mixed_imputation_is_reproducible(agent_tools):
    """P-21: two runs fill the same values, and the seed is in the IR."""
    def setup(dm):
        dm.store_modality("ms", _ms_matrix())

    fills = []
    for _ in range(2):
        dm, call = agent_tools("proteomics", setup)
        text, status = call("impute_missing_values", modality_name="ms", method="mixed")
        assert status == "success", text
        out = dm.get_modality("ms_imputed")
        fills.append(np.asarray(out.X)[:, 0])
        act = [a for a in dm.provenance.activities if a.get("type") == "impute_missing_values"][-1]
        assert "random_state" in act["ir"]["parameters"]
        assert "random_state)" in text
    np.testing.assert_array_equal(*fills)


def test_min_prob_reports_a_constant_not_a_seed(agent_tools):
    """min_prob fills a per-protein constant, so the reply and the IR carry no seed."""

    def setup(dm):
        dm.store_modality("ms", _ms_matrix())

    dm, call = agent_tools("proteomics", setup)
    text, status = call(
        "impute_missing_values", modality_name="ms", method="min_prob"
    )
    assert status == "success", text
    assert "Seed" not in text
    assert "constant" in text
    act = [
        a
        for a in dm.provenance.activities
        if a.get("type") == "impute_missing_values"
    ][-1]
    assert act["ir"]["parameters"]["random_state"] is None


def test_method_enum_matches_service():
    """P-22: the tool docstring names exactly the methods the service runs."""
    import inspect

    from lobster.agents.proteomics import shared_tools

    src = inspect.getsource(shared_tools)
    service = ProteomicsPreprocessingService()
    tool_block = src[src.index("def impute_missing_values(") :]
    tool_block = tool_block[: tool_block.index(".metadata")]
    assert "'knn', 'min_prob', 'mnar', 'mixed'" in tool_block
    with pytest.raises(Exception, match="Unknown imputation method: min"):
        service.impute_missing_values(_ms_matrix(), method="min")


def test_unknown_method_refuses_with_valid_values(agent_tools):
    """P-22 / G-03: an unknown method refuses and lists the service's methods."""
    def setup(dm):
        dm.store_modality("ms", _ms_matrix())

    dm, call = agent_tools("proteomics", setup)
    text, status = call("impute_missing_values", modality_name="ms", method="min")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "knn, min_prob, mnar, mixed" in text


def test_imputation_reply_reads_stats(agent_tools):
    def setup(dm):
        dm.store_modality("ms", _ms_matrix())

    dm, call = agent_tools("proteomics", setup)
    text, status = call("impute_missing_values", modality_name="ms", method="mixed")
    assert status == "success", text
    assert "- Values imputed: " in text
    assert "- Percentage imputed: " in text
