"""Coefficient of variation on log and linear intensities (P-01, P-36) and what the
quality reply reads (P-19, G-01)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.services.quality.proteomics_quality_service import ProteomicsQualityService


def _matrix(space, seed=0):
    rng = np.random.default_rng(seed)
    lin = rng.uniform(1e5, 1e7, (12, 50))
    X = np.log2(lin) if space == "log" else lin
    return ad.AnnData(X=X, obs=pd.DataFrame(index=[f"s{i}" for i in range(12)]))


def _median_protein_cv(adata):
    _, stats, _ = ProteomicsQualityService().assess_coefficient_variation(adata)
    return stats["median_cv_across_proteins"]


def test_cv_is_scale_invariant():
    """P-01: log2 and linear inputs give the same median protein CV."""
    lin = _median_protein_cv(_matrix("linear"))
    log = _median_protein_cv(_matrix("log"))
    assert 0 < lin < 1
    assert log == pytest.approx(lin, abs=1e-6)


def test_grouped_cv_keeps_negative_log_values():
    """P-36: a grouped CV on log values does not drop every negative value."""
    adata = _matrix("log")
    adata.obs["group"] = ["a", "b"] * 6
    adata.X[:, 0] = np.log2([2e3] * 6 + [2e7] * 6)
    _, stats, _ = ProteomicsQualityService().assess_coefficient_variation(adata, replicate_column="group")
    assert stats["proteins_processed"] == 50
    assert not np.isnan(stats["median_cv_across_proteins"])


def test_unknown_scale_refuses_cv():
    """G-01: CV on a matrix of unknown scale is refused, not computed compressed."""
    dm_data = ad.AnnData(X=np.full((6, 5), 0.5) + np.arange(30).reshape(6, 5) / 10)
    adata_out, stats, _ = ProteomicsQualityService().assess_coefficient_variation(
        dm_data, space="auto", refuse_unknown=True
    )
    assert stats.get("cv_refused", "").startswith("cannot compute CVs")


@pytest.fixture
def agent_tools(agent_tools):
    return agent_tools


def _store_linear_with_contaminant(dm):
    lin = _matrix("linear")
    lin.var_names = [f"P{i}" for i in range(50)]
    lin.var_names = ["CON__ALB"] + list(lin.var_names[1:])
    lin.var["is_contaminant"] = False
    lin.var.loc["CON__ALB", "is_contaminant"] = True
    dm.store_modality("qc", lin)


def test_quality_reply_carries_metrics(agent_tools):
    """P-19: every metric line reads a key the services return."""
    dm, call = agent_tools("proteomics", _store_linear_with_contaminant)
    text, status = call("assess_proteomics_quality", modality_name="qc")
    assert status == "success", text
    assert "- Missing values: 0.0%" in text
    assert "- Median CV: " in text and "[OK]" in text
    assert "- Contaminant proteins: 1" in text
    assert "- Dynamic range: " in text


def test_quality_refuses_unknown_scale(agent_tools):
    """G-01: the tool refuses CV on an unknown scale and names the way out."""
    def setup(dm):
        X = np.full((6, 5), 0.5) + np.arange(30).reshape(6, 5) / 10
        dm.store_modality("amb", ad.AnnData(X=X))

    dm, call = agent_tools("proteomics", setup)
    text, status = call("assess_proteomics_quality", modality_name="amb")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "cannot compute CVs" in text and "intensity_space" in text
    text, status = call("assess_proteomics_quality", modality_name="amb", intensity_space="linear")
    assert status == "success", text
    assert "- Median CV: " in text
