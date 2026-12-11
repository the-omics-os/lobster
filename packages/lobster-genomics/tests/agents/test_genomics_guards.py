"""Genomics guards refuse with the four parts and store nothing; warnings are reply lines."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

pytest.importorskip("sgkit")

from lobster.agents.genomics.genomics_expert import genomics_expert  # noqa: E402
from lobster.core.runtime.data_manager import DataManagerV2  # noqa: E402
from lobster.testing.provenance_replay import factory_tools  # noqa: E402

REFUSED = "Tool error (refused): "


def cohort(n=200, m=40, seed=11):
    rng = np.random.default_rng(seed)
    g = rng.binomial(2, 0.3, size=(n, m)).astype(float)
    adata = AnnData(X=g.copy())
    adata.obs_names = [f"s{i}" for i in range(n)]
    adata.var = pd.DataFrame(
        {"CHROM": ["22"] * m, "POS": 1000 * (np.arange(m) + 1)},
        index=[f"v{j}" for j in range(m)],
    )
    adata.obs["age"] = rng.normal(50, 10, n)
    adata.obs["height"] = 170 + 3 * g[:, 0] + rng.normal(0, 3, n)
    adata.obs["plink_pheno"] = np.where(g[:, 0] > 0, 2.0, 1.0)
    adata.obs["case"] = (g[:, 0] > 0).astype(float)
    adata.obs["rare_case"] = 0.0
    adata.obs.iloc[:5, adata.obs.columns.get_loc("rare_case")] = 1.0
    adata.obs["empty"] = np.nan
    adata.layers["GT"] = g
    return adata


@pytest.fixture
def tools(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("g", cohort())
    return dm, factory_tools(
        genomics_expert, "lobster.agents.genomics.genomics_expert", dm
    )


def refused(dm, reply, *parts):
    assert reply.startswith(REFUSED), reply
    for label in ("Why: ", "Next step: "):
        assert label in reply
    for part in parts:
        assert part in reply
    assert "g_gwas" not in dm.list_modalities()


def gwas(tools, **kwargs):
    dm, t = tools
    return t["run_gwas"].invoke({"modality_name": "g", **kwargs})


def test_gd01_plink_codes_refused_then_recoded(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="plink_pheno", model="logistic")
    refused(
        dm,
        reply,
        "PLINK codes",
        'phenotype_coding="plink"',
        "Valid values: plink, numeric",
    )
    reply = gwas(
        tools, phenotype="plink_pheno", model="logistic", phenotype_coding="plink"
    )
    assert "GWAS completed" in reply
    out = dm.get_modality("g_gwas")
    # v0 defines the trait: complete separation, no estimate
    assert np.isnan(out.var.loc["v0", "gwas_or"])
    assert out.var["gwas_or"].iloc[1:].notna().all()


def test_gd02_logistic_needs_binary(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="height", model="logistic")
    refused(dm, reply, 'model="logistic"', "Valid values: linear, logistic")


def test_gd03_no_complete_sample(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="height", covariates="empty")
    refused(dm, reply, "no sample has a value")


def test_gd03_unknown_column(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="weight")
    refused(dm, reply, "['weight']", "Valid values:")


def test_gd03_dropped_samples_reported(tools):
    dm, _ = tools
    dm.get_modality("g").obs.iloc[:7, 1] = np.nan  # height of s0..s6
    reply = gwas(tools, phenotype="height")
    assert "Samples used: 193 (7 left out" in reply
    assert dm.get_modality("g_gwas").var["gwas_n"].max() == 193


def test_gd04_imbalance_warning(tools):
    reply = gwas(tools, phenotype="rare_case", model="logistic")
    assert "case fraction 2.5%" in reply
    assert "regenie, SAIGE" in reply


def test_gd05_truncated_input_warning(tools):
    dm, _ = tools
    dm.get_modality("g").uns["truncated"] = True
    reply = gwas(tools, phenotype="height")
    assert "Do not call these results genome-wide" in reply


def test_unknown_modality_refused(tools):
    dm, t = tools
    reply = t["run_gwas"].invoke({"modality_name": "nope", "phenotype": "height"})
    assert reply.startswith(REFUSED)
    assert "Valid values: g" in reply
