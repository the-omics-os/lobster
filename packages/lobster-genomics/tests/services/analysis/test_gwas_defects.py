"""GWASService computes what each column claims, checked against statsmodels on the same rows."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

pytest.importorskip("sgkit")
sm = pytest.importorskip("statsmodels.api")

from lobster.services.analysis.gwas_service import (  # noqa: E402
    GWASService,
    UncalledGenotypesError,
)

N, M = 300, 200


def cohort(seed=7):
    """300 samples x 200 variants; v10 drives the traits, v150 the binary one too."""
    rng = np.random.default_rng(seed)
    g = rng.binomial(2, 0.3, size=(N, M)).astype(float)
    adata = AnnData(X=g.copy())
    adata.obs_names = [f"s{i}" for i in range(N)]
    adata.var = pd.DataFrame(
        {
            "CHROM": ["22"] * M,
            "POS": 16050000 + 1000 * np.arange(M),
            "REF": ["A"] * M,
            "ALT": ["G"] * M,
        },
        index=[f"v{j}" for j in range(M)],
    )
    adata.obs["age"] = rng.normal(50, 10, N)
    adata.obs["height"] = (
        170 + 3 * g[:, 10] + 0.1 * adata.obs["age"] + rng.normal(0, 3, N)
    )
    liability = 0.9 * g[:, 10] + 0.7 * g[:, 150] + rng.normal(size=N)
    adata.obs["case"] = (liability > np.median(liability)).astype(float)
    adata.layers["GT"] = g
    return adata


def ols(y, x, covariates):
    design = sm.add_constant(np.column_stack([x, *covariates]))
    return sm.OLS(y, design).fit()


def test_logistic_equals_statsmodels_logit():
    adata = cohort()
    out, stats, _ = GWASService().run_gwas(
        adata, "case", covariates=["age"], model="logistic"
    )
    fit = sm.Logit(
        adata.obs["case"].to_numpy(),
        sm.add_constant(np.column_stack([adata.layers["GT"][:, 10], adata.obs["age"]])),
    ).fit(disp=0)
    row = out.var.loc["v10"]
    assert row["gwas_beta"] == pytest.approx(fit.params[1], rel=1e-4)
    assert row["gwas_se"] == pytest.approx(fit.bse[1], rel=1e-4)
    assert row["gwas_pvalue"] == pytest.approx(fit.pvalues[1], rel=1e-3)
    assert row["gwas_or"] == pytest.approx(np.exp(fit.params[1]), rel=1e-4)
    assert stats["model"] == "logistic"


def test_se_is_standard_error():
    adata = cohort()
    out, _, _ = GWASService().run_gwas(adata, "height", covariates=["age"])
    fit = ols(adata.obs["height"], adata.layers["GT"][:, 10], [adata.obs["age"]])
    row = out.var.loc["v10"]
    assert row["gwas_beta"] == pytest.approx(fit.params.iloc[1], rel=1e-6)
    assert row["gwas_se"] == pytest.approx(fit.bse.iloc[1], rel=1e-6)
    assert row["gwas_t"] == pytest.approx(fit.tvalues.iloc[1], rel=1e-6)


def test_nan_phenotype_samples_dropped():
    adata = cohort()
    adata.obs.loc[adata.obs_names[:10], "height"] = np.nan
    out, stats, _ = GWASService().run_gwas(adata, "height", covariates=["age"])
    keep = slice(10, None)
    fit = ols(
        adata.obs["height"].iloc[keep],
        adata.layers["GT"][keep, 10],
        [adata.obs["age"].iloc[keep]],
    )
    assert stats["n_samples_used"] == N - 10
    assert stats["n_samples_dropped"] == 10
    assert out.var.loc["v10", "gwas_pvalue"] == pytest.approx(
        fit.pvalues.iloc[1], rel=1e-6
    )


@pytest.mark.parametrize("code", [-1.0, np.nan])
def test_missing_call_not_dosage(code):
    adata = cohort()
    adata.layers["GT"][:40, 10] = code
    out, _, _ = GWASService().run_gwas(adata, "height", covariates=["age"])
    fit = ols(
        adata.obs["height"].iloc[40:],
        adata.layers["GT"][40:, 10],
        [adata.obs["age"].iloc[40:]],
    )
    row = out.var.loc["v10"]
    assert row["gwas_beta"] == pytest.approx(fit.params.iloc[1], rel=1e-6)
    assert row["gwas_pvalue"] == pytest.approx(fit.pvalues.iloc[1], rel=1e-6)
    assert row["gwas_n"] == N - 40


def test_pca_ld_prune_reduces_variants():
    adata = cohort()
    # v100..v199 copy v0..v99: perfect LD, half the variants are redundant
    adata.layers["GT"][:, 100:] = adata.layers["GT"][:, :100]
    _, stats, _ = GWASService().calculate_pca(adata, n_components=5, ld_prune=True)
    assert stats["n_variants_original"] == M
    assert stats["n_variants_used"] <= 100


def test_pcs_usable_as_covariates():
    adata = cohort()
    pca, stats, _ = GWASService().calculate_pca(adata, n_components=5, ld_prune=False)
    assert [f"PC{i}" for i in range(1, 6)] == [
        c for c in pca.obs.columns if c.startswith("PC")
    ]
    np.testing.assert_allclose(pca.obs["PC1"], pca.obsm["X_pca"][:, 0])
    out, stats, _ = GWASService().run_gwas(
        pca, "height", covariates=["age", "PC1", "PC2"]
    )
    assert stats["covariates"] == ["age", "PC1", "PC2"]
    assert out.var["gwas_pvalue"].notna().all()


def test_duplicate_pair_kinship_half():
    adata = cohort()
    adata.layers["GT"][1] = adata.layers["GT"][0]
    out, stats, _ = GWASService().compute_kinship(adata)
    pair = next(
        p
        for p in out.uns["related_pairs"]
        if {p["sample_i"], p["sample_j"]} == {"s0", "s1"}
    )
    grm = out.obsm["kinship_matrix"][0, 1]
    assert pair["grm"] == pytest.approx(grm)
    assert pair["kinship_coeff"] == pytest.approx(grm / 2)
    assert 0.4 < pair["kinship_coeff"] < 0.6  # a duplicate's kinship is 0.5
    assert stats["matrix"] == "GRM"


def structured_cohort():
    """300 samples in 3 populations whose allele frequencies differ by 0.2."""
    rng = np.random.default_rng(7)
    n, m = 300, 200
    group = np.arange(n) % 3
    af = 0.2 + 0.2 * group[:, None] + 0.0 * rng.random((n, m))
    gt = rng.binomial(2, af).astype(float)
    adata = AnnData(X=gt.copy())
    adata.obs_names = [f"s{i}" for i in range(n)]
    adata.var = pd.DataFrame(
        {
            "CHROM": ["22"] * m,
            "POS": 16050000 + 1000 * np.arange(m),
            "REF": ["A"] * m,
            "ALT": ["G"] * m,
        },
        index=[f"v{j}" for j in range(m)],
    )
    adata.layers["GT"] = gt.copy()
    return adata


def test_pca_refuses_uncalled_genotypes():
    """PCA needs every genotype called: uncalled ones are refused, not filled in,
    and the input is unchanged."""
    adata = structured_cohort()
    rng = np.random.default_rng(3)
    missing = rng.random(adata.X.shape) < 0.05
    gt = np.asarray(adata.X, dtype=float).copy()
    gt[missing] = -1
    adata.X = gt.copy()
    adata.layers["GT"] = gt.copy()
    n_missing = int(missing.sum())

    with pytest.raises(UncalledGenotypesError) as caught:
        GWASService().calculate_pca(adata, ld_prune=False)
    assert caught.value.n_uncalled == n_missing
    assert caught.value.n_variants == int(missing.any(axis=0).sum())
    assert "PC1" not in adata.obs
    assert (np.asarray(adata.layers["GT"]) == -1).sum() == n_missing


def test_pca_refuses_an_all_missing_variant():
    adata = structured_cohort()
    gt = np.asarray(adata.X, dtype=float).copy()
    gt[:, 0] = np.nan
    adata.X = gt.copy()
    adata.layers["GT"] = gt.copy()

    with pytest.raises(UncalledGenotypesError) as caught:
        GWASService().calculate_pca(adata, ld_prune=False)
    assert caught.value.n_variants == 1


def test_pca_ignores_uncalled_genotypes_pruned_away():
    """With LD pruning, only the retained variants are checked: a missing call
    in a variant the pruning removes does not block PCA."""
    adata = structured_cohort()
    gt = np.asarray(adata.X, dtype=float).copy()
    gt[:, 1] = gt[:, 0]  # v1 duplicates v0, so pruning keeps one of them
    gt[7, 1] = -1
    adata.X = gt.copy()
    adata.layers["GT"] = gt.copy()

    with pytest.raises(UncalledGenotypesError):
        GWASService().calculate_pca(adata, ld_prune=False)
    pca, stats, _ = GWASService().calculate_pca(adata, ld_prune=True)
    assert "v1" not in GWASService().ld_prune_variants(adata)[0].var_names
    assert stats["n_variants_used"] == adata.n_vars - 1
    assert np.asarray(pca.obsm["X_pca"]).shape == (adata.n_obs, 10)


def test_pca_fully_called_runs():
    """Fully called input runs and returns the PCs with no refusal."""
    adata = structured_cohort()
    pca, stats, _ = GWASService().calculate_pca(adata, ld_prune=False)
    assert stats["n_variants_used"] == adata.n_vars
    assert np.asarray(pca.obsm["X_pca"]).shape == (adata.n_obs, 10)
    assert "n_missing_calls" not in stats
