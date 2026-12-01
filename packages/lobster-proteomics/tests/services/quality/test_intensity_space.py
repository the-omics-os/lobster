"""Which space a proteomics intensity matrix is in, and the methods that depend on it."""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from lobster.services.quality.intensity_space import intensity_space

RNG = np.random.default_rng(7)


def _adata(X, **uns):
    adata = ad.AnnData(X=np.asarray(X, dtype=float))
    adata.uns.update(uns)
    return adata


def _linear(n_samples=6, n_proteins=40):
    return RNG.lognormal(mean=18, sigma=1.5, size=(n_samples, n_proteins))


def test_linear_intensities_are_linear():
    verdict = intensity_space(_adata(_linear()))
    assert verdict.space == "linear"
    assert "beyond" in verdict.reason


def test_log2_intensities_are_log():
    verdict = intensity_space(_adata(np.log2(_linear())))
    assert verdict.space == "log"


def test_log2_intensities_with_missing_values_are_log():
    X = np.log2(_linear())
    X[RNG.random(X.shape) < 0.3] = np.nan
    assert intensity_space(_adata(X)).space == "log"


def test_centred_log_values_are_log():
    X = np.log2(_linear())
    assert intensity_space(_adata(X - np.nanmedian(X))).space == "log"


def test_the_parser_record_wins_over_the_values():
    verdict = intensity_space(_adata(_linear(), parser={"log_transformed": True}))
    assert verdict.space == "log"
    assert "loaded" in verdict.reason


def test_olink_npx_is_log():
    X = RNG.normal(3, 1.5, size=(6, 40))
    assert intensity_space(_adata(X, platform="olink")).space == "log"
    assert intensity_space(_adata(X, parser={"intensity_type": "npx"})).space == "log"


def test_small_positive_ratios_are_unknown():
    """Linear ratios near 1 and log values cannot be told apart by range alone."""
    X = RNG.lognormal(mean=0, sigma=0.5, size=(6, 40))
    verdict = intensity_space(_adata(X))
    assert verdict.space == "unknown"
    assert "between" in verdict.reason


def test_sparse_matrices_are_read():
    X = sp.csr_matrix(np.log2(_linear()))
    assert intensity_space(ad.AnnData(X=X)).space == "log"


def test_an_empty_matrix_is_unknown():
    assert intensity_space(_adata(np.full((3, 4), np.nan))).space == "unknown"


@pytest.mark.parametrize("bad", [{"log_transformed": "yes"}, "not a dict", None])
def test_a_malformed_parser_record_falls_back_to_the_values(bad):
    assert intensity_space(_adata(_linear(), parser=bad)).space == "linear"
