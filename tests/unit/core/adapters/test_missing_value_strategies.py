"""The metabolomics and proteomics adapters apply their missing-value strategy.

Both strategies were guarded by hasattr(adata.X, "isnan"), which is False for numpy
arrays and scipy sparse matrices, so "fill_zero" kept NaN and "drop" dropped
nothing.
"""

import anndata
import numpy as np
import pytest
import scipy.sparse as sp

from lobster.core.adapters.metabolomics_adapter import MetabolomicsAdapter
from lobster.core.adapters.proteomics_adapter import ProteomicsAdapter

ADAPTERS = [
    lambda strategy: MetabolomicsAdapter(
        data_type="lc_ms", handle_missing_values=strategy
    ),
    lambda strategy: ProteomicsAdapter(
        data_type="mass_spectrometry", handle_missing_values=strategy
    ),
]


def _matrix():
    # 4 samples x 3 features; feature f2 is entirely missing
    return np.array(
        [
            [1.0, np.nan, np.nan],
            [2.0, 5.0, np.nan],
            [3.0, 6.0, np.nan],
            [4.0, 7.0, np.nan],
        ]
    )


def _adata(sparse):
    x = _matrix()
    return anndata.AnnData(
        X=sp.csr_matrix(x) if sparse else x,
        obs={"sample": [f"s{i}" for i in range(4)]},
        var={"feature": ["f0", "f1", "f2"]},
    )


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("make", ADAPTERS, ids=["metabolomics", "proteomics"])
def test_fill_zero_replaces_missing_values(make, sparse):
    adata = make("fill_zero")._handle_missing_values(_adata(sparse))
    x = _dense(adata.X)
    assert not np.isnan(x).any()
    assert x[0, 1] == 0.0 and x[1, 1] == 5.0


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("make", ADAPTERS, ids=["metabolomics", "proteomics"])
def test_drop_removes_a_fully_missing_feature(make, sparse):
    adata = make("drop")._handle_missing_values(_adata(sparse))
    assert list(adata.var_names) == ["0", "1"]
    assert adata.n_obs == 4


@pytest.mark.parametrize("make", ADAPTERS, ids=["metabolomics", "proteomics"])
def test_keep_leaves_missing_values(make):
    adata = make("keep")._handle_missing_values(_adata(False))
    assert np.isnan(_dense(adata.X)).sum() == 5


@pytest.mark.parametrize("make", ADAPTERS, ids=["metabolomics", "proteomics"])
def test_drop_removes_an_observation_above_the_threshold(make):
    x = np.ones((3, 5))
    x[0, :] = np.nan  # 100% missing: dropped
    x[1, :4] = np.nan  # 80% missing: at the 0.8 limit, kept
    adata = anndata.AnnData(X=x)
    adata = make("drop")._handle_missing_values(adata)
    assert list(adata.obs_names) == ["1", "2"]


@pytest.mark.parametrize("make", ADAPTERS, ids=["metabolomics", "proteomics"])
def test_sparse_fill_zero_stores_no_zeros(make):
    adata = make("fill_zero")._handle_missing_values(_adata(True))
    assert adata.X.nnz == 7  # the seven measured values; filled NaN are not stored
