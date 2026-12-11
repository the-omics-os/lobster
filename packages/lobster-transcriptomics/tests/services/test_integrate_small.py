"""Batch integration on a small matrix clamps the PC count and says so (T-16)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
    SingleCellError,
)


def _small(n_obs=24, n_vars=18):
    rng = np.random.default_rng(0)
    X = rng.poisson(3, size=(n_obs, n_vars)).astype(np.float32)
    obs = pd.DataFrame(
        {"batch": ["a"] * (n_obs // 2) + ["b"] * (n_obs - n_obs // 2)},
        index=[f"c{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_vars)])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_n_pcs_clamped_and_disclosed():
    _, stats, _ = EnhancedSingleCellService().integrate_batches(
        _small(), batch_key="batch", method="combat", n_pcs=30
    )

    assert stats["n_pcs_requested"] == 30
    assert stats["n_pcs_used"] == 17  # min(24 cells, 18 genes) - 1


def test_too_small_to_integrate_is_refused():
    with pytest.raises(SingleCellError, match="too small"):
        EnhancedSingleCellService().integrate_batches(
            _small(n_obs=3, n_vars=2), batch_key="batch", method="combat", n_pcs=30
        )
