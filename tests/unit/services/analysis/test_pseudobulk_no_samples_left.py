"""Pseudobulk aggregation that filters away every sample fails with a reason.

With a low ``min_cells`` the groups pass the cell-count check, but ``min_genes`` can
then drop every pseudobulk sample. The empty matrix used to reach schema validation,
whose non-strict branch called a method ``ValidationResult`` does not have, so the
caller saw an AttributeError text instead of the cause.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.analysis.pseudobulk_service import (
    PseudobulkError,
    PseudobulkService,
)


def _cells(n_cells=40, n_genes=50):
    rng = np.random.default_rng(0)
    return ad.AnnData(
        X=rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32),
        obs=pd.DataFrame(
            {
                "sample": [f"s{i % 2}" for i in range(n_cells)],
                "cell_type": [f"t{(i // 2) % 2}" for i in range(n_cells)],
            },
            index=[f"c{i}" for i in range(n_cells)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )


def test_min_genes_removing_every_sample_names_min_genes():
    # 50 genes in total, so no pseudobulk sample can reach the default min_genes=200.
    with pytest.raises(PseudobulkError) as caught:
        PseudobulkService().aggregate_to_pseudobulk(
            _cells(), sample_col="sample", celltype_col="cell_type", min_cells=3
        )

    message = str(caught.value)
    assert "min_genes" in message
    assert "has no attribute" not in message
