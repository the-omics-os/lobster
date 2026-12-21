"""The residual-normalization option matches Scanpy's Pearson residuals."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.quality.preprocessing_service import PreprocessingService
from lobster.testing.provenance_replay import factory_tools, replay_ir


@pytest.fixture(params=[False, True])
def counts(request):
    rng = np.random.default_rng(6)
    matrix = rng.negative_binomial(3, 0.4, (60, 120)).astype(float)
    return ad.AnnData(
        X=sparse.csr_matrix(matrix) if request.param else matrix,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(120)]),
    )


def test_option_returns_pearson_residuals(counts):
    expected = counts.copy()
    sc.experimental.pp.normalize_pearson_residuals(expected)

    result, stats, ir = PreprocessingService().filter_and_normalize_cells(
        counts,
        min_genes_per_cell=1,
        min_cells_per_gene=1,
        normalization_method="sctransform_like",
    )

    np.testing.assert_allclose(result.X, expected.X)
    assert stats["target_sum"] is None
    assert "log1p" not in result.uns
    # Notebook export emits helper_code before the step; replay_ir executes only
    # imports and the step itself.
    helpers = {}
    exec("\n".join(ir.helper_code), helpers)  # nosec B102 # runs code the test generated itself
    replayed = replay_ir(ir, adata=counts.copy(), **helpers)["adata"]
    np.testing.assert_allclose(replayed.X, result.X)


def test_reply_names_transform_and_inapplicable_target_sum(counts, tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("cells", counts)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["filter_and_normalize"].invoke(
        {
            "modality_name": "cells",
            "min_genes_per_cell": 1,
            "min_cells_per_gene": 1,
            "normalization_method": "sctransform_like",
            "save_result": False,
        }
    )

    assert "Pearson residuals" in reply, reply
    assert "target_sum not applied" in reply, reply
    output = dm.get_modality("cells_filtered_normalized")
    reference = counts.copy()
    sc.experimental.pp.normalize_pearson_residuals(reference)
    np.testing.assert_allclose(output.X, reference.X)
