"""HVG selection reports genes removed because they have zero expression."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.quality.preprocessing_service import PreprocessingService
from lobster.testing.provenance_replay import factory_tools


@pytest.fixture(params=[False, True])
def normalized(request):
    rng = np.random.default_rng(7)
    matrix = rng.negative_binomial(3, 0.4, (60, 120)).astype(float)
    matrix[:, -5:] = 0
    adata = ad.AnnData(
        X=sparse.csr_matrix(matrix) if request.param else matrix,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(120)]),
    )
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    return adata


def test_removed_zero_genes_reported(normalized):
    result, stats, _ = PreprocessingService().select_features_hvg(
        normalized, n_top_genes=20
    )

    assert stats["n_zero_genes_removed"] == 5
    assert result.n_vars == normalized.n_vars - 5
    assert list(result.var_names) == list(normalized.var_names[:-5])


def test_hvg_reply_discloses_removal(normalized, tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("cells", normalized)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["select_variable_features"].invoke(
        {"modality_name": "cells", "method": "hvg", "n_top_genes": 20}
    )

    assert "Zero-expression genes removed: 5" in reply, reply
    assert dm.get_modality("cells_hvg_selected").n_vars == 115
    assert dm.get_modality("cells").n_vars == 120
