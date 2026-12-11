"""Real-data recipes for the transcriptomics executed tool contracts."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.contract_kit import ToolCase

PSEUDOBULK_SOURCE = "single_cell"
PSEUDOBULK_OUTPUT = f"{PSEUDOBULK_SOURCE}_pseudobulk"


def setup_pseudobulk_source(dm, monkeypatch):
    counts = np.arange(1, 73, dtype=np.float32).reshape(12, 6)
    adata = ad.AnnData(
        X=np.log1p(counts),
        obs=pd.DataFrame(
            {
                "sample": ["donor1"] * 6 + ["donor2"] * 6,
                "cell_type": (["T"] * 3 + ["B"] * 3) * 2,
                "condition": ["control"] * 6 + ["treated"] * 6,
            },
            index=[f"cell{i}" for i in range(12)],
        ),
        var=pd.DataFrame(index=[f"ENSG{i:011d}" for i in range(6)]),
    )
    adata.layers["counts"] = counts.copy()
    adata.uns["log1p"] = {"base": None}
    dm.store_modality(PSEUDOBULK_SOURCE, adata)
    dm._pseudobulk_source_before = dm.get_modality(PSEUDOBULK_SOURCE).copy()


def assert_pseudobulk_grouped_sums(reply, dm):
    assert parse_tool_error(reply) is None, reply
    before = dm._pseudobulk_source_before
    source = dm.get_modality(PSEUDOBULK_SOURCE)
    np.testing.assert_array_equal(source.X, before.X)
    np.testing.assert_array_equal(source.layers["counts"], before.layers["counts"])
    pd.testing.assert_frame_equal(source.obs, before.obs)
    pd.testing.assert_frame_equal(source.var, before.var)
    assert source.raw is before.raw is None
    assert source.uns == before.uns

    assert set(dm.list_modalities()) == {PSEUDOBULK_SOURCE, PSEUDOBULK_OUTPUT}
    output = dm.get_modality(PSEUDOBULK_OUTPUT)
    assert list(output.var_names) == list(before.var_names)
    assert output.shape == (4, 6)
    groups = output.obs[["sample", "cell_type"]]
    assert set(map(tuple, groups.to_numpy())) == {
        (sample, cell_type)
        for sample in ("donor1", "donor2")
        for cell_type in ("T", "B")
    }
    for i, (sample, cell_type) in enumerate(groups.itertuples(index=False, name=None)):
        mask = (before.obs["sample"] == sample) & (before.obs["cell_type"] == cell_type)
        expected = before.layers["counts"][mask.to_numpy()].sum(axis=0)
        np.testing.assert_array_equal(output.X[i], expected)
        np.testing.assert_array_equal(output.layers["raw_aggregated"][i], expected)
        assert output.obs["n_cells_aggregated"].iloc[i] == int(mask.sum())
    np.testing.assert_array_equal(
        output.X.sum(axis=0), before.layers["counts"].sum(axis=0)
    )


def pseudobulk_case():
    return ToolCase(
        "create_pseudobulk_matrix",
        {
            "modality_name": PSEUDOBULK_SOURCE,
            "sample_col": "sample",
            "celltype_col": "cell_type",
            "min_cells": 2,
            "min_genes": 1,
        },
        setup_pseudobulk_source,
        assert_pseudobulk_grouped_sums,
        label="sum saved counts by donor and cell type, not logged X",
    )
