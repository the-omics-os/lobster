"""Pseudobulk aggregation consumes counts, never normalized expression values."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.core import PseudobulkError
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.analysis.pseudobulk_service import PseudobulkService
from lobster.testing.provenance_replay import factory_tools, replay_ir


@pytest.fixture(params=[False, True])
def cells(request):
    rng = np.random.default_rng(8)
    counts = rng.poisson(4, (24, 6)).astype(float)
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(counts)) if request.param else np.log1p(counts),
        obs=pd.DataFrame(
            {
                "donor": np.repeat([f"D{i}" for i in range(6)], 4),
                "celltype": ["T", "T", "B", "B"] * 6,
            },
            index=[f"c{i}" for i in range(24)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
    )
    adata.uns["log1p"] = {"base": None}
    adata.layers["counts"] = sparse.csr_matrix(counts) if request.param else counts
    return adata


def _aggregate(service, adata, **kwargs):
    return service.aggregate_to_pseudobulk(
        adata,
        sample_col="donor",
        celltype_col="celltype",
        min_cells=2,
        min_genes=0,
        filter_zeros=False,
        **kwargs,
    )


def test_pseudobulk_defaults_to_count_layer(cells):
    result, _, ir = _aggregate(PseudobulkService(), cells)

    for i, row in enumerate(result.obs.itertuples()):
        mask = (cells.obs["donor"] == row.sample_id) & (
            cells.obs["celltype"] == row.cell_type
        )
        expected = np.asarray(
            cells.layers["counts"][mask.to_numpy()].sum(axis=0)
        ).ravel()
        actual = (
            result.X[i].toarray().ravel() if sparse.issparse(result.X) else result.X[i]
        )
        np.testing.assert_array_equal(actual, expected)
    assert result.uns["pseudobulk_params"]["layer"] == "counts"
    replayed = replay_ir(ir, adata=cells.copy())["adata"]
    np.testing.assert_array_equal(replayed.X, result.X)


def test_normalized_x_without_counts_refuses_before_provenance(cells):
    del cells.layers["counts"]
    service = PseudobulkService()
    before = list(service.provenance_tracker.activities)

    with pytest.raises(PseudobulkError, match="Raw counts required"):
        _aggregate(service, cells)

    assert service.provenance_tracker.activities == before


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 0.5])
def test_invalid_count_layer_never_falls_back_to_x(cells, bad):
    cells.X = np.ones(cells.shape)
    counts = cells.layers["counts"].copy()
    counts[0, 0] = bad
    cells.layers["counts"] = counts

    with pytest.raises(PseudobulkError, match="Raw counts required"):
        _aggregate(PseudobulkService(), cells)


def test_explicit_count_layer_is_recorded(cells):
    cells.layers["umis"] = cells.layers.pop("counts")

    result, _, _ = _aggregate(PseudobulkService(), cells, layer="umis")

    assert result.uns["pseudobulk_params"]["layer"] == "umis"
    assert np.mod(np.asarray(result.X), 1).sum() == 0


def test_tool_refusal_names_integer_layers_without_writing(cells, tmp_path):
    cells.layers["umis"] = cells.layers.pop("counts")
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("cells", cells)
    tools = factory_tools(
        de_analysis_expert, "lobster.agents.transcriptomics.de_analysis_expert", dm
    )

    reply = tools["create_pseudobulk_matrix"].invoke(
        {
            "modality_name": "cells",
            "sample_col": "donor",
            "celltype_col": "celltype",
            "min_cells": 2,
            "min_genes": 0,
            "save_result": False,
        }
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "Raw counts required" in refusal.why, reply
    assert refusal.valid_values == ("umis",), reply
    assert list(dm.list_modalities()) == ["cells"]
    pd.testing.assert_frame_equal(dm.get_modality("cells").obs, cells.obs)
    assert not [
        a for a in dm.provenance.activities if a["type"] == "create_pseudobulk_matrix"
    ]
