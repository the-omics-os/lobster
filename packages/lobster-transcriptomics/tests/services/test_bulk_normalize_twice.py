"""A second normalisation keeps the raw counts and is refused."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lobster.core.tool_contract.protocol import parse_tool_error

from lobster.services.analysis.bulk_preprocessing_service import (
    BulkPreprocessingService,
)
from lobster.testing.provenance_replay import replay_ir


def _counts():
    rng = np.random.default_rng(7)
    counts = rng.integers(1, 500, size=(12, 40)).astype(np.float32)
    return ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"condition": ["ctrl"] * 6 + ["treat"] * 6},
            index=[f"S{i}" for i in range(12)],
        ),
        var=pd.DataFrame(index=[f"GENE{i}" for i in range(40)]),
    )


def test_counts_layer_survives_second_call():
    adata = _counts()
    service = BulkPreprocessingService()
    raw = adata.X.copy()

    first, _, _ = service.normalize_counts(adata, method="deseq2")
    second, _, _ = service.normalize_counts(first, method="cpm")

    assert not np.array_equal(first.layers["counts"], first.X)
    np.testing.assert_array_equal(first.layers["counts"], raw)
    np.testing.assert_array_equal(second.layers["counts"], raw)


def test_normalize_bulk_counts_refuses_an_already_normalized_matrix(
    tmp_path, monkeypatch
):
    from lobster.agents.transcriptomics.transcriptomics_expert import (
        transcriptomics_expert,
    )
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("bulk", _counts())
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )
    tool = tools["normalize_bulk_counts"]

    first = tool.invoke({"modality_name": "bulk"})
    assert "Normalization complete" in first, first
    assert "bulk_normalized" in dm.list_modalities()

    reply = tool.invoke({"modality_name": "bulk_normalized"})
    refusal = parse_tool_error(reply)
    assert refusal.refused
    assert (
        refusal.next_step
        == "normalise from layers['counts'] in a new call on the raw modality"
    )
    assert "bulk_normalized_normalized" not in dm.list_modalities()

    # A raw matrix with a counts layer is still normalised.
    dm.store_modality("raw_with_layer", _counts())
    assert "Normalization complete" in tool.invoke({"modality_name": "raw_with_layer"})


@pytest.mark.parametrize("case", ["marker", "sparse", "fractional_counts"])
def test_normalization_guard_refuses_before_changes(tmp_path, case):
    from lobster.agents.transcriptomics.transcriptomics_expert import (
        transcriptomics_expert,
    )
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    adata = _counts()
    if case == "marker":
        adata.uns["normalization"] = {"method": "cpm"}
    elif case == "sparse":
        adata.layers["counts"] = sparse.csr_matrix(adata.X)
        adata.X = sparse.csr_matrix(np.log1p(adata.X))
    else:
        adata.X += 0.5
        adata.layers["counts"] = adata.X.copy()
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("bulk", adata)
    before = adata.copy()
    activities = len(dm.provenance.activities)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["normalize_bulk_counts"].invoke({"modality_name": "bulk"})

    error = parse_tool_error(reply)
    assert error is not None and error.refused, reply
    assert "layers['counts']" in error.next_step
    assert "bulk_normalized" not in dm.list_modalities()
    assert len(dm.provenance.activities) == activities
    if sparse.issparse(before.X):
        np.testing.assert_array_equal(adata.X.toarray(), before.X.toarray())
    else:
        np.testing.assert_array_equal(adata.X, before.X)


def test_normalization_guard_accepts_equal_sparse_raw_counts(tmp_path):
    from lobster.agents.transcriptomics.transcriptomics_expert import (
        transcriptomics_expert,
    )
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    adata = _counts()
    adata.X = sparse.csr_matrix(adata.X)
    adata.layers["counts"] = adata.X.copy()
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("bulk", adata)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["normalize_bulk_counts"].invoke({"modality_name": "bulk"})

    assert parse_tool_error(reply) is None, reply
    np.testing.assert_array_equal(
        dm.get_modality("bulk_normalized").layers["counts"], adata.X.toarray()
    )


def test_existing_sparse_counts_matches_dense_deseq2_without_changing_input():
    dense = _counts()
    dense.layers["counts"] = dense.X.copy()
    sparse_input = dense.copy()
    sparse_input.X = sparse.csr_matrix(sparse_input.X)
    sparse_input.layers["counts"] = sparse.csr_matrix(sparse_input.layers["counts"])
    original = sparse_input.copy()
    service = BulkPreprocessingService()
    expected, stats, ir = service.normalize_counts(dense, method="deseq2")

    actual, sparse_stats, sparse_ir = service.normalize_counts(
        sparse_input, method="deseq2"
    )

    np.testing.assert_array_equal(actual.X, expected.X)
    np.testing.assert_array_equal(actual.layers["counts"], expected.layers["counts"])
    assert sparse_stats == stats
    assert sparse_ir.parameters == ir.parameters
    assert sparse_ir.imports == ir.imports
    assert sparse_ir.code_template == ir.code_template
    assert sparse_ir.render() == ir.render()
    replayed = replay_ir(sparse_ir, adata=original.copy())["adata"]
    np.testing.assert_array_equal(replayed.X, actual.X)
    np.testing.assert_array_equal(replayed.layers["counts"], actual.layers["counts"])
    for key in ("X", "counts"):
        matrix = sparse_input.X if key == "X" else sparse_input.layers[key]
        before = original.X if key == "X" else original.layers[key]
        assert sparse.isspmatrix_csr(matrix)
        np.testing.assert_array_equal(matrix.toarray(), before.toarray())
        assert not np.shares_memory(matrix.data, actual.layers["counts"])
