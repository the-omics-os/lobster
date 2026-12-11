"""A second normalisation keeps the raw counts (T-02) and is refused (G-03)."""

import anndata as ad
import numpy as np
import pandas as pd
from lobster.core.tool_contract.protocol import parse_tool_error

from lobster.services.analysis.bulk_preprocessing_service import (
    BulkPreprocessingService,
)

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
    tools = factory_tools(transcriptomics_expert, "lobster.agents.transcriptomics.transcriptomics_expert", dm)
    tool = tools["normalize_bulk_counts"]

    first = tool.invoke({"modality_name": "bulk"})
    assert "Normalization complete" in first, first
    assert "bulk_normalized" in dm.list_modalities()

    reply = tool.invoke({"modality_name": "bulk_normalized"})
    refusal = parse_tool_error(reply)
    assert refusal.refused
    assert refusal.next_step == "normalise from layers['counts'] in a new call on the raw modality"
    assert "bulk_normalized_normalized" not in dm.list_modalities()

    # A raw matrix with a counts layer is still normalised.
    dm.store_modality("raw_with_layer", _counts())
    assert "Normalization complete" in tool.invoke({"modality_name": "raw_with_layer"})
