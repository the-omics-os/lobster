"""Doublet detection refuses when Scrublet is absent instead of substituting a method."""

import anndata as ad
import lobster.services.analysis.enhanced_singlecell_service as esc
import numpy as np
import pandas as pd
import pytest
from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
    SingleCellError,
)

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools


def _clean(n_obs=300, n_vars=200):
    rng = np.random.default_rng(1)
    X = rng.poisson(2, size=(n_obs, n_vars)).astype(np.float32)
    return ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_vars)]),
    )


def test_missing_scrublet_refuses(monkeypatch):
    monkeypatch.setattr(esc, "SCRUBLET_AVAILABLE", False)

    adata = _clean()
    original = adata.copy()
    with pytest.raises(SingleCellError, match="scrublet package"):
        EnhancedSingleCellService().detect_doublets(adata)

    np.testing.assert_array_equal(adata.X, original.X)
    pd.testing.assert_frame_equal(adata.obs, original.obs)


def test_missing_scrublet_tool_refuses_without_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(esc, "SCRUBLET_AVAILABLE", False)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    source = _clean()
    dm.store_modality("sc", source)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["detect_doublets"].invoke({"modality_name": "sc"})

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "scrublet" in refusal.why and "install" in refusal.why.lower()
    assert list(dm.list_modalities()) == ["sc"]
    np.testing.assert_array_equal(dm.get_modality("sc").X, source.X)
    pd.testing.assert_frame_equal(dm.get_modality("sc").obs, source.obs)
    assert not [a for a in dm.provenance.activities if a["type"] == "detect_doublets"]
