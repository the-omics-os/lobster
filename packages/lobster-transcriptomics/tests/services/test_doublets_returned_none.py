"""Scrublet that makes no calls is a refusal, without writes or a success log.

The fake stands in for the library's documented return when it cannot set a
cut-off (scrub_doublets and call_doublets return predicted_doublets=None).
"""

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

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"


class ReturnsNoCalls:
    def __init__(self, counts, expected_doublet_rate):
        self.n = counts.shape[0]

    def scrub_doublets(self, **kwargs):
        return np.linspace(0.0, 1.0, self.n), None

    def call_doublets(self, threshold):
        return None


def _adata(n=120, g=60):
    rng = np.random.default_rng(5)
    X = rng.poisson(2, size=(n, g)).astype(np.float32)
    return ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(g)]),
    )


@pytest.fixture
def no_calls(monkeypatch):
    monkeypatch.setattr(esc, "SCRUBLET_AVAILABLE", True)
    monkeypatch.setattr(esc, "scr", type("M", (), {"Scrublet": ReturnsNoCalls}))


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_no_calls_refused_without_writes(no_calls, threshold):
    adata = _adata()
    original = adata.copy()

    with pytest.raises(SingleCellError, match="threshold you choose"):
        EnhancedSingleCellService().detect_doublets(adata, threshold=threshold)

    np.testing.assert_array_equal(adata.X, original.X)
    pd.testing.assert_frame_equal(adata.obs, original.obs)


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_tool_stores_no_modality_and_logs_no_success(no_calls, tmp_path, threshold):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    source = _adata()
    dm.store_modality("sc", source)
    before = list(dm.list_modalities())
    tools = factory_tools(transcriptomics_expert, MODULE, dm)

    reply = tools["detect_doublets"].invoke(
        {"modality_name": "sc", "threshold": threshold}
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "threshold" in refusal.why, reply
    assert "Doublets detected" not in reply
    assert list(dm.list_modalities()) == before
    np.testing.assert_array_equal(dm.get_modality("sc").X, source.X)
    pd.testing.assert_frame_equal(dm.get_modality("sc").obs, source.obs)
    assert not [a for a in dm.provenance.activities if a["type"] == "detect_doublets"]
