"""Unsupported clustering algorithms refuse before calling an analysis service."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.analysis.clustering_service import ClusteringService
from lobster.testing.provenance_replay import factory_tools


@pytest.mark.parametrize("tool_name", ["cluster_cells", "subcluster_cells"])
@pytest.mark.parametrize("algorithm", ["louvain", "LOUVAIN", "anything_else"])
def test_louvain_refused_with_valid_values(tmp_path, monkeypatch, tool_name, algorithm):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    source = ad.AnnData(
        np.ones((8, 5)),
        obs=pd.DataFrame({"leiden": ["0"] * 8}, index=[f"c{i}" for i in range(8)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(5)]),
    )
    dm.store_modality("cells", source)

    def no_service(*args, **kwargs):
        pytest.fail("An unsupported algorithm reached the clustering service")

    monkeypatch.setattr(ClusteringService, "cluster_and_visualize", no_service)
    monkeypatch.setattr(ClusteringService, "subcluster_cells", no_service)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )
    args = {"modality_name": "cells", "algorithm": algorithm}
    if tool_name == "subcluster_cells":
        args["cluster_key"] = "leiden"

    reply = tools[tool_name].invoke(args)

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert refusal.valid_values == ("leiden",), reply
    assert list(dm.list_modalities()) == ["cells"]
    np.testing.assert_array_equal(dm.get_modality("cells").X, source.X)
    assert not [a for a in dm.provenance.activities if a["type"] == tool_name]
