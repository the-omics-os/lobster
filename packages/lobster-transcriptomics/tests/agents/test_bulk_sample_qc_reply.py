"""assess_bulk_sample_quality replies with the batch R-squared when batch_key is set (T-35)."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.agents.transcriptomics.transcriptomics_expert import (
    transcriptomics_expert,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"


def test_batch_key_reply(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.poisson(30, size=(12, 500)).astype(np.float32)
    obs = pd.DataFrame(
        {"batch": ["a"] * 6 + ["b"] * 6}, index=[f"S{i}" for i in range(12)]
    )
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality(
        "bulk",
        ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(500)])),
    )
    tools = factory_tools(transcriptomics_expert, MODULE, dm)

    reply = tools["assess_bulk_sample_quality"].invoke(
        {"modality_name": "bulk", "batch_key": "batch"}
    )

    assert "Error assessing" not in reply, reply
    assert "Batch R-squared (PC1-3)" in reply, reply
    assert "PC1" in reply.split("Batch R-squared (PC1-3)")[1]
