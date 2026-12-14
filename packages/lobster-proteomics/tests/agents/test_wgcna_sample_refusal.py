"""Too few samples for WGCNA is a refusal naming the minimum, not a failure."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import REFUSED_PREFIX


def _twelve_samples(dm):
    rng = np.random.default_rng(0)
    dm.store_modality(
        "prot",
        ad.AnnData(
            rng.normal(10, 1, (12, 40)),
            obs=pd.DataFrame(index=[f"s{i}" for i in range(12)]),
            var=pd.DataFrame(index=[f"P{i}" for i in range(40)]),
        ),
    )


def test_too_few_samples_refuse(agent_tools):
    _, call = agent_tools("biomarker", _twelve_samples)
    text, status = call("identify_coexpression_modules", modality_name="prot")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "12 samples" in text and "15" in text, text
