"""A stored formula does not choose the reference level by order of appearance."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.de_analysis_expert"


def test_a_stored_two_level_formula_without_contrast_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    # 'treated' appears first, so order of appearance would make it the reference.
    obs = pd.DataFrame(
        {"condition": ["treated"] * 4 + ["control"] * 4},
        index=[f"sample_{i}" for i in range(8)],
    )
    adata = ad.AnnData(
        rng.negative_binomial(20, 0.3, size=(8, 30)).astype(float),
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(30)]),
    )
    adata.uns["constructed_formula"] = {"formula": "~condition", "main_variable": "condition"}
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.modalities["pb"] = adata
    tools = factory_tools(de_analysis_expert, MODULE, dm)

    reply = tools["run_de_with_formula"].invoke({"pseudobulk_modality": "pb"})

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert set(refusal.valid_values) == {"treated", "control"}
    assert "reference" in refusal.next_step
    assert not [k for k in adata.uns if k.startswith("de_results")]
    assert not dm.provenance.activities
