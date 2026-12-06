"""Biomarker panel selection and evaluation finish and record replayable provenance.

Building the provenance step raised (a parameter spec without a default value),
so every call ended in an error after the work was done. Under pandas 3 a text
label column failed earlier: its string dtype is not a numpy dtype.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.agents.proteomics.biomarker_discovery_expert import (
    biomarker_discovery_expert,
)
from lobster.testing.provenance_replay import (
    RecordingDataManager,
    factory_tools,
    replay_ir,
)

pytestmark = pytest.mark.unit

BIOMARKER = "lobster.agents.proteomics.biomarker_discovery_expert"


LABELS = pytest.mark.parametrize(
    "labels",
    [["case", "control"], [1, 0], pd.Categorical(["case", "control"])],
    ids=["text", "numbers", "categories"],
)


def _two_groups(labels):
    """30 samples, 8 proteins: P0 and P1 separate the groups, the rest are noise."""
    rng = np.random.default_rng(0)
    case = np.repeat([True, False], 15)
    group = pd.Series(np.where(case, 0, 1)).map(dict(enumerate(labels)))
    if isinstance(labels, pd.Categorical):
        group = group.astype("category")
    x = rng.normal(10, 1, (30, 8))
    x[case, :2] += 4
    obs = pd.DataFrame({"condition": group.values}, index=[f"s{i}" for i in range(30)])
    return ad.AnnData(x, obs=obs, var=pd.DataFrame(index=[f"P{i}" for i in range(8)]))


@LABELS
def test_panel_selection_succeeds_and_logs_a_replayable_step(tmp_path, labels):
    adata = _two_groups(labels)
    dm = RecordingDataManager({"prot": adata}, workspace_path=tmp_path / "ws")
    tool = factory_tools(biomarker_discovery_expert, BIOMARKER, dm)[
        "select_biomarker_panel"
    ]

    reply = tool.invoke(
        {
            "modality_name": "prot",
            "target_column": "condition",
            "methods": "lasso,stability",
            "n_features": 2,
            "n_iterations": 5,
        }
    )

    assert "Error" not in reply, reply
    panel = dm.modalities["prot_panel_selected"].uns["biomarker_panel"]
    assert set(panel["final_panel"]) == {"P0", "P1"}
    ir = dm.last_ir("select_biomarker_panel")
    assert ir.parameter_schema["target_column"].required is True
    namespace = replay_ir(ir, adata=adata.copy())
    assert namespace["stability_selected"][:2].all()


@LABELS
def test_panel_evaluation_succeeds_and_logs_a_replayable_step(tmp_path, labels):
    adata = _two_groups(labels)
    dm = RecordingDataManager({"prot": adata}, workspace_path=tmp_path / "ws")
    tool = factory_tools(biomarker_discovery_expert, BIOMARKER, dm)[
        "evaluate_biomarker_panel"
    ]

    reply = tool.invoke(
        {
            "modality_name": "prot",
            "target_column": "condition",
            "proteins": ["P0", "P1"],
            "n_outer_folds": 3,
            "n_inner_folds": 2,
        }
    )

    assert "Error" not in reply, reply
    ir = dm.last_ir("evaluate_biomarker_panel")
    assert ir.parameter_schema["target_column"].required is True
    namespace = replay_ir(ir, adata=adata.copy())
    assert np.mean(namespace["aucs"]) > 0.9
