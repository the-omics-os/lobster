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


def _case_label(labels):
    """The positive class is named: labels that are not 0 and 1 need positive_class."""
    return None if isinstance(labels, list) and labels == [1, 0] else str(labels[0])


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
            "positive_class": _case_label(labels),
        }
    )

    assert "Error" not in reply, reply
    ir = dm.last_ir("evaluate_biomarker_panel")
    assert ir.parameter_schema["target_column"].required is True
    namespace = replay_ir(ir, adata=adata.copy())
    # The panel fixed on all samples separates the groups; the in-fold
    # selection over 8 proteins, 6 of them noise, may pick other proteins.
    assert namespace["result"]["locked_mean_auc"] > 0.9
    assert namespace["result"]["mean_auc"] >= 0.5


TOOL_CALLS = pytest.mark.parametrize(
    "tool_name, args",
    [
        ("select_biomarker_panel", {"n_features": 2, "n_iterations": 5}),
        (
            "evaluate_biomarker_panel",
            {"proteins": ["P0", "P1"], "n_outer_folds": 3, "n_inner_folds": 2},
        ),
    ],
    ids=["selection", "evaluation"],
)


@LABELS
@TOOL_CALLS
def test_samples_without_a_label_are_left_out_and_counted(
    tmp_path, labels, tool_name, args
):
    """A missing label was its own "nan" group (or a NaN target the model refused)."""
    adata = _two_groups(labels)
    adata.obs.loc[["s0", "s1", "s29"], "condition"] = np.nan
    dm = RecordingDataManager({"prot": adata}, workspace_path=tmp_path / "ws")
    tool = factory_tools(biomarker_discovery_expert, BIOMARKER, dm)[tool_name]

    extra = {"positive_class": _case_label(labels)} if tool_name == "evaluate_biomarker_panel" else {}
    reply = tool.invoke({"modality_name": "prot", "target_column": "condition", **args, **extra})

    assert "Error" not in reply, reply
    assert "3 samples without a 'condition' label were left out" in reply, reply
    namespace = replay_ir(dm.last_ir(tool_name), adata=adata.copy())
    assert len(namespace["y"]) == 27
    if tool_name == "evaluate_biomarker_panel":
        evaluation = dm.modalities["prot_panel_evaluated"].uns["biomarker_evaluation"]
        assert evaluation["mean_auc"] >= 0.5
        assert evaluation["locked_mean_auc"] > 0.9
