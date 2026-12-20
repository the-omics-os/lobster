"""Stability and LASSO selection store only the features they select.

Later steps train on the stored modality, so it holds the selected features and no
others, and the exported notebook keeps the same features.
"""

import importlib

import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.testing.provenance_replay import (
    RecordingDataManager,
    factory_tools,
    replay_ir,
)

ML = "lobster.agents.machine_learning.machine_learning_expert"

CASES = [
    (
        "run_stability_selection",
        "_feature_selected",
        "stability_selected",
        {"method": "random_forest", "n_rounds": 10, "n_features": 5},
    ),
    ("run_lasso_selection", "_lasso_selected", "lasso_selected", {"alpha": 1.0}),
]


@pytest.mark.parametrize("tool,suffix,flag,args", CASES)
def test_selection_stores_only_the_selected_features(
    make_class, tool, suffix, flag, args
):
    source = make_class()
    dm = RecordingDataManager({"cls": source.copy()})
    tools = factory_tools(importlib.import_module(ML).machine_learning_expert, ML, dm)

    tools[tool].invoke({"modality_name": "cls", "target_column": "target", **args})

    stored = dm.get_modality("cls" + suffix)
    assert 0 < stored.n_vars < source.n_vars
    assert stored.var[flag].all()
    assert stored.obs_names.equals(source.obs_names)
    replayed = replay_ir(dm.last_ir(tool), adata=source.copy())["adata"]
    assert replayed.var_names.equals(stored.var_names)


def test_lasso_with_no_selected_feature_refuses(dm, run_tool, make_class):
    dm.store_modality("cls", make_class())

    reply, status = run_tool(
        "machine_learning_expert",
        dm,
        "run_lasso_selection",
        modality_name="cls",
        target_column="target",
        alpha=1e6,
    )

    assert status == "error", reply
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "alpha" in reply
    assert "cls_lasso_selected" not in dm.list_modalities()
