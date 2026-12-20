"""Stability selection returns a small panel of the features that carry signal, and refuses inputs it cannot classify."""

import sys

import numpy as np

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

AGENT = "feature_selection_expert"


def _run(run_tool, dm, **args):
    base = {"modality_name": "cls", "target_column": "target", "n_features": 5}
    return run_tool(
        AGENT,
        dm,
        "run_stability_selection",
        **{**base, **args},
    )


def _panel(dm, name="cls_feature_selected"):
    adata = dm.get_modality(name)
    selected = set(adata.var_names[adata.var["stability_selected"]])
    return adata, selected


def test_rf_panel_is_small(dm, run_tool, make_class):
    dm.store_modality("cls", make_class())
    reply, status = _run(run_tool, dm, method="random_forest")
    assert status == "success", reply
    adata, selected = _panel(dm)
    # 5 features carry signal of 200; the panel is those, not every feature the forest touched
    assert 1 <= len(selected) <= 5
    assert selected <= {f"g{i}" for i in range(5)}
    assert "Selected features: " in reply


def test_label_order_invariant(dm, run_tool, make_class):
    dm.store_modality("a", make_class(labels=("A", "B")))
    dm.store_modality("b", make_class(labels=("B", "A")))
    for name in ("a", "b"):
        reply, status = _run(run_tool, dm, modality_name=name, method="random_forest")
        assert status == "success", reply
    _, panel_a = _panel(dm, "a_feature_selected")
    _, panel_b = _panel(dm, "b_feature_selected")
    assert panel_a == panel_b


def test_numeric_target_not_classified(dm, run_tool, make_class):
    adata = make_class()
    rng = np.random.default_rng(0)
    score = np.round(2 * np.asarray(adata.X)[:, 0] + rng.normal(size=adata.n_obs))
    adata.obs["target"] = score.astype(float)
    dm.store_modality("cls", adata)
    reply, status = _run(run_tool, dm, method="random_forest")
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "task='classification' or task='regression'" in reply


def test_task_classification_keeps_numeric_levels(dm, run_tool, make_class):
    adata = make_class()
    adata.obs["target"] = adata.obs["target"].map({"A": 0.0, "B": 1.0})
    dm.store_modality("cls", adata)
    reply, status = _run(run_tool, dm, method="random_forest", task="classification")
    assert status == "success", reply
    assert len(_panel(dm)[1]) <= 5


def test_missing_xgboost_refused(dm, run_tool, make_class):
    dm.store_modality("cls", make_class())
    original = sys.modules.get("xgboost")
    sys.modules["xgboost"] = None
    try:
        reply, status = _run(run_tool, dm, method="xgboost")
    finally:
        if original is None:
            sys.modules.pop("xgboost", None)
        else:
            sys.modules["xgboost"] = original
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "lobster-ml[xgboost]" in reply
    assert "cls_feature_selected" not in dm.list_modalities()
