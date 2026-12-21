"""cross_validate_classifier: stratified k-fold CV of a classifier on a modality.

Answers the question the fit alone cannot: how well the classifier holds up on
folds it did not train on. Refuses a target with fewer rows per class than folds.
"""

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

AGENT = "machine_learning_expert"


def test_cross_validate_reports_fold_metrics(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=20, informative=5))
    reply, status = run_tool(
        AGENT,
        dm,
        "cross_validate_classifier",
        modality_name="cls",
        target_column="target",
        model_class="LogisticRegression",
        n_splits=5,
    )
    assert status == "success", reply
    assert "LogisticRegression" in reply
    assert "5 folds" in reply
    assert "AUC" in reply or "auc" in reply.lower()


def test_cross_validate_stores_fold_results(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=20, informative=5))
    run_tool(
        AGENT,
        dm,
        "cross_validate_classifier",
        modality_name="cls",
        target_column="target",
        model_class="LogisticRegression",
        n_splits=5,
    )
    stored = dm.get_modality("cls")
    cv = stored.uns["cross_validation"]
    assert cv["n_splits"] == 5
    assert len(cv["fold_metrics"]) == 5
    assert 0.5 < cv["aggregated_metrics"]["roc_auc"]["mean"] <= 1.0


def test_cross_validate_refuses_too_few_rows_per_class(dm, run_tool, make_class):
    adata = make_class(n=12, p=5, informative=2)
    adata.obs["target"] = ["A"] * 4 + ["B"] * 8
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        AGENT,
        dm,
        "cross_validate_classifier",
        modality_name="cls",
        target_column="target",
        model_class="LogisticRegression",
        n_splits=5,
    )
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "5" in reply


def test_cross_validate_refuses_unknown_model_class(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=5, informative=2))
    reply, status = run_tool(
        AGENT,
        dm,
        "cross_validate_classifier",
        modality_name="cls",
        target_column="target",
        model_class="KNeighborsClassifier",
    )
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "LogisticRegression" in reply


def test_each_model_keeps_its_own_cv_record(dm, run_tool, make_class):
    """Two models on one modality: each record survives and names its model."""
    import re

    dm.store_modality("cls", make_class(n=120, p=20, informative=5))
    replies = {}
    for model in ("LogisticRegression", "RandomForestClassifier"):
        reply, status = run_tool(
            AGENT,
            dm,
            "cross_validate_classifier",
            modality_name="cls",
            target_column="target",
            model_class=model,
            n_splits=5,
        )
        assert status == "success", reply
        replies[model] = reply

    uns = dm.get_modality("cls").uns
    for model, reply in replies.items():
        key = f"cross_validation_{model}"
        assert f"adata.uns['{key}']" in reply, reply
        record = uns[key]
        assert record["model_class"] == model
        auc = float(re.search(r"AUC ([0-9.]+)", reply).group(1))
        assert round(record["aggregated_metrics"]["roc_auc"]["mean"], 3) == auc
    # the unsuffixed key stays, holding the latest run
    assert uns["cross_validation"]["model_class"] == "RandomForestClassifier"
