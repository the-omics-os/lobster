"""run_stability_selection works without a method on a default install: the
default is random_forest, not xgboost (an optional extra)."""


def test_default_method_runs_and_is_random_forest(dm, run_tool, make_class):
    dm.store_modality("expr", make_class(n=60, p=20))
    reply, status = run_tool(
        "machine_learning_expert",
        dm,
        "run_stability_selection",
        modality_name="expr",
        target_column="target",
        n_features=5,
        n_rounds=3,
    )
    assert status == "success", reply
    logged = [
        a["parameters"]
        for a in dm.provenance.activities
        if a.get("type") == "run_stability_selection"
    ]
    assert logged and logged[-1]["method"] == "random_forest", logged
