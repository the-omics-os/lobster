"""prepare_ml_features says which rows its selection and scaling were fitted on."""

import re

AGENT = "machine_learning_expert"


def _prepare(run_tool, dm, name):
    return run_tool(
        AGENT,
        dm,
        "prepare_ml_features",
        modality_name=name,
        feature_selection="all",
        save_result=False,
    )


def test_fit_on_all_rows_without_split_is_reported(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=20))
    reply, status = _prepare(run_tool, dm, "cls")
    assert status == "success", reply
    assert "fitted on all 120 rows" in reply
    assert "create_ml_splits" in reply


def test_scaler_fit_on_test_rows_is_reported(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=20))
    reply, status = run_tool(
        AGENT, dm, "create_ml_splits", modality_name="cls", save_result=False
    )
    assert status == "success", reply
    split = dm.get_modality("cls").obs["ml_split"]
    n_test = int((split == "test").sum())
    reply, status = _prepare(run_tool, dm, "cls")
    assert status == "success", reply
    assert re.search(rf"including {n_test} test rows", reply), reply
    assert "'cls_train'" in reply


def test_train_split_fit_is_reported(dm, run_tool, make_class):
    dm.store_modality("cls", make_class(n=120, p=20))
    run_tool(AGENT, dm, "create_ml_splits", modality_name="cls", save_result=False)
    n_train = dm.get_modality("cls_train").n_obs
    reply, status = _prepare(run_tool, dm, "cls_train")
    assert status == "success", reply
    assert f"fitted on {n_train} train rows" in reply
