"""Selection fits training rows, preserves held-out samples, and reports its fit scope."""

import numpy as np
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.services.ml.feature_selection_service import FeatureSelectionService

CASES = [
    (
        "run_stability_selection",
        "stability_selection",
        "_feature_selected",
        "stability_mean_importance",
        {
            "target_column": "target",
            "method": "random_forest",
            "n_rounds": 3,
            "n_features": 3,
        },
    ),
    (
        "run_lasso_selection",
        "lasso_selection",
        "_lasso_selected",
        "lasso_coefficient",
        {"target_column": "target"},
    ),
    (
        "run_variance_filter",
        "variance_filter",
        "_variance_filtered",
        "variance",
        {},
    ),
]


@pytest.mark.parametrize("tool,method,suffix,column,args", CASES)
def test_selection_reports_unsplit_fit(
    dm, run_tool, make_class, tool, method, suffix, column, args
):
    dm.store_modality("cls", make_class(n=80, p=8, informative=3))
    reply, status = run_tool(
        "machine_learning_expert", dm, tool, modality_name="cls", **args
    )
    assert status == "success", reply
    assert "fitted on all 80 rows" in reply
    assert "create_ml_splits" in reply


@pytest.mark.parametrize("tool,method,suffix,column,args", CASES)
def test_selection_fits_train_rows_only(
    dm, run_tool, make_class, tool, method, suffix, column, args
):
    adata = make_class(n=80, p=8, informative=3)
    adata.obs["ml_split"] = ["train"] * 40 + ["test"] * 40
    adata.X[40:, 0] *= 1e6  # Held-out values must not affect the learned selection.
    expected, _, _ = getattr(FeatureSelectionService(), method)(
        adata[:40].copy(), **args
    )
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        "machine_learning_expert", dm, tool, modality_name="cls", **args
    )
    assert status == "success", reply
    assert "fitted on 40 train rows" in reply
    result = dm.get_modality("cls" + suffix)
    assert result.obs_names.equals(adata.obs_names)
    assert result.var_names.equals(expected.var_names)
    np.testing.assert_allclose(result.var[column], expected.var[column])
    np.testing.assert_array_equal(dm.get_modality("cls").X, adata.X)


@pytest.mark.parametrize("tool,method,suffix,column,args", CASES)
def test_selection_refuses_split_without_train_rows(
    dm, run_tool, make_class, tool, method, suffix, column, args
):
    adata = make_class(n=80, p=8, informative=3)
    adata.obs["ml_split"] = "test"
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        "machine_learning_expert", dm, tool, modality_name="cls", **args
    )
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "train" in reply
    assert "cls" + suffix not in dm.list_modalities()
