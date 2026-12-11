"""Combination scoring requires measured controls and fractional inhibition."""

import anndata
import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.errors import ToolRefusal
from lobster.services.drug_discovery.synergy_scoring_service import (
    SynergyScoringService,
)


@pytest.fixture(params=["bliss", "hsa"])
def model(request):
    return request.param


@pytest.fixture
def matrix():
    obs = pd.DataFrame(
        {
            "dose_a": [0.0, 1.0, 0.0, 1.0],
            "dose_b": [0.0, 0.0, 1.0, 1.0],
            "inhibition": [0.0, 0.2, 0.3, 0.7],
        },
        index=["untreated", "mono_a", "mono_b", "combination"],
    )
    return anndata.AnnData(X=np.zeros((4, 1)), obs=obs)


def score(matrix, model):
    return SynergyScoringService().score_combination_matrix(
        matrix, "dose_a", "dose_b", "inhibition", model=model
    )


@pytest.mark.parametrize(
    ("rows", "missing"),
    [
        ([0, 2, 3], ["drug A"]),
        ([0, 1, 3], ["drug B"]),
        ([0, 3], ["drug A", "drug B"]),
        ([3], ["drug A", "drug B"]),
        ([0], ["drug A", "drug B"]),
        ([], ["drug A", "drug B"]),
    ],
)
def test_matrix_refuses_without_monotherapy(matrix, model, rows, missing):
    matrix = matrix[rows].copy()
    before = matrix.obs.copy(deep=True)

    with pytest.raises(ToolRefusal) as caught:
        score(matrix, model)

    refusal = caught.value
    assert "monotherapy" in refusal.what.lower()
    for drug in missing:
        assert drug in refusal.what
    assert "single-agent" in refusal.why
    assert "add" in refusal.next_step.lower()
    assert refusal.valid_values
    pd.testing.assert_frame_equal(matrix.obs, before)


@pytest.mark.parametrize("column", ["dose_a", "dose_b", "inhibition"])
@pytest.mark.parametrize("value", ["not-numeric", None, np.nan, np.inf, -np.inf])
def test_matrix_refuses_nonnumeric_or_nonfinite_values(matrix, model, column, value):
    matrix.obs[column] = matrix.obs[column].astype(object)
    matrix.obs.at["combination", column] = value
    before = matrix.obs.copy(deep=True)

    with pytest.raises(ToolRefusal) as caught:
        score(matrix, model)

    refusal = caught.value
    assert column in refusal.what
    assert "numeric" in refusal.why or "finite" in refusal.why
    assert refusal.next_step
    assert refusal.valid_values
    pd.testing.assert_frame_equal(matrix.obs, before)


@pytest.mark.parametrize("column", ["dose_a", "dose_b", "inhibition"])
def test_matrix_reports_nan_count(matrix, model, column):
    matrix.obs.loc[["mono_a", "combination"], column] = np.nan

    with pytest.raises(ToolRefusal) as caught:
        score(matrix, model)

    refusal = caught.value
    assert column in refusal.what
    assert "NaN" in refusal.why
    assert "2" in refusal.why


@pytest.mark.parametrize("column", ["dose_a", "dose_b"])
def test_matrix_refuses_negative_doses(matrix, model, column):
    matrix.obs.at["combination", column] = -1.0

    with pytest.raises(ToolRefusal) as caught:
        score(matrix, model)

    assert column in caught.value.what
    assert "nonnegative" in caught.value.why


@pytest.mark.parametrize("row", ["mono_a", "combination"])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_matrix_refuses_response_outside_fractional_inhibition(
    matrix, model, row, value
):
    matrix.obs.at[row, "inhibition"] = value

    with pytest.raises(ToolRefusal) as caught:
        score(matrix, model)

    refusal = caught.value
    assert "inhibition" in refusal.what
    assert "fractional inhibition" in refusal.why
    assert "rescale" in refusal.next_step.lower()
    assert refusal.valid_values


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_matrix_accepts_response_boundaries(matrix, model, value):
    matrix.obs["inhibition"] = value

    result, stats, _ = score(matrix, model)

    assert np.isfinite(result.obs.at["combination", "synergy_score"])
    assert stats["n_combination_points"] == 1


def test_valid_matrix_preserves_scores_thresholds_and_input(matrix, model):
    before = matrix.obs.copy(deep=True)

    result, stats, ir = score(matrix, model)

    expected = 0.44 if model == "bliss" else 0.3
    assert result.obs.at["combination", "expected_effect"] == pytest.approx(expected)
    assert result.obs.at["combination", "synergy_score"] == pytest.approx(
        0.7 - expected
    )
    assert result.obs.at["combination", "synergy_classification"] == "synergistic"
    assert (
        result.obs.loc[["untreated", "mono_a", "mono_b"], "synergy_score"].isna().all()
    )
    assert stats["n_synergistic"] == 1
    assert ir.parameters["model"] == model
    pd.testing.assert_frame_equal(matrix.obs, before)

    matrix.obs.at["combination", "inhibition"] = expected + 0.05
    result, _, _ = score(matrix, model)
    assert result.obs.at["combination", "synergy_classification"] == "additive"

    matrix.obs.at["combination", "inhibition"] = expected - 0.15
    result, _, _ = score(matrix, model)
    assert result.obs.at["combination", "synergy_classification"] == "antagonistic"


def test_numeric_text_columns_still_score(matrix, model):
    matrix.obs = matrix.obs.astype(str)

    result, _, _ = score(matrix, model)

    assert result.obs.at["combination", "synergy_score"] == pytest.approx(
        0.26 if model == "bliss" else 0.4
    )


def test_single_nonzero_control_per_drug_is_sufficient(matrix, model):
    matrix = matrix[[1, 2, 3]].copy()

    result, stats, _ = score(matrix, model)

    assert np.isfinite(result.obs.at["combination", "synergy_score"])
    assert stats["n_monotherapy_a"] == 1
    assert stats["n_monotherapy_b"] == 1
