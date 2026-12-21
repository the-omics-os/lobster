"""D8 figure contract for lobster-ml."""

import importlib.util
import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MOD = "ml_data"

# The default feature selection (highly variable genes) needs scanpy, which
# lobster-ml installs only with its singlecell extra.
PREPARE_ARGS = (
    {"modality_name": MOD}
    if importlib.util.find_spec("scanpy")
    else {"modality_name": MOD, "feature_selection": "pca"}
)

COX = "ml_data_cox"


def _store(dm, monkeypatch):
    rng = np.random.default_rng(0)
    n, p = 80, 12
    x = rng.normal(size=(n, p))
    obs = pd.DataFrame(
        {
            "target": (rng.random(n) > 0.5).astype(int),
            "event": (rng.random(n) > 0.5).astype(int),
            "time": rng.integers(1, 24, n),
            "batch": ["b1", "b2"] * (n // 2),
        },
        index=[f"s{i}" for i in range(n)],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(p)])
    dm.store_modality(MOD, ad.AnnData(X=x, obs=obs, var=var))


def _store_with_cox(dm, monkeypatch):
    """A copy that already has Cox risk scores (optimize_risk_threshold needs them)."""
    _store(dm, monkeypatch)
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalAnalysisService,
    )

    adata = dm.get_modality(MOD).copy()
    cox_adata, _, _ = SurvivalAnalysisService().train_cox_model(
        adata, time_column="time", event_column="event"
    )
    dm.store_modality(COX, cox_adata, parent_name=MOD)


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(r"\s*(❌\s*)?(error|not available)", first), (
            f"reply is an error: {text[:400]}"
        )
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"
        source = dm.get_modality(MOD)
        assert source.shape == (80, 12)
        if marker == "feature":
            result = dm.get_modality(MOD + "_ml_features")
            assert result.n_obs == source.n_obs
            assert np.isfinite(result.X).all()
        elif marker == "split":
            parts = [
                dm.get_modality(MOD + suffix)
                for suffix in ("_train", "_test", "_validation")
            ]
            names = [set(part.obs_names) for part in parts]
            assert sum(part.n_obs for part in parts) == source.n_obs
            assert set.union(*names) == set(source.obs_names)
            assert not (
                names[0] & names[1] or names[0] & names[2] or names[1] & names[2]
            )
        elif marker == "cross-validated":
            cv = source.uns["cross_validation"]
            assert cv["n_splits"] == len(cv["fold_metrics"]) == 5
            assert 0 <= cv["aggregated_metrics"]["accuracy"]["mean"] <= 1
        elif marker == "variance":
            result = dm.get_modality(MOD + "_variance_filtered")
            assert 0 < result.n_vars < source.n_vars
            np.testing.assert_array_equal(result.X, source[:, result.var_names].X)
        elif marker == "stability":
            result = dm.get_modality(MOD + "_feature_selected")
            assert result.var["stability_probability"].between(0, 1).all()
            assert result.obs_names.equals(source.obs_names)
        elif marker == "lasso":
            result = dm.get_modality(MOD + "_lasso_selected")
            assert np.isfinite(result.var["lasso_coefficient"]).all()
            assert result.obs_names.equals(source.obs_names)
        elif marker == "cox":
            result = dm.get_modality(MOD + "_cox_model")
            assert np.isfinite(result.obs["cox_risk_score"]).all()
            assert np.isfinite(result.var["cox_coefficient"]).all()
        elif marker == "threshold":
            result = dm.get_modality(COX)
            assert result.obs["risk_category"].isin(["high_risk", "low_risk"]).all()
            assert np.isfinite(result.uns["threshold_optimization"]["best_threshold"])
        elif marker == "kaplan":
            curve = source.uns["kaplan_meier"]
            survival = np.asarray(curve["survival"])
            assert len(curve["time"]) == len(survival) > 0
            assert ((0 <= survival) & (survival <= 1)).all()
            assert (np.diff(survival) <= 0).all()

    return check


@pytest.mark.contract
class TestFeatureSelectionExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.machine_learning.feature_selection_expert"
    factory_name = "feature_selection_expert"

    figure_contract_skips = {
        "enrich_pathways_for_selected_features": (
            "HTTP recorded contract: test_enrich_recorded.py::"
            "test_indra_http_recorded_case[feature_selection_expert]"
        ),
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "run_variance_filter",
                {"modality_name": MOD},
                _store,
                _check("variance"),
            ),
            FigureToolCase(
                "run_stability_selection",
                {
                    "modality_name": MOD,
                    "target_column": "target",
                    "method": "random_forest",
                },
                _store,
                _check("stability"),
            ),
            FigureToolCase(
                "run_lasso_selection",
                {"modality_name": MOD, "target_column": "target"},
                _store,
                _check("lasso"),
            ),
        ]


@pytest.mark.contract
class TestMachineLearningExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.machine_learning.machine_learning_expert"
    factory_name = "machine_learning_expert"

    figure_contract_skips = {
        "train_scvi_embedding": "needs the optional scvi-tools package and a model fit",
        "enrich_pathways_for_selected_features": (
            "HTTP recorded contract: test_enrich_recorded.py::"
            "test_indra_http_recorded_case[machine_learning_expert]"
        ),
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "prepare_ml_features", PREPARE_ARGS, _store, _check("feature")
            ),
            FigureToolCase(
                "create_ml_splits", {"modality_name": MOD}, _store, _check("split")
            ),
            FigureToolCase(
                "create_ml_analysis_summary", {}, _store, _check("ml preprocessing")
            ),
            FigureToolCase(
                "cross_validate_classifier",
                {
                    "modality_name": MOD,
                    "target_column": "target",
                    "model_class": "LogisticRegression",
                    "n_splits": 5,
                },
                _store,
                _check("cross-validated"),
            ),
            FigureToolCase(
                "run_variance_filter",
                {"modality_name": MOD},
                _store,
                _check("variance"),
            ),
            FigureToolCase(
                "run_stability_selection",
                {
                    "modality_name": MOD,
                    "target_column": "target",
                    "method": "random_forest",
                },
                _store,
                _check("stability"),
            ),
            FigureToolCase(
                "run_lasso_selection",
                {"modality_name": MOD, "target_column": "target"},
                _store,
                _check("lasso"),
            ),
        ]


@pytest.mark.contract
class TestSurvivalAnalysisExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.machine_learning.survival_analysis_expert"
    factory_name = "survival_analysis_expert"

    def figure_tool_cases(self):
        args = {"event_column": "event", "time_column": "time"}
        return [
            FigureToolCase(
                "train_cox_model", dict(args, modality_name=MOD), _store, _check("cox")
            ),
            FigureToolCase(
                "optimize_risk_threshold",
                dict(args, modality_name=COX),
                _store_with_cox,
                _check("threshold"),
            ),
            FigureToolCase(
                "run_kaplan_meier",
                dict(args, modality_name=MOD),
                _store,
                _check("kaplan"),
            ),
        ]
