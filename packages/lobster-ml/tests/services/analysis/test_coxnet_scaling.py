"""A penalised Cox model stores the score of the pipeline it fitted, on every feature scale."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored

from lobster.services.analysis.survival_analysis_service import (
    SurvivalAnalysisService,
)


def _survival(scales, seed=0, n=150):
    """g0 raises the hazard by 1 per unscaled SD; ``scales`` multiplies the columns."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(scales)))
    t_event = rng.exponential(10 / np.exp(x[:, 0]))
    t_cens = rng.uniform(2, 30, n)
    return ad.AnnData(
        X=x * np.asarray(scales, dtype=float),
        obs=pd.DataFrame(
            {
                "time": np.minimum(t_event, t_cens),
                "event": (t_event <= t_cens).astype(int),
            },
            index=[f"s{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(len(scales))]),
    )


def _train(adata, **kwargs):
    return SurvivalAnalysisService().train_cox_model(adata, "time", "event", **kwargs)


def test_stored_score_uses_pipeline():
    """The stored score is the fitted pipeline's prediction: rescaling columns does not reorder it."""
    base = _survival((1, 4, 0.25, 1, 1, 1))
    scaled = base.copy()
    scaled.X = np.asarray(scaled.X) * np.array([1, 10, 0.1, 5, 2, 1])
    fitted_a, stats_a, _ = _train(base, regularized=True)
    fitted_b, stats_b, _ = _train(scaled, regularized=True)
    rho = spearmanr(
        fitted_a.obs["cox_risk_score"], fitted_b.obs["cox_risk_score"]
    ).statistic
    assert rho > 0.99, f"feature scales changed the risk ranking: rho={rho:.3f}"
    events = fitted_a.obs["event"].astype(bool).to_numpy()
    times = fitted_a.obs["time"].to_numpy()
    c_stored = concordance_index_censored(
        events, times, fitted_a.obs["cox_risk_score"]
    )[0]
    assert c_stored == pytest.approx(stats_a["c_index_cv"], abs=0.15)


def test_wide_scales_keep_signal():
    adata = _survival((1, 50, 0.02, 10, 5, 100))
    _, stats, _ = _train(adata, regularized=True)
    assert stats["n_features_selected"] > 0
    assert stats["c_index_cv"] > 0.55


def test_l1_ratio_changes_model():
    adata = _survival((1,) * 6)
    _, a, _ = _train(adata, l1_ratio=0.05)
    _, b, _ = _train(adata, l1_ratio=0.95)
    assert a["regularized"] and b["regularized"]
    assert (
        a["best_alpha"] != b["best_alpha"]
        or a["n_features_selected"] != b["n_features_selected"]
    )


def test_all_zero_coefficients_refused():
    """Constant features carry no signal: every coefficient is zero, so the fit is refused."""
    rng = np.random.default_rng(4)
    n = 100
    const = ad.AnnData(
        X=np.ones((n, 20)),
        obs=pd.DataFrame(
            {
                "time": rng.exponential(10, n),
                "event": rng.binomial(1, 0.7, n).astype(int),
            },
            index=[f"s{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(20)]),
    )
    with pytest.raises(ValueError, match="all coefficients equal to zero"):
        _train(const, regularized=True, cv_folds=3)


def test_nonzero_coefficients_not_refused_for_poor_cv():
    """A null-signal dataset whose fit keeps features: stored with its own CV C-index,
    not refused for that value (no performance threshold)."""
    rng = np.random.default_rng(4)  # CV C-index 0.40 with nonzero coefficients
    n = 100
    noise = ad.AnnData(
        X=rng.normal(size=(n, 20)),
        obs=pd.DataFrame(
            {
                "time": rng.exponential(10, n),
                "event": rng.binomial(1, 0.7, n).astype(int),
            },
            index=[f"s{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(20)]),
    )
    _, stats, _ = _train(noise, regularized=True, cv_folds=3)
    assert stats["n_features_selected"] > 0
    assert stats["c_index_cv"] <= 0.5
