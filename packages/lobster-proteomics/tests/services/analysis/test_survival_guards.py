"""Survival tools: event counts and codes (P-27, G-09), the events-per-parameter
guard (P-09, G-08) and the stratification method (P-23, G-12)."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import REFUSED_PREFIX


def _cohort(n=40, n_events=10, event_codes=(1.0, 0.0), n_proteins=20, seed=0):
    rng = np.random.default_rng(seed)
    events = np.zeros(n)
    events[:n_events] = event_codes[0]
    events[n_events:] = event_codes[1]
    obs = pd.DataFrame(
        {"PFS_days": rng.uniform(20, 400, n), "PFS_event": events}, index=[f"s{i}" for i in range(n)]
    )
    x = rng.normal(10, 1, (n, n_proteins))
    return ad.AnnData(x, obs=obs, var=pd.DataFrame(index=[f"P{i}" for i in range(n_proteins)]))


def _store(dm, **kw):
    dm.store_modality("surv", _cohort(**kw))


def test_cox_refuses_few_events(agent_tools):
    """P-09 / G-08: fewer than 10 events refuses; fewer than 10 per parameter refuses."""
    dm, call = agent_tools("biomarker", lambda dm: _store(dm, n_events=4))
    text, status = call("perform_survival_analysis", modality_name="surv")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "4 events" in text and "find_survival_biomarkers" in text

    def covariates(dm):
        rng = np.random.default_rng(2)
        a = _cohort(n_events=28)
        a.obs["age"] = rng.normal(60, 10, a.n_obs)
        a.obs["stage"] = rng.integers(1, 4, a.n_obs)
        a.obs["grade"] = rng.integers(1, 4, a.n_obs)
        dm.store_modality("surv", a)

    dm, call = agent_tools("biomarker", covariates)
    text, status = call(
        "perform_survival_analysis", modality_name="surv", covariates=["age", "stage", "grade"]
    )
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "10 events per parameter" in text
    text, status = call("perform_survival_analysis", modality_name="surv", covariates=["age"])
    assert status == "success", text
    assert "- Total events: 28" in text
    assert "- Penalizer (L2): 0.1" in text


def test_event_code_two_refuses(agent_tools):
    """P-27 / G-09: a competing-event code is refused; the count is (event == 1)."""
    dm, call = agent_tools("biomarker", lambda dm: _store(dm, n_events=10, event_codes=(2.0, 1.0)))
    text, status = call("perform_survival_analysis", modality_name="surv")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "2.0" in text and "Valid values: 0, 1" in text

    def zero_time(dm):
        a = _cohort()
        a.obs.loc["s0", "PFS_days"] = 0.0
        dm.store_modality("surv", a)

    dm, call = agent_tools("biomarker", zero_time)
    text, status = call("find_survival_biomarkers", modality_name="surv")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "PFS_days" in text


def test_median_survival_is_not_median_duration(agent_tools):
    """P-27: the reply names the Kaplan-Meier median, or says it was not reached."""
    dm, call = agent_tools("biomarker", lambda dm: _store(dm))
    text, status = call("perform_survival_analysis", modality_name="surv")
    assert status == "success", text
    durations = dm.get_modality("surv").obs["PFS_days"]
    assert "Median survival:" not in text
    assert "Median follow-up:" in text
    km = [line for line in text.splitlines() if "Kaplan-Meier median survival" in line]
    assert km, text
    from lifelines import KaplanMeierFitter

    obs = dm.get_modality("surv").obs
    km_median = KaplanMeierFitter().fit(obs["PFS_days"], obs["PFS_event"]).median_survival_time_
    assert f"{km_median:.1f} days" in km[0] or "not reached" in km[0]
    assert f"{durations.median():.1f} days" not in km[0]


def test_stratify_method_changes_groups(agent_tools):
    """P-23 / G-12: quartile splits on the top quartile; optimal is refused."""
    dm, call = agent_tools("biomarker", lambda dm: _store(dm))
    text, status = call("find_survival_biomarkers", modality_name="surv")
    assert status == "success", text
    median_high = 20  # of 40
    assert f"n_high={median_high}" not in text
    results = dm.get_modality("surv_km_biomarkers").uns["batch_kaplan_meier"]["results"]
    assert {r["n_high"] for r in results} == {median_high}
    text, status = call("find_survival_biomarkers", modality_name="surv", stratify_method="quartile")
    assert status == "success", text
    results = dm.get_modality("surv_km_biomarkers").uns["batch_kaplan_meier"]["results"]
    assert {r["n_high"] for r in results} == {10}
    act = [a for a in dm.provenance.activities if a.get("type") == "find_survival_biomarkers"][-1]
    assert act["ir"]["parameters"]["stratify_method"] == "quartile"
    assert "batch_kaplan_meier(" in act["ir"]["code_template"]
    text, status = call("find_survival_biomarkers", modality_name="surv", stratify_method="optimal")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "Valid values: median, tertile, quartile" in text
