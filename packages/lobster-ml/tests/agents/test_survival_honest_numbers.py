"""The risk-threshold reply says what its numbers are, and the same call gives the same numbers."""

import re

import numpy as np

AGENT = "survival_analysis_expert"


def _scored(make_survival, seed=0):
    adata = make_survival(seed=seed)
    adata.obs["cox_risk_score"] = np.asarray(adata.X)[:, 0]
    return adata


def _call(run_tool, dm, name="surv", **extra):
    return run_tool(
        AGENT,
        dm,
        "optimize_risk_threshold",
        modality_name=name,
        time_column="time",
        event_column="event",
        n_bootstrap=20,
        **extra,
    )


def test_threshold_reply_says_apparent(dm, run_tool, make_survival):
    dm.store_modality("surv", _scored(make_survival))
    reply, status = _call(run_tool, dm)
    assert status == "success", reply
    assert "apparent" in reply.lower()
    assert "same rows" in reply
    assert "create_ml_splits" in reply


def test_threshold_held_out_when_split_exists(dm, run_tool, make_survival):
    adata = _scored(make_survival)
    split = np.array(["train"] * 80 + ["test"] * 40)
    adata.obs["ml_split"] = split
    dm.store_modality("surv", adata)
    reply, status = _call(run_tool, dm)
    assert status == "success", reply
    match = re.search(
        r"Held-out \(cut chosen on (\d+) train rows, scored on (\d+) test rows\)", reply
    )
    assert match, reply
    assert match.groups() == ("80", "40")
    assert re.search(r"Held-out.*\n- MCC: -?\d\.\d{3}", reply)


def test_early_censored_warning_in_reply(dm, run_tool, make_survival):
    dm.store_modality("surv", _scored(make_survival))
    reply, _ = _call(run_tool, dm, time_horizon=4.63)
    assert "censored before time horizon" in reply


def test_early_censored_excluded(dm, run_tool, make_survival):
    adata = _scored(make_survival)
    times = adata.obs["time"].to_numpy()
    events = adata.obs["event"].to_numpy().astype(bool)
    early = int(((times < 4.63) & ~events).sum())
    assert early > 0
    dm.store_modality("surv", adata)
    reply, status = _call(run_tool, dm, time_horizon=4.63, exclude_early_censored=True)
    assert status == "success", reply
    assert f"Excluded {early} samples" in reply
    assert f"**Rows used**: {adata.n_obs - early}" in reply


def test_threshold_repeatable(dm, run_tool, make_survival):
    dm.store_modality("surv", _scored(make_survival))
    replies = {_call(run_tool, dm)[0].split("**Risk Groups**")[0] for _ in range(3)}
    assert len(replies) == 1


def test_threshold_seed_recorded_in_ir(make_survival):
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalAnalysisService,
    )

    service = SurvivalAnalysisService()
    _, stats_a, ir = service.optimize_threshold(
        _scored(make_survival), "time", "event", n_iterations=20, random_state=7
    )
    _, stats_b, _ = service.optimize_threshold(
        _scored(make_survival), "time", "event", n_iterations=20, random_state=7
    )
    assert ir.parameters["random_state"] == 7
    assert "random_state" in ir.code_template
    assert stats_a["mcc"] == stats_b["mcc"]
