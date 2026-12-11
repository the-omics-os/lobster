"""Survival tools refuse inputs that would give a wrong number, and say why."""

import numpy as np
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

AGENT = "survival_analysis_expert"
SURVIVAL_TOOLS = ("train_cox_model", "run_kaplan_meier", "optimize_risk_threshold")


def _store(dm, adata, name="surv"):
    if "cox_risk_score" not in adata.obs:
        adata.obs["cox_risk_score"] = np.asarray(adata.X)[:, 0]
    dm.store_modality(name, adata)
    return name


def _args(tool, name):
    return {"modality_name": name, "time_column": "time", "event_column": "event"}


@pytest.mark.parametrize("tool", SURVIVAL_TOOLS)
@pytest.mark.parametrize("codes", ["three_codes", "text"])
def test_event_codes_refused(dm, run_tool, make_survival, tool, codes):
    adata = make_survival()
    if codes == "three_codes":
        event = adata.obs["event"].to_numpy().copy()
        event[:29] = 2
        adata.obs["event"] = event
    else:
        adata.obs["event"] = np.where(adata.obs["event"] == 1, "dead", "alive")
    reply, status = run_tool(AGENT, dm, tool, **_args(tool, _store(dm, adata)))
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "0 = censored, 1 = event" in reply
    assert ("2" if codes == "three_codes" else "dead") in reply.split("Valid values:")[
        -1
    ]


@pytest.mark.parametrize("tool", SURVIVAL_TOOLS)
def test_missing_time_refused(dm, run_tool, make_survival, tool):
    adata = make_survival()
    time = adata.obs["time"].to_numpy().copy()
    time[[3, 7]] = np.nan
    adata.obs["time"] = time
    reply, status = run_tool(AGENT, dm, tool, **_args(tool, _store(dm, adata)))
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "'time'" in reply and "2 rows" in reply


def test_service_validator_refuses_nan_times(make_survival):
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalAnalysisService,
    )

    adata = make_survival()
    time = adata.obs["time"].to_numpy().copy()
    time[[3, 7]] = np.nan
    adata.obs["time"] = time
    with pytest.raises(ValueError, match="2 rows"):
        SurvivalAnalysisService().train_cox_model(adata, "time", "event")


def test_p_over_n_refused(dm, run_tool, make_survival):
    adata = make_survival(n=40, p=60, seed=1)
    n_events = int(adata.obs["event"].sum())
    assert n_events <= 60
    if n_events < 20:  # the event gate would refuse first
        adata.obs["event"] = 0
        adata.obs.iloc[:30, adata.obs.columns.get_loc("event")] = 1
    reply, status = run_tool(
        AGENT, dm, "train_cox_model", **_args("x", _store(dm, adata))
    )
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "l1_ratio" in reply
    assert "C-index:" not in reply


def test_few_events_per_feature_warns(dm, run_tool, make_survival):
    adata = make_survival(n=120, p=12)
    reply, status = run_tool(
        AGENT, dm, "train_cox_model", **_args("x", _store(dm, adata))
    )
    assert status == "success", reply
    n_events = int(adata.obs["event"].sum())
    assert n_events / 12 < 10
    assert "events per feature" in reply


def test_event_gate_is_a_refusal(dm, run_tool, make_survival):
    adata = make_survival()
    event = np.zeros(adata.n_obs, dtype=int)
    event[:15] = 1
    adata.obs["event"] = event
    reply, status = run_tool(
        AGENT, dm, "run_kaplan_meier", **_args("x", _store(dm, adata))
    )
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "15" in reply and "20" in reply


def test_check_data_text_column(dm, run_tool, make_survival):
    adata = make_survival()
    adata.obs["survival_status"] = np.where(adata.obs["event"] == 1, "dead", "alive")
    reply, status = run_tool(
        AGENT, dm, "check_survival_data", modality_name=_store(dm, adata)
    )
    assert status == "success", reply
    assert "survival_status" in reply and "dead" in reply


def test_install_hint_names_library(make_survival):
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalAnalysisService,
    )

    service = SurvivalAnalysisService()
    service._sksurv_available = False
    with pytest.raises(ImportError, match=r"scikit-survival>=0\.22"):
        service.kaplan_meier_analysis(make_survival(), "time", "event")
