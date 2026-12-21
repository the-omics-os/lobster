"""Kaplan-Meier across three or more groups gives one log-rank p-value."""


AGENT = "survival_analysis_expert"


def _three_groups(make_survival):
    adata = make_survival(n=90, p=3)
    adata.obs["arm"] = ["A", "B", "C"] * 30
    # Arm C has a shorter time: a real difference between groups
    arm_c = adata.obs["arm"] == "C"
    adata.obs.loc[arm_c, "time"] = adata.obs.loc[arm_c, "time"] / 4
    return adata


def test_three_groups_have_p_value(dm, run_tool, make_survival):
    dm.store_modality("surv", _three_groups(make_survival))
    reply, status = run_tool(
        AGENT,
        dm,
        "run_kaplan_meier",
        modality_name="surv",
        time_column="time",
        event_column="event",
        group_column="arm",
    )
    assert status == "success", reply
    assert "Log-rank" in reply
    assert "p=" in reply and "3 groups" in reply


def test_two_groups_still_have_p_value(dm, run_tool, make_survival):
    adata = make_survival(n=60, p=3)
    adata.obs["arm"] = ["A", "B"] * 30
    dm.store_modality("surv", adata)
    reply, status = run_tool(
        AGENT,
        dm,
        "run_kaplan_meier",
        modality_name="surv",
        time_column="time",
        event_column="event",
        group_column="arm",
    )
    assert status == "success", reply
    assert "Log-rank" in reply and "p=" in reply


def test_median_survival_has_interval(dm, run_tool, make_survival):
    dm.store_modality("surv", make_survival())
    reply, status = run_tool(
        AGENT,
        dm,
        "run_kaplan_meier",
        modality_name="surv",
        time_column="time",
        event_column="event",
    )
    assert status == "success", reply
    assert "95% CI" in reply
