"""The hazard-ratio tool numbers the service's absolute-coefficient ordering."""


def test_hazard_ratio_rows_follow_absolute_coefficient_order(
    dm, run_tool, make_survival
):
    adata = make_survival(n=80, p=4)
    adata.var["cox_coefficient"] = [0.2, -0.8, 0.05, 0.6]
    dm.store_modality("cox", adata)
    reply, status = run_tool(
        "survival_analysis_expert",
        dm,
        "get_hazard_ratios",
        modality_name="cox",
        top_n=3,
    )
    assert status == "success", reply
    assert "ranked by absolute Cox coefficient" in reply
    rows = [
        line for line in reply.splitlines() if line.startswith(("| 1 ", "| 2 ", "| 3 "))
    ]
    assert len(rows) == 3
    assert "| 1 | g1 | -0.800 | 0.45 | protective |" == rows[0]
    assert "| 2 | g3 | 0.600 | 1.82 | risk |" == rows[1]
    assert "| 3 | g0 | 0.200 | 1.22 | risk |" == rows[2]
    assert "hazard_ratio" not in dm.get_modality("cox").var


def test_hazard_ratios_read_the_trained_model(dm, run_tool, make_survival):
    """Called on the input modality, the tool reads the modality holding the model."""
    dm.store_modality("surv", make_survival(n=120, p=4))
    reply, status = run_tool(
        "survival_analysis_expert",
        dm,
        "train_cox_model",
        modality_name="surv",
        time_column="time",
        event_column="event",
    )
    assert status == "success", reply
    reply, status = run_tool(
        "survival_analysis_expert", dm, "get_hazard_ratios", modality_name="surv"
    )
    assert status == "success", reply
    assert "'surv_cox_model'" in reply, reply
    assert "| 1 | g0 |" in reply, reply


def test_hazard_ratios_without_a_model_refuse(dm, run_tool, make_survival):
    from lobster.core.tool_contract.protocol import REFUSED_PREFIX

    dm.store_modality("surv", make_survival(n=40, p=3))
    reply, status = run_tool(
        "survival_analysis_expert", dm, "get_hazard_ratios", modality_name="surv"
    )
    assert status == "error" and reply.startswith(REFUSED_PREFIX), reply
    assert "train_cox_model" in reply


def test_survival_check_of_an_unknown_modality_refuses_and_lists_names(
    dm, run_tool, make_survival
):
    from lobster.core.tool_contract.protocol import REFUSED_PREFIX

    dm.store_modality("surv", make_survival(n=40, p=3))
    reply, status = run_tool(
        "survival_analysis_expert", dm, "check_survival_data", modality_name="survv"
    )
    assert status == "error" and reply.startswith(REFUSED_PREFIX), reply
    assert "surv" in reply.replace("'survv'", "")
