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
