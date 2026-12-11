"""run_variance_filter is a FILTER: its output holds only the kept columns."""

AGENT = "feature_selection_expert"


def test_filter_removes_columns(dm, run_tool, make_class):
    adata = make_class(n=60, p=200)
    # Half the features are constant, so the other half has all the variance
    adata.X[:, 100:] = 0.0
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        AGENT, dm, "run_variance_filter", modality_name="cls", percentile=50
    )
    assert status == "success", reply
    out = dm.get_modality("cls_variance_filtered")
    assert out.n_vars == 100
    assert list(out.var_names) == list(adata.var_names[:100])
    assert "Kept features: 100" in reply
    assert "percentile 50" in reply.lower()
