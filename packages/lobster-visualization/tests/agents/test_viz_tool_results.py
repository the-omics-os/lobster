"""The visualization tools draw and report what their arguments and replies say.

Each test runs the real tools through the factory (see ``viz_cases``) and
checks the drawn figure, a reply field or a refusal.
"""

import numpy as np
import pytest
from viz_cases import Harness, kv, make_cells, make_samples, n_points, refused

DRY = {"save_plot": False}


@pytest.fixture
def cells():
    return make_cells()


@pytest.fixture
def viz(cells, tmp_path):
    return Harness({"cells": cells}, tmp_path)


def test_subsampled_umap_states_drawn_cells_and_seed(tmp_path):
    big = make_cells(n_cells=60_000, n_genes=20)
    viz = Harness({"big": big}, tmp_path)
    reply = viz.call("create_umap_plot", modality_name="big", color_by="percent_mito", **DRY)
    assert reply.status != "error", reply.content
    assert n_points(viz.figures[0]) == 20_000
    assert (kv(reply.content, "cells"), kv(reply.content, "drawn")) == ("60000", "20000")
    assert kv(reply.content, "seed") == "0"


def test_qc_metrics_choose_the_panels(viz):
    reply = viz.call("create_qc_plots", modality_name="cells", metrics=["percent_mito"], **DRY)
    assert reply.status != "error", reply.content
    reply = viz.call(
        "create_qc_plots", modality_name="cells", metrics=["n_counts", "percent_ribo"], **DRY
    )
    assert reply.status != "error", reply.content
    titles = [[a.text for a in fig.layout.annotations] for fig in viz.figures]
    assert titles == [["percent_mito"], ["n_counts", "percent_ribo"]]
    assert kv(reply.content, "metrics") == "n_counts,percent_ribo"


def test_unknown_qc_metric_is_refused(viz):
    reply = viz.call("create_qc_plots", modality_name="cells", metrics=["pct_counts_mt"], **DRY)
    assert refused(reply)
    assert "percent_mito" in reply.content


def test_float_column_drawn_as_categories_warns(viz):
    reply = viz.call("create_umap_plot", modality_name="cells", color_by="pct_mito_rounded", **DRY)
    assert reply.status != "error", reply.content
    assert len(viz.figures[0].data) == 11  # categories, as today (rule held)
    assert "pct_mito_rounded" in kv_line(reply.content, "warning")


def test_report_refuses_a_ref_the_store_does_not_hold(viz):
    reply = viz.call(
        "report_visualization_complete",
        requesting_agent="supervisor",
        figure_ref="f_doesnotexist@r_nothere",
    )
    assert refused(reply)
    assert "no saved figure" in reply.content


def test_report_names_a_saved_figure_ref(viz):
    made = viz.call("create_umap_plot", modality_name="cells", color_by="sample")
    ref = kv(made.content, "figure_ref")
    reply = viz.call(
        "report_visualization_complete", requesting_agent="supervisor", figure_ref=ref
    )
    assert reply.status != "error", reply.content
    assert kv(reply.content, "figure_ref") == ref


@pytest.mark.parametrize(
    "tool,extra",
    [
        ("create_violin_plot", {"groupby": "leiden_res0_5"}),
        ("create_feature_plot", {}),
        ("create_dot_plot", {"groupby": "leiden_res0_5"}),
        ("create_heatmap", {"groupby": "leiden_res0_5"}),
    ],
)
def test_missing_genes_are_named(viz, tool, extra):
    genes = ["gene_0", "gene_1", "MISSING_A", "MISSING_B"]
    reply = viz.call(tool, modality_name="cells", genes=genes, **extra, **DRY)
    assert reply.status != "error", reply.content
    assert kv(reply.content, "genes_missing") == "MISSING_A,MISSING_B"
    none_found = viz.call(tool, modality_name="cells", genes=["MISSING_A"], **extra, **DRY)
    assert refused(none_found)


def test_plot_step_comes_from_the_service():
    import lobster.agents.visualization_expert as agent
    from lobster.services.visualization import visualization_service as service

    assert agent._plot_ir is service.plot_step
    step = service.plot_step("create_umap_plot", "create_umap_plot", {"color_by": "x"}, "d")
    assert step.operation == "lobster.visualization.create_umap_plot"


@pytest.mark.parametrize(
    "tool,args",
    [
        ("create_violin_plot", {"genes": ["gene_0"], "groupby": "leiden"}),
        ("create_dot_plot", {"genes": ["gene_0"], "groupby": "leiden"}),
        ("create_heatmap", {"genes": ["gene_0"], "groupby": "leiden"}),
        ("create_umap_plot", {"color_by": "leiden"}),
        ("create_cluster_composition_plot", {"cluster_col": "leiden"}),
    ],
)
def test_a_wrong_group_key_is_refused_with_the_cluster_candidates(viz, tool, args):
    reply = viz.call(tool, modality_name="cells", **args, **DRY)
    assert refused(reply)
    assert "leiden_res0_5" in reply.content
    assert viz.figures == []


def test_readiness_names_the_cluster_column(viz):
    reply = viz.call("check_visualization_readiness", modality_name="cells")
    assert kv(reply.content, "cluster_columns") == "leiden_res0_5"


def test_reply_names_the_matrix_drawn(cells, tmp_path):
    viz = Harness({"cells": cells}, tmp_path)
    reply = viz.call(
        "create_violin_plot", modality_name="cells", genes=["gene_0"], groupby="sample", **DRY
    )
    assert kv(reply.content, "matrix") == "raw"
    assert max(max(t.y) for t in viz.figures[0].data) == cells.raw[:, "gene_0"].X.max()
    reply = viz.call(
        "create_dot_plot",
        modality_name="cells",
        genes=["gene_0"],
        groupby="sample",
        use_raw=False,
        **DRY,
    )
    assert kv(reply.content, "matrix") == "X"


def test_use_raw_without_raw_is_refused_and_default_reads_x(cells, tmp_path):
    del cells.raw
    viz = Harness({"cells": cells}, tmp_path)
    reply = viz.call(
        "create_heatmap",
        modality_name="cells",
        genes=["gene_0"],
        groupby="sample",
        use_raw=True,
        **DRY,
    )
    assert refused(reply)
    reply = viz.call(
        "create_heatmap", modality_name="cells", genes=["gene_0"], groupby="sample", **DRY
    )
    assert kv(reply.content, "matrix") == "X"


@pytest.mark.parametrize(
    "basis,axis", [("X_pca", "PC1"), ("X_tsne", "t-SNE 1"), ("X_umap", "UMAP 1")]
)
def test_umap_tool_draws_the_chosen_basis(viz, cells, basis, axis):
    reply = viz.call(
        "create_umap_plot", modality_name="cells", color_by="sample", basis=basis, **DRY
    )
    assert reply.status != "error", reply.content
    fig = viz.figures[0]
    assert fig.layout.xaxis.title.text.startswith(axis)
    drawn = np.concatenate([t.x for t in fig.data if t.x is not None])
    assert np.allclose(np.sort(drawn), np.sort(cells.obsm[basis][:, 0]))
    assert kv(reply.content, "basis") == basis


def test_pca_axes_carry_the_variance_explained(viz, cells):
    viz.call("create_umap_plot", modality_name="cells", color_by="sample", basis="X_pca", **DRY)
    pct = cells.uns["pca"]["variance_ratio"][0] * 100
    assert f"{pct:.1f}%" in viz.figures[0].layout.xaxis.title.text


def test_unknown_basis_is_refused(viz):
    reply = viz.call(
        "create_umap_plot", modality_name="cells", color_by="sample", basis="X_phate", **DRY
    )
    assert refused(reply)
    assert "X_tsne" in reply.content


def test_readiness_lists_only_drawable_plots(viz):
    reply = viz.call("check_visualization_readiness", modality_name="cells")
    drawable = kv(reply.content, "drawable").split(",")
    assert "create_umap_plot(basis=X_pca)" in drawable
    assert {d.split("(")[0] for d in drawable} <= set(viz.tools)


def test_composition_names_the_sample_column_it_chose(viz):
    reply = viz.call(
        "create_cluster_composition_plot", modality_name="cells", cluster_col="leiden_res0_5", **DRY
    )
    assert reply.status != "error", reply.content
    assert kv(reply.content, "sample_col") == "sample"
    assert kv(reply.content, "cells_per_sample") == "s0:100,s1:100,s2:100"
    assert "'sample'" in viz.dm.last_ir("create_cluster_composition_plot").description


def test_readiness_on_samples_lists_group_columns_and_drawable_plots(tmp_path):
    viz = Harness({"prot": make_samples()}, tmp_path)
    reply = viz.call("check_visualization_readiness", modality_name="prot")
    assert kv(reply.content, "groupby_columns") == "condition"
    drawable = kv(reply.content, "drawable").split(",")
    assert {"create_violin_plot", "create_heatmap"} <= set(drawable)
    assert kv(reply.content, "stored_results") == "differential_expression"


@pytest.mark.parametrize(
    "tool,args",
    [
        ("check_visualization_readiness", {}),
        ("create_umap_plot", {"color_by": "sample"}),
        ("create_elbow_plot", {}),
    ],
)
def test_unknown_modality_is_refused_with_the_loaded_ones(viz, tool, args):
    reply = viz.call(tool, modality_name="nope", **args)
    assert refused(reply)
    assert "cells" in reply.content


def test_more_categories_than_colours_warns(viz):
    reply = viz.call("create_umap_plot", modality_name="cells", color_by="fine", **DRY)
    assert "20 categories" in kv_line(reply.content, "warning")


def test_violin_warns_on_small_groups(viz):
    reply = viz.call(
        "create_violin_plot", modality_name="cells", genes=["gene_0"], groupby="tiny", **DRY
    )
    assert "b:10" in kv_line(reply.content, "warning")


def kv_line(text: str, key: str) -> str:
    """Every ``key=`` line of ``text``, joined."""
    return "\n".join(line for line in text.splitlines() if line.startswith(f"{key}="))
