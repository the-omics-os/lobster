"""The exported marker cell ranks the same log-normalized values the session ranked."""

import ast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc

from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
)
from lobster.testing.provenance_replay import replay_ir

KEYS = ("rank_genes_groups", "rank_genes_groups_filtered")


def _cells(prepared_raw):
    rng = np.random.default_rng(5)
    base = rng.gamma(0.6, 2.0, size=(120, 40))
    base[:60, :8] *= 30
    base[60:, 8:16] *= 30
    counts = rng.poisson(base).astype(np.float32)
    assert counts.max() > 50  # counts the service's raw-count check recognises
    raw = ad.AnnData(counts, var=pd.DataFrame(index=[f"G{i}" for i in range(40)]))
    logged = raw.copy()
    sc.pp.normalize_total(logged, target_sum=1e4)
    sc.pp.log1p(logged)
    adata = ad.AnnData(
        logged.X.copy(),
        obs=pd.DataFrame(
            {"leiden": pd.Categorical(["0"] * 60 + ["1"] * 60)},
            index=[f"c{i}" for i in range(120)],
        ),
        var=raw.var.copy(),
    )
    adata.raw = logged if prepared_raw else raw
    return adata


def _run(adata):
    session, _, ir = EnhancedSingleCellService().find_marker_genes(
        adata.copy(),
        groupby="leiden",
        n_genes=5,
        min_fold_change=0.0,
        min_pct=0.0,
        max_out_pct=1.0,
    )
    replayed = replay_ir(ir, adata=adata.copy())["adata"]
    return session, replayed, ir


def _assert_same_rankings(session, replayed):
    for key in KEYS:
        for field in ("names", "logfoldchanges", "scores", "pvals", "pvals_adj"):
            pd.testing.assert_frame_equal(
                pd.DataFrame(replayed.uns[key][field]),
                pd.DataFrame(session.uns[key][field]),
                check_exact=True,
            )


def test_raw_counts_are_log_normalized_in_the_cell_as_in_the_session():
    adata = _cells(prepared_raw=False)

    session, replayed, ir = _run(adata)

    _assert_same_rankings(session, replayed)
    np.testing.assert_array_equal(replayed.raw.X, session.raw.X)
    assert replayed.raw.X.max() < 50  # log-normalized, not counts
    assert ir.parameters["normalized_for_ranking"] == ".raw.X"


def test_a_prepared_raw_is_not_normalized_twice():
    adata = _cells(prepared_raw=True)

    session, replayed, ir = _run(adata)

    _assert_same_rankings(session, replayed)
    np.testing.assert_array_equal(replayed.raw.X, adata.raw.X)
    np.testing.assert_array_equal(session.raw.X, adata.raw.X)
    assert ir.parameters["normalized_for_ranking"] is None


@pytest.mark.parametrize(
    "normalized_for_ranking",
    [None, ".X", ".raw.X", "x'\");\n__import__('os').getcwd()#){{ 7 * 191 }}"],
)
def test_ranking_normalization_text_stays_a_literal(normalized_for_ranking):
    ir = EnhancedSingleCellService()._create_marker_genes_ir(
        groupby="leiden",
        method="wilcoxon",
        n_genes=5,
        min_fold_change=0.0,
        min_pct=0.0,
        max_out_pct=1.0,
        normalized_for_ranking=normalized_for_ranking,
    )
    tree = ast.parse(ir.render())
    assert not any(
        isinstance(node, ast.Name) and node.id == "__import__"
        for node in ast.walk(tree)
    )
    guard = next(node for node in tree.body if isinstance(node, ast.If))
    with pytest.raises(ValueError) as error:
        exec(  # nosec B102 # runs code the test generated itself
            compile(ast.Module(body=[guard], type_ignores=[]), "marker_guard", "exec"),
            {
                "adata": object(),
                "log_normalize_counts_for_ranking": lambda _: "other matrix",
            },
        )
    assert str(error.value) == (
        "The ranked matrix was not normalized for ranking as in the session "
        f"({normalized_for_ranking}): this is not the session's input."
    )


@pytest.mark.parametrize("prepared_raw", [False, True])
def test_the_cell_refuses_input_that_takes_the_other_branch(prepared_raw):
    _, _, ir = _run(_cells(prepared_raw))
    other = _cells(not prepared_raw)

    with pytest.raises(ValueError, match="normalized"):
        replay_ir(ir, adata=other)
