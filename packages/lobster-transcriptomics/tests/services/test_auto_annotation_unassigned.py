"""Marker annotation leaves clusters without enriched reference markers unassigned."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lobster.services.analysis.enhanced_singlecell_service import EnhancedSingleCellService
from lobster.testing.provenance_replay import replay_ir

MARKERS = {"T cells": ["CD3D", "CD3E"], "B cells": ["CD19", "MS4A1"]}


def _cells(as_sparse):
    counts = np.ones((60, 6))
    counts[:20, :2] += 9
    counts[20:40, 2:4] += 7
    counts[40:, 4:] += 8
    return ad.AnnData(
        X=sparse.csr_matrix(counts) if as_sparse else counts,
        obs=pd.DataFrame(
            {"leiden": pd.Categorical(["T"] * 20 + ["B"] * 20 + ["H"] * 20)},
            index=[f"c{i}" for i in range(60)],
        ),
        var=pd.DataFrame(index=["CD3D", "CD3E", "CD19", "MS4A1", "ALB", "APOA1"]),
    )


@pytest.mark.parametrize("as_sparse", [False, True])
def test_cluster_without_marker_set_is_unassigned(as_sparse):
    source = _cells(as_sparse)
    result, stats, ir = EnhancedSingleCellService().annotate_cell_types(
        source, cluster_key="leiden", reference_markers=MARKERS
    )

    assert result.obs["cell_type"].astype(str).tolist() == (
        ["T cells"] * 20 + ["B cells"] * 20 + ["Unassigned"] * 20
    )
    assert stats["marker_scores"]["H"] == pytest.approx({"T cells": -4.5, "B cells": -3.5})
    assert stats["marker_scores"]["T"]["T cells"] == pytest.approx(9)
    assert stats["marker_scores"]["B"]["B cells"] == pytest.approx(7)
    assert "cell_type" not in source.obs
    replayed = replay_ir(ir, adata=source.copy())["adata"]
    pd.testing.assert_series_equal(replayed.obs["cell_type"], result.obs["cell_type"])


def test_no_outside_cells_cannot_establish_marker_enrichment():
    source = _cells(False)[:20].copy()
    source.obs["leiden"] = "only"

    result, stats, _ = EnhancedSingleCellService().annotate_cell_types(
        source, cluster_key="leiden", reference_markers=MARKERS
    )

    assert set(result.obs["cell_type"]) == {"Unassigned"}
    assert stats["marker_scores"]["only"] == {"T cells": 0, "B cells": 0}
