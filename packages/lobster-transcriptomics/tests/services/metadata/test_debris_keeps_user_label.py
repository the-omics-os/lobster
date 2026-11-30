"""Marking a cluster as debris keeps the label the user gave it.

30 Nov 2026, live session: the user labelled cluster 7 "Doublets/Multiplets";
the model then flagged it as debris and the saved file said "Debris" instead.
What the user chose must be what is saved: the debris flag goes in is_debris,
and only a cell without a label is labelled "Debris".
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.metadata.manual_annotation_service import (
    ManualAnnotationService,
)
from lobster.testing.provenance_replay import replay_ir


@pytest.fixture
def labelled():
    clusters = ["0"] * 4 + ["1"] * 3 + ["2"] * 2
    labels = ["B cells"] * 4 + ["Doublets/Multiplets"] * 3 + ["Unassigned"] * 2
    obs = pd.DataFrame(
        {"leiden": clusters, "cell_type_manual": labels},
        index=[f"cell{i}" for i in range(len(clusters))],
    )
    return ad.AnnData(X=np.ones((len(clusters), 3), dtype=np.float32), obs=obs)


def test_a_debris_cluster_keeps_its_label_and_an_unlabelled_one_says_debris(
    labelled,
):
    service = ManualAnnotationService()

    marked, stats, ir = service.mark_debris_clusters(labelled, "leiden", ["1", "2"])

    by_cluster = marked.obs.groupby("leiden", observed=True)["cell_type_manual"]
    assert by_cluster.unique().map(list).to_dict() == {
        "0": ["B cells"],
        "1": ["Doublets/Multiplets"],
        "2": ["Debris"],
    }
    assert marked.obs["is_debris"].tolist() == [False] * 4 + [True] * 5
    assert stats["n_debris_cells"] == 5

    replayed = replay_ir(ir, adata=labelled.copy())["adata"]
    pd.testing.assert_frame_equal(replayed.obs, marked.obs)


def test_the_coverage_counts_a_labelled_debris_cluster_as_debris(labelled):
    service = ManualAnnotationService()
    marked, _, _ = service.mark_debris_clusters(labelled, "leiden", ["1", "2"])

    coverage = service.validate_annotation_coverage(marked, "cell_type_manual")

    assert coverage["debris_cells"] == 5
    assert coverage["unassigned_cells"] == 0
    assert coverage["annotated_cells"] == 4
    assert coverage["cell_type_names"] == ["B cells"]
