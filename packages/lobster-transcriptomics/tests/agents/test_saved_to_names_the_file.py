"""The "Saved to" a tool reports is a path the user can open.

30 Nov 2026, live session: mark_clusters_as_debris said "Saved to:
<name>.h5ad", the reply told the user "data/<name>.h5ad", and the file was in
.lobster_workspace/data/. A real data manager in a project folder: the path the
tool reports, read from the project folder, is the file it wrote.
"""

import re

import anndata as ad
import numpy as np
import pandas as pd

from lobster.agents.transcriptomics.annotation_expert import annotation_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import factory_tools


def test_mark_debris_reports_the_file_it_saved(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / ".lobster_workspace", auto_scan=False)
    clusters = ["0", "0", "1", "1"]
    dm.store_modality(
        name="cells",
        adata=ad.AnnData(
            X=np.ones((4, 2), dtype=np.float32),
            obs=pd.DataFrame({"leiden": clusters}, index=[f"c{i}" for i in range(4)]),
        ),
    )
    tools = factory_tools(
        annotation_expert, "lobster.agents.transcriptomics.annotation_expert", dm
    )

    text = tools["mark_clusters_as_debris"].invoke(
        {
            "modality_name": "cells",
            "debris_clusters": ["1"],
            "cluster_key": "leiden",
            "save_result": True,
        }
    )

    shown = re.search(r"\*\*Saved to\*\*: (\S+)", text).group(1)
    assert shown == ".lobster_workspace/data/cells_debris_marked.h5ad"
    assert (tmp_path / shown).is_file()
