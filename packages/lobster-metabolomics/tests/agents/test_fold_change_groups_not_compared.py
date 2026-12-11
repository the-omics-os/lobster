"""Fold changes compare every group with the reference. With three or more
groups the stats and the tool reply list each comparison; the others used to be
left out without a fold change."""

from unittest.mock import MagicMock

import anndata as ad
import numpy as np
import pandas as pd

from lobster.agents.metabolomics.shared_tools import create_shared_tools
from lobster.services.analysis.metabolomics_analysis_service import (
    MetabolomicsAnalysisService,
)
from lobster.testing.provenance_replay import RecordingDataManager, replay_ir


def _log2(groups):
    rng = np.random.default_rng(0)
    labels = [g for g in groups for _ in range(3)]
    return ad.AnnData(
        rng.normal(10, 1, size=(len(labels), 5)),
        obs=pd.DataFrame(
            {"condition": labels}, index=[f"S{i}" for i in range(len(labels))]
        ),
        var=pd.DataFrame(index=[f"M{i}" for i in range(5)]),
    )


def _tool(tmp_path, adata):
    dm = RecordingDataManager({"met": adata}, workspace_path=tmp_path / "ws")
    tools = create_shared_tools(
        dm, MagicMock(), MagicMock(), MetabolomicsAnalysisService(), MagicMock()
    )
    return dm, {t.name: t for t in tools}["run_metabolomics_statistics"]


def test_the_service_compares_every_group_with_the_reference():
    adata_fc, stats, _ = MetabolomicsAnalysisService().calculate_fold_changes(
        _log2(["ctrl", "dose_low", "dose_high"]), group_column="condition"
    )

    assert stats["reference"] == "ctrl"
    assert stats["comparisons"] == ["dose_high vs ctrl", "dose_low vs ctrl"]
    assert stats["groups_not_compared"] == []
    assert "log2_fold_change_dose_low" in adata_fc.var


def test_a_named_reference_group_is_used():
    _, stats, _ = MetabolomicsAnalysisService().calculate_fold_changes(
        _log2(["ctrl", "dose_low", "dose_high"]),
        group_column="condition",
        reference_group="dose_low",
    )

    assert stats["reference"] == "dose_low"
    assert stats["comparisons"] == ["ctrl vs dose_low", "dose_high vs dose_low"]


def test_the_tool_reply_lists_each_comparison(tmp_path):
    adata = _log2(["ctrl", "dose_low", "dose_high"])
    dm, tool = _tool(tmp_path, adata)

    reply = tool.invoke(
        {"modality_name": "met", "group_column": "condition", "reference_group": "ctrl"}
    )

    assert "Fold Change Summary (every group vs ctrl)" in reply, reply
    assert "- Comparisons: dose_high vs ctrl, dose_low vs ctrl\n" in reply, reply
    (call,) = dm.calls_for("run_metabolomics_statistics")
    scope = replay_ir(call.ir, adata=adata.copy())
    assert scope["stats"]["groups_not_compared"] == []
    assert scope["stats"]["reference"] == "ctrl"


def test_two_groups_have_one_comparison(tmp_path):
    _, tool = _tool(tmp_path, _log2(["ctrl", "treat"]))

    reply = tool.invoke({"modality_name": "met", "group_column": "condition"})

    assert "- Comparisons: treat vs ctrl\n" in reply, reply
