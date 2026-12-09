"""Fold changes compare one group with the reference. With three or more groups
the others are left out, and the stats and the tool reply name them; they used
to be dropped without a word."""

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


def test_the_service_names_the_groups_it_did_not_compare():
    _, stats, _ = MetabolomicsAnalysisService().calculate_fold_changes(
        _log2(["ctrl", "dose_low", "dose_high"]), group_column="condition"
    )

    assert (stats["reference"], stats["comparison"]) == ("ctrl", "dose_high")
    assert stats["groups_not_compared"] == ["dose_low"]


def test_two_groups_leave_none_out():
    _, stats, _ = MetabolomicsAnalysisService().calculate_fold_changes(
        _log2(["ctrl", "treat"]), group_column="condition"
    )

    assert stats["groups_not_compared"] == []


def test_the_tool_reply_names_the_groups_it_did_not_compare(tmp_path):
    adata = _log2(["ctrl", "dose_low", "dose_high"])
    dm, tool = _tool(tmp_path, adata)

    reply = tool.invoke({"modality_name": "met", "group_column": "condition"})

    assert "Fold Change Summary (dose_high vs ctrl)" in reply, reply
    assert "- Groups not compared with ctrl: dose_low\n" in reply, reply
    (call,) = dm.calls_for("run_metabolomics_statistics")
    scope = replay_ir(call.ir, adata=adata.copy())
    assert scope["stats"]["groups_not_compared"] == ["dose_low"]


def test_the_tool_reply_has_no_such_line_for_two_groups(tmp_path):
    _, tool = _tool(tmp_path, _log2(["ctrl", "treat"]))

    reply = tool.invoke({"modality_name": "met", "group_column": "condition"})

    assert "Fold Change Summary (treat vs ctrl)" in reply, reply
    assert "not compared" not in reply
