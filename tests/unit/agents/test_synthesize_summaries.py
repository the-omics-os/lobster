"""SYNTHESIZE has written guidance, and the three summary tools use it: each
call logs one step that records what was summarised and is never replayed."""

import importlib
from pathlib import Path

import pytest

from lobster.config import aquadif
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import factory_tools

REPO = Path(__file__).resolve().parents[3]
CONTRACT = "lobster-dev/references/aquadif-contract.md"

SUMMARIES = [
    (
        "lobster.agents.transcriptomics.transcriptomics_expert",
        "transcriptomics_expert",
        "create_analysis_summary",
    ),
    (
        "lobster.agents.proteomics.proteomics_expert",
        "proteomics_expert",
        "create_proteomics_summary",
    ),
    (
        "lobster.agents.machine_learning.machine_learning_expert",
        "machine_learning_expert",
        "create_ml_analysis_summary",
    ),
]


def test_synthesize_has_rules_and_examples_in_code_and_both_skill_trees():
    shipped = (REPO / "lobster" / "skills" / CONTRACT).read_text()
    assert shipped == (REPO / "skills" / CONTRACT).read_text()
    for text in (aquadif.__doc__, shipped):
        for needed in (
            "Assign when",
            "Not when",
            "create_proteomics_summary",
            "run_pathway_enrichment",
        ):
            assert needed in text, needed


@pytest.mark.parametrize("module_path,factory_name,tool_name", SUMMARIES)
def test_summary_is_synthesize_and_logs_one_record_only_step(
    tmp_path, module_path, factory_name, tool_name
):
    factory = getattr(importlib.import_module(module_path), factory_name)
    dm = DataManagerV2(workspace_path=tmp_path)
    logged = []
    real = dm.log_tool_usage

    def recording(*args, **kwargs):
        logged.append((args[0] if args else kwargs["tool_name"], kwargs.get("ir")))
        return real(*args, **kwargs)

    dm.log_tool_usage = recording
    tool = factory_tools(factory, module_path, dm)[tool_name]

    assert tool.metadata == {"categories": ["SYNTHESIZE"], "provenance": True}
    assert tool.tags == ["SYNTHESIZE"]

    tool.invoke({})  # nothing analysed yet: still one record of the summary

    assert [name for name, _ in logged] == [tool_name]
    ir = logged[0][1]
    assert ir is not None
    assert ir.exportable is False and ir.replayable is False
