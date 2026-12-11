"""An unknown DE method is refused before any analysis runs (T-34)."""

import pytest

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

from .test_bulk_de_pydeseq2 import DE, _bulk, _dm


@pytest.mark.parametrize("method", ["deseq2_like", "anything_else"])
def test_unknown_method_refused_before_any_work(tmp_path, monkeypatch, method):
    dm = _dm(tmp_path, monkeypatch, _bulk())
    tools = factory_tools(de_analysis_expert, DE, dm)

    reply = tools["run_differential_expression"].invoke(
        {
            "modality_name": "bulk",
            "groupby": "condition",
            "group1": "ctrl",
            "group2": "treat",
            "method": method,
            "save_result": False,
        }
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert refusal.valid_values == ("deseq2", "wilcoxon", "t_test"), reply
    assert not [
        a for a in dm.provenance.activities if a["type"] == "run_differential_expression"
    ]
    assert not [m for m in dm.list_modalities() if m != "bulk"]
