"""Failed cross-database HTTP replies are errors, not successful mapping text."""

from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing import RecordedResponse
from lobster.testing import contract_doubles as doubles
from lobster.tools.knowledgebase_tools import create_cross_database_id_mapping_tool


@pytest.mark.parametrize("variant", ["html", "cut", "rate_limited"])
def test_bad_mapping_reply_has_error_shape_without_writes(
    tmp_path, monkeypatch, variant
):
    dm = DataManagerV2(workspace_path=tmp_path)
    response = [
        RecordedResponse(
            r"https://rest\.ensembl\.org/xrefs/id/ENSG00000141510",
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "recorded"
            / "ensembl_tp53_xrefs.json",
        )
    ]
    with doubles.isolate(
        monkeypatch, served=doubles.serve(response, variant)
    ) as isolation:
        tool = apply_tool_contract(create_cross_database_id_mapping_tool(dm))
        before = {
            str(path): path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file()
        }

        result = tool.invoke(
            {
                "type": "tool_call",
                "id": "bad_mapping",
                "name": tool.name,
                "args": {
                    "ids": "ENSG00000141510",
                    "from_db": "Ensembl",
                    "to_db": "UniProtKB_AC-ID",
                },
            }
        )

        reply = parse_tool_error(result.content)
        assert result.status == "error" and reply.kind == "failed", result.content
        expected_error = (
            "EnsemblRateLimitError"
            if variant == "rate_limited"
            else "EnsemblServiceError"
        )
        assert reply.why.startswith(expected_error + ":")
        assert dm.provenance.activities == [] and dm.list_modalities() == []
        assert {
            str(path): path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file()
        } == before
        assert isolation.problems() == []
