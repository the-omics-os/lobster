"""Scientific input validation before a request or provenance write."""

from unittest.mock import MagicMock

import pytest

from lobster.agents.drug_discovery.shared_tools import create_shared_tools
from lobster.services.drug_discovery.target_scoring_service import TargetScoringService


def make_tools(manager=None, opentargets=None, chembl=None):
    return {
        t.name: t
        for t in create_shared_tools(
            manager or MagicMock(),
            chembl or MagicMock(),
            opentargets or MagicMock(),
            MagicMock(),
            TargetScoringService(),
        )
    }


def test_symbol_is_refused_before_network():
    service = MagicMock()
    reply = make_tools(opentargets=service)["search_drug_targets"].invoke(
        {"query": "BRAF"}
    )
    assert reply.startswith("Tool error (refused):")
    assert "resolve_biomedical_identifier" in reply
    service.get_target_disease_evidence.assert_not_called()


@pytest.mark.parametrize(
    "evidence", ['{"known_drug":0.9}', '{"made_up":0.9,"other":0.4}']
)
def test_score_requires_two_measured_dimensions(evidence):
    manager = MagicMock()
    reply = make_tools(manager)["score_drug_target"].invoke(
        {"gene_symbol": "BRAF", "evidence": evidence}
    )
    assert reply.startswith("Tool error (refused):")
    assert "two" in reply.lower()
    manager.log_tool_usage.assert_not_called()


def test_target_compound_reply_uses_converted_value():
    from lobster.services.drug_discovery.chembl_service import ChEMBLService
    import json
    from pathlib import Path

    body = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/recorded/chembl_activity_target_chembl369.json"
        ).read_text()
    )
    service = ChEMBLService()
    service._get_json = lambda *args, **kwargs: (body, None)
    reply = make_tools(chembl=service)["get_target_compounds"].invoke(
        {"target_chembl_id": "CHEMBL369"}
    )
    assert "800.0 nM" in reply or "800 nM" in reply
    assert "censored" in reply and "ug.mL-1" in reply


def test_failed_request_is_not_logged():
    manager, service = MagicMock(), MagicMock()
    service.get_target_disease_evidence.return_value = (
        None,
        {"error": "HTTP 429"},
        object(),
    )
    reply = make_tools(manager, service)["search_drug_targets"].invoke(
        {"query": "ENSG00000157764"}
    )
    assert reply.startswith("Tool error (failed):")
    manager.log_tool_usage.assert_not_called()
