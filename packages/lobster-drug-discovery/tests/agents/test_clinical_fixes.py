"""Clinical tools must not substitute assays for trials or reference models."""

from unittest.mock import MagicMock

import pytest

from lobster.agents.drug_discovery.clinical_tools import create_clinical_tools
from lobster.services.drug_discovery.synergy_scoring_service import (
    SynergyScoringService,
)


def tools(manager):
    return {
        t.name: t
        for t in create_clinical_tools(
            manager, MagicMock(), SynergyScoringService(), MagicMock(), MagicMock()
        )
    }


@pytest.mark.parametrize(
    "name",
    ["search_clinical_trials", "get_target_disease_evidence", "indication_mapping"],
)
def test_duplicate_or_misnamed_tools_are_not_bound(name):
    assert name not in tools(MagicMock())


def test_loewe_refuses_single_point_without_logging():
    manager = MagicMock()
    reply = tools(manager)["score_drug_synergy"].invoke(
        {"effect_a": 0.2, "effect_b": 0.2, "effect_ab": 0.7, "model": "loewe"}
    )
    assert reply.startswith("Tool error (refused):")
    assert "dose" in reply.lower() and "combination_matrix" in reply
    manager.log_tool_usage.assert_not_called()


def test_activity_description_is_a_sentence():
    manager = MagicMock()
    tools(manager)["score_drug_synergy"].invoke(
        {"effect_a": 0.2, "effect_b": 0.2, "effect_ab": 0.7}
    )
    call = manager.log_tool_usage.call_args
    description = call.kwargs.get(
        "description", call.args[2] if len(call.args) > 2 else None
    )
    assert isinstance(description, str)
    assert call.kwargs["ir"].operation.endswith("bliss")
