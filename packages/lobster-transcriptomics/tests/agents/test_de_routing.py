"""Prepared DE follow-ups have a direct route without losing parent delegation."""

from lobster.config.agent_registry import get_agent_registry_config, get_valid_handoffs


def test_prepared_de_has_direct_and_parent_routes():
    config = get_agent_registry_config("de_analysis_expert")
    assert config.supervisor_accessible is True
    assert config.handoff_tool_name == "handoff_to_de_analysis_expert"
    description = config.handoff_tool_description
    assert "prepared" in description.lower()
    assert "transcriptomics_expert" in description

    handoffs = get_valid_handoffs()
    assert "de_analysis_expert" in handoffs["supervisor"]
    assert "de_analysis_expert" in handoffs["transcriptomics_expert"]
    assert "annotation_expert" in handoffs["transcriptomics_expert"]
    assert "annotation_expert" not in handoffs["supervisor"]
