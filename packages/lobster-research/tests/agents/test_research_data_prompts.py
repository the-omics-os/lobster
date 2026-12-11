"""Prompts name available repositories and preserve the queue/download boundary."""

import re
import sys

import pytest

from lobster.agents.data_expert.prompts import create_data_expert_prompt
from lobster.agents.research.prompts import (
    _build_routing_table,
    create_research_agent_prompt,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.data_access.content_access_service import (
    ContentAccessService,
    searchable_dataset_types,
)


@pytest.mark.parametrize("fallback", [False, True])
def test_routing_examples_only_name_searchable_repositories(
    tmp_path, monkeypatch, fallback
):
    service = ContentAccessService(DataManagerV2(workspace_path=tmp_path))
    valid = {kind.value for kind in searchable_dataset_types(service.registry)}
    if fallback:
        monkeypatch.setitem(sys.modules, "lobster.core.omics_registry", None)
    table = _build_routing_table()
    examples = set(re.findall(r'data_type="([^"]+)"', table))
    assert examples and examples <= valid
    assert {"geo", "sra", "pride"} <= examples
    assert "not searchable; use geo" in table


def test_missing_metadata_handoff_does_not_invent_a_subscription_limit():
    prompt = create_research_agent_prompt()
    assert "FREE tier blocks" not in prompt
    assert "Requires premium subscription" not in prompt
    assert "not available in this session" in prompt
    assert "not installed, disabled or failed to build" in prompt


def test_data_prompt_allows_only_controlled_queued_downloads_online():
    prompt = create_data_expert_prompt()
    assert "ZERO ONLINE ACCESS" not in prompt
    assert "Queued downloads may use network access" in prompt
    assert "execute_download_from_queue" in prompt
    assert "independent metadata/database queries" in prompt
    assert "Online operations → research_agent" not in prompt
    assert "list_available_modalities + get_queue_status" in prompt
    assert not re.search(r"\blist_modalities\b", prompt)
