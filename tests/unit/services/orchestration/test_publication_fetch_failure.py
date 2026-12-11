"""Publication fetch failures leave the queue and its persisted bytes unchanged."""

import json
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.schemas.publication_queue import PublicationQueueEntry
from lobster.core.tool_contract.errors import ToolFailure
from lobster.services.orchestration import publication_processing_service as module

ENTRY = "pub_queue_35042229"


@pytest.fixture
def processing(tmp_path, monkeypatch):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=ENTRY,
            pmid="35042229",
            pmc_id="PMC8765432",
            title="Lung atlas",
            status="pending",
        )
    )
    content = Mock(spec=module.ContentAccessService)
    monkeypatch.setattr(module, "ContentAccessService", lambda **kwargs: content)
    service = module.PublicationProcessingService(dm, suppress_provider_logs=False)
    return dm, service, content


def _files(workspace):
    return {
        str(path.relative_to(workspace)): path.read_bytes()
        for path in Path(workspace).rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("task", ["metadata", "methods", "identifiers"])
@pytest.mark.parametrize("failure", ["429", "html", "malformed"])
def test_failed_fetch_propagates_before_queue_or_workspace_writes(
    processing, task, failure
):
    dm, service, content = processing
    if failure == "429":
        content.get_full_content.side_effect = urllib.error.HTTPError(
            "https://example.test/paper", 429, "Too Many Requests", {}, None
        )
    elif failure == "html":
        content.get_full_content.return_value = {
            "error": "Server returned an HTML error page instead of publication content"
        }
    else:
        content.get_full_content.return_value = {
            "error": "Publication XML is malformed"
        }
    before_entry = dm.publication_queue.get_entry(ENTRY).model_dump(mode="json")
    before_files = _files(dm.workspace_path)
    before_activities = list(dm.provenance.activities)

    with pytest.raises(ToolFailure):
        service.process_entry(ENTRY, extraction_tasks=task)

    assert dm.publication_queue.get_entry(ENTRY).model_dump(mode="json") == before_entry
    assert _files(dm.workspace_path) == before_files
    assert dm.provenance.activities == before_activities
    content.extract_methods.assert_not_called()


@pytest.mark.parametrize("mode", ["entry", "sequential", "parallel"])
def test_calling_tool_keeps_one_real_step_after_service_log_removal(processing, mode):
    from lobster.agents.research.research_agent import research_agent
    from lobster.testing.provenance_replay import factory_tools

    dm, _, content = processing
    methods = "We processed lung count matrices with scanpy."
    content.get_full_content.return_value = {"content": methods}
    content.extract_methods.return_value = {"methods_text": methods}
    tools = factory_tools(
        research_agent,
        "lobster.agents.research.research_agent",
        dm,
        agent_name="research_agent",
    )
    if mode == "entry":
        name = "process_publication_entry"
        args = {"entry_id": ENTRY, "extraction_tasks": "methods"}
    else:
        name = "process_publication_queue"
        args = {
            "extraction_tasks": "methods",
            "parallel_workers": 2 if mode == "parallel" else 1,
        }

    tools[name].invoke(args)

    assert dm.publication_queue.get_entry(ENTRY).status == "metadata_enriched"
    assert len(dm.provenance.activities) == 1
    step = dm.provenance.activities[0]
    assert step["type"] == name and step["agent"] == "research_agent"
    assert step["ir"] is not None
    assert step["outputs"] == []


def test_successful_methods_extraction_keeps_the_transition_and_file(processing):
    dm, service, content = processing
    methods = "We processed lung count matrices with scanpy."
    content.get_full_content.return_value = {"content": methods}
    content.extract_methods.return_value = {"methods_text": methods}

    outcome = service.process_entry(ENTRY, extraction_tasks="methods")

    assert outcome.final_status == "metadata_enriched"
    entry = dm.publication_queue.get_entry(ENTRY)
    assert entry.status == "metadata_enriched"
    saved = dm.workspace_path / "metadata" / f"{ENTRY}_methods.json"
    assert json.loads(saved.read_text())["methods_text"] == methods
    assert f"{ENTRY}_methods.json" in outcome.workspace_keys
    # The calling tool owns the real IR; the service must not duplicate it.
    assert dm.provenance.activities == []
