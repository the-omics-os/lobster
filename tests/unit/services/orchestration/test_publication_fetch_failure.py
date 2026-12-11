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


@pytest.mark.parametrize("path", ["sequential", "parallel", "parallel_progress"])
@pytest.mark.parametrize("mixed", [False, True], ids=["all_bad", "mixed"])
def test_queue_contains_fetch_failures_without_losing_later_entries(
    processing, path, mixed
):
    dm, service, content = processing
    good = "pub_queue_good"
    if mixed:
        dm.publication_queue.add_entry(
            PublicationQueueEntry(
                entry_id=good, pmid="35042230", title="Good paper", status="pending"
            )
        )
    before_entry = dm.publication_queue.get_entry(ENTRY).model_dump(mode="json")
    before_files = _files(dm.workspace_path)
    methods = "We processed lung count matrices with scanpy."

    def fetch(source, **kwargs):
        if "35042230" in source:
            return {"content": methods}
        raise urllib.error.HTTPError(source, 429, "Too Many Requests", {}, None)

    content.get_full_content.side_effect = fetch
    content.extract_methods.return_value = {"methods_text": methods}

    def run():
        if path == "sequential":
            return service.process_queue_entries(extraction_tasks="methods")
        ids = [ENTRY, good] if mixed else [ENTRY]
        return service.process_entries_parallel(
            ids,
            extraction_tasks="methods",
            max_workers=2,
            show_progress=path == "parallel_progress",
        ).to_summary_string()

    if mixed:
        reply = run()
        assert ENTRY in reply and "429" in reply, reply
        assert dm.publication_queue.get_entry(good).status == "metadata_enriched"
        saved = dm.workspace_path / "metadata" / f"{good}_methods.json"
        assert json.loads(saved.read_text())["methods_text"] == methods
        # The good entry changes the queue; the failed entry's persisted line does not.
        for name, before in before_files.items():
            if name.endswith("publication_queue.jsonl"):
                bad_before = next(
                    line for line in before.splitlines() if ENTRY.encode() in line
                )
                after = (dm.workspace_path / name).read_bytes()
                bad_after = next(
                    line for line in after.splitlines() if ENTRY.encode() in line
                )
                assert bad_after == bad_before
    else:
        with pytest.raises(ToolFailure, match="429"):
            run()
        assert _files(dm.workspace_path) == before_files
    assert dm.publication_queue.get_entry(ENTRY).model_dump(mode="json") == before_entry
    assert dm.provenance.activities == []


def test_a_determined_paywall_keeps_its_status_without_extraction_claims(processing):
    dm, service, content = processing
    content.get_full_content.return_value = {
        "error": "Paper is paywalled: PMID:35042229",
        "suggestions": "Try institutional access",
    }

    outcome = service.process_entry(
        ENTRY, extraction_tasks="metadata,methods,identifiers"
    )

    assert outcome.final_status == "paywalled" and outcome.is_paywalled
    assert dm.publication_queue.get_entry(ENTRY).status == "paywalled"
    assert outcome.workspace_keys == []
    assert outcome.extracted_identifiers == {} and outcome.dataset_ids == []
    assert not any(outcome.step_results.values())
    assert not list((dm.workspace_path / "metadata").glob(f"{ENTRY}_*.json"))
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


@pytest.mark.parametrize("mode", ["sequential", "parallel"])
def test_queue_tool_records_each_entry_outcome_in_one_batch_record(processing, mode):
    from lobster.agents.research.research_agent import research_agent
    from lobster.testing.provenance_replay import factory_tools

    dm, _, content = processing
    hostile = "pub_queue_x/../y"
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=hostile, pmid="11111111", title="t", status="pending"
        )
    )
    text = "Counts are in GSE123457 and GSE123456."
    content.get_full_content.return_value = {"content": text}
    content.extract_methods.return_value = {"methods_text": text}
    tools = factory_tools(
        research_agent,
        "lobster.agents.research.research_agent",
        dm,
        agent_name="research_agent",
    )

    tools["process_publication_queue"].invoke(
        {
            "extraction_tasks": "methods,identifiers",
            "parallel_workers": 2 if mode == "parallel" else 1,
        }
    )

    # Both paths: one batch record with every entry's outcome, nothing per entry.
    [step] = dm.provenance.activities
    assert step["type"] == "process_publication_queue"
    assert step["description"] == "Batch processing: 2 publication entries"
    assert step["ir"]["parameters"] == {
        "status_filter": "pending",
        "max_entries": 0,
        "entries": [
            {
                "entry_id": ENTRY,
                "status": "metadata_enriched",
                "identifiers": {"geo": ["GSE123456", "GSE123457"]},
            },
            {"entry_id": module.REFUSED_ENTRY_LABEL, "status": "refused"},
        ],
    }
    assert hostile not in repr(dm.provenance.activities)


def test_batch_entry_record_counts_long_identifier_lists():
    geo = [f"GSE{100000 + i}" for i in range(21)]

    record = module.batch_entry_record(
        "pub_queue_1", "handoff_ready", {"sra": ["SRP2", "SRP1"], "geo": geo}, False
    )

    assert record == {
        "entry_id": "pub_queue_1",
        "status": "handoff_ready",
        "identifiers": {"geo": 21, "sra": ["SRP1", "SRP2"]},
    }


def test_sequential_failure_of_a_refused_id_is_recorded_only_as_refused(
    processing, monkeypatch, caplog
):
    import logging

    from lobster.agents.research.research_agent import research_agent
    from lobster.testing.provenance_replay import factory_tools

    dm, _, content = processing
    hostile = "pub_queue_x/../y"
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=hostile, pmid="11111111", title="t", status="pending"
        )
    )
    methods = "We processed lung count matrices with scanpy."
    content.get_full_content.return_value = {"content": methods}
    content.extract_methods.return_value = {"methods_text": methods}
    original = module.PublicationProcessingService.process_entry

    def process_entry(self, entry_id, **kwargs):
        if entry_id == hostile:
            raise ToolFailure("publication fetch did not finish", "the provider failed")
        return original(self, entry_id, **kwargs)

    monkeypatch.setattr(
        module.PublicationProcessingService, "process_entry", process_entry
    )
    tools = factory_tools(
        research_agent,
        "lobster.agents.research.research_agent",
        dm,
        agent_name="research_agent",
    )

    with caplog.at_level(logging.DEBUG):
        tools["process_publication_queue"].invoke({"extraction_tasks": "methods"})

    [step] = dm.provenance.activities
    assert step["ir"]["parameters"]["entries"] == [
        {"entry_id": ENTRY, "status": "metadata_enriched", "identifiers": {}},
        {"entry_id": module.REFUSED_ENTRY_LABEL, "status": "refused"},
    ]
    assert hostile not in repr(dm.provenance.activities)
    assert hostile not in caplog.text


def test_an_all_failed_batch_never_shows_a_refused_id(processing, monkeypatch, caplog):
    import logging

    from lobster.agents.research.research_agent import research_agent
    from lobster.core.tool_contract.apply import apply_tool_contract
    from lobster.testing.provenance_replay import factory_tools

    dm, service, _ = processing
    hostile = "pub_queue_x/../y"
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=hostile, pmid="11111111", title="t", status="pending"
        )
    )

    def process_entry(self, entry_id, **kwargs):  # a failure text that echoes the id
        raise ToolFailure(f"cannot read {entry_id}_metadata.json", "the disk failed")

    monkeypatch.setattr(
        module.PublicationProcessingService, "process_entry", process_entry
    )
    tool = apply_tool_contract(
        factory_tools(
            research_agent,
            "lobster.agents.research.research_agent",
            dm,
            agent_name="research_agent",
        )["process_publication_queue"]
    )

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ToolFailure) as raised:
            service.process_queue_entries(extraction_tasks="methods")
        reply = tool.invoke({"extraction_tasks": "methods"})

    failure = f"{raised.value} {vars(raised.value)}"
    assert ENTRY in failure and module.REFUSED_ENTRY_LABEL in failure
    for shown in (failure, reply, caplog.text, repr(dm.provenance.activities)):
        assert hostile not in shown
    assert dm.provenance.activities == []
