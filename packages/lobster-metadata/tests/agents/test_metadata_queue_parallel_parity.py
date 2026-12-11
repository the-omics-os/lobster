"""process_metadata_queue reports the same run with one worker and with two.

The same two-entry queue, one entry with too little disease data, is processed
with parallel_workers=1 (sequential) and =2 (parallel, progress UI stubbed). Both
reports carry the same counts and the same quality flag summary, and both mark the
low-coverage entry failed and go on with the other.
"""

import contextlib
import re
from unittest.mock import MagicMock, Mock, patch

import pytest

from lobster.core.publication_queue import PublicationQueue
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.schemas.publication_queue import (
    HandoffStatus,
    PublicationQueueEntry,
    PublicationStatus,
)

MODULE = "lobster.agents.metadata_assistant.metadata_assistant"
LOW = "sra_PRJNA2_samples"  # the entry whose disease data is too sparse

SAMPLE = {
    "experiment_accession": "SRX001",
    "study_accession": "SRP001",
    "bioproject": "PRJNA1",
    "organism_name": "Homo sapiens",
    "organism_taxid": "9606",
    "library_strategy": "AMPLICON",
    "library_source": "METAGENOMIC",
    "library_selection": "PCR",
    "library_layout": "PAIRED",
    "instrument": "Illumina MiSeq",
    "instrument_model": "Illumina MiSeq",
    "public_url": "https://example.org/run",
}


def _workspace_data(key):
    samples = []
    for i in range(3):
        sample = dict(SAMPLE, run_accession=f"SRR{key[-9:-8]}{i}")
        sample["sample_accession"] = f"SRS{i}"
        sample["biosample"] = f"SAMN{i}"
        if i == 0:
            sample["env_medium"] = "Stool"  # the others have no body site: flagged
        samples.append(sample)
    return {
        "identifier": key,
        "content_type": "sra_samples",
        "data": {"samples": samples, "sample_count": len(samples)},
    }


def _filtering():
    service = Mock()
    service.parse_criteria.return_value = {}

    def apply_filters(samples, parsed):
        if any(s["run_accession"].startswith("SRR2") for s in samples):
            raise ValueError(
                "Insufficient disease data coverage: 10.0% coverage (minimum 50%)"
            )
        return samples, {}, Mock()

    service.apply_filters.side_effect = apply_filters
    return service


@contextlib.contextmanager
def _progress(*_):
    yield MagicMock()


def _run(tmp_path, workers):
    queue = PublicationQueue(tmp_path / f"queue_{workers}.jsonl")
    for i in (1, 2):
        queue.add_entry(
            PublicationQueueEntry(
                entry_id=f"entry_{i}",
                pmid=f"1234567{i}",
                status=PublicationStatus.HANDOFF_READY,
                workspace_metadata_keys=[f"sra_PRJNA{i}_samples"],
                dataset_ids=[f"PRJNA{i}"],
            )
        )
    dm = Mock(spec=DataManagerV2)
    dm.publication_queue = queue
    dm.workspace_path = tmp_path
    dm.metadata_store = {}
    dm.log_tool_usage = Mock()

    ws = Mock()
    ws.read_content.side_effect = lambda key, content_type=None: _workspace_data(key)
    settings = Mock()
    settings.get_agent_llm_params.return_value = {}
    with contextlib.ExitStack() as stack:
        enter = stack.enter_context
        enter(patch("lobster.agents.expert_builder.get_settings", return_value=settings))
        enter(patch("lobster.agents.expert_builder.create_llm", return_value=MagicMock()))
        agent = enter(patch("lobster.agents.expert_builder.create_react_agent"))
        enter(patch(f"{MODULE}.MetadataStandardizationService"))
        enter(patch(f"{MODULE}.SampleMappingService"))
        enter(patch(f"{MODULE}.MICROBIOME_FEATURES_AVAILABLE", True))
        enter(patch(f"{MODULE}.MicrobiomeFilteringService"))
        enter(patch(f"{MODULE}.DiseaseStandardizationService"))
        enter(patch(f"{MODULE}.MetadataFilteringService", return_value=_filtering()))
        enter(patch(f"{MODULE}.PROGRESS_UI_AVAILABLE", True))
        enter(patch(f"{MODULE}.parallel_workers_progress", _progress))
        enter(
            patch(
                "lobster.services.data_access.workspace_content_service."
                "WorkspaceContentService",
                return_value=ws,
            )
        )
        from lobster.agents.metadata_assistant.metadata_assistant import (
            metadata_assistant,
        )

        metadata_assistant(data_manager=dm)
        tools = agent.call_args[1]["tools"]
        tool = next(t for t in tools if t.name == "process_metadata_queue")
        report = tool.func(filter_criteria="human", parallel_workers=workers)
    return report, queue


def _summary(report):
    counts = {
        name: re.search(rf"\*\*{name}\*\*: (\d+)", report)
        for name in (
            "Entries Processed",
            "Successful",
            "Failed",
            "Samples Extracted",
            "Samples Valid",
            "Samples After Filter",
        )
    }
    flags = report.split("### Quality Flag Summary\n", 1)
    flag_lines = (
        [line for line in flags[1].splitlines() if line.startswith("- ")]
        if len(flags) == 2
        else None
    )
    return {k: m and int(m.group(1)) for k, m in counts.items()}, flag_lines


@pytest.mark.usefixtures("mock_provider_config")
def test_one_and_two_workers_report_the_same_run(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    one, one_queue = _run(tmp_path / "one", 1)
    two, two_queue = _run(tmp_path / "two", 2)

    assert _summary(one) == _summary(two), (one, two)
    counts, flags = _summary(one)
    assert counts["Entries Processed"] == 2
    assert counts["Successful"] == 1 and counts["Failed"] == 1
    assert flags, one  # the flagged samples of the kept entry are counted
    for report in (one, two):
        # the reason is shown; no route that cannot reach the failed samples
        assert "- entry_2: Disease validation failed: Insufficient" in report
        assert "enrich_samples_with_disease" not in report
    for queue in (one_queue, two_queue):
        assert (
            queue.get_entry("entry_1").handoff_status == HandoffStatus.METADATA_COMPLETE
        )
        low = queue.get_entry("entry_2")
        assert low.handoff_status == HandoffStatus.METADATA_FAILED
        assert any("Insufficient disease data" in e for e in low.error_log)
