"""Executed tool contract for lobster-research (contract kit).

Every case is a valid call of a bound tool, run through the real factory behind
the kit's doubles (no network, only declared model replies). Each case asserts
on what the tool wrote, not only on its reply.
"""

import json
from pathlib import Path

import pytest

from lobster.testing import (
    ChainCase,
    ChainStep,
    RecordedResponse,
    RecordedResponseCase,
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
)

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"
PUBMED_RESPONSES = [
    RecordedResponse(
        r"esearch\.fcgi",
        RECORDED / "pubmed_esearch_one.json",
        content_type="application/json",
    ),
    RecordedResponse(
        r"efetch\.fcgi",
        RECORDED / "pubmed_efetch_35042229.xml",
        content_type="text/xml",
    ),
]


@pytest.fixture(autouse=True)
def no_shared_redis(monkeypatch):
    """The rate limiter opens one Redis pool per process and pings localhost when
    it is first built; the kit would count that ping as network. Tests run with
    no pool (the limiter's own no-Redis path)."""
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)


PAPER = "PMID:35042229"


def _paper(dm, mp) -> None:
    """A publication in the session, as read_full_publication leaves it."""
    dm.metadata_store[PAPER] = {
        "identifier": PAPER,
        "title": "Single-cell atlas of the lung",
        "abstract": "We profile 40,000 cells from 12 donors.",
        "source": "PMC",
        "cached_at": "2026-12-01T00:00:00",
    }


QUEUED = "pub_queue_35042229"


def _queued(dm, mp) -> None:
    """One pending publication queue entry, as a search leaves it."""
    from lobster.core.schemas.publication_queue import PublicationQueueEntry

    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=QUEUED,
            pmid="35042229",
            pmc_id="PMC8765432",
            title="Single-cell atlas of the lung",
            status="pending",
            priority=5,
        )
    )


def _processed(reply, dm):
    import json

    entry = dm.publication_queue.get_entry(QUEUED)
    assert entry.status == "metadata_enriched", reply[:400]
    saved = dm.workspace_path / "metadata" / f"{QUEUED}_methods.json"
    assert "scanpy" in json.loads(saved.read_text())["methods_text"].lower()
    steps = [
        a
        for a in dm.provenance.activities
        if a["type"] in {"process_publication_entry", "process_publication_queue"}
    ]
    assert len(steps) == 1
    assert steps[0]["ir"] is not None and steps[0]["outputs"] == []


def _written(reply, dm):
    """The paper is written to the literature workspace as a file."""
    written = list((dm.workspace_path / "literature").glob("*.json"))
    assert written, f"no literature file written: {reply[:300]}"
    assert "35042229" in written[0].name


def _found_one_paper(reply, dm):
    assert "Single-cell atlas of the lung" in reply, reply[:400]
    assert "35042229" in reply, reply[:400]


def _one_unreplayed_step(dm, tool_name):
    """The cached read left one step of its own, which a replay does not run."""
    steps = [a for a in dm.provenance.activities if a["type"] == tool_name]
    assert len(steps) == 1, [a["type"] for a in dm.provenance.activities]
    ir = steps[0]["ir"]
    assert ir is not None and ir["replayable"] is False and ir["exportable"] is False


def _full_publication(reply, dm):
    assert "PMC8765432" in reply and "min_genes=200" in reply, reply[:400]
    cached = dm.get_cached_publication("PMC8765432")
    assert "scanpy" in cached["content"].lower()
    _one_unreplayed_step(dm, "read_full_publication")


def _methods_found(reply, dm):
    assert "scanpy" in reply.lower(), reply[:400]
    assert "pmc_xml" in reply
    _one_unreplayed_step(dm, "extract_methods")


def _empty_download_queue(dm, mp):
    """An existing empty queue, ready for the research agent to populate."""
    assert dm.download_queue.list_entries() == []


def _prepared(reply, dm):
    entries = dm.download_queue.list_entries()
    assert len(entries) == 1, reply[:400]
    entry = entries[0]
    assert entry.dataset_id == "PXD012345" and entry.database == "pride"
    assert entry.matrix_url.endswith("proteins.tsv")
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "prepare_dataset_download"
    assert all(isinstance(output, str) for output in activity["outputs"])


def _peptide_found(reply, dm):
    assert "DBAASP:1" in reply and "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES" in reply
    assert dm.provenance.activities == []


def _validated_dataset(dm, mp):
    dm.metadata_store["GSE123456"] = {
        "metadata": {
            "title": "Lung atlas",
            "n_samples": 12,
            "database": "geo",
            "samples": {
                f"S{i}": {"characteristics_ch1": ["condition: Control"]}
                for i in range(12)
            },
        },
        "validation_result": {"recommendation": "proceed"},
    }


def _validated_cached(reply, dm):
    assert "Metadata Validation Report for GSE123456" in reply
    assert "**PROCEED**" in reply and "condition" in reply
    assert "Dataset Already Validated" not in reply
    assert "Lung atlas" in reply and "Sample Count**: 12" in reply
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "validate_dataset_metadata"
    assert all(isinstance(output, str) for output in activity["outputs"])


def _dataset_found(reply, dm):
    assert "GSE123456" in reply and "Single-cell atlas" in reply, reply[:400]
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "fast_dataset_search"
    assert len(activity["outputs"]) == 1
    entity = dm.provenance.entities[activity["outputs"][0]]
    assert entity["metadata"]["accession"] == "GSE123456"
    assert entity["metadata"]["repository"] == "geo"


def _no_linked_datasets(reply, dm):
    _found_one_paper(reply, dm)
    assert "No datasets found" in reply, reply[:400]
    assert dm.provenance.activities == []


def _listed(reply, dm):
    """The written paper is listed in the literature workspace."""
    assert "35042229" in reply, reply[:400]


def _cached_on_disk(dm, mp):
    """A paper already written to the literature workspace, as an earlier session left it."""
    folder = dm.workspace_path / "literature"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pmid_35042229.json").write_text(
        '{"identifier": "PMID:35042229", "title": "Single-cell atlas of the lung", '
        '"source": "PMC", "cached_at": "2026-12-01T00:00:00"}'
    )


def _summarised(reply, dm):
    assert "PMID:35042229" in reply and "Summary" in reply, reply[:400]


@pytest.mark.contract
class TestResearchAgentContract(ToolContractTestMixin):
    agent_module = "lobster.agents.research.research_agent"
    factory_name = "research_agent"
    tool_contract_skips = {
        name: Skip(
            SkipReason.NETWORK,
            "Executed by its recorded case, including HTML, cut-body and 429 variants",
        )
        for name in (
            "get_dataset_metadata",
            "prepare_dataset_download",
            "process_publication_entry",
            "process_publication_queue",
        )
    }
    prompt_allowed_names = {
        "handoff_ready": "PublicationStatus value accepted by status_filter, not a tool",
    }
    parent_minimum_waiver = (
        "research_agent finds and reads literature and dataset records; IMPORT and "
        "QUALITY work belongs to data_expert, which the supervisor hands off to"
    )

    expected_tools = {
        "search_literature",
        "fast_dataset_search",
        "find_related_entries",
        "get_dataset_metadata",
        "fast_abstract_search",
        "read_full_publication",
        "extract_methods",
        "process_publication_entry",
        "process_publication_queue",
        "write_to_workspace",
        "get_content_from_workspace",
        "validate_dataset_metadata",
        "prepare_dataset_download",
        "search_peptide_databases",
    }

    def tool_cases(self):
        return [
            ToolCase(
                "validate_dataset_metadata",
                {
                    "identifier": "GSE123456",
                    "required_fields": "condition",
                    "add_to_queue": False,
                },
                _validated_dataset,
                _validated_cached,
                model_replies=(
                    json.dumps(
                        {
                            "has_required_fields": True,
                            "missing_fields": [],
                            "available_fields": {"condition": ["Control"]},
                            "sample_count_by_field": {"condition": 12},
                            "total_samples": 12,
                            "field_coverage": {"condition": 100.0},
                            "recommendation": "proceed",
                            "confidence_score": 1.0,
                            "warnings": [],
                        }
                    ),
                ),
            ),
            ToolCase(
                "get_content_from_workspace",
                {"identifier": PAPER},
                _cached_on_disk,
                _summarised,
            ),
            ToolCase(
                "write_to_workspace",
                {"identifier": PAPER, "workspace": "literature"},
                _paper,
                _written,
            ),
        ]

    def recorded_response_cases(self):
        pmc_responses = [
            RecordedResponse(
                r"https://pmc\.ncbi\.nlm\.nih\.gov/api/oai/v1/mh/",
                RECORDED / "pmc_article.xml",
                content_type="text/xml",
            ),
            RecordedResponse(
                r"efetch\.fcgi\?db=pmc&",
                RECORDED / "pmc_article.xml",
                content_type="text/xml",
            ),
        ]
        return [
            RecordedResponseCase(
                "process_publication_entry",
                {"entry_id": QUEUED, "extraction_tasks": "methods"},
                _queued,
                _processed,
                pmc_responses,
            ),
            RecordedResponseCase(
                "process_publication_queue",
                {"extraction_tasks": "methods", "max_entries": 1},
                _queued,
                _processed,
                pmc_responses,
            ),
            RecordedResponseCase(
                "prepare_dataset_download",
                {"accession": "PXD012345"},
                _empty_download_queue,
                _prepared,
                [
                    RecordedResponse(
                        r"/projects/PXD012345/files",
                        RECORDED / "pride_files.json",
                    ),
                    RecordedResponse(
                        r"/projects/PXD012345$",
                        RECORDED / "pride_project.json",
                    ),
                ],
            ),
            RecordedResponseCase(
                "search_peptide_databases",
                {"query": "LL37", "database": "dbaasp", "max_results": 1},
                None,
                _peptide_found,
                [
                    RecordedResponse(
                        r"https://dbaasp\.org/api/v1/peptides",
                        RECORDED / "dbaasp_peptides.json",
                    ),
                ],
            ),
            RecordedResponseCase(
                "read_full_publication",
                {"identifier": "PMC8765432"},
                None,
                _full_publication,
                pmc_responses,
            ),
            RecordedResponseCase(
                "extract_methods",
                {"identifier": "PMC8765432"},
                None,
                _methods_found,
                pmc_responses,
            ),
            RecordedResponseCase(
                "fast_dataset_search",
                {"query": "lung atlas", "data_type": "geo", "max_results": 1},
                None,
                _dataset_found,
                [
                    RecordedResponse(
                        r"esearch\.fcgi",
                        RECORDED / "geo_esearch_one.json",
                    ),
                    RecordedResponse(
                        r"esummary\.fcgi",
                        RECORDED / "geo_esummary_one.json",
                    ),
                ],
            ),
            RecordedResponseCase(
                "find_related_entries",
                {"identifier": PAPER},
                None,
                _no_linked_datasets,
                PUBMED_RESPONSES
                + [
                    RecordedResponse(
                        r"elink\.fcgi",
                        RECORDED / "pubmed_elink_empty.json",
                    ),
                ],
            ),
            RecordedResponseCase(
                "search_literature",
                {"query": "single cell lung atlas", "max_results": 1},
                None,
                _found_one_paper,
                PUBMED_RESPONSES,
            ),
            RecordedResponseCase(
                "fast_abstract_search",
                {"identifier": PAPER},
                None,
                _found_one_paper,
                PUBMED_RESPONSES,
            ),
            RecordedResponseCase(
                "get_dataset_metadata",
                {"identifier": PAPER},
                None,
                _found_one_paper,
                PUBMED_RESPONSES,
            ),
        ]

    def chain_cases(self):
        return [
            ChainCase(
                "write then read back",
                _paper,
                [
                    ChainStep(
                        "write_to_workspace",
                        {"identifier": PAPER, "workspace": "literature"},
                    ),
                    ChainStep(
                        "get_content_from_workspace",
                        {},
                        assert_success=lambda reply, dm: _listed(reply, dm),
                    ),
                ],
            )
        ]
