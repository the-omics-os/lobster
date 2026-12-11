"""search_literature: a search that returns nothing is a failure, not a result."""

import sys
from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


@pytest.fixture
def tools(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def unreachable(self, query, max_results=5, sources=None, filters=None):
        stats = {
            "provider_used": "PubMed",
            "failed_sources": ["PubMed"],
            "results_count": 0,
        }
        return "PubMed search error: NCBI down", stats, None

    monkeypatch.setattr(module.ContentAccessService, "search_literature", unreachable)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        yield bound | {"_dm": dm}


def test_an_unreachable_source_is_a_failure_with_its_reason(tools):
    text, status = call(tools["search_literature"], query="lung atlas")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed", text
    assert "NCBI down" in parsed.why
    assert tools["_dm"].provenance.activities == []


def test_a_dataset_search_that_fails_is_a_failure(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def broken(self, query, dataset_type, max_results, filters=None):
        return (
            "Dataset search error: GEO down",
            {"error": "GEO down"},
            None,
        )

    monkeypatch.setattr(module.ContentAccessService, "discover_datasets", broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound["fast_dataset_search"], query="lung", data_type="geo")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "GEO down" in parsed.why
    assert dm.provenance.activities == []


def test_a_failed_linked_dataset_lookup_is_a_failure(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def broken(self, identifier, dataset_types=None, include_related=True):
        raise ConnectionError("PubMed down")

    monkeypatch.setattr(module.ContentAccessService, "find_linked_datasets", broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound["find_related_entries"], identifier="PMID:35042229")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "PubMed down" in parsed.why
    assert dm.provenance.activities == []


def test_a_peptide_search_with_no_answer_is_a_failure(tmp_path, monkeypatch):
    from lobster.tools.providers.dbaasp_provider import DBAASPProvider

    def broken(self, query, max_results=20):
        raise ConnectionError("DBAASP down")

    monkeypatch.setattr(DBAASPProvider, "search_sequences", broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(
            bound["search_peptide_databases"], query="LL37", database="dbaasp"
        )
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "DBAASP down" in parsed.why
    assert dm.provenance.activities == []


def test_an_unknown_peptide_database_is_refused_with_the_valid_ones(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(
            bound["search_peptide_databases"], query="BRCA1", database="pride"
        )
    assert status == "error", text
    assert text.startswith(
        "Tool error (refused): search_peptide_databases cannot search"
    )
    assert "dbaasp, iedb, peptipedia, all" in text


def test_an_accession_no_repository_knows_is_refused_with_the_known_ones(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound["prepare_dataset_download"], accession="GSE1")
    assert status == "error", text
    assert text.startswith(
        "Tool error (refused): prepare_dataset_download cannot detect"
    )
    assert "geo" in text and "pride" in text
    assert dm.provenance.activities == []


def test_a_paywalled_paper_is_a_failure_with_the_reason(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def paywalled(self, source, **kwargs):
        return {
            "error": f"Paper is paywalled: {source}",
            "suggestions": "Try institutional access or preprint servers",
        }

    monkeypatch.setattr(module.ContentAccessService, "get_full_content", paywalled)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound["extract_methods"], identifier="PMID:35042229")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "paywalled" in parsed.why and "institutional access" in parsed.why


@pytest.mark.parametrize("tool_name", ["fast_abstract_search", "get_dataset_metadata"])
def test_failed_pubmed_metadata_is_not_a_successful_publication(
    tmp_path, monkeypatch, tool_name
):
    from lobster.tools.providers.pubmed_provider import PubMedProvider

    def broken(self, query, top_k_results):
        raise ConnectionError("PubMed down")

    monkeypatch.setattr(PubMedProvider, "_load_with_params", broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound[tool_name], identifier="PMID:35042229")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "PubMed down" in parsed.why
    assert dm.provenance.activities == []


def test_a_publication_with_no_text_is_a_failure(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def empty(self, source, **kwargs):
        return {"content": "", "methods_text": "", "tier_used": "unknown"}

    monkeypatch.setattr(module.ContentAccessService, "get_full_content", empty)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as bound:
        text, status = call(bound["read_full_publication"], identifier="PMID:35042229")
    assert status == "error", text
    parsed = parse_tool_error(text)
    assert parsed is not None and parsed.kind == "failed"
    assert "no text came back" in parsed.why
