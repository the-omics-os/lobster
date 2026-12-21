"""
Unit tests for source routing in ContentAccessService.search_literature.

Provider searches are stubbed, so no network is used. The service itself is
built with its real provider registry, so routing runs against the actual
registered PubMed and bioRxiv/medRxiv providers.
"""

from unittest.mock import patch

import pytest

from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.services.data_access.content_access_service import ContentAccessService
from lobster.tools.providers.biorxiv_medrxiv_provider import BioRxivMedRxivProvider
from lobster.tools.providers.pubmed_provider import PubMedProvider

PUBMED_TEXT = "PubMed stub results\nPMID: 111 - A PubMed paper"
PREPRINT_TEXT = "Preprint stub results\nDOI: 10.1101/2024.01.01.000001"


@pytest.fixture
def service(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return ContentAccessService(data_manager=DataManagerV2(workspace_path=workspace))


@pytest.fixture
def pubmed_search():
    with patch.object(
        PubMedProvider, "search_publications", return_value=PUBMED_TEXT
    ) as mock:
        yield mock


@pytest.fixture
def preprint_search():
    with patch.object(
        BioRxivMedRxivProvider, "search_publications", return_value=PREPRINT_TEXT
    ) as mock:
        yield mock


def _server(mock_search) -> str:
    filters = mock_search.call_args.kwargs.get("filters") or {}
    return filters.get("server")


def _assert_ir(ir, sources):
    assert isinstance(ir, AnalysisStep)
    assert ir.parameters["sources"] == sources


@pytest.mark.parametrize("server", ["biorxiv", "medrxiv"])
def test_preprint_source_reaches_provider_with_server(
    service, pubmed_search, preprint_search, server
):
    result, stats, ir = service.search_literature("CRISPR", sources=[server])

    preprint_search.assert_called_once()
    assert _server(preprint_search) == server
    pubmed_search.assert_not_called()
    assert PREPRINT_TEXT in result
    assert stats["provider_used"] == "BioRxivMedRxivProvider"
    assert "error" not in stats
    _assert_ir(ir, [server])


def test_preprint_server_keeps_caller_filters(service, pubmed_search, preprint_search):
    service.search_literature(
        "CRISPR", sources=["medrxiv"], filters={"category": "genomics"}
    )

    filters = preprint_search.call_args.kwargs["filters"]
    assert filters == {"category": "genomics", "server": "medrxiv"}


def test_pubmed_and_biorxiv_both_searched_and_labelled(
    service, pubmed_search, preprint_search
):
    result, stats, ir = service.search_literature(
        "CRISPR", sources=["pubmed", "biorxiv"]
    )

    pubmed_search.assert_called_once()
    preprint_search.assert_called_once()
    assert _server(preprint_search) == "biorxiv"
    assert "## PubMed" in result
    assert "## bioRxiv" in result
    # Each block sits under its own label, in the requested order.
    assert (
        result.index("## PubMed")
        < result.index(PUBMED_TEXT)
        < result.index("## bioRxiv")
        < result.index(PREPRINT_TEXT)
    )
    assert stats["providers_used"] == ["PubMedProvider", "BioRxivMedRxivProvider"]
    assert stats["results_count"] == 1
    _assert_ir(ir, ["pubmed", "biorxiv"])


def test_unknown_source_names_valid_sources(service, pubmed_search, preprint_search):
    result, stats, ir = service.search_literature("CRISPR", sources=["arxiv"])

    pubmed_search.assert_not_called()
    preprint_search.assert_not_called()
    assert "arxiv" in result
    for valid in ("pubmed", "biorxiv", "medrxiv"):
        assert valid in result
    assert stats["error"] == result
    _assert_ir(ir, ["arxiv"])


def test_default_uses_pubmed_only_with_unchanged_output(
    service, pubmed_search, preprint_search
):
    result, stats, ir = service.search_literature("CRISPR")

    pubmed_search.assert_called_once()
    preprint_search.assert_not_called()
    assert result == PUBMED_TEXT
    assert stats["provider_used"] == "PubMedProvider"
    assert stats["results_count"] == 1
    _assert_ir(ir, None)


def test_failing_source_keeps_other_results_and_names_failure(
    service, pubmed_search, preprint_search
):
    preprint_search.side_effect = RuntimeError("bioRxiv API timed out")

    result, stats, ir = service.search_literature(
        "CRISPR", sources=["pubmed", "biorxiv"]
    )

    assert PUBMED_TEXT in result
    assert "## bioRxiv" in result
    assert "bioRxiv API timed out" in result
    assert stats["failed_sources"] == ["biorxiv"]
    _assert_ir(ir, ["pubmed", "biorxiv"])


def test_error_string_from_source_is_reported_as_failure(
    service, pubmed_search, preprint_search
):
    pubmed_search.return_value = "PubMed search error: HTTP 429"

    result, stats, ir = service.search_literature(
        "CRISPR", sources=["pubmed", "medrxiv"]
    )

    assert PREPRINT_TEXT in result
    assert "PubMed search error: HTTP 429" in result
    assert stats["failed_sources"] == ["pubmed"]
    _assert_ir(ir, ["pubmed", "medrxiv"])


def test_each_source_has_one_level_2_heading(service, pubmed_search, preprint_search):
    result, stats, ir = service.search_literature(
        "CRISPR", sources=["pubmed", "biorxiv"]
    )

    headings = [line for line in result.splitlines() if line.startswith("## ")]
    assert headings == ["## PubMed", "## bioRxiv"]
