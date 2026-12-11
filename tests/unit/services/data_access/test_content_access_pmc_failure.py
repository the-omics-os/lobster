"""A failed PMC fetch is not proof that a publication is paywalled."""

from unittest.mock import Mock

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.data_access.content_access_service import ContentAccessService
from lobster.tools.providers.pmc_provider import (
    PMCAPIError,
    PMCNotAvailableError,
    PMCProvider,
)


@pytest.fixture
def content_service(tmp_path, monkeypatch):
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: None)
    service = ContentAccessService(DataManagerV2(workspace_path=tmp_path))
    inaccessible = Mock()
    inaccessible.is_accessible.return_value = False
    resolver = Mock()
    resolver.resolve.return_value = inaccessible
    monkeypatch.setattr(service, "_get_publication_resolver", lambda: resolver)
    monkeypatch.setattr(service, "_try_preprint_provider", lambda *a, **k: None)
    return service


@pytest.mark.parametrize(
    "reason", ["HTTP Error 429: Too Many Requests", "HTML error page", "Malformed XML"]
)
def test_failed_pmc_fetch_is_not_relabelled_as_paywall(
    content_service, monkeypatch, reason
):
    def broken(self, source, known_pmc_id=None):
        raise PMCAPIError(reason)

    monkeypatch.setattr(PMCProvider, "extract_full_text", broken)

    result = content_service.get_full_content("PMC8765432", known_pmc_id="PMC8765432")

    assert reason in result["error"]
    assert "paywalled" not in result["error"].lower()
    assert content_service.data_manager.provenance.activities == []


def test_pmc_failure_does_not_block_a_successful_fallback(content_service, monkeypatch):
    def broken(self, source, known_pmc_id=None):
        raise PMCAPIError("HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(PMCProvider, "extract_full_text", broken)
    fallback = {"full_text": "Accessible full text from an existing fallback provider"}
    monkeypatch.setattr(
        content_service, "_try_preprint_provider", lambda *a, **k: fallback
    )

    assert content_service.get_full_content("PMID:35042229") == fallback


def test_genuine_pmc_unavailability_keeps_the_paywall_outcome(
    content_service, monkeypatch
):
    def unavailable(self, source, known_pmc_id=None):
        raise PMCNotAvailableError("No open-access PMC version")

    monkeypatch.setattr(PMCProvider, "extract_full_text", unavailable)

    result = content_service.get_full_content("PMID:35042229")

    assert result["error"] == "Paper is paywalled: PMID:35042229"
