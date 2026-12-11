"""A failed PubMed metadata fetch must not become a publication record."""

from unittest.mock import Mock

import pytest

from lobster.tools.providers.pubmed_provider import PubMedProvider


def test_failed_metadata_fetch_raises_instead_of_inventing_a_title():
    provider = PubMedProvider.__new__(PubMedProvider)
    provider._load_with_params = Mock(side_effect=ConnectionError("PubMed down"))

    with pytest.raises(ConnectionError, match="PubMed down"):
        provider.extract_publication_metadata("PMID:35042229")
