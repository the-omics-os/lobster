"""Peptide API failures are not empty search results."""

from unittest.mock import MagicMock

import pytest

from lobster.tools.providers.dbaasp_provider import DBAASPProvider, DBAASPProviderConfig
from lobster.tools.providers.iedb_provider import IEDBProvider, IEDBProviderConfig
from lobster.tools.providers.peptipedia_provider import (
    PeptipediaProvider,
    PeptipediaProviderConfig,
)


@pytest.mark.parametrize(
    "provider_class,config_class",
    [
        (DBAASPProvider, DBAASPProviderConfig),
        (IEDBProvider, IEDBProviderConfig),
        (PeptipediaProvider, PeptipediaProviderConfig),
    ],
)
def test_non_json_response_raises_instead_of_claiming_no_peptides(
    monkeypatch, provider_class, config_class
):
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"<html>Server error</html>"
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: response)
    provider = provider_class(config=config_class(max_retry=1))

    with pytest.raises(RuntimeError, match="request failed"):
        provider.search_sequences("LL37")
