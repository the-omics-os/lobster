"""HTTP error handling in BioRxivMedRxivProvider._make_api_request.

A requests.Response is falsy for every 4xx and 5xx status, so the status code
must be read with an ``is not None`` check, not a truthiness check.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from lobster.tools.providers.biorxiv_medrxiv_provider import (
    BioRxivAPIError,
    BioRxivMedRxivProvider,
    BioRxivNotFoundError,
)


def _response(status_code: int) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://api.biorxiv.org/details/biorxiv/10.1101/x"
    return response


@pytest.fixture
def provider():
    provider = BioRxivMedRxivProvider()
    provider.session = MagicMock()
    with patch("lobster.tools.providers.biorxiv_medrxiv_provider.time.sleep"):
        yield provider


def test_404_raises_not_found_without_retry(provider):
    provider.session.get.return_value = _response(404)

    with pytest.raises(BioRxivNotFoundError):
        provider._make_api_request("https://api.biorxiv.org/x", "details")

    assert provider.session.get.call_count == 1


def test_400_raises_bad_request_without_retry(provider):
    provider.session.get.return_value = _response(400)

    with pytest.raises(BioRxivAPIError, match="Bad request"):
        provider._make_api_request("https://api.biorxiv.org/x", "details")

    assert provider.session.get.call_count == 1


def test_429_uses_rate_limit_backoff(provider):
    ok = _response(200)
    ok._content = b"{}"
    provider.session.get.side_effect = [_response(429), ok]

    with patch.object(provider, "_handle_rate_limit_error") as rate_limit:
        assert provider._make_api_request("https://api.biorxiv.org/x") == b"{}"

    rate_limit.assert_called_once()


def test_503_uses_server_error_backoff(provider):
    ok = _response(200)
    ok._content = b"{}"
    provider.session.get.side_effect = [_response(503), ok]

    with patch.object(provider, "_handle_server_error") as server_error:
        assert provider._make_api_request("https://api.biorxiv.org/x") == b"{}"

    server_error.assert_called_once()
    assert server_error.call_args.args[0] == 503
