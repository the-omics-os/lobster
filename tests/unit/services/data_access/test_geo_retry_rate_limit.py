"""429 handling in the GEO retry helper.

A requests.Response is falsy for every 4xx and 5xx status, so the rate-limit
branch must test the response with ``is not None``, not truthiness.
"""

from unittest.mock import patch

import requests

from lobster.services.data_access.geo.helpers import RetryOutcome, _retry_with_backoff


def _http_error(status_code: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.exceptions.HTTPError(f"{status_code} error", response=response)


def test_429_uses_rate_limit_backoff():
    calls = []

    def operation():
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(429)
        return "ok"

    with patch("lobster.services.data_access.geo.helpers.time.sleep") as sleep:
        result = _retry_with_backoff(operation, "GEO fetch", base_delay=1.0)

    assert result.outcome == RetryOutcome.SUCCESS
    assert result.value == "ok"
    sleep.assert_called_once_with(10.0)


def test_non_429_http_error_uses_exponential_backoff():
    def operation():
        raise _http_error(503)

    with patch("lobster.services.data_access.geo.helpers.time.sleep") as sleep:
        result = _retry_with_backoff(operation, "GEO fetch", max_retries=2)

    assert result.outcome == RetryOutcome.EXHAUSTED
    # One jittered exponential delay (0.5-1.5x base), never the 10x rate-limit wait.
    sleep.assert_called_once()
    assert sleep.call_args.args[0] < 10.0
