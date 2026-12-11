"""Unexpected HTTP failures must not expose query credentials in tool replies."""

import pytest

from lobster.core.tool_contract.errors import (
    MAX_EXCEPTION_CHARS,
    ToolFailure,
    render_tool_error,
)


class HTTPError(Exception):
    """A requests-style exception without an HTTP dependency or network call."""


@pytest.mark.parametrize(
    "parameter", ["api_key", "apikey", "token", "key", "password", "API_KEY", "ToKeN"]
)
@pytest.mark.parametrize("separator", ["?", "&"])
def test_query_credentials_are_masked_in_both_error_rendering_paths(
    parameter, separator
):
    query = "?db=gds" if separator == "&" else ""
    error = HTTPError(
        "403 Client Error: Forbidden for url: "
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi{query}"
        f"{separator}{parameter}=SECRET&db=gds&retmode=json\nignored second line"
    )
    failure = ToolFailure.from_exception(error, what="search did not finish")
    for text in (failure.text, render_tool_error(failure), render_tool_error(error)):
        assert "SECRET" not in text
        assert f"{parameter}=***" in text
        assert "db=gds" in text
        assert "retmode=json" in text
        assert "ignored second line" not in text
        assert "Why: HTTPError: 403 Client Error:" in text
    assert failure.what == "search did not finish"


def test_query_credentials_are_masked_before_exception_truncation():
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&api_key="
    prefix = "x" * (MAX_EXCEPTION_CHARS - len(url) - 20) + url
    error = HTTPError(prefix + "SECRET" * 20 + " tail")
    failure = ToolFailure.from_exception(error, what="search did not finish")
    assert failure.why == "HTTPError: " + prefix + "*** tail"
    for text in (failure.text, render_tool_error(failure), render_tool_error(error)):
        assert "SECRET" not in text
        assert "api_key=*** tail" in text
        assert "db=gds" in text
