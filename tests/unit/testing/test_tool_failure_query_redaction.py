"""Unexpected HTTP failures must not expose query credentials in tool replies."""

import pytest

from lobster.core.tool_contract.errors import (
    MAX_EXCEPTION_CHARS,
    ToolFailure,
    mask_query_credentials,
    render_tool_error,
)


class HTTPError(Exception):
    """A requests-style exception without an HTTP dependency or network call."""


@pytest.mark.parametrize(
    "parameter",
    [
        "api_key",
        "apikey",
        "token",
        "key",
        "password",
        "API_KEY",
        "ToKeN",
        "api-key",
        "access_token",
        "access-token",
        "secret",
        "client_secret",
        "client-secret",
        "auth",
        "authorization",
        "sig",
        "signature",
        "x-amz-signature",
        "x_amz_signature",
        "X-Amz-Signature",
        "x-amz-security-token",
        "x_amz_security_token",
        "x-amz_security-token",
        "x-amz-credential",
        "x_amz_credential",
        "ClIeNt-SeCrEt",
        "refresh_token",
        "id_token",
        "authToken",
        "x-api-key",
    ],
)
@pytest.mark.parametrize("separator", ["?", "&", "%26"])
def test_query_credentials_are_masked_in_both_error_rendering_paths(
    parameter, separator
):
    assert mask_query_credentials(f"{separator}{parameter}=SECRET&db=gds") == (
        f"{separator}{parameter}=***&db=gds"
    )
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


@pytest.mark.parametrize(
    "parameter", ["api_key", "api-key", "access-token", "X-Amz-Signature"]
)
def test_query_credentials_are_masked_before_exception_truncation(parameter):
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&{parameter}="
    prefix = "x" * (MAX_EXCEPTION_CHARS - len(url) - 20) + url
    error = HTTPError(prefix + "SECRET" * 20 + " tail")
    failure = ToolFailure.from_exception(error, what="search did not finish")
    assert failure.why == "HTTPError: " + prefix + "*** tail"
    for text in (failure.text, render_tool_error(failure), render_tool_error(error)):
        assert "SECRET" not in text
        assert f"{parameter}=*** tail" in text
        assert "db=gds" in text


@pytest.mark.parametrize("separator", ["-", "_"])
def test_presigned_s3_query_credentials_are_masked_together(separator):
    parameters = [
        f"X{separator}Amz{separator}{name.replace('-', separator)}"
        for name in ("Signature", "Credential", "Security-Token")
    ]
    query = "&".join(f"{name}=SECRET%2Fscope" for name in parameters)
    error = HTTPError(
        "403 Client Error for url: https://example.s3.amazonaws.com/a?"
        f"X-Amz-Expires=60&{query}&partNumber=1"
    )
    assert mask_query_credentials(str(error)) == str(error).replace(
        "SECRET%2Fscope", "***"
    )
    failure = ToolFailure.from_exception(error, what="download did not finish")
    for text in (failure.text, render_tool_error(failure), render_tool_error(error)):
        assert "SECRET" not in text
        assert "%2Fscope" not in text
        assert all(f"{name}=***" in text for name in parameters)
        assert "X-Amz-Expires=60" in text
        assert "partNumber=1" in text


@pytest.mark.parametrize(
    "text",
    [
        "?db=gds%26refresh_token=SECRET%26retmode=json",
        "?token=SECRET%26db=gds%26retmode=json",
        "?db=gds%26id_token=SECRET&retmode=json",
    ],
)
def test_encoded_query_separators_preserve_nonsecret_values(text):
    assert mask_query_credentials(text) == text.replace("SECRET", "***")
    error = HTTPError(text)
    failure = ToolFailure.from_exception(error, what="search did not finish")
    for rendered in (
        failure.text,
        render_tool_error(failure),
        render_tool_error(error),
    ):
        assert "SECRET" not in rendered
        assert "db=gds" in rendered
        assert "retmode=json" in rendered


@pytest.mark.parametrize("name", ["monkey", "keyword", "AWSAccessKeyId"])
@pytest.mark.parametrize("separator", ["?", "&", "%26"])
def test_nonsecret_key_suffixes_are_not_masked(name, separator):
    text = f"{separator}{name}=VISIBLE&db=gds&retmode=json"
    assert mask_query_credentials(text) == text
    error = HTTPError(text)
    failure = ToolFailure.from_exception(error, what="search did not finish")
    for rendered in (
        failure.text,
        render_tool_error(failure),
        render_tool_error(error),
    ):
        assert f"{name}=VISIBLE" in rendered
        assert "db=gds" in rendered
        assert "retmode=json" in rendered


def test_query_masker_preserves_nonquery_text_and_message_layout():
    text = "token=visible; ?token_count=3&db=gds\nnext?client-secret=SECRET\n"
    assert mask_query_credentials(text) == (
        "token=visible; ?token_count=3&db=gds\nnext?client-secret=***\n"
    )
