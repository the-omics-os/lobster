"""LOBSTER_BEDROCK_CREDENTIALS=default-chain lets Bedrock use boto3's default chain.

A Cloud worker with a task role has no static key. The flag is opt-in. With it on,
a static key is refused (a leftover key must never keep working), no credentials
from the chain is refused, and no message or log line holds a key value.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import NoCredentialsError

from lobster.config.providers import bedrock_provider as bp
from lobster.config.providers.bedrock_provider import BedrockProvider

FLAG = "LOBSTER_BEDROCK_CREDENTIALS"
ACCESS = "AWS_BEDROCK_ACCESS_KEY"
SECRET = "AWS_BEDROCK_SECRET_ACCESS_KEY"  # nosec B105 # test value, not a credential
BEARER = "AWS_BEARER_TOKEN_BEDROCK"
MODEL = "global.anthropic.claude-sonnet-5-5"
ACCESS_VALUE = "sentinel-access-value-0042"
SECRET_VALUE = "sentinel/secret+value/0099xyz"  # nosec B105 # test value, not a credential

# Today's messages, pinned: with the flag off they must not change.
NOT_CONFIGURED = (
    "AWS Bedrock credentials not configured. "
    "Set AWS_BEDROCK_ACCESS_KEY and AWS_BEDROCK_SECRET_ACCESS_KEY."
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (FLAG, ACCESS, SECRET, BEARER, "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def builder():
    with patch(
        "lobster.config.providers.bedrock_builder.build_bedrock_converse"
    ) as build:
        build.return_value = MagicMock(name="llm")
        yield build


def _chain(credentials=None, error=None):
    """Patch boto3.Session so get_credentials returns *credentials* or raises."""
    session = MagicMock()
    if error is not None:
        session.get_credentials.side_effect = error
    else:
        session.get_credentials.return_value = credentials
    return patch("boto3.Session", return_value=session)


def _assert_no_secret(text: str) -> None:
    for value in (ACCESS_VALUE, SECRET_VALUE):
        assert value not in text
        assert str(len(value)) not in text


def _assert_no_secret_logged(caplog) -> None:
    for record in caplog.records:
        _assert_no_secret(record.getMessage())


# (a) flag off: unchanged


def test_flag_off_both_keys_go_to_builder(monkeypatch, builder):
    monkeypatch.setenv(ACCESS, ACCESS_VALUE)
    monkeypatch.setenv(SECRET, SECRET_VALUE)
    BedrockProvider().create_chat_model(MODEL)
    kwargs = builder.call_args.kwargs
    assert kwargs["aws_access_key_id"] == ACCESS_VALUE
    assert kwargs["aws_secret_access_key"] == SECRET_VALUE
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["config"].read_timeout == 600


@pytest.mark.parametrize("env", [{}, {ACCESS: ACCESS_VALUE}, {SECRET: SECRET_VALUE}])
def test_flag_off_missing_key_keeps_todays_message(monkeypatch, builder, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as exc:
        BedrockProvider().create_chat_model(MODEL)
    assert str(exc.value) == NOT_CONFIGURED
    assert type(exc.value) is ValueError
    builder.assert_not_called()


def test_flag_off_second_check_keeps_todays_message(builder):
    with patch.object(BedrockProvider, "is_configured", return_value=True):
        with pytest.raises(ValueError) as exc:
            BedrockProvider().create_chat_model(MODEL)
    assert str(exc.value) == (
        "AWS credentials required but not found. "
        "Set AWS_BEDROCK_ACCESS_KEY and AWS_BEDROCK_SECRET_ACCESS_KEY."
    )
    assert type(exc.value) is ValueError


def test_flag_off_does_not_touch_the_chain(monkeypatch, builder):
    with _chain(credentials=object()) as session:
        assert BedrockProvider().is_configured() is False
        with pytest.raises(ValueError):
            BedrockProvider().create_chat_model(MODEL)
    session.assert_not_called()


# (b) flag on + a static key: refused, no value or length in message or logs


@pytest.mark.parametrize(
    "env,named",
    [
        ({ACCESS: ACCESS_VALUE}, [ACCESS]),
        ({SECRET: SECRET_VALUE}, [SECRET]),
        ({ACCESS: ACCESS_VALUE, SECRET: SECRET_VALUE}, [ACCESS, SECRET]),
        ({BEARER: SECRET_VALUE}, [BEARER]),
    ],
)
def test_flag_on_with_static_key_is_refused(monkeypatch, builder, caplog, env, named):
    caplog.set_level(logging.DEBUG, logger="lobster")
    monkeypatch.setenv(FLAG, "default-chain")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with _chain(credentials=object()):
        with pytest.raises(bp.BedrockCredentialsError) as exc:
            BedrockProvider().create_chat_model(MODEL)
    message = str(exc.value)
    for name in named:
        assert name in message
    assert FLAG in message
    _assert_no_secret(message)
    _assert_no_secret_logged(caplog)
    builder.assert_not_called()


def test_refusal_is_a_value_error():
    assert issubclass(bp.BedrockCredentialsError, ValueError)


# (c) flag on + caller kwarg key


@pytest.mark.parametrize("kwarg", ["aws_access_key_id", "aws_secret_access_key"])
def test_flag_on_with_kwarg_key_is_refused(monkeypatch, builder, caplog, kwarg):
    caplog.set_level(logging.DEBUG, logger="lobster")
    monkeypatch.setenv(FLAG, "default-chain")
    with _chain(credentials=object()):
        with pytest.raises(bp.BedrockCredentialsError) as exc:
            BedrockProvider().create_chat_model(MODEL, **{kwarg: ACCESS_VALUE})
    assert kwarg in str(exc.value)
    _assert_no_secret(str(exc.value))
    _assert_no_secret_logged(caplog)
    builder.assert_not_called()


# (d) flag on, chain has credentials: builder gets no keys, same region


@pytest.mark.parametrize(
    "kwargs,aws_region,expected",
    [
        ({"region_name": "eu-west-1"}, "us-west-2", "eu-west-1"),
        ({}, "us-west-2", "us-west-2"),
        ({}, None, "us-east-1"),
    ],
)
def test_flag_on_chain_ok_builds_without_keys(
    monkeypatch, builder, caplog, kwargs, aws_region, expected
):
    caplog.set_level(logging.DEBUG, logger="lobster")
    monkeypatch.setenv(FLAG, "default-chain")
    if aws_region:
        monkeypatch.setenv("AWS_REGION", aws_region)
    with _chain(credentials=object()) as session:
        llm = BedrockProvider().create_chat_model(MODEL, **kwargs)
    assert llm is builder.return_value
    session.assert_called_with(region_name=expected)
    call = builder.call_args.kwargs
    assert call.get("aws_access_key_id") is None
    assert call.get("aws_secret_access_key") is None
    assert call["region_name"] == expected
    assert call["config"].read_timeout == 600
    assert call["config"].connect_timeout == 10
    assert call["config"].retries == {"max_attempts": 3}
    assert "default credential chain" in caplog.text


# (e) flag on, chain has nothing: refused


@pytest.mark.parametrize(
    "chain", [{"credentials": None}, {"error": NoCredentialsError()}]
)
def test_flag_on_no_chain_credentials_is_refused(monkeypatch, builder, chain):
    monkeypatch.setenv(FLAG, "default-chain")
    with _chain(**chain):
        with pytest.raises(bp.BedrockCredentialsError) as exc:
            BedrockProvider().create_chat_model(MODEL)
    message = str(exc.value)
    assert FLAG in message
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    for source in ("env", "iam-role", "container-role", "shared-credentials", "sso"):
        assert source not in message
    builder.assert_not_called()


# (f) unknown flag value


def test_unknown_flag_value_is_refused(monkeypatch, builder):
    monkeypatch.setenv(FLAG, "instance-profile-xyz")
    with _chain(credentials=object()):
        with pytest.raises(bp.BedrockCredentialsError) as exc:
            BedrockProvider().create_chat_model(MODEL)
        assert BedrockProvider().is_configured() is False
    message = str(exc.value)
    assert FLAG in message
    assert "default-chain" in message
    assert "instance-profile-xyz" not in message
    builder.assert_not_called()


# (g) is_configured


def test_is_configured_flag_off_unchanged(monkeypatch):
    provider = BedrockProvider()
    assert provider.is_configured() is False
    monkeypatch.setenv(ACCESS, ACCESS_VALUE)
    assert provider.is_configured() is False
    monkeypatch.setenv(SECRET, SECRET_VALUE)
    assert provider.is_configured() is True
    assert provider.is_available() is True


def test_is_configured_flag_on_with_key_is_false(monkeypatch):
    monkeypatch.setenv(FLAG, "default-chain")
    monkeypatch.setenv(ACCESS, ACCESS_VALUE)
    monkeypatch.setenv(SECRET, SECRET_VALUE)
    with _chain(credentials=object()):
        assert BedrockProvider().is_configured() is False


def test_is_configured_flag_on_chain_ok(monkeypatch):
    monkeypatch.setenv(FLAG, "default-chain")
    with _chain(credentials=object()) as session:
        assert BedrockProvider().is_configured() is True
        assert BedrockProvider().is_available() is True
    session.assert_called_with(region_name="us-east-1")


@pytest.mark.parametrize(
    "chain", [{"credentials": None}, {"error": NoCredentialsError()}]
)
def test_is_configured_flag_on_chain_empty(monkeypatch, chain):
    monkeypatch.setenv(FLAG, "default-chain")
    with _chain(**chain):
        assert BedrockProvider().is_configured() is False
        assert BedrockProvider().is_available() is False


def test_empty_string_key_counts_as_absent(monkeypatch, builder):
    monkeypatch.setenv(FLAG, "default-chain")
    monkeypatch.setenv(ACCESS, "")
    monkeypatch.setenv(SECRET, "")
    with _chain(credentials=object()):
        assert BedrockProvider().is_configured() is True
        BedrockProvider().create_chat_model(MODEL)
    assert builder.call_args.kwargs.get("aws_access_key_id") is None


def test_registry_lists_bedrock_on_a_keyless_worker(monkeypatch):
    from lobster.config.llm_factory import LLMFactory

    monkeypatch.setenv(FLAG, "default-chain")
    with _chain(credentials=object()):
        assert "bedrock" in LLMFactory.get_available_providers()
        assert LLMFactory.is_provider_available("bedrock")


# (h) whitespace around the value


@pytest.mark.parametrize("value", ["  default-chain  ", "\tdefault-chain\n"])
def test_flag_value_is_stripped(monkeypatch, builder, value):
    monkeypatch.setenv(FLAG, value)
    with _chain(credentials=object()):
        assert BedrockProvider().is_configured() is True
        BedrockProvider().create_chat_model(MODEL)
    assert builder.call_args.kwargs.get("aws_access_key_id") is None


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_flag_is_off(monkeypatch, builder, value):
    monkeypatch.setenv(FLAG, value)
    with pytest.raises(ValueError) as exc:
        BedrockProvider().create_chat_model(MODEL)
    assert str(exc.value) == NOT_CONFIGURED
