"""The client reads the typed-questions setting once, when it starts.

A graph rebuild in the same session (a model or provider switch, a Cloud or host
run's bind) keeps the tool list it started with: a setting changed meanwhile
would change the supervisor's tools and system prompt mid-session.
"""

import pytest


@pytest.fixture
def builds(monkeypatch):
    from lobster.core import client as client_module

    seen = []

    def build(**options):
        seen.append(options)
        return object(), {}

    monkeypatch.setattr(client_module, "create_bioinformatics_graph", build)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-key")
    return seen


def test_the_setting_is_read_once_per_client(builds, monkeypatch, tmp_path):
    from lobster.core.client import AgentClient

    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "0")
    client = AgentClient(workspace_path=tmp_path, provider_override="bedrock")
    assert builds[-1]["typed_questions"] is False
    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "1")
    assert client.switch_provider("anthropic")["success"]
    assert builds[-1]["typed_questions"] is False


def test_a_caller_can_keep_typed_questions(builds, monkeypatch, tmp_path):
    from lobster.core.client import AgentClient

    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "0")
    AgentClient(
        workspace_path=tmp_path, provider_override="bedrock", typed_questions=True
    )
    assert builds[-1]["typed_questions"] is True


def test_mcp_runs_keep_typed_questions(monkeypatch, tmp_path):
    from lobster.cli_internal import mcp_stdio
    from lobster.cli_internal.commands.heavy import session_infra

    seen = {}
    monkeypatch.setattr(
        session_infra,
        "init_client_or_raise_startup_diagnostic",
        lambda **kwargs: seen.update(kwargs) or object(),
    )
    mcp_stdio._build_client(tmp_path, None, None)
    assert seen["typed_questions"] is True and seen["interactive"] is True


def test_the_startup_path_hands_the_choice_to_the_client(monkeypatch, tmp_path):
    from lobster.cli_internal.commands.heavy import session_infra

    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(session_infra, "_create_local_agent_client", create)
    monkeypatch.setattr(
        session_infra,
        "validate_startup_or_raise_startup_diagnostic",
        lambda **kwargs: tmp_path,
    )
    with pytest.raises(RuntimeError, match="stop here"):
        session_infra.init_client_or_raise_startup_diagnostic(
            workspace=tmp_path, typed_questions=True
        )
    assert seen["typed_questions"] is True
