"""The one agent-config load used by AgentClient construction and provider switch."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from lobster.config.workspace_agent_config import WorkspaceAgentConfig
from lobster.core.client import AgentClient

pytestmark = pytest.mark.unit


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def graph(monkeypatch):
    created = Mock(return_value=(Mock(), Mock()))
    monkeypatch.setattr("lobster.core.client.create_bioinformatics_graph", created)
    return created


def test_missing_agent_config_uses_defaults(workspace, graph):
    """No config file means the default agent set, not an error."""
    client = AgentClient(workspace_path=workspace)

    config = client._load_agent_config()

    assert config is not None
    assert config.enabled_agents == []
    assert graph.call_args.kwargs["config"].enabled_agents == []


def test_invalid_agent_config_uses_defaults(workspace, graph):
    """A malformed config file means the default agent set, not a crash."""
    (workspace / "config.toml").write_text(
        "[agent_settings.research_agent]\ntemperature = 'hot'\n"
    )

    client = AgentClient(workspace_path=workspace)

    config = client._load_agent_config()

    assert config is not None
    assert config.enabled_agents == []
    assert graph.call_args.kwargs["config"] is not None


def test_valid_agent_config_reaches_the_graph(workspace, graph):
    """A valid config is loaded and its filter reaches graph creation."""
    WorkspaceAgentConfig(enabled_agents=["research_agent"]).save(Path(workspace))

    client = AgentClient(workspace_path=workspace)

    config = graph.call_args.kwargs["config"]
    assert config is not None
    assert config.enabled_agents == ["research_agent"]
    assert client._load_agent_config().enabled_agents == ["research_agent"]


def test_unreadable_agent_config_falls_back_to_none(workspace, graph, monkeypatch):
    """A loader exception is swallowed once, and the graph gets no config."""

    def refuse(*args, **kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr(WorkspaceAgentConfig, "load", refuse)

    client = AgentClient(workspace_path=workspace)

    assert client._load_agent_config() is None
    assert graph.call_args.kwargs["config"] is None


@pytest.fixture
def builds(monkeypatch):
    """Every graph the client builds, by its options; no model is created."""
    from lobster.core import client as client_module

    seen = []

    def build(**options):
        seen.append(options)
        return object(), {}

    monkeypatch.setattr(client_module, "create_bioinformatics_graph", build)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-key")
    return seen


def test_provider_switch_reloads_the_agent_config(builds, workspace):
    """The provider switch rebuilds with the workspace agent filter, not None."""
    WorkspaceAgentConfig(enabled_agents=["research_agent"]).save(Path(workspace))

    client = AgentClient(workspace_path=workspace, provider_override="bedrock")
    result = client.switch_provider("anthropic")

    assert result["success"], result
    assert len(builds) == 2  # construction and the switch
    config = builds[-1]["config"]
    assert config is not None
    assert config.enabled_agents == ["research_agent"]
