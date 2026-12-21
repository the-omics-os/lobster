"""Bad agent configuration: one policy for config.toml, presets and the resolver."""

import logging

import pytest

from lobster.config import agent_registry
from lobster.config.agent_config_resolver import AgentConfigResolver
from lobster.config.agent_presets import AGENT_PRESETS, expand_preset
from lobster.config.agent_registry import RETIRED_AGENT_NAMES, AgentConfigError
from lobster.config.workspace_agent_config import CONFIG_FILE_NAME, WorkspaceAgentConfig
from lobster.core.component_registry import component_registry


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LOBSTER_STRICT", "1")


@pytest.fixture
def fresh_retired_warnings(monkeypatch):
    monkeypatch.setattr(agent_registry, "_retired_told", set())


def _write_config(tmp_path, text):
    (tmp_path / CONFIG_FILE_NAME).write_text(text)


def test_unknown_preset_is_an_error_and_falls_back_to_defaults(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        agents, source = AgentConfigResolver(tmp_path).resolve_enabled_agents(
            runtime_preset="no-such-preset"
        )
    assert source == "default (all available agents)"
    # every installed agent; a core-only install has none
    assert set(agents) == set(component_registry.list_agents())
    assert any("Unknown preset" in r.getMessage() for r in caplog.records)


def test_unknown_preset_raises_under_strict(tmp_path, strict):
    with pytest.raises(AgentConfigError, match="no-such-preset"):
        AgentConfigResolver(tmp_path).resolve_enabled_agents(
            runtime_preset="no-such-preset"
        )


def test_unreadable_config_is_an_error_and_uses_defaults(tmp_path, caplog):
    _write_config(tmp_path, "enabled = [\n")
    with caplog.at_level(logging.ERROR):
        config = WorkspaceAgentConfig.load(tmp_path)
    assert config.enabled_agents == []
    assert any("Corrupted TOML" in r.getMessage() for r in caplog.records)


def test_unreadable_config_raises_under_strict(tmp_path, strict):
    _write_config(tmp_path, "enabled = [\n")
    with pytest.raises(AgentConfigError, match="Corrupted TOML"):
        WorkspaceAgentConfig.load(tmp_path)


def test_unknown_agent_name_in_config_is_an_error(tmp_path, caplog):
    _write_config(tmp_path, 'enabled = ["no_such_expert"]\n')
    config = WorkspaceAgentConfig.load(tmp_path)
    with caplog.at_level(logging.ERROR):
        valid, missing = config.validate_enabled_agents()
    assert missing == ["no_such_expert"]
    assert any("Unknown agent name" in r.getMessage() for r in caplog.records)


def test_unknown_agent_name_raises_under_strict(tmp_path, strict):
    _write_config(tmp_path, 'enabled = ["no_such_expert"]\n')
    config = WorkspaceAgentConfig.load(tmp_path)
    with pytest.raises(AgentConfigError, match="no_such_expert"):
        config.validate_enabled_agents()


def test_known_agent_that_is_not_installed_is_a_warning_not_an_error(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(component_registry, "list_agents", lambda: {})
    _write_config(tmp_path, 'enabled = ["metabolomics_expert"]\n')
    config = WorkspaceAgentConfig.load(tmp_path)
    with caplog.at_level(logging.WARNING):
        _, missing = config.validate_enabled_agents()
    assert missing == ["metabolomics_expert"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("retired", sorted(RETIRED_AGENT_NAMES))
def test_retired_name_in_config_toml_resolves_to_its_owner(
    retired, tmp_path, fresh_retired_warnings
):
    _write_config(tmp_path, f'enabled = ["{retired}"]\n')
    config = WorkspaceAgentConfig.load(tmp_path)
    assert config.effective_agents() == [RETIRED_AGENT_NAMES[retired]]


@pytest.mark.parametrize("retired", sorted(RETIRED_AGENT_NAMES))
def test_retired_name_in_a_preset_resolves_to_its_owner(
    retired, monkeypatch, fresh_retired_warnings
):
    monkeypatch.setitem(
        AGENT_PRESETS, "retired-test", {"agents": [retired], "description": ""}
    )
    assert expand_preset("retired-test") == [RETIRED_AGENT_NAMES[retired]]


def test_resolver_under_strict_raises_for_an_unknown_name_in_config_toml(
    tmp_path, strict
):
    _write_config(tmp_path, 'enabled = ["no_such_expert"]\n')
    with pytest.raises(AgentConfigError, match="no_such_expert"):
        AgentConfigResolver(tmp_path).resolve_enabled_agents()
