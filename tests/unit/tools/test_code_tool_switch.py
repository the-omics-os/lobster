"""Per-agent switch for ``execute_custom_code``.

Covers the resolver order (each layer winning over the next), its exact inputs (the
process environment, the agent's own workspace config.toml and the declared default;
never a user-level config), invalid values, the ``code_tool`` workspace setting, the
helper (nothing is built while off) and the supervisor graph.
"""

import importlib
import os
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lobster.config import workspace_agent_config as wac
from lobster.config.workspace_agent_config import AgentSettings, WorkspaceAgentConfig
from lobster.tools import code_tool_switch as switch
from lobster.tools.code_tool_switch import (
    GLOBAL_ENV_VAR,
    SUPERVISOR_CODE_TOOL_DEFAULT,
    agent_env_var,
    attach_code_tool,
    code_tool_enabled,
)

AGENT = "proteomics_expert"
CODE_EXEC = {"categories": ["CODE_EXEC"], "provenance": True}


@pytest.fixture(autouse=True)
def no_switch_env(monkeypatch):
    for key in list(os.environ):
        if key == GLOBAL_ENV_VAR or key.startswith(GLOBAL_ENV_VAR + "_"):
            monkeypatch.delenv(key)


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = []

    def record(msg, *args, **kwargs):
        seen.append(msg % args if args else msg)

    monkeypatch.setattr(switch.logger, "warning", record)
    monkeypatch.setattr(wac.logger, "warning", record)
    return seen


def _workspace(tmp_path, agent=AGENT, line=None, extra=""):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    if line is not None or extra:
        body = f"[agent_settings.{agent}]\n"
        if line is not None:
            body += f"code_tool = {line}\n"
        (ws / "config.toml").write_text(body + extra)
    return ws


# --------------------------------------------------------------------------- order


ORDER = [
    # (per-agent env, global env, config.toml value, declared default, expected)
    pytest.param("1", "none", "false", False, True, id="agent_env_1_beats_global_none"),
    pytest.param("0", "all", "true", True, False, id="agent_env_0_beats_global_all"),
    pytest.param(None, "none", "true", True, False, id="global_none_beats_config"),
    pytest.param(None, "all", "false", False, True, id="global_all_beats_config"),
    pytest.param(None, None, "false", True, False, id="config_false_beats_default"),
    pytest.param(None, None, "true", False, True, id="config_true_beats_default"),
    pytest.param(None, "default", "false", True, False, id="global_default_defers"),
    pytest.param(None, "default", None, True, True, id="global_default_to_default"),
    pytest.param(None, None, None, True, True, id="default_true_beats_fallback"),
    pytest.param(None, None, None, False, False, id="fallback_false"),
]


@pytest.mark.parametrize("agent_env,global_env,config,default,expected", ORDER)
def test_resolution_order(
    tmp_path, monkeypatch, agent_env, global_env, config, default, expected
):
    if agent_env is not None:
        monkeypatch.setenv(agent_env_var(AGENT), agent_env)
    if global_env is not None:
        monkeypatch.setenv(GLOBAL_ENV_VAR, global_env)
    ws = _workspace(tmp_path, line=config)
    assert code_tool_enabled(AGENT, default=default, workspace_path=ws) is expected


def test_env_var_names():
    assert GLOBAL_ENV_VAR == "LOBSTER_CODE_TOOL"
    assert agent_env_var("data_expert_agent") == "LOBSTER_CODE_TOOL_DATA_EXPERT_AGENT"


def test_unknown_agent_is_off_and_supervisor_default_is_on():
    assert code_tool_enabled("an_agent_nobody_declared") is False
    assert SUPERVISOR_CODE_TOOL_DEFAULT is True
    assert code_tool_enabled("supervisor", default=SUPERVISOR_CODE_TOOL_DEFAULT)


def test_global_mode_is_case_and_space_insensitive(monkeypatch):
    monkeypatch.setenv(GLOBAL_ENV_VAR, "  NONE ")
    assert code_tool_enabled(AGENT, default=True) is False


def test_empty_env_values_are_unset(tmp_path, monkeypatch, warnings_seen):
    monkeypatch.setenv(agent_env_var(AGENT), "")
    monkeypatch.setenv(GLOBAL_ENV_VAR, " ")
    assert code_tool_enabled(AGENT, default=True) is True
    assert warnings_seen == []


# ------------------------------------------------------------------ invalid values


@pytest.mark.parametrize("raw", ["yes", "true", "2", "on", "-1"])
def test_invalid_agent_env_warns_and_falls_through(monkeypatch, warnings_seen, raw):
    monkeypatch.setenv(agent_env_var(AGENT), raw)
    monkeypatch.setenv(GLOBAL_ENV_VAR, "none")
    assert code_tool_enabled(AGENT, default=True) is False  # the global layer decides
    assert len(warnings_seen) == 1 and agent_env_var(AGENT) in warnings_seen[0]


@pytest.mark.parametrize("raw", ["sometimes", "on", "1", "true"])
def test_invalid_global_env_warns_and_falls_through(
    tmp_path, monkeypatch, warnings_seen, raw
):
    monkeypatch.setenv(GLOBAL_ENV_VAR, raw)
    ws = _workspace(tmp_path, line="true")
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is True
    assert len(warnings_seen) == 1 and GLOBAL_ENV_VAR in warnings_seen[0]


@pytest.mark.parametrize("line", ['"true"', '"false"', "1", "0", "1.0", '"yes"'])
def test_non_boolean_config_value_turns_the_tool_off_and_keeps_the_rest(
    tmp_path, warnings_seen, line
):
    ws = _workspace(tmp_path, line=line, extra='temperature = 0.5\nmodel = "m"\n')
    for default in (True, False):
        assert code_tool_enabled(AGENT, default=default, workspace_path=ws) is False
    settings = WorkspaceAgentConfig.load(ws).agent_settings[AGENT]
    assert settings.code_tool is None
    assert settings.temperature == 0.5 and settings.model == "m"
    assert any("code_tool" in w for w in warnings_seen)


def test_non_boolean_default_warns_and_is_off(warnings_seen):
    assert code_tool_enabled(AGENT, default="yes") is False
    assert len(warnings_seen) == 1


# ---------------------------------------------------------------------- the inputs


def test_workspace_path_may_be_str_or_pathlike(tmp_path):
    ws = _workspace(tmp_path, line="true")
    assert code_tool_enabled(AGENT, workspace_path=str(ws)) is True
    assert code_tool_enabled(AGENT, workspace_path=Path(ws)) is True


@pytest.mark.parametrize("value", [None, 7, MagicMock(), object()])
def test_non_path_workspace_skips_the_config_layer(value):
    assert code_tool_enabled(AGENT, default=True, workspace_path=value) is True


def test_only_the_agents_own_workspace_config_is_read(tmp_path, monkeypatch):
    """No user-level or global config: HOME, XDG and the cwd are never consulted."""
    home = tmp_path / "home"
    off = f"[agent_settings.{AGENT}]\ncode_tool = false\n"
    for rel in (
        ".lobster/config.toml",
        ".lobster_workspace/config.toml",
        ".config/lobster/config.toml",
        "config.toml",
    ):
        target = home / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(off)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.chdir(home)
    ws = _workspace(tmp_path)  # this agent's workspace has no config.toml
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is True
    assert code_tool_enabled(AGENT, default=True) is True


@pytest.fixture
def config_elsewhere(tmp_path):
    """A code_tool = true config in every conventional place except the workspace."""
    elsewhere = tmp_path / "elsewhere"
    on = f"[agent_settings.{AGENT}]\ncode_tool = true\n"
    for rel in (
        "config.toml",
        ".lobster_workspace/config.toml",
        ".lobster/config.toml",
        ".config/lobster/config.toml",
    ):
        target = elsewhere / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(on)
    return elsewhere


@pytest.mark.parametrize("where", ["cwd", "LOBSTER_WORKSPACE", "HOME"])
def test_config_outside_the_data_manager_workspace_has_no_effect(
    tmp_path, monkeypatch, config_elsewhere, where
):
    """The switch reads config.toml only from data_manager.workspace_path."""
    if where == "cwd":
        monkeypatch.chdir(config_elsewhere)
    elif where == "LOBSTER_WORKSPACE":
        monkeypatch.setenv("LOBSTER_WORKSPACE", str(config_elsewhere))
    else:
        monkeypatch.setenv("HOME", str(config_elsewhere))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_elsewhere / ".config"))
    dm = SimpleNamespace(workspace_path=_workspace(tmp_path))  # no config.toml here
    assert attach_code_tool([], dm, AGENT, default=False) == []
    assert attach_code_tool([], SimpleNamespace(), AGENT, default=False) == []
    assert code_tool_enabled(AGENT, default=False) is False


def test_config_in_the_data_manager_workspace_takes_effect(tmp_path, spies):
    dm = SimpleNamespace(workspace_path=_workspace(tmp_path, line="true"))
    assert len(attach_code_tool([], dm, AGENT, default=False)) == 1


@pytest.mark.parametrize("value", [None, 7, object()])
def test_no_workspace_path_never_opens_a_file(monkeypatch, value):
    def refuse(*args, **kwargs):
        raise AssertionError("no file may be opened without a workspace path")

    monkeypatch.setattr(WorkspaceAgentConfig, "load", refuse)
    monkeypatch.setattr(Path, "read_bytes", refuse)
    monkeypatch.setattr(Path, "open", refuse)
    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr("io.open", refuse)
    assert attach_code_tool([], SimpleNamespace(), AGENT, default=False) == []
    dm = SimpleNamespace(workspace_path=value)
    assert attach_code_tool([], dm, AGENT, default=False) == []
    assert code_tool_enabled(AGENT, default=True, workspace_path=value) is True


# Valid TOML whose other settings fail validation; none of them is this agent's
# code_tool, so they must never change it. (text, placed before this agent's table)
UNRELATED_INVALID = [
    pytest.param(
        "[agent_settings.other_expert]\ntemperature = 3.0\n", False, id="other_agent"
    ),
    pytest.param(
        "[agent_settings.other_expert]\nmodel = 5\n", False, id="other_agent_type"
    ),
    pytest.param('enabled_agents = "not a list"\n', True, id="top_level_field"),
    pytest.param(
        '[provider]\ndefault = ["not", "a", "string"]\n', False, id="provider"
    ),
    pytest.param("temperature = 3.0\n", False, id="same_agent_sibling"),
]


def _with_unrelated(tmp_path, agent, line, unrelated, before):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    own = f"[agent_settings.{agent}]\ncode_tool = {line}\n"
    (ws / "config.toml").write_text(unrelated + own if before else own + unrelated)
    # The whole-config loader rejects this file, so it would lose the setting.
    assert agent not in WorkspaceAgentConfig.load(ws).agent_settings
    return ws


@pytest.mark.parametrize("unrelated,before", UNRELATED_INVALID)
def test_an_unrelated_invalid_setting_keeps_a_valid_disable(
    tmp_path, unrelated, before
):
    ws = _with_unrelated(tmp_path, "supervisor", "false", unrelated, before)
    assert (
        code_tool_enabled(
            "supervisor", default=SUPERVISOR_CODE_TOOL_DEFAULT, workspace_path=ws
        )
        is False
    )
    assert (
        attach_code_tool(
            [], SimpleNamespace(workspace_path=ws), "supervisor", default=True
        )
        == []
    )


@pytest.mark.parametrize("unrelated,before", UNRELATED_INVALID)
def test_an_unrelated_invalid_setting_keeps_a_valid_enable(
    tmp_path, unrelated, before, spies
):
    ws = _with_unrelated(tmp_path, AGENT, "true", unrelated, before)
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is True
    dm = SimpleNamespace(workspace_path=ws)
    assert len(attach_code_tool([], dm, AGENT, default=False)) == 1


def test_the_switch_does_not_depend_on_the_whole_config_loading(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the switch reads its own key only")

    monkeypatch.setattr(WorkspaceAgentConfig, "load", refuse)
    ws = _workspace(tmp_path, line="false")
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is False


def test_a_missing_config_or_key_is_silent(tmp_path, warnings_seen):
    ws = _workspace(tmp_path)
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is True
    (ws / "config.toml").write_text("[agent_settings.other_expert]\ncode_tool = 1\n")
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is True
    (ws / "config.toml").write_text(f"[agent_settings.{AGENT}]\ntemperature = 0.1\n")
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is False
    assert warnings_seen == []
    missing = tmp_path / "does_not_exist"
    assert code_tool_enabled(AGENT, default=True, workspace_path=missing) is True
    assert warnings_seen == []


# ------------------------------------------------------------ the workspace setting


def test_code_tool_setting_accepts_only_real_booleans(warnings_seen):
    assert AgentSettings(code_tool=True).code_tool is True
    assert AgentSettings(code_tool=False).code_tool is False
    assert AgentSettings().code_tool is None
    for value in ("true", "false", 1, 0, 1.0, "1"):
        assert AgentSettings(code_tool=value, temperature=0.2).code_tool is None
    assert len(warnings_seen) == 6


def test_false_survives_save_and_load_and_none_is_not_written(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    WorkspaceAgentConfig(
        agent_settings={
            AGENT: AgentSettings(code_tool=False),
            "other_expert": AgentSettings(temperature=0.3),
        }
    ).save(ws)
    text = (ws / "config.toml").read_text()
    assert text.count("code_tool") == 1
    loaded = WorkspaceAgentConfig.load(ws).agent_settings
    assert loaded[AGENT].code_tool is False
    assert loaded["other_expert"].code_tool is None
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is False


# ---------------------------------------------------------------------- the helper


@pytest.fixture
def spies(monkeypatch):
    from lobster.services.execution import custom_code_execution_service as service_mod
    from lobster.tools import custom_code_tool as tool_mod

    record = SimpleNamespace(services=[], calls=[])

    class CountingService:
        def __init__(self, data_manager):
            record.services.append(data_manager)

    def factory(*args, **kwargs):
        record.calls.append((args, kwargs))
        return SimpleNamespace(name="execute_custom_code", metadata=None, tags=None)

    monkeypatch.setattr(service_mod, "CustomCodeExecutionService", CountingService)
    monkeypatch.setattr(tool_mod, "create_execute_custom_code_tool", factory)
    record.service_class = CountingService
    return record


def _dm(tmp_path):
    return SimpleNamespace(workspace_path=_workspace(tmp_path))


def test_off_builds_nothing_and_returns_the_same_tools(tmp_path, spies):
    tools = ["a", "b"]
    out = attach_code_tool(tools, _dm(tmp_path), AGENT, default=False)
    assert out == ["a", "b"] and out is not tools and tools == ["a", "b"]
    assert spies.services == [] and spies.calls == []


def test_on_appends_one_tool_with_code_exec_metadata(tmp_path, spies):
    dm = _dm(tmp_path)
    tools = ["a", "b"]
    out = attach_code_tool(tools, dm, AGENT, default=True)
    assert tools == ["a", "b"]
    assert out[:2] == ["a", "b"] and len(out) == 3
    assert out[2].metadata == CODE_EXEC and out[2].tags == ["CODE_EXEC"]
    assert spies.services == [dm]
    [(args, kwargs)] = spies.calls
    assert kwargs == {} and len(args) == 4
    assert args[0] is dm and isinstance(args[1], spies.service_class)
    assert args[2:] == (AGENT, None)


def test_tool_agent_name_and_post_processor_are_passed_through(tmp_path, spies):
    def post(*args):
        return None

    attach_code_tool(
        [],
        _dm(tmp_path),
        "data_expert_agent",
        default=True,
        tool_agent_name="data_expert",
        post_processor=post,
    )
    [(args, _)] = spies.calls
    assert args[2] == "data_expert" and args[3] is post


def test_switch_is_keyed_on_switch_name_not_tool_agent_name(
    tmp_path, spies, monkeypatch
):
    monkeypatch.setenv(agent_env_var("data_expert"), "0")
    out = attach_code_tool(
        [],
        _dm(tmp_path),
        "data_expert_agent",
        default=True,
        tool_agent_name="data_expert",
    )
    assert len(out) == 1
    monkeypatch.setenv(agent_env_var("data_expert_agent"), "0")
    out = attach_code_tool(
        [],
        _dm(tmp_path),
        "data_expert_agent",
        default=True,
        tool_agent_name="data_expert",
    )
    assert out == []


def test_real_tool_when_on(tmp_path):
    dm = MagicMock()
    dm.workspace_path = _workspace(tmp_path)
    [tool] = attach_code_tool([], dm, AGENT, default=True)
    assert tool.name == "execute_custom_code"
    assert tool.metadata == CODE_EXEC and tool.tags == ["CODE_EXEC"]


# ------------------------------------------------------------- supervisor and graph


class _FakeAgent:
    def __init__(self, tools):
        tools_by_name = {t.name: t for t in tools}
        self.nodes = {
            "tools": SimpleNamespace(bound=SimpleNamespace(tools_by_name=tools_by_name))
        }

    def with_config(self, *args, **kwargs):
        return self


def _installed_agents():
    return {
        e.name: e.value
        for e in entry_points(group="lobster.agents")
        if e.value.startswith("lobster.agents.")
    }


def _build_graph(tmp_path, enabled_agents, expected_workers, **options):
    """Build the real graph with real agent factories; no model is created or run.

    Every agent passes the tier filter, and the build must create exactly
    ``expected_workers``: a worker whose factory failed (the graph skips it) fails here.
    """
    from lobster.agents import graph as graph_module
    from lobster.core.aquadif_monitor import AquadifMonitor

    configs = {}
    for value in _installed_agents().values():
        module_name, attribute = value.split(":")
        config = getattr(importlib.import_module(module_name), attribute)
        configs[config.factory_function] = config

    def import_factory(path):
        config = configs[path]
        module_name, factory_name = path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        from lobster.agents import expert_builder

        target = expert_builder if hasattr(module, "build_expert") else module
        assert hasattr(target, "create_llm")
        assert hasattr(target, "create_react_agent")

        def factory(**kwargs):
            with (
                patch.object(target, "create_llm", return_value=MagicMock()),
                patch.object(target, "create_react_agent", side_effect=lambda **kw: kw),
            ):
                agent = getattr(module, factory_name)(
                    data_manager=kwargs["data_manager"],
                    agent_name=kwargs.get("agent_name", config.name),
                    workspace_path=tmp_path,
                    delegation_tools=[],
                )
            built[config.name] = [t.name for t in agent["tools"]]
            return _FakeAgent(agent["tools"])

        return factory

    captured = []
    built = {}

    def create_react_agent(**kwargs):
        captured.append(kwargs)
        agent = MagicMock()
        agent.with_config.return_value = agent
        return agent

    data_manager = MagicMock()
    data_manager.workspace_path = _workspace(tmp_path)
    data_manager.get_modality_ids.return_value = []
    monitor = AquadifMonitor(tool_metadata_map={})
    with (
        patch.object(graph_module, "create_llm", return_value=MagicMock()),
        patch.object(
            graph_module, "create_react_agent", side_effect=create_react_agent
        ),
        patch.object(graph_module, "import_agent_factory", side_effect=import_factory),
    ):
        _, metadata = graph_module.create_bioinformatics_graph(
            data_manager=data_manager,
            enabled_agents=enabled_agents,
            aquadif_monitor=monitor,
            subscription_tier="free",
            agent_filter=lambda name, config: True,
            **options,
        )
    supervisor_tools = [kw for kw in captured if "tools" in kw][-1]["tools"]
    tool_map = monitor._tool_metadata_map
    assert sorted(built) == sorted(expected_workers), "a worker was not built"
    assert sorted(a.name for a in metadata.available_agents) == sorted(built)
    for worker, names in built.items():  # its tools reached the AQUADIF map
        assert names and all(name in tool_map for name in names), worker
    return supervisor_tools, tool_map


SUPERVISOR_UTILITY = [
    "list_available_modalities",
    "get_content_from_workspace",
    "delete_from_workspace",
    "write_todos",
    "read_todos",
    "read_lobster_docs",
    "execute_custom_code",
    "ask_user",
    "get_dashboard_schema",
    "get_question_reference",
]


@pytest.mark.parametrize("mode", [None, "default", "all", "none"])
def test_supervisor_tools_per_mode(tmp_path, monkeypatch, mode):
    if mode is not None:
        monkeypatch.setenv(GLOBAL_ENV_VAR, mode)
    tools, _ = _build_graph(tmp_path, enabled_agents=[], expected_workers=[])
    names = [t.name for t in tools]
    expected = list(SUPERVISOR_UTILITY)
    if mode == "none":
        expected.remove("execute_custom_code")
    assert names[-len(expected) :] == expected
    for tool in tools:
        if tool.name == "execute_custom_code":
            assert tool.metadata == CODE_EXEC and tool.tags == ["CODE_EXEC"]


def test_typed_questions_off_takes_the_question_tools_away(tmp_path, monkeypatch):
    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "0")
    tools, _ = _build_graph(tmp_path, enabled_agents=[], expected_workers=[])
    names = [t.name for t in tools]
    for name in ("ask_user", "get_dashboard_schema", "get_question_reference"):
        assert name not in names
    expected = [
        n
        for n in SUPERVISOR_UTILITY
        if n not in ("ask_user", "get_dashboard_schema", "get_question_reference")
    ]
    assert names[-len(expected) :] == expected


def test_mcp_keeps_typed_questions_when_they_are_off(tmp_path, monkeypatch):
    # lobster mcp: its plan-first turn asks with ask_user, and the host answers
    # through lobster_answer, so the setting (forms in a terminal) does not apply.
    # mcp_stdio._build_client passes TYPED_QUESTIONS (test_client_typed_questions).
    from lobster.cli_internal import mcp_stdio

    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "0")
    tools, _ = _build_graph(
        tmp_path,
        enabled_agents=[],
        expected_workers=[],
        typed_questions=mcp_stdio.TYPED_QUESTIONS,
    )
    names = [t.name for t in tools]
    for name in ("ask_user", "get_dashboard_schema", "get_question_reference"):
        assert name in names


def test_the_plan_gate_lets_the_question_reference_through():
    from lobster.agents.graph import PLAN_FIRST_TOOLS

    assert {"ask_user", "get_dashboard_schema", "get_question_reference"} <= (
        PLAN_FIRST_TOOLS
    )


def test_supervisor_switch_off_by_its_own_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv(agent_env_var("supervisor"), "0")
    tools, _ = _build_graph(tmp_path, enabled_agents=[], expected_workers=[])
    assert "execute_custom_code" not in [t.name for t in tools]


# The AQUADIF monitor map entry for execute_custom_code, per graph and mode.
# (enabled agents, mode, expected map entry); the workers the build must create are the
# enabled agents plus their installed child agents, or every installed agent.
MAP_ROWS = [
    pytest.param(None, None, CODE_EXEC, id="default_full_graph"),
    pytest.param(["research_agent"], None, CODE_EXEC, id="research_only"),
    pytest.param(["transcriptomics_expert"], None, CODE_EXEC, id="default_off_experts"),
    pytest.param(None, "none", "<absent>", id="mode_none"),
    pytest.param(None, "all", CODE_EXEC, id="mode_all"),
]


def _expected_workers(enabled):
    installed = _installed_agents()
    if enabled is None:
        return sorted(installed)
    missing = set(enabled) - set(installed)
    if missing:
        pytest.skip(f"agent package not installed: {sorted(missing)}")
    workers = set(enabled)
    for (
        name
    ) in enabled:  # the graph auto-includes installed children of enabled parents
        module_name, attribute = installed[name].split(":")
        config = getattr(importlib.import_module(module_name), attribute)
        workers.update(c for c in config.child_agents or [] if c in installed)
    return sorted(workers)


def test_expected_workers_follow_the_installed_children():
    installed = _installed_agents()
    if "transcriptomics_expert" in installed:
        assert {"annotation_expert", "de_analysis_expert"} & set(installed) <= set(
            _expected_workers(["transcriptomics_expert"])
        )
    if "metadata_assistant" in installed:
        assert "metadata_assistant" in _expected_workers(["research_agent"])


@pytest.mark.parametrize("enabled,mode,expected", MAP_ROWS)
def test_aquadif_map_entry_for_the_code_tool(
    tmp_path, monkeypatch, enabled, mode, expected
):
    if mode is not None:
        monkeypatch.setenv(GLOBAL_ENV_VAR, mode)
    workers = _expected_workers(enabled)
    tools, tool_map = _build_graph(
        tmp_path, enabled_agents=enabled, expected_workers=workers
    )
    assert tool_map.get("execute_custom_code", "<absent>") == expected


def test_a_config_saved_with_a_bom_is_read(tmp_path):
    # PowerShell 5.1's Set-Content -Encoding UTF8 and Notepad write the BOM
    ws = tmp_path / "ws"
    ws.mkdir()
    body = (
        "[agent_settings.supervisor]\ncode_tool = false\n"
        f"[agent_settings.{AGENT}]\ncode_tool = true\n"
    )
    (ws / "config.toml").write_bytes(b"\xef\xbb\xbf" + body.encode())

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    # an unreadable file is off too: only a read file turns a tool on
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is True


# A config.toml that exists but cannot be read may hold the user's code_tool =
# false: the tool is off for every agent until the file is fixed, and one warning
# names the file.

UNREADABLE = [
    pytest.param(b"\xff\xfe\x00garbage\x9c", id="garbage_bytes"),
    pytest.param(b"[agent_settings.supervisor\ncode_tool = false\n", id="bad_toml"),
    pytest.param(
        "[agent_settings.supervisor]\ncode_tool = false\n".encode("utf-16"),
        id="utf16",
    ),
]


@pytest.fixture
def told(monkeypatch):
    monkeypatch.setattr(switch, "_told", {})


@pytest.mark.parametrize("body", UNREADABLE)
def test_an_unreadable_config_turns_the_tool_off_for_every_agent(
    tmp_path, warnings_seen, told, body
):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_bytes(body)

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is False
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is False
    said = [w for w in warnings_seen if "config.toml" in w]
    assert len(said) == 1, warnings_seen
    assert str(ws / "config.toml") in said[0] and "code tool is off" in said[0]


def test_a_config_folder_in_place_of_the_file_turns_the_tool_off(
    tmp_path, warnings_seen, told
):
    ws = tmp_path / "ws"
    (ws / "config.toml").mkdir(parents=True)

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    assert any("code tool is off" in w for w in warnings_seen), warnings_seen


def test_the_reason_the_file_could_not_be_read_is_named(tmp_path, warnings_seen, told):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text("[agent_settings.supervisor\n")

    code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert "line 1" in " ".join(warnings_seen), warnings_seen


def test_a_missing_config_keeps_the_defaults(tmp_path, warnings_seen, told):
    ws = tmp_path / "ws"
    ws.mkdir()

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is True
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is False
    assert warnings_seen == []


def test_a_file_broken_again_another_way_is_told_again(tmp_path, warnings_seen, told):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text("[agent_settings.supervisor\n")
    code_tool_enabled("supervisor", default=True, workspace_path=ws)
    (ws / "config.toml").write_bytes(b"\xff\xfe\x00garbage")
    code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "code tool is off" in w]) == 2


def test_two_workspaces_broken_the_same_way_are_each_told(
    tmp_path, warnings_seen, told
):
    for name in ("one", "two"):
        ws = tmp_path / name
        ws.mkdir()
        (ws / "config.toml").write_text("[agent_settings.supervisor\n")
        code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "code tool is off" in w]) == 2


def test_a_file_fixed_then_broken_the_same_way_is_told_again(
    tmp_path, warnings_seen, told
):
    # a long chat: the user fixes the file, then breaks it again identically
    ws = tmp_path / "ws"
    ws.mkdir()
    broken, fixed = "[agent_settings.supervisor\n", "[agent_settings.supervisor]\n"
    for body in (broken, fixed, broken):
        (ws / "config.toml").write_text(body)
        code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "code tool is off" in w]) == 2


# A code_tool setting that is there but is not true or false may be the user's
# disable written another way: the tool is off for that agent, and the warning names
# the file, the key and what was found. Other agents keep their own setting.

NOT_A_BOOL = [
    pytest.param('"false"', "str", id="text_false"),
    pytest.param("0", "int", id="zero"),
    pytest.param('"no"', "str", id="text_no"),
    pytest.param("[]", "list", id="list"),
    pytest.param("{ on = true }", "dict", id="table"),
]


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("line, kind", NOT_A_BOOL)
def test_a_code_tool_value_that_is_not_true_or_false_turns_it_off(
    tmp_path, warnings_seen, default, line, kind
):
    ws = _workspace(tmp_path, line=line)

    assert code_tool_enabled(AGENT, default=default, workspace_path=ws) is False
    said = [w for w in warnings_seen if f"agent_settings.{AGENT}.code_tool" in w]
    assert len(said) == 1, warnings_seen
    assert str(ws / "config.toml") in said[0] and f"(found {kind})" in said[0]


def test_an_agent_entry_that_is_not_a_table_turns_it_off(tmp_path, warnings_seen):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text('[agent_settings]\nsupervisor = "off"\n')

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    said = [w for w in warnings_seen if "agent_settings.supervisor " in w]
    assert len(said) == 1 and "(found str)" in said[0], warnings_seen
    assert "off for supervisor" in said[0]


def test_another_agents_bad_value_leaves_this_agent_alone(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text(
        '[agent_settings.supervisor]\ncode_tool = "false"\n'
        f"[agent_settings.{AGENT}]\ncode_tool = true\n"
    )

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is True
    assert code_tool_enabled("data_expert_agent", default=True, workspace_path=ws)


# agent_settings that is not a table holds no agent's off-switch that can be
# trusted: the tool is off for every agent, and one warning names the file.


@pytest.mark.parametrize(
    "line, kind", [("5", "int"), ('"off"', "str"), ("[1]", "list")]
)
def test_agent_settings_that_is_not_a_table_turns_the_tool_off_for_every_agent(
    tmp_path, warnings_seen, told, line, kind
):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text(f"agent_settings = {line}\n")

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is False
    assert code_tool_enabled(AGENT, default=True, workspace_path=ws) is False
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is False
    said = [w for w in warnings_seen if "agent_settings" in w]
    assert len(said) == 1, warnings_seen
    assert str(ws / "config.toml") in said[0] and f"(found {kind})" in said[0]
    assert "every agent" in said[0]


def test_a_config_without_agent_settings_keeps_the_defaults(tmp_path, warnings_seen):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text('enabled_agents = ["research_agent"]\n')

    assert code_tool_enabled("supervisor", default=True, workspace_path=ws) is True
    assert code_tool_enabled(AGENT, default=False, workspace_path=ws) is False
    assert warnings_seen == []


def test_a_bad_value_is_told_once_however_often_the_graph_is_built(
    tmp_path, warnings_seen, told
):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.toml").write_text(
        '[agent_settings]\ndata_expert_agent = "off"\n'
        f'[agent_settings.supervisor]\ncode_tool = "false"\n'
        f'[agent_settings.{AGENT}]\ncode_tool = "no"\n'
    )
    for _ in range(3):  # three graph builds, each asks for every agent
        for agent in ("supervisor", AGENT, "data_expert_agent"):
            assert code_tool_enabled(agent, default=True, workspace_path=ws) is False

    assert len([w for w in warnings_seen if "must be true or false" in w]) == 3


def test_a_bad_value_fixed_then_written_again_is_told_again(
    tmp_path, warnings_seen, told
):
    ws = tmp_path / "ws"
    ws.mkdir()
    for line in ('"false"', "false", '"false"'):
        (ws / "config.toml").write_text(
            f"[agent_settings.{AGENT}]\ncode_tool = {line}\n"
        )
        code_tool_enabled(AGENT, default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "must be true or false" in w]) == 2


def test_a_broken_file_deleted_then_written_again_is_told_again(
    tmp_path, warnings_seen, told
):
    ws = tmp_path / "ws"
    ws.mkdir()
    for step in ("broken", "deleted", "broken"):
        if step == "broken":
            (ws / "config.toml").write_text("[agent_settings.supervisor\n")
        else:
            (ws / "config.toml").unlink()
        code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "code tool is off" in w]) == 2


def test_files_that_read_fine_are_not_remembered(tmp_path, told):
    # a long-lived server reads many workspaces
    for name in ("one", "two", "three"):
        (tmp_path / name).mkdir()
        ws = _workspace(tmp_path / name, line="false")
        code_tool_enabled(AGENT, default=True, workspace_path=ws)

    assert switch._told == {}


def test_a_told_file_is_remembered_by_a_digest_not_its_bytes(tmp_path, told):
    ws = _workspace(tmp_path, line='"false"')
    code_tool_enabled(AGENT, default=True, workspace_path=ws)

    ((held, _said),) = switch._told.values()
    assert held != (ws / "config.toml").read_bytes() and len(held) == 16


def test_a_file_broken_back_to_an_earlier_way_is_told_again(
    tmp_path, warnings_seen, told
):
    ws = tmp_path / "ws"
    ws.mkdir()
    for body in (
        b"[agent_settings.supervisor\n",
        b"\xff\xfe\x00",
        b"[agent_settings.supervisor\n",
    ):
        (ws / "config.toml").write_bytes(body)
        code_tool_enabled("supervisor", default=True, workspace_path=ws)

    assert len([w for w in warnings_seen if "code tool is off" in w]) == 3
