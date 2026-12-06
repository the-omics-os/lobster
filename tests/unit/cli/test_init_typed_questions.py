"""`lobster init` asks whether to use typed questions.

Every init path writes the answer where the supervisor reads it:
``typed_questions`` in the workspace's provider_config.json or, with --global, in
providers.json. A run that did not ask leaves the setting as it was.
"""

import inspect
import io
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import typer
from rich.console import Console

from lobster.cli_internal.commands.heavy import init_commands
from lobster.cli_internal.commands.heavy.init_commands import init_impl
from lobster.cli_internal.commands.light import lamin_commands
from lobster.config import global_config
from lobster.config.global_config import GlobalProviderConfig
from lobster.config.typed_questions import init_question, typed_questions_on
from lobster.config.workspace_config import WorkspaceProviderConfig

pytestmark = pytest.mark.unit

PROMPT = "Use typed questions? (experimental)"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("LOBSTER_TYPED_QUESTIONS", raising=False)
    folder = tmp_path / "config"
    monkeypatch.setattr(global_config, "CONFIG_DIR", folder)
    return folder


@pytest.fixture
def project(tmp_path, cfg, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(init_commands, "console", Console(file=io.StringIO()))
    monkeypatch.setattr(lamin_commands, "_engine_installed", lambda: True)
    return tmp_path


def _saved(ws):
    return WorkspaceProviderConfig.load(ws).typed_questions


def test_question_text_names_the_cost_and_the_way_back():
    title, text = init_question()
    assert title == "Typed questions"
    for said in ("one step", "1,700 more tokens", "plain text", "typed-questions on"):
        assert said in text
    # An interactive screen, not a "form"; lobster mcp is left to the docs.
    assert "form" not in text and "lobster mcp" not in text


def test_the_question_says_the_feature_is_experimental():
    from lobster.config.typed_questions import init_prompt

    assert init_prompt() == PROMPT


def test_init_summary_says_whether_typed_questions_are_on(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(typed_questions=False)
    out = " ".join(init_commands.console.file.getvalue().split())
    summary = out[out.index("Setup complete") :]
    assert "Typed questions: off (workspace config)." in summary


def test_the_zh_catalogs_have_the_new_text():
    import json

    root = Path(init_commands.__file__).resolve().parents[4]
    title, text = init_question()
    for catalog in (
        root / "lobster" / "i18n" / "phrases.zh.json",
        root / "lobster-tui" / "internal" / "i18n" / "catalogs" / "phrases.zh.json",
    ):
        phrases = json.loads(catalog.read_text(encoding="utf-8"))
        for english in (title, text, PROMPT):
            assert english in phrases, (catalog, english)


def test_workspace_config_writes_and_keeps_the_answer(project):
    ws = project / ".lobster_workspace"
    ws.mkdir()
    init_commands._create_workspace_config({"provider": "ollama"}, ws)
    assert _saved(ws) is None
    init_commands._create_workspace_config(
        {"provider": "ollama", "typed_questions": False}, ws
    )
    assert _saved(ws) is False
    init_commands._create_workspace_config({"provider": "ollama"}, ws)
    assert _saved(ws) is False


def test_global_init_keeps_a_setting_it_did_not_ask_about(cfg):
    GlobalProviderConfig(typed_questions=False).save()
    init_commands._create_global_config({"provider": "ollama"})
    assert GlobalProviderConfig.load().typed_questions is False
    init_commands._create_global_config({"provider": "ollama", "typed_questions": True})
    assert GlobalProviderConfig.load().typed_questions is True


# --- non-interactive init ----------------------------------------------------


def _init_kwargs(**overrides):
    kwargs = {}
    for name, param in inspect.signature(init_impl).parameters.items():
        default = param.default
        if isinstance(default, typer.models.OptionInfo):
            default = default.default
        kwargs[name] = None if default is inspect.Parameter.empty else default
    kwargs.update(
        non_interactive=True,
        force=True,
        skip_extras=True,
        skip_ssl_test=True,
        nebius_key="test-nebius-key",
    )
    kwargs.update(overrides)
    return kwargs


def _run_init(**overrides):
    with pytest.raises(typer.Exit) as exc_info:
        init_impl(**_init_kwargs(**overrides))
    assert exc_info.value.exit_code == 0
    for backup in Path.cwd().glob(".env.backup.*"):
        backup.unlink()


def test_non_interactive_flags_write_and_keep_the_setting(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(typed_questions=False)
    assert _saved(ws) is False and not typed_questions_on(ws)
    _run_init()  # a later init without the flag keeps the answer
    assert _saved(ws) is False
    _run_init(typed_questions=True)
    assert _saved(ws) is True and typed_questions_on(ws)


def test_non_interactive_global_flag_and_round_trip(project):
    _run_init(global_config=True, typed_questions=False)
    assert GlobalProviderConfig.load().typed_questions is False
    _run_init(global_config=True)
    assert GlobalProviderConfig.load().typed_questions is False


# --- Go wizard, questionary and classic -----------------------------------------


@pytest.mark.parametrize(
    "answer,expected", [(True, True), (False, False), (None, None), ("0", None)]
)
def test_wizard_result_reaches_the_workspace(project, answer, expected):
    from lobster.ui.bridge.init_adapter import apply_tui_init_result

    ws = project / ".lobster_workspace"
    result = {"provider": "ollama", "typed_questions": answer}
    apply_tui_init_result(result, ws, project / ".env")
    assert _saved(ws) is expected


def test_wizard_result_reaches_the_global_config(project):
    from lobster.ui.bridge.init_adapter import apply_tui_init_result

    ws = project / ".lobster_workspace"
    apply_tui_init_result(
        {"provider": "ollama", "typed_questions": False}, ws, None, global_config=True
    )
    assert GlobalProviderConfig.load().typed_questions is False
    apply_tui_init_result({"provider": "ollama"}, ws, None, global_config=True)
    assert GlobalProviderConfig.load().typed_questions is False


@pytest.mark.parametrize("default", [None, False, True])
def test_go_wizard_is_asked_with_the_saved_answer(monkeypatch, default):
    import lobster.ui.bridge.go_tui_bridge as bridge

    monkeypatch.setenv("LOBSTER_INIT_TYPED_QUESTIONS", "1")  # must not leak
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs["env"])
        result_file = cmd[cmd.index("--result-file") + 1]
        Path(result_file).write_text('{"provider": "ollama"}', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bridge.subprocess, "run", fake_run)
    monkeypatch.setattr("sys.stdin", io.StringIO())
    bridge.run_init_wizard("lobster-tui", typed_questions_default=default)
    expected = None if default is None else ("1" if default else "0")
    assert seen.get("LOBSTER_INIT_TYPED_QUESTIONS") == expected


@pytest.mark.parametrize("flag", [None, True, False])
def test_init_go_path_passes_the_default_and_the_flag_wins(project, monkeypatch, flag):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(project / ".lobster_workspace"))
    seen = {}

    def fake_wizard(binary_path, *, typed_questions_default=None, **_):
        seen["default"] = typed_questions_default
        return {"provider": "ollama", "agents": [], "typed_questions": False}

    def fake_apply(result, workspace_path, env_path, global_config=False):
        seen["answer"] = result.get("typed_questions")

    monkeypatch.setattr(
        "lobster.ui.bridge.binary_finder.find_tui_binary", lambda: "/fake/lobster-tui"
    )
    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.run_init_wizard", fake_wizard)
    monkeypatch.setattr(
        "lobster.ui.bridge.init_adapter.apply_tui_init_result", fake_apply
    )
    _run_init(
        non_interactive=False, ui_mode="go", typed_questions=flag, nebius_key=None
    )
    assert seen["default"] == (True if flag is None else None)
    assert seen["answer"] is (False if flag is None else flag)


def _questionary(monkeypatch, answer):
    questionary = ModuleType("questionary")
    questionary.Choice = lambda title, **kwargs: SimpleNamespace(title=title, **kwargs)
    questionary.select = lambda *a, **k: SimpleNamespace(ask=lambda: "ollama")
    questionary.checkbox = lambda *a, **k: SimpleNamespace(ask=lambda: [])
    questionary.text = lambda *a, **k: SimpleNamespace(ask=lambda: "")
    questionary.password = lambda *a, **k: SimpleNamespace(ask=lambda: "")
    asked = []

    def confirm(prompt, *, default):
        asked.append((prompt, default))
        return SimpleNamespace(ask=lambda: answer if prompt == PROMPT else False)

    questionary.confirm = confirm
    monkeypatch.setitem(sys.modules, "questionary", questionary)
    return asked


@pytest.mark.parametrize("default", [None, False, True])
def test_questionary_asks_only_when_given_a_default(monkeypatch, default):
    from lobster.ui.bridge.questionary_fallback import run_questionary_init
    from lobster.ui.wizard.manifest import ProviderDef, WizardManifest

    asked = _questionary(monkeypatch, answer=False)
    manifest = WizardManifest(
        providers=[ProviderDef(name="ollama", display_name="Ollama")]
    )
    result = run_questionary_init(manifest, typed_questions_default=default)
    typed = [(p, d) for p, d in asked if p == PROMPT]
    if default is None:
        assert typed == [] and result["typed_questions"] is None
    else:
        assert typed == [(PROMPT, default)]
        assert result["typed_questions"] is False


def test_classic_question_starts_at_the_saved_answer(project, monkeypatch):
    ws = project / ".lobster_workspace"
    ws.mkdir()
    asked = []

    def ask(prompt, default):
        asked.append((prompt, default))
        return default

    monkeypatch.setattr(init_commands.Confirm, "ask", ask)
    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "0")  # the shell is not the answer
    assert init_commands._ask_typed_questions(False, ws) is True
    WorkspaceProviderConfig(typed_questions=False).save(ws)
    assert init_commands._ask_typed_questions(False, ws) is False
    assert init_commands._ask_typed_questions(True, None) is True
    GlobalProviderConfig(typed_questions=False).save()
    assert init_commands._ask_typed_questions(True, None) is False
    assert [d for _, d in asked] == [True, False, True, False]
    assert {p for p, _ in asked} == {PROMPT}


def test_init_has_typed_questions_flags():
    from lobster.cli import app, init

    command = typer.main.get_command(app).commands["init"]
    flags = {
        opt for param in command.params for opt in param.opts + param.secondary_opts
    }
    assert {"--typed-questions", "--no-typed-questions"} <= flags
    assert list(inspect.signature(init).parameters) == list(
        inspect.signature(init_impl).parameters
    )


# --- lobster config ------------------------------------------------------------


def _config(*args):
    from typer.testing import CliRunner

    from lobster.cli import app

    return CliRunner().invoke(app, ["config", "typed-questions", *args])


def test_config_shows_sets_and_names_what_overrides_it(project, monkeypatch):
    ws = project / ".lobster_workspace"
    ws.mkdir()
    shown = _config("-w", str(ws))
    assert shown.exit_code == 0 and "Typed questions: on (default)." in shown.stdout
    saved = _config("off", "-w", str(ws))
    assert saved.exit_code == 0, saved.output
    assert _saved(ws) is False and "saved in" in saved.stdout
    assert "Typed questions: off (workspace config)." in _config("-w", str(ws)).stdout
    # a global setting under a workspace one: saved, and the user is told
    glob = _config("on", "--global", "-w", str(ws))
    assert glob.exit_code == 0 and GlobalProviderConfig.load().typed_questions is True
    assert (
        "Typed questions stay off here, because workspace config sets it."
        in glob.stderr
    )
    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "1")
    env = _config("-w", str(ws)).stdout
    assert "Typed questions: on (environment variable LOBSTER_TYPED_QUESTIONS)." in env
    bad = _config("maybe", "-w", str(ws))
    assert bad.exit_code == 2 and _saved(ws) is False


def test_config_show_has_a_typed_questions_row(project):
    from lobster.cli_internal.commands.light.config_commands import (
        _typed_questions_row,
    )

    ws = project / ".lobster_workspace"
    ws.mkdir()
    assert _typed_questions_row(ws) == [
        "Typed questions",
        "[bold]on[/bold]",
        "default; lobster mcp: always on",
    ]
    WorkspaceProviderConfig(typed_questions=False).save(ws)
    assert _typed_questions_row(ws)[1:] == [
        "[bold]off[/bold]",
        "workspace config; lobster mcp: always on",
    ]


def test_the_go_wizard_asks_the_same_question():
    import re

    root = Path(init_commands.__file__).resolve().parents[4]
    go = (root / "lobster-tui" / "internal" / "initwizard" / "wizard.go").read_text(
        encoding="utf-8"
    )
    body = go[go.index("const typedQuestionsText = ") :]
    body = body[: body.index("\n\n")]
    _, text = init_question()
    assert "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', body)) == text


def test_the_go_wizard_asks_with_the_python_prompt():
    from lobster.config.typed_questions import init_prompt

    root = Path(init_commands.__file__).resolve().parents[4]
    go = (root / "lobster-tui" / "internal" / "initwizard" / "wizard.go").read_text(
        encoding="utf-8"
    )
    assert f'const typedQuestionsPrompt = "{init_prompt()}"' in go
    assert "title: typedQuestionsPrompt" in go


def test_config_does_not_make_a_workspace_to_show_or_set_globally(project):
    assert _config().exit_code == 0
    assert _config("off", "--global").exit_code == 0
    assert not (project / ".lobster_workspace").exists()
    assert GlobalProviderConfig.load().typed_questions is False


def test_init_says_when_the_shell_overrides_the_answer(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    monkeypatch.setenv("LOBSTER_TYPED_QUESTIONS", "1")
    _run_init(typed_questions=False)
    out = " ".join(init_commands.console.file.getvalue().split())
    assert (
        "Typed questions stay on here, because environment variable "
        "LOBSTER_TYPED_QUESTIONS sets it." in out
    )


MCP_KEEPS = "lobster mcp"


def test_the_config_row_and_help_say_mcp_keeps_them_and_experimental(project):
    from lobster.cli_internal.commands.light.config_commands import (
        _typed_questions_row,
    )
    from typer.testing import CliRunner

    from lobster.cli import app

    assert "lobster mcp: always on" in _typed_questions_row(project)[2]
    helps = [
        CliRunner().invoke(app, ["config", "typed-questions", "--help"]).stdout,
        CliRunner().invoke(app, ["init", "--help"]).stdout,
    ]
    for shown in helps:
        # Typer colours help when GITHUB_ACTIONS is set (CI): read the text only.
        plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", shown)
        flat = " ".join(plain.replace("│", " ").split())  # help wraps in a box
        assert "lobster mcp always keeps them" in flat, flat[-400:]
        assert "experimental" in flat, flat[-400:]


@pytest.mark.parametrize(
    "global_config,where", [(False, "workspace config"), (True, "global user config")]
)
def test_classic_summary_says_whether_typed_questions_are_on(
    project, monkeypatch, global_config, where
):
    def prompt(text, *args, **kwargs):
        if "provider" in str(text):
            return "2"  # Claude API (Anthropic)
        if "Claude API key" in str(text):
            return "sk-ant-unit"
        return kwargs.get("default", "1")

    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    monkeypatch.setattr("lobster.core.uv_tool_env.is_uv_tool_env", lambda: False)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(init_commands.Prompt, "ask", prompt)
    monkeypatch.setattr(init_commands.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(
        init_commands,
        "_perform_agent_selection_interactive",
        lambda *args, **kwargs: ([], None),
    )
    kwargs = _init_kwargs(
        non_interactive=False,
        ui_mode="classic",
        global_config=global_config,
        nebius_key=None,
    )
    try:
        init_impl(**kwargs)  # the classic wizard returns without typer.Exit
    except typer.Exit as error:
        assert error.exit_code == 0
    out = " ".join(init_commands.console.file.getvalue().split())
    summary = out[out.index("onfiguration saved!") :]  # "Global c…" too
    assert f"Typed questions: off ({where})." in summary
