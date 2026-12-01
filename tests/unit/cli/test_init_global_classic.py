"""`lobster init --global` in the classic wizard, from a real terminal walk.

The walk ended in "Global configuration saved!" with no credentials file for
Azure: the global save kept only names with API_KEY, ACCESS_KEY, SECRET_KEY or
CLOUD_KEY in them, and Azure's are AZURE_AI_ENDPOINT and AZURE_AI_CREDENTIAL.
The non-interactive path dropped them the same way; the Go wizard's path kept
them. The Omics-OS key prompt showed an empty default, "()".
"""

import pytest
import typer
from typer.testing import CliRunner

from lobster.cli_internal.commands.heavy import init_commands

pytestmark = pytest.mark.no_auto_config
ENDPOINT = "https://synthetic.inference.ai.azure.com/"
CREDENTIAL = "azure-synthetic-credential"


@pytest.fixture
def home(monkeypatch, tmp_path):
    from lobster.config import global_config

    home, folder = tmp_path / "home", tmp_path / "run-here"
    home.mkdir()
    folder.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(folder)
    monkeypatch.setattr(global_config, "CONFIG_DIR", home / ".config/lobster")
    for name in (
        "AZURE_AI_ENDPOINT",
        "AZURE_AI_CREDENTIAL",
        "LOBSTER_LLM_PROVIDER",
        "OMICS_OS_API_KEY",
        "ANTHROPIC_API_KEY",
        "LOBSTER_WORKSPACE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("lobster.core.uv_tool_env.is_uv_tool_env", lambda: False)
    for name in ("_ensure_provider_installed", "_ensure_tui_installed"):
        monkeypatch.setattr(init_commands, name, lambda *a, **k: None)
    monkeypatch.setattr(
        init_commands,
        "_check_and_prompt_install_packages",
        lambda agents, *args, **kwargs: list(agents),
    )
    return home / ".config/lobster"


def _saved(config_dir):
    path = config_dir / "credentials.env"
    assert path.exists(), "no credentials file was written"
    pairs = dict(
        line.split("=", 1)
        for line in path.read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )
    return pairs.get("AZURE_AI_ENDPOINT"), pairs.get("AZURE_AI_CREDENTIAL")


def test_non_interactive_global_init_keeps_the_azure_pair(home):
    from lobster.cli import app

    result = CliRunner().invoke(
        app,
        [
            "init",
            "--global",
            "--non-interactive",
            "--skip-extras",
            "--skip-ssl-test",
            "--azure-endpoint",
            ENDPOINT,
            "--azure-credential",
            CREDENTIAL,
            "--agents",
            "research_agent",
        ],
    )
    assert result.exit_code == 0, result.output
    assert _saved(home) == (ENDPOINT, CREDENTIAL)


def test_classic_global_init_keeps_the_azure_pair(home, monkeypatch):
    def ask(prompt, *args, default=None, **kwargs):
        text = str(prompt)
        if "Choose provider" in text:
            return "6"
        if "Azure AI endpoint" in text:
            return ENDPOINT
        if "Azure API credential" in text:
            return CREDENTIAL
        return default if default is not None else ""

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(
        init_commands.Confirm, "ask", lambda *a, default=False, **k: default
    )
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    try:  # the classic wizard returns; the others end with Exit(0)
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    except typer.Exit as done:
        assert done.exit_code == 0
    assert _saved(home) == (ENDPOINT, CREDENTIAL)


def test_the_omics_os_key_prompt_shows_no_empty_default(home, monkeypatch):
    from rich.prompt import Prompt

    shown = []

    def ask(prompt, *args, default=None, show_default=True, password=False, **kw):
        text = str(prompt)
        if "Choose provider" in text:
            return "1"
        if "Omics-OS API key" in text:
            rendered = Prompt(prompt, password=password, show_default=show_default)
            shown.append(rendered.make_prompt(default).plain)
            return "omk_synthetic_classic_key"
        return default if default is not None else ""

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(
        init_commands.Confirm, "ask", lambda *a, default=False, **k: default
    )
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    try:
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    except typer.Exit as done:
        assert done.exit_code == 0
    assert shown and "()" not in shown[0], shown


def test_an_empty_key_is_asked_again(home, monkeypatch, capsys):
    """An empty key ended the setup with "❌ Configuration failed: 1"; the Go
    wizard asks again, and so does the classic one now."""
    answers = iter(["", "   ", "sk-ant-synthetic-classic"])
    asked = []

    def ask(prompt, *args, default=None, **kwargs):
        text = str(prompt)
        if "Choose provider" in text:
            return "2"
        if "Claude API key" in text:
            asked.append(text)
            return next(answers)
        return default if default is not None else ""

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(
        init_commands.Confirm, "ask", lambda *a, default=False, **k: default
    )
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    try:
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    except typer.Exit as done:
        assert done.exit_code == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert len(asked) == 3, out
    assert "Configuration failed" not in out
    saved = (home / "credentials.env").read_text()
    assert "ANTHROPIC_API_KEY=sk-ant-synthetic-classic" in saved


def test_an_exit_inside_the_wizard_is_not_reported_as_a_failure(
    home, monkeypatch, capsys
):
    def ask(prompt, *args, default=None, **kwargs):
        if "Choose provider" in str(prompt):
            raise typer.Exit(1)
        return default if default is not None else ""

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    with pytest.raises(typer.Exit):
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    assert "Configuration failed" not in capsys.readouterr().out


def test_esc_at_a_key_prompt_is_not_saved_as_the_key(home, monkeypatch, capsys):
    """A real terminal walk: esc then enter at the hidden key prompt saved the
    key "\\x1b" and went on. Esc there is now asked again; at the optional NCBI
    key it adds no key."""
    answers = iter(["\x1b", "\x1b[D", "sk-ant-synthetic-classic"])
    asked = []

    def ask(prompt, *args, default=None, **kwargs):
        text = str(prompt)
        if "Choose provider" in text:
            return "2"
        if "Claude API key" in text:
            asked.append(text)
            return next(answers)
        if "NCBI API key" in text:
            return "\x1b"
        return default if default is not None else ""

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(
        init_commands.Confirm,
        "ask",
        lambda prompt, *a, default=False, **k: "NCBI" in str(prompt) or default,
    )
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    try:
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    except typer.Exit as done:
        assert done.exit_code == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert len(asked) == 3, out
    saved = (home / "credentials.env").read_text()
    assert "ANTHROPIC_API_KEY=sk-ant-synthetic-classic" in saved
    assert "\x1b" not in saved
    assert "NCBI_API_KEY" not in saved


@pytest.mark.parametrize("stop,code", [(KeyboardInterrupt, 130), (EOFError, 1)])
def test_ctrl_c_exits_130_and_ctrl_d_exits_1(home, monkeypatch, capsys, stop, code):
    """Ctrl-C is an interrupt (130); Ctrl-D ends the input (1). Neither is 0, so
    `lobster init && lobster chat` stops."""

    def ask(prompt, *args, **kwargs):
        raise stop

    monkeypatch.setattr("sys.stdin", type("TTY", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(init_commands.Prompt, "ask", ask)
    monkeypatch.setattr(init_commands, "_ask_language", lambda **kwargs: None)
    with pytest.raises(typer.Exit) as done:
        init_commands.init_impl(
            global_config=True,
            force=False,
            non_interactive=False,
            skip_extras=True,
            skip_ssl_test=True,
            agents=None,
            preset=None,
            lamin=False,
            ui_mode="classic",
        )
    assert done.value.exit_code == code
    assert "Configuration cancelled" in capsys.readouterr().out
