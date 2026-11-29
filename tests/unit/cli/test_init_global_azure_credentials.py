"""`lobster init --global` keeps the Azure endpoint and credential it was given.

A real terminal walk of the classic wizard (step 8.5) ended in "Global
configuration saved!" with no credentials file: the global save kept only
names with API_KEY, ACCESS_KEY, SECRET_KEY or CLOUD_KEY in them, and Azure's
are AZURE_AI_ENDPOINT and AZURE_AI_CREDENTIAL. The non-interactive path
dropped them the same way; the Go wizard's path kept them.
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
