"""The uv tool command init shows stays one line a user can paste.

A real terminal walk (step 8.5) at 100 columns: the "Package installation
needed" command broke onto a second line between "--with" and its package,
so pasting it ran two commands. It also showed the absolute path of uv.
"""

import pytest
from rich.console import Console

from lobster.cli_internal.commands.heavy import init_commands
from lobster.core import uv_tool_env

pytestmark = pytest.mark.no_auto_config


@pytest.fixture
def handoff(monkeypatch, tmp_path):
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "lobster-ai", extras = ["anthropic"] }]\n'
    )
    monkeypatch.setattr(uv_tool_env.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        uv_tool_env.shutil, "which", lambda _name: "/opt/some tools/bin/uv"
    )
    monkeypatch.setattr("lobster.version.__version__", "1.3.0")
    monkeypatch.setattr("rich.prompt.Confirm.ask", lambda *a, **k: False)
    console = Console(width=80, record=True)
    monkeypatch.setattr(init_commands, "console", console)
    init_commands._uv_tool_env_handoff(
        "anthropic",
        ["research_agent", "transcriptomics_expert"],
        skip_extras=False,
    )
    return console.export_text()


def test_the_command_is_one_line_with_plain_uv(handoff):
    lines = [
        ln.strip() for ln in handoff.splitlines() if "tool install --reinstall" in ln
    ]
    assert lines, handoff
    for line in lines:
        assert " uv tool install" in f" {line}", handoff  # plain uv, not a path
        command = line[line.index("uv tool install") :]
        assert "--with 'lobster-research>=1.3.0'" in command, handoff
        assert command.endswith("--python " + command.rsplit(" ", 1)[1]), handoff
    assert "/opt/some tools/bin/uv" not in handoff
