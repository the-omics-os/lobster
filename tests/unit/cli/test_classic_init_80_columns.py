"""The classic init wizard in an 80-column terminal (a real terminal walk).

The package table cut the names it asks the user to choose between
("lobster-metabol…"), and the wizard's tick was a bare "v".
"""

import re
from pathlib import Path

from lobster.cli_internal.agent_packages import AVAILABLE_AGENT_PACKAGES
from lobster.cli_internal.commands.heavy import init_commands


def test_the_package_table_shows_every_name_whole(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(
        init_commands.Prompt, "ask", lambda *_a, default=None, **_k: default
    )
    monkeypatch.setattr(init_commands, "_get_installed_agents", lambda: {})
    monkeypatch.setattr(
        "lobster.cli_internal.commands.light.agent_commands._uv_pip_install",
        lambda _pkg: (True, ""),
    )
    init_commands._prompt_manual_agent_selection(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert all(len(line) <= 80 for line in lines)
    assert not any("…" in line for line in lines), [x for x in lines if "…" in x]
    for name, *_ in AVAILABLE_AGENT_PACKAGES:
        assert any(re.search(rf"\b{re.escape(name)}\b", line) for line in lines), name


def test_the_wizard_ticks_with_a_check_mark():
    source = Path(init_commands.__file__).read_text(encoding="utf-8")
    assert "[green]v[/green]" not in source
