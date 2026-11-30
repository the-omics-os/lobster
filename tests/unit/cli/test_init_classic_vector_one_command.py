"""The classic wizard under uv tool offers Smart Standardization in its one command.

A real terminal walk (step 8.5) of a classic project init in a
`uv tool install 'lobster-ai[anthropic]'` environment: without lobster-vector
it printed "⚠ Smart Standardization backend ... not installed" and a separate
`uv tool install 'lobster-ai[anthropic,vector-search]'` (wrapped mid-command),
then offered a reinstall without it. Two commands each drop what the other adds.
"""

from types import SimpleNamespace

import typer

from lobster.cli_internal.commands.heavy import init_commands
from tests.unit.cli.test_init_uv_tool_install import (  # noqa: F401  (fixture)
    _init_kwargs,
    tool_env,
)


def test_the_question_is_asked_and_the_extra_joins_the_one_install(
    tool_env, monkeypatch, capsys  # noqa: F811
):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        init_commands, "_is_vector_search_backend_available", lambda: False
    )
    monkeypatch.setattr("rich.prompt.Confirm.ask", lambda *a, **k: True)
    answers = iter(["1", "1", "omk_synthetic"])  # provider, has account, key
    asked = []

    def ask(prompt, *args, **kwargs):
        if "Smart Standardization" in str(prompt):
            asked.append(prompt)
            return "y"
        return next(answers, kwargs.get("default") or "n")

    monkeypatch.setattr("rich.prompt.Prompt.ask", ask)
    monkeypatch.setattr(
        init_commands,
        "_perform_agent_selection_interactive",
        lambda *a, **k: (["transcriptomics_expert"], None),
    )
    monkeypatch.setattr(init_commands, "_ask_language", lambda **k: None)
    try:
        init_commands.init_impl(**_init_kwargs(ui_mode="classic"))
    except (typer.Exit, SystemExit):
        pass
    out = capsys.readouterr().out
    assert asked, out
    assert len(tool_env.installs) == 1, out
    base = next(a for a in tool_env.installs[0] if a.startswith("lobster-ai["))
    assert "vector-search" in base, tool_env.installs[0]
    assert "Install vector dependencies" not in out
