"""The lines shown to a user or host that has no provider setup yet."""

import json
import os
import subprocess  # nosec B404 # runs this interpreter with a fixed argv
import sys
from pathlib import Path

from lobster.cli_internal import provider_hint

# Windows quotes with list2cmdline, everything else with shlex.
q = provider_hint.quote


def test_a_provider_is_listed_when_all_its_key_variables_are_set():
    env = {
        "OPENAI_API_KEY": "sk-x",
        "AWS_BEDROCK_ACCESS_KEY": "a",
        "NEBIUS_API_KEY": "",
    }
    assert provider_hint.providers_with_keys(env) == ["openai"]
    assert provider_hint.suggested_lines("/w/study", env, command="/x/lobster") == [
        "/x/lobster init /w/study --provider openai"
    ]
    assert provider_hint.suggested_lines(
        "/w/study", env, command="/x/lobster", extra=["--model", "m 1"]
    ) == [f"/x/lobster init /w/study --provider openai --model {q('m 1')}"]


def test_without_any_key_the_terminal_form_is_given():
    lines = provider_hint.suggested_lines("/w/study", {}, command="/x/lobster")
    assert lines[0] == "In a terminal: /x/lobster init /w/study"
    assert lines[1] == (
        "Without a terminal: /x/lobster init /w/study --provider <provider>"
    )
    assert lines[2] == "Options: /x/lobster init --help"


def test_the_refusal_says_where_the_key_goes_without_a_terminal():
    text = provider_hint.no_setup_message(
        "/w/study", {}, command="/x/lobster", extra=["--model", "m1"]
    )
    assert "/x/lobster init /w/study --provider <provider> --model m1" in text
    assert os.path.join("/w/study", ".env") in text
    assert "anthropic ANTHROPIC_API_KEY" in text
    assert "NAME=<the key>" in text


def test_the_new_refusal_lines_are_in_both_chinese_catalogs():
    root = Path(provider_hint.__file__).resolve().parents[2]
    for catalog in (
        root / "lobster" / "i18n" / "phrases.zh.json",
        root / "lobster-tui" / "internal" / "i18n" / "catalogs" / "phrases.zh.json",
    ):
        phrases = json.loads(catalog.read_text(encoding="utf-8"))
        for english in (provider_hint.NO_TERMINAL_LINE, provider_hint.KEY_GOES_IN):
            assert english in phrases, (catalog, english)


def test_the_refusal_is_chinese_in_a_chinese_ui(monkeypatch):
    import lobster.i18n as i18n

    monkeypatch.setattr(i18n, "_LANG", "zh")
    text = provider_hint.no_setup_message("/w/study", {}, command="/x/lobster")
    phrases = i18n._phrases()
    assert phrases[provider_hint.NO_TERMINAL_LINE].split("{")[0] in text
    assert phrases[provider_hint.KEY_GOES_IN].split("{")[0] in text


def test_the_default_command_is_the_running_executable(monkeypatch):
    monkeypatch.setattr(provider_hint, "lobster_path", lambda: "/opt/a b/lobster")
    line = provider_hint.command_line("init", provider_hint.Placeholder("<folder>"))
    assert line == f"{q('/opt/a b/lobster')} init <folder>"


def test_every_caller_value_is_quoted_even_when_it_looks_like_a_placeholder():
    line = provider_hint.command_line(
        "init", "d", "--model", "<a;touch X", command="/x/lobster"
    )
    assert line == f"/x/lobster init d --model {q('<a;touch X')}"
    assert q("<a;touch X") != "<a;touch X"
    if os.name == "nt":  # list2cmdline leaves an argument without spaces bare
        assert q("m 1") == '"m 1"'
    else:
        assert q("m 1") == "'m 1'"
        assert q("<folder>") != "<folder>"


def test_the_message_starts_with_the_code_and_never_holds_a_value():
    env = {"OLLAMA_API_KEY": "secret-value-77"}
    text = provider_hint.no_setup_message("/w/study", env)
    assert text.startswith(f"{provider_hint.NO_SETUP_CODE}:")
    assert "OLLAMA_API_KEY is set in the environment for ollama-cloud" in text
    assert "secret-value-77" not in text


def test_the_helper_pulls_in_no_engine():
    code = (
        "import sys; from lobster.cli_internal import provider_hint as p; "
        "p.no_setup_message('/w', {}); "
        "bad=[m for m in ('langchain','langchain_core','langgraph','anndata','scanpy') if m in sys.modules]; "
        "print(bad)"
    )
    out = subprocess.run(  # nosec B603 # fixed argv: this interpreter and a literal script
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


def test_mcp_overview_binds_the_same_lobster_path():
    """One body, bound on both modules: unpatched, they return the same path."""
    from lobster.cli_internal import mcp_overview

    assert mcp_overview._lobster_path is provider_hint.lobster_path
    assert mcp_overview._lobster_path() == provider_hint.lobster_path()


def test_each_module_can_be_patched_alone(monkeypatch):
    """The tests that patch mcp_overview and those that patch provider_hint stay independent."""
    from lobster.cli_internal import mcp_overview

    monkeypatch.setattr(mcp_overview, "_lobster_path", lambda: "/one/lobster")
    monkeypatch.setattr(provider_hint, "lobster_path", lambda: "/two/lobster")

    assert mcp_overview._lobster_path() == "/one/lobster"
    assert provider_hint.lobster_path() == "/two/lobster"
