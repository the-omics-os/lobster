"""`lobster init` installs into the Python that runs Lobster, and says so when it fails.

Without an activated venv, a bare `uv pip install` stops with "No virtual
environment found", yet the wizard still ended with "Next: run lobster chat".
"""

import subprocess  # nosec B404 # only CalledProcessError and CompletedProcess, for fakes
import sys

import pytest
from rich.console import Console

from lobster.cli_internal.commands.heavy import init_commands
from lobster.cli_internal.commands.light import agent_commands
from tests.unit.cli.test_init_project import _init_impl, dirs  # noqa: F401


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch):
    monkeypatch.setattr("lobster.core.uv_tool_env.is_uv_tool_env", lambda: False)
    monkeypatch.setattr(agent_commands, "_find_local_package", lambda _pkg: None)
    monkeypatch.setattr("shutil.which", lambda _name: "/bin/uv")
    monkeypatch.setattr(agent_commands, "FAILED_INSTALLS", [], raising=False)


def test_install_targets_the_running_interpreter(monkeypatch):
    calls = []

    def _run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)

    ok, _ = agent_commands._uv_pip_install("chromadb>=1.0.0")

    assert ok
    assert calls == [
        ["/bin/uv", "pip", "install", "--python", sys.executable, "chromadb>=1.0.0"]
    ]


def test_another_activated_venv_is_not_the_target(monkeypatch, tmp_path):
    # uv honours VIRTUAL_ENV (and a parent .venv) unless --python names the
    # interpreter; the package must land where this Lobster runs.
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "other-venv"))
    calls = []

    def _run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)

    agent_commands._uv_pip_install("lobster-genomics")

    assert calls[0][3:5] == ["--python", sys.executable]
    assert str(tmp_path) not in " ".join(calls[0])


def test_a_failed_install_is_reported_instead_of_next_chat(monkeypatch, tmp_path):
    def _run(cmd, **_kwargs):
        raise subprocess.CalledProcessError(2, cmd, stderr="No virtual environment")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    ok, _ = agent_commands._uv_pip_install("lobster-research")
    init_commands._print_init_summary({"provider": "omics-os"}, tmp_path)

    text = console.export_text()
    assert not ok
    assert "lobster-research" in text
    assert "--python" in text and sys.executable in text
    assert "Next: run lobster chat" not in text


def test_a_clean_run_still_points_to_chat(monkeypatch, tmp_path):
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    init_commands._print_init_summary({"provider": "omics-os"}, tmp_path)

    assert "Next: run lobster chat" in console.export_text()
    assert init_commands._failed_install_lines() == []


@pytest.mark.parametrize(
    ("version", "spec"), [("1.3.0", "~=1.3.0"), ("1.3.2+c09f12bb5", "~=1.3.0")]
)
def test_agent_packages_install_at_lobsters_own_minor_version(
    monkeypatch, version, spec
):
    calls = []

    def _run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)
    monkeypatch.setattr("lobster.version.__version__", version)

    agent_commands._uv_pip_install("lobster-research")
    agent_commands._uv_pip_install("chromadb>=1.0.0")

    assert calls[0][-1] == f"lobster-research{spec}"
    assert calls[1][-1] == "chromadb>=1.0.0"


def test_the_vector_hint_keeps_the_extra_in_the_command(monkeypatch):
    # Rich read "[vector-search]" as markup and printed `uv pip install 'lobster-ai'`.
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    init_commands._print_vector_backend_unavailable()

    text = console.export_text()
    assert "uv pip install --python " in text
    assert "'lobster-ai[vector-search]'" in text


def test_uninstall_targets_the_running_interpreter(monkeypatch):
    calls = []

    def _run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)

    agent_commands._uv_pip_uninstall("lobster-research")

    assert calls[0][:5] == ["/bin/uv", "pip", "uninstall", "--python", sys.executable]


@pytest.mark.parametrize(
    ("uv", "installer"),
    [("/bin/uv", "uv pip install --python"), (None, "-m pip install")],
)
def test_a_failed_provider_install_gives_one_hint_for_the_installer_used(
    monkeypatch, tmp_path, uv, installer
):
    """It said "uv pip install" at once and "python -m pip install" in the summary."""

    def _run(cmd, **_kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="offline")

    monkeypatch.setattr("shutil.which", lambda _name: uv)
    monkeypatch.setattr(agent_commands.subprocess, "run", _run)
    monkeypatch.setitem(init_commands._PROVIDER_IMPORT_NAMES, "ollama", "no_such_mod")
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    assert not init_commands._ensure_provider_installed("ollama")
    init_commands._print_init_summary({"provider": "ollama"}, tmp_path)

    text = console.export_text()
    hints = [line for line in text.splitlines() if "pip install" in line]
    assert len(hints) == 1, hints
    assert installer in hints[0]


def test_a_failed_provider_install_in_a_uv_tool_env_keeps_its_hint(monkeypatch):
    # No uv pip install runs there, so the summary has no failed line to give.
    monkeypatch.setattr("lobster.core.uv_tool_env.is_uv_tool_env", lambda: True)
    monkeypatch.setattr(
        "lobster.core.uv_tool_env.build_tool_install_command",
        lambda **kw: ["uv", "tool", "install", "lobster-ai", "--with", "pkg"],
    )
    monkeypatch.setitem(init_commands._PROVIDER_IMPORT_NAMES, "ollama", "no_such_mod")
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    assert not init_commands._ensure_provider_installed("ollama")
    assert "Run manually: uv tool install" in console.export_text()
    assert init_commands._failed_install_lines() == []


@pytest.mark.parametrize("global_config", [False, True])
def test_non_interactive_init_gives_the_one_hint_in_both_modes(
    dirs, monkeypatch, global_config  # noqa: F811
):
    def _run(cmd, **_kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="offline")

    monkeypatch.setattr(agent_commands.subprocess, "run", _run)
    monkeypatch.setitem(init_commands._PROVIDER_IMPORT_NAMES, "ollama", "no_such_mod")
    console = Console(width=300, record=True)
    monkeypatch.setattr(init_commands, "console", console)

    _init_impl(
        None if global_config else dirs / "study",
        global_config=global_config,
        non_interactive=True,
        use_ollama=True,
        skip_extras=False,
        skip_ssl_test=True,
        skip_docling=True,
    )

    text = console.export_text()
    hints = [line for line in text.splitlines() if "pip install" in line]
    assert len(hints) == 1, text
    assert "langchain-ollama" in hints[0]
