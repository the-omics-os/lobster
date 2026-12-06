"""On Windows the Go TUI is found and launched like on POSIX.

The protocol pipes reach the child as inherited HANDLEs on Windows
(``process_group.protocol_pipe_args``), so neither finder refuses Windows,
the launcher looks for ``lobster-tui.exe``, and a missing binary is reported
the same way on every platform. POSIX discovery must stay as it was.
"""

import os
import stat
import sys
import types

import pytest
import typer

import lobster.cli as cli
import lobster.cli_internal.commands.heavy.init_commands as init_module
import lobster.cli_internal.go_tui_launcher as launcher
import lobster.ui.bridge.binary_finder as binary_finder
from lobster.cli_internal.go_tui_launcher import find_tui_binary_fast
from lobster.ui.bridge.binary_finder import find_tui_binary

FINDERS = [find_tui_binary, find_tui_binary_fast]


class WindowsOs(types.ModuleType):
    """``os`` as the code under test sees it on Windows.

    Patching ``os.name`` itself would make pathlib build WindowsPath, which
    POSIX cannot instantiate, so only the modules under test get this.
    """

    name = "nt"

    def __getattr__(self, attr):
        return getattr(os, attr)


def _executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def tui_binary(tmp_path, monkeypatch):
    binary = _executable(tmp_path / "lobster-tui")
    monkeypatch.setenv("LOBSTER_TUI_BINARY", str(binary))
    return binary


def _on_windows(monkeypatch, call):
    with monkeypatch.context() as patched:
        for module in (launcher, binary_finder, cli, init_module):
            patched.setattr(module, "os", WindowsOs("os"))
        return call()


@pytest.mark.parametrize("finder", FINDERS)
def test_windows_finder_returns_the_binary(finder, tui_binary, monkeypatch, capsys):
    assert _on_windows(monkeypatch, finder) == str(tui_binary.resolve())
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("finder", FINDERS)
def test_posix_finder_is_unchanged(finder, tui_binary, capsys):
    assert finder() == str(tui_binary.resolve())
    assert capsys.readouterr() == ("", "")


def test_windows_launcher_finds_the_cached_exe(tmp_path, monkeypatch):
    monkeypatch.delenv("LOBSTER_TUI_BINARY", raising=False)
    monkeypatch.setitem(sys.modules, "lobster_ai_tui", None)  # no wheel
    monkeypatch.setattr(launcher.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(launcher, "is_compatible", lambda path: True)
    exe = _executable(tmp_path / ".cache" / "lobster" / "bin" / "lobster-tui.exe")
    _executable(tmp_path / ".cache" / "lobster" / "bin" / "lobster-tui")

    assert _on_windows(monkeypatch, find_tui_binary_fast) == str(exe)


def _chat(ui_mode):
    return cli._maybe_launch_go_chat_ui(
        ui_mode=ui_mode,
        workspace=None,
        session_id=None,
        reasoning=False,
        verbose=False,
        debug=False,
        profile_timings=None,
        provider=None,
        model=None,
        no_intro=False,
        stream=True,
    )


@pytest.fixture
def no_binary(monkeypatch):
    monkeypatch.setattr(launcher, "find_tui_binary_fast", lambda: None)
    monkeypatch.setattr(cli, "_ensure_go_chat_tty", lambda ui_mode: None)
    monkeypatch.setattr(cli, "_should_try_go_chat_ui", lambda *args: True)


def test_windows_chat_ui_go_without_binary_names_the_install(
    no_binary, monkeypatch, capsys
):
    with pytest.raises(typer.Exit) as exc:
        _on_windows(monkeypatch, lambda: _chat("go"))
    assert exc.value.exit_code == 1
    assert "Go TUI binary not found" in capsys.readouterr().err


def test_windows_chat_auto_without_binary_notes_the_install(
    no_binary, monkeypatch, capsys
):
    assert _on_windows(monkeypatch, lambda: _chat("auto")) is False
    assert "Go TUI not found, using classic mode" in capsys.readouterr().err


def test_windows_init_ui_go_without_binary_exits(tmp_path, monkeypatch):
    from lobster.cli_internal.commands.heavy.init_commands import init_impl

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    monkeypatch.setattr(
        "sys.stdin", type("FakeTTY", (), {"isatty": lambda self: True})()
    )
    monkeypatch.setattr("lobster.ui.bridge.binary_finder.find_tui_binary", lambda: None)

    def init():
        return init_impl(
            global_config=False,
            force=True,
            non_interactive=False,
            anthropic_key=None,
            bedrock_access_key=None,
            bedrock_secret_key=None,
            use_ollama=False,
            ollama_model=None,
            gemini_key=None,
            openai_key=None,
            profile=None,
            ncbi_key=None,
            cloud_key=None,
            cloud_endpoint=None,
            skip_ssl_test=False,
            ssl_verify=None,
            ssl_cert_path=None,
            agents=None,
            preset=None,
            auto_agents=False,
            agents_description=None,
            skip_docling=False,
            install_docling=False,
            install_vector_search=False,
            skip_extras=True,
            ui_mode="go",
        )

    with pytest.raises(typer.Exit) as exc:
        _on_windows(monkeypatch, init)
    assert exc.value.exit_code == 1
