"""Windows without the Visual C++ runtime: one line with Microsoft's link, at init and chat.

A clean Windows lacks MSVCP140.dll; Numba then fails and the single-cell agents
do not load. GitHub's Windows runners include the runtime, so only a mocked
load can show the missing case.
"""

from __future__ import annotations

import os

import pytest
import typer

from lobster.cli_internal import windows_runtime as wr
from lobster.i18n import use_lang


class FakeConsole:
    def __init__(self):
        self.lines = []

    def print(self, *args, **kwargs):
        self.lines.append(args[0])


@pytest.fixture
def no_runtime(monkeypatch):
    def load(name):
        assert name == "msvcp140.dll"
        raise OSError("[WinError 126] The specified module could not be found")

    monkeypatch.setattr(wr.sys, "platform", "win32")
    monkeypatch.setattr(wr.ctypes, "CDLL", load)


def test_a_missing_runtime_prints_one_line_with_the_link(no_runtime):
    console = FakeConsole()
    wr.warn_if_vc_runtime_missing(console)
    assert console.lines == [
        "The Microsoft Visual C++ Redistributable (x64) is not installed, so the"
        " single-cell agents cannot load. Install it from"
        " https://aka.ms/vc14/vc_redist.x64.exe and start Lobster again."
    ]


def test_the_line_has_a_chinese_version(no_runtime):
    with use_lang("zh"):
        message = wr.vc_runtime_message()
    assert "Visual C++" in message
    assert wr.VC_REDIST_URL in message
    assert "单细胞" in message


def test_an_installed_runtime_prints_nothing(monkeypatch):
    monkeypatch.setattr(wr.sys, "platform", "win32")
    monkeypatch.setattr(wr.ctypes, "CDLL", lambda name: object())
    console = FakeConsole()
    wr.warn_if_vc_runtime_missing(console)
    assert console.lines == []


def test_other_systems_do_not_look(monkeypatch):
    def load(name):
        raise AssertionError("only Windows needs the runtime")

    monkeypatch.setattr(wr.sys, "platform", "darwin")
    monkeypatch.setattr(wr.ctypes, "CDLL", load)
    assert wr.vc_runtime_message() is None


@pytest.mark.skipif(os.name != "nt", reason="real Windows DLL search")
def test_the_ci_windows_runner_has_the_runtime():
    assert wr.missing_vc_runtime() is False


class Stop(Exception):
    pass


def test_chat_checks_before_the_startup_checks(monkeypatch):
    from lobster.cli_internal.commands.heavy import chat_commands as chat

    calls = []
    monkeypatch.setattr(chat, "setup_logging", lambda level: None)
    monkeypatch.setattr(
        chat, "warn_if_vc_runtime_missing", lambda console: calls.append("vc")
    )

    def validate(**kwargs):
        calls.append("validate")
        raise Stop

    monkeypatch.setattr(chat, "validate_startup_or_raise_startup_diagnostic", validate)
    with pytest.raises(Stop):
        chat.chat_impl(
            workspace=None,
            session_id=None,
            reasoning=False,
            verbose=False,
            debug=False,
            profile_timings=None,
            provider=None,
            model=None,
            stream=True,
        )
    assert calls == ["vc", "validate"]


def test_init_checks_first(monkeypatch):
    from lobster.cli_internal.commands.heavy import init_commands as init

    calls = []
    monkeypatch.setattr(
        init, "warn_if_vc_runtime_missing", lambda console: calls.append("vc")
    )
    with pytest.raises(typer.Exit):
        init.init_impl(ui_mode="not-a-mode")
    assert calls == ["vc"]
