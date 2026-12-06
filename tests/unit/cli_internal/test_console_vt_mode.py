"""Windows: Lobster turns on VT processing so the console shows colours, not codes.

Classic conhost (PowerShell 5.1, cmd.exe) leaves it off unless the program turns
it on; Rich writes ANSI and never does, so `lobster --version` printed
"←[1;36m1.3←[0m".
"""

from __future__ import annotations

import pytest

from lobster.cli_internal import process_group as pg

VT = pg.ENABLE_VIRTUAL_TERMINAL_PROCESSING


class FakeKernel32:
    """Console modes per std handle; a missing std handle is not a console."""

    def __init__(self, modes, refuse=False):
        self.modes = dict(modes)
        self.refuse = refuse
        self.set_calls = []

    def GetStdHandle(self, std):
        return 100 - std if std in self.modes else 0

    def GetConsoleMode(self, handle, mode_ref):
        std = 100 - handle
        if std not in self.modes:
            return 0
        mode_ref._obj.value = self.modes[std]
        return 1

    def SetConsoleMode(self, handle, mode):
        self.set_calls.append((100 - handle, mode))
        if self.refuse:
            return 0
        self.modes[100 - handle] = mode
        return 1


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(pg.sys, "platform", "win32")


def test_vt_mode_is_turned_on_for_stdout_and_stderr(windows, monkeypatch):
    kernel32 = FakeKernel32({-11: 0x3, -12: 0x3})
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    assert pg.enable_vt_output() is True
    assert kernel32.modes == {-11: 0x3 | VT, -12: 0x3 | VT}


def test_a_console_that_has_it_already_is_left_alone(windows, monkeypatch):
    kernel32 = FakeKernel32({-11: 0x3 | VT, -12: 0x3 | VT})
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    assert pg.enable_vt_output() is True
    assert kernel32.set_calls == []


def test_redirected_output_needs_nothing(windows, monkeypatch):
    kernel32 = FakeKernel32({})
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    assert pg.enable_vt_output() is True
    assert kernel32.set_calls == []


def test_a_console_that_refuses_reports_false(windows, monkeypatch):
    kernel32 = FakeKernel32({-11: 0x3}, refuse=True)
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    assert pg.enable_vt_output() is False


def test_no_console_api_reports_false(windows, monkeypatch):
    def missing():
        raise OSError("no kernel32")

    monkeypatch.setattr(pg, "_kernel32", missing)
    assert pg.enable_vt_output() is False


def test_posix_needs_nothing(monkeypatch):
    monkeypatch.setattr(pg.sys, "platform", "linux")

    def untouched():
        raise AssertionError("POSIX has no console modes")

    monkeypatch.setattr(pg, "_kernel32", untouched)
    assert pg.enable_vt_output() is True
