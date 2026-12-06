"""Go TUI child process-group handling on POSIX and Windows."""

from __future__ import annotations

import os
import signal
import subprocess  # nosec B404

import pytest

from lobster.cli_internal import process_group as pg


class FakeProc:
    pid = 4321

    def __init__(self):
        self.calls = []

    def send_signal(self, sig):
        self.calls.append(("send_signal", sig))

    def kill(self):
        self.calls.append(("kill",))


@pytest.fixture
def posix(monkeypatch):
    monkeypatch.setattr(pg.sys, "platform", "linux")
    sent = []
    monkeypatch.setattr(pg.os, "getpgid", lambda pid: pid + 1)
    monkeypatch.setattr(pg.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    return sent


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(pg.sys, "platform", "win32")
    # Windows-only constants are absent on POSIX hosts.
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", 1, raising=False)

    def no_killpg(*_):
        raise AssertionError("os.killpg on Windows")

    monkeypatch.setattr(pg.os, "killpg", no_killpg)


def test_posix_starts_new_session(posix):
    assert pg.new_group_popen_kwargs() == {"preexec_fn": os.setsid}


def test_posix_signals_whole_group(posix):
    proc = FakeProc()
    pg.signal_group(proc)
    pg.signal_group(proc, force=True)
    assert posix == [(4322, signal.SIGTERM), (4322, signal.SIGKILL)]
    assert proc.calls == []


def test_windows_starts_new_process_group(windows):
    assert pg.new_group_popen_kwargs() == {"creationflags": 0x200}


def test_windows_breaks_then_kills(windows):
    proc = FakeProc()
    pg.signal_group(proc)
    pg.signal_group(proc, force=True)
    assert proc.calls == [("send_signal", 1), ("kill",)]


# --- protocol pipes: pass_fds on POSIX, inherited HANDLEs on Windows -------


def test_posix_protocol_pipes_pass_the_fds(posix):
    assert pg.protocol_pipe_args((5, 6)) == (["5", "6"], {"pass_fds": (5, 6)})


class FakeStartupInfo:
    def __init__(self, lpAttributeList=None):
        self.lpAttributeList = lpAttributeList


@pytest.fixture
def windows_handles(windows, monkeypatch):
    import sys
    import types

    inheritable = []
    msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: fd + 1000)
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setattr(
        pg.os,
        "set_handle_inheritable",
        lambda h, flag: inheritable.append((h, flag)),
        raising=False,
    )
    monkeypatch.setattr(subprocess, "STARTUPINFO", FakeStartupInfo, raising=False)
    return inheritable


def test_windows_protocol_pipes_inherit_the_handles(windows_handles):
    values, kwargs = pg.protocol_pipe_args((5, 6))

    # Go's os.NewFile takes the HANDLE on Windows; a CRT fd number means
    # nothing to the child.
    assert values == ["1005", "1006"]
    assert windows_handles == [(1005, True), (1006, True)]
    assert "pass_fds" not in kwargs
    assert kwargs["close_fds"] is True
    assert kwargs["startupinfo"].lpAttributeList == {"handle_list": [1005, 1006]}


class FakeKernel32:
    """Console modes per std handle; handle 0 means no console."""

    def __init__(self, modes):
        self.modes = dict(modes)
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
        self.modes[100 - handle] = mode
        return 1


def test_posix_has_no_console_modes(posix):
    assert pg.save_console_modes() is None
    pg.restore_console_modes(None)


def test_windows_console_modes_come_back_after_a_killed_child(windows, monkeypatch):
    """A killed TUI skips its own restore; the parent puts the modes back."""
    kernel32 = FakeKernel32({-10: 0x1F7, -11: 0x3})
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    saved = pg.save_console_modes()
    kernel32.modes = {-10: 0x200, -11: 0x7}  # raw VT input, as a killed TUI leaves it
    pg.restore_console_modes(saved)
    assert kernel32.modes == {-10: 0x1F7, -11: 0x3}


def test_windows_without_a_console_saves_nothing(windows, monkeypatch):
    kernel32 = FakeKernel32({})
    monkeypatch.setattr(pg, "_kernel32", lambda: kernel32)
    saved = pg.save_console_modes()
    pg.restore_console_modes(saved)
    assert saved == {}
    assert kernel32.set_calls == []


@pytest.mark.skipif(os.name != "nt", reason="real Windows console API")
def test_console_modes_on_real_windows():
    saved = pg.save_console_modes()
    assert isinstance(saved, dict)
    pg.restore_console_modes(saved)
