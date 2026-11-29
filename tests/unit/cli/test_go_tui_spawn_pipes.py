"""`lobster chat` spawns the Go TUI with its protocol pipes on every platform.

POSIX passes the two child-side fds with ``pass_fds``; Windows rejects
``pass_fds`` and gets the pipe HANDLEs through ``STARTUPINFO``. Either way the
parent closes its copies of the child ends, also when the spawn fails.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
import types

import pytest

import lobster.cli_internal.go_tui_launcher as launcher
from lobster.cli_internal import process_group as pg


class SpawnStopped(Exception):
    pass


@pytest.fixture
def spawn(monkeypatch):
    """Record the Popen call and stop there; track the fds the launcher opens."""
    seen = {}
    opened = []
    real_pipe = os.pipe

    def pipe():
        r, w = real_pipe()
        opened.extend([r, w])
        return r, w

    def popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        raise SpawnStopped

    monkeypatch.setattr(launcher.os, "pipe", pipe)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    yield seen, opened
    for fd in opened:
        try:
            os.close(fd)
        except OSError:
            pass


def _launch():
    with pytest.raises(SpawnStopped):
        launcher.launch_go_tui_chat("/bin/lobster-tui")


def _closed(fd):
    try:
        os.fstat(fd)
    except OSError:
        return True
    return False


def test_posix_spawn_is_unchanged(spawn, monkeypatch):
    seen, opened = spawn
    monkeypatch.setattr(pg.sys, "platform", "linux")
    _launch()
    p2g_r, _p2g_w, _g2p_r, g2p_w = opened
    assert seen["cmd"][:6] == [
        "/bin/lobster-tui",
        "chat",
        "--proto-fd-in",
        str(p2g_r),
        "--proto-fd-out",
        str(g2p_w),
    ]
    assert seen["kwargs"]["pass_fds"] == (p2g_r, g2p_w)
    assert seen["kwargs"]["preexec_fn"] is os.setsid


def test_windows_spawn_passes_handles_not_fds(spawn, monkeypatch):
    seen, opened = spawn
    monkeypatch.setattr(pg.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    monkeypatch.setattr(
        subprocess,
        "STARTUPINFO",
        lambda lpAttributeList=None: types.SimpleNamespace(
            lpAttributeList=lpAttributeList
        ),
        raising=False,
    )
    monkeypatch.setitem(
        sys.modules, "msvcrt", types.SimpleNamespace(get_osfhandle=lambda fd: fd + 1000)
    )
    monkeypatch.setattr(
        pg.os, "set_handle_inheritable", lambda h, flag: None, raising=False
    )
    _launch()
    p2g_r, _p2g_w, _g2p_r, g2p_w = opened
    assert seen["cmd"][2:6] == [
        "--proto-fd-in",
        str(p2g_r + 1000),
        "--proto-fd-out",
        str(g2p_w + 1000),
    ]
    kwargs = seen["kwargs"]
    assert "pass_fds" not in kwargs and "preexec_fn" not in kwargs
    assert kwargs["creationflags"] == 0x200
    assert kwargs["close_fds"] is True
    assert kwargs["startupinfo"].lpAttributeList == {
        "handle_list": [p2g_r + 1000, g2p_w + 1000]
    }


def test_child_ends_are_closed_when_the_spawn_fails(spawn, monkeypatch):
    _seen, opened = spawn
    monkeypatch.setattr(pg.sys, "platform", "linux")
    _launch()
    p2g_r, p2g_w, g2p_r, g2p_w = opened
    assert _closed(p2g_r) and _closed(g2p_w)


def test_bridge_spawn_uses_the_same_pipe_args(monkeypatch):
    """GoTUIBridge.start hands its pipes over the same way as lobster chat."""
    from lobster.ui.bridge import go_tui_bridge

    seen = {}

    def popen(cmd, **kwargs):
        seen["cmd"], seen["kwargs"] = cmd, kwargs
        raise OSError("stop")

    monkeypatch.setattr(go_tui_bridge.subprocess, "Popen", popen)
    monkeypatch.setattr(
        go_tui_bridge,
        "protocol_pipe_args",
        lambda fds: (["H1", "H2"], {"close_fds": True, "startupinfo": "S"}),
    )
    with pytest.raises(go_tui_bridge.BridgeError):
        go_tui_bridge.GoTUIBridge("/bin/lobster-tui").start()
    assert seen["cmd"][1:6] == ["chat", "--proto-fd-in", "H1", "--proto-fd-out", "H2"]
    assert seen["kwargs"]["startupinfo"] == "S"
    assert "pass_fds" not in seen["kwargs"]


class _NoHandshakeBridge:
    timeouts = []

    def __init__(self, proc, writer_fd, reader_fd):
        os.close(writer_fd)
        os.close(reader_fd)

    def recv_event(self, *, timeout=None):
        self.timeouts.append(timeout)
        return None

    def close(self):
        pass


class _ExitedProc:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


@pytest.mark.parametrize(
    ("windows", "code", "wait_s", "message"),
    [
        (False, None, 5.0, "did not receive handshake within 5 seconds"),
        (True, None, 15.0, "did not receive handshake within 15 seconds"),
        (True, 3, 15.0, "lobster-tui exited with code 3"),
    ],
)
def test_handshake_wait_and_failure_reason(monkeypatch, windows, code, wait_s, message):
    """Windows scans a new .exe on first start; an exited TUI says so."""
    import types as _types

    class WindowsOs(_types.ModuleType):
        name = "nt"

        def __getattr__(self, attr):
            return getattr(os, attr)

    _NoHandshakeBridge.timeouts = []
    if windows:
        monkeypatch.setattr(launcher, "os", WindowsOs("os"))
    monkeypatch.setattr(launcher, "protocol_pipe_args", lambda fds: (["3", "4"], {}))
    monkeypatch.setattr(launcher, "new_group_popen_kwargs", lambda: {})
    monkeypatch.setattr(
        launcher.subprocess, "Popen", lambda cmd, **kw: _ExitedProc(code)
    )
    monkeypatch.setattr(launcher, "_LightBridge", _NoHandshakeBridge)
    with pytest.raises(RuntimeError, match=message):
        launcher.launch_go_tui_chat("/bin/lobster-tui")
    assert _NoHandshakeBridge.timeouts == [wait_s]
