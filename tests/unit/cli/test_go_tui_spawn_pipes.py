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
    assert all(_closed(fd) for fd in opened)


def test_no_pipe_is_open_when_the_child_env_fails(spawn, monkeypatch):
    """Windows makes the child ends inheritable: none may outlive a failed start."""
    _seen, opened = spawn

    def boom(*args, **kwargs):
        raise FileNotFoundError("cwd is gone")

    monkeypatch.setattr(launcher, "_prepare_go_tui_chat_env", boom)
    with pytest.raises(FileNotFoundError):
        launcher.launch_go_tui_chat("/bin/lobster-tui")
    assert all(_closed(fd) for fd in opened)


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
    """``poll`` can lag a child that is still exiting; ``wait`` cannot."""

    def __init__(self, code):
        self.code = code

    def poll(self):
        return None

    def wait(self, timeout=None):
        if self.code is None:
            raise subprocess.TimeoutExpired("lobster-tui", timeout)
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


def test_chat_restores_the_console_modes_saved_before_the_spawn(monkeypatch):
    """A TUI killed after a failed start leaves the console raw on Windows."""
    order = []
    monkeypatch.setattr(launcher, "protocol_pipe_args", lambda fds: (["3", "4"], {}))
    monkeypatch.setattr(launcher, "new_group_popen_kwargs", lambda: {})
    monkeypatch.setattr(
        launcher, "save_console_modes", lambda: order.append("save") or "modes"
    )
    monkeypatch.setattr(
        launcher, "restore_console_modes", lambda saved: order.append(saved)
    )

    def popen(cmd, **kw):
        order.append("spawn")
        return _ExitedProc(2)

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher, "_LightBridge", _NoHandshakeBridge)
    with pytest.raises(RuntimeError):
        launcher.launch_go_tui_chat("/bin/lobster-tui")
    assert order == ["save", "spawn", "modes"]


@pytest.mark.parametrize("outcome", ["interrupt", "timeout", "success"])
def test_init_wizard_restores_the_console_modes(monkeypatch, outcome):
    import json
    from pathlib import Path

    from lobster.ui.bridge import go_tui_bridge

    order = []
    monkeypatch.setattr(
        go_tui_bridge, "save_console_modes", lambda: order.append("save") or "modes"
    )
    monkeypatch.setattr(
        go_tui_bridge, "restore_console_modes", lambda saved: order.append(saved)
    )

    def run(argv, **kwargs):
        order.append("run")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, 0.1)
        if outcome == "interrupt":
            raise KeyboardInterrupt
        Path(argv[argv.index("--result-file") + 1]).write_text(
            json.dumps({"cancelled": True})
        )
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(go_tui_bridge.subprocess, "run", run)
    try:
        go_tui_bridge.run_init_wizard("/synthetic/lobster-tui", timeout=0.1)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        assert outcome != "success"
    assert order == ["save", "run", "modes"]


def test_quarantine_swaps_python_stdio_on_windows(monkeypatch):
    """Console stdio writes to a NUL fd can raise on Windows; print() must not."""

    class WindowsOs(types.ModuleType):
        name = "nt"

        def __getattr__(self, attr):
            return getattr(os, attr)

    monkeypatch.setattr(launcher, "os", WindowsOs("os"))
    before = (sys.stdout, sys.stderr)
    quarantine = launcher._PythonTerminalQuarantine.activate()
    try:
        assert sys.stdout is not before[0] and sys.stderr is not before[1]
        print("hidden")
        print("hidden", file=sys.stderr)
        sink = sys.stdout
    finally:
        quarantine.restore()
    assert (sys.stdout, sys.stderr) == before
    # A logging handler made during the session keeps the sink: it must
    # still accept writes after the session.
    print("after", file=sink)


def test_quarantine_closes_the_sink_when_it_cannot_start(monkeypatch):
    class WindowsOs(types.ModuleType):
        name = "nt"

        def __getattr__(self, attr):
            return getattr(os, attr)

        def dup2(self, *args):
            raise OSError("dup2 failed")

    sinks = []

    def fake_open(*args, **kwargs):
        sinks.append(open(*args, **kwargs))
        return sinks[-1]

    monkeypatch.setattr(launcher, "os", WindowsOs("os"))
    monkeypatch.setattr(launcher, "open", fake_open, raising=False)
    before = (sys.stdout, sys.stderr)
    with pytest.raises(OSError, match="dup2 failed"):
        launcher._PythonTerminalQuarantine.activate()
    assert (sys.stdout, sys.stderr) == before
    assert len(sinks) == 1 and sinks[0].closed


@pytest.mark.skipif(os.name == "nt", reason="POSIX behaviour")
def test_quarantine_keeps_python_stdio_on_posix():
    before = (sys.stdout, sys.stderr)
    quarantine = launcher._PythonTerminalQuarantine.activate()
    try:
        assert (sys.stdout, sys.stderr) == before
    finally:
        quarantine.restore()
