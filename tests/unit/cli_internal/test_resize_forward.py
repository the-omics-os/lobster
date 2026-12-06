"""The Go UI runs in its own session, so the parent passes window resizes on to it.

Without the forward, SIGWINCH reaches only the Python parent and the UI keeps
the width it started with on macOS and Linux. Windows reports resizes as
console input events and needs nothing.
"""

from __future__ import annotations

import os
import signal
import sys
import types

import pytest

from lobster.cli_internal import process_group as pg

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="SIGWINCH is POSIX")


@pytest.fixture
def winch_handler():
    """Put the test process's own SIGWINCH handler back afterwards."""
    previous = signal.getsignal(signal.SIGWINCH)
    yield
    signal.signal(signal.SIGWINCH, previous)


def test_a_resize_reaches_the_child_group_until_the_forward_stops(
    monkeypatch, winch_handler
):
    sent = []
    monkeypatch.setattr(pg.os, "getpgid", lambda pid: pid + 1)
    monkeypatch.setattr(pg.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    earlier = []
    signal.signal(signal.SIGWINCH, lambda *_: earlier.append("earlier"))

    stop = pg.forward_resizes(types.SimpleNamespace(pid=4242))
    signal.raise_signal(signal.SIGWINCH)
    assert sent == [(4243, signal.SIGWINCH)]

    stop()
    signal.raise_signal(signal.SIGWINCH)
    assert sent == [(4243, signal.SIGWINCH)]
    assert earlier == ["earlier"]


def test_a_child_that_has_exited_is_skipped(monkeypatch, winch_handler):
    def gone(_pid):
        raise ProcessLookupError

    monkeypatch.setattr(pg.os, "getpgid", gone)
    stop = pg.forward_resizes(types.SimpleNamespace(pid=4242))
    signal.raise_signal(signal.SIGWINCH)
    stop()


def test_windows_installs_no_handler(monkeypatch, winch_handler):
    monkeypatch.setattr(pg.sys, "platform", "win32")
    before = signal.getsignal(signal.SIGWINCH)
    stop = pg.forward_resizes(types.SimpleNamespace(pid=4242))
    assert signal.getsignal(signal.SIGWINCH) is before
    stop()


def test_chat_forwards_while_the_ui_runs_and_stops_when_it_ends(monkeypatch):
    import lobster.cli_internal.go_tui_launcher as launcher

    events = []
    proc = types.SimpleNamespace(pid=4242, wait=lambda timeout=None: 1)

    class Bridge:
        def __init__(self, _proc, writer_fd, reader_fd):
            self.fds = (writer_fd, reader_fd)

        def recv_event(self, timeout):
            events.append("handshake wait")
            return None

        def close(self):
            for fd in self.fds:
                os.close(fd)

    def forward(child):
        events.append(("forward", child))
        return lambda: events.append(("stop", child))

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda cmd, **kwargs: proc)
    monkeypatch.setattr(launcher, "_LightBridge", Bridge)
    monkeypatch.setattr(launcher, "forward_resizes", forward)

    with pytest.raises(RuntimeError, match="handshake"):
        launcher.launch_go_tui_chat("/bin/lobster-tui")
    assert events[:2] == [("forward", proc), "handshake wait"]
    assert events[-1] == ("stop", proc)
