"""The real lobster-tui binary receives its protocol pipes and sends the handshake.

This runs the spawn that ``lobster chat`` uses (``protocol_pipe_args``) against
the real binary: ``pass_fds`` on POSIX, inherited HANDLEs on Windows. The Go
side sends the handshake before it opens the terminal, so no console is needed;
the child is stopped right after it. Skipped when no binary is built.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404
from pathlib import Path

import pytest

from lobster.cli_internal.go_tui_launcher import (
    _SUPPORTED_PROTOCOL_VERSIONS,
    _LightBridge,
)
from lobster.cli_internal.process_group import (
    new_group_popen_kwargs,
    protocol_pipe_args,
    signal_group,
)

REPO = Path(__file__).resolve().parents[2]
NAME = "lobster-tui.exe" if os.name == "nt" else "lobster-tui"
# Windows Defender scans a new .exe on its first start.
HANDSHAKE_S = 30.0


def _binary():
    override = os.environ.get("LOBSTER_TUI_BINARY")
    if override:
        return Path(override)
    try:
        from lobster_ai_tui import get_binary_path

        return get_binary_path()
    except (ImportError, FileNotFoundError):
        pass
    dev = REPO / "lobster-tui" / NAME
    return dev if dev.is_file() else None


@pytest.fixture
def tui_binary():
    path = _binary()
    if path is None or not path.is_file():
        pytest.skip(
            "lobster-tui not built: cd lobster-tui && go build -o lobster-tui ./cmd/lobster-tui"
        )
    return str(path)


def test_handshake_arrives_over_the_protocol_pipes(tui_binary):
    p2g_r, p2g_w = os.pipe()
    g2p_r, g2p_w = os.pipe()
    (proto_in, proto_out), pipe_kwargs = protocol_pipe_args((p2g_r, g2p_w))
    try:
        proc = subprocess.Popen(  # nosec B603
            [
                tui_binary,
                "chat",
                "--proto-fd-in",
                proto_in,
                "--proto-fd-out",
                proto_out,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            **pipe_kwargs,
            **new_group_popen_kwargs(),
        )
    finally:
        os.close(p2g_r)
        os.close(g2p_w)
    bridge = _LightBridge(proc, p2g_w, g2p_r)
    try:
        handshake = bridge.recv_event(timeout=HANDSHAKE_S)
        exited = proc.poll()
        assert (
            handshake is not None
        ), f"no handshake within {HANDSHAKE_S:.0f} s; child exit code {exited}"
        assert handshake.get("type") == "handshake"
        assert handshake["payload"]["protocol_version"] in _SUPPORTED_PROTOCOL_VERSIONS
    finally:
        try:
            signal_group(proc, force=True)
        except OSError:
            proc.kill()
        proc.wait(timeout=10)
        bridge.close()
