"""The bridge's Go UI runs in its own session; resizes are passed on until close()."""

from __future__ import annotations

import types

from lobster.ui.bridge import go_tui_bridge as gb
from lobster.ui.bridge.protocol import PROTOCOL_VERSION, MessageType, ProtocolMessage


def test_the_bridge_forwards_resizes_until_it_closes(monkeypatch):
    events = []
    proc = types.SimpleNamespace(pid=4242, stderr=None, poll=lambda: 0)

    def forward(child):
        events.append(("forward", child))
        return lambda: events.append(("stop", child))

    handshake = ProtocolMessage(
        type=MessageType.HANDSHAKE.value,
        payload={"protocol_version": PROTOCOL_VERSION},
    )
    monkeypatch.setattr(gb.subprocess, "Popen", lambda cmd, **kwargs: proc)
    monkeypatch.setattr(gb, "forward_resizes", forward)
    monkeypatch.setattr(gb.GoTUIBridge, "recv_event", lambda self, timeout: handshake)

    bridge = gb.GoTUIBridge("/bin/lobster-tui")
    bridge.start()
    assert events == [("forward", proc)]

    bridge.close()
    assert events == [("forward", proc), ("stop", proc)]
