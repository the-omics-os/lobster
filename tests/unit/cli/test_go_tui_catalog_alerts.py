"""The Go TUI shows the catalog's warnings.

While the Go TUI runs, Python's own terminal output is held back, so a catalog
that could not start, or the notice of which instance a session records to,
never reached the user: a chat on a mistyped instance recorded nothing and said
nothing. The real ``lobster chat`` runs in a child process with the real factory
and ThreadedCatalog; the engine that fails to connect and the terminal program
(which notes every message it gets) are stood in for.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 # the chat runs as a child process
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        sys.platform == "win32",
        reason="the stand-in terminal program is a script; Windows CI starts the "
        "real binary in test_tui_protocol_pipes.py",
    ),
]

REPO = Path(__file__).resolve().parents[3]

CHILD = textwrap.dedent("""
    import os, sys
    from pathlib import Path
    from types import SimpleNamespace

    WS = Path(sys.argv[1])

    class Engine:
        # Stands in for LaminCatalog on an instance that is not set up here.
        def __init__(self, workspace, instance=None):
            raise RuntimeError(f"the LaminDB instance {instance} is not set up here")

    from lobster.core.catalog import factory
    factory._load_engine = lambda: Engine

    def open_client(bridge, **kwargs):
        data_manager = SimpleNamespace(catalog=None)
        data_manager.attach_catalog = lambda c: setattr(data_manager, "catalog", c)
        factory.begin_session_run(data_manager, WS, "s1")
        data_manager.catalog.status()  # the worker has tried to connect
        return SimpleNamespace(session_id="s1", data_manager=data_manager)

    from lobster import cli
    from lobster.cli_internal import go_tui_launcher
    cli._ensure_go_chat_tty = lambda ui_mode: None  # stdin is not a terminal
    cli._should_try_go_chat_ui = lambda *a: True
    cli._preflight_provider_check = lambda **k: None
    cli._resolve_go_chat_binary = lambda ui_mode: os.environ["FAKE_TUI"]
    go_tui_launcher._open_session_client = open_client
    cli.app(["chat", "--ui", "go", "--workspace", str(WS)])
    """)

# The terminal program: the handshake, a note of every message, a quit once ready.
FAKE_TUI = textwrap.dedent("""
    import json, os, sys
    argv = sys.argv
    reader = os.fdopen(int(argv[argv.index("--proto-fd-in") + 1]), "r")
    writer = os.fdopen(int(argv[argv.index("--proto-fd-out") + 1]), "w")
    notes = open(os.environ["TUI_GOT"], "a")
    def send(kind, payload=None):
        writer.write(json.dumps({"version": 1, "type": kind, "payload": payload or {}}) + "\\n")
        writer.flush()
    send("handshake", {"protocol_version": 1, "client_version": "test"})
    quit_sent = False
    for line in reader:
        notes.write(line)
        notes.flush()
        if json.loads(line).get("type") == "ready" and not quit_sent:
            send("quit")
            quit_sent = True
    """)


def test_the_go_tui_shows_why_a_session_is_not_recorded(tmp_path):
    ws, home, got = tmp_path / "ws", tmp_path / "home", tmp_path / "tui_got.jsonl"
    ws.mkdir()
    home.mkdir()
    fake = tmp_path / "lobster-tui"
    fake.write_text(f"#!{sys.executable}\n" + FAKE_TUI)
    fake.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOBSTER_", "LAMIN", "AWS_"))
    }
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        PYTHONPATH=str(REPO),
        LOBSTER_LAMIN="1",
        LOBSTER_LAMIN_INSTANCE="lab/typo",
        FAKE_TUI=str(fake),
        TUI_GOT=str(got),
        HTTPS_PROXY="http://127.0.0.1:9",
        HTTP_PROXY="http://127.0.0.1:9",
        NO_PROXY="127.0.0.1,localhost",
    )
    proc = subprocess.run(  # nosec B603 # fixed interpreter and test code, no shell
        [sys.executable, "-c", CHILD, str(ws)],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    messages = [json.loads(line) for line in got.read_text().splitlines()]
    alerts = [
        " ".join(m["payload"]["message"].split())
        for m in messages
        if m["type"] == "alert" and m["payload"].get("level") == "warning"
    ]
    assert any("records this session in the instance 'lab/typo'" in a for a in alerts)
    assert any(
        "the catalog could not start" in a
        and "lab/typo is not set up here" in a
        and "Nothing more is recorded in this session" in a
        for a in alerts
    ), alerts
