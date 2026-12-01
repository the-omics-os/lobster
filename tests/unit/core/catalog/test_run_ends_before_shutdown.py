"""Every way a session or command ends, its catalog run ends before Python's exit.

On an S3 LaminDB instance the connect and the end of a run go through aiobotocore,
which schedules each request with ``run_in_executor``. Once Python's exit has
begun, ``concurrent.futures`` refuses new work ("cannot schedule new futures after
interpreter shutdown"): a run ended from ``atexit`` lost its environment, its step
log and the cloud SQLite push, and a short command lost its whole run.

Each scenario runs the real CLI in a child process that really exits, with the real
factory and ThreadedCatalog around an engine that stands in for LaminCatalog: its
connect and its end make the executor call aiobotocore makes. Only the model, the
user's typing and (for the Go TUI) the terminal program are stood in for.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess  # nosec B404 # scenarios run as child processes
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX signals; Windows has no SIGTERM handler"
)

CHILD = textwrap.dedent("""
    import asyncio, json, os, signal, sys, time
    from pathlib import Path
    from types import SimpleNamespace
    signal.signal(signal.SIGINT, signal.default_int_handler)  # even if inherited ignored

    OUT, HOW, WS = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])

    def executor_call():
        # What aiobotocore does for each S3 request.
        async def request():
            return await asyncio.get_running_loop().run_in_executor(None, lambda: "ok")
        try:
            return asyncio.run(request())
        except RuntimeError as exc:
            return str(exc)

    class Engine:
        # Stands in for LaminCatalog on an S3 instance.
        def __init__(self, workspace, instance=None):
            time.sleep(float(os.environ.get("CONNECT_S", "0")))
            self.connect = executor_call()
        def begin_run(self, session):
            pass
        def end_run(self, status, report_path=None, environment_path=None, reason=None):
            OUT.write_text(json.dumps(
                {"connect": self.connect, "status": status, "end": executor_call()}
            ))

    from lobster.core.catalog import factory, thread
    factory._load_engine = lambda: Engine
    if os.environ.get("EXIT_BUDGET_S"):
        thread.AT_EXIT_TIMEOUT_S = float(os.environ["EXIT_BUDGET_S"])

    class Client:
        # The session's catalog run begun as AgentClient begins it.
        callbacks = []
        session_id = "s1"
        workspace_path = WS
        def __init__(self):
            self.data_manager = SimpleNamespace(catalog=None)
            self.data_manager.attach_catalog = (
                lambda catalog: setattr(self.data_manager, "catalog", catalog)
            )
            factory.begin_session_run(self.data_manager, WS, "s1")
        def query(self, question, stream=False):
            if HOW == "query-fails":
                return {"success": False, "error": "no answer"}
            if HOW == "query-raises":
                raise RuntimeError("the model is gone")
            if HOW in ("query-ctrl-c", "query-sigterm"):
                print("ready", flush=True)
                time.sleep(30)  # a model call that never answers
            return {"success": True, "response": "an answer"}
        def get_token_usage(self):
            return None
        def _save_session_json(self):
            pass

    from lobster import cli
    if HOW.startswith("query"):
        from lobster.cli_internal.commands.heavy import query_commands
        query_commands.init_client = lambda *a, **k: Client()
        query_commands.validate_startup_or_raise_startup_diagnostic = lambda **k: None
        argv = ["query", "--no-stream", "hello"]
    elif HOW == "command":
        argv = ["command", "files", "--workspace", str(WS)]  # the real CommandClient
    elif HOW == "chat-classic":
        import io
        from rich.console import Console
        from lobster.cli_internal.commands.heavy import chat_commands
        for name, value in {
            "setup_logging": lambda *a, **k: None,
            "validate_startup_or_raise_startup_diagnostic": lambda *a, **k: None,
            "display_welcome": lambda *a, **k: None,
            "display_goodbye": lambda *a, **k: None,
            "init_client_with_animation": lambda *a, **k: Client(),
            "_show_workspace_prompt": lambda client: None,
            "get_user_input_with_editing": lambda prompt, _client=None: "/exit",
            "_maybe_print_timings": lambda *a, **k: None,
            "check_for_missing_slash_command": lambda text: None,
            "console": Console(file=io.StringIO()),
        }.items():
            setattr(chat_commands, name, value)
        chat_commands.Confirm.ask = lambda *a, **k: True  # "exit?" yes
        argv = ["chat", "--classic", "--workspace", str(WS)]
    elif HOW == "chat-go":
        from lobster.cli_internal import go_tui_launcher
        cli._ensure_go_chat_tty = lambda ui_mode: None  # stdin is not a terminal
        cli._should_try_go_chat_ui = lambda *a: True
        cli._preflight_provider_check = lambda **k: None
        cli._resolve_go_chat_binary = lambda ui_mode: os.environ["FAKE_TUI"]
        go_tui_launcher._open_session_client = lambda bridge, **k: Client()
        argv = ["chat", "--ui", "go", "--workspace", str(WS)]
    cli.app(argv)
    """)

# The terminal program, as the Go TUI speaks the protocol: the handshake, then a
# quit as /exit sends it once the session is ready.
FAKE_TUI = textwrap.dedent("""
    import json, os, sys
    argv = sys.argv
    reader = os.fdopen(int(argv[argv.index("--proto-fd-in") + 1]), "r")
    writer = os.fdopen(int(argv[argv.index("--proto-fd-out") + 1]), "w")
    def send(kind, payload=None):
        writer.write(json.dumps({"version": 1, "type": kind, "payload": payload or {}}) + "\\n")
        writer.flush()
    send("handshake", {"protocol_version": 1, "client_version": "test"})
    for line in reader:
        if json.loads(line).get("type") == "ready":
            send("quit")
            break
    for line in reader:  # until Python closes its end
        pass
    """)


def _start(tmp_path, how, connect_s=0.0, **extra):
    out, ws, home = tmp_path / "end.json", tmp_path / "ws", tmp_path / "home"
    ws.mkdir()
    home.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOBSTER_", "LAMIN", "AWS_"))
    }
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        PYTHONPATH=str(REPO),
        LOBSTER_LAMIN="1",
        LOBSTER_LAMIN_INSTANCE="anonymous/s3-standin",
        CONNECT_S=str(connect_s),
        HTTPS_PROXY="http://127.0.0.1:9",
        HTTP_PROXY="http://127.0.0.1:9",
        NO_PROXY="127.0.0.1,localhost",
        # Wide enough that a warning is not wrapped around the log's source column
        # (CI has no terminal: 80 columns).
        COLUMNS="200",
        **extra,
    )
    if how == "chat-go":
        fake = tmp_path / "lobster-tui"
        fake.write_text(f"#!{sys.executable}\n" + FAKE_TUI)
        fake.chmod(0o755)
        env["FAKE_TUI"] = str(fake)
    proc = subprocess.Popen(  # nosec B603 # fixed interpreter and test code, no shell
        [sys.executable, "-c", CHILD, str(out), how, str(ws)],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, out


def _finish(proc, out, timeout=120):
    output, _ = proc.communicate(timeout=timeout)
    end = json.loads(out.read_text()) if out.exists() else None
    return proc.returncode, end, output


def _run(tmp_path, how, connect_s=0.0, **extra):
    return _finish(*_start(tmp_path, how, connect_s, **extra))


def _signalled(tmp_path, how, signum):
    proc, out = _start(tmp_path, how)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:  # the model call has begun
        line = proc.stdout.readline()
        if line.strip() == "ready" or not line:
            break
    proc.send_signal(signum)
    return _finish(proc, out)


@pytest.mark.parametrize(
    "how, code, status",
    [
        ("query", 0, "completed"),
        ("query-fails", 1, "errored"),
        ("query-raises", 1, "errored"),
        ("chat-classic", 0, "completed"),
        pytest.param(
            "chat-go",
            0,
            "completed",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="the stand-in terminal program is a script; Windows CI starts "
                "the real binary in test_tui_protocol_pipes.py",
            ),
        ),
    ],
)
def test_a_session_or_query_run_ends_before_the_exit(tmp_path, how, code, status):
    returncode, end, output = _run(tmp_path, how)
    assert returncode == code, output[-3000:]
    assert end == {"connect": "ok", "status": status, "end": "ok"}, output[-3000:]


def test_a_short_command_run_ends_after_a_connect_slower_than_the_command(tmp_path):
    # `lobster command files` was done before the catalog had connected.
    returncode, end, output = _run(tmp_path, "command", connect_s=1.5)
    assert returncode == 0, output[-3000:]
    assert end == {"connect": "ok", "status": "completed", "end": "ok"}, output[-3000:]


def test_a_run_lost_to_a_connect_slower_than_the_exit_budget_says_so(tmp_path):
    # The run's begin and end wait behind the connect and die with the process.
    returncode, end, output = _run(tmp_path, "command", connect_s=60, EXIT_BUDGET_S="1")
    assert returncode == 0, output[-3000:]
    assert end is None
    text = " ".join(output.split())
    assert "the catalog had not connected when Lobster exited" in text, output[
        -3000:
    ]
    assert "this run is not recorded" in text


@POSIX_ONLY
@pytest.mark.parametrize(
    "signum, code",
    [(signal.SIGINT, 130), (signal.SIGTERM, 143)],
    ids=["ctrl-c", "sigterm"],
)
def test_a_query_stopped_mid_answer_ends_its_run_before_the_exit(
    tmp_path, signum, code
):
    how = "query-ctrl-c" if signum == signal.SIGINT else "query-sigterm"
    returncode, end, output = _signalled(tmp_path, how, signum)
    assert returncode == code, output[-3000:]
    assert end == {"connect": "ok", "status": "aborted", "end": "ok"}, output[-3000:]
