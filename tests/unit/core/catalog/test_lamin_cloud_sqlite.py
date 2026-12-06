"""A named LaminDB instance whose SQLite database is kept in its cloud storage.

LaminDB keeps such a database as a file next to the instance's files. A connect
downloads it, works on the copy and locks the cloud file; what is written reaches the
instance only when the copy is uploaded again (what ``lamin disconnect`` does). Lobster
sends it back itself when a session (or a replay) ends, and releases the lock when it
only read.

No such instance can be made offline (one on S3 is registered on Lamin's servers), so
the tests stand in for it: a local instance that, once connected, reads as cloud
SQLite, works on its own file as the downloaded copy, and has the upload and the lock
replaced by recorders. What is tested is when Lobster uploads and unlocks; the live
check against lamin.ai is in the release evidence. Every scenario runs in its own
process, because LaminDB keeps process-wide settings, and every network attempt other
than to 127.0.0.1 fails the test.
"""

import importlib.util
import inspect
import json
import os
import subprocess  # nosec B404 # scenarios run as child processes
import sys
import textwrap

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        any(importlib.util.find_spec(n) is None for n in ("lamindb_setup", "lamindb")),
        reason="needs the lamin extra",
    ),
]

PRELUDE = textwrap.dedent("""
    import json, os, sys
    from pathlib import Path
    NET = []
    def _hook(event, args):
        if event == "socket.connect":
            addr = args[1]
            if isinstance(addr, (str, bytes)) or (
                isinstance(addr, tuple) and addr and addr[0] in ("127.0.0.1", "::1")
            ):
                return
            NET.append(f"connect {addr!r}")
            raise OSError("network blocked in test")
    sys.addaudithook(_hook)
    def emit(**kw):
        kw["net"] = NET
        print("RESULT " + json.dumps(kw, default=str), flush=True)
    CALLS = Path(os.environ["CALLS"])
    def calls():
        return [json.loads(l) for l in CALLS.read_text().splitlines()] if CALLS.exists() else []
    """)

# After the real connect, the instance reads as cloud SQLite whose downloaded copy is the
# file the connection uses; the upload and the lock are recorded in CALLS.
CLOUD_SQLITE = textwrap.dedent("""
    import lamindb_setup
    from lamindb_setup.core._settings_instance import InstanceSettings
    def _log(**kw):
        with CALLS.open("a") as f:
            f.write(json.dumps(kw) + "\\n")
    def _executor_call():  # what aiobotocore does for each S3 request
        import asyncio
        async def request():
            return await asyncio.get_running_loop().run_in_executor(None, lambda: "ok")
        try:
            return asyncio.run(request())
        except RuntimeError as exc:
            return str(exc)
    class _Locker:
        def lock(self):
            _log(call="lock")
        def unlock(self):
            if os.environ.get("UNLOCK_ON_S3"):
                _log(call="unlock", s3=_executor_call())
            else:
                _log(call="unlock")
    def _push(self, unlock_cloud_sqlite=True):
        import lamindb as ln
        run = ln.Run.filter(name="s1").first()
        _log(call="push", unlock=unlock_cloud_sqlite,
             finished=bool(run and run.finished_at), report=bool(run and run.report_id))
        if os.environ.get("PUSH_FAILS"):
            raise OSError("upload refused")
    _connect = lamindb_setup.connect
    def _connect_cloud_sqlite(*args, **kwargs):
        _connect(*args, **kwargs)
        InstanceSettings._is_cloud_sqlite = property(lambda self: True)
        if os.environ.get("DB_ELSEWHERE"):
            # a local database whose default storage moved to the cloud: LaminDB's
            # downloaded copy would be a cache file the connection never opened
            InstanceSettings._sqlite_file_local = property(
                lambda self: Path(os.environ["HOME"]) / "cache" / "bucket" / "lamin.db")
        else:
            InstanceSettings._sqlite_file_local = property(
                lambda self: Path(str(self.storage.root)) / ".lamindb" / "lamin.db")
        InstanceSettings._cloud_sqlite_locker = property(lambda self: _Locker())
        if os.environ.get("NO_PUSH_API"):
            del InstanceSettings._update_cloud_sqlite_file
        else:
            InstanceSettings._update_cloud_sqlite_file = _push
    lamindb_setup.connect = _connect_cloud_sqlite
    """)

SESSION = textwrap.dedent("""
    from lobster.core.catalog.lamin import LaminCatalog
    from lobster.core.catalog.port import SessionInfo
    ws = Path(os.environ["WS"]); (ws / "data").mkdir(parents=True, exist_ok=True)
    x = ws / "data" / "x.csv"; x.write_text("x\\n1\\n")
    eng = LaminCatalog(ws, instance="anonymous/csq")
    eng.begin_run(SessionInfo("s1", ws, "0.0.0"))
    eng.register_artifact(x, key="data/x.csv", kind="dataset", otype=None,
                          description="d", meta={})
    before_end = calls()
    log = ws / "provenance.jsonl"; log.write_text('{"step": 1}\\n')
    eng.end_run("completed", report_path=log)
""")


def _env(tmp_path, **extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LAMIN", "LOBSTER_LAMIN"))
    }
    env.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "LOBSTER_LAMIN": "1",
            "WS": str(tmp_path / "ws"),
            "CALLS": str(tmp_path / "calls.jsonl"),
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    env.update(extra)
    return env


def _run(code, env, cwd, *, cloud=True):
    cwd.mkdir(exist_ok=True)
    script = PRELUDE + (CLOUD_SQLITE if cloud else "") + textwrap.dedent(code)
    proc = subprocess.run(  # nosec B603 # fixed interpreter and test code, no shell
        [sys.executable, "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(lines[-1].removeprefix("RESULT "))
    result["stderr"] = proc.stderr
    with open(env["CALLS"], "a+") as f:  # what was uploaded or unlocked, exit included
        f.seek(0)
        result["calls_after_exit"] = [
            json.loads(line) for line in f.read().splitlines()
        ]
    return result


@pytest.fixture
def instance(tmp_path):
    """A local named instance anonymous/csq; returns its env and a working folder."""
    env = _env(tmp_path)
    made = _run(
        """
        import lamindb_setup as ls
        ls.init(storage=str(Path(os.environ["HOME"]) / "csq"), name="csq")
        emit(slug=ls.settings.instance.slug)
        """,
        env,
        tmp_path / "cwd",
        cloud=False,
    )
    assert (made["slug"], made["net"]) == ("anonymous/csq", [])
    return env, tmp_path / "cwd"


def test_the_end_of_a_session_sends_its_records_back_once_and_unlocks(instance):
    env, cwd = instance
    r = _run(SESSION + "emit(before_end=before_end, after_end=calls())", env, cwd)
    assert r["net"] == []
    assert r["before_end"] == []  # nothing is sent while the session runs
    pushes = [c for c in r["after_end"] if c["call"] == "push"]
    # one upload, after the run's end and its step log are in the database, and it unlocks
    assert pushes == [
        {"call": "push", "unlock": True, "finished": True, "report": True}
    ]
    assert [c for c in r["calls_after_exit"] if c["call"] == "push"] == pushes
    assert "lamin disconnect" not in r["stderr"]


def test_a_database_that_is_not_the_downloaded_copy_is_never_uploaded(instance):
    env, cwd = instance
    # A local instance whose default storage moved to the cloud reads as cloud SQLite
    # to LaminDB, but its database stays where it was.
    r = _run(SESSION + "emit()", {**env, "DB_ELSEWHERE": "1"}, cwd)
    assert r["calls_after_exit"] == []
    assert "lamin disconnect" not in r["stderr"]
    plain = _run(
        SESSION + "emit()", env, cwd, cloud=False
    )  # an ordinary local instance
    assert plain["calls_after_exit"] == []


@pytest.mark.parametrize("problem", ["PUSH_FAILS", "NO_PUSH_API"])
def test_records_that_could_not_be_sent_say_how_to_send_them(instance, problem):
    env, cwd = instance
    r = _run(SESSION + "emit()", {**env, problem: "1"}, cwd)
    said = [line for line in r["stderr"].splitlines() if "lamin disconnect" in line]
    assert len(said) == 1 and "anonymous/csq" in said[0], r["stderr"][-2000:]


def test_reading_only_releases_the_lock_at_exit_and_uploads_nothing(instance):
    env, cwd = instance
    r = _run(
        """
        from lobster.cli_internal.commands.light.lamin_commands import _open
        ws = Path(os.environ["WS"]); ws.mkdir(parents=True, exist_ok=True)
        eng = _open(ws, instance="anonymous/csq")
        status = eng.status()
        emit(during=calls())
        """,
        env,
        cwd,
    )
    assert r["during"] == []
    assert r["calls_after_exit"] == [{"call": "unlock"}]


@pytest.mark.parametrize("command", [["status"], ["ls"], ["ls", "--runs"]])
def test_a_lamin_command_unlocks_before_the_exit(instance, command):
    """On S3 the unlock is a request like any other: from atexit it failed, and the
    instance stayed locked to this user with no message."""
    env, cwd = instance
    r = _run(
        f"""
        import atexit
        atexit.register(lambda: emit())  # registered first: runs after every other hook
        ws = Path(os.environ["WS"]); ws.mkdir(parents=True, exist_ok=True)
        from lobster.cli import app
        app(["lamin", *{command!r}, "--workspace", str(ws)])
        """,
        {**env, "LOBSTER_LAMIN_INSTANCE": "anonymous/csq", "UNLOCK_ON_S3": "1"},
        cwd,
    )
    assert r["net"] == []
    assert r["calls_after_exit"] == [{"call": "unlock", "s3": "ok"}], r["stderr"][
        -2000:
    ]


def test_use_warns_when_the_instance_is_not_set_up_here(instance):
    """A typo in `lobster lamin use` was accepted in silence: nothing was recorded."""
    env, cwd = instance
    r = _run(
        """
        import contextlib, io
        from typer.testing import CliRunner
        from lobster.cli_internal.commands.light.lamin_commands import lamin_app
        ws = Path(os.environ["WS"]); ws.mkdir(parents=True, exist_ok=True)
        out = {}
        for slug in ("anonymous/csq-typo", "anonymous/csq"):
            result = CliRunner().invoke(lamin_app, ["use", slug, "-w", str(ws)])
            out[slug] = [result.exit_code, result.output]
        emit(out=out)
        """,
        env,
        cwd,
        cloud=False,
    )
    assert r["net"] == []
    code, said = r["out"]["anonymous/csq-typo"]
    said = " ".join(said.split())
    assert code == 0
    assert (
        "the LaminDB instance anonymous/csq-typo is not set up on this machine" in said
    )
    assert "run `lamin connect anonymous/csq-typo` first" in said
    assert "nothing is recorded" in said
    code, said = r["out"]["anonymous/csq"]
    assert code == 0 and "not set up" not in said


def test_a_session_whose_upload_outlasts_the_exit_says_its_records_stay_here(instance):
    env, cwd = instance
    r = _run(
        """
        import time
        from lobster.core.catalog import factory, thread
        from lobster.core.catalog.port import SessionInfo
        from lamindb_setup.core._settings_instance import InstanceSettings
        thread.AT_EXIT_TIMEOUT_S = 1.0
        ws = Path(os.environ["WS"]); (ws / "data").mkdir(parents=True, exist_ok=True)
        os.environ["LOBSTER_LAMIN_INSTANCE"] = "anonymous/csq"
        cat = factory.get_catalog(ws)
        cat.begin_run(SessionInfo("s1", ws, "0.0.0"))
        cat.status()  # the engine is built and connected
        def _slow_push(self, unlock_cloud_sqlite=True):
            time.sleep(6)
        InstanceSettings._update_cloud_sqlite_file = _slow_push
        cat.set_end_status("completed")
        cat.end_at_exit()
        emit()
        """,
        env,
        cwd,
    )
    said = [line for line in r["stderr"].splitlines() if "lamin disconnect" in line]
    assert len(said) == 1 and "anonymous/csq" in said[0], r["stderr"][-2000:]


def test_the_lamindb_calls_used_exist_in_the_installed_lamindb_setup():
    """Guards the private upload call ``_update_cloud_sqlite_file(unlock_cloud_sqlite=...)``.

    ``lamindb_setup`` has no public API for this upload, so Lobster calls the private
    ``_update_cloud_sqlite_file(..., unlock_cloud_sqlite=...)``. This test fails if
    the installed ``lamindb_setup`` changes or removes it.
    """
    from lamindb_setup.core._settings_instance import InstanceSettings

    push = getattr(InstanceSettings, "_update_cloud_sqlite_file")
    assert "unlock_cloud_sqlite" in inspect.signature(push).parameters
    for name in ("_is_cloud_sqlite", "_sqlite_file_local", "_cloud_sqlite_locker"):
        assert isinstance(
            inspect.getattr_static(InstanceSettings, name), property
        ), name


def test_the_lamin_extra_allows_only_the_checked_lamindb_versions():
    """The ``lamin`` extra admits only LaminDB versions whose private calls were checked.

    Widening the range admits a ``lamindb_setup`` nobody has checked for the private
    upload call above. Before changing the pin here, run this file against the newly
    allowed versions.
    """
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    pins = {
        r.name: str(r.specifier)
        for r in map(Requirement, requires("lobster-ai") or [])
        if r.marker is not None and r.marker.evaluate({"extra": "lamin"})
    }
    assert pins.get("lamindb-core") == "<2.13,>=2.12.2", pins
