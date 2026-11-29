"""A named LaminDB instance whose storage is on S3, recorded offline.

LaminDB connects to an instance with S3 storage through Lamin's servers, which no
test may reach. The tests stand in for that connect: the instance is a local one with
a storage location in a bucket on a local S3 server (moto), and once connected, its
default storage is switched to that bucket, as a connect to a cloud instance leaves
it. Lobster's own work after the connect is what is tested here. Every network
attempt other than to 127.0.0.1 is refused and logged, and each test asserts the log
is empty. As in test_lamin_engine.py, every scenario runs in its own process,
because LaminDB keeps process-wide settings.
"""

import hashlib
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 # scenarios run as child processes
import sys
import textwrap
import uuid

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        any(
            importlib.util.find_spec(name) is None
            for name in ("lamindb_setup", "lamindb", "s3fs", "moto", "flask")
        ),
        reason="needs the lamin extra, s3fs and moto[server]",
    ),
]

PRELUDE = textwrap.dedent("""
    import json, os, sys
    NET = []
    _LOCAL = ("127.0.0.1", "::1", "localhost")
    def _hook(event, args):
        if event == "socket.connect":
            addr = args[1]
            if isinstance(addr, (str, bytes)) or (
                isinstance(addr, tuple) and addr and addr[0] in _LOCAL
            ):
                return
            NET.append(f"connect {addr!r}")
            raise OSError("network blocked in test")
        if event in ("socket.getaddrinfo", "socket.gethostbyname"):
            host = args[0] if args else None
            if host in (None, *_LOCAL):
                return
            NET.append(f"{event} {host!r}")
            raise OSError("network blocked in test")
    sys.addaudithook(_hook)
    def emit(**kw):
        kw["net"] = NET
        print("RESULT " + json.dumps(kw, default=str), flush=True)
    """)

CLOUD = textwrap.dedent("""
    import lamindb_setup
    _connect = lamindb_setup.connect
    def _connect_cloud(*args, **kwargs):  # stands in for a connect through the hub
        _connect(*args, **kwargs)
        lamindb_setup.settings.instance._is_on_hub = False
        import lamindb as ln
        ln.settings.storage = os.environ["S3_ROOT"]
    lamindb_setup.connect = _connect_cloud
    """)

SETUP = """
    import lamindb_setup as ls
    ls.init(storage=os.environ["LOCAL_ROOT"], name=os.environ["INSTANCE"])
    ls.settings.instance._is_on_hub = False  # anonymous and local: never on the hub
    import lamindb as ln
    ln.Storage(root=os.environ["S3_ROOT"]).save()
    emit(slug=ls.settings.instance.slug)
"""


@pytest.fixture(scope="module")
def s3():
    import boto3
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    endpoint = f"http://{host}:{port}"
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",  # nosec B106 # the local S3 server's test key
        region_name="us-east-1",
    )
    yield endpoint, client
    server.stop()


def _env(tmp_path, endpoint, extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LAMIN", "LOBSTER_LAMIN", "AWS_"))
    }
    env.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "LOBSTER_LAMIN": "1",
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",  # nosec B105 # the local S3 server's test key
            "AWS_DEFAULT_REGION": "us-east-1",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    env.update(extra)
    return env


def _run(code, env, cwd, *, cloud=True, timeout=240):
    cwd.mkdir(exist_ok=True)
    script = PRELUDE + (CLOUD if cloud else "") + textwrap.dedent(code)
    proc = subprocess.run(  # nosec B603 # fixed interpreter and test code, no shell
        [sys.executable, "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(lines[-1].removeprefix("RESULT "))
    result["stderr"] = proc.stderr
    return result


@pytest.fixture
def cloud(s3, tmp_path):
    """A local instance with a storage location in a fresh bucket; returns its env."""
    endpoint, client = s3
    bucket = f"lobster-{uuid.uuid4().hex[:12]}"
    client.create_bucket(Bucket=bucket)
    env = _env(
        tmp_path,
        endpoint,
        {
            "LOCAL_ROOT": str(tmp_path / "local"),
            "INSTANCE": "cloud",
            "S3_ROOT": f"s3://{bucket}/inst?endpoint_url={endpoint}",
            "WS": str(tmp_path / "ws"),
            "LOBSTER_LAMIN_INSTANCE": "anonymous/cloud",
        },
    )
    made = _run(SETUP, env, tmp_path / "cwd", cloud=False)
    assert (made["slug"], made["net"]) == ("anonymous/cloud", [])

    def objects():
        listed = client.list_objects_v2(Bucket=bucket).get("Contents", [])
        return sorted(o["Key"] for o in listed)

    return env, tmp_path / "cwd", objects, client, bucket


SAVE = """
    from pathlib import Path
    from lobster.core.catalog.lamin import LaminCatalog, _sha256
    from lobster.core.catalog.port import SessionInfo
    ws = Path(os.environ["WS"])
    (ws / "data").mkdir(parents=True, exist_ok=True)
    x = ws / "data" / "x.csv"
    eng = LaminCatalog(ws, instance="anonymous/cloud")
    eng.begin_run(SessionInfo("s1", ws, "0.0.0"))
    kw = dict(key="data/x.csv", kind="dataset", otype=None, description="d", meta={})
    def save(text):
        x.write_text(text)
        r = eng.register_artifact(x, **kw)
        return None if r is None else [r.version, r.existing, str(r.path), _sha256(x)]
"""


def _script(*pieces):
    """Test code from pieces, each dedented on its own (SAVE and a test's body)."""
    return "".join(textwrap.dedent(piece) for piece in pieces)


def test_a_save_uploads_one_object_and_records_it(cloud):
    env, cwd, objects, _, bucket = cloud
    r = _run(
        _script(
            SAVE,
            """
        ref = save("x\\n1\\n")
        rows = [[a.key, str(a.path)] for a in eng.ln.Artifact.filter(key="data/x.csv")]
        emit(ref=ref, rows=rows)
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    version, existing, path, digest = r["ref"]
    assert (version, existing) == ("0000", False)
    assert re.fullmatch(
        rf"s3://{bucket}/inst/lobster/lobster-ws-[0-9a-f]{{6}}/data/x\.csv/{digest}\.csv",
        path,
    )
    assert r["rows"] == [["data/x.csv", path]]
    assert [k for k in objects() if "/data/x.csv/" in k] == [
        path.removeprefix(f"s3://{bucket}/")
    ]


def test_the_same_bytes_add_nothing_and_changed_bytes_add_one(cloud):
    env, cwd, objects, _, _ = cloud
    r = _run(
        _script(
            SAVE,
            """
        refs = [save(t) for t in ("x\\n1\\n", "x\\n1\\n", "x\\n2\\n")]
        emit(refs=[ref[:2] for ref in refs],
             records=eng.ln.Artifact.filter(key="data/x.csv").count())
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    assert r["refs"] == [["0000", False], ["0000", True], ["0001", False]]
    assert r["records"] == 2
    assert len([k for k in objects() if "/data/x.csv/" in k]) == 2


def test_a_deleted_object_is_put_back_by_the_next_save(cloud):
    env, cwd, objects, client, bucket = cloud
    r = _run(
        _script(
            SAVE,
            """
        first = save("x\\n1\\n")
        a = eng.ln.Artifact.get(key="data/x.csv")
        a.path.unlink()
        gone = a.path.exists()
        again = save("x\\n1\\n")
        emit(first=first, again=again, gone=gone, back=a.path.read_text())
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    assert r["gone"] is False
    # The same record, its object uploaded again to the same key.
    assert r["again"][:3] == ["0000", True, r["first"][2]]
    assert r["back"] == "x\n1\n"


def test_a_record_with_another_lamindb_hash_is_found_by_its_sha256(cloud):
    """LaminDB hashes a large object by its ETag, not as it hashes the local file."""
    env, cwd, objects, _, _ = cloud
    r = _run(
        _script(
            SAVE,
            """
        first = save("x\\n1\\n")
        a = eng.ln.Artifact.get(key="data/x.csv")
        a.hash = "A" * 22  # what LaminDB records for a multipart upload differs
        a.save()
        again = save("x\\n1\\n")
        emit(first=first, again=again,
             records=eng.ln.Artifact.filter(key="data/x.csv").count())
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    assert r["again"][:3] == ["0000", True, r["first"][2]]
    assert r["records"] == 1
    assert len([k for k in objects() if "/data/x.csv/" in k]) == 1


def test_a_file_rewritten_during_its_upload_is_uploaded_again(cloud):
    """The object is named by the hash of the bytes it holds, never of others."""
    env, cwd, objects, client, bucket = cloud
    r = _run(
        _script(
            """
        import lamindb_setup.core.upath  # noqa: F401 - gives UPath its upload_from
        from upath import UPath
        real_upload = UPath.upload_from
        calls = []
        def rewriting_upload(self, local, *a, **k):
            calls.append(str(self))
            if len(calls) == 1:  # another writer, between the hash and the upload
                Path(local).write_text("x\\n2\\n")
            return real_upload(self, local, *a, **k)
        UPath.upload_from = rewriting_upload
        """,
            SAVE,
            """
        ref = save("x\\n1\\n")
        emit(ref=ref, calls=calls)
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    version, existing, path, digest = r["ref"]
    assert (version, existing) == ("0000", False)
    assert len(r["calls"]) == 2 and path.endswith(f"/{digest}.csv")
    keys = [k for k in objects() if "/data/x.csv/" in k]
    assert keys == [path.removeprefix(f"s3://{bucket}/")]
    body = client.get_object(Bucket=bucket, Key=keys[0])["Body"].read()
    assert hashlib.sha256(body).hexdigest() == digest and body == b"x\n2\n"


def test_environment_and_step_log_are_uploaded_and_a_secret_is_not(cloud):
    env, cwd, objects, _, _ = cloud
    r = _run(
        _script(
            SAVE,
            """
        save("x\\n1\\n")
        log = ws / "provenance.jsonl"
        log.write_text('{"step": 1}\\n')
        run1 = eng._run.uid
        eng.end_run("completed", report_path=log)
        report = eng.ln.Run.get(uid=run1).report
        eng.begin_run(SessionInfo("s2", ws, "0.0.0"))
        run2 = eng._run.uid
        leaked = ws / "leaked.jsonl"
        leaked.write_text('{"p": "export password=hunter2hunter2"}\\n')
        eng.end_run("completed", report_path=leaked)
        emit(report=[str(report.path), report.path.read_text()],
             no_report=eng.ln.Run.get(uid=run2).report_id,
             env=eng.ln.Artifact.filter(kind="__lamindb_run__",
                                        description="environment").count())
        """,
        ),
        env,
        cwd,
    )
    assert r["net"] == []
    path, text = r["report"]
    assert "/reports/" in path and text == '{"step": 1}\n'
    assert r["no_report"] is None
    assert r["env"] == 1  # the same environment for both runs: one record
    keys = objects()
    assert any("/environments/" in k for k in keys)
    assert len([k for k in keys if "/reports/" in k]) == 1


def test_status_and_ls_show_the_s3_root(cloud):
    env, cwd, _, _, bucket = cloud
    _run(_script(SAVE, 'save("x\\n1\\n")\neng.end_run("completed")\nemit()'), env, cwd)
    r = _run(
        """
        from typer.testing import CliRunner
        from lobster.cli_internal.commands.light.lamin_commands import lamin_app
        cli = CliRunner()
        out = {}
        for name in ("status", "ls"):
            result = cli.invoke(lamin_app, [name, "-w", os.environ["WS"]])
            out[name] = [result.exit_code, result.output + (result.stderr or "")]
        emit(out=out)
        """,
        env,
        cwd,
    )
    assert r["net"] == []
    for name, (exit_code, text) in r["out"].items():
        assert exit_code == 0, (name, text)
    assert f"s3://{bucket}/inst" in r["out"]["status"][1]
    assert "data/x.csv" in r["out"]["ls"][1]


def test_an_instance_not_set_up_here_is_refused_before_any_lamindb_call(cloud):
    env, cwd, _, _, _ = cloud
    r = _run(
        """
        from pathlib import Path
        import lamindb_setup
        calls = []
        lamindb_setup.connect = lambda *a, **k: calls.append(a)
        from lobster.core.catalog.lamin import CatalogUnavailable, LaminCatalog
        ws = Path(os.environ["WS"]); ws.mkdir(parents=True, exist_ok=True)
        try:
            LaminCatalog(ws, instance="someone/elsewhere")
            emit(refused=None, calls=calls)
        except CatalogUnavailable as exc:
            emit(refused=str(exc), calls=calls)
        """,
        env,
        cwd,
    )
    assert r["net"] == [] and r["calls"] == []
    assert "someone/elsewhere is not set up on this machine" in r["refused"]
    assert "lamin connect someone/elsewhere" in r["refused"]


def test_s3_without_s3fs_says_what_to_install_before_connecting(cloud):
    """A cloud instance's settings file names its S3 root: read before connect."""
    env, cwd, _, _, _ = cloud
    r = _run(
        """
        import importlib.util
        import re
        from pathlib import Path
        settings = Path.home() / ".lamin" / "instance--anonymous--cloud.env"
        settings.write_text(re.sub(
            r"^lamindb_instance_storage_root=.*$",
            "lamindb_instance_storage_root=" + os.environ["S3_ROOT"],
            settings.read_text(), flags=re.M))
        real = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a: None if name == "s3fs" else real(name, *a)
        import lamindb_setup
        calls = []
        lamindb_setup.connect = lambda *a, **k: calls.append(a)
        from lobster.core.catalog.lamin import CatalogUnavailable, LaminCatalog
        ws = Path(os.environ["WS"]); ws.mkdir(parents=True, exist_ok=True)
        try:
            LaminCatalog(ws, instance="anonymous/cloud")
            emit(refused=None, calls=calls)
        except CatalogUnavailable as exc:
            emit(refused=str(exc), calls=calls)
        """,
        env,
        cwd,
    )
    assert r["net"] == [] and r["calls"] == []
    assert "install s3fs" in r["refused"]
    assert "anonymous/cloud" in r["refused"]


def test_exit_while_an_upload_runs_says_it_is_not_recorded(cloud):
    env, cwd, _, _, _ = cloud
    r = _run(
        """
        import time
        from pathlib import Path
        import lamindb_setup.core.upath  # noqa: F401 - gives UPath its upload_from
        from upath import UPath
        from lobster.core.catalog import factory, thread
        from lobster.core.catalog.port import SessionInfo
        thread.REGISTER_WAIT_S = 0.5
        thread.AT_EXIT_TIMEOUT_S = 1.0
        real_upload = UPath.upload_from
        def slow_upload(self, *a, **k):
            time.sleep(6)
            return real_upload(self, *a, **k)
        UPath.upload_from = slow_upload
        ws = Path(os.environ["WS"]); (ws / "data").mkdir(parents=True, exist_ok=True)
        x = ws / "data" / "x.csv"; x.write_text("x\\n1\\n")
        cat = factory.get_catalog(ws)
        cat.begin_run(SessionInfo("s1", ws, "0.0.0"))
        ref = cat.register_artifact(x, key="data/x.csv", kind="dataset", otype=None,
                                    description="d", meta={})
        cat.set_end_status("completed")
        cat.end_at_exit()
        emit(ref=ref)
        """,
        env,
        cwd,
    )
    assert r["net"] == []
    assert r["ref"] is None
    assert "1 saved file" in r["stderr"] and "not in the catalog" in r["stderr"]


# The child ends as the CLI ends: the real `lobster query` (its model stood in) or
# the real `lobster command files`, then Python's own exit. The tests above end the
# run by calling it; on S3 only a real exit showed the run's end failing.
EXIT = """
    import atexit
    atexit.register(lambda: emit())  # registered first: runs after every other hook
    from pathlib import Path
    from types import SimpleNamespace
    from lobster.core.catalog import factory, thread
    from lobster.cli import app
    # What is tested is when the run ends, not how long it may take: the wait at
    # exit becomes the catalog's call timeout (30 s), not the 10 s budget.
    thread.AT_EXIT_TIMEOUT_S = 120.0
    ws = Path(os.environ["WS"]); (ws / "data").mkdir(parents=True, exist_ok=True)
    if os.environ["HOW"] == "command":
        app(["command", "files", "--workspace", str(ws)])
    sessions = ws / ".lobster" / "sessions" / "s1"
    sessions.mkdir(parents=True)
    (sessions / "provenance.jsonl").write_text('{"step": 1}\\n')
    class Client:
        callbacks = []
        def __init__(self):
            self.data_manager = SimpleNamespace(catalog=None)
            self.data_manager.attach_catalog = (
                lambda c: setattr(self.data_manager, "catalog", c)
            )
            factory.begin_session_run(self.data_manager, ws, "s1", session_dir=sessions)
        def query(self, question, stream=False):
            x = ws / "data" / "x.csv"
            x.write_text("x\\n1\\n")
            self.data_manager.catalog.register_artifact(
                x, key="data/x.csv", kind="dataset", otype=None, description="d", meta={}
            )
            return {"success": True, "response": "an answer"}
    from lobster.cli_internal.commands.heavy import query_commands
    query_commands.init_client = lambda *a, **k: Client()
    query_commands.validate_startup_or_raise_startup_diagnostic = lambda **k: None
    app(["query", "--no-stream", "hello"])
"""

LAST_RUN = """
    from pathlib import Path
    from lobster.core.catalog.lamin import LaminCatalog
    eng = LaminCatalog(Path(os.environ["WS"]), instance="anonymous/cloud")
    run = eng.ln.Run.filter().order_by("-started_at").first()
    emit(name=run.name, status=run.status, finished=run.finished_at is not None,
         environment=run.environment_id is not None, report=run.report_id is not None,
         saved=eng.ln.Artifact.filter(key="data/x.csv").count())
"""


@pytest.mark.parametrize(
    "how, name, report, saved",
    [("query", "s1", True, 1), ("command", "command_", False, 0)],
)
def test_a_real_exit_records_the_environment_and_step_log_on_s3(
    cloud, how, name, report, saved
):
    env, cwd, objects, _, _ = cloud
    ended = _run(EXIT, {**env, "HOW": how}, cwd)
    assert ended["net"] == []
    assert "could not be recorded" not in ended["stderr"], ended["stderr"][-3000:]
    r = _run(LAST_RUN, env, cwd)  # a fresh process, as a colleague would look
    assert r["net"] == []
    assert r["name"].startswith(name)
    assert (r["status"], r["finished"], r["environment"]) == ("completed", True, True)
    assert (r["report"], r["saved"]) == (report, saved)
    keys = objects()
    assert any("/environments/" in k for k in keys)
    assert any("/reports/" in k for k in keys) is report
