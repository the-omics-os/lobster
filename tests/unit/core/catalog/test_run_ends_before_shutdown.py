"""A command's catalog run ends while the interpreter is still whole.

On an S3 LaminDB instance the end of a run uploads through aiobotocore, which
schedules work with ``run_in_executor``. Once Python's exit has begun,
``concurrent.futures`` refuses new work ("cannot schedule new futures after
interpreter shutdown"), so a run ended from ``atexit`` lost its environment, its
step log and the cloud SQLite push. This runs the real CLI in a child process
that really exits, with a stand-in catalog whose end does the same executor call.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]

CHILD = textwrap.dedent("""
    import asyncio, atexit, json, sys
    from pathlib import Path

    from lobster.core.catalog import factory

    out = Path(sys.argv[1])

    class Catalog:
        ended = False

        def end_at_exit(self):
            if self.ended:
                return
            self.ended = True

            async def upload():
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(None, lambda: "uploaded")

            try:
                out.write_text(json.dumps({"end": asyncio.run(upload())}))
            except RuntimeError as exc:
                out.write_text(json.dumps({"end": "failed", "error": str(exc)}))

    catalog = Catalog()
    factory._process_catalog = (Path("."), catalog)
    atexit.register(catalog.end_at_exit)  # the fallback ThreadedCatalog keeps

    from lobster.cli import app

    sys.argv = ["lobster"] + sys.argv[2:]
    app()
    """)


def _run(tmp_path, *args):
    out = tmp_path / "end.json"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOBSTER_", "LAMIN", "AWS_"))
    }
    env.update(
        HOME=str(tmp_path / "home"),
        PYTHONPATH=str(REPO),
        HTTPS_PROXY="http://127.0.0.1:9",
        HTTP_PROXY="http://127.0.0.1:9",
    )
    proc = subprocess.run(  # nosec B603
        [sys.executable, "-c", CHILD, str(out), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc, json.loads(out.read_text()) if out.exists() else None


def test_a_command_run_ends_before_the_interpreter_shuts_down(tmp_path):
    proc, end = _run(tmp_path, "agents", "--help")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert end == {"end": "uploaded"}, end


def test_a_failing_command_run_ends_before_shutdown_too(tmp_path):
    proc, end = _run(tmp_path, "agent")  # without --stdio: exit 2
    assert proc.returncode != 0
    assert end == {"end": "uploaded"}, end
