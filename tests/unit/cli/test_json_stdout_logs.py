"""A command that prints JSON keeps stdout to JSON, whatever the log level.

Hosts and scripts parse these commands' stdout (the npm CLI reads ``skills list
--json``, setup hosts the init protocol, agents ``config-test --json``), so log
records go to stderr.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 # the test runs a child process
import sys

import pytest

# Importing the CLI installs its log handler, as for every command; then one
# warning is logged before the command runs.
_PRELUDE = (
    "import logging, sys\n"
    "from lobster.cli import app\n"
    "logging.getLogger('lobster.planted').warning('planted warning')\n"
    "sys.argv = ['lobster', *sys.argv[1:]]\n"
    "app()\n"
)


@pytest.mark.parametrize(
    "argv",
    [
        ["init-capabilities", "--json"],
        ["init-manifest", "--no-detect-ollama"],
        ["commands", "--json"],
        ["skills", "list", "--json"],
        ["projects", "list", "--json"],
        ["config-test", "--json"],
    ],
    ids=" ".join,
)
def test_json_on_stdout_with_debug_logs(tmp_path, argv):
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    # No provider key and no Lobster setting from the developer's shell.
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "LOBSTER_LOG_LEVEL": "DEBUG"}
    done = subprocess.run(  # nosec B603 # fixed argv from the test, no shell
        [sys.executable, "-c", _PRELUDE, *argv],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    json.loads(done.stdout)
    assert "planted warning" in done.stderr
    assert "planted warning" not in done.stdout
