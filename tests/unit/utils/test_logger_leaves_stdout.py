"""A program that uses the engine without setting up logging keeps its stdout:
the engine's log lines go to stderr."""

import os
import subprocess  # nosec B404
import sys

import pytest

pytestmark = pytest.mark.unit

PROGRAM = (
    "from lobster.utils.logger import get_logger\n"
    "get_logger('lobster.example').info('engine line')\n"
)


def test_engine_log_lines_go_to_stderr_not_stdout():
    env = {k: v for k, v in os.environ.items() if k != "LOBSTER_LOG_LEVEL"}
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", PROGRAM],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "engine line" in result.stderr
