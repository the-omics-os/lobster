"""Loading agent packages leaves Ctrl-C to Python.

A real terminal walk of the classic init wizard (step 8.5): after the package
table, Ctrl-C at every prompt did nothing. Listing the agents imports their
modules; genomics imports statsmodels, which imports polars, and polars installs
a SIGINT handler of its own in C, with SA_RESTART. A prompt blocked on input then
never sees the signal. Here a stand-in package does the same with SIG_IGN.
"""

import subprocess  # nosec B404 - runs this interpreter on fixed test code
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX signal dispositions"
)

CODE = textwrap.dedent("""
    import ctypes, ctypes.util, os, signal, time
    from unittest.mock import patch
    from lobster.core.component_registry import ComponentRegistry

    # As in a terminal: a test runner's worker may have started this with Ctrl-C ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    libc.signal.restype = ctypes.c_void_p

    class Hijacker:
        name, value, dist = "hijacker", "hijacker:CONFIG", None

        def load(self):
            libc.signal(signal.SIGINT, 1)  # SIG_IGN, set in C as a library would
            return object()

    with patch("importlib.metadata.entry_points", lambda group=None: [Hijacker()]):
        ComponentRegistry()._ensure_group_loaded("lobster.services")
    try:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.5)
        print("ignored")
    except KeyboardInterrupt:
        print("interrupted")
    """)


def test_ctrl_c_still_interrupts_after_the_agents_load():
    done = subprocess.run(  # nosec B603 - this interpreter, fixed code
        [sys.executable, "-c", CODE], capture_output=True, text=True, timeout=60
    )
    assert done.stdout.strip().splitlines()[-1:] == ["interrupted"], (
        done.stdout + done.stderr
    )
