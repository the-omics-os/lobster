"""Start and signal the Go TUI child in its own process group.

Stdlib only: ``go_tui_launcher`` must stay free of heavy imports.

POSIX puts the child in a new session (``os.setsid``) and signals the whole
group with ``os.killpg``. Windows has neither; it starts the child with
``CREATE_NEW_PROCESS_GROUP`` and sends ``CTRL_BREAK_EVENT`` to that group,
with ``proc.kill()`` (TerminateProcess) as the hard stop.

The protocol pipes reach the child with ``pass_fds`` on POSIX. Windows
rejects ``pass_fds``: the child inherits the pipe HANDLEs listed in
``STARTUPINFO``, and gets the HANDLE values, which Go's ``os.NewFile`` takes.
"""

from __future__ import annotations

import os
import signal
import subprocess  # nosec B404 # only types and constants are used here
import sys
from typing import Any, Dict, List, Sequence, Tuple


def _is_windows() -> bool:
    return sys.platform == "win32"


def new_group_popen_kwargs() -> Dict[str, Any]:
    """Popen kwargs that start the child in a new process group."""
    if _is_windows():
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"preexec_fn": os.setsid}


def signal_group(proc: subprocess.Popen, *, force: bool = False) -> None:
    """Ask the child's process group to stop; ``force`` kills it.

    Raises like the underlying call so callers keep their fallback to
    ``proc.terminate()`` / ``proc.kill()``.
    """
    if _is_windows():
        if force:
            proc.kill()
        else:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        return
    os.killpg(os.getpgid(proc.pid), signal.SIGKILL if force else signal.SIGTERM)


def protocol_pipe_args(child_fds: Sequence[int]) -> Tuple[List[str], Dict[str, Any]]:
    """The argv values and Popen kwargs that hand the child its pipe ends.

    The caller still closes its copies of ``child_fds`` after Popen.
    """
    if _is_windows():
        import msvcrt

        handles = [msvcrt.get_osfhandle(fd) for fd in child_fds]
        # os.pipe() handles are not inheritable (PEP 446); CreateProcess passes
        # only inheritable handles that are also in the list.
        for handle in handles:
            os.set_handle_inheritable(handle, True)
        startupinfo = subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles})
        return [str(h) for h in handles], {
            "close_fds": True,
            "startupinfo": startupinfo,
        }
    return [str(fd) for fd in child_fds], {"pass_fds": tuple(child_fds)}
