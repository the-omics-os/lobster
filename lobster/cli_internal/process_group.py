"""Start and signal the Go TUI child in its own process group.

Stdlib only: ``go_tui_launcher`` must stay free of heavy imports.

POSIX puts the child in a new session (``os.setsid``) and signals the whole
group with ``os.killpg``. Windows has neither; it starts the child with
``CREATE_NEW_PROCESS_GROUP`` and sends ``CTRL_BREAK_EVENT`` to that group,
with ``proc.kill()`` (TerminateProcess) as the hard stop. A killed TUI skips
its own console restore, so the parent saves and restores the console modes.

The protocol pipes reach the child with ``pass_fds`` on POSIX. Windows
rejects ``pass_fds``: the child inherits the pipe HANDLEs listed in
``STARTUPINFO``, and gets the HANDLE values, which Go's ``os.NewFile`` takes.
"""

from __future__ import annotations

import os
import signal
import subprocess  # nosec B404 # only types and constants are used here
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# GetStdHandle ids: STD_INPUT_HANDLE, STD_OUTPUT_HANDLE.
_CONSOLE_STD_HANDLES = (-10, -11)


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


def forward_resizes(proc: subprocess.Popen) -> Callable[[], None]:
    """POSIX: pass terminal resizes (SIGWINCH) on to the child's process group.

    The child runs in its own session without a controlling terminal, so the
    kernel sends SIGWINCH only to this process; without the forward the Go UI
    never learns the new window size. Returns a function that puts the previous
    handler back. Windows reports resizes as console input events: no-op there.
    """
    if _is_windows():
        return lambda: None

    def _forward(_signum: int, _frame: Any) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGWINCH)
        except OSError:
            pass  # nosec B110 # the child has exited; nothing to tell

    try:
        previous = signal.signal(signal.SIGWINCH, _forward)
    except ValueError:  # not the main thread: handlers cannot be set here
        return lambda: None
    if previous is None:  # set outside Python; the default is the safe fallback
        previous = signal.SIG_DFL
    return lambda: signal.signal(signal.SIGWINCH, previous)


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


def _kernel32() -> Any:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetConsoleMode.restype = wintypes.BOOL
    kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetConsoleMode.restype = wintypes.BOOL
    return kernel32


def save_console_modes() -> Optional[Dict[int, int]]:
    """Windows: the console input and output modes; ``None`` on POSIX.

    Keyed by std handle id, not by handle: the stdout handle changes while
    the terminal quarantine redirects fd 1, but the mode belongs to the
    console buffer.
    """
    if not _is_windows():
        return None
    import ctypes
    from ctypes import wintypes

    saved: Dict[int, int] = {}
    try:
        kernel32 = _kernel32()
        for std in _CONSOLE_STD_HANDLES:
            handle = kernel32.GetStdHandle(std)
            mode = wintypes.DWORD()
            if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                saved[std] = mode.value
    except (OSError, AttributeError):
        pass  # nosec B110 # no console API: nothing to restore later
    return saved


# GetStdHandle ids: STD_OUTPUT_HANDLE, STD_ERROR_HANDLE.
_CONSOLE_OUT_HANDLES = (-11, -12)
ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004


def enable_vt_output() -> bool:
    """Windows: let the console interpret ANSI colour codes on stdout and stderr.

    Classic conhost (PowerShell 5.1, cmd.exe) leaves VT processing off unless the
    program turns it on, and Rich does not; the codes then show as text. True on
    POSIX, and when every console handle has the mode (a redirected handle is not
    a console and needs nothing). False when the console refuses it.
    """
    if not _is_windows():
        return True
    import ctypes
    from ctypes import wintypes

    try:
        kernel32 = _kernel32()
        enabled = True
        for std in _CONSOLE_OUT_HANDLES:
            handle = kernel32.GetStdHandle(std)
            mode = wintypes.DWORD()
            if not handle or not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                continue
            if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
                continue
            if not kernel32.SetConsoleMode(
                handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING
            ):
                enabled = False
        return enabled
    except (OSError, AttributeError):
        return False


def restore_console_modes(saved: Optional[Dict[int, int]]) -> None:
    """Put back what ``save_console_modes`` saved; best effort, never raises."""
    if not saved:
        return
    try:
        kernel32 = _kernel32()
        for std, mode in saved.items():
            handle = kernel32.GetStdHandle(std)
            if handle:
                kernel32.SetConsoleMode(handle, mode)
    except (OSError, AttributeError):
        pass  # nosec B110 # terminal teardown: a failed restore must not raise
