"""Windows: name a missing Visual C++ runtime in one line.

Numba (through scanpy) needs MSVCP140.dll, which only the Microsoft Visual C++
Redistributable installs; Python does not ship it. Without it the single-cell
agents fail to load with a long "DLL load failed" block.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import sys
import sysconfig
from typing import Any, Optional

from lobster.i18n import t


def vc_redist_url() -> str:
    """Microsoft's permalink to the package for this Python's architecture."""
    # Not platform.machine(): on Windows it reports the CPU, and an x64 Python
    # under emulation on an Arm CPU needs the x64 package.
    arch = "arm64" if sysconfig.get_platform() == "win-arm64" else "x64"
    return f"https://aka.ms/vc14/vc_redist.{arch}.exe"


def missing_vc_runtime() -> bool:
    """True on Windows when MSVCP140.dll cannot be loaded."""
    if sys.platform != "win32":
        return False
    try:
        ctypes.CDLL("msvcp140.dll")
    except OSError:
        return True
    return False


def vc_runtime_message() -> Optional[str]:
    """The one line to show when the runtime is missing, else None."""
    if not missing_vc_runtime():
        return None
    return t("cli.windows.vc_runtime_missing", url=vc_redist_url())


def _single_cell_installed() -> bool:
    try:
        importlib.metadata.version("lobster-transcriptomics")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def runtime_failure_line(error: BaseException) -> Optional[str]:
    """The runtime line when an import failed because the runtime is missing.

    None for any other failure, so its own text is shown.
    """
    if "DLL load failed" not in str(error):
        return None
    return vc_runtime_message()


def warn_if_vc_runtime_missing(console: Any) -> None:
    """Print it if the runtime is missing and the single-cell agents are installed."""
    message = vc_runtime_message()
    if message and _single_cell_installed():
        console.print(message, style="yellow", markup=False, soft_wrap=True)
