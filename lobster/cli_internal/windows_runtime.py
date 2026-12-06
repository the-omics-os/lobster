"""Windows: name a missing Visual C++ runtime in one line.

Numba (through scanpy) needs MSVCP140.dll, which only the Microsoft Visual C++
Redistributable installs; Python does not ship it. Without it the single-cell
agents fail to load with a long "DLL load failed" block.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any, Optional

from lobster.i18n import t

VC_REDIST_URL = "https://aka.ms/vc14/vc_redist.x64.exe"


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
    return t("cli.windows.vc_runtime_missing", url=VC_REDIST_URL)


def runtime_failure_line(error: BaseException) -> Optional[str]:
    """The runtime line when an import failed because the runtime is missing.

    None for any other failure, so its own text is shown.
    """
    if "DLL load failed" not in str(error):
        return None
    return vc_runtime_message()


def warn_if_vc_runtime_missing(console: Any) -> None:
    """Print the line on a Rich console when the runtime is missing."""
    message = vc_runtime_message()
    if message:
        console.print(message, style="yellow", markup=False, soft_wrap=True)
