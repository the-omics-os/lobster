"""Minimal environment shared by tool-driven child processes."""

import os

# Windows only. Without SYSTEMROOT a child cannot start Windows networking, so even
# `import asyncio` fails (WinError 10106). TEMP/TMP and USERPROFILE are where tempfile
# and Path.home() look on Windows. None of them holds a credential.
_WINDOWS_ESSENTIALS = ("SYSTEMROOT", "TEMP", "TMP", "USERPROFILE")


def minimal_child_env(*, home_default: str = "") -> dict[str, str]:
    """Return the established custom-code allowlist, without ambient credentials."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", home_default),
        "USER": os.environ.get("USER", ""),
        "TMPDIR": os.environ.get(
            "TMPDIR", "/tmp"
        ),  # nosec B108 # Child environment fallback only; nothing is created here.
        "LANG": os.environ.get("LANG", "en_US.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", ""),
        # Empty PYTHONPATH preserves the custom-code import-path policy.
        "PYTHONPATH": "",
        "PYTHONHOME": os.environ.get("PYTHONHOME", ""),
    }
    if os.name == "nt":
        env.update({k: os.environ[k] for k in _WINDOWS_ESSENTIALS if k in os.environ})
    return env
