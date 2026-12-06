#!/usr/bin/env python3
"""
Validate a Lobster AI plugin package with the installed engine's checks.

This is ``lobster validate-plugin <plugin-directory>``: the script runs the
command of the lobster-ai installed in this Python, so its checks, output and
exit code are the command's and never drift from them.

Usage:
    python scripts/validate_plugin.py ./lobster-epigenomics/
"""

import importlib.metadata
import sys


def main() -> int:
    try:
        from lobster.cli_internal.commands.light.validate_commands import validate_app
    except ImportError as error:
        try:
            importlib.metadata.distribution("lobster-ai")
        except importlib.metadata.PackageNotFoundError:
            print(
                "lobster-ai is not installed in this Python. Install it, then run: "
                "lobster validate-plugin <plugin-directory>",
                file=sys.stderr,
            )
            return 2
        print(
            f"lobster-ai is installed in this Python but cannot be imported: {error}",
            file=sys.stderr,
        )
        return 2
    validate_app(args=sys.argv[1:], prog_name="validate_plugin.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
