"""Every "Saved to" a tool reports goes through the data manager's shown_path.

A bare file name (``x.h5ad``) is read by the model, and then by the user, as a
file in the project's data/ folder; Lobster writes it under
.lobster_workspace/data/. So the path after "Saved to" in a tool's reply is
``shown_path(...)``: where the file is, from the folder the user works in.
A new site that prints a path any other way fails here.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SAVED_TO = re.compile(r"Saved to\W*\{")
# Not a data file the session wrote: the CLI reports its own settings files.
NOT_DATA = {"lobster/cli_internal/commands/light/config_commands.py"}


def _sites():
    for source in [
        *ROOT.glob("lobster/**/*.py"),
        *ROOT.glob("packages/*/lobster/**/*.py"),
    ]:
        relative = source.relative_to(ROOT).as_posix()
        if relative in NOT_DATA:
            continue
        for number, line in enumerate(source.read_text().splitlines(), 1):
            found = SAVED_TO.search(line)
            if found:
                yield f"{relative}:{number}", line[found.start() :]


def test_the_audit_sees_the_tool_sites():
    assert sum(1 for _ in _sites()) >= 30


def test_every_saved_to_path_is_a_shown_path():
    bare = [
        site
        for site, line in _sites()
        if not all(
            "shown_path(" in placeholder
            for placeholder in re.findall(r"\{([^{}]*)\}", line)
        )
    ]
    assert bare == []
