"""Catalog records and saved-file paths in a reply, checked against what tools reported.

A model can write a catalog record or a saved file's path that no tool reported: a
LaminDB uid it made up, or a path shortened to one that names another file from the
user's folder. ``ReplyFacts`` collects what this session's tools reported: tool
outputs (a handoff's reply is an expert's own words, so it does not count) and every
save, as the save reports it. After the reply, ``correction`` gives a fixed-text note
that names what no tool reported and quotes the catalog's own lines for this turn's
saves. A file written since this client started counts as a save, whoever wrote
it: not every tool reports one as "saved ... to <path>". A streamed reply has
already been shown, so the note follows it.

The facts go into the saved session (``to_dict``) and come back when a later
process continues it (``restore``), so a reply there can restate them.
"""

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Union

# A LaminDB uid: 16 or 20 letters and digits, mixing upper and lower case with a
# digit (Ensembl ids and GEO accessions have no lower case).
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z0-9]{16}(?:[A-Za-z0-9]{4})?(?![A-Za-z0-9_])"
)
# A file a text says was saved: the first name with a suffix after "saved ... to".
_SAVED = re.compile(
    r"\b(?:saved|written|wrote|exported)\b[^\n]{0,40}?\b(?:to|as|at|in)\b"
    r"[\s:*`'\"]{0,6}([^\s`'\"*,;()<>\[\]]+\.[A-Za-z0-9]{1,8})",
    re.IGNORECASE,
)
_CATALOG = re.compile(r"\*\*Catalog\*\*:[^\n]*")
# shortcut: a session reporting more than this many uids or saved files keeps the
# first ones only, so a later one is flagged; raise it if long sessions hit it.
_LIMIT = 5000


def _uids(text: str) -> List[str]:
    return [
        token
        for token in _TOKEN.findall(text)
        if not token.isupper()
        and not token.islower()
        and any(c.isdigit() for c in token)
    ]


class ReplyFacts:
    """What this session's tools reported, and the correction a reply needs."""

    def __init__(self, root: Union[str, Path]):
        self._root = Path(root)  # the folder the user names files from
        self._uids: Set[str] = set()
        self._paths: Dict[Path, str] = {}  # where, as a tool reported it
        self._catalog: List[str] = []  # this turn's catalog lines
        self._since = time.time()

    def start_turn(self, user_text: Any) -> None:
        """A new turn: its catalog lines start empty; uids the user names count."""
        self._catalog = []
        self._add_uids(user_text if isinstance(user_text, str) else "")

    def add_tool_output(self, tool_name: str, text: Any) -> None:
        if (tool_name or "").startswith("handoff_to_"):
            return  # an expert's own words, not a tool's report
        text = text if isinstance(text, str) else str(text)
        self._add_uids(text)
        for path in _SAVED.findall(text):
            self._add_path(path)
        self._catalog.extend(_CATALOG.findall(text))

    def add_save(self, shown: str, catalog_line: str) -> None:
        """A save, as it reports itself: the path shown to the user and the
        catalog's line for it."""
        self._add_path(shown)
        if catalog_line:
            self._catalog.append(catalog_line)

    def correction(self, reply: Any) -> str:
        """The note that ends a reply naming what no tool reported; "" otherwise."""
        if not isinstance(reply, str) or not reply:
            return ""
        lines = [
            f"- No tool reported `{uid}`. Disregard it."
            for uid in dict.fromkeys(_uids(reply))
            if uid not in self._uids
        ]
        for path in dict.fromkeys(_SAVED.findall(reply)):
            where = self._where(path)
            if where in self._paths or self._written_since_start(where):
                continue
            same = [
                shown
                for where, shown in self._paths.items()
                if where.name == Path(path).name
            ]
            lines.append(
                f"- The file is at `{same[-1]}`, not `{path}`."
                if same
                else f"- No tool reported saving `{path}`."
            )
        if not lines:
            return ""
        catalog = list(dict.fromkeys(self._catalog))
        if catalog:
            lines.append("- The catalog's own line for this turn: " + " ".join(catalog))
        return (
            "\n\n**Correction** (checked against this session's tool results):\n"
            + "\n".join(lines)
        )

    def to_dict(self) -> Dict[str, List[str]]:
        """What tools reported, for the saved session."""
        return {"uids": sorted(self._uids), "paths": list(self._paths.values())}

    def restore(self, saved: Any) -> None:
        """Adds the facts of a saved session; anything but strings is skipped."""
        if not isinstance(saved, dict):
            return
        uids, paths = saved.get("uids"), saved.get("paths")
        for uid in uids if isinstance(uids, list) else []:
            if isinstance(uid, str):
                self._add_uids(uid)
        for path in paths if isinstance(paths, list) else []:
            if isinstance(path, str) and path:
                self._add_path(path)

    def _add_uids(self, text: str) -> None:
        for uid in _uids(text):
            if len(self._uids) < _LIMIT:
                self._uids.add(uid)

    def _add_path(self, shown: str) -> None:
        if len(self._paths) < _LIMIT:
            self._paths[self._where(shown)] = shown

    def _written_since_start(self, where: Path) -> bool:
        try:
            # 2 s: the coarsest file-time resolution (FAT, some network mounts)
            return where.is_file() and where.stat().st_mtime >= self._since - 2
        except OSError:
            return False

    def _where(self, path: str) -> Path:
        where = Path(path).expanduser()
        return Path(
            os.path.normpath(where if where.is_absolute() else self._root / where)
        )
