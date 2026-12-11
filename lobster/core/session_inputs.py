"""The files a session loaded or imported, so an export never overwrites one.

Each data manager is tracked here (weakly) from the moment it is made. A file it
loads or imports is noted by its file identity (device and inode), for this process,
so another spelling of it (``..``, a link, a hard link, another case) is the same
file. A load also keeps the file's size and SHA-256 on the session record
(``loaded_file``), and an import tool keeps them on its logged step
(``read_files``, see :func:`note_import`), which a restored session reads back: so a
later process still knows the file, without its path.

:func:`is_input` answers for an existing target, for every tracked session whose
workspace lies in the folder the writer works in. A folder that was imported counts
as an input with every file under it (a hard link to one of them is not seen).
"""

import hashlib
import os
import threading
import weakref
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Set, Tuple, Union

_lock = threading.Lock()
#: data manager -> (device, inode) of the files and folders it read (this process only).
_noted: "weakref.WeakKeyDictionary[Any, Set[Tuple[int, int]]]" = (
    weakref.WeakKeyDictionary()
)


def _real(path: Union[str, Path]) -> str:
    return os.path.realpath(os.fspath(path))


def _identity(path: Union[str, Path]) -> Tuple[int, int]:
    st = os.stat(path)
    return st.st_dev, st.st_ino


def track(data_manager: Any) -> None:
    """Start answering for ``data_manager`` (its recorded loads included)."""
    with _lock:
        _noted.setdefault(data_manager, set())


def resolve(data_manager: Any, path: Optional[str]) -> Optional[str]:
    """The file an import tool reads for ``path``; for reading only, never a save target.

    A relative path names the workspace file first, then the file in the working
    directory (where tools read it before). When neither exists it names the
    workspace path, so the refusal shows where the tool looked. An absolute or
    empty path is returned unchanged.
    """
    workspace = getattr(data_manager, "workspace_path", None)
    if not path or workspace is None or Path(path).is_absolute():
        return path
    in_workspace = Path(workspace) / path
    if in_workspace.exists() or not Path(path).exists():
        return str(in_workspace)
    return str(path)


def note_input(data_manager: Any, source: Any) -> None:
    """Remember that ``data_manager`` read the file or folder at ``source``."""
    if not isinstance(source, (str, Path)):
        return
    try:
        identity = _identity(source)
    except (OSError, ValueError):  # not a file on this disk (a URL, an accession)
        return
    with _lock:
        _noted.setdefault(data_manager, set()).add(identity)


def note_import(data_manager: Any, *sources: Any) -> Dict[str, Dict[str, Any]]:
    """Note every file or folder an import tool read; return the record for its step.

    The tool logs the returned mapping (SHA-256 -> name and size of each file; a
    folder is noted for this process only) on its step as ``read_files``, so a
    restored session still refuses an export onto the file. A mapping, not a list:
    the step's parameters keep a nested dict, and turn a list of dicts into text.
    """
    read: Dict[str, Dict[str, Any]] = {}
    for source in sources:
        note_input(data_manager, source)
        if not isinstance(source, (str, Path)) or not os.path.isfile(source):
            continue
        try:
            size = os.path.getsize(source)
            read[_sha256(source)] = {"name": Path(source).name, "size": size}
        except OSError:
            continue
    return read


def _sessions_in(root: str) -> Iterator[Tuple[Any, Set[Tuple[int, int]]]]:
    prefix = root.rstrip(os.sep) + os.sep
    with _lock:
        held = [(dm, set(paths)) for dm, paths in _noted.items()]
    for dm, paths in held:
        workspace = getattr(dm, "workspace_path", None)
        if workspace is None:
            continue
        ws = _real(workspace)
        if ws == root or ws.startswith(prefix):
            yield dm, paths


def _recorded_loads(data_manager: Any) -> Iterator[Tuple[int, str]]:
    """(size, sha256) of every file the session record says a load or import read."""
    provenance = getattr(data_manager, "provenance", None)
    files = [
        ((entity or {}).get("metadata") or {}).get("loaded_file")
        for entity in list(getattr(provenance, "entities", {}).values())
    ]
    for activity in list(getattr(provenance, "activities", None) or []):
        read = ((activity or {}).get("parameters") or {}).get("read_files")
        if isinstance(read, dict):
            files.extend(
                {**file, "sha256": sha}
                for sha, file in read.items()
                if isinstance(file, dict)
            )
    for loaded in files:
        if isinstance(loaded, dict) and isinstance(loaded.get("sha256"), str):
            try:
                yield int(loaded.get("size")), loaded["sha256"]
            except (TypeError, ValueError):
                continue


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_input(root: Union[str, Path], target: Union[str, Path]) -> bool:
    """True when ``target`` is an existing file a session in ``root`` loaded or imported.

    By file identity for this process (the file, or a folder above it); by size, then
    SHA-256 (read only on a size match) against the session record. Errors
    propagate: the caller refuses on them.
    """
    real = _real(target)
    if not os.path.isfile(real):
        return False
    sessions = list(_sessions_in(_real(root)))
    noted = set().union(*(ids for _, ids in sessions))
    if noted:
        here = Path(real)
        if any(_identity(p) in noted for p in (here, *here.parents)):
            return True
    size = os.stat(real).st_size
    digests = {sha for dm, _ in sessions for n, sha in _recorded_loads(dm) if n == size}
    return bool(digests) and _sha256(real) in digests
