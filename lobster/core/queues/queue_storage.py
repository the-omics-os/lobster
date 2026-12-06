"""Shared utilities for queue persistence with robust locking and atomic writes."""

from __future__ import annotations

import errno
import json
import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_dirs import assert_dirs_allowed
from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_REASON,
    assert_export_allowed,
)

__all__ = [
    "InterProcessFileLock",
    "queue_file_lock",
    "atomic_write_json",
    "atomic_write_jsonl",
    "backups_enabled",
]


class InterProcessFileLock:
    """File-based lock compatible with multiple processes.

    Uses ``fcntl.flock`` on POSIX platforms and ``msvcrt.locking`` on Windows.
    The lock file contains no data – it simply acts as a synchronization primitive.
    """

    def __init__(self, lock_path: Path):
        self.lock_path = Path(lock_path)
        self._handle = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def acquire(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Never opened through a symlink: a lock swapped for an alias raises ELOOP
        # instead of creating the alias's target.
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        self._handle = os.fdopen(os.open(self.lock_path, flags, 0o666), "a+")

        if os.name == "nt":  # pragma: no cover - Windows specific
            import msvcrt

            msvcrt.locking(self._handle.fileno(), msvcrt.LK_LOCK, 1)
        else:  # POSIX
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)

    def release(self):
        if not self._handle:
            return

        if os.name == "nt":  # pragma: no cover - Windows specific
            import msvcrt

            msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)

        self._handle.close()
        self._handle = None


@contextmanager
def queue_file_lock(
    thread_lock: threading.Lock,
    lock_path: Path,
    check: Callable[[], None] | None = None,
):
    """Acquire both thread and process safe locks for queue operations.

    ``check`` runs once the thread lock is held, before the lock file is opened.
    When the lock file turns out to be a symlink, ``check`` runs again so that its
    refusal, not the bare OSError, reports why.
    """

    with thread_lock:
        if check is not None:
            check()
        file_lock = InterProcessFileLock(lock_path)
        try:
            file_lock.acquire()
        except OSError as error:
            if check is not None and error.errno == errno.ELOOP:
                check()
            raise
        try:
            yield
        finally:
            file_lock.release()


def _standard_workspace(queue_file: Path) -> Optional[Path]:
    """The workspace of a queue at the data manager's fixed location
    ``<workspace>/.lobster/queues/<file>`` (lexical; None for any other location).

    A relative ``queue_file`` is first joined to the current directory (no link is
    resolved), so a shortened spelling of that location is recognised too."""
    spelled = queue_file if queue_file.is_absolute() else Path.cwd() / queue_file
    folder = spelled.parent
    if folder.name == "queues" and folder.parent.name == ".lobster":
        return folder.parent.parent
    return None


def _copy_to_new_file(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` like ``shutil.copy2``, creating ``target`` as a NEW
    file: an existing entry of any kind (a link, dangling included, is never followed)
    is a typed refusal (fixed reason), so a backup never writes through a link."""
    with open(source, "rb") as src:  # the source first: nothing created if unreadable
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            raise ManagedPathError(MANAGED_EXPORT_REASON) from None
        try:
            try:
                dst = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)  # not handed over: close it here
                raise
            with dst:
                shutil.copyfileobj(src, dst)
            shutil.copystat(source, target)
        except BaseException:
            _remove_new_file(target)  # no partial backup is left behind
            raise


def _remove_new_file(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


class _GuardedQueueFile:
    """Write guards shared by the download and publication queues.

    Both classes set ``guard_workspace``, ``_file_lock_path``, ``queue_file``,
    ``backup_dir`` and ``_lock`` before any write.
    """

    def _assert_writable(self) -> None:
        """Raise ManagedPathError (fixed reason) before a queue write when the queue
        file, its lock, its folder or its backup folder is inside the guarded
        workspace's managed figure folder."""
        if self.guard_workspace is None:
            return
        for leaf in (self._file_lock_path, self.queue_file):
            assert_export_allowed(self.guard_workspace, leaf)
        for folder in (self.queue_file.parent, self.backup_dir):
            assert_dirs_allowed(self.guard_workspace, folder)

    @contextmanager
    def _locked(self):
        # Every queue write (lock file, backup, temp file, replace, clear) is made
        # under this lock: checked first, with the thread lock held.
        with queue_file_lock(
            self._lock, self._file_lock_path, check=self._assert_writable
        ):
            yield


def atomic_write_jsonl(
    target_path: Path,
    entries: Iterable[Any],
    serializer: Callable[[Any], dict],
) -> None:
    """Persist entries to ``target_path`` atomically as JSON Lines."""

    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    temp_fd, temp_path = tempfile.mkstemp(
        prefix=f"{target_path.name}.", suffix=".tmp", dir=target_path.parent
    )
    temp_file = Path(temp_path)

    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8") as handle:
            for entry in entries:
                json.dump(serializer(entry), handle, default=str)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp_file, target_path)

    except Exception:
        if temp_file.exists():
            temp_file.unlink()
        raise


def atomic_write_json(
    target_path: Path,
    data: dict,
    indent: int = 2,
) -> None:
    """Persist a dict to ``target_path`` atomically as JSON.

    Uses the same atomic write pattern as ``atomic_write_jsonl``:
    write to temp file, fsync, then atomic rename.
    """

    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    temp_fd, temp_path = tempfile.mkstemp(
        prefix=f"{target_path.name}.", suffix=".tmp", dir=target_path.parent
    )
    temp_file = Path(temp_path)

    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=indent, default=str)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp_file, target_path)

    except Exception:
        if temp_file.exists():
            temp_file.unlink()
        raise


def backups_enabled() -> bool:
    """Return True only when explicitly enabled via env var."""

    value = os.getenv("LOBSTER_ENABLE_QUEUE_BACKUPS")
    if value is None:
        return False

    return value.lower() in {"1", "true", "yes"}
