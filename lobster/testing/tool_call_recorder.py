"""Record every tool call of every agent as JSON lines in the session folder.

The recorder is a LangChain callback handler. For each tool call it writes one
line when the call starts and one when it ends, and flushes each line at once, so
a process killed during a tool call still leaves the start line on disk. At
explicit close or process exit it writes the AQUADIF monitor's summary.

Lines
-----
``start``: time, run ids, agent, tool, AQUADIF categories, arguments.
``end``: the same identity, the head of the result (at most
:data:`RESULT_HEAD_CHARS` characters; a short result may fit completely), its full length,
the error if the call raised or replied with an error, and the duration.
``session_summary``: the AQUADIF monitor summary (``null`` without a monitor).

The agent is the one named by the handoff that runs the call; a call outside any
handoff belongs to the supervisor.

Redaction
---------
Before anything is written, a value whose key looks like a key, token, secret,
password or authorization is replaced by :data:`REDACTED`. Keys are compared by
their words, case-insensitively (``API_KEY``, ``apiKey``, ``Authorization``,
``access_token``), at any depth of dicts and lists, in the arguments and in a
structured result (a dict, a list, or JSON text). When structured inputs are
absent, JSON argument text is parsed and redacted; non-JSON argument text is
omitted, with only its length and an omission note recorded. Known credential
query values in plain-text result heads and raised errors are also masked.
Other free text is not searched.

This opt-in local log may contain research arguments and result heads in clear
text. New files use mode 0600; existing file permissions are not changed.
Read the log before attaching it to a bug report.

Location and failure
--------------------
The file is ``<workspace>/.lobster/sessions/<session id>/tool_calls.jsonl``. The
session id must be one folder name, and the target passes the workspace export
check (:func:`lobster.core.export_scope.assert_inside_workspace`), so neither a
session name nor a linked folder leads out. A write error never reaches the tool
call: the first one is logged as a warning, later ones at debug level.

The client attaches the recorder only when ``LOBSTER_TOOL_CALL_LOG=1``.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from lobster.core.export_scope import assert_inside_workspace
from lobster.core.tool_contract.errors import mask_query_credentials

logger = logging.getLogger(__name__)

FILE_NAME = "tool_calls.jsonl"
#: Longest result head written, in characters.
RESULT_HEAD_CHARS = 2000
#: Longest argument record written, in characters of JSON.
ARGUMENT_CHARS = 8000
REDACTED = "[redacted]"
#: Agent of a call that no handoff runs.
DEFAULT_AGENT = "supervisor"

_SECRET_WORDS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "passphrase",
        "pwd",
        "auth",
        "authorization",
        "credential",
        "cookie",
        "bearer",
    }
)
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def _is_secret_key(name: Any) -> bool:
    words = (w.lower() for w in _WORD.findall(str(name)))
    return any(w in _SECRET_WORDS or w.rstrip("s") in _SECRET_WORDS for w in words)


def redact(value: Any) -> Any:
    """``value`` with every secret-looking key's value replaced, at any depth."""
    if isinstance(value, dict):
        return {
            k: REDACTED if _is_secret_key(k) else redact(v) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def _text(value: Any) -> str:
    value = getattr(value, "content", value)
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped[:1] in ("{", "["):
            try:
                value = json.loads(value)
            except ValueError:
                return mask_query_credentials(value)
        else:
            return mask_query_credentials(value)
    return json.dumps(redact(value), default=str)


def _session_log_path(workspace: Union[str, Path], session_id: str) -> Path:
    workspace = Path(workspace).absolute()
    sessions = workspace / ".lobster" / "sessions"
    folder = sessions / str(session_id)
    if folder.parent != sessions or str(session_id) in ("", ".", ".."):
        raise ValueError("the session id is not one folder name")
    path = folder / FILE_NAME
    assert_inside_workspace(workspace, path)
    return path


class ToolCallRecorder(BaseCallbackHandler):
    """Write tool-call lines to ``path``; see the module docstring."""

    # Called in order on the event loop, not from a thread pool, so a start line
    # is written before the tool runs.
    run_inline = True

    def __init__(self, path: Path, file, monitor=None):
        self.path = path
        self.monitor = monitor
        self._file = file
        self._lock = threading.Lock()
        self._calls: Dict[UUID, Dict[str, Any]] = {}
        self._warned = False
        self._closed = False

    def _write(self, record: Dict[str, Any]) -> None:
        try:
            line = json.dumps(record, default=str)
            with self._lock:
                if self._closed:
                    return
                self._file.write(line + "\n")
                self._file.flush()
        except Exception as error:  # noqa: BLE001 - the log never breaks a tool
            if self._warned:
                logger.debug("tool-call log write failed: %r", error)
            else:
                self._warned = True
                logger.warning("tool-call log write failed: %r", error)

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        metadata: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        try:
            metadata = metadata or {}
            call = {
                "tool": (serialized or {}).get("name") or kwargs.get("name"),
                "agent": metadata.get("agent_name") or DEFAULT_AGENT,
                "categories": list(metadata.get("categories") or []),
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
            }
            self._calls[run_id] = {**call, "started": time.perf_counter()}
            record = {"event": "start", "time": _now(), **call}
            if inputs is None:
                try:
                    inputs = json.loads(input_str)
                except (TypeError, ValueError):
                    record["arguments_chars"] = len(input_str)
                    record["arguments_note"] = "Input is not valid JSON; text omitted."
            text = json.dumps(redact(inputs), default=str)
            if len(text) > ARGUMENT_CHARS:
                record["arguments"] = None
                record["arguments_head"] = text[:ARGUMENT_CHARS]
            else:
                record["arguments"] = json.loads(text)
        except Exception as error:  # noqa: BLE001 - the log never breaks a tool
            record = {"event": "start", "time": _now(), "run_id": str(run_id)}
            record["error"] = f"not recorded: {type(error).__name__}"
        self._write(record)

    def _end(self, run_id: UUID, result: Any, error: Optional[str]) -> None:
        try:
            call = self._calls.pop(run_id, {"run_id": str(run_id)})
            started = call.pop("started", None)
            record = {"event": "end", "time": _now(), **call}
            if result is None:
                record["result_head"] = None
            else:
                text = _text(result)
                record["result_head"] = text[:RESULT_HEAD_CHARS]
                record["result_chars"] = len(text)
                record["result_truncated"] = len(text) > RESULT_HEAD_CHARS
            record["error"] = error[:RESULT_HEAD_CHARS] if error else None
            record["duration_seconds"] = (
                time.perf_counter() - started if started is not None else None
            )
        except Exception as failure:  # noqa: BLE001 - the log never breaks a tool
            record = {"event": "end", "time": _now(), "run_id": str(run_id)}
            record["error"] = f"not recorded: {type(failure).__name__}"
        self._write(record)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        error = None
        if getattr(output, "status", None) == "error":
            error = _text(output)
        self._end(run_id, output, error)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._end(
            run_id, None, mask_query_credentials(f"{type(error).__name__}: {error}")
        )

    def close(self) -> None:
        """Write the AQUADIF summary and close the file; later calls do nothing."""
        summary = None
        if self.monitor is not None:
            try:
                summary = self.monitor.get_session_summary()
            except Exception as error:  # noqa: BLE001
                summary = {"error": f"not recorded: {type(error).__name__}"}
        self._write({"event": "session_summary", "time": _now(), "aquadif": summary})
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._file.close()
            except Exception:  # noqa: BLE001 - closing never breaks a session
                logger.debug("tool-call log close failed", exc_info=True)
        atexit.unregister(self.close)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def open_tool_call_log(
    workspace: Union[str, Path], session_id: str, monitor=None
) -> ToolCallRecorder:
    """A recorder appending to the session's ``tool_calls.jsonl``.

    Raises ``ValueError`` (``WorkspaceExportError`` for a target outside the
    workspace) when the session id or folder would lead out, before anything is
    created. The summary is written at process exit unless ``close`` ran first.
    """
    path = _session_log_path(workspace, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    file = os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8")
    recorder = ToolCallRecorder(path, file, monitor)
    atexit.register(recorder.close)
    return recorder
