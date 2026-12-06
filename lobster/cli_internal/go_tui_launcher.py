"""Lightweight Go TUI chat launcher -- zero heavy dependencies at module level.

WHY THIS EXISTS
---------------
The Go TUI must appear on screen in <200ms.  Importing the normal chat
machinery (``chat_commands.py``) pulls in Rich, LangChain, pandas, and the
entire lobster agent graph, which takes 1-2 seconds on a cold start.

This module sidesteps that entirely.  At module level it imports **only**
Python stdlib.  Heavy imports (lobster core, LangChain, UI callbacks) happen
*after* the Go binary is already on-screen and showing a spinner, so the
user perceives instant startup.

The module inlines the minimal IPC bridge code (~80 lines) rather than
importing ``lobster.ui.bridge``, because that package transitively imports
Rich via ``lobster.ui.__init__``.

PROTOCOL
--------
Communication with the Go binary uses a JSON-lines protocol over inherited
file-descriptor pipes.  Each message is a single JSON object terminated by
``\\n``.  See ``_make_message`` and ``_LightBridge`` for details.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import os
import queue
import re
import shutil

# Used only to launch the lobster-tui binary (see launch_go_tui_chat).
import subprocess  # nosec B404
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from lobster.cli_internal.process_group import (
    forward_resizes,
    new_group_popen_kwargs,
    protocol_pipe_args,
    restore_console_modes,
    save_console_modes,
    signal_group,
)
from lobster.cli_internal.startup_diagnostics import (
    StartupDiagnostic,
    StartupDiagnosticError,
    format_startup_diagnostic_text,
)
from lobster.cli_internal.tui_binary_compat import hint_if_rejected, is_compatible
from lobster.i18n import h

logger = logging.getLogger(__name__)


def _note_suppressed(site: str, error: BaseException) -> None:
    """Record a swallowed best-effort failure.

    Logs only the site and the exception type: the message or traceback could
    carry paths, keys or user data. A logging failure must never break the
    caller, which is often terminal teardown.
    """
    with contextlib.suppress(Exception):
        logger.debug("%s failed: %s", site, type(error).__name__)


@dataclass
class _PythonTerminalQuarantine:
    """Process-local terminal quarantine while the Go TUI owns the screen.

    The Go binary is spawned *before* quarantine activation, so it keeps the
    real terminal. Python then redirects its own stdout/stderr file
    descriptors to ``os.devnull`` and disables logging for the duration of the
    Go session. This suppresses:

    - legacy Rich ``console.print(...)`` calls
    - raw ``print(...)`` output
    - logger traffic via the root RichHandler
    - child subprocess stdout/stderr inherited from Python during the session
    """

    devnull_fd: int
    stdout_dup_fd: int
    stderr_dup_fd: int
    logging_disable_level: int
    # Windows: (stdout, stderr, devnull file). A console stream writes with
    # WriteConsoleW, which fails once its fd points at NUL, so print() would
    # raise; Python's stdio objects are swapped as well.
    python_stdio: Optional[Tuple[Any, Any, Any]] = None

    @classmethod
    def activate(cls) -> "_PythonTerminalQuarantine":
        stdout_fd = 1
        stderr_fd = 2

        try:
            sys.stdout.flush()
        # Best effort, and no logging: flushing stdio while the terminal is quarantined.
        except Exception:  # nosec B110
            pass
        try:
            sys.stderr.flush()
        # Best effort, and no logging: flushing stdio while the terminal is quarantined.
        except Exception:  # nosec B110
            pass

        previous_disable = logging.root.manager.disable
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        stdout_dup_fd = os.dup(stdout_fd)
        stderr_dup_fd = os.dup(stderr_fd)

        python_stdio = None
        if os.name == "nt":
            sink = open(os.devnull, "w", encoding="utf-8")
            python_stdio = (sys.stdout, sys.stderr, sink)
        try:
            os.dup2(devnull_fd, stdout_fd)
            os.dup2(devnull_fd, stderr_fd)
            logging.disable(logging.CRITICAL)
            if python_stdio is not None:
                sys.stdout = sys.stderr = python_stdio[2]
        except Exception:
            if python_stdio is not None:
                python_stdio[2].close()
            for fd in (stdout_dup_fd, stderr_dup_fd, devnull_fd):
                try:
                    os.close(fd)
                # Best effort, and no logging: closing quarantine fds while stdio is redirected.
                except Exception:  # nosec B110
                    pass
            raise

        return cls(
            devnull_fd=devnull_fd,
            stdout_dup_fd=stdout_dup_fd,
            stderr_dup_fd=stderr_dup_fd,
            logging_disable_level=previous_disable,
            python_stdio=python_stdio,
        )

    def restore(self) -> None:
        stdout_fd = 1
        stderr_fd = 2

        try:
            os.dup2(self.stdout_dup_fd, stdout_fd)
            os.dup2(self.stderr_dup_fd, stderr_fd)
        finally:
            for fd in (self.stdout_dup_fd, self.stderr_dup_fd, self.devnull_fd):
                try:
                    os.close(fd)
                # Best effort, and no logging: closing quarantine fds while stdio is redirected.
                except Exception:  # nosec B110
                    pass
            logging.disable(self.logging_disable_level)
            if self.python_stdio is not None:
                # The sink stays open: handlers made during the session hold it.
                sys.stdout, sys.stderr, _sink = self.python_stdio


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

_PROTOCOL_VERSION = 1
_SUPPORTED_PROTOCOL_VERSIONS = {1}
_FEEDBACK_URL = "https://forms.cloud.microsoft/e/AkNk8J8nE8"
_ISSUES_URL = "https://github.com/the-omics-os/lobster/issues"
_SUPPORT_EMAIL = "info@omics-os.com"
_STARTUP_DIAGNOSTIC_CONFIRM_ID = "__startup_diagnostic_exit__"


# ---------------------------------------------------------------------------
# Binary discovery (inlined from lobster/ui/bridge/binary_finder.py)
# ---------------------------------------------------------------------------


def find_tui_binary_fast() -> Optional[str]:
    """Locate the ``lobster-tui`` binary using only stdlib.

    Search order:
    1. ``LOBSTER_TUI_BINARY`` override path (if set).
    2. Platform wheel package (``lobster_ai_tui``) — preferred in production.
    3. Development build -- walk up from this file looking for
       ``lobster-tui/lobster-tui``.
    4. User cache directory (``~/.cache/lobster/bin/lobster-tui``).
    5. System PATH via ``shutil.which``.

    Cache and PATH binaries must report the installed lobster-ai major.minor.

    Returns the absolute path to the binary, or ``None`` if not found.
    """
    # The Windows wheel ships lobster-tui.exe; PATH lookup also accepts the suffix.
    name = "lobster-tui.exe" if os.name == "nt" else "lobster-tui"
    # 1. Explicit override (useful for local dev/debugging).
    override = os.environ.get("LOBSTER_TUI_BINARY", "").strip()
    if override:
        override_path = Path(override).expanduser()
        if override_path.is_file() and os.access(override_path, os.X_OK):
            return str(override_path.resolve())

    # 2. Platform wheel package — preferred over dev builds.
    try:
        from lobster_ai_tui import get_binary_path  # type: ignore[import-untyped]

        candidate = get_binary_path()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    except (ImportError, FileNotFoundError, AttributeError, TypeError):
        pass

    # 3. Development build -- walk up from this file.
    current = Path(__file__).resolve().parent
    for _ in range(8):
        candidate = current / "lobster-tui" / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        if current.parent == current:
            break
        current = current.parent

    # 4. User cache
    cache_bin = Path.home() / ".cache" / "lobster" / "bin" / name
    if (
        cache_bin.is_file()
        and os.access(cache_bin, os.X_OK)
        and is_compatible(str(cache_bin))
    ):
        return str(cache_bin)

    # 5. System PATH
    on_path = shutil.which("lobster-tui")
    if on_path and is_compatible(on_path):
        return on_path

    hint_if_rejected()
    return None


# ---------------------------------------------------------------------------
# Inline IPC bridge (stdlib only -- avoids importing lobster.ui.bridge)
# ---------------------------------------------------------------------------


def _make_message(
    msg_type: str,
    payload: Optional[dict] = None,
    msg_id: str = "",
) -> str:
    """Create a JSON-lines protocol message.

    Parameters
    ----------
    msg_type:
        Message type string (e.g. ``"spinner"``, ``"text"``, ``"quit"``).
    payload:
        Optional dict payload.
    msg_id:
        Optional message ID for request/response correlation.
    """
    msg: Dict[str, Any] = {
        "version": _PROTOCOL_VERSION,
        "type": msg_type,
        "payload": payload or {},
    }
    if msg_id:
        msg["id"] = msg_id
    return json.dumps(msg)


# Queued by the bridge's reader when it stops: nothing more will arrive.
_CLOSED: Any = object()


class _LightBridge:
    """Minimal IPC bridge to the Go TUI -- stdlib only, no lobster imports.

    Communicates over two inherited file-descriptor pipes using the
    JSON-lines protocol.  A background thread reads incoming messages
    and enqueues them for the main thread to consume via ``recv_event``.
    """

    def __init__(
        self,
        process: subprocess.Popen,  # type: ignore[type-arg]
        writer_fd: int,
        reader_fd: int,
    ) -> None:
        self.process = process
        self._writer = os.fdopen(writer_fd, "w", encoding="utf-8", buffering=1)
        self._reader = os.fdopen(reader_fd, "r", encoding="utf-8", buffering=1)
        self._events: queue.Queue[dict] = queue.Queue()
        self._running = True
        # Set when the reader stops (the TUI exited or the pipe broke).
        self.closed = threading.Event()
        self._write_lock = threading.Lock()
        self.cancel_event: Optional[threading.Event] = None
        self._read_thread = threading.Thread(
            target=self._read_loop, daemon=True, name="go-tui-reader"
        )
        self._read_thread.start()

    def send(
        self,
        msg_type: str,
        payload: Optional[dict] = None,
        msg_id: str = "",
    ) -> None:
        """Send a message to the Go TUI.  No-op if bridge is closed."""
        if not self._running:
            return
        line = _make_message(msg_type, payload, msg_id=msg_id)
        with self._write_lock:
            try:
                self._writer.write(line + "\n")
                self._writer.flush()
            except (OSError, ValueError):
                # Pipe closed or writer already closed.
                self._running = False

    def recv_event(self, *, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until a message arrives or *timeout* expires.

        Returns ``None`` on timeout or if the bridge is closed. Once the
        reader has stopped, every wait returns ``None`` at once instead of
        running to its timeout (``closed`` tells the two apart).
        """
        try:
            event = self._events.get(timeout=timeout)
        except queue.Empty:
            return None
        if event is _CLOSED:
            self._events.put(_CLOSED)  # every later wait ends at once too
            return None
        return event

    def _read_loop(self) -> None:
        """Background thread: read JSON-lines from the Go TUI."""
        while self._running:
            try:
                line = self._reader.readline()
            except Exception:
                break
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                self._events.put(msg)
                if msg.get("type") == "cancel" and self.cancel_event is not None:
                    self.cancel_event.set()
            except json.JSONDecodeError:
                logger.debug("Ignoring malformed message from Go TUI: %s", line[:200])
                continue
        self.closed.set()
        self._events.put(_CLOSED)

    def close(self) -> None:
        """Shut down the bridge and terminate the Go process."""
        if not self._running:
            return

        # Send quit BEFORE clearing _running (send() checks the flag).
        try:
            self.send("quit", {})
        except Exception as swallowed:
            _note_suppressed("bridge quit", swallowed)

        self._running = False

        # Close writer/reader.
        for stream in (self._writer, self._reader):
            try:
                stream.close()
            except Exception as swallowed:
                _note_suppressed("bridge stream close", swallowed)

        # Terminate the process group.
        proc = self.process
        if proc and proc.poll() is None:
            try:
                signal_group(proc)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    signal_group(proc, force=True)
                except Exception:
                    proc.kill()


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


def _heartbeat_loop(bridge: _LightBridge, stop_event: threading.Event) -> None:
    """Send periodic heartbeats so the Go TUI knows Python is alive."""
    while not stop_event.is_set():
        bridge.send("heartbeat", {"timestamp": time.time()})
        stop_event.wait(3.0)


# ---------------------------------------------------------------------------
# Payload helpers
# ---------------------------------------------------------------------------


# A key the provider refuses: the SDKs' 401 ("Error code: 401", Ollama's
# "status code: 401") or their own words for it. A bare 401 is not enough:
# tool errors ("HTTP Error 401", "line 401") reach this function too.
_REFUSED_KEY = re.compile(
    r"(?:error|status) code: 401\b|authentication_error|couldn't authenticate"
    r"|invalid[ _]api[ _]key|invalid x-api-key",
    re.IGNORECASE,
)


def _friendly_error(raw: str) -> tuple:
    """Map raw error messages to user-friendly (title, message) tuples."""
    msg = raw.strip()
    # The gateway uses Bedrock-compatible errors, so its operation names do
    # not establish that the user configured their own AWS/IAM credentials.
    cloud_auth = "Omics-OS Cloud API key rejected or expired"
    if cloud_auth in msg:
        return ("Omics-OS Cloud", msg[msg.index(cloud_auth) :])
    from lobster.utils.error_handlers import UNKNOWN_MODEL

    # Before the Cloud refusal and the AWS checks: the gateway and Bedrock
    # word this error in their own way too.
    if UNKNOWN_MODEL.search(msg):
        return (
            h("Model Not Available"),
            h(
                "The provider has no model by the name in your settings. List the models with /config model, then switch with /config model <name> --save."
            ),
        )
    cloud_refusal = "Omics-OS Cloud:"
    if cloud_refusal in msg:
        return ("Omics-OS Cloud", msg[msg.index(cloud_refusal) :])
    if "security token" in msg or "UnrecognizedClientException" in msg:
        return (
            h("Provider Error"),
            h(
                "AWS credentials invalid or expired. Run: aws configure\nOr switch provider: lobster init --force"
            ),
        )
    if "ConverseStream" in msg or "InvokeModel" in msg:
        return (
            h("Provider Error"),
            h(
                "AWS Bedrock access denied. Check IAM permissions or switch provider:\n  lobster init --force"
            ),
        )
    if "not authorized" in msg.lower() and "bedrock" in msg.lower():
        return (
            h("Provider Error"),
            h("AWS Bedrock not authorized. Switch provider: lobster init --force"),
        )
    if "rate limit" in msg.lower() or "429" in msg:
        return (
            h("Rate Limited"),
            h("Rate limited by the LLM provider. Wait a moment and try again."),
        )
    if (
        "Could not connect" in msg
        or "ECONNREFUSED" in msg
        or "ConnectionRefused" in msg
    ):
        return (
            h("Connection Error"),
            h("Cannot reach the LLM provider. Check your network connection."),
        )
    if "timeout" in msg.lower() or "timed out" in msg.lower():
        return (h("Timeout"), h("Request timed out. Check your network connection."))
    if "quota" in msg.lower() or "insufficient_quota" in msg:
        return (
            h("Quota Exceeded"),
            h("LLM provider quota exceeded. Check your billing or switch provider."),
        )
    if _REFUSED_KEY.search(msg):
        return (
            h("Auth Error"),
            h("Invalid API key. Enter a new key: lobster init --force"),
        )
    return (h("Error"), msg)


def _normalize_tool_payload(payload: dict) -> dict:
    """Normalize tool-execution event payloads to a consistent shape."""
    event = {
        "running": "start",
        "complete": "finish",
        "error": "error",
    }.get(payload.get("status", ""), payload.get("event", ""))

    summary = payload.get("summary", "")

    return {
        "tool_name": payload.get("tool", payload.get("tool_name", "")),
        "event": event,
        "agent": payload.get("agent", ""),
        "summary": summary,
        "tool_call_id": payload.get("tool_call_id", ""),
    }


def _format_usage(client: Any) -> str:
    """Format token/cost usage from the client's tracker."""
    try:
        tracker = client.token_tracker
        return h("Tokens: {tokens} | Cost: ${cost}").format(
            tokens=f"{tracker.total_tokens:,}", cost=f"{tracker.total_cost_usd:.4f}"
        )
    except Exception as exc:
        _note_suppressed("usage status", exc)
        return h("Ready")


def _format_context_compaction_notice(event: dict) -> str:
    """Build operator-facing copy for context compaction stream events."""
    before = event.get("before_count")
    after = event.get("after_count")
    budget = event.get("budget_tokens")

    if all(isinstance(v, int) for v in (before, after, budget)):
        return h(
            "Context compacted: {before}->{after} messages (budget {budget} tokens).\n"
            "Full delegated outputs remain available via store keys and retrieve_agent_result."
        ).format(before=before, after=after, budget=budget)

    return h(
        "Context compacted to stay within model budget.\n"
        "Full delegated outputs remain available via store keys and retrieve_agent_result."
    )


def _safe_minimal_token_summary(client: Any) -> str:
    """Return a minimal token summary string, or empty string on failure."""
    try:
        tracker = getattr(client, "token_tracker", None)
        if not tracker:
            return ""
        if hasattr(tracker, "get_minimal_summary"):
            return str(tracker.get_minimal_summary() or "")
        if hasattr(tracker, "get_verbose_summary"):
            return str(tracker.get_verbose_summary() or "")
    except Exception:
        return ""
    return ""


def _resolve_active_provider_name(client: Any) -> str:
    """Resolve the active provider name for local clients, if available."""
    runtime_override = str(getattr(client, "provider_override", None) or "").strip()

    # Only local AgentClient instances have a resolver-backed provider choice.
    if hasattr(client, "data_manager"):
        workspace_path = getattr(client, "workspace_path", None)
        if workspace_path:
            try:
                from lobster.core.config_resolver import ConfigResolver

                resolver = ConfigResolver(workspace_path=Path(workspace_path))
                provider_name, _ = resolver.resolve_provider(
                    runtime_override=runtime_override or None
                )
                resolved = str(provider_name or "").strip()
                if resolved:
                    return resolved
            except Exception as swallowed:
                _note_suppressed("provider name lookup", swallowed)

    fallback = runtime_override or str(getattr(client, "provider", None) or "").strip()
    return fallback


def _emit_provider_status(bridge: _LightBridge, client: Any) -> None:
    """Push the current provider + model into Go status state."""
    provider_name = _resolve_active_provider_name(client) or "auto"
    bridge.send("status", {"text": f"Provider: {provider_name}"})

    model_name = str(
        getattr(client, "model_override", None) or getattr(client, "model", None) or ""
    ).strip()
    # Without an override (after a provider switch, or no --model) name the model
    # the supervisor resolves to; otherwise the footer keeps the previous one.
    # shortcut: local Ollama is skipped, its default asks the server (up to 5 s)
    # after every command; resolve it from a cache if its footer is reported stale.
    if (
        not model_name
        and provider_name not in ("auto", "ollama")
        and hasattr(client, "data_manager")
    ):
        try:
            from lobster.cli_internal.commands.light.config_commands import _chat_model

            model_name = (
                _chat_model(provider_name, getattr(client, "workspace_path", None))
                or ""
            )
        except Exception as swallowed:
            _note_suppressed("model name lookup", swallowed)
    if model_name:
        bridge.send("status", {"text": f"Model: {model_name}"})


def _emit_startup_diagnostic(
    bridge: _LightBridge, diagnostic: StartupDiagnostic
) -> None:
    """Render a fatal startup diagnostic through the Go protocol surface."""
    bridge.send("spinner", {"active": False})
    bridge.send(
        "alert",
        {
            "level": diagnostic.level,
            "message": format_startup_diagnostic_text(diagnostic),
        },
    )
    bridge.send("status", {"text": h("Initialization failed")})


def _await_startup_diagnostic_ack(bridge: _LightBridge) -> None:
    """Keep a fatal startup diagnostic visible until the operator exits it."""
    bridge.send(
        "confirm",
        {
            "title": h("Startup failed"),
            "message": h("Press Enter to exit."),
            "default": True,
        },
        msg_id=_STARTUP_DIAGNOSTIC_CONFIRM_ID,
    )

    while True:
        event = bridge.recv_event(timeout=None)
        if event is None:
            return

        msg_type = str(event.get("type", "") or "")
        if msg_type == "quit":
            return
        if (
            msg_type == "confirm_response"
            and str(event.get("id", "") or "") == _STARTUP_DIAGNOSTIC_CONFIRM_ID
        ):
            return
        if (
            msg_type == "component_response"
            and str(event.get("id", "") or "") == _STARTUP_DIAGNOSTIC_CONFIRM_ID
        ):
            return


# How long the Go TUI waits for a human answer before ending the paused turn.
# A bridge sets ``decision_timeout = None`` to wait without a timer.
DECISION_TIMEOUT_S = 300


def _decision_timeout(bridge: Any) -> Optional[float]:
    return getattr(bridge, "decision_timeout", DECISION_TIMEOUT_S)


def _await_confirm_response(bridge: _LightBridge, msg_id: str) -> bool:
    """Block until the Go TUI resolves a confirm component."""
    while True:
        event = bridge.recv_event(timeout=_decision_timeout(bridge))
        if event is None:
            return False

        msg_type = str(event.get("type", "") or "")
        event_id = str(event.get("id", "") or "")

        if msg_type == "quit":
            return False

        if msg_type == "confirm_response" and event_id == msg_id:
            payload = event.get("payload", {})
            return bool(payload.get("confirm", False))

        if msg_type == "component_response" and event_id == msg_id:
            payload = event.get("payload", {})
            data = payload.get("data", payload)
            if not isinstance(data, dict):
                return False
            if data.get("action") == "cancel":
                return False
            return bool(data.get("confirmed", False))


def _protocol_confirm(
    bridge: _LightBridge,
    question: str,
    *,
    title: str = "Confirm",
    default: bool = False,
) -> bool:
    """Render a confirm component in Go TUI slash-command flows."""
    msg_id = str(uuid.uuid4())
    bridge.send(
        "component_render",
        {
            "component": "confirm",
            "data": {
                "question": question,
                "default": default,
            },
        },
        msg_id=msg_id,
    )
    return _await_confirm_response(bridge, msg_id)


def _build_go_tui_exit_footer_lines(client: Any) -> List[str]:
    """Build post-exit footer lines for Go chat mode."""
    lines: List[str] = []

    session = str(getattr(client, "session_id", "") or "").strip()
    if session:
        lines.append(
            h("Session: {session} (use --session-id latest to continue)").format(
                session=session
            )
        )

    lines.append(h("Feedback: {url}").format(url=_FEEDBACK_URL))
    lines.append(h("Issues: {url}").format(url=_ISSUES_URL))
    lines.append(h("Contact: {email}").format(email=_SUPPORT_EMAIL))

    provider_name = _resolve_active_provider_name(client)
    model_name = str(
        getattr(client, "model_override", None) or getattr(client, "model", None) or ""
    ).strip()
    runtime_parts: List[str] = []
    if provider_name:
        runtime_parts.append(f"provider={provider_name}")
    if model_name:
        runtime_parts.append(f"model={model_name}")
    if runtime_parts:
        lines.append(h("Runtime: {parts}").format(parts=" ".join(runtime_parts)))

    token_summary = _safe_minimal_token_summary(client)
    if token_summary:
        lines.append(token_summary)

    lines.append(h("Next steps:"))
    lines.append(h("  Resume: lobster chat --ui go --session-id latest"))
    lines.append(h("  New chat: lobster chat --ui go"))
    lines.append(h("  Help: lobster --help"))
    return lines


def _emit_go_tui_exit_footer(client: Any) -> None:
    """Print Go chat exit footer to stdout after TUI teardown."""
    try:
        lines = _build_go_tui_exit_footer_lines(client)
        if not lines:
            return
        sys.stdout.write("\n")
        for line in lines:
            sys.stdout.write(f"{line}\n")
        sys.stdout.write("\n")
        sys.stdout.flush()
    except Exception:
        # Never let footer rendering block CLI exit.
        return


def _path_completion_suggestions(prefix: str, limit: int = 50) -> List[str]:
    """Return path-like completion candidates for the provided prefix."""
    prefix = (prefix or "").strip()
    expanded = os.path.expanduser(prefix) if prefix else ""

    if prefix.endswith(("/", "\\")):
        base_input = prefix
        base_expanded = expanded or "."
        typed = ""
    else:
        slash_idx = max(prefix.rfind("/"), prefix.rfind("\\"))
        base_input = prefix[: slash_idx + 1] if slash_idx >= 0 else ""
        base_expanded = expanded[: slash_idx + 1] if slash_idx >= 0 else "."
        typed = prefix[slash_idx + 1 :] if slash_idx >= 0 else prefix

    try:
        base_path = Path(base_expanded or ".")
        entries = list(base_path.iterdir())
    except Exception:
        return []

    out: List[str] = []
    typed_lower = typed.lower()
    for entry in entries:
        name = entry.name
        if typed and not name.lower().startswith(typed_lower):
            continue
        candidate = f"{base_input}{name}"
        try:
            if entry.is_dir():
                candidate += "/"
        except OSError:
            continue
        out.append(candidate)

    out = sorted(set(out), key=lambda s: s.lower())
    return out[:limit]


def _workspace_load_suggestions(client: Any, prefix: str, limit: int = 50) -> List[str]:
    """Suggest workspace dataset names plus fallback filesystem paths."""
    suggestions: List[str] = []
    try:
        data_manager = getattr(client, "data_manager", None)
        available = getattr(data_manager, "available_datasets", None)
        if isinstance(available, dict):
            pfx = (prefix or "").lower()
            for name in available.keys():
                if not isinstance(name, str):
                    continue
                if pfx and not name.lower().startswith(pfx):
                    continue
                suggestions.append(name)
    except Exception as swallowed:
        _note_suppressed("workspace suggestions", swallowed)

    suggestions.extend(_path_completion_suggestions(prefix, limit=limit))
    deduped = sorted(set(suggestions), key=lambda s: s.lower())
    return deduped[:limit]


def _quote_completion_token(token: str) -> str:
    """Quote completion token when it contains whitespace or quotes."""
    if not token:
        return token
    if any(ch.isspace() for ch in token) or '"' in token:
        escaped = token.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return token


def _prefix_completion_suggestions(
    command: str, items: List[str], limit: int = 50
) -> List[str]:
    """Format candidate tokens as full command-line completion suggestions."""
    command = (command or "").strip()
    if not command:
        return []
    formatted: List[str] = []
    for item in items:
        token = _quote_completion_token((item or "").strip())
        if not token:
            continue
        formatted.append(f"{command} {token}")
    deduped = sorted(set(formatted), key=lambda s: s.lower())
    return deduped[:limit]


def _infer_completion_from_input(text: str) -> Tuple[str, str]:
    """Best-effort fallback parser for completion requests."""
    text = (text or "").lstrip()
    if text.startswith("/read "):
        return "/read", text[len("/read ") :]
    if text == "/read":
        return "/read", ""
    if text.startswith("/open "):
        return "/open", text[len("/open ") :]
    if text == "/open":
        return "/open", ""
    if text.startswith("/workspace load "):
        return "/workspace load", text[len("/workspace load ") :]
    if text == "/workspace load":
        return "/workspace load", ""
    return "", ""


def _handle_completion_request(bridge: _LightBridge, client: Any, event: dict) -> None:
    """Handle completion_request by returning best-effort suggestions quickly."""
    payload = event.get("payload", {}) or {}
    req_id = str(event.get("id", "") or "")
    command = str(payload.get("command", "") or "").strip().lower()
    prefix = str(payload.get("prefix", "") or "")
    if not command:
        command, inferred_prefix = _infer_completion_from_input(
            str(payload.get("input", "") or "")
        )
        if not prefix:
            prefix = inferred_prefix

    try:
        if command in {"/read", "/open"}:
            raw = _path_completion_suggestions(prefix)
            suggestions = _prefix_completion_suggestions(command, raw)
        elif command == "/workspace load":
            raw = _workspace_load_suggestions(client, prefix)
            suggestions = _prefix_completion_suggestions(command, raw)
        else:
            suggestions = []
        bridge.send(
            "completion_response",
            {"suggestions": suggestions},
            msg_id=req_id,
        )
    except Exception as exc:
        bridge.send(
            "completion_response",
            {"suggestions": [], "error": str(exc)},
            msg_id=req_id,
        )


def _save_session_json_if_available(client: Any) -> None:
    """Persist session transcript when the client supports it."""
    if hasattr(client, "_save_session_json"):
        try:
            client._save_session_json()
        except Exception as swallowed:
            _note_suppressed("session save", swallowed)


def _resolve_go_chat_session_target(
    workspace: Optional[str],
    session_id: Optional[str],
) -> Tuple[Optional[Path], Optional[str]]:
    """Resolve session continuation target for Go chat.

    Returns:
        ``(session_file_to_load, session_id_for_client)``
    """
    if not session_id:
        return None, None

    from lobster.cli_internal.commands.heavy.session_infra import (
        resolve_session_continuation,
    )
    from lobster.core.workspace import resolve_workspace

    workspace_path = resolve_workspace(explicit_path=workspace, create=True)
    (
        session_file_to_load,
        session_id_for_client,
        found_existing_session,
    ) = resolve_session_continuation(workspace_path, session_id)

    # Match classic chat behavior: unresolved "latest" creates a new session.
    if session_id == "latest" and not found_existing_session:
        return None, None

    return session_file_to_load, session_id_for_client


def _maybe_restore_go_session_transcript(
    bridge: _LightBridge,
    client: Any,
    session_file_to_load: Optional[Path],
) -> None:
    """Load persisted session transcript when available."""
    if session_file_to_load is None:
        return

    try:
        load_result = client.load_session(session_file_to_load)
        messages_loaded = load_result.get("messages_loaded", 0)
        if messages_loaded:
            bridge.send(
                "status",
                {
                    "text": h("Loaded {count} previous messages").format(
                        count=messages_loaded
                    )
                },
            )
    except Exception as exc:
        bridge.send(
            "alert",
            {
                "level": "warning",
                "message": h("Failed to restore session transcript: {error}").format(
                    error=exc
                ),
            },
        )


# ---------------------------------------------------------------------------
# Event loop
# ---------------------------------------------------------------------------


def _go_tui_event_loop(bridge: _LightBridge, client: Any) -> None:
    """Main event loop: dispatch messages from the Go TUI to the client."""
    from lobster.core.catalog.factory import recorded_run_status

    # The session's catalog run ends as its last turn did (a chat without one,
    # completed); a failure of the loop itself, errored.
    with recorded_run_status(client, session=True):
        _dispatch_events(bridge, client)


def _dispatch_events(bridge: _LightBridge, client: Any) -> None:
    cancel_event = threading.Event()
    bridge.cancel_event = cancel_event
    while True:
        event = bridge.recv_event(timeout=None)
        if event is None:
            break
        msg_type = event.get("type", "")
        if msg_type == "quit":
            _save_session_json_if_available(client)
            break
        elif msg_type == "cancel":
            cancel_event.set()
        elif msg_type == "input":
            cancel_event.clear()
            if _cancelled_before_start(bridge):
                cancel_event.set()
            content = event.get("payload", {}).get("content", "")
            _dispatch_user_query(bridge, client, content, cancel_event)
        elif msg_type == "slash_command":
            payload = event.get("payload", {})
            command = payload.get("command", "")
            args = payload.get("args", "")
            _handle_slash_command(bridge, client, command, args)
        elif msg_type == "completion_request":
            _handle_completion_request(bridge, client, event)
        elif msg_type == "decision_answer":
            _refuse_answer_outside_a_wait(bridge, client, event)


def _cancelled_before_start(bridge: Any) -> bool:
    # Only StdioBridge latches a cancel that beat its input to the event loop;
    # the Go TUI bridge has no such hook and keeps its behaviour.
    check = getattr(bridge, "cancelled_before_start", None)
    return bool(check and check())


def _dispatch_user_query(
    bridge: _LightBridge,
    client: Any,
    text: str,
    cancel_event: threading.Event,
) -> None:
    """Call _handle_user_query with optional cancel support when available."""
    try:
        params = inspect.signature(_handle_user_query).parameters
    except (TypeError, ValueError):
        params = {}

    if "cancel_event" in params:
        _handle_user_query(bridge, client, text, cancel_event=cancel_event)
        return

    _handle_user_query(bridge, client, text)


class _TurnState:
    """Tracks how one chat turn ends so the TUI is told exactly once.

    A turn ends in exactly one of these outcomes, each sent as a terminal
    ``done`` message:

    * ``""``          – completed normally
    * ``"cancelled"`` – cancelled by the user, or abandoned while waiting on a
      human-in-the-loop prompt (the TUI discards the unfinished output)
    * ``"error"``     – failed; the TUI keeps any partial text but marks it
      incomplete

    ``done`` with ``"interrupt"`` only *pauses* the turn for a prompt and is not
    terminal. Older TUI builds treat unknown summaries as a normal completion,
    so the outcome strings stay within the existing ``done.summary`` field.
    """

    __slots__ = ("settled", "saw_error", "summary", "reason")

    def __init__(self) -> None:
        self.settled = False
        self.saw_error = False
        self.summary: Optional[str] = None
        self.reason: Optional[str] = None  # the error class, when one ended it


def _settle_turn(bridge: _LightBridge, turn: _TurnState, summary: str) -> bool:
    """Send the terminal ``done`` for *turn* unless one was already sent."""
    if turn.settled:
        return False
    turn.settled = True
    turn.summary = summary
    bridge.send("done", {"summary": summary})
    return True


def _settle_cancelled(
    bridge: _LightBridge, turn: _TurnState, query_start: float
) -> None:
    if _settle_turn(bridge, turn, "cancelled"):
        duration = time.time() - query_start
        bridge.send(
            "status",
            {"text": h("Cancelled after {seconds}s").format(seconds=f"{duration:.1f}")},
        )
    bridge.send("spinner", {"active": False})


def _settle_unfinished_stream(
    bridge: _LightBridge,
    turn: _TurnState,
    cancel_event: Optional[threading.Event],
    query_start: float,
) -> None:
    """Close a turn whose stream ended without a ``complete`` event.

    The client ends a stream silently after a cancellation, and after a failure
    it has already reported through an ``error`` event; neither produces
    ``complete``. Without an explicit outcome the TUI would stay stuck in a
    running state and fold the next answer into the unfinished one.
    """
    if turn.settled:
        return
    if cancel_event is not None and cancel_event.is_set():
        _settle_cancelled(bridge, turn, query_start)
        return
    if not turn.saw_error:
        bridge.send(
            "alert",
            {"level": "warning", "message": h("The response ended unexpectedly.")},
        )
    bridge.send("spinner", {"active": False})
    _settle_turn(bridge, turn, "error")


# How a settled turn ends the session's catalog run.
_TURN_RUN_STATUS = {
    "": ("completed", None),
    "cancelled": ("aborted", "cancelled"),
    "error": ("errored", "error"),
}


def _note_turn_status(client: Any, turn: _TurnState) -> None:
    from lobster.core.catalog.factory import note_run_status

    if turn.summary in _TURN_RUN_STATUS:
        status, reason = _TURN_RUN_STATUS[turn.summary]
        if status != "completed":
            reason = turn.reason or reason
        note_run_status(client, status, reason=reason)


def _handle_user_query(
    bridge: _LightBridge,
    client: Any,
    text: str,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Forward a user query to the Lobster client and stream results back.

    Implements the resume loop pattern for HITL interrupts:
    stream → detect interrupt → render component → collect response → resume → stream.

    Every exit path settles the turn with one terminal ``done`` (see
    :class:`_TurnState`); a HITL interrupt pauses the turn and is not terminal.
    """
    from lobster.core.catalog.factory import note_run_status
    from lobster.core.runs import DecisionError, runs_for

    bridge.send("spinner", {"active": True})
    query_start = time.time()
    is_first = True
    stream_source: Any = None  # Will be set to the generator each iteration.
    turn = _TurnState()
    note_run_status(client, None)  # no end status while the turn runs
    runs = runs_for(client)
    forward_run_events = getattr(bridge, "forward_run_events", False)
    run = None
    forwarded: Dict[str, int] = {}  # run id -> seq of the last run_state sent

    def forward_state(event: Dict[str, Any]) -> None:
        if event["type"] != "run_state":  # never another record as a run_state
            return
        forwarded[event["run_id"]] = event["seq"]
        bridge.send(
            "run_state", {k: v for k, v in event.items() if k not in ("type", "seq")}
        )

    try:
        try:
            while True:
                # Build the stream: first iteration starts a run, later ones resume.
                if is_first:
                    run = runs.start(text, cancel_event=cancel_event)
                    stream_source = run.stream()
                    is_first = False
                # else: stream_source was set by the resume path below.

                interrupt_event = None
                cancelled = False

                for event in stream_source:
                    if cancel_event and cancel_event.is_set():
                        cancelled = True
                        break
                    etype = event["type"]
                    if etype == "decision_required":
                        interrupt_event = event
                        break  # Exit inner loop to handle interrupt.
                    if etype == "run_state":
                        if forward_run_events:
                            forward_state(event)
                        continue
                    _forward_stream_event(bridge, client, event, query_start, turn=turn)

                if cancelled:
                    stream_source.close()  # records a running run as cancelled
                    # A run cancelled as its question arrived is still waiting:
                    # end it and its decision too (a no-op on an ended run).
                    runs.end(run.run_id)
                    if forward_run_events:
                        _forward_run_end(runs, run, forward_state, forwarded)
                    _settle_cancelled(bridge, turn, query_start)
                    return

                if interrupt_event is None:
                    # The stream ended: normally via a complete event, otherwise
                    # (silent cancel, reported failure) it must be settled here.
                    _settle_unfinished_stream(bridge, turn, cancel_event, query_start)
                    return

                # --- HITL interrupt: render component and await user response ---
                # Flush any streamed text to scrollback BEFORE rendering the
                # component so the supervisor's question is visible while the
                # user interacts with the HITL widget.
                bridge.send("done", {"summary": "interrupt"})
                turn.saw_error = False  # the resumed stream is judged on its own

                batch = [
                    e
                    for e in run.events
                    if e["type"] == "decision_required"
                    and runs.decisions[e["decision_id"]].state == "pending"
                ]
                outcome, reply = (
                    ("unsupported", None)
                    if len(batch) > 1  # one decision at a time in 1.3
                    else _handle_interrupt(bridge, interrupt_event)
                )
                origin = run
                while outcome == "answer":
                    try:
                        run = runs.answer(
                            reply["decision_id"],
                            reply["answer"],
                            source=reply["source"],
                            request_version=reply["request_version"],
                            comment=reply["comment"],
                            cancel_event=cancel_event,
                        )
                        break
                    except DecisionError as exc:
                        # A refused answer never changes the run: keep waiting.
                        _send_refusal(
                            bridge,
                            exc,
                            runs.decisions.get(interrupt_event["decision_id"]),
                        )
                        outcome, reply = _handle_interrupt(
                            bridge, interrupt_event, render=False
                        )
                if outcome != "answer":
                    # Nobody answered, or this view cannot present the question:
                    # the paused run will never continue, so end it. The TUI
                    # discards nothing it already printed (the question was
                    # flushed above).
                    if outcome == "unsupported" and forward_run_events:
                        # stdio only: the Go TUI wire stays as it was.
                        bridge.send(
                            "alert",
                            {
                                "level": "warning",
                                "message": h(
                                    "This view cannot show Lobster's question, so the run was stopped."
                                ),
                                "code": "decision_unsupported",
                            },
                        )
                    reason = (
                        "decision_unsupported"
                        if outcome == "unsupported"
                        else "decision_abandoned"
                    )
                    runs.cancel(run.run_id, reason=reason)
                    if forward_run_events:
                        _forward_run_end(runs, run, forward_state, forwarded)
                    bridge.send("spinner", {"active": False})
                    _settle_turn(bridge, turn, "cancelled")
                    return

                # Resume the graph with the user's response.
                bridge.send("spinner", {"active": True, "label": h("resuming")})
                if forward_run_events and origin.state == "completed":
                    # The origin's terminal ``completed {resumed_by}``.
                    _forward_run_end(runs, origin, forward_state, forwarded)
                stream_source = run.stream()
                # Continue the while loop to process the resumed stream.

        except KeyboardInterrupt:
            if forward_run_events and run is not None:
                _forward_run_end(runs, run, forward_state, forwarded)
            bridge.send(
                "alert", {"level": "warning", "message": h("Query interrupted")}
            )
            bridge.send("spinner", {"active": False})
            _settle_turn(bridge, turn, "cancelled")
        except Exception as exc:
            if forward_run_events and run is not None:
                error = {"code": "exception", "message": str(exc), "retryable": False}
                _forward_run_end(runs, run, forward_state, forwarded, error=error)
            turn.reason = type(exc).__name__
            title, friendly = _friendly_error(str(exc))
            bridge.send(
                "alert", {"level": "error", "title": title, "message": friendly}
            )
            bridge.send("spinner", {"active": False})
            _settle_turn(bridge, turn, "error")
    finally:
        # The session's catalog run ends as its latest turn did.
        _note_turn_status(client, turn)


def _forward_run_end(runs, run, forward_state, forwarded, error=None) -> None:
    """stdio: a run the turn dropped still ends with one terminal run_state."""
    end = runs.end(run.run_id, error=error) or next(
        (e for e in reversed(run.events) if e["type"] == "run_state"), None
    )
    if end is not None and end["seq"] > forwarded.get(run.run_id, 0):
        forward_state(end)


# Response types the bridge accepts as HITL answers from the Go TUI.
_COMPONENT_RESPONSE_TYPES = frozenset(
    {"component_response", "confirm_response", "select_response"}
)


def _handle_interrupt(
    bridge: _LightBridge, interrupt_event: dict, *, render: bool = True
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Send component_render to the Go TUI and wait for the user's response.

    Returns ``("answer", reply)``; ``("abandoned", None)`` when the wait timed
    out or was cancelled (quit, cancel, the user dismissed the component); or
    ``("unsupported", None)`` when the component failed to render. *render*
    False waits again after a refused answer without drawing twice.
    """
    data = interrupt_event.get("data", {})
    decision_id = interrupt_event.get("decision_id")
    if _is_decision_request(data):
        if not getattr(bridge, "forward_run_events", False):
            # The Go TUI draws ask_user's question on its own screens, again
            # after a refused answer (its screen closed on submit).
            return _ask_on_screens(bridge, interrupt_event)
        from lobster.cli_internal.decision_screens import fallback_prompt

        # A stdio host gets it under one component name, as the protocol
        # requires, with the whole question as text for a host that can't draw
        # it, and answers below with decision_answer, like any other question.
        data = {
            "component": "ask/1",
            "data": data,
            "fallback_prompt": fallback_prompt(data),
        }
    # The render's message id is the decision id, so a host answers by it.
    msg_id = decision_id or str(uuid.uuid4())

    if render:
        bridge.send("spinner", {"active": False})
        bridge.send("component_render", data, msg_id=msg_id)

    # Block waiting for the Go TUI to send back the response.
    while True:
        resp = bridge.recv_event(timeout=_decision_timeout(bridge))
        if resp is None:
            # Timeout — treat as cancelled.
            return "abandoned", None

        resp_type = resp.get("type", "")
        if resp_type == "decision_answer":
            reply, problem = _decision_answer_fields(resp.get("payload"))
            if problem:
                _send_refusal_code(
                    bridge,
                    "bad_answer",
                    problem,
                    decision_id,
                    interrupt_event.get("request_version"),
                )
                continue
            return "answer", reply
        if resp_type in _COMPONENT_RESPONSE_TYPES:
            payload = resp.get("payload", {})
            # The Go TUI is the scientist's own screen: its answers are human.
            reply = {
                "decision_id": str(resp.get("id") or decision_id),
                "request_version": None,
                "source": "human",
                "comment": None,
            }
            # confirm_response → {"confirmed": bool}
            if resp_type == "confirm_response":
                return "answer", {
                    **reply,
                    "answer": {"confirmed": payload.get("confirm", False)},
                }
            # select_response → {"selected": str, "index": int}
            if resp_type == "select_response":
                return "answer", {
                    **reply,
                    "answer": {
                        "selected": payload.get("value", ""),
                        "index": payload.get("index", 0),
                    },
                }
            # component_response → check action before accepting.
            data = payload.get("data", payload)
            action = (
                data.get("action", "submit") if isinstance(data, dict) else "submit"
            )
            if action == "error":
                # The component failed to render: never continue on garbage.
                return "unsupported", None
            if action == "cancel":
                return "abandoned", None
            return "answer", {**reply, "answer": data}

        if resp_type == "quit":
            return "abandoned", None
        if resp_type == "cancel":
            return "abandoned", None
        # Other message types (heartbeat, resize, etc.) — ignore and keep waiting.


_DECISION_ANSWER_FIELDS = {
    "decision_id",
    "request_version",
    "answer",
    "source",
    "comment",
}


def _decision_answer_fields(
    payload: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a ``decision_answer`` payload; returns ``(reply, problem)``."""
    if not isinstance(payload, dict):
        return None, "decision_answer needs a payload object"
    missing = {"decision_id", "request_version", "answer", "source"} - set(payload)
    if missing:
        return None, f"decision_answer is missing {', '.join(sorted(missing))}"
    extra = set(payload) - _DECISION_ANSWER_FIELDS
    if extra:
        return None, f"decision_answer has unknown fields {', '.join(sorted(extra))}"
    version = payload["request_version"]
    if not isinstance(version, int) or isinstance(version, bool):
        return None, "request_version must be an integer"
    if not isinstance(payload["decision_id"], str):
        return None, "decision_id must be a string"
    if not isinstance(payload["source"], str):
        return None, "source must be a string"
    if not isinstance(payload.get("comment", ""), str):
        return None, "comment must be a string"
    return {
        "decision_id": payload["decision_id"],
        "request_version": version,
        "answer": payload["answer"],
        "source": payload["source"],
        "comment": payload.get("comment"),
    }, None


def _send_refusal_code(
    bridge: _LightBridge,
    code: str,
    message: str,
    decision_id: Optional[str],
    request_version: Optional[int] = None,
    **details: Any,
) -> None:
    alert = {"level": "error", "message": message, "code": code}
    if decision_id:
        alert["decision_id"] = decision_id
    if request_version is not None:
        alert["request_version"] = request_version
    bridge.send("alert", {**alert, **{k: v for k, v in details.items() if v}})


def _send_refusal(bridge: _LightBridge, exc: Any, decision: Any) -> None:
    """Report a refused answer; *decision* is the one it named, if known."""
    _send_refusal_code(
        bridge,
        exc.code,
        str(exc),
        getattr(decision, "decision_id", None),
        getattr(decision, "request_version", None),
        **getattr(exc, "details", {}),
    )


def _refuse_answer_outside_a_wait(
    bridge: _LightBridge, client: Any, event: Dict[str, Any]
) -> None:
    """An answer that arrives while no question is open changes nothing."""
    from lobster.core.runs import DecisionError, runs_for

    payload = event.get("payload") or {}
    decision_id = payload.get("decision_id") if isinstance(payload, dict) else None
    if not isinstance(decision_id, str):
        _send_refusal_code(bridge, "bad_answer", "decision_id must be a string", None)
        return
    decision = runs_for(client).decisions.get(decision_id)
    if decision is None or decision.state == "pending":
        exc = DecisionError("unknown_decision", f"no open decision {decision_id}")
    elif decision.state == "answered":
        exc = DecisionError(
            "already_answered",
            f"decision {decision_id} was already answered",
            resumed_by=decision.resumed_by,
        )
    else:
        exc = DecisionError(
            "rejected_cancelled", f"decision {decision_id} was cancelled"
        )
    _send_refusal(bridge, exc, decision)


# An ask_user DecisionRequest screen waits for its answer with no deadline:
# a run without an answer stays paused for as long as the process lives. Only
# the user (quit, cancel) or the TUI going away ends the wait. (Other
# components keep _handle_interrupt's wait.)


class _QuitTurn(Exception):
    """The user quit or cancelled the turn, or the TUI is gone."""


class _ScreenFailed(Exception):
    """The TUI couldn't show a component (its Init or drawing failed)."""

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


def _is_decision_request(data: Any) -> bool:
    """True for an ask_user DecisionRequest payload (schema lobster.ask/1)."""
    from lobster.services.interaction.component_schemas import SCHEMA_VERSION

    return isinstance(data, dict) and data.get("schema") == SCHEMA_VERSION


def _ask_on_screens(
    bridge: _LightBridge, interrupt_event: dict
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Ask a DecisionRequest on the Go screens; the reply for ``runs.answer``.

    Every outcome of the screens (submit, defer, cancel, free text) is an
    answer, so the supervisor learns about it; only quitting the turn or the
    TUI going away abandons the run.
    """
    bridge.send("spinner", {"active": False})
    try:
        answer = _answer_interrupt(bridge, interrupt_event.get("data", {}))
    except _QuitTurn:
        return "abandoned", None
    # The Go TUI is the scientist's own screen: its answers are human.
    return "answer", {
        "decision_id": interrupt_event.get("decision_id"),
        "request_version": interrupt_event.get("request_version"),
        "answer": answer,
        "source": "human",
        "comment": answer.get("comment"),
    }


def _answer_interrupt(bridge: _LightBridge, data: dict) -> Dict[str, Any]:
    """Show one ask_user DecisionRequest; return its DecisionAnswer as a dict."""
    from lobster.cli_internal.decision_screens import (
        build_answer,
        cannot_show,
        collect,
        fallback_prompt,
        unsupported,
    )

    problems = unsupported(data)
    if problems:
        # Tell the user and the supervisor; never show a broken screen.
        message = "This terminal can't show: " + "; ".join(problems)
        bridge.send("alert", {"level": "warning", "message": message})
        return build_answer(data, "cancel", comment=cannot_show(problems))
    # Every render carries the whole question in words, for an older TUI that
    # can only show it in a text box.
    prompt = fallback_prompt(data)

    def render(component: str, component_data: dict) -> Tuple[str, dict]:
        return _render_component(bridge, component, component_data, prompt)

    try:
        action, answer = collect(data, render)
    except _ScreenFailed as failed:
        # Not the user's cancel: the screen failed, so tell the supervisor why.
        problem = f"this question ({failed.detail})"
        return build_answer(data, "cancel", comment=cannot_show([problem]))
    except _QuitTurn:
        raise
    except Exception as error:
        # A fault while the question was open must not end the turn with
        # the screen still drawn. Only the type is named (the message could
        # carry paths or user data).
        _note_suppressed("decision screen", error)
        reason = f"an error ({type(error).__name__})"
        return _close_unanswered(bridge, data, reason, "")
    return build_answer(data, action, answer)


def _close_unanswered(
    bridge: _LightBridge, data: dict, reason: str, msg_id: str
) -> Dict[str, Any]:
    """Close a screen whose answer will never be read, tell the user, and
    return a cancel for the supervisor saying why (the turn goes on)."""
    from lobster.cli_internal.decision_screens import build_answer

    bridge.send(
        "component_close",
        {"message": f"This question was closed ({reason}); nothing was sent."},
        msg_id=msg_id,
    )
    comment = (
        f"Not answered: the question was closed ({reason}); nothing was "
        "decided. Ask again if it is still needed."
    )
    return build_answer(data, "cancel", comment=comment)


def _render_component(
    bridge: _LightBridge,
    component: str,
    data: dict,
    fallback: Optional[str] = None,
) -> Tuple[str, dict]:
    """Render one Go component and wait for its reply: (action, reply data).

    ``fallback`` is the text an older TUI shows when it can't draw the
    component. Only a reply carrying this render's id is accepted: a late
    answer to an earlier question is ignored instead of being taken as this
    one's answer. Raises _QuitTurn when the user quits or cancels the turn
    or the TUI is gone, and _ScreenFailed when the TUI replies that it
    couldn't show the component. There is no deadline: until then it waits.
    """
    msg_id = str(uuid.uuid4())
    if not fallback:
        fallback = data.get("question") or data.get("label") or "Please respond:"
    bridge.send(
        "component_render",
        {"component": component, "data": data, "fallback_prompt": fallback},
        msg_id=msg_id,
    )
    while True:
        event = bridge.recv_event(timeout=None)
        if event is None:
            raise _QuitTurn()  # the TUI is gone: nobody to tell
        if event.get("type") in ("quit", "cancel"):
            raise _QuitTurn()
        if event.get("type") != "component_response":
            continue  # heartbeats, resizes, ...
        payload = event.get("payload") or {}
        if (payload.get("id") or event.get("id")) != msg_id:
            continue  # a stray reply to an earlier render
        reply = dict(payload.get("data") or {})
        action = reply.pop("action", "submit")
        if action == "error":
            detail = reply.get("detail") or reply.get("error") or "unknown error"
            bridge.send(
                "alert",
                {"level": "error", "message": f"Couldn't show the question: {detail}"},
            )
            raise _ScreenFailed(detail)
        return action, reply


def _forward_stream_event(
    bridge: _LightBridge,
    client: Any,
    event: dict,
    query_start: float,
    turn: Optional[_TurnState] = None,
) -> None:
    """Forward a single stream event to the Go TUI.

    When *turn* is given, ``complete`` settles it through the exactly-once
    guard and ``error`` is remembered so a stream that ends without ``complete``
    is reported as failed rather than silently finished.
    """
    etype = event["type"]
    if etype == "content_delta":
        bridge.send("text", {"content": event["delta"], "markdown": True})
    elif etype == "agent_change":
        bridge.send(
            "agent_transition",
            {
                "to": event.get("agent", ""),
                "kind": "activity",
                "status": event.get("status", "working"),
                "reason": event.get("status", "working"),
            },
        )
    elif etype == "complete":
        if turn is None:
            bridge.send("done", {"summary": ""})
        else:
            _settle_turn(bridge, turn, "")
        duration = time.time() - query_start
        status_parts = [_format_usage(client)]
        status_parts.append(h("Duration: {seconds}s").format(seconds=f"{duration:.1f}"))
        bridge.send("status", {"text": " · ".join(status_parts)})
        bridge.send("spinner", {"active": False})
    elif etype == "context_compaction":
        bridge.send(
            "alert",
            {
                "level": "info",
                "message": _format_context_compaction_notice(event),
            },
        )
    elif etype == "error":
        if turn is not None:
            turn.saw_error = True
        error_msg = str(event.get("error", "Unknown error"))
        title, friendly = _friendly_error(error_msg)
        if event.get("is_rate_limit") or "rate limit" in error_msg.lower():
            bridge.send(
                "alert",
                {
                    "level": "warning",
                    "title": h("Rate Limited"),
                    "message": friendly,
                },
            )
        else:
            bridge.send(
                "alert",
                {
                    "level": "error",
                    "title": title,
                    "message": friendly,
                },
            )
        bridge.send("spinner", {"active": False})


def _handle_slash_command(
    bridge: _LightBridge,
    client: Any,
    cmd: str,
    args: str = "",
) -> None:
    """Execute a slash command via Python and stream results to the Go TUI.

    Go handles /help, /clear, /exit, /data natively -- they never arrive here.
    Everything else is executed through the OutputAdapter pipeline.
    """
    full_cmd = cmd if cmd.startswith("/") else f"/{cmd}"
    args = (args or "").strip()
    if args:
        full_cmd = f"{full_cmd} {args}"

    # Show spinner while heavy imports load (~1-2s first time).
    bridge.send("spinner", {"active": True, "label": h("running command")})

    try:
        from lobster.cli_internal.commands.output_adapter import ProtocolOutputAdapter

        output = ProtocolOutputAdapter(
            bridge.send,
            confirm_fn=lambda question: _protocol_confirm(bridge, question),
        )

        from lobster.cli_internal.commands.heavy.session_infra import (
            _add_command_to_history,
        )
        from lobster.cli_internal.commands.heavy.slash_commands import _execute_command

        command_summary = _execute_command(
            full_cmd,
            client,
            original_command=full_cmd,
            output=output,
        )
        if command_summary:
            _add_command_to_history(client, full_cmd, command_summary)
    except Exception as exc:
        try:
            from lobster.cli_internal.commands.heavy.session_infra import (
                _add_command_to_history,
            )

            error_summary = f"Failed: {type(exc).__name__}: {str(exc)[:100]}"
            _add_command_to_history(
                client,
                full_cmd,
                error_summary,
                is_error=True,
            )
        except Exception as swallowed:
            _note_suppressed("slash command error report", swallowed)
        bridge.send("alert", {"level": "error", "message": str(exc)})
    finally:
        _emit_provider_status(bridge, client)
        bridge.send("spinner", {"active": False})
        bridge.send("done", {"summary": ""})


# ---------------------------------------------------------------------------
# Main launcher
# ---------------------------------------------------------------------------


def _open_session_client(
    bridge: Any,
    *,
    workspace: Optional[str] = None,
    session_id: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    debug: bool = False,
    profile_timings: Any = None,
) -> Any:
    """Create the session's client and wire its events to *bridge*.

    Shared by the Go TUI launcher and ``lobster agent --stdio``.
    """
    from lobster.cli_internal.commands.heavy.session_infra import (
        init_client_or_raise_startup_diagnostic,
        set_go_tui_active,
    )

    set_go_tui_active(True)
    session_file_to_load, session_id_for_client = _resolve_go_chat_session_target(
        workspace,
        session_id,
    )

    client = init_client_or_raise_startup_diagnostic(
        workspace=workspace,
        reasoning=False,
        verbose=False,
        debug=debug,
        profile_timings=profile_timings,
        provider_override=provider,
        model_override=model,
        session_id=session_id_for_client,
    )
    _maybe_restore_go_session_transcript(bridge, client, session_file_to_load)

    _emit_provider_status(bridge, client)
    uninstalled = getattr(
        getattr(client, "graph_metadata", None), "uninstalled_experts", None
    )
    if uninstalled:
        from lobster.agents.graph import uninstalled_experts_text

        bridge.send(
            "alert",
            {"level": "warning", "message": uninstalled_experts_text(uninstalled)},
        )

    # Wire the protocol callback handler.
    from lobster.ui.callbacks.protocol_callback import (
        ProtocolCallbackHandler,
    )

    proto_callback = ProtocolCallbackHandler(
        emit_event=lambda msg_type, payload: bridge.send(
            msg_type,
            (
                _normalize_tool_payload(payload)
                if msg_type == "tool_execution"
                else payload
            ),
        )
    )
    client.callbacks.append(proto_callback)

    # Wire modality loaded events to the Go TUI.
    def _on_modality_loaded(name, adata):
        shape = ""
        if hasattr(adata, "shape"):
            shape = f"{adata.shape[0]} obs x {adata.shape[1]} vars"
        bridge.send("modality_loaded", {"name": name, "shape": shape})

    if hasattr(client, "data_manager") and client.data_manager is not None:
        client.data_manager.on_modality_loaded = _on_modality_loaded
    return client


def launch_go_tui_chat(
    binary: str,
    *,
    workspace: Optional[str] = None,
    session_id: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    debug: bool = False,
    profile_timings: Any = None,
    no_intro: bool = False,
    stream: bool = True,
) -> None:
    """Launch the Go TUI and wire it to the Lobster agent client.

    This function is the main entry point.  It spawns the Go binary
    **immediately** (using only stdlib), then performs heavy imports
    while the TUI displays a loading spinner.  This achieves <200ms
    perceived startup time.

    Parameters
    ----------
    binary:
        Absolute path to the ``lobster-tui`` executable.
    workspace:
        Working directory / data workspace path.
    session_id:
        Session identifier for conversation continuity.
    provider:
        LLM provider override (e.g. ``"openrouter"``).
    model:
        LLM model override (e.g. ``"claude-sonnet-4-20250514"``).
    debug:
        If ``True``, capture stderr from the Go process.
    profile_timings:
        Optional profiling configuration.
    stream:
        Whether to use streaming mode (default ``True``).
    """
    # -----------------------------------------------------------------
    # 1. Create pipes and spawn the Go binary (stdlib only)
    # -----------------------------------------------------------------
    theme_name = os.environ.get("LOBSTER_TUI_THEME", "").strip()
    inline_env = os.environ.get("LOBSTER_TUI_INLINE", "1").strip().lower()
    fullscreen_env = os.environ.get("LOBSTER_TUI_FULLSCREEN", "").strip().lower()
    inline_mode = inline_env not in {"0", "false", "no"}
    if fullscreen_env in {"1", "true", "yes"}:
        inline_mode = False

    child_env = _prepare_go_tui_chat_env(
        os.environ,
        workspace=workspace,
        provider=provider,
        model=model,
        no_intro=no_intro,
    )
    # Windows: put the console back even if the TUI is killed before it can.
    console_modes = save_console_modes()

    # Nothing that can fail runs between the pipes and the spawn: Windows
    # makes the child ends inheritable.
    p2g_r, p2g_w = os.pipe()  # Python-to-Go
    g2p_r, g2p_w = os.pipe()  # Go-to-Python
    try:
        (proto_in, proto_out), pipe_kwargs = protocol_pipe_args((p2g_r, g2p_w))
        cmd = [
            binary,
            "chat",
            "--proto-fd-in",
            proto_in,
            "--proto-fd-out",
            proto_out,
        ]
        if theme_name:
            cmd.extend(["--theme", theme_name])
        if inline_mode:
            cmd.append("--inline")
        # argv list without a shell; the binary comes from find_tui_binary_fast().
        proc = subprocess.Popen(  # nosec B603
            cmd,
            # stdout inherited — BubbleTea needs the real terminal to render.
            # Protocol communication uses separate FDs (the pipes), not stdout.
            stderr=subprocess.PIPE if debug else subprocess.DEVNULL,
            text=False,
            **pipe_kwargs,
            **new_group_popen_kwargs(),
            env=child_env,
        )
    except BaseException:
        os.close(p2g_w)
        os.close(g2p_r)
        raise
    finally:
        # The child owns its ends now; also close them when the spawn fails.
        os.close(p2g_r)
        os.close(g2p_w)

    bridge = _LightBridge(proc, p2g_w, g2p_r)
    terminal_quarantine: Optional[_PythonTerminalQuarantine] = None
    rich_output_muted = False
    stop_catalog_alerts: Optional[Callable[[], None]] = None
    client: Any = None
    should_emit_exit_footer = False
    startup_diagnostic: Optional[StartupDiagnostic] = None
    # The UI runs in its own session: resizes reach it only through this forward.
    stop_resize_forward = forward_resizes(proc)

    try:
        # -----------------------------------------------------------------
        # 2. Wait for handshake from Go (Windows scans a new .exe on its
        #    first start, so it gets longer)
        # -----------------------------------------------------------------
        handshake_s = 15.0 if os.name == "nt" else 5.0
        handshake = bridge.recv_event(timeout=handshake_s)
        if handshake is None or handshake.get("type") != "handshake":
            try:
                # poll() can miss a child that is still exiting.
                code = proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                code = None
            reason = (
                f"lobster-tui exited with code {code}"
                if code is not None
                else f"did not receive handshake within {handshake_s:.0f} seconds"
            )
            raise RuntimeError(f"Go TUI handshake failed -- {reason}")

        # Validate protocol compatibility
        hs_payload = handshake.get("payload", {})
        tui_protocol = hs_payload.get("protocol_version", 0)
        tui_version = hs_payload.get("client_version", "unknown")
        if tui_protocol not in _SUPPORTED_PROTOCOL_VERSIONS:
            from lobster.core.component_registry import get_install_command

            bridge.close()
            raise RuntimeError(
                f"Go TUI protocol version {tui_protocol} (binary v{tui_version}) "
                f"is incompatible with this Lobster AI release "
                f"(supported protocols: {_SUPPORTED_PROTOCOL_VERSIONS}). "
                f"Install with: {get_install_command('lobster-ai-tui')}"
            )

        # -----------------------------------------------------------------
        # 3. Tell the TUI to show a loading spinner
        # -----------------------------------------------------------------
        bridge.send("spinner", {"active": True, "label": h("Initializing agents")})

        # -----------------------------------------------------------------
        # 4. Start heartbeat thread
        # -----------------------------------------------------------------
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=_heartbeat_loop,
            args=(bridge, heartbeat_stop),
            daemon=True,
            name="go-tui-heartbeat",
        )
        heartbeat_thread.start()

        # -----------------------------------------------------------------
        # 5. HEAVY IMPORTS (Go is already visible and showing spinner)
        #    Quarantine Python terminal ownership for the full Go-TUI session.
        # -----------------------------------------------------------------
        terminal_quarantine = _PythonTerminalQuarantine.activate()

        from lobster.ui.console_manager import get_console_manager

        rich_output_muted = get_console_manager().mute_terminal_output()

        # The quarantine holds the catalog's warnings back too; the TUI shows them.
        from lobster.core.catalog.notices import listen

        stop_catalog_alerts = listen(
            lambda text: bridge.send("alert", {"level": "warning", "message": text})
        )

        client = _open_session_client(
            bridge,
            workspace=workspace,
            session_id=session_id,
            provider=provider,
            model=model,
            debug=debug,
            profile_timings=profile_timings,
        )

        # -----------------------------------------------------------------
        # 7. Stop heartbeat, signal ready
        # -----------------------------------------------------------------
        heartbeat_stop.set()
        bridge.send("spinner", {"active": False})

        # Send session ID to Go TUI before ready signal.
        try:
            sid = getattr(client, "session_id", None)
            if sid:
                bridge.send("status", {"text": f"Session: {sid}"})
        except Exception as swallowed:
            _note_suppressed("session id status", swallowed)

        bridge.send("ready", {})
        if not inline_mode:
            bridge.send("status", {"text": h("Ready")})

        # -----------------------------------------------------------------
        # 8. Enter event loop
        # -----------------------------------------------------------------
        _go_tui_event_loop(bridge, client)
        should_emit_exit_footer = True
    except StartupDiagnosticError as exc:
        startup_diagnostic = exc.diagnostic
        _emit_startup_diagnostic(bridge, startup_diagnostic)
        _await_startup_diagnostic_ack(bridge)

    finally:
        if stop_catalog_alerts is not None:
            stop_catalog_alerts()  # later warnings reach the terminal again
        bridge.close()
        try:
            from lobster.cli_internal.commands.heavy.session_infra import (
                set_go_tui_active,
            )

            set_go_tui_active(False)
        except Exception as swallowed:
            _note_suppressed("TUI active flag reset", swallowed)

        if client is not None:
            _save_session_json_if_available(client)

        if rich_output_muted:
            try:
                from lobster.ui.console_manager import get_console_manager

                get_console_manager().restore_terminal_output()
            except Exception as swallowed:
                _note_suppressed("console restore", swallowed)

        try:
            if terminal_quarantine is not None:
                terminal_quarantine.restore()
        finally:
            stop_resize_forward()
            restore_console_modes(console_modes)

        if should_emit_exit_footer and client is not None:
            _emit_go_tui_exit_footer(client)

    if startup_diagnostic is not None:
        raise SystemExit(startup_diagnostic.exit_code)


def _prepare_go_tui_chat_env(
    base_env: Dict[str, str],
    *,
    workspace: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    no_intro: bool = False,
) -> Dict[str, str]:
    """Build the child environment for a Go TUI chat session."""
    child_env = dict(base_env)
    child_env["LOBSTER_TUI_PROVIDER"] = (
        provider or child_env.get("LOBSTER_TUI_PROVIDER", "auto")
    ).strip() or "auto"
    if model:
        child_env["LOBSTER_TUI_MODEL"] = model
    child_env["LOBSTER_TUI_WORKSPACE"] = str(workspace or Path.cwd())
    try:
        from lobster.i18n import current_lang

        child_env["LOBSTER_LANG"] = current_lang()
    except Exception:
        child_env.setdefault("LOBSTER_LANG", "en")
    if not child_env.get("LOBSTER_TUI_APP_VERSION"):
        try:
            from lobster.version import __version__

            child_env["LOBSTER_TUI_APP_VERSION"] = __version__
        except Exception as swallowed:
            _note_suppressed("app version lookup", swallowed)
    if no_intro:
        child_env["LOBSTER_TUI_NO_INTRO"] = "1"
    return child_env
