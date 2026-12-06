"""Synchronous subprocess bridge for lobster-tui."""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess  # nosec B404 # used only to launch the terminal UI binary with an argv list
import tempfile
import threading
from pathlib import Path
from typing import Callable, Optional, Sequence

from lobster.cli_internal.process_group import (
    forward_resizes,
    new_group_popen_kwargs,
    protocol_pipe_args,
    restore_console_modes,
    save_console_modes,
    signal_group,
)
from lobster.ui.bridge.protocol import (
    PROTOCOL_VERSION,
    MessageType,
    ProtocolMessage,
    new_request,
)

logger = logging.getLogger(__name__)


class BridgeError(RuntimeError):
    """Raised when the Go TUI bridge fails."""


class GoTUIBridge:
    """Manages JSON-lines IPC with `lobster-tui`."""

    def __init__(
        self,
        binary_path: str,
        *,
        mode: str = "chat",
        theme: str = "",
        debug: bool = False,
    ):
        self.binary_path = str(Path(binary_path))
        self.mode = mode
        self.theme = theme
        self.debug = debug

        self._process: Optional[subprocess.Popen] = None
        self._writer = None
        self._reader = None
        self._read_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._events: "queue.Queue[ProtocolMessage]" = queue.Queue()
        self._pending: dict[str, "queue.Queue[ProtocolMessage]"] = {}
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._running = False
        self._stop_resize_forward: Callable[[], None] = lambda: None

    def start(self) -> None:
        """Start the Go TUI process and protocol loops."""
        if self._running:
            return

        p2g_r, p2g_w = os.pipe()
        g2p_r, g2p_w = os.pipe()

        (proto_in, proto_out), pipe_kwargs = protocol_pipe_args((p2g_r, g2p_w))
        cmd = [
            self.binary_path,
            self.mode,
            "--proto-fd-in",
            proto_in,
            "--proto-fd-out",
            proto_out,
        ]
        if self.theme:
            cmd.extend(["--theme", self.theme])

        stderr_pipe = subprocess.PIPE
        try:
            self._process = subprocess.Popen(  # nosec B603 # argv list for the bundled TUI binary; no shell
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=stderr_pipe,
                text=False,
                **pipe_kwargs,
                **new_group_popen_kwargs(),
            )
        except OSError as e:
            raise BridgeError(f"Failed to start lobster-tui: {e}") from e
        finally:
            # Child owns these now.
            os.close(p2g_r)
            os.close(g2p_w)
        # The UI runs in its own session: resizes reach it only through this forward.
        self._stop_resize_forward = forward_resizes(self._process)

        self._writer = os.fdopen(p2g_w, "w", encoding="utf-8", buffering=1)
        self._reader = os.fdopen(g2p_r, "r", encoding="utf-8", buffering=1)

        self._running = True
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()

        if self._process.stderr:
            self._stderr_thread = threading.Thread(
                target=self._stderr_loop, daemon=True
            )
            self._stderr_thread.start()

        handshake = self.recv_event(timeout=5.0)
        if handshake is None or handshake.type != MessageType.HANDSHAKE.value:
            raise BridgeError("Did not receive valid handshake from lobster-tui")
        version = (handshake.payload or {}).get("protocol_version")
        if version != PROTOCOL_VERSION:
            raise BridgeError(
                f"Protocol mismatch: python={PROTOCOL_VERSION}, go={version}"
            )

    def close(self) -> None:
        """Close bridge and terminate child process."""
        if not self._running:
            return

        self._running = False

        try:
            self.send(MessageType.QUIT.value, {})
        except Exception:
            pass  # nosec B110 # best-effort shutdown message; teardown continues

        try:
            if self._writer:
                self._writer.close()
        except Exception:
            pass  # nosec B110 # best-effort close during teardown
        try:
            if self._reader:
                self._reader.close()
        except Exception:
            pass  # nosec B110 # best-effort close during teardown

        proc = self._process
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

        self._stop_resize_forward()
        self._stop_resize_forward = lambda: None
        self._process = None

    def send(
        self,
        msg_type: str,
        payload: Optional[dict] = None,
        *,
        msg_id: str | None = None,
    ) -> None:
        """Send a non-blocking message to the Go process."""
        msg = ProtocolMessage(type=msg_type, id=msg_id, payload=payload)
        self._send_message(msg)

    def request(
        self, msg_type: str, payload: Optional[dict] = None, *, timeout: float = 30.0
    ) -> Optional[dict]:
        """Send a blocking request and wait for response with matching id."""
        request = new_request(msg_type, payload)
        slot: "queue.Queue[ProtocolMessage]" = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending[request.id or ""] = slot

        self._send_message(request)
        try:
            response = slot.get(timeout=timeout)
            return response.payload or {}
        except queue.Empty as e:
            raise BridgeError(f"Timed out waiting for response to {msg_type}") from e
        finally:
            with self._pending_lock:
                self._pending.pop(request.id or "", None)

    def recv_event(
        self, *, timeout: Optional[float] = None
    ) -> Optional[ProtocolMessage]:
        """Receive next asynchronous event."""
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return None

    def _send_message(self, message: ProtocolMessage) -> None:
        if not self._running or not self._writer:
            raise BridgeError("Bridge is not running")

        line = message.to_json_line()
        with self._write_lock:
            self._writer.write(line + "\n")
            self._writer.flush()

    def _read_loop(self) -> None:
        if not self._reader:
            return

        while self._running:
            try:
                line = self._reader.readline()
            except Exception:
                return

            if not line:
                return

            line = line.strip()
            if not line:
                continue

            try:
                msg = ProtocolMessage.from_json_line(line)
            except json.JSONDecodeError:
                logger.warning("Invalid protocol line from lobster-tui: %s", line[:120])
                continue

            handled = False
            if msg.id:
                with self._pending_lock:
                    slot = self._pending.get(msg.id)
                if slot is not None:
                    slot.put(msg)
                    handled = True

            if not handled:
                self._events.put(msg)

    def _stderr_loop(self) -> None:
        if not self._process or not self._process.stderr:
            return

        while self._running:
            line = self._process.stderr.readline()
            if not line:
                break
            if self.debug:
                try:
                    decoded = line.decode("utf-8", errors="replace").rstrip()
                except Exception:
                    decoded = str(line).rstrip()
                logger.debug("lobster-tui: %s", decoded)


class _NotFromThread(logging.Filter):
    """Drops the records one thread logs."""

    def __init__(self, ident: int) -> None:
        super().__init__()
        self.ident = ident

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread != self.ident


def _write_model_catalog(path: Path, model_catalog: Callable[[], dict]) -> None:
    """Write model_catalog() to path in one step; on any failure write nothing.

    It runs while the wizard owns the terminal, so what it logs is dropped: a
    provider's warning (Ollama Cloud offline) printed over the wizard.
    """
    quiet = _NotFromThread(threading.get_ident())
    handlers = [*logging.getLogger().handlers, *logging.getLogger("lobster").handlers]
    for handler in handlers:
        handler.addFilter(quiet)
    try:
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(model_catalog()), encoding="utf-8")
        os.replace(staged, path)  # the wizard never reads half a file
        error = None
    except Exception as caught:  # the wizard keeps its own lists
        error = caught
    finally:
        for handler in handlers:
            handler.removeFilter(quiet)
    if error is not None:
        logger.debug("init model catalog not written: %s", error)


def run_init_wizard(
    binary_path: str,
    *,
    theme: str = "",
    timeout: Optional[int] = None,
    lamin_default: Optional[bool] = None,
    typed_questions_default: Optional[bool] = None,
    agent_packages: Optional[Sequence[str]] = None,
    model_catalog: Optional[Callable[[], dict]] = None,
) -> dict:
    """Run one-shot Go init wizard and parse its JSON result file.

    Interactive setup has no deadline by default: obtaining a key can take
    longer than five minutes. POSIX terminal attributes and Windows console
    modes are restored before returning control to Python, including timeout
    and interrupt exits.

    model_catalog returns each provider's models for the model step; it runs in
    the background while the wizard starts.
    """
    import sys

    try:
        import termios
    except ImportError:
        termios = None  # Windows does not expose the POSIX terminal API.

    terminal_state = None
    if termios is not None and sys.stdin.isatty():
        try:
            terminal_fd = sys.stdin.fileno()
            terminal_state = (terminal_fd, termios.tcgetattr(terminal_fd))
        except (AttributeError, OSError, termios.error) as error:
            raise BridgeError(
                "Cannot preserve terminal state; use lobster init --ui classic."
            ) from error

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", prefix="lobster-init-", delete=False
    ) as result_file:
        result_path = result_file.name

    cmd = [binary_path, "init", "--result-file", result_path]
    if theme:
        cmd.extend(["--theme", theme])
    from lobster.i18n import current_lang, language_was_explicit

    child_env = os.environ.copy()
    child_env["LOBSTER_LANG"] = current_lang()
    # Ask for the language first unless the user already chose it (--lang or env).
    # Older binaries ignore this variable.
    child_env.pop("LOBSTER_INIT_ASK_LANG", None)
    if not language_was_explicit():
        child_env["LOBSTER_INIT_ASK_LANG"] = "1"
    # Ask the LaminDB question, starting at this answer. Older binaries ignore it
    # and return no answer: the setting then stays as it is.
    child_env.pop("LOBSTER_INIT_LAMIN", None)
    if lamin_default is not None:
        child_env["LOBSTER_INIT_LAMIN"] = "1" if lamin_default else "0"
    # The same for typed questions.
    child_env.pop("LOBSTER_INIT_TYPED_QUESTIONS", None)
    if typed_questions_default is not None:
        child_env["LOBSTER_INIT_TYPED_QUESTIONS"] = (
            "1" if typed_questions_default else "0"
        )
    # The agent packages ticked at the start (default: the wizard's own). Older
    # binaries ignore it.
    child_env.pop("LOBSTER_INIT_PACKAGES", None)
    if agent_packages is not None:
        child_env["LOBSTER_INIT_PACKAGES"] = ",".join(agent_packages)
    # The models offered at the model step. The wizard keeps its own list until
    # the file is there, and older binaries ignore it.
    child_env.pop("LOBSTER_INIT_MODELS_FILE", None)
    models_dir = None
    if model_catalog is not None:
        models_dir = tempfile.mkdtemp(prefix="lobster-init-models-")
        models_path = Path(models_dir) / "models.json"
        child_env["LOBSTER_INIT_MODELS_FILE"] = str(models_path)
        threading.Thread(
            target=_write_model_catalog,
            args=(models_path, model_catalog),
            daemon=True,
        ).start()
    # Windows has no termios: the console modes come back the same way.
    console_modes = save_console_modes()
    try:
        proc = subprocess.run(  # nosec B603 # argv list for the bundled TUI binary; no shell
            cmd,
            text=True,
            timeout=timeout,
            env=child_env,
        )

        try:
            raw_payload = Path(result_path).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            raw_payload = ""

        if raw_payload:
            try:
                payload = json.loads(raw_payload)
            except json.JSONDecodeError as e:
                raise BridgeError("lobster-tui init returned invalid JSON") from e
        else:
            payload = None
    finally:
        try:
            restore_console_modes(console_modes)
            if terminal_state is not None:
                terminal_fd, attributes = terminal_state
                termios.tcsetattr(terminal_fd, termios.TCSANOW, attributes)
        finally:
            try:
                Path(result_path).unlink()
            except FileNotFoundError:
                pass
            if models_dir is not None:
                # A writer still running then fails to write and leaves nothing.
                shutil.rmtree(models_dir, ignore_errors=True)

    if payload is None:
        from signal import SIGINT  # local: this path must not rely on a module import

        if proc.returncode in (130, -SIGINT):  # Ctrl+C, no result written
            return {"cancelled": True, "interrupted": True}
        if proc.returncode != 0:
            raise BridgeError(f"lobster-tui init failed (exit code {proc.returncode})")
        raise BridgeError("lobster-tui init returned empty output")

    if not isinstance(payload, dict):
        raise BridgeError("lobster-tui init JSON payload must be an object")
    return payload
