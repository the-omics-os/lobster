"""One catalog step per tool call: its start, its end, and which call a save is in.

``CatalogStepCallback`` tells the catalog when a tool call begins and ends. The
catalog records nothing then: a call becomes a child run of the session's run only
when it saves or loads a recorded file. Which call that is, the saving thread knows
from LangChain's own context: every tool body runs with a child config whose
callbacks are parented by that call (``current_step_id``). Tool calls run
concurrently, so no shared "current tool" would do.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import var_child_runnable_config

from lobster.core.catalog.lamin import REPORT_SECRET_PATTERNS
from lobster.core.catalog.port import StepInfo

logger = logging.getLogger(__name__)

# What a child run keeps of its tool's arguments.
PARAM_STRING_MAX = 1000
PARAMS_MAX_BYTES = 16 * 1024
DESCRIPTION_MAX = 200


def current_step_id() -> Optional[str]:
    """The tool call the calling code runs in, or None outside any tool call.

    The innermost one: a tool that calls another sees its own id again once the
    inner call returns.
    """
    config = var_child_runnable_config.get() or {}
    parent = getattr(config.get("callbacks"), "parent_run_id", None)
    return None if parent is None else str(parent)


def step_params(inputs: Any) -> Dict[str, Any]:
    """The arguments a child run keeps: scanned whole for secrets, then cut.

    A secret anywhere withholds them all (fail closed, as the run's step log).
    Strings are cut at ``PARAM_STRING_MAX``; values JSON cannot hold become text;
    arguments still over ``PARAMS_MAX_BYTES`` keep only their names.
    """
    if inputs is None:
        return {}
    if not isinstance(inputs, dict):
        inputs = {"input": inputs}
    try:
        text = json.dumps(inputs, default=str)
    except (TypeError, ValueError):
        text = repr(inputs)
    for label, pattern in REPORT_SECRET_PATTERNS:
        if pattern.search(text):
            return {"withheld": label}
    params = _cut(inputs)
    if len(json.dumps(params)) > PARAMS_MAX_BYTES:
        names = sorted(str(k) for k in inputs)
        while names and len(json.dumps(names)) > PARAMS_MAX_BYTES - 100:
            names = names[: len(names) // 2]
        return {"truncated": True, "keys": names}
    return params


def _cut(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) <= PARAM_STRING_MAX:
            return value
        return value[:PARAM_STRING_MAX] + f"... [{len(value)} chars]"
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _cut(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cut(v) for v in value]
    return _cut(str(value))


def _end_status(error: BaseException) -> str:
    """``aborted`` for an interrupt or a cancellation, else ``errored``."""
    try:
        from langgraph.errors import GraphBubbleUp
    except ImportError:  # pragma: no cover - langgraph is a dependency
        GraphBubbleUp = ()  # type: ignore[assignment,misc]
    if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)) or (
        GraphBubbleUp and isinstance(error, GraphBubbleUp)
    ):
        return "aborted"
    return "errored"


class CatalogStepCallback(BaseCallbackHandler):
    """Begin and end a catalog step for every tool call; never raises.

    ``catalog`` is read at each event: the catalog is attached after the callbacks
    are made, and a session restore may attach another.
    """

    def __init__(self, catalog: Callable[[], Any]):
        self._catalog = catalog

    def _call(self, op: str, *args: Any) -> None:
        try:
            method = getattr(self._catalog(), op, None)
            if callable(method):
                method(*args)
        except Exception:
            logger.debug("Catalog: %s failed", op, exc_info=True)

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        metadata: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        serialized = serialized or {}
        description = (serialized.get("description") or "").strip().splitlines()
        agent = (metadata or {}).get("agent_name")
        try:
            params = step_params(inputs if inputs is not None else input_str)
        except Exception:
            params = {}
        self._call(
            "begin_step",
            StepInfo(
                step_id=str(run_id),
                tool=str(serialized.get("name") or kwargs.get("name") or "tool"),
                started_at=datetime.now(timezone.utc),
                description=description[0][:DESCRIPTION_MAX] if description else None,
                params=params,
                agent=agent if isinstance(agent, str) else None,
            ),
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        status = (
            "errored" if getattr(output, "status", None) == "error" else "completed"
        )
        self._call("end_step", str(run_id), status, None)

    def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._call("end_step", str(run_id), _end_status(error), type(error).__name__)
