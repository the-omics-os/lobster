"""Give a tool the one error reply.

:func:`apply_tool_contract` makes every way a tool call can go wrong end in
the text protocol of :mod:`lobster.core.tool_contract.protocol`, inside a
``ToolMessage`` whose ``status`` is ``"error"``:

- a :class:`~lobster.core.tool_contract.errors.ToolRefusal` raised by a guard
  is rendered as it is;
- arguments that fail the schema become a refusal that names the fields;
- any other exception is logged with its traceback and becomes a
  :class:`~lobster.core.tool_contract.errors.ToolFailure`, or a refusal when
  it is a known data-manager refusal.

Interrupts (``GraphBubbleUp``), inference refusals and a retired model are
never caught. The argument schema, injected arguments, ``RunnableConfig``
parameters and content-and-artifact returns stay as they are. A tool that
returns a ``Command`` is left alone.
"""

from __future__ import annotations

import functools
import inspect
import logging
import typing
from typing import Any

from langgraph.errors import GraphBubbleUp

from lobster.core.exceptions import reraise_inference_refusal
from lobster.core.tool_contract.errors import (
    ToolCallError,
    ToolFailure,
    ToolRefusal,
    render_tool_error,
    tool_error_from,
)

__all__ = ["apply_tool_contract", "has_tool_contract"]

logger = logging.getLogger(__name__)

#: Attribute set on every callable that carries the contract.
CONTRACT_MARK = "lobster_tool_contract"


def _passes_through(error: BaseException) -> bool:
    """Errors that end the turn instead of becoming a reply."""
    from lobster.config.providers.retired import RetiredModelError

    reraise_inference_refusal(error)
    return isinstance(error, (GraphBubbleUp, RetiredModelError))


def _error_reply(tool_name: str, error: Exception) -> ToolCallError:
    known = tool_error_from(error, what=f"{tool_name} did not finish")
    if known is not None:
        logger.info("Tool %s refused", tool_name, exc_info=error)
        return known
    logger.error("Tool %s failed", tool_name, exc_info=error)
    return ToolFailure.from_exception(error, what=f"{tool_name} did not finish")


def _guard(tool_name: str, func):
    @functools.wraps(func)
    def run(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ToolCallError:
            raise
        except Exception as error:
            if _passes_through(error):
                raise
            raise _error_reply(tool_name, error) from error

    setattr(run, CONTRACT_MARK, True)
    return run


def _guard_async(tool_name: str, coroutine):
    @functools.wraps(coroutine)
    async def run(*args, **kwargs):
        try:
            return await coroutine(*args, **kwargs)
        except ToolCallError:
            raise
        except Exception as error:
            if _passes_through(error):
                raise
            raise _error_reply(tool_name, error) from error

    setattr(run, CONTRACT_MARK, True)
    return run


def _validation_handler(tool):
    injected = frozenset(getattr(tool, "_injected_args_keys", None) or ())

    def handle(error) -> str:
        problems = []
        for item in error.errors():
            loc = tuple(item.get("loc") or ())
            if loc and loc[0] in injected:
                continue
            field = ".".join(str(part) for part in loc) or "arguments"
            problems.append((field, item.get("msg") or "invalid value"))
        fields = sorted({field for field, _ in problems})
        why = "; ".join(f"{field}: {msg}" for field, msg in problems)
        return ToolRefusal(
            f"invalid arguments for {tool.name}",
            why or "the arguments do not match the tool's schema.",
            "Call the tool again with valid values for: "
            + (", ".join(fields) or "its arguments")
            + ".",
        ).text

    setattr(handle, CONTRACT_MARK, True)
    return handle


def _is_command(hint: Any) -> bool:
    from langgraph.types import Command

    if hint is Command or typing.get_origin(hint) is Command:
        return True
    if isinstance(hint, str):
        return hint.split("[")[0].split(".")[-1] == "Command"
    return any(_is_command(arg) for arg in typing.get_args(hint))


def _returns_command(tool) -> bool:
    for fn in (getattr(tool, "coroutine", None), getattr(tool, "func", None)):
        if fn is None:
            continue
        fn = inspect.unwrap(fn)
        try:
            hint = typing.get_type_hints(fn).get("return")
        except Exception:  # nosec B112 # unresolvable hints: read the raw annotation
            hint = inspect.signature(fn).return_annotation
        if hint is not None and _is_command(hint):
            return True
    return False


def has_tool_contract(tool) -> bool:
    """True when ``tool`` carries the contract of :func:`apply_tool_contract`."""
    if getattr(tool, "handle_tool_error", None) is not render_tool_error:
        return False
    if not getattr(
        getattr(tool, "handle_validation_error", None), CONTRACT_MARK, False
    ):
        return False
    callables = [
        fn
        for fn in (getattr(tool, "func", None), getattr(tool, "coroutine", None))
        if fn is not None
    ]
    return bool(callables) and all(
        getattr(fn, CONTRACT_MARK, False) for fn in callables
    )


def apply_tool_contract(tool):
    """Give ``tool`` the one error reply, in place; returns the same tool.

    Applying it twice changes nothing. A tool that returns a ``Command`` is
    returned unchanged.
    """
    if _returns_command(tool):
        return tool
    tool.handle_tool_error = render_tool_error
    if not getattr(tool.handle_validation_error, CONTRACT_MARK, False):
        tool.handle_validation_error = _validation_handler(tool)
    func = getattr(tool, "func", None)
    if func is not None and not getattr(func, CONTRACT_MARK, False):
        tool.func = _guard(tool.name, func)
    coroutine = getattr(tool, "coroutine", None)
    if coroutine is not None and not getattr(coroutine, CONTRACT_MARK, False):
        tool.coroutine = _guard_async(tool.name, coroutine)
    return tool
