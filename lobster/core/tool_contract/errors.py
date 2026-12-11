"""Exceptions a tool raises to answer with the one error reply.

A guard raises :class:`ToolRefusal` with what is wrong and the next step the
model or the user can take. Anything else that goes wrong rises to the
wrapper of :func:`lobster.core.tool_contract.apply_tool_contract`, which turns
it into a :class:`ToolFailure`. Both render to the text protocol of
:mod:`lobster.core.tool_contract.protocol`; LangChain returns that text in a
``ToolMessage`` whose ``status`` is ``"error"``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from langchain_core.tools import ToolException

from lobster.core.tool_contract.protocol import (
    FAILED,
    FAILURE_NEXT_STEP,
    REFUSED,
    ToolErrorReply,
    render_tool_error_text,
)

__all__ = [
    "ToolCallError",
    "ToolFailure",
    "ToolRefusal",
    "mask_query_credentials",
    "render_tool_error",
    "require_modality",
    "tool_error_from",
]

#: Longest exception message kept in the ``Why:`` line of a failure.
MAX_EXCEPTION_CHARS = 300


def mask_query_credentials(text: str) -> str:
    """Mask known credential query values without changing other text."""
    return re.sub(
        r"((?:[?&]|%26)(?:[\w.-]*(?:api[-_]?key|token|secret|password|signature|sig)"
        r"|key|auth|authorization|x[-_]amz[-_]credential)=)"
        r"(?:(?!%26)[^&\s])*",
        r"\1***",
        text,
        flags=re.IGNORECASE,
    )


def _rebuild(cls, what, why, next_step, valid_values):
    error = cls.__new__(cls)
    ToolCallError.__init__(error, what, why, next_step, valid_values)
    return error


class ToolCallError(ToolException):
    """Base of :class:`ToolRefusal` and :class:`ToolFailure`."""

    kind: str = ""

    def __init__(
        self, what: str, why: str, next_step: str, valid_values: Iterable[Any] = ()
    ):
        self.what = what
        self.why = why
        self.next_step = next_step
        self.valid_values = tuple(str(v) for v in valid_values)
        self.text = render_tool_error_text(
            self.kind, what, why, next_step, self.valid_values
        )
        super().__init__(self.text)

    @property
    def reply(self) -> ToolErrorReply:
        return ToolErrorReply(
            self.kind, self.what, self.why, self.next_step, self.valid_values
        )

    def __reduce__(self):
        return (
            _rebuild,
            (type(self), self.what, self.why, self.next_step, self.valid_values),
        )


class ToolRefusal(ToolCallError):
    """A guard refused the call. Name what is wrong and the next step."""

    kind = REFUSED


class ToolFailure(ToolCallError):
    """The call broke. Its next step is always :data:`FAILURE_NEXT_STEP`."""

    kind = FAILED

    def __init__(self, what: str, why: str):
        super().__init__(what, why, FAILURE_NEXT_STEP)

    @classmethod
    def from_exception(cls, error: BaseException, *, what: str) -> "ToolFailure":
        """Failure for an unexpected exception: its type and first message line."""
        lines = str(error).strip().splitlines()
        message = lines[0].strip() if lines else ""
        message = mask_query_credentials(message)
        if len(message) > MAX_EXCEPTION_CHARS:
            message = message[: MAX_EXCEPTION_CHARS - 3].rstrip() + "..."
        why = type(error).__name__ + (f": {message}" if message else "")
        return cls(what, why)


def render_tool_error(error: BaseException) -> str:
    """Text of the error reply for ``error``; the ``handle_tool_error`` of every tool."""
    if isinstance(error, ToolCallError):
        return error.text
    return ToolFailure.from_exception(error, what="the tool call did not finish").text


def require_modality(data_manager: Any, name: str, *, what: Optional[str] = None):
    """Return the modality ``name``, or refuse and list the loaded modalities."""
    loaded = sorted(data_manager.list_modalities())
    if name in loaded:
        return data_manager.get_modality(name)
    if loaded:
        why = f"no modality named '{name}' is loaded."
        next_step = "Call the tool again with one of the loaded modalities."
    else:
        why = f"no modality named '{name}' is loaded, and no data is loaded yet."
        next_step = "Load or import the data first, then call the tool again."
    raise ToolRefusal(
        what or f"cannot use modality '{name}'", why, next_step, valid_values=loaded
    )


def _first_line(value: Any) -> str:
    lines = str(value).strip().splitlines()
    return lines[0].strip() if lines else ""


def tool_error_from(error: BaseException, *, what: str) -> Optional[ToolCallError]:
    """The error reply a known exception stands for, or ``None``.

    A :class:`ToolCallError` stands for itself. A ``ValueError`` that carries
    a ``modality_name`` (the data manager's refusals) becomes a refusal; its
    message, ``next_step`` and loaded names are used when it has them. Its
    ``reason`` is a code (``not_found``, ``recorded_input``), not a sentence.
    """
    if isinstance(error, ToolCallError):
        return error
    if isinstance(error, ValueError) and getattr(error, "modality_name", None):
        why = _first_line(error) or (
            f"modality '{error.modality_name}' cannot be used here."
        )
        next_step = _first_line(getattr(error, "next_step", None) or "") or (
            "Check the modality name against the loaded modalities, then call "
            "the tool again."
        )
        valid = (
            getattr(error, "valid_values", None)
            or getattr(error, "loaded", None)
            or getattr(error, "loaded_names", None)
            or getattr(error, "available", None)
            or ()
        )
        return ToolRefusal(what, why, next_step, valid_values=valid)
    return None
