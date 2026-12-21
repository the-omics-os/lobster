"""The text protocol of a tool error reply.

A tool that cannot do its work answers with one fixed text shape, which a
model, a test and a run-status callback all recognise::

    Tool error (refused): cannot cluster modality 'pbmc_x'
    Why: no modality named 'pbmc_x' is loaded.
    Next step: call the tool again with one of the loaded modalities.
    Valid values: pbmc_raw, pbmc_filtered

The first line says whether a guard refused the call (``refused``) or the
call broke (``failed``) and what could not be done. ``Why:`` and
``Next step:`` always follow; ``Valid values:`` is optional. Every field is
one line. The prefixes and labels are a stable public protocol.

This module imports only the standard library, so any part of Lobster can
read a tool result without loading a model framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

__all__ = [
    "FAILED",
    "FAILED_PREFIX",
    "FAILURE_NEXT_STEP",
    "NEXT_STEP_LABEL",
    "REFUSED",
    "REFUSED_PREFIX",
    "VALID_VALUES_LABEL",
    "WHY_LABEL",
    "ToolErrorReply",
    "parse_tool_error",
    "render_tool_error_text",
]

REFUSED = "refused"
FAILED = "failed"

REFUSED_PREFIX = "Tool error (refused): "
FAILED_PREFIX = "Tool error (failed): "
WHY_LABEL = "Why: "
NEXT_STEP_LABEL = "Next step: "
VALID_VALUES_LABEL = "Valid values: "

#: The one next step of every ``failed`` reply.
FAILURE_NEXT_STEP = (
    "Do not repeat the same call. Tell the user what failed, or use a "
    "different tool or different arguments."
)

#: Valid values listed before the rest is counted as "and N more".
MAX_VALID_VALUES = 20
#: Longest field kept; a longer one is cut and ends with "...".
MAX_FIELD_CHARS = 500

_PREFIXES = {REFUSED: REFUSED_PREFIX, FAILED: FAILED_PREFIX}
_MORE = "and {} more"


@dataclass(frozen=True)
class ToolErrorReply:
    """The fields of one tool error reply."""

    kind: str
    what: str
    why: str
    next_step: str
    valid_values: Tuple[str, ...] = ()

    @property
    def refused(self) -> bool:
        return self.kind == REFUSED

    def render(self) -> str:
        return render_tool_error_text(
            self.kind, self.what, self.why, self.next_step, self.valid_values
        )


def _one_line(value: Any) -> str:
    text = " ".join(str(value).split())
    if len(text) > MAX_FIELD_CHARS:
        text = text[: MAX_FIELD_CHARS - 3].rstrip() + "..."
    return text


def render_tool_error_text(
    kind: str,
    what: str,
    why: str,
    next_step: str,
    valid_values: Iterable[Any] = (),
) -> str:
    """Render one error reply. ``kind`` is :data:`REFUSED` or :data:`FAILED`."""
    if kind not in _PREFIXES:
        raise ValueError(f"kind must be {REFUSED!r} or {FAILED!r}, not {kind!r}")
    fields = {"what": what, "why": why, "next step": next_step}
    empty = [name for name, value in fields.items() if not _one_line(value)]
    if empty:
        raise ValueError(f"a tool error reply needs {', '.join(empty)}")
    lines = [
        _PREFIXES[kind] + _one_line(what),
        WHY_LABEL + _one_line(why),
        NEXT_STEP_LABEL + _one_line(next_step),
    ]
    values = [_one_line(v) for v in valid_values]
    values = [v for v in values if v]
    if values:
        shown = values[:MAX_VALID_VALUES]
        if len(values) > MAX_VALID_VALUES:
            shown.append(_MORE.format(len(values) - MAX_VALID_VALUES))
        lines.append(VALID_VALUES_LABEL + ", ".join(shown))
    return "\n".join(lines)


def _text_of(content: Any) -> Optional[str]:
    """Text of a tool result: a string, or a list of strings and text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts) if parts else None
    return None


def parse_tool_error(content: Any) -> Optional[ToolErrorReply]:
    """The fields of an error reply, or ``None`` when ``content`` is not one.

    ``content`` is a tool result: a string or a list of content blocks. The
    first line must carry a prefix, and ``Why:`` and ``Next step:`` must
    follow, each once. A valid value that itself holds ", " is split there.
    """
    text = _text_of(content)
    if text is None:
        return None
    lines = text.strip("\n").split("\n")
    kind = next((k for k, p in _PREFIXES.items() if lines[0].startswith(p)), None)
    if kind is None:
        return None
    what = lines[0][len(_PREFIXES[kind]) :].strip()
    found = {}
    for line in lines[1:]:
        for label in (WHY_LABEL, NEXT_STEP_LABEL, VALID_VALUES_LABEL):
            if line.startswith(label):
                if label in found:
                    return None
                found[label] = line[len(label) :].strip()
                break
        else:
            return None
    why, next_step = found.get(WHY_LABEL), found.get(NEXT_STEP_LABEL)
    if not (what and why and next_step):
        return None
    values: Tuple[str, ...] = ()
    if found.get(VALID_VALUES_LABEL):
        items = found[VALID_VALUES_LABEL].split(", ")
        if items and items[-1].startswith("and ") and items[-1].endswith(" more"):
            items = items[:-1]
        values = tuple(items)
    return ToolErrorReply(kind, what, why, next_step, values)
