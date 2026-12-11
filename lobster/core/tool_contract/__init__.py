"""One error reply for every tool.

- :mod:`lobster.core.tool_contract.protocol`: the text protocol (standard
  library only), re-exported here.
- :mod:`lobster.core.tool_contract.errors`: ``ToolRefusal``, ``ToolFailure``,
  ``require_modality`` and ``tool_error_from``.
- :mod:`lobster.core.tool_contract.apply`: ``apply_tool_contract``.

Import the exceptions and the wrapper from their own modules; this package
loads nothing beyond the protocol.
"""

from lobster.core.tool_contract.protocol import (
    FAILED,
    FAILED_PREFIX,
    FAILURE_NEXT_STEP,
    NEXT_STEP_LABEL,
    REFUSED,
    REFUSED_PREFIX,
    VALID_VALUES_LABEL,
    WHY_LABEL,
    ToolErrorReply,
    parse_tool_error,
    render_tool_error_text,
)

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
