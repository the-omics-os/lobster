"""Refusals shared by the proteomics tools.

Each raises :class:`~lobster.core.tool_contract.errors.ToolRefusal`, which the
tool contract renders as the one error reply.
"""

from typing import Any

from lobster.core.tool_contract.errors import ToolRefusal


def require_obs_column(adata: Any, column: str, *, what: str) -> None:
    """Refuse when ``column`` is not a sample annotation (``adata.obs``) column."""
    if column not in adata.obs.columns:
        raise ToolRefusal(
            what,
            f"the samples have no '{column}' column.",
            "Call the tool again with one of the sample annotation columns.",
            valid_values=list(adata.obs.columns),
        )
