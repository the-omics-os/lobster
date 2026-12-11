"""Refusals the transcriptomics tools share."""

from lobster.core.export_scope import WORKSPACE_EXPORT_REASON
from lobster.core.figures.export_guard import MANAGED_EXPORT_REASON
from lobster.core.tool_contract.errors import ToolRefusal

_EXPORT_NEXT_STEP = "Call the tool again with a new file name under exports/."


def outside_workspace_refusal() -> ToolRefusal:
    """A save or export target outside the workspace: nothing was written."""
    return ToolRefusal("cannot write the file", WORKSPACE_EXPORT_REASON, _EXPORT_NEXT_STEP)


def managed_path_refusal() -> ToolRefusal:
    """A target in the managed figure folder or a session input: nothing was written."""
    return ToolRefusal("cannot write the file", MANAGED_EXPORT_REASON, _EXPORT_NEXT_STEP)


def require_obs_column(adata, column, what: str) -> None:
    """Refuse when ``column`` is not an obs column, listing the columns there are."""
    if not column or column not in adata.obs.columns:
        why = (
            f"obs has no column '{column}'."
            if column
            else "no obs column was named for the clusters."
        )
        raise ToolRefusal(
            what,
            why,
            "Call the tool again with one of the obs columns.",
            valid_values=list(map(str, adata.obs.columns)),
        )
