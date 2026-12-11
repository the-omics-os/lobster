"""Genomics bindings of the shared knowledge-base tools."""

from typing import Optional

from langchain_core.tools import tool

from lobster.core.tool_contract.errors import require_modality

__all__ = ["guarded_modality_summary"]


def guarded_modality_summary(shared, data_manager):
    """The core ``summarize_modality`` tool behind the modality guard.

    The shared tool answers an unknown modality name with a text line. Through
    this binding the call refuses in the one error reply, as every other genomics
    tool does; with a loaded name it runs the shared tool unchanged.

    Args:
        shared: The tool from ``create_summarize_modality_tool``
        data_manager: The data manager the shared tool reads

    Returns:
        A tool of the same name, arguments and description
    """

    def summarize_modality(modality_name: Optional[str] = None) -> str:
        """List all loaded modalities or get detailed info about a specific one."""
        if modality_name is not None:
            require_modality(data_manager, modality_name)
        return shared.func(modality_name)

    summarize_modality.__doc__ = shared.func.__doc__
    return tool(summarize_modality)
