"""Shared validation at drug discovery tool boundaries."""

import re

from lobster.core.tool_contract.errors import ToolFailure, ToolRefusal


def require_ensembl(identifier: str) -> None:
    if not re.fullmatch(r"ENSG\d{11}", identifier):
        raise ToolRefusal(
            "cannot query Open Targets with this identifier",
            f"'{identifier}' is not an Ensembl gene ID (ENSG followed by 11 digits).",
            "Call resolve_biomedical_identifier with the gene symbol, then use its Ensembl ID.",
        )


def require_result(stats: dict) -> None:
    """Do not record a failed service request as a successful scientific step."""
    if stats.get("error"):
        raise ToolFailure(
            "the database or analysis request did not finish", str(stats["error"])
        )


def require_extra(module: str, extra: str) -> None:
    import importlib.util

    if importlib.util.find_spec(module) is None:
        raise ToolRefusal(
            "the optional analysis dependency is missing",
            f"This operation requires {module}.",
            f"Install lobster-drug-discovery[{extra}], then repeat the call.",
            valid_values=[module],
        )
