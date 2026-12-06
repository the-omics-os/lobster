"""Which space a proteomics intensity matrix is in: log or linear.

A correction that equalizes samples, batches or plates is a ratio on linear
intensities and a difference on log values, so each such method asks here
first. The order of evidence: a space the caller declares, then the parser's
own record, then the values.
"""

from collections.abc import Mapping
from typing import Any, Dict, NamedTuple, Optional

import numpy as np

SPACES = ("log", "linear")
# shortcut: the value checks read the first 1e6 finite values; enough for any
# real intensity matrix, where a mixed-space tail does not occur
_SAMPLE = 1_000_000


class IntensitySpace(NamedTuple):
    space: str  # "log", "linear" or "unknown"
    source: str  # "argument", "parser record", "platform" or "values"
    reason: str


def _finite_values(X) -> np.ndarray:
    values = X.data if hasattr(X, "toarray") else np.asarray(X)
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)][:_SAMPLE]


def values_space(X) -> IntensitySpace:
    """The space the values themselves point to."""
    values = _finite_values(X)
    if values.size == 0:
        return IntensitySpace("unknown", "values", "the matrix holds no finite values")
    low, high = float(values.min()), float(values.max())
    top = max(abs(low), abs(high))
    if top > 1000:
        return IntensitySpace(
            "linear", "values", f"values reach {top:.3g}, beyond any log2 intensity"
        )
    if np.mean(values < 0) > 0.25:
        return IntensitySpace(
            "log", "values", "more than a quarter of the values are negative"
        )
    if low >= 0 and np.all(np.mod(values, 1) == 0):
        return IntensitySpace(
            "linear", "values", "every value is a whole number, as counts are"
        )
    median = float(np.median(values))
    if top < 40 and median >= 5:
        return IntensitySpace(
            "log",
            "values",
            f"values lie between {low:.3g} and {high:.3g} with median {median:.3g},"
            " the range of log2 intensities",
        )
    return IntensitySpace(
        "unknown",
        "values",
        f"values lie between {low:.3g} and {high:.3g} with median {median:.3g},"
        " which fits either space",
    )


def intensity_space(adata, declared: Optional[str] = None) -> IntensitySpace:
    """The space of `adata.X`: declared, recorded by the parser, or read from the values."""
    if declared not in (None, "", "auto"):
        if declared not in SPACES:
            raise ValueError(
                f"space must be 'log', 'linear' or 'auto', not {declared!r}"
            )
        return IntensitySpace(declared, "argument", f"given as space={declared!r}")
    parser = adata.uns.get("parser")
    if isinstance(parser, Mapping):
        if parser.get("log_transformed") is True:
            return IntensitySpace(
                "log",
                "parser record",
                "the parser log-transformed the values when the file was loaded",
            )
        if str(parser.get("intensity_type", "")).lower() == "npx":
            return IntensitySpace("log", "parser record", "Olink NPX values are log2")
    if str(adata.uns.get("platform", "")).lower() == "olink":
        return IntensitySpace("log", "platform", "Olink NPX values are log2")
    return values_space(adata.X)


def space_stats(verdict: IntensitySpace, used: str, form: str) -> Dict[str, Any]:
    """The stats entries every space-dependent method returns."""
    return {
        "input_space": verdict.space,
        "input_space_source": verdict.source,
        "input_space_reason": verdict.reason,
        "space_used": used,
        "correction_form": form,
    }


_FORMS = {
    "ratio": "Correction: a ratio.",
    "difference": "Correction: a difference.",
    "ranks": "Ranks work in either space.",
    "residuals": "Residuals work in either space.",
    "none": "",
}


def space_line(stats: Dict[str, Any]) -> str:
    """One reply line naming the space, where it came from and the form used."""
    if "input_space" not in stats:
        return ""
    source = stats["input_space_source"]
    reason = stats["input_space_reason"]
    origin = reason if source == "argument" else f"from the {source}: {reason}"
    if stats["input_space"] == "unknown":
        line = (
            f"**Input space:** unknown, {origin}. Assumed {stats['space_used']},"
            " this method's default; pass space='log' or space='linear' if that"
            " is wrong."
        )
    else:
        line = f"**Input space:** {stats['input_space']}, {origin}."
    form = _FORMS.get(stats["correction_form"], "")
    return f"{line} {form}".rstrip() + "\n"
