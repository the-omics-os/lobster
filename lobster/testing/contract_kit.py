"""Contract kit v1: executed, per-agent tool contracts.

A package adopts the kit per agent with one class::

    class TestMyExpertContract(ToolContractTestMixin):
        agent_module = "lobster.agents.my.my_expert"
        factory_name = "my_expert"
        expected_tools = {"load_x", "assess_x", ...}

        def tool_cases(self):
            return [ToolCase("assess_x", {"modality_name": "m"}, stores("m", adata), check)]

Every call runs the real factory on a fresh ``DataManagerV2``, with the tool
wrapped by :func:`lobster.core.tool_contract.apply.apply_tool_contract` (what the
graph does at runtime), inside the doubles of
:mod:`lobster.testing.contract_doubles`: no network, a fake model that answers
only from ``model_replies``, recorded HTTP replies. The kit never skips a test:
CI runs with ``--require-no-skips``, and a factory that cannot be imported fails.

What each test proves is in the reference ``skills/lobster-dev/references/testing.md``.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib
import os
import re
import shutil
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)
from unittest.mock import MagicMock

from lobster.testing import contract_doubles as doubles
from lobster.testing.agent_snapshot import BUILDER_MODULE
from lobster.testing.contract_mixins import (
    PRODUCER_DATASET_FIELDS,
    FigureContractTestMixin,
    FigureToolCase,
    _catalog,
    _dataset_digests,
    _extract_tools,
    _feed,
    _file_tree,
    _file_violations,
    _install_figure_spies,
    _invoke,
    _no_figure_violations,
    _producer_violations,
    _readers,
    _tree_delta,
)

__all__ = [
    "ChainCase",
    "ChainStep",
    "ParamEffectCase",
    "RecordedResponse",
    "RecordedResponseCase",
    "Skip",
    "SkipReason",
    "ToolCase",
    "ToolContractReport",
    "ToolContractTestMixin",
    "stores",
]

RecordedResponse = doubles.RecordedResponse

#: Modality loaded next to the unknown name in the error-shape call.
PROBE_MODALITY = "contract_probe"
#: Name no case loads; the error-shape call passes it as the modality.
UNKNOWN_MODALITY = "contract_unknown_modality"

#: Bookkeeping keys the data manager writes on store; no category rule reads them.
BOOKKEEPING_KEYS = frozenset({"uns:lineage", "uns:provenance"})

#: Only validated, same-call anchored-import records may omit executable IR.
_IRLESS_INTERNAL_RECORDS = {
    "import_anchor": "_log_anchor",
    "save_dataset": "save_modality",
}

#: First words that make a snake_case word in a prompt read as a tool name.
TOOL_VERBS = frozenset(
    {
        "add", "analyze", "annotate", "assess", "calculate", "check", "cluster",
        "compute", "correct", "create", "delegate", "detect", "download", "execute",
        "export", "extract", "fetch", "filter", "find", "get", "handoff", "identify",
        "import", "integrate", "list", "load", "map", "normalize", "plot", "predict",
        "prepare", "process", "query", "read", "remove", "run", "save", "score",
        "search", "select", "standardize", "subset", "summarize", "test", "transfer",
        "update", "validate", "visualize", "write",
    }
)  # fmt: skip

_SNAKE_WORD = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_MODALITY_PARAM = re.compile(r"modality")
_TEMPLATE_LEFTOVER = re.compile(r"\{\{.*?\}\}|\{%.*?%\}")
_TODO = re.compile(r"#\s*TODO")
#: Replies a successful call must not give: a tool returned None ("null") or nothing.
_NO_REPLY = frozenset({"", "null", "None"})
#: ``_file_tree`` digest of an empty file.
_EMPTY_FILE = hashlib.sha256(b"").hexdigest()


class ToolContractReport(UserWarning):
    """Report of a kit test (also recorded as a ``tool_contract`` property)."""


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCase(FigureToolCase):
    """A valid call of one tool; runs the figure checks, the category rule and
    the provenance check.

    ``writes``: keys the tool declares, as ``"<field>:<key>"`` (``obs``,
    ``var``, ``uns``, ``obsm``, ``varm``, ``obsp``, ``varp``, ``layers``); a
    trailing ``*`` matches a prefix (``"uns:rank_genes_*"``). An Analyze tool
    declares every key it writes; an Annotate tool declares the uns keys it adds.
    ``model_replies``: one reply (text or ``AIMessage``) per model call the tool
    makes; the count must be exact.
    ``removes``: modalities a Utility call must remove, and no others.
    ``new_row_axis``: why a Preprocess output combines rows from several inputs;
    input immutability and values on unambiguously matched axes remain checked.
    ``new_feature_axis``: why a Preprocess output has other features than its
    input (aggregation, such as peptides to proteins). The kit then checks the
    input is unchanged and the rows are kept, does not compare counts by value,
    and lists the case in its report.
    ``row_aggregation``: why rows become count-sum groups. Requires a callable
    ``assert_success`` that checks exact sums against the selected source,
    including retained count representations. Input and feature checks remain;
    this cannot combine with either other axis declaration.
    """

    writes: Tuple[str, ...] = ()
    model_replies: Tuple[Any, ...] = ()
    new_feature_axis: str = ""
    removes: Tuple[str, ...] = ()
    new_row_axis: str = ""
    #: Grouped rows, with exact count sums checked by the required assert_success.
    row_aggregation: str = ""


@dataclass(frozen=True)
class ChainStep:
    """One call of a chain. Steps after the first pass only required arguments.

    ``row_aggregation`` has the same reason and assertion requirements as ToolCase.
    """

    tool_name: str
    args: Mapping[str, Any]
    assert_success: Optional[Callable[[Any, Any], None]] = None
    writes: Tuple[str, ...] = ()
    model_replies: Tuple[Any, ...] = ()
    new_feature_axis: str = ""
    row_aggregation: str = ""


@dataclass(frozen=True)
class ChainCase:
    """Ordered calls on one data manager, as an agent would make them."""

    label: str
    setup: Callable[[Any, Any], None]
    steps: Sequence[ChainStep]


@dataclass(frozen=True)
class ParamEffectCase:
    """A parameter that must change the result.

    The tool runs twice, once per value, each on a fresh data manager.
    ``observe(dm, reply)`` must differ between the runs; every number of
    ``reply_numbers(dm)`` must appear in that run's reply.
    """

    tool_name: str
    args: Mapping[str, Any]
    param: str
    values: Tuple[Any, Any]
    setup: Callable[[Any, Any], None]
    observe: Callable[[Any, Any], Any]
    reply_numbers: Optional[Callable[[Any], Iterable[Any]]] = None
    label: str = ""
    model_replies: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class RecordedResponseCase:
    """A network tool against recorded replies.

    The recorded body must succeed (``assert_success`` and every rule of a
    :class:`ToolCase`). The kit derives three bad replies from it (an HTML
    error page, the body cut in half, a 429); each must end in the error reply
    with no new modality, no logged step and no file written.
    ``replace_function``: dotted path of a function the kit replaces with the
    body of the single response, for clients the HTTP patches do not reach.
    ``failure_writes``: workspace-relative globs for recovery/status files a bad
    reply may write; no other side-effect rule is waived, nor any good-reply rule.
    ``new_feature_axis``: the ToolCase feature-axis declaration for the good body;
    assert_success must check exact mapping/count values. Bad replies retain all
    no-side-effect checks.
    """

    tool_name: str
    args: Mapping[str, Any]
    setup: Callable[[Any, Any], None]
    assert_success: Callable[[Any, Any], None]
    responses: Sequence[RecordedResponse]
    replace_function: str = ""
    label: str = ""
    writes: Tuple[str, ...] = ()
    model_replies: Tuple[Any, ...] = ()
    failure_writes: Tuple[str, ...] = ()
    new_feature_axis: str = ""


class SkipReason(str, Enum):
    """The only reasons a bound tool may go without a :class:`ToolCase`."""

    #: Covered by a :class:`RecordedResponseCase` for the same tool.
    NETWORK = "network"
    #: Needs a module or executable that is not installed; the tool must refuse
    #: and name it. The skip fails once the dependency is present.
    OPTIONAL_DEPENDENCY = "optional_dependency"


@dataclass(frozen=True)
class Skip:
    """A typed skip. ``args`` and ``setup`` make the call that must refuse when
    an optional dependency is missing."""

    reason: SkipReason
    why: str
    dependency: str = ""
    args: Mapping[str, Any] = field(default_factory=dict)
    setup: Optional[Callable[[Any, Any], None]] = None


def stores(name: str, adata) -> Callable[[Any, Any], None]:
    """Setup that stores a copy of ``adata`` as modality ``name``."""

    def setup(dm, mp) -> None:
        dm.store_modality(name, adata.copy())

    return setup


# ---------------------------------------------------------------------------
# Snapshots of the data
# ---------------------------------------------------------------------------


def _distribution_installed(name: str) -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        version(name)
    except PackageNotFoundError:
        return False
    return True


def _digest(value) -> str:
    h = hashlib.sha256()
    _feed(h, value)
    return h.hexdigest()


def _key_digests(adata) -> Dict[str, str]:
    """``"<field>:<key>" -> digest`` of every key, plus ``X`` and ``raw``."""
    raw = adata.raw
    out = {
        "X": _digest(adata.X),
        "raw": _digest(None if raw is None else (raw.X, raw.var)),
    }
    for column in adata.obs.columns:
        out[f"obs:{column}"] = _digest(adata.obs[column])
    for column in adata.var.columns:
        out[f"var:{column}"] = _digest(adata.var[column])
    for key in adata.uns.keys():
        out[f"uns:{key}"] = _digest(adata.uns[key])
    for name in ("obsm", "varm", "obsp", "varp", "layers"):
        for key, value in getattr(adata, name).items():
            out[f"{name}:{key}"] = _digest(value)
    return {k: v for k, v in out.items() if k not in BOOKKEEPING_KEYS}


@dataclass
class _Snapshot:
    keys: Dict[str, Dict[str, str]]
    obs: Dict[str, List[str]]
    var: Dict[str, List[str]]
    counts: Dict[str, Optional[Tuple[List[str], List[str], Any]]]
    x: Dict[str, Any]


def _dense(matrix):
    """A dense copy, so a snapshot never shares a buffer a tool may change."""
    import numpy as np
    import scipy.sparse as sp

    return np.array(matrix.toarray() if sp.issparse(matrix) else matrix)


def _is_counts(matrix) -> bool:
    """Non-negative, finite and integer-valued."""
    import numpy as np

    values = _dense(matrix)
    if values.dtype.kind in "iub":
        return bool((values >= 0).all())
    if values.dtype.kind != "f":
        return False
    return bool(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values == np.round(values)).all()
    )


def _counts_of(adata) -> Optional[Tuple[List[str], List[str], Any]]:
    """The counts an input holds: ``layers["counts"]``, else ``raw``, else ``X``
    when it is counts. ``None`` for float intensities or normalised data."""
    obs = list(map(str, adata.obs_names))
    if "counts" in adata.layers:
        return obs, list(map(str, adata.var_names)), _dense(adata.layers["counts"])
    if adata.raw is not None:
        return obs, list(map(str, adata.raw.var_names)), _dense(adata.raw.X)
    if _is_counts(adata.X):
        return obs, list(map(str, adata.var_names)), _dense(adata.X)
    return None


def _kept_counts(adata):
    """``(label, obs, var, matrix)`` of the counts a new modality keeps, or ``None``."""
    obs = list(map(str, adata.obs_names))
    if "counts" in adata.layers:
        return (
            'layers["counts"]',
            obs,
            list(map(str, adata.var_names)),
            _dense(adata.layers["counts"]),
        )
    if adata.raw is not None:
        return "raw", obs, list(map(str, adata.raw.var_names)), _dense(adata.raw.X)
    return None


def _snapshot(dm, primary: str = "", *, keep_x: bool = False) -> _Snapshot:
    """Key digests and axes; Preprocess counts, Filter X, and row-union X when
    ``keep_x`` is set, for the by-value rules."""
    snap = _Snapshot({}, {}, {}, {}, {})
    for name in dm.list_modalities():
        adata = dm.get_modality(name)
        snap.keys[name] = _key_digests(adata)
        snap.obs[name] = list(map(str, adata.obs_names))
        snap.var[name] = list(map(str, adata.var_names))
        if primary == "PREPROCESS":
            snap.counts[name] = _counts_of(adata)
        if primary == "FILTER" or keep_x:
            snap.x[name] = _dense(adata.X)
    return snap


def _equal_on_union(kept, source, *, row_counts) -> Optional[bool]:
    """Compare only axes with an unambiguous match to one row-union input."""
    import numpy as np

    k_obs, k_var, k_matrix = kept
    s_obs, s_var, s_matrix = source
    k_rows, s_rows = Counter(k_obs), Counter(s_obs)
    k_cols, s_cols = Counter(k_var), Counter(s_var)
    rows = [o for o in k_obs if k_rows[o] == s_rows[o] == row_counts[o] == 1]
    cols = [v for v in k_var if k_cols[v] == s_cols[v] == 1]
    if not rows or not cols:
        return None
    k_row_at, s_row_at = {v: i for i, v in enumerate(k_obs)}, {
        v: i for i, v in enumerate(s_obs)
    }
    k_col_at, s_col_at = {v: i for i, v in enumerate(k_var)}, {
        v: i for i, v in enumerate(s_var)
    }
    kept_part = k_matrix[
        np.ix_([k_row_at[v] for v in rows], [k_col_at[v] for v in cols])
    ]
    source_part = s_matrix[
        np.ix_([s_row_at[v] for v in rows], [s_col_at[v] for v in cols])
    ]
    return kept_part.shape == source_part.shape and bool(
        np.allclose(
            kept_part.astype(float),
            source_part.astype(float),
            rtol=0,
            atol=1e-9,
            equal_nan=True,
        )
    )


def _equal_on_shared(kept, source) -> Optional[bool]:
    """Whether ``kept`` equals ``source`` by value on their shared rows and columns.

    Both are ``(obs, var, matrix)``. ``None`` when they share no row or column.
    """
    import numpy as np
    import pandas as pd

    k_obs, k_var, k_matrix = kept
    s_obs, s_var, s_matrix = source
    source_obs, source_var = set(s_obs), set(s_var)
    rows = [o for o in k_obs if o in source_obs]
    cols = [v for v in k_var if v in source_var]
    if not rows or not cols:
        return None
    kept_part = k_matrix[
        np.ix_(pd.Index(k_obs).get_indexer(rows), pd.Index(k_var).get_indexer(cols))
    ]
    source_part = s_matrix[
        np.ix_(pd.Index(s_obs).get_indexer(rows), pd.Index(s_var).get_indexer(cols))
    ]
    return kept_part.shape == source_part.shape and bool(
        np.allclose(
            kept_part.astype(float),
            source_part.astype(float),
            rtol=0,
            atol=1e-9,
            equal_nan=True,
        )
    )


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _mentions(text: str, number) -> bool:
    try:
        n = int(number)
    except (TypeError, ValueError):
        forms = {str(number)}
    else:
        forms = {str(n), f"{n:,}"} if n == number else {str(number)}
    return any(
        re.search(rf"(?<![\d.]){re.escape(form)}(?![\d])", text) for form in forms
    )


def _declared(key: str, writes: Sequence[str]) -> bool:
    return any(key.startswith(w[:-1]) if w.endswith("*") else key == w for w in writes)


def _changed_keys(before: Dict[str, str], after: Dict[str, str]) -> List[str]:
    return sorted(k for k in before if k in after and before[k] != after[k])


def _x_from_input(name, before, after) -> Optional[str]:
    """Problem when new modality ``name`` has an ``X`` no input had."""
    inputs = {keys["X"] for keys in before.keys.values()}
    if after.keys[name]["X"] not in inputs:
        return f"new modality '{name}' has an X that no input had"
    return None


def _category_problems(
    primary: str,
    before: _Snapshot,
    after: _Snapshot,
    text: str,
    dm,
    writes: Sequence[str] = (),
    new_feature_axis: str = "",
    removes: Sequence[str] = (),
    new_row_axis: str = "",
    row_aggregation: str = "",
) -> List[str]:
    """The rule of the tool's primary AQUADIF category."""
    problems: List[str] = []
    new = [m for m in after.keys if m not in before.keys]
    removed = [m for m in before.keys if m not in after.keys]
    existing = [m for m in before.keys if m in after.keys]
    union = set().union(*before.keys.values()) if before.keys else set()

    if removes and primary != "UTILITY":
        problems.append("removes is only valid for a Utility case")
    if new_row_axis and primary != "PREPROCESS":
        problems.append("new_row_axis is only valid for a Preprocess case")
    aggregation = not isinstance(row_aggregation, str) or row_aggregation != ""
    if aggregation:
        if not isinstance(row_aggregation, str) or not row_aggregation.strip():
            problems.append("row_aggregation needs a non-empty reason string")
        if primary != "PREPROCESS":
            problems.append("row_aggregation is only valid for a Preprocess case")
        if new_row_axis or new_feature_axis:
            problems.append(
                "row_aggregation cannot combine with another axis declaration"
            )

    if primary == "UTILITY":
        problems += [f"added modality '{m}'" for m in new]
        problems += [f"removed modality '{m}'" for m in removed if m not in removes]
        problems += [
            f"declared removal '{m}' did not occur" for m in removes if m not in removed
        ]
        for m in existing:
            changed = _changed_keys(before.keys[m], after.keys[m])
            added = sorted(set(after.keys[m]) - set(before.keys[m]))
            missing = sorted(set(before.keys[m]) - set(after.keys[m]))
            if (
                changed
                or added
                or missing
                or before.obs[m] != after.obs[m]
                or before.var[m] != after.var[m]
            ):
                problems.append(
                    f"changed modality '{m}': {', '.join(changed + added + missing) or 'axes'}"
                )
        return problems

    if primary == "IMPORT":
        if not new:
            problems.append("created no modality (an import creates one or refuses)")
        return problems

    if primary == "QUALITY":
        problems += [f"removed modality '{m}'" for m in removed]
        for m in existing:
            if before.keys[m]["X"] != after.keys[m]["X"]:
                problems.append(f"changed X of '{m}'")
        problems += [p for m in new if (p := _x_from_input(m, before, after))]
        return problems

    if primary == "FILTER":
        results = new + [
            m
            for m in existing
            if after.obs[m] != before.obs[m] or after.var[m] != before.var[m]
        ]
        if not results:
            problems.append("stored no filtered modality")
        for m in results:
            obs, var = set(after.obs[m]), set(after.var[m])
            parents = [m] if m in before.keys else list(before.keys)
            parent = next(
                (
                    p
                    for p in parents
                    if obs <= set(before.obs[p]) and var <= set(before.var[p])
                ),
                None,
            )
            if parent is None:
                problems.append(
                    f"'{m}' is not a subset of any input (grew the data or renamed rows)"
                )
                continue
            pairs = [
                (len(before.obs[parent]), len(after.obs[m])),
                (len(before.var[parent]), len(after.var[m])),
            ]
            needed = [n for b, a in pairs if b != a for n in (b, a)]
            missing = [str(n) for n in needed if not _mentions(text, n)]
            if not needed and not any(_mentions(text, a) for _, a in pairs):
                # Nothing removed: the reply still reports a count.
                missing = [f"{pairs[0][1]} or {pairs[1][1]}"]
            if missing:
                problems.append(
                    f"reply does not report the counts before and after: "
                    f"{', '.join(missing)} missing"
                )
            kept = (after.obs[m], after.var[m], _dense(dm.get_modality(m).X))
            source = (before.obs[parent], before.var[parent], before.x[parent])
            same = _equal_on_shared(kept, source)
            if same is None:
                problems.append(f"'{m}' kept no rows or no columns of '{parent}'")
            elif not same:
                problems.append(
                    f"'{m}' changed the X values of the rows and columns it kept "
                    f"from '{parent}'"
                )
        return problems

    if primary == "PREPROCESS":
        if not new:
            problems.append("wrote no new modality")
        problems += [f"removed input '{m}'" for m in removed]
        for m in existing:
            changed = _changed_keys(before.keys[m], after.keys[m])
            added = sorted(set(after.keys[m]) - set(before.keys[m]))
            missing = sorted(set(before.keys[m]) - set(after.keys[m]))
            if (
                changed
                or added
                or missing
                or after.obs[m] != before.obs[m]
                or after.var[m] != before.var[m]
            ):
                problems.append(
                    f"changed input '{m}': {', '.join(changed + added + missing) or 'axes'}"
                )
        if new_row_axis and not new_row_axis.strip():
            problems.append("new_row_axis needs a non-empty reason")
        for m in new:
            if aggregation:
                if not after.obs[m] or not after.var[m]:
                    problems.append(f"new modality '{m}' keeps no rows or no columns")
                elif not any(
                    after.var[m] == before.var[p]
                    or (
                        before.counts[p] is not None
                        and after.var[m] == before.counts[p][1]
                    )
                    for p in before.keys
                ):
                    problems.append(
                        f"row_aggregation '{m}' must keep input features in order"
                    )
            elif new_row_axis.strip():
                problems += _row_union_problems(m, before, after, dm)
            else:
                problems += _counts_kept_problems(
                    m, before, after, dm, new_feature_axis
                )
        return problems

    if primary in ("ANALYZE", "ANNOTATE"):
        problems += [f"removed modality '{m}'" for m in removed]
        written: Set[str] = set()
        for m in existing:
            b, a = before.keys[m], after.keys[m]
            if b["X"] != a["X"]:
                problems.append(f"changed X of '{m}'")
            for key in _changed_keys(b, a):
                if key == "X":
                    continue
                if primary == "ANALYZE" and _declared(key, writes):
                    written.add(key)
                else:
                    problems.append(f"changed input key '{key}' of '{m}'")
            added = sorted(set(a) - set(b))
            written.update(added)
            problems += _new_key_problems(primary, m, added, writes)
        for m in new:
            if primary == "ANNOTATE" and (p := _x_from_input(m, before, after)):
                problems.append(p)
            added = sorted(set(after.keys[m]) - union)
            if primary == "ANNOTATE":
                # an input's uns key with a value no input had was written here
                added += sorted(
                    k
                    for k, digest in after.keys[m].items()
                    if k.startswith("uns:")
                    and k in union
                    and digest not in {keys.get(k) for keys in before.keys.values()}
                )
            written.update(added)
            written.update(
                k
                for k, digest in after.keys[m].items()
                if k in union
                and _declared(k, writes)
                and digest not in {keys.get(k) for keys in before.keys.values()}
            )
            problems += _new_key_problems(primary, m, added, writes)
        if primary == "ANALYZE":
            for w in writes:
                if not any(_declared(k, [w]) for k in written):
                    problems.append(f"did not write declared key '{w}'")
        return problems

    return problems  # SYNTHESIZE, DELEGATE, CODE_EXEC: no data rule


def _new_key_problems(primary, modality, added, writes) -> List[str]:
    if primary == "ANALYZE":
        undeclared = [k for k in added if not _declared(k, writes)]
        if undeclared:
            return [
                f"wrote undeclared key(s) in '{modality}': {', '.join(undeclared)} "
                "(declare them in writes)"
            ]
        return []
    problems = []
    not_columns = [k for k in added if k.split(":")[0] not in ("obs", "var", "uns")]
    if not_columns:
        problems.append(
            f"added more than columns to '{modality}': {', '.join(not_columns)}"
        )
    uns = [k for k in added if k.startswith("uns:") and not _declared(k, writes)]
    if uns:
        problems.append(
            f"added undeclared uns key(s) to '{modality}': {', '.join(uns)} "
            "(declare them in writes)"
        )
    return problems


def _row_union_problems(name, before: _Snapshot, after: _Snapshot, dm) -> List[str]:
    """Check a declared row union against every unambiguously matched input."""
    rows = Counter(row for names in before.obs.values() for row in names)
    if not after.obs[name] or not after.var[name]:
        return [f"new modality '{name}' keeps no rows or no columns"]
    if not set(after.obs[name]) <= set(rows):
        return [f"new modality '{name}' has rows no input had"]
    output = dm.get_modality(name)
    kept_x = (after.obs[name], after.var[name], _dense(output.X))
    held = _kept_counts(output)
    kept_counts = tuple(held[1:]) if held is not None else kept_x
    problems = []
    for parent in before.keys:
        source_x = (before.obs[parent], before.var[parent], before.x[parent])
        if _equal_on_union(kept_x, source_x, row_counts=rows) is False:
            problems.append(f"'{name}' changed X values carried from '{parent}'")
        counts = before.counts[parent]
        if (
            counts is not None
            and _equal_on_union(kept_counts, counts, row_counts=rows) is False
        ):
            problems.append(f"counts of '{name}' do not equal the counts of '{parent}'")
    return problems


def _counts_kept_problems(
    name, before: _Snapshot, after: _Snapshot, dm, new_feature_axis: str = ""
) -> List[str]:
    """When the input had counts, the new modality keeps them, by value."""
    obs = set(after.obs[name])
    parents = [p for p in before.keys if obs <= set(before.obs[p])]
    if not parents:
        return [f"new modality '{name}' has rows no input had"]
    parent = next((p for p in parents if set(before.obs[p]) == obs), None)
    if new_feature_axis:
        if parent is None:
            return [f"new modality '{name}' does not keep the rows of its input"]
        return []
    parent = parent or parents[0]
    if before.counts[parent] is None:
        return []  # float intensities: nothing to keep, the input is unchanged
    kept = _kept_counts(dm.get_modality(name))
    if kept is None:
        return [f"new modality '{name}' keeps no counts (layers['counts'] or raw)"]
    label, *matrix = kept
    same = _equal_on_shared(matrix, before.counts[parent])
    if same is None:
        return [f"{label} of '{name}' shares no rows or columns with '{parent}'"]
    if not same:
        return [f"{label} of '{name}' does not equal the counts of '{parent}'"]
    return []


def _confirmed_import_record(name, ir, parameters, internal):
    loaded_file = parameters.get("loaded_file")
    return (
        internal
        and name == "import_anchor"
        and ir is None
        and isinstance(parameters.get("name"), str)
        and bool(parameters["name"])
        and isinstance(loaded_file, Mapping)
        and bool(loaded_file.get("anchored"))
    )


def _provenance_problems(metadata: Mapping[str, Any], logged) -> List[str]:
    """Check IR for obligated tools; validated internal records do not meet that duty."""
    from lobster.core.provenance.analysis_ir import AnalysisStep

    if not metadata.get("provenance"):
        return []
    steps = [
        (
            record[0],
            record[1],
            record[2] if len(record) > 2 and isinstance(record[2], Mapping) else {},
            len(record) > 3 and record[3] is True,
        )
        for record in logged
    ]
    anchored_names = {
        parameters["name"]
        for name, ir, parameters, internal in steps
        if _confirmed_import_record(name, ir, parameters, internal)
    }
    logged = [
        (name, ir)
        for name, ir, parameters, internal in steps
        if not (
            internal
            and name in _IRLESS_INTERNAL_RECORDS
            and ir is None
            and (
                _confirmed_import_record(name, ir, parameters, internal)
                or (
                    name == "save_dataset"
                    and isinstance(parameters.get("name"), str)
                    and parameters["name"] in anchored_names
                )
            )
        )
    ]
    if not logged:
        return ["logged no provenance step"]
    problems = []
    for tool_name, ir in logged:
        where = f"step '{tool_name}'"
        if ir is None:
            problems.append(f"{where} has ir=None")
            continue
        if not isinstance(ir, AnalysisStep):
            problems.append(f"{where} has ir of type {type(ir).__name__}")
            continue
        for line in ir.imports or ():
            try:
                ast.parse(line)
            except SyntaxError:
                problems.append(f"{where}: import does not parse: {line!r}")
        try:
            code = ir.render()
        except ValueError as exc:
            problems.append(f"{where}: render() failed: {exc}")
            continue
        try:
            ast.parse(code)
        except SyntaxError as exc:
            problems.append(
                f"{where}: rendered code does not parse (line {exc.lineno}: {exc.msg})"
            )
        if _TODO.search(code):
            problems.append(f"{where}: rendered code holds a # TODO")
        if _TEMPLATE_LEFTOVER.search(code):
            problems.append(f"{where}: rendered code holds template markers")
    return problems


# ---------------------------------------------------------------------------
# Running a call
# ---------------------------------------------------------------------------


@dataclass
class _Context:
    dm: Any
    mp: Any
    tools: Dict[str, Any]
    iso: doubles.Isolation
    workspace: Any
    delegation: List[str]
    #: Isolation problems of setup and the factory build, told on the first call.
    pending: List[str] = field(default_factory=list)


@dataclass
class _Outcome:
    tool: Any
    content: Any = None
    status: str = "success"
    raised: Optional[BaseException] = None
    logged: List[Tuple[str, Any, Mapping[str, Any], bool]] = field(default_factory=list)
    events: list = field(default_factory=list)
    before: Optional[_Snapshot] = None
    after: Optional[_Snapshot] = None
    figure_before: Dict[str, Any] = field(default_factory=dict)
    tree_after: Dict[str, str] = field(default_factory=dict)
    store_before: str = ""
    store_after: str = ""
    isolation: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        content = self.content
        if isinstance(content, list):
            return "\n".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in content
            )
        return "" if content is None else str(content)

    @property
    def reply(self):
        from lobster.core.tool_contract.protocol import parse_tool_error

        return parse_tool_error(self.content)

    @property
    def primary(self) -> str:
        categories = (getattr(self.tool, "metadata", None) or {}).get("categories")
        return categories[0] if categories else ""


def _spy_log(mp, logged: list) -> None:
    import functools
    import inspect

    from lobster.core.runtime.data_manager import DataManagerV2

    original = DataManagerV2.log_tool_usage
    signature = inspect.signature(original)
    internal_callers = {
        name: getattr(DataManagerV2, method).__code__
        for name, method in _IRLESS_INTERNAL_RECORDS.items()
    }

    @functools.wraps(original)
    def log_tool_usage(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        name = bound.arguments.get("tool_name")
        caller_code = inspect.currentframe().f_back.f_code
        logged.append(
            (
                name,
                bound.arguments.get("ir"),
                bound.arguments.get("parameters") or {},
                caller_code is internal_callers.get(name),
            )
        )
        return original(self, *args, **kwargs)

    mp.setattr(DataManagerV2, "log_tool_usage", log_tool_usage)


def _call(
    ctx: _Context, tool_name: str, args, tool_call_id: str, replies=(), *, keep_x=False
):
    """Invoke one tool; ``None`` when the tool is not bound."""
    import pytest

    from lobster.config.aquadif import figure_tool_key, is_transitional_figure_producer

    tool = ctx.tools.get(tool_name)
    if tool is None:
        return None
    producer = is_transitional_figure_producer(figure_tool_key(tool))
    outcome = _Outcome(tool)
    primary = outcome.primary
    outcome.before = _snapshot(ctx.dm, primary, keep_x=keep_x)
    outcome.figure_before = {
        "tree": _file_tree(ctx.workspace),
        "catalog": _catalog(ctx.dm),
        "readers": _readers(ctx.dm),
        "data": _dataset_digests(ctx.dm) if producer else None,
    }
    outcome.store_before = _store_digest(ctx.dm)
    build_problems, ctx.pending = ctx.pending, []
    ctx.iso.reset(replies)
    spies = pytest.MonkeyPatch()
    _install_figure_spies(spies, outcome.events, ctx.dm, ctx.workspace)
    _spy_log(spies, outcome.logged)
    try:
        outcome.content, outcome.status = _invoke(tool, args, tool_call_id)
    except Exception as exc:  # pass-through errors (interrupts, refusals) end here
        outcome.raised = exc
    finally:
        spies.undo()
    outcome.after = _snapshot(ctx.dm)
    outcome.tree_after = _file_tree(ctx.workspace)
    outcome.store_after = _store_digest(ctx.dm)
    outcome.isolation = build_problems + ctx.iso.problems()
    return outcome


def _figure_problems(ctx, outcome, args, tool_call_id) -> List[str]:
    """The figure checks of :func:`check_figure_tool_case` on this call."""
    from lobster.config.aquadif import figure_tool_key, is_transitional_figure_producer

    producer = is_transitional_figure_producer(figure_tool_key(outcome.tool))
    before = outcome.figure_before
    if producer and args.get("save_plot") is not False:
        problems = _producer_violations(
            outcome.events, ctx.dm, ctx.workspace, tool_call_id, before
        )
    else:
        problems = _no_figure_violations(
            outcome.events, ctx.dm, before["catalog"], before["readers"], producer
        ) + _file_violations(ctx.workspace, before["tree"], outcome.tree_after)
    if producer:
        data_after = _dataset_digests(ctx.dm)
        if set(data_after) != set(before["data"]):
            problems.append("the set of modalities changed")
        for mod in sorted(set(before["data"]) & set(data_after)):
            diff = [
                f
                for f in PRODUCER_DATASET_FIELDS
                if before["data"][mod][f] != data_after[mod][f]
            ]
            if diff:
                problems.append(f"modality '{mod}' changed: {', '.join(diff)}")
    return problems


def _first_line(text: str, limit: int = 160) -> str:
    line = text.strip().splitlines()[0] if text.strip() else "(empty reply)"
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _success_problems(
    ctx, outcome, args, tool_call_id, spec=None
) -> List[Tuple[str, str]]:
    """``(rule, seen)`` pairs for a call that must succeed; ``spec`` is the case
    or step (assertion and explicit write/axis declarations)."""
    assert_success = getattr(spec, "assert_success", None)
    if outcome.raised is not None:
        exc = outcome.raised
        return [("success", f"raised {type(exc).__name__}: {exc}")]
    problems: List[Tuple[str, str]] = []
    problems += [("isolation", p) for p in outcome.isolation]
    if outcome.status == "error" or outcome.reply is not None:
        problems.append(("success", f"returned an error: {_first_line(outcome.text)}"))
        return problems
    if outcome.text.strip() in _NO_REPLY:
        problems.append(("success", f"returned no reply ({outcome.text.strip()!r})"))
    aggregation = getattr(spec, "row_aggregation", "")
    if (not isinstance(aggregation, str) or aggregation != "") and not callable(
        assert_success
    ):
        problems.append(
            ("assert_success", "row_aggregation requires a callable assert_success")
        )
    elif assert_success is not None:
        try:
            assert_success(outcome.content, ctx.dm)
        except AssertionError as exc:
            problems.append(("assert_success", str(exc) or "failed"))
    problems += [
        ("figure", p) for p in _figure_problems(ctx, outcome, args, tool_call_id)
    ]
    problems += [
        (f"category {outcome.primary}", p)
        for p in _category_problems(
            outcome.primary,
            outcome.before,
            outcome.after,
            outcome.text,
            ctx.dm,
            getattr(spec, "writes", ()),
            getattr(spec, "new_feature_axis", ""),
            getattr(spec, "removes", ()),
            getattr(spec, "new_row_axis", ""),
            getattr(spec, "row_aggregation", ""),
        )
    ]
    metadata = getattr(outcome.tool, "metadata", None) or {}
    problems += [
        ("provenance", p) for p in _provenance_problems(metadata, outcome.logged)
    ]
    problems += [("utility write", p) for p in _utility_write_problems(outcome)]
    return problems


def _store_digest(dm) -> str:
    """Digest of ``metadata_store``, where tools keep results that later tools read."""
    return _digest(getattr(dm, "metadata_store", None))


def _utility_write_problems(outcome) -> List[str]:
    """A Utility call that writes a workspace file (queues included) or the metadata
    store logs one step of its own with an IR, so the session record shows the write."""
    if outcome.primary != "UTILITY":
        return []
    added, changed, removed = _tree_delta(
        outcome.figure_before["tree"], outcome.tree_after
    )
    # A queue touches its empty file on first access; an empty new file holds nothing.
    added = [rel for rel in added if outcome.tree_after[rel] != _EMPTY_FILE]
    wrote = added + changed + removed
    if outcome.store_before != outcome.store_after:
        wrote.append("metadata_store")
    name = outcome.tool.name
    recorded = any(step[0] == name and step[1] is not None for step in outcome.logged)
    if not wrote or recorded:
        return []
    shown = ", ".join(wrote[:5]) + (" ..." if len(wrote) > 5 else "")
    return [f"wrote {shown} without a provenance step for '{name}' with an IR"]


def _allowed_failure_writes(workspace, patterns):
    """Resolve declared globs to regular files inside the workspace, never links."""
    allowed, problems = set(), []
    if not patterns:
        return allowed, problems
    if isinstance(patterns, (str, bytes)):
        return allowed, [
            "failure_writes must be a sequence of workspace-relative globs"
        ]
    if workspace is None:
        return allowed, ["failure_writes needs a workspace"]
    root = Path(workspace).resolve()
    for pattern in patterns:
        if (
            not isinstance(pattern, str)
            or not pattern.strip()
            or "\\" in pattern
            or PurePosixPath(pattern).is_absolute()
            or PureWindowsPath(pattern).drive
            or ".." in PurePosixPath(pattern).parts
        ):
            problems.append(
                f"failure_writes must use workspace-relative globs: {pattern!r}"
            )
            continue
        try:
            for path in root.glob(pattern):
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.resolve().is_relative_to(root)
                ):
                    allowed.add(path.relative_to(root).as_posix())
        except (OSError, ValueError):
            problems.append(f"failure_writes glob cannot be checked: {pattern!r}")
    return allowed, problems


def _no_effect_problems(outcome, *, failure_writes=(), workspace=None) -> List[str]:
    """A refused call changes no data and logs no step; only declared recovery files may change."""
    allowed, problems = _allowed_failure_writes(workspace, failure_writes)
    before, after = outcome.before, outcome.after
    if set(after.keys) != set(before.keys):
        added = sorted(set(after.keys) - set(before.keys))
        removed = sorted(set(before.keys) - set(after.keys))
        problems.append(f"modalities changed (added {added}, removed {removed})")
    for m in set(before.keys) & set(after.keys):
        changed = _changed_keys(before.keys[m], after.keys[m])
        changed += sorted(set(before.keys[m]) ^ set(after.keys[m]))
        if changed or before.obs[m] != after.obs[m] or before.var[m] != after.var[m]:
            problems.append(f"changed '{m}': {', '.join(changed) or 'axes'}")
    if outcome.logged:
        problems.append(f"logged {len(outcome.logged)} provenance step(s)")
    added, changed, removed = _tree_delta(
        outcome.figure_before["tree"], outcome.tree_after
    )
    unexpected = [name for name in added + changed if name not in allowed]
    if unexpected:
        problems.append(f"wrote file(s): {', '.join(unexpected)}")
    if removed:
        problems.append(f"removed file(s): {', '.join(removed)}")
    staged = [e for e in outcome.events if e[0] == "stage" and e[1] == "end"]
    if staged:
        problems.append(f"staged {len(staged)} figure(s)")
    return problems


def _required_args(tool) -> Set[str]:
    schema = tool.tool_call_schema
    fields = getattr(schema, "model_fields", None) or {}
    return {name for name, info in fields.items() if info.is_required()}


def _dependency_present(name: str) -> bool:
    import importlib.util

    try:
        if importlib.util.find_spec(name) is not None:
            return True
    except (ImportError, ValueError):
        pass
    return shutil.which(name) is not None


def _module_imports(name: str) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _probe_adata():
    import anndata as ad
    import numpy as np

    return ad.AnnData(
        X=np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]], dtype=np.float32)
    )


def _prompt_text(prompt) -> Optional[str]:
    if isinstance(prompt, str):
        return prompt
    content = getattr(prompt, "content", None)
    return content if isinstance(content, str) else None


# ---------------------------------------------------------------------------
# The mixin
# ---------------------------------------------------------------------------


class ToolContractTestMixin(FigureContractTestMixin):
    """Executed per-agent tool contract. Replaces the agent's figure class.

    Set ``agent_module``, ``factory_name`` (and ``factory_module`` when the
    factory lives elsewhere), ``expected_tools``, and return cases from
    :meth:`tool_cases` and, as needed, :meth:`chain_cases`,
    :meth:`param_effect_cases` and :meth:`recorded_response_cases`.
    """

    #: Inventory lock: every tool the factory binds, Utility tools included.
    #: The graph's handoff tools and the shared code tool are not listed.
    expected_tools: ClassVar[Set[str]] = set()
    #: ``{tool: module}``: the tool may be absent only while the module does not import.
    optional_tools: ClassVar[Mapping[str, str]] = {}
    #: ``{tool: Skip}``: the only way a bound tool goes without a ToolCase.
    tool_contract_skips: ClassVar[Mapping[str, Skip]] = {}
    #: ``{name: reason}``: snake_case names the prompt may use that are not bound tools.
    prompt_allowed_names: ClassVar[Mapping[str, str]] = {}
    #: Reason a parent agent need not have IMPORT and QUALITY tools (reported).
    parent_minimum_waiver: ClassVar[str] = ""

    def tool_cases(self) -> List[ToolCase]:
        """Valid calls; every bound tool needs one, a recorded case or a Skip."""
        return []

    def chain_cases(self) -> List[ChainCase]:
        """Calls in order on one data manager; a parent agent needs one."""
        return []

    def param_effect_cases(self) -> List[ParamEffectCase]:
        """Parameters that must change the result; every Filter tool needs one."""
        return []

    def recorded_response_cases(self) -> List[RecordedResponseCase]:
        """Network tools against recorded replies."""
        return []

    # The figure tests of the parent class read these.
    def figure_tool_cases(self) -> List[FigureToolCase]:
        return list(self.tool_cases())

    @property
    def figure_contract_skips(self) -> Dict[str, str]:  # type: ignore[override]
        return {name: skip.why for name, skip in self.tool_contract_skips.items()}

    # -- building -----------------------------------------------------------

    def _agent_config(self):
        module = importlib.import_module(self.agent_module)
        return getattr(module, "AGENT_CONFIG", None)

    def _agent_name(self) -> str:
        config = self._agent_config()
        return getattr(config, "name", None) or self.factory_name

    def _children(self) -> List[str]:
        config = self._agent_config()
        return list(getattr(config, "child_agents", None) or [])

    def _delegation_tools(self, dm) -> list:
        """Handoff tools built by the graph's own function, one per child."""
        from lobster.agents.graph import _create_lazy_delegation_tool
        from lobster.core.component_registry import component_registry

        agents = component_registry.list_agents()
        return [
            _create_lazy_delegation_tool(
                child,
                {},
                getattr(agents.get(child), "description", "") or "",
                data_manager=dm,
            )
            for child in self._children()
        ]

    @contextmanager
    def _context(self, workspace, setup=None, *, served=(), escape=None):
        """Doubles -> fresh ``DataManagerV2`` -> ``setup`` -> real factory -> the
        tool contract on every tool. A factory that cannot be built raises."""
        import pytest

        from lobster.core.runtime.data_manager import DataManagerV2
        from lobster.core.tool_contract.apply import apply_tool_contract

        factory, _ = self._figure_factory()
        os.makedirs(workspace, exist_ok=True)
        with pytest.MonkeyPatch.context() as mp:
            with doubles.isolate(mp, served=served) as iso:
                for var in [
                    v for v in os.environ if v.startswith("LOBSTER_CODE_TOOL_")
                ]:
                    mp.delenv(var)
                mp.setenv("LOBSTER_CODE_TOOL", "all")
                dm = DataManagerV2(workspace_path=workspace)
                if setup is not None:
                    setup(dm, mp)
                if escape is not None:
                    escape(mp)
                delegation = self._delegation_tools(dm)
                graph = factory(
                    data_manager=dm,
                    callback_handler=MagicMock(),
                    agent_name=self._agent_name(),
                    delegation_tools=delegation,
                    workspace_path=dm.workspace_path,
                )
                tools = {t.name: apply_tool_contract(t) for t in _extract_tools(graph)}
                pending = iso.problems()
                yield _Context(
                    dm, mp, tools, iso, workspace, [t.name for t in delegation], pending
                )

    def _core_tools(self, ctx: _Context) -> Set[str]:
        """Tools core owns and checks itself: handoffs and the shared code tool."""
        from lobster.config.aquadif import TRUSTED_FIGURE_SUBMITTERS, figure_tool_key

        return set(ctx.delegation) | {
            name
            for name, tool in ctx.tools.items()
            if figure_tool_key(tool) in TRUSTED_FIGURE_SUBMITTERS
        }

    def _fail(self, problems: List[Tuple[str, str, str]], title: str) -> None:
        lines = [
            f"{self.factory_name} · {tool} · {rule}: {seen}"
            for tool, rule, seen in problems
        ]
        assert not lines, (  # nosec B101 # Contract-test assertion.
            f"{title}:\n  - " + "\n  - ".join(lines)
        )

    def _report(self, record_property, text: str) -> None:
        record_property("tool_contract", text)
        warnings.warn(ToolContractReport(text), stacklevel=2)

    def _run(self, ctx, spec, call_id, label):
        """Run a case or chain step that must succeed; ``(tool, rule, seen)``."""
        replies = getattr(spec, "model_replies", ())
        outcome = _call(
            ctx,
            spec.tool_name,
            spec.args,
            call_id,
            replies,
            keep_x=bool(getattr(spec, "new_row_axis", "")),
        )
        if outcome is None:
            return [(label, "bound", f"tool '{spec.tool_name}' is not bound")]
        return [
            (label, rule, seen)
            for rule, seen in _success_problems(ctx, outcome, spec.args, call_id, spec)
        ]

    # -- tests ----------------------------------------------------------------

    def test_figure_tool_cases_hold(self, tmp_path, record_property) -> None:
        """Every ToolCase: figure checks, category rule, provenance, isolation."""
        problems = []
        cases = list(self.tool_cases())
        for i, case in enumerate(cases):
            with self._context(tmp_path / f"case_{i}", case.setup) as ctx:
                problems += self._run(
                    ctx, case, f"kit_call_{i}", case.label or case.tool_name
                )
        declared = [
            f"{c.label or c.tool_name} ({c.new_feature_axis})"
            for c in cases
            if getattr(c, "new_feature_axis", "")
        ]
        self._report(
            record_property,
            f"Tool cases for {self.factory_name}: {len(cases)} run; counts not compared "
            f"by value (new feature axis): {declared or 'none'}. "
            f"Row aggregations (count sums checked by assert_success): "
            f"{[(c.label or c.tool_name, c.row_aggregation) for c in cases if getattr(c, 'row_aggregation', '') != '']}.",
        )
        self._fail(problems, "Tool cases")

    def test_tool_contract_coverage(self, tmp_path, record_property) -> None:
        """Every bound tool has a ToolCase, a recorded case or a valid Skip."""
        problems: List[Tuple[str, str, str]] = []
        with self._context(tmp_path / "inventory") as ctx:
            bound = set(ctx.tools) - self._core_tools(ctx)
        cased = {c.tool_name for c in self.tool_cases()}
        recorded = {c.tool_name for c in self.recorded_response_cases()}
        skips = dict(self.tool_contract_skips)
        for name in sorted(bound - cased - recorded - set(skips)):
            problems.append(
                (name, "coverage", "no ToolCase, no recorded case, no Skip")
            )
        for i, (name, skip) in enumerate(sorted(skips.items())):
            problems += [
                (name, "skip", p)
                for p in self._skip_problems(
                    tmp_path / f"skip_{i}", name, skip, bound, cased, recorded
                )
            ]
        by_reason = {
            reason.value: sorted(n for n, s in skips.items() if s.reason == reason)
            for reason in SkipReason
        }
        self._report(
            record_property,
            f"Tool contract coverage for {self.factory_name}: "
            f"{len(bound & (cased | recorded))} of {len(bound)} tools with cases; "
            f"skips {by_reason}. "
            f"Declared removals: {[(c.label or c.tool_name, c.removes) for c in self.tool_cases() if getattr(c, 'removes', ())]}; "
            f"new row axes: {[(c.label or c.tool_name, c.new_row_axis) for c in self.tool_cases() if getattr(c, 'new_row_axis', '')]}; "
            f"row aggregations: {[(c.label or c.tool_name, c.row_aggregation) for c in self.tool_cases() if getattr(c, 'row_aggregation', '') != '']}; "
            f"chain row aggregations: {[(f'{c.label}[{i}] {s.tool_name}', s.row_aggregation) for c in self.chain_cases() for i, s in enumerate(c.steps) if getattr(s, 'row_aggregation', '') != '']}; "
            f"recorded success new feature axes: {[(c.label or c.tool_name, c.new_feature_axis) for c in self.recorded_response_cases() if c.new_feature_axis]}; "
            f"failure writes: {[(c.label or c.tool_name, c.failure_writes) for c in self.recorded_response_cases() if c.failure_writes]}; "
            f"ir-less internal records: {sorted(_IRLESS_INTERNAL_RECORDS)} (validated anchored imports only).",
        )
        self._fail(problems, "Tool contract coverage")

    def _skip_problems(
        self, workspace, name, skip, bound, cased, recorded
    ) -> List[str]:
        if not isinstance(skip, Skip) or not isinstance(skip.reason, SkipReason):
            return ["skip is not a Skip with a SkipReason"]
        problems = []
        if not skip.why.strip():
            problems.append("skip needs a reason in why")
        if name not in bound and name not in self.optional_tools:
            problems.append("skip names a tool the factory does not bind")
        if name in cased:
            problems.append("has a ToolCase and a Skip; remove the Skip")
        if skip.reason is SkipReason.NETWORK:
            if name not in recorded:
                problems.append(
                    "a NETWORK skip needs a RecordedResponseCase for the tool"
                )
            return problems
        if not skip.dependency:
            return problems + ["an OPTIONAL_DEPENDENCY skip names its dependency"]
        if _dependency_present(skip.dependency):
            return problems + [
                f"stale skip: '{skip.dependency}' is installed; give the tool a ToolCase"
            ]
        if name not in bound:
            return problems
        with self._context(workspace, skip.setup) as ctx:
            outcome = _call(ctx, name, skip.args, "kit_skip_call")
        if outcome.raised is not None:
            problems.append(
                f"raised {type(outcome.raised).__name__} without '{skip.dependency}'"
            )
        elif (
            outcome.reply is None
            or not outcome.reply.refused
            or skip.dependency not in outcome.text
        ):
            problems.append(
                f"without '{skip.dependency}' the tool must return the refused reply "
                f"naming it; seen: {_first_line(outcome.text)}"
            )
        return problems

    def test_tool_inventory(self, tmp_path) -> None:
        """The bound tools equal ``expected_tools`` (optional tools may be absent)."""
        with self._context(tmp_path / "inventory") as ctx:
            bound = set(ctx.tools) - self._core_tools(ctx)
        expected = set(self.expected_tools)
        problems: List[Tuple[str, str, str]] = []
        if not expected:
            problems.append(
                ("*", "inventory", f"set expected_tools; bound: {sorted(bound)}")
            )
        for name, module in sorted(self.optional_tools.items()):
            if name not in expected:
                problems.append(
                    (name, "inventory", "optional tool not in expected_tools")
                )
            if name not in bound and _module_imports(module):
                problems.append(
                    (name, "inventory", f"'{module}' imports but the tool is not bound")
                )
        absent_ok = {
            n for n, m in self.optional_tools.items() if not _module_imports(m)
        }
        for name in sorted(expected - bound - absent_ok):
            problems.append((name, "inventory", "expected but not bound"))
        for name in sorted(bound - expected):
            problems.append((name, "inventory", "bound but not in expected_tools"))
        self._fail(problems, "Tool inventory")

    def test_error_shape(self, tmp_path, record_property) -> None:
        """A call with an unknown modality refuses in the one shape, names the
        loaded modality, and changes nothing."""
        with self._context(tmp_path / "inventory") as ctx:
            bound = sorted(set(ctx.tools) - self._core_tools(ctx))
            schemas = {name: ctx.tools[name] for name in bound}
        cases: Dict[str, Tuple[Mapping[str, Any], Any]] = {}
        for case in list(self.tool_cases()) + list(self.recorded_response_cases()):
            cases.setdefault(case.tool_name, (case.args, case.setup))
        skips = self.tool_contract_skips
        for name, skip in skips.items():
            cases.setdefault(name, (skip.args, skip.setup))

        problems: List[Tuple[str, str, str]] = []
        no_modality: List[str] = []
        not_probed: List[str] = []
        for i, name in enumerate(bound):
            args, setup = cases.get(name, ({}, None))
            with self._context(tmp_path / f"probe_{i}", setup) as ctx:
                loaded = set(ctx.dm.list_modalities())
                params = [
                    k for k, v in args.items() if isinstance(v, str) and v in loaded
                ]
                if not params and not args:
                    params = [
                        p for p in schemas[name].args if _MODALITY_PARAM.search(p)
                    ]
                    others = _required_args(schemas[name]) - set(params)
                    if params and others:
                        not_probed.append(
                            f"{name} (needs {sorted(others)}; give it a case)"
                        )
                        continue
                if not params:
                    no_modality.append(name)
                    continue
                ctx.dm.store_modality(PROBE_MODALITY, _probe_adata())
                probe_args = {**args, **{p: UNKNOWN_MODALITY for p in params}}
                outcome = _call(ctx, name, probe_args, f"kit_probe_{i}")
            problems += [(name, "error shape", p) for p in _refusal_problems(outcome)]
        probed = len(bound) - len(no_modality) - len(not_probed)
        self._report(
            record_property,
            f"Error shape for {self.factory_name}: probed {probed} tools; treated as "
            f"having no modality argument: {no_modality or 'none'}; "
            f"not probed: {not_probed or 'none'}.",
        )
        self._fail(problems, "Error shape")

    def test_prompt_names_bound_tools(self, tmp_path) -> None:
        """Every tool-like name in the prompt is bound, or allowed with a reason."""
        module = importlib.import_module(self.factory_module or self.agent_module)
        captured: Dict[str, Any] = {}

        def recording(real):
            def create_react_agent(*args, **kwargs):
                captured["prompt"] = kwargs.get("prompt")
                return real(*args, **kwargs)

            return create_react_agent

        def capture(dm, mp):
            # The factory's module, and the expert builder for a factory that
            # builds through build_expert; each only where the name is imported.
            builder = importlib.import_module(BUILDER_MODULE)
            for target in dict.fromkeys((module, builder)):
                if hasattr(target, "create_react_agent"):
                    real = target.create_react_agent
                    mp.setattr(target, "create_react_agent", recording(real))

        with self._context(tmp_path / "prompt", capture) as ctx:
            tools = dict(ctx.tools)
        problems: List[Tuple[str, str, str]] = []
        text = _prompt_text(captured.get("prompt"))
        if text is None:
            problems.append(
                ("*", "prompt", "no text prompt passed to create_react_agent")
            )
            self._fail(problems, "Prompt names")
        params = {p for t in tools.values() for p in t.args}
        verbs = TOOL_VERBS | {n.split("_")[0] for n in tools}
        named = {
            w for w in _SNAKE_WORD.findall(text) if w.split("_")[0] in verbs
        } - params
        allowed = dict(self.prompt_allowed_names)
        for name in sorted(named - set(tools) - set(allowed)):
            problems.append(
                (name, "prompt", "named in the prompt but not a bound tool")
            )
        for name, reason in sorted(allowed.items()):
            if not str(reason).strip():
                problems.append((name, "prompt", "allowed name needs a reason"))
            if name in tools or name not in named:
                problems.append((name, "prompt", "stale entry in prompt_allowed_names"))
        self._fail(problems, "Prompt names")

    def test_parent_and_handoffs(self, tmp_path, record_property) -> None:
        """Parent status comes from ``child_agents``; each child resolves and gets
        the graph's handoff tool; a parent has the minimum categories."""
        from lobster.core.component_registry import AGENT_TO_PACKAGE, component_registry

        config = self._agent_config()
        problems: List[Tuple[str, str, str]] = []
        if config is None:
            self._fail([("*", "parent", "agent module has no AGENT_CONFIG")], "Parent")
        children = self._children()
        parent = bool(children)
        flag = getattr(self, "is_parent_agent", None)
        if flag is not None and bool(flag) != parent:
            problems.append(
                (
                    "*",
                    "parent",
                    f"is_parent_agent={flag} but child_agents gives {parent}",
                )
            )
        agents = component_registry.list_agents()
        for child in children:
            child_config = agents.get(child)
            expected = f"handoff_to_{child}"
            if child_config is None:
                package = AGENT_TO_PACKAGE.get(child)
                if package and not _distribution_installed(package):
                    # The child's package is optional for this one: the
                    # install really lacks it. A typo still fails below.
                    self._report(
                        record_property,
                        f"{self.factory_name}: child {child} not checked: its "
                        f"package {package} is not installed",
                    )
                    continue
                problems.append((child, "parent", "child is not in the agent registry"))
            elif child_config.handoff_tool_name not in (None, expected):
                problems.append(
                    (
                        child,
                        "parent",
                        f"handoff_tool_name {child_config.handoff_tool_name!r} "
                        f"is not the graph's {expected!r}",
                    )
                )
            elif (
                child_config.supervisor_accessible
                and not child_config.handoff_tool_name
            ):
                # A child may also be reachable from the supervisor; the
                # supervisor's tool needs the name.
                problems.append(
                    (
                        child,
                        "parent",
                        "supervisor_accessible child has no handoff_tool_name",
                    )
                )
        with self._context(tmp_path / "parent") as ctx:
            tools = dict(ctx.tools)
            delegation = list(ctx.delegation)
        for name in delegation:
            if name not in tools:
                problems.append(
                    (name, "parent", "factory does not bind delegation_tools")
                )
        categories = {
            c for t in tools.values() for c in (t.metadata or {}).get("categories", [])
        }
        missing = [c for c in ("IMPORT", "QUALITY") if c not in categories]
        if not ({"ANALYZE", "DELEGATE"} & categories):
            missing.append("ANALYZE or DELEGATE")
        waiver = self.parent_minimum_waiver.strip()
        if parent and missing and not waiver:
            problems.append(
                ("*", "parent", f"parent minimum missing: {', '.join(missing)}")
            )
        if waiver and not (parent and missing):
            problems.append(("*", "parent", "stale parent_minimum_waiver: remove it"))
        if waiver and parent and missing:
            self._report(
                record_property,
                f"{self.factory_name}: parent minimum waived ({', '.join(missing)} "
                f"missing): {waiver}",
            )
        self._fail(problems, "Parent and handoffs")

    def test_chain_cases(self, tmp_path) -> None:
        """Each chain runs in order on one data manager; later steps pass only
        required arguments."""
        chains = list(self.chain_cases())
        problems: List[Tuple[str, str, str]] = []
        if self._children() and not chains:
            problems.append(
                ("*", "chain", "a parent agent needs at least one ChainCase")
            )
        for c, chain in enumerate(chains):
            with self._context(tmp_path / f"chain_{c}", chain.setup) as ctx:
                for s, step in enumerate(chain.steps):
                    label = f"{chain.label}[{s}] {step.tool_name}"
                    tool = ctx.tools.get(step.tool_name)
                    if s and tool is not None:
                        optional = sorted(set(step.args) - _required_args(tool))
                        if optional:
                            problems.append(
                                (
                                    label,
                                    "chain",
                                    f"passes optional argument(s) {optional}",
                                )
                            )
                    found = self._run(ctx, step, f"kit_chain_{c}_{s}", label)
                    problems += found
                    if any(rule in ("success", "bound") for _, rule, _ in found):
                        problems.append((label, "chain", "chain stopped here"))
                        break
        self._fail(problems, "Chain cases")

    def test_param_effect_cases(self, tmp_path) -> None:
        """A changed parameter changes the result; every Filter tool has one."""
        cases = list(self.param_effect_cases())
        problems: List[Tuple[str, str, str]] = []
        with self._context(tmp_path / "inventory") as ctx:
            filters = sorted(
                n
                for n, t in ctx.tools.items()
                if ((t.metadata or {}).get("categories") or [""])[0] == "FILTER"
            )
        for name in filters:
            if not any(c.tool_name == name for c in cases):
                problems.append(
                    (name, "param effect", "a Filter tool needs a ParamEffectCase")
                )
        for c, case in enumerate(cases):
            label = case.label or f"{case.tool_name}.{case.param}"
            if len(case.values) != 2 or case.values[0] == case.values[1]:
                problems.append((label, "param effect", "give two different values"))
                continue
            seen = []
            for v, value in enumerate(case.values):
                args = {**case.args, case.param: value}
                with self._context(tmp_path / f"effect_{c}_{v}", case.setup) as ctx:
                    outcome = _call(
                        ctx,
                        case.tool_name,
                        args,
                        f"kit_effect_{c}_{v}",
                        case.model_replies,
                    )
                    if outcome is None:
                        problems.append((label, "bound", "tool is not bound"))
                        break
                    found = _success_problems(ctx, outcome, args, f"kit_effect_{c}_{v}")
                    problems += [(f"{label}={value!r}", r, s) for r, s in found]
                    seen.append(case.observe(ctx.dm, outcome.content))
                    for number in (
                        case.reply_numbers(ctx.dm) if case.reply_numbers else ()
                    ):
                        if not _mentions(outcome.text, number):
                            problems.append(
                                (
                                    f"{label}={value!r}",
                                    "param effect",
                                    f"reply does not report {number}",
                                )
                            )
            if len(seen) == 2 and seen[0] == seen[1]:
                problems.append(
                    (
                        label,
                        "param effect",
                        f"both values give the same result: {seen[0]!r}",
                    )
                )
        self._fail(problems, "Parameter effect cases")

    def test_recorded_response_cases(self, tmp_path) -> None:
        """The recorded body succeeds; bad replies change no data and log no step.
        Only declared workspace-relative recovery files may be written on failure.
        """
        problems: List[Tuple[str, str, str]] = []
        for c, case in enumerate(self.recorded_response_cases()):
            label = case.label or case.tool_name
            sizes = [len(r.load()) for r in case.responses]
            if not sizes:
                problems.append(
                    (label, "recorded", "give at least one RecordedResponse")
                )
                continue
            if max(sizes) > doubles.MAX_RECORDED_BYTES:
                problems.append(
                    (
                        label,
                        "recorded",
                        f"a body exceeds {doubles.MAX_RECORDED_BYTES} bytes",
                    )
                )
            if case.replace_function and len(case.responses) != 1:
                problems.append(
                    (label, "recorded", "replace_function takes exactly one response")
                )
                continue
            for variant in doubles.VARIANTS:
                escape = served = None
                if case.replace_function:
                    escape = functools.partial(
                        doubles.replace_function,
                        dotted=case.replace_function,
                        response=case.responses[0],
                        variant=variant,
                    )
                else:
                    served = doubles.serve(case.responses, variant)
                call_id = f"kit_recorded_{c}_{variant}"
                with self._context(
                    tmp_path / f"recorded_{c}_{variant}",
                    case.setup,
                    served=served or (),
                    escape=escape,
                ) as ctx:
                    if variant == "recorded":
                        problems += self._run(ctx, case, call_id, f"{label} (recorded)")
                        continue
                    outcome = _call(
                        ctx, case.tool_name, case.args, call_id, case.model_replies
                    )
                if outcome is None:
                    problems.append((label, "bound", "tool is not bound"))
                    break
                problems += [
                    (f"{label} ({variant})", "recorded", p)
                    for p in _bad_reply_problems(
                        outcome,
                        failure_writes=case.failure_writes,
                        workspace=ctx.workspace,
                    )
                ]
        self._fail(problems, "Recorded response cases")


def _refusal_problems(outcome) -> List[str]:
    """The error-shape rule for an unknown modality."""
    from lobster.core.tool_contract.protocol import REFUSED

    if outcome.raised is not None:
        exc = outcome.raised
        return [f"raised {type(exc).__name__}: {exc}"]
    problems = list(outcome.isolation)
    reply = outcome.reply
    if outcome.status != "error":
        problems.append(
            "returned a success reply: the tool body returns error text from a "
            "blanket except instead of raising ToolRefusal; seen: "
            + _first_line(outcome.text)
        )
    elif reply is None:
        problems.append(
            f"error reply not in the one shape: {_first_line(outcome.text)}"
        )
    elif reply.kind != REFUSED:
        problems.append(
            f"failed instead of refusing ({reply.why}); guard the modality with "
            "require_modality"
        )
    elif PROBE_MODALITY not in outcome.text:
        problems.append(
            f"the refusal does not name the loaded modality '{PROBE_MODALITY}'"
        )
    return problems + _no_effect_problems(outcome)


def _bad_reply_problems(outcome, *, failure_writes=(), workspace=None) -> List[str]:
    """A bad reply changes nothing except explicitly declared recovery files."""
    if outcome.raised is not None:
        exc = outcome.raised
        return [f"raised {type(exc).__name__}: {exc}"]
    problems = list(outcome.isolation)
    if outcome.status != "error" or outcome.reply is None:
        problems.append(
            f"accepted a bad reply or returned error text: {_first_line(outcome.text)}"
        )
    return problems + _no_effect_problems(
        outcome, failure_writes=failure_writes, workspace=workspace
    )
