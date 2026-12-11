"""The rules of the contract kit, one compliant and one violating input each."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.testing.contract_kit import (
    _category_problems,
    _mentions,
    _provenance_problems,
    _snapshot,
)


class _DM:
    """Dict-backed stand-in: the rules read only these two methods."""

    def __init__(self, **modalities):
        self.modalities = dict(modalities)

    def list_modalities(self):
        return list(self.modalities)

    def get_modality(self, name):
        return self.modalities[name]


def _counts(n_obs=4, n_vars=3):
    x = np.arange(1, n_obs * n_vars + 1, dtype=np.float32).reshape(n_obs, n_vars)
    return ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_vars)]),
    )


def _rule(primary, dm, change, text="", writes=(), new_feature_axis="", **declarations):
    """Snapshot, apply ``change(dm)``, snapshot, return the rule's problems."""
    before = _snapshot(dm, primary, keep_x=bool(declarations.get("new_row_axis")))
    change(dm)
    after = _snapshot(dm)
    return _category_problems(
        primary, before, after, text, dm, writes, new_feature_axis, **declarations
    )


def _store(name, make):
    def change(dm):
        dm.modalities[name] = make(dm)

    return change


def test_import_creates_a_modality():
    assert _rule("IMPORT", _DM(), _store("new", lambda dm: _counts())) == []
    assert "created no modality" in _rule("IMPORT", _DM(), lambda dm: None)[0]


def test_quality_never_changes_x():
    def qc_copy(dm):
        out = dm.modalities["m"].copy()
        out.obs["total"] = np.asarray(out.X.sum(axis=1)).ravel()
        return out

    assert _rule("QUALITY", _DM(m=_counts()), _store("m_qc", qc_copy)) == []

    def scale_in_place(dm):
        dm.modalities["m"].X = dm.modalities["m"].X * 2

    assert _rule("QUALITY", _DM(m=_counts()), scale_in_place) == ["changed X of 'm'"]

    def zeroed(dm):
        out = _counts()
        out.X = out.X * 0
        return out

    problems = _rule("QUALITY", _DM(m=_counts()), _store("m_qc", zeroed))
    assert "an X that no input had" in problems[0]


def test_filter_shrinks_and_reports_counts_before_and_after():
    def drop_one(dm):
        dm.modalities["m_f"] = dm.modalities["m"][:3].copy()

    assert _rule("FILTER", _DM(m=_counts()), drop_one, "Kept 3 of 4 cells") == []
    problems = _rule("FILTER", _DM(m=_counts()), drop_one, "Filtered the cells")
    assert "does not report the counts" in problems[0] and "4, 3" in problems[0]

    def grow(dm):
        dm.modalities["m_f"] = _counts(n_obs=5)

    problems = _rule("FILTER", _DM(m=_counts()), grow, "4 -> 5")
    assert "not a subset of any input" in problems[0]
    assert (
        "stored no filtered modality"
        in _rule("FILTER", _DM(m=_counts()), lambda d: None)[0]
    )

    def keep_all(dm):
        dm.modalities["m_f"] = dm.modalities["m"].copy()

    assert _rule("FILTER", _DM(m=_counts()), keep_all, "all 3 genes kept") == []
    problems = _rule("FILTER", _DM(m=_counts()), keep_all, "nothing removed")
    assert "4 or 3 missing" in problems[0]


def test_filter_keeps_the_x_values_of_what_it_keeps():
    def drop_and_scale(dm):
        out = dm.modalities["m"][:3].copy()
        out.X = out.X / out.X.sum(axis=1, keepdims=True)
        dm.modalities["m_f"] = out

    problems = _rule("FILTER", _DM(m=_counts()), drop_and_scale, "Kept 3 of 4")
    assert problems == [
        "'m_f' changed the X values of the rows and columns it kept from 'm'"
    ]

    def drop_in_place(dm):
        dm.modalities["m"] = dm.modalities["m"][:, [2, 0]].copy()

    assert _rule("FILTER", _DM(m=_counts()), drop_in_place, "3 -> 2 genes") == []

    def scale_input_then_drop(dm):
        dm.modalities["m"].X *= 2  # same buffer the snapshot read
        dm.modalities["m_f"] = dm.modalities["m"][:3].copy()

    problems = _rule("FILTER", _DM(m=_counts()), scale_input_then_drop, "Kept 3 of 4")
    assert problems == [
        "'m_f' changed the X values of the rows and columns it kept from 'm'"
    ]

    def drop_all(dm):
        dm.modalities["m_f"] = dm.modalities["m"][:0].copy()

    problems = _rule("FILTER", _DM(m=_counts()), drop_all, "Kept 0 of 4")
    assert problems == ["'m_f' kept no rows or no columns of 'm'"]


def test_preprocess_keeps_the_counts_by_value():
    def normalize(keep):
        def make(dm):
            source = dm.modalities["m"]
            out = source.copy()
            out.X = out.X / out.X.sum(axis=1, keepdims=True)
            if keep == "layer":
                out.layers["counts"] = source.X.copy()
            elif keep == "raw":
                out.raw = source
            elif keep == "wrong":
                out.layers["counts"] = source.X + 1
            return out

        return make

    for keep in ("layer", "raw"):
        assert (
            _rule("PREPROCESS", _DM(m=_counts()), _store("m_n", normalize(keep))) == []
        )
    problems = _rule("PREPROCESS", _DM(m=_counts()), _store("m_n", normalize(None)))
    assert "keeps no counts" in problems[0]
    problems = _rule("PREPROCESS", _DM(m=_counts()), _store("m_n", normalize("wrong")))
    assert "does not equal the counts of 'm'" in problems[0]
    assert (
        "wrote no new modality"
        in _rule("PREPROCESS", _DM(m=_counts()), lambda d: None)[0]
    )

    def in_place(dm):
        dm.modalities["m"].obs["x"] = 1
        dm.modalities["m_n"] = normalize("layer")(dm)

    assert "changed input 'm'" in _rule("PREPROCESS", _DM(m=_counts()), in_place)[0]


def test_preprocess_needs_counts_only_when_the_input_had_counts():
    def intensities():
        adata = _counts()
        adata.X = adata.X + 0.25
        return adata

    def log_copy(dm):
        out = dm.modalities["m"].copy()
        out.X = np.log1p(out.X)
        return out

    assert _rule("PREPROCESS", _DM(m=intensities()), _store("m_log", log_copy)) == []

    held = intensities()
    held.layers["counts"] = _counts().X
    problems = _rule("PREPROCESS", _DM(m=held), _store("m_log", lambda dm: _counts()))
    assert "keeps no counts" in problems[0]


def test_preprocess_with_a_new_feature_axis_keeps_the_rows():
    def aggregate(dm):
        source = dm.modalities["m"]
        return ad.AnnData(
            X=np.asarray(source.X[:, :2]),
            obs=source.obs.copy(),
            var=pd.DataFrame(index=["protein_a", "protein_b"]),
        )

    plain = _rule("PREPROCESS", _DM(m=_counts()), _store("m_p", aggregate))
    assert "keeps no counts" in plain[0]
    declared = _rule(
        "PREPROCESS",
        _DM(m=_counts()),
        _store("m_p", aggregate),
        new_feature_axis="peptides to proteins",
    )
    assert declared == []

    def drop_rows(dm):
        return aggregate(dm)[:2].copy()

    problems = _rule(
        "PREPROCESS", _DM(m=_counts()), _store("m_p", drop_rows), new_feature_axis="x"
    )
    assert "does not keep the rows" in problems[0]


def test_analyze_writes_declared_keys_only():
    def cluster(dm):
        dm.modalities["m"].obs["leiden"] = pd.Categorical(["0", "0", "1", "1"])
        dm.modalities["m"].uns["leiden"] = {"params": {"resolution": 1.0}}

    assert (
        _rule("ANALYZE", _DM(m=_counts()), cluster, writes=("obs:leiden", "uns:lei*"))
        == []
    )
    problems = _rule("ANALYZE", _DM(m=_counts()), cluster, writes=("obs:leiden",))
    assert problems == [
        "wrote undeclared key(s) in 'm': uns:leiden (declare them in writes)"
    ]
    problems = _rule(
        "ANALYZE", _DM(m=_counts()), lambda d: None, writes=("obs:leiden",)
    )
    assert problems == ["did not write declared key 'obs:leiden'"]

    def overwrite_input(dm):
        dm.modalities["m"].obs["sample"] = "b"

    dm = _DM(m=_counts())
    dm.modalities["m"].obs["sample"] = "a"
    assert _rule("ANALYZE", dm, overwrite_input) == [
        "changed input key 'obs:sample' of 'm'"
    ]


def test_annotate_adds_columns_only():
    def label(dm):
        dm.modalities["m"].obs["cell_type"] = "T cell"

    assert _rule("ANNOTATE", _DM(m=_counts()), label) == []

    def embed(dm):
        dm.modalities["m"].obsm["X_types"] = np.zeros((4, 2))

    problems = _rule("ANNOTATE", _DM(m=_counts()), embed)
    assert problems == ["added more than columns to 'm': obsm:X_types"]


def test_annotate_adds_uns_keys_only_when_declared():
    def label_with_colors(dm):
        dm.modalities["m"].obs["cell_type"] = "T cell"
        dm.modalities["m"].uns["cell_type_colors"] = ["#000000"]

    problems = _rule("ANNOTATE", _DM(m=_counts()), label_with_colors)
    assert problems == [
        "added undeclared uns key(s) to 'm': uns:cell_type_colors "
        "(declare them in writes)"
    ]
    declared = ("uns:cell_type_colors",)
    assert _rule("ANNOTATE", _DM(m=_counts()), label_with_colors, writes=declared) == []


def test_annotate_into_a_new_modality_declares_the_uns_values_it_writes():
    def with_colors():
        adata = _counts()
        adata.uns["colors"] = ["#000000"]
        return adata

    def annotated_copy(colors):
        def make(dm):
            out = dm.modalities["m"].copy()
            out.obs["cell_type"] = "T cell"
            out.uns["colors"] = colors
            return out

        return _store("m_annotated", make)

    copied = annotated_copy(["#000000"])
    assert _rule("ANNOTATE", _DM(m=with_colors()), copied) == []
    rewritten = annotated_copy(["#ffffff"])
    assert _rule("ANNOTATE", _DM(m=with_colors()), rewritten) == [
        "added undeclared uns key(s) to 'm_annotated': uns:colors "
        "(declare them in writes)"
    ]


def test_utility_changes_no_data():
    assert _rule("UTILITY", _DM(m=_counts()), lambda d: None) == []
    assert _rule("UTILITY", _DM(m=_counts()), _store("x", lambda d: _counts())) == [
        "added modality 'x'"
    ]

    def touch(dm):
        dm.modalities["m"].uns["seen"] = True

    assert _rule("UTILITY", _DM(m=_counts()), touch) == [
        "changed modality 'm': uns:seen"
    ]


def test_bookkeeping_keys_are_not_data():
    def lineage(dm):
        dm.modalities["m"].uns["lineage"] = {"step": "x"}

    assert _rule("UTILITY", _DM(m=_counts()), lineage) == []


def _step(template="total = adata.X.sum()", imports=("import numpy as np",)):
    return AnalysisStep(
        operation="numpy.sum",
        tool_name="t",
        description="d",
        library="numpy",
        code_template=template,
        imports=list(imports),
        parameters={"n": 3},
        parameter_schema={},
    )


def test_provenance_step_renders_to_code_that_parses():
    duty = {"provenance": True}
    assert _provenance_problems(duty, [("t", _step())]) == []
    assert _provenance_problems({"provenance": False}, []) == []
    assert _provenance_problems(duty, []) == ["logged no provenance step"]
    assert _provenance_problems(duty, [("t", None)]) == ["step 't' has ir=None"]
    assert "ir of type dict" in _provenance_problems(duty, [("t", {})])[0]
    assert "does not parse" in _provenance_problems(duty, [("t", _step("x = (1"))])[0]
    assert "import does not parse" in (
        _provenance_problems(duty, [("t", _step(imports=["import"]))])[0]
    )
    assert "# TODO" in _provenance_problems(duty, [("t", _step("x = 1  # TODO"))])[0]
    leftover = _step("x = {{ '{{' }} n }}")
    assert "template markers" in _provenance_problems(duty, [("t", leftover)])[0]


@pytest.mark.parametrize(
    "text, number, found",
    [
        ("kept 1,234 cells", 1234, True),
        ("kept 1234 cells", 1234, True),
        ("kept 12345 cells", 1234, False),
        ("ratio 0.5", 5, False),
        ("from 4 to 3", 3, True),
    ],
)
def test_counts_are_found_as_whole_numbers(text, number, found):
    assert _mentions(text, number) is found
