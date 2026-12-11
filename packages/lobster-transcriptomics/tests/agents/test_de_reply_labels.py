"""A bulk modality with a formula design is not labelled pseudobulk (T-39).

prepare_de_design stores uns['formula_design'] on bulk samples too, so that key
does not mark a modality as pseudobulk. The marks of a pseudobulk modality are
uns['pseudobulk_params'] (written by the pseudobulk aggregation) and, for the
tests that build one by hand, uns['is_pseudobulk'] or uns['pseudobulk_design'].
"""

import pytest

from .test_bulk_de_pydeseq2 import _bulk, _dm, _simple_de


def _with_formula_design(adata):
    adata.uns["formula_design"] = {
        "formula": "~condition",
        "contrast": ["condition", "treat", "ctrl"],
    }
    return adata


def test_bulk_with_formula_design_not_called_pseudobulk(tmp_path, monkeypatch):
    dm = _dm(tmp_path, monkeypatch, _with_formula_design(_bulk()))

    reply = _simple_de(dm, "run_bulk_de_direct")

    assert "(pseudobulk" not in reply, reply
    assert "pseudobulk detected" not in reply, reply


@pytest.mark.parametrize("mark", ["pseudobulk_params", "is_pseudobulk"])
def test_pseudobulk_marks_are_called_pseudobulk(tmp_path, monkeypatch, mark):
    adata = _bulk()
    adata.uns[mark] = {} if mark == "pseudobulk_params" else True
    dm = _dm(tmp_path, monkeypatch, adata)

    reply = _simple_de(dm, "run_bulk_de_direct")

    assert "pseudobulk detected" in reply, reply
