"""DE preparation and validation use the complete formula, including covariates."""

import numpy as np
import pytest
from formulaic import model_matrix

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

from .test_bulk_de_pydeseq2 import DE, _bulk, _dm

FORMULA = "~batch + condition"
CONTRAST = ["condition", "treat", "ctrl"]


def _context(tmp_path, monkeypatch, *, confounded):
    adata = _bulk()
    adata.obs["batch"] = (
        adata.obs["condition"].astype(str) if confounded else ["a", "b"] * 6
    )
    return _dm(tmp_path, monkeypatch, adata)


@pytest.mark.parametrize("tool_name", ["prepare_de_design", "run_de_with_formula"])
def test_confounded_design_refused_before_writes(tmp_path, monkeypatch, tool_name):
    dm = _context(tmp_path, monkeypatch, confounded=True)
    source = dm.get_modality("bulk").copy()
    tools = factory_tools(de_analysis_expert, DE, dm)
    args = {"formula": FORMULA, "contrast": CONTRAST}
    if tool_name == "prepare_de_design":
        args["modality_name"] = "bulk"
    else:
        args.update(pseudobulk_modality="bulk", save_results=False)

    reply = tools[tool_name].invoke(args)

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "rank deficient" in refusal.why.lower(), reply
    assert "formula_design" not in dm.get_modality("bulk").uns
    assert "de_formula_design" not in dm.get_modality("bulk").uns
    assert "de_current_results_key" not in dm.get_modality("bulk").uns
    np.testing.assert_array_equal(dm.get_modality("bulk").X, source.X)
    assert not [a for a in dm.provenance.activities if a["type"] == tool_name]


def test_validation_reports_confounded_formula(tmp_path, monkeypatch):
    dm = _context(tmp_path, monkeypatch, confounded=True)
    tools = factory_tools(de_analysis_expert, DE, dm)

    reply = tools["validate_experimental_design"].invoke(
        {"modality_name": "bulk", "formula": FORMULA}
    )

    assert "**Overall Status**: FAILED" in reply, reply
    assert "rank deficient" in reply.lower(), reply


def test_prepared_matrix_matches_complete_formula(tmp_path, monkeypatch):
    dm = _context(tmp_path, monkeypatch, confounded=False)
    tools = factory_tools(de_analysis_expert, DE, dm)

    reply = tools["prepare_de_design"].invoke(
        {"modality_name": "bulk", "formula": FORMULA, "contrast": CONTRAST}
    )

    assert parse_tool_error(reply) is None, reply
    adata = dm.get_modality("bulk")
    stored = adata.uns["formula_design"]["design_matrix_info"]
    expected = model_matrix(FORMULA, adata.obs)
    np.testing.assert_array_equal(stored["design_matrix"], np.asarray(expected))
    assert stored["n_coefficients"] == 3
    assert stored["rank"] == 3


def test_readiness_rejects_confounded_factors(tmp_path, monkeypatch):
    dm = _context(tmp_path, monkeypatch, confounded=True)
    tools = factory_tools(
        transcriptomics_expert,
        "lobster.agents.transcriptomics.transcriptomics_expert",
        dm,
    )

    reply = tools["prepare_bulk_for_de"].invoke(
        {"modality_name": "bulk", "group_key": "condition", "design_factors": ["batch"]}
    )

    assert "**NOT READY**" in reply, reply
    assert "rank deficient" in reply.lower(), reply
