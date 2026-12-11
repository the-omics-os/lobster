"""A formula DE result reports its LFC shrinkage the way the stored stats say (T-40)."""

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.testing.provenance_replay import factory_tools

from .test_bulk_de_pydeseq2 import DE, _bulk, _dm


def test_formula_results_labelled_shrunk(tmp_path, monkeypatch):
    dm = _dm(tmp_path, monkeypatch, _bulk())
    tools = factory_tools(de_analysis_expert, DE, dm)

    formula_reply = tools["run_de_with_formula"].invoke(
        {
            "pseudobulk_modality": "bulk",
            "formula": "~condition",
            "contrast": ["condition", "treat", "ctrl"],
            "save_results": False,
        }
    )
    key = dm.get_modality("bulk").uns["de_current_results_key"]
    stats = dm.get_modality("bulk").uns[key]["analysis_stats"]
    assert stats["lfc_shrinkage_applied"] is True

    export_reply = tools["extract_and_export_de_results"].invoke(
        {
            "modality_name": "bulk",
            "de_results_key": key,
            "shrink_lfc": True,
            "output_path": str(dm.workspace_path / "de.csv"),
        }
    )

    assert "LFC shrinkage: applied" in formula_reply, formula_reply
    assert "**LFC Shrinkage:** Applied" in export_reply, export_reply
