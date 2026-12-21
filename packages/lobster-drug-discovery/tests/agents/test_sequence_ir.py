"""Sequence outcomes and compound evidence keep exact provenance and qualifiers."""

import json
from unittest.mock import MagicMock

import pytest

from lobster.agents.drug_discovery.pharmacogenomics_tools import (
    create_pharmacogenomics_tools,
)
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract import parse_tool_error


def _tools(manager, chembl):
    return {
        t.name: t for t in create_pharmacogenomics_tools(manager, MagicMock(), chembl)
    }


@pytest.mark.parametrize(
    "sequence,mutations,mutant,wt_comp,mt_comp,wt_mw,mt_mw,wt_charge,mt_charge,expected_reply",
    [
        (
            "MKTAY",
            " K2A, T3S ",
            "MASAY",
            dict(hydrophobic=2, polar=2, charged_pos=1, charged_neg=0, aromatic=1),
            dict(hydrophobic=3, polar=2, charged_pos=0, charged_neg=0, aromatic=1),
            sum((149.2, 146.2, 119.1, 89.1, 181.2)),
            sum((149.2, 89.1, 105.1, 89.1, 181.2)),
            1,
            0,
            "Variant sequence comparison (2 mutation(s)):\n"
            "  Sequence length: 5 residues\n"
            "  K2A: charged+ -> hydrophobic (MW diff: -57.1 Da)\n"
            "  T3S: polar -> polar (MW diff: -14.0 Da)\n"
            "\n  Property changes:\n"
            "    MW: 684.8 -> 613.7 Da (diff: -71.1)\n"
            "    Net charge: +1 -> +0 (diff: -1)\n"
            "    Hydrophobic: 2 -> 3\n"
            "    Polar: 2 -> 2\n"
            "    Aromatic: 1 -> 1",
        ),
        (
            "MDRX",
            " D2K, D2S, X4W ",
            "MSRW",
            dict(hydrophobic=1, polar=0, charged_pos=1, charged_neg=1, aromatic=0),
            dict(hydrophobic=2, polar=1, charged_pos=1, charged_neg=0, aromatic=1),
            sum((149.2, 133.1, 174.2, 110.0)),
            sum((149.2, 105.1, 174.2, 204.2)),
            0,
            1,
            "Variant sequence comparison (3 mutation(s)):\n"
            "  Sequence length: 4 residues\n"
            "  D2K: charged- -> charged+ (MW diff: +13.1 Da)\n"
            "  D2S: charged- -> polar (MW diff: -28.0 Da)\n"
            "  X4W: other -> hydrophobic (MW diff: +94.2 Da)\n"
            "\n  Property changes:\n"
            "    MW: 566.5 -> 632.7 Da (diff: +66.2)\n"
            "    Net charge: +0 -> +1 (diff: +1)\n"
            "    Hydrophobic: 1 -> 2\n"
            "    Polar: 0 -> 1\n"
            "    Aromatic: 0 -> 1",
        ),
    ],
    ids=["standard-residues", "unknown-residue-and-repeated-position"],
)
def test_sequence_ir_records_exact_inputs_and_current_outcome(
    tmp_path,
    sequence,
    mutations,
    mutant,
    wt_comp,
    mt_comp,
    wt_mw,
    mt_mw,
    wt_charge,
    mt_charge,
    expected_reply,
):
    manager = DataManagerV2(workspace_path=tmp_path)
    tool = _tools(manager, MagicMock())["compare_variant_sequences"]
    reply = tool.invoke({"wt_sequence": sequence, "mutations": mutations})
    assert reply == expected_reply
    assert len(manager.provenance.activities) == 1
    activity = manager.provenance.activities[-1]
    ir = AnalysisStep.from_dict(json.loads(json.dumps(activity["ir"])))
    assert ir.replayable is False
    assert ir.parameters["wt_sequence"] == sequence
    assert ir.parameters["mutations_input"] == mutations
    assert ir.parameters["wt_length"] == len(sequence)
    assert ir.parameters["mutations"] == [m.strip() for m in mutations.split(",")]
    outcome = {
        "mt_sequence": mutant,
        "wt_composition": wt_comp,
        "mt_composition": mt_comp,
        "wt_mw": wt_mw,
        "mt_mw": mt_mw,
        "wt_charge": wt_charge,
        "mt_charge": mt_charge,
    }
    assert ir.parameters["comparison_result"] == outcome
    assert ir.output_entities == ["comparison_result"]
    namespace = {}
    exec(ir.render(), namespace)  # nosec B102 # runs code the test generated itself
    assert namespace["wt_sequence"] == sequence
    assert namespace["mutations"] == mutations
    assert namespace["comparison_result"] == outcome


@pytest.mark.parametrize(
    "service_error",
    ["HTTP 429 Too Many Requests", "HTTP 503 Service Unavailable", "Request timed out"],
)
def test_evidence_service_error_is_failed_not_invalid_input(service_error):
    manager, chembl = MagicMock(), MagicMock()
    chembl.get_bioactivity.return_value = (None, {"error": service_error}, None)
    reply = _tools(manager, chembl)["get_pharmacogenomic_evidence"].invoke(
        {"chembl_id": "CHEMBL25"}
    )
    error = parse_tool_error(reply)
    assert error is not None, reply
    assert error.kind == "failed", reply
    assert error.why == service_error
    assert "identifier" not in error.next_step.lower()
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("relation", ["<", ">", "<=", ">=", "=", "~", "", None])
def test_evidence_preserves_relation_without_inventing_equality(relation):
    manager, chembl = MagicMock(), MagicMock()
    ir = object()
    chembl.get_bioactivity.return_value = (
        None,
        {
            "activities": [
                {
                    "target_organism": "Homo sapiens",
                    "target_pref_name": "DHFR",
                    "standard_type": "IC50",
                    "standard_relation": relation,
                    "standard_value": "10",
                    "standard_units": "nM",
                    "pchembl_value": None,
                }
            ],
            "activity_type_counts": {"IC50": 1},
        },
        ir,
    )
    reply = _tools(manager, chembl)["get_pharmacogenomic_evidence"].invoke(
        {"chembl_id": "CHEMBL25"}
    )
    assert parse_tool_error(reply) is None, reply
    assert f"DHFR: IC50{relation or '?'}10 nM" in reply
    manager.log_tool_usage.assert_called_once()
    assert manager.log_tool_usage.call_args.kwargs["ir"] is ir
