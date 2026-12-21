"""Pharmacogenomics tools report only computed or retrieved evidence."""

import builtins
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lobster.agents.drug_discovery.pharmacogenomics_tools import (
    _create_ir_embedding,
    _create_ir_mutation_prediction,
    _parse_mutation,
    create_pharmacogenomics_tools,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract import parse_tool_error
from lobster.core.tool_contract.apply import has_tool_contract


@pytest.fixture
def manager():
    return MagicMock()


@pytest.fixture
def chembl():
    service = MagicMock()
    service.get_bioactivity.return_value = (
        None,
        {
            "activities": [
                {
                    "target_organism": "Homo sapiens",
                    "target_pref_name": "BRAF",
                    "standard_type": "IC50",
                    "standard_value": 10,
                    "standard_units": "nM",
                }
            ],
            "activity_type_counts": {"IC50": 1},
        },
        _create_ir_embedding(5, "esm2"),
    )
    return service


@pytest.fixture
def tools(manager, chembl):
    return {
        t.name: t for t in create_pharmacogenomics_tools(manager, MagicMock(), chembl)
    }


@pytest.fixture
def plm_double(monkeypatch):
    """A scoring/embedding double; not evidence for checkpoint length limits."""
    torch = ModuleType("torch")
    torch.no_grad = nullcontext
    transformers = ModuleType("transformers")
    transformers.pipeline = MagicMock(
        return_value=MagicMock(
            return_value=[
                {"token_str": "M", "score": 0.6},  # nosec B105 # test value, not a credential
                {"token_str": "A", "score": 0.2},  # nosec B105 # test value, not a credential
            ]
        )
    )
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=MagicMock(return_value=MagicMock(return_value={}))
    )
    hidden_states = MagicMock()
    hidden_states.__getitem__.return_value.mean.return_value = np.arange(4, dtype=float)
    transformers.AutoModel = SimpleNamespace(
        from_pretrained=MagicMock(
            return_value=MagicMock(
                return_value=SimpleNamespace(last_hidden_state=hidden_states)
            )
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return transformers


@pytest.mark.parametrize(
    "name",
    [
        "get_variant_drug_interactions",
        "expression_drug_sensitivity",
        "score_variant_impact",
    ],
)
def test_unsupported_claims_are_not_bound(tools, name):
    assert name not in tools


def test_mutation_list_summary_has_no_population_or_frequency_claim(tools, manager):
    assert "mutation_frequency_analysis" not in tools
    summary = tools["summarize_mutation_list"]
    assert set(summary.args) == {"mutations"}
    assert summary.metadata == {"categories": ["UTILITY"], "provenance": False}
    assert summary.tags == ["UTILITY"]
    reply = summary.invoke({"mutations": "V600E,G12D,G12V"})
    assert "caller-supplied" in reply
    assert "3 input entries" in reply
    assert "2 unique positions" in reply
    assert "G(2)" in reply and "V(1)" in reply
    assert "population" not in reply.lower()
    assert "frequency" not in reply.lower()
    manager.log_tool_usage.assert_not_called()
    manager.store_modality.assert_not_called()


@pytest.mark.parametrize(
    "name,args",
    [
        ("predict_mutation_effect", {"sequence": "MKTAY", "mutations": "M1A"}),
        ("extract_protein_embedding", {"sequence": "MKTAY"}),
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": "M1A"}),
        ("get_pharmacogenomic_evidence", {"chembl_id": "CHEMBL25"}),
    ],
)
def test_every_activity_description_is_a_sentence(
    tools, manager, plm_double, name, args
):
    reply = tools[name].invoke(args)
    assert parse_tool_error(reply) is None, reply
    call = manager.log_tool_usage.call_args
    description = call.kwargs.get(
        "description", call.args[2] if len(call.args) > 2 else None
    )
    assert isinstance(description, str), description
    assert " " in description and description.endswith(".")
    assert call.kwargs["ir"] is not None
    assert call.kwargs["agent"] == "drug_discovery_expert"


def test_real_activity_keeps_a_sentence_and_ir(tmp_path):
    manager = DataManagerV2(workspace_path=tmp_path)
    tools = {
        t.name: t
        for t in create_pharmacogenomics_tools(manager, MagicMock(), MagicMock())
    }
    reply = tools["compare_variant_sequences"].invoke(
        {"wt_sequence": "MKTAY", "mutations": "M1A"}
    )
    assert "MW diff: -60.1 Da" in reply
    activity = manager.provenance.activities[-1]
    assert isinstance(activity["description"], str)
    assert activity["description"].endswith(".")
    assert activity["parameters"]["mutations"] == ["M1A"]


def test_all_returned_tools_have_the_error_contract(tools):
    assert all(has_tool_contract(t) for t in tools.values())


@pytest.mark.parametrize(
    "name,args",
    [
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": ""}),
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": "M0A"}),
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": "M6A"}),
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": "K1A"}),
        ("compare_variant_sequences", {"wt_sequence": "MKTAY", "mutations": "bad"}),
        ("summarize_mutation_list", {"mutations": ""}),
        ("summarize_mutation_list", {"mutations": "bad"}),
        ("summarize_mutation_list", {"mutations": "M0A"}),
        ("summarize_mutation_list", {"mutations": 3}),
    ],
)
def test_invalid_input_is_a_refusal_without_logging(tools, manager, name, args):
    reply = tools[name].invoke(args)
    error = parse_tool_error(reply)
    assert error is not None, reply
    assert error.refused, reply
    assert error.next_step
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize(
    "name", ["predict_mutation_effect", "extract_protein_embedding"]
)
@pytest.mark.parametrize("missing", ["transformers", "torch"])
def test_optional_dependency_refusal_names_missing_module(
    tools, manager, monkeypatch, plm_double, name, missing
):
    original_import = builtins.__import__

    def guarded_import(module, *args, **kwargs):
        if module == missing:
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    args = {"sequence": "MKTAY"}
    if name == "predict_mutation_effect":
        args["mutations"] = "M1A"
    reply = tools[name].invoke(args)
    error = parse_tool_error(reply)
    assert error is not None and error.refused, reply
    assert missing in error.why
    assert "pip install 'lobster-drug-discovery[plm]'" in error.next_step
    manager.log_tool_usage.assert_not_called()


def test_unexpected_service_error_is_a_failure(tools, chembl, manager):
    chembl.get_bioactivity.side_effect = RuntimeError("upstream request failed")
    reply = tools["get_pharmacogenomic_evidence"].invoke({"chembl_id": "CHEMBL25"})
    error = parse_tool_error(reply)
    assert error is not None and error.kind == "failed", reply
    assert "RuntimeError" in error.why
    manager.log_tool_usage.assert_not_called()


def test_service_error_payload_cannot_be_a_success(tools, chembl, manager):
    chembl.get_bioactivity.return_value = (None, {"error": "invalid molecule"}, None)
    reply = tools["get_pharmacogenomic_evidence"].invoke({"chembl_id": "invalid"})
    assert parse_tool_error(reply) is not None, reply
    manager.log_tool_usage.assert_not_called()


def test_module_helpers_remain_importable():
    assert _parse_mutation("M1A") == ("M", 1, "A")
    assert _create_ir_embedding(5, "esm2").tool_name == "extract_protein_embedding"
    assert _create_ir_mutation_prediction(5, ["M1A"], "esm2").tool_name == (
        "predict_mutation_effect"
    )
