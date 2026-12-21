"""Executed biomedical evidence tools, including recorded HTTP failure variants."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from lobster.agents.drug_discovery.evidence_tools import create_evidence_tools
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.drug_discovery.biomedical_evidence_service import (
    BiomedicalEvidenceService,
)
from lobster.testing.contract_kit import (
    RecordedResponse,
    RecordedResponseCase,
    ToolContractTestMixin,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "recorded"


def _body(name):
    return json.loads((FIXTURES / name).read_text())


def _no_setup(dm, monkeypatch):
    pass


def _assert_ir(dm, tool_name):
    activity = dm.provenance.activities[-1]
    assert activity["type"] == tool_name
    assert isinstance(activity["description"], str)
    ir = AnalysisStep.from_dict(activity["ir"])
    assert ir.tool_name == tool_name
    assert ir.operation.endswith(tool_name)
    ast.parse(ir.render())
    return ir


def _check_resolver(reply, dm):
    result = json.loads(reply)
    assert result["ensembl_id"] == "ENSG00000157764"
    assert result["ambiguous"] is False
    assert result["candidates"][0]["symbol"] == "BRAF"
    assert not dm.list_modalities()
    _assert_ir(dm, "resolve_biomedical_identifier")


def _check_partial_resolver(reply, dm):
    result = json.loads(reply)
    assert result["ensembl_id"] is None
    assert result["ambiguous"] is True
    assert result["has_more"] is True
    assert result["candidates"][0]["ensembl_id"] == "ENSG00000157764"
    _assert_ir(dm, "resolve_biomedical_identifier")


def _check_curation(reply, dm):
    result = json.loads(reply)
    table = dm.get_modality(result["stored_as"]).obs
    first = table.loc[table["molecule_chembl_id"] == "CHEMBL68920"].iloc[0]
    assert first["target_chembl_id"] == "CHEMBL203"
    assert first["median_nM"] == 41.0
    assert first["iqr_nM"] == 0.0
    assert first["n"] == 1
    assert result["n_records"] == 8
    assert result["total_count"] == 18381
    assert result["has_more"] is True
    assert "page only" in result["coverage"]
    _assert_ir(dm, "curate_target_bioactivity")


def _check_registry(reply, dm):
    result = json.loads(reply)
    table = dm.get_modality(result["stored_as"]).obs
    assert list(table.index) == ["NCT02303951", "NCT02145910"]
    assert table.loc["NCT02303951", "status"] == "TERMINATED"
    assert json.loads(table.loc["NCT02303951", "phases"]) == ["PHASE2"]
    assert "Malignant Melanoma" in json.loads(table.iloc[0]["conditions"])
    assert any(
        item["name"] == "Vemurafenib"
        for item in json.loads(table.iloc[0]["interventions"])
    )
    assert result["total_count"] == 92
    assert result["n_studies"] == 2
    assert result["next_page_token"]
    _assert_ir(dm, "search_trial_registry")


def evidence_recorded_cases():
    """Recipes reusable by the owning agent's merged contract class."""
    return [
        RecordedResponseCase(
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF"},
            _no_setup,
            _check_resolver,
            [
                RecordedResponse(
                    r"opentargets.org/api/v4/graphql",
                    FIXTURES / "evidence_opentargets_search_braf_complete.json",
                )
            ],
        ),
        RecordedResponseCase(
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF", "limit": 5},
            _no_setup,
            _check_partial_resolver,
            [
                RecordedResponse(
                    r"opentargets.org/api/v4/graphql",
                    FIXTURES / "evidence_opentargets_search_braf.json",
                )
            ],
            label="resolver_incomplete_search",
        ),
        RecordedResponseCase(
            "curate_target_bioactivity",
            {"target_chembl_id": "CHEMBL203", "limit": 8},
            _no_setup,
            _check_curation,
            [
                RecordedResponse(
                    r"chembl/api/data/activity",
                    FIXTURES / "evidence_chembl203_binding_ic50_nm.json",
                )
            ],
            writes=("X", "raw", "obs:*"),
        ),
        RecordedResponseCase(
            "search_trial_registry",
            {"condition": "melanoma", "intervention": "vemurafenib", "limit": 2},
            _no_setup,
            _check_registry,
            [
                RecordedResponse(
                    r"clinicaltrials.gov/api/v2/studies",
                    FIXTURES / "evidence_ctgov_melanoma_vemurafenib.json",
                )
            ],
        ),
    ]


def _evidence_factory(data_manager, agent_name="drug_discovery_expert", **kwargs):
    tools = create_evidence_tools(data_manager, BiomedicalEvidenceService(), agent_name)
    return SimpleNamespace(
        nodes={"tools": SimpleNamespace(tools_by_name={t.name: t for t in tools})}
    )


class _EvidenceContract(ToolContractTestMixin):
    """Exercise the new tools before their owner binds them."""

    __test__ = False
    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "_evidence_factory"
    expected_tools = {
        "resolve_biomedical_identifier",
        "curate_target_bioactivity",
        "search_trial_registry",
    }

    def _figure_factory(self):
        return _evidence_factory, __name__

    def _children(self):
        return []

    def _agent_name(self):
        return "drug_discovery_expert"

    def _delegation_tools(self, dm):
        return []

    def recorded_response_cases(self):
        return evidence_recorded_cases()


def test_recorded_network_contract(tmp_path):
    contract = _EvidenceContract()
    contract.test_tool_inventory(tmp_path)
    contract.test_tool_contract_coverage(tmp_path, lambda *args: None)
    contract.test_recorded_response_cases(tmp_path)


def _tools(manager=None):
    return {
        t.name: t
        for t in create_evidence_tools(
            manager or MagicMock(), BiomedicalEvidenceService()
        )
    }


def _http(monkeypatch, body):
    requests = []

    def handle(transport, request):
        requests.append(request)
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return requests


def test_resolver_never_selects_first_ambiguous_hit(monkeypatch):
    body = {
        "data": {
            "search": {
                "total": 2,
                "hits": [
                    {"id": "ENSG00000157764", "name": "BRAF", "entity": "target"},
                    {"id": "ENSG00000224775", "name": "BRAF", "entity": "target"},
                ],
            }
        }
    }
    requests = _http(monkeypatch, body)
    result = json.loads(
        _tools()["resolve_biomedical_identifier"].invoke({"gene_symbol": "BRAF"})
    )
    assert result["ensembl_id"] is None
    assert result["ambiguous"] is True
    assert len(result["candidates"]) == 2
    request = json.loads(requests[0].content)
    assert request["variables"] == {"query": "BRAF", "size": 20}
    assert 'entityNames: ["target"]' in request["query"]


@pytest.mark.parametrize(
    "symbol,expected_id", [("BRAF", "ENSG00000157764"), ("BRAF-like", None)]
)
def test_resolver_uses_unique_exact_match_not_hit_order(
    monkeypatch, symbol, expected_id
):
    body = {
        "data": {
            "search": {
                "total": 2,
                "hits": [
                    {"id": "ENSG00000224775", "name": "BRAFP1", "entity": "target"},
                    {"id": "ENSG00000157764", "name": "BRAF", "entity": "target"},
                ],
            }
        }
    }
    _http(monkeypatch, body)
    result = json.loads(
        _tools()["resolve_biomedical_identifier"].invoke({"gene_symbol": symbol})
    )
    assert result["ensembl_id"] == expected_id
    assert result["ambiguous"] is (expected_id is None)


def test_curation_groups_and_reports_filtered_page(monkeypatch, tmp_path):
    body = _body("evidence_chembl203_binding_ic50_nm.json")
    template = body["activities"][0]
    body["activities"] = [
        dict(template, standard_value=str(value)) for value in [1, 3, 5, 7]
    ]
    body["activities"].append(
        dict(template, molecule_chembl_id="CHEMBL69960", standard_value="100")
    )
    body["activities"].append(dict(template, standard_value=None))
    body["page_meta"] = {"total_count": 12, "next": "next"}
    requests = _http(monkeypatch, body)
    dm = DataManagerV2(workspace_path=tmp_path)
    result = json.loads(
        _tools(dm)["curate_target_bioactivity"].invoke(
            {"target_chembl_id": "CHEMBL203", "limit": 6, "offset": 2}
        )
    )
    table = dm.get_modality(result["stored_as"]).obs
    row = table.loc[table["molecule_chembl_id"] == "CHEMBL68920"].iloc[0]
    assert (
        row["median_nM"],
        row["q25_nM"],
        row["q75_nM"],
        row["iqr_nM"],
        row["n"],
    ) == (4, 2.5, 5.5, 3, 4)
    assert len(table) == 2
    assert result["n_excluded"] == 1
    params = dict(requests[0].url.params)
    assert params == {
        "target_chembl_id": "CHEMBL203",
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_relation": "=",
        "assay_type": "B",
        "format": "json",
        "limit": "6",
        "offset": "2",
    }
    ir = _assert_ir(dm, "curate_target_bioactivity")
    replay = {}
    exec("\n".join(ir.imports) + "\n" + ir.render(), replay)  # nosec B102 # runs code the test generated itself
    assert replay["result"].obs.equals(table)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", True, None])
def test_unusable_measurement_values_are_not_summarized(monkeypatch, value):
    body = _body("evidence_chembl203_binding_ic50_nm.json")
    body["activities"] = [dict(body["activities"][0], standard_value=value)]
    _http(monkeypatch, body)
    manager = MagicMock()
    reply = _tools(manager)["curate_target_bioactivity"].invoke(
        {"target_chembl_id": "CHEMBL203"}
    )
    assert reply.startswith("Tool error (refused):")
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()


def test_registry_exposes_query_and_paging_without_overwrite(monkeypatch, tmp_path):
    body = _body("evidence_ctgov_melanoma_vemurafenib.json")
    requests = _http(monkeypatch, body)
    dm = DataManagerV2(workspace_path=tmp_path)
    tools = _tools(dm)
    args = {
        "condition": "melanoma",
        "intervention": "vemurafenib",
        "limit": 2,
        "page_token": "opaque-token",  # nosec B105 # test value, not a credential
    }
    first = json.loads(tools["search_trial_registry"].invoke(args))
    second = json.loads(tools["search_trial_registry"].invoke(args))
    assert first["stored_as"] != second["stored_as"]
    assert len(dm.list_modalities()) == 2
    assert dict(requests[0].url.params) == {
        "query.cond": "melanoma",
        "query.intr": "vemurafenib",
        "countTotal": "true",
        "pageSize": "2",
        "pageToken": "opaque-token",
        "format": "json",
    }
    ir = _assert_ir(dm, "search_trial_registry")
    replay = {}
    exec("\n".join(ir.imports) + "\n" + ir.render(), replay)  # nosec B102 # runs code the test generated itself
    assert replay["result"].obs.equals(dm.get_modality(first["stored_as"]).obs)


def test_registry_keeps_missing_optional_fields_explicit(monkeypatch, tmp_path):
    body = _body("evidence_ctgov_melanoma_vemurafenib.json")
    protocol = body["studies"][0]["protocolSection"]
    for name in ("designModule", "conditionsModule", "armsInterventionsModule"):
        protocol.pop(name)
    _http(monkeypatch, body)
    dm = DataManagerV2(workspace_path=tmp_path)
    result = json.loads(
        _tools(dm)["search_trial_registry"].invoke({"intervention": "vemurafenib"})
    )
    row = dm.get_modality(result["stored_as"]).obs.iloc[0]
    assert json.loads(row["phases"]) == []
    assert json.loads(row["conditions"]) == []
    assert json.loads(row["interventions"]) == []


@pytest.mark.parametrize(
    "name,args",
    [
        ("resolve_biomedical_identifier", {"gene_symbol": ""}),
        ("resolve_biomedical_identifier", {"gene_symbol": "BRAF", "limit": 0}),
        ("curate_target_bioactivity", {"target_chembl_id": "BRAF"}),
        ("curate_target_bioactivity", {"target_chembl_id": "CHEMBL203", "offset": -1}),
        ("search_trial_registry", {}),
        ("search_trial_registry", {"condition": "melanoma", "limit": 1001}),
    ],
)
def test_input_refusals_have_no_effects(name, args, monkeypatch):
    requests = _http(monkeypatch, {})
    manager = MagicMock()
    reply = _tools(manager)[name].invoke(args)
    assert reply.startswith("Tool error (refused):")
    assert not requests
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize(
    "name,args,body",
    [
        (
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF"},
            {"errors": [{"message": "Bad query"}]},
        ),
        (
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF"},
            {"data": {"search": {"hits": []}}},
        ),
        (
            "curate_target_bioactivity",
            {"target_chembl_id": "CHEMBL203"},
            {"activities": []},
        ),
        (
            "search_trial_registry",
            {"condition": "melanoma"},
            {"studies": [{}], "totalCount": 1},
        ),
    ],
)
def test_malformed_payloads_have_no_effects(name, args, body, monkeypatch):
    _http(monkeypatch, body)
    manager = MagicMock()
    reply = _tools(manager)[name].invoke(args)
    assert reply.startswith("Tool error (failed):")
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()


def test_curation_rejects_filter_mismatch(monkeypatch):
    body = _body("evidence_chembl203_binding_ic50_nm.json")
    body["activities"][0]["standard_units"] = "ug.mL-1"
    _http(monkeypatch, body)
    manager = MagicMock()
    reply = _tools(manager)["curate_target_bioactivity"].invoke(
        {"target_chembl_id": "CHEMBL203"}
    )
    assert reply.startswith("Tool error (failed):")
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize(
    "name,args,body",
    [
        (
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF"},
            {"data": {"search": {"total": 0, "hits": []}}},
        ),
        (
            "curate_target_bioactivity",
            {"target_chembl_id": "CHEMBL203"},
            {"activities": [], "page_meta": {"total_count": 0, "next": None}},
        ),
        (
            "search_trial_registry",
            {"condition": "melanoma"},
            {"studies": [], "totalCount": 0},
        ),
    ],
)
def test_empty_results_refuse_without_logging(name, args, body, monkeypatch):
    _http(monkeypatch, body)
    manager = MagicMock()
    reply = _tools(manager)[name].invoke(args)
    assert reply.startswith("Tool error (refused):")
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()
