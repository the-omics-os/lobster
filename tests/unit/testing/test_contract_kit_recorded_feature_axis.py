"""Recorded mappings may declare changed features, never changed failure rules."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from langchain_core.tools import tool

from lobster.testing import (
    RecordedResponse,
    RecordedResponseCase,
    ToolContractTestMixin,
)
from tests.unit.testing.test_contract_kit_agents import _install, _ir, _tagged

REASON = "Map aliases to target genes and sum duplicate columns"
SOURCE = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
EXPECTED = np.array([[3, 3], [9, 6], [15, 9]])
ROWS = ["c0", "c1", "c2"]
MAPPING = {"alias_a": "gene_1", "alias_b": "gene_1", "alias_c": "gene_2"}
RESPONSE = RecordedResponse(
    r"mygene\.info/v3/query",
    json.dumps([{"query": name, "symbol": target} for name, target in MAPPING.items()]),
)


def _setup(dm, mp):
    source = ad.AnnData(
        X=SOURCE.copy(),
        obs=pd.DataFrame(index=ROWS),
        var=pd.DataFrame(index=list(MAPPING)),
    )
    source.layers["counts"] = SOURCE.copy()
    dm.store_modality("source", source)


def _assert_mapping(reply, dm):
    source, result = dm.get_modality("source"), dm.get_modality("converted")
    assert source.obs_names.tolist() == result.obs_names.tolist() == ROWS
    assert source.var_names.tolist() == list(MAPPING)
    assert result.var_names.tolist() == ["gene_1", "gene_2"]
    np.testing.assert_array_equal(source.X, SOURCE)
    np.testing.assert_array_equal(source.layers["counts"], SOURCE)
    np.testing.assert_array_equal(result.X, EXPECTED)
    np.testing.assert_array_equal(result.layers["counts"], EXPECTED)


def _contract(monkeypatch, *, mode="good", declare=True):
    def tools(dm):
        @tool
        def convert_example() -> str:
            """Map source feature identifiers through recorded MyGene responses."""
            import requests

            source = dm.get_modality("source")
            try:
                response = requests.post("https://mygene.info/v3/query", timeout=5)
                response.raise_for_status()
                mapping = {row["query"]: row["symbol"] for row in response.json()}
            except Exception:
                if mode == "bad data":
                    source.X[0, 0] += 1
                elif mode == "bad record":
                    dm.log_tool_usage("convert_example", {}, ir=_ir("convert_example"))
                elif mode == "bad file":
                    (dm.workspace_path / "unexpected.txt").write_text("unexpected")
                raise
            names = [mapping[name] for name in source.var_names]
            targets = list(dict.fromkeys(names))
            values = np.column_stack(
                [
                    source.X[:, np.array(names) == target].sum(axis=1)
                    for target in targets
                ]
            )
            output = ad.AnnData(
                X=values,
                obs=source.obs.copy(),
                var=pd.DataFrame(index=targets),
            )
            output.layers["counts"] = values.copy()
            if mode == "wrong X":
                output.X[0, 0] += 1
            elif mode == "wrong counts":
                output.layers["counts"][0, 0] += 1
            elif mode == "feature order":
                output = output[:, ::-1].copy()
            elif mode == "changed input":
                source.X *= 2
            elif mode == "dropped row":
                output = output[:2].copy()
            elif mode == "file":
                (dm.workspace_path / "unexpected.png").write_text("unexpected")
            dm.store_modality("converted", output)
            if mode != "no IR":
                dm.log_tool_usage("convert_example", {}, ir=_ir("convert_example"))
            return "Mapped and summed features"

        return [_tagged(convert_example, "PREPROCESS", True)]

    _install(
        monkeypatch, "lobster_kit_recorded_features", tools, "Map gene identifiers."
    )
    case = RecordedResponseCase(
        "convert_example",
        {},
        _setup,
        _assert_mapping,
        [RESPONSE],
        label="non-identity mapping",
        **({"new_feature_axis": REASON} if declare else {}),
    )

    class Contract(ToolContractTestMixin):
        agent_module = "lobster_kit_recorded_features"
        factory_name = "toy_expert"
        expected_tools = {"convert_example"}

        def recorded_response_cases(self):
            return [case]

    return Contract()


def test_recorded_mapping_declares_features_and_reports_the_reason(
    monkeypatch, tmp_path
):
    contract = _contract(monkeypatch)
    contract.test_recorded_response_cases(tmp_path)
    reports = {}
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert "recorded success new feature axes" in reports["tool_contract"]
    assert REASON in reports["tool_contract"]
    assert "non-identity mapping" in reports["tool_contract"]


def test_undeclared_recorded_feature_change_still_fails(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="shares no rows or columns"):
        _contract(monkeypatch, declare=False).test_recorded_response_cases(tmp_path)


@pytest.mark.parametrize("mode", ["wrong X", "wrong counts", "feature order"])
def test_the_mapping_assertion_checks_exact_values(monkeypatch, tmp_path, mode):
    with pytest.raises(AssertionError, match="assert_success"):
        _contract(monkeypatch, mode=mode).test_recorded_response_cases(tmp_path)


@pytest.mark.parametrize(
    "mode,rule",
    [
        ("changed input", "category PREPROCESS"),
        ("dropped row", "does not keep the rows"),
        ("file", "figure"),
        ("no IR", "provenance"),
    ],
)
def test_recorded_feature_change_keeps_other_checks(monkeypatch, tmp_path, mode, rule):
    with pytest.raises(AssertionError, match=rule):
        _contract(monkeypatch, mode=mode).test_recorded_response_cases(tmp_path)


@pytest.mark.parametrize("mode", ["bad data", "bad record", "bad file"])
def test_axis_declaration_never_waives_derived_bad_reply_effects(
    monkeypatch, tmp_path, mode
):
    with pytest.raises(AssertionError) as caught:
        _contract(monkeypatch, mode=mode).test_recorded_response_cases(tmp_path)
    message = str(caught.value)
    for variant in ("html", "cut", "rate_limited"):
        assert f"non-identity mapping ({variant})" in message


def test_recorded_case_field_is_appended_and_defaults_off():
    case = RecordedResponseCase(
        "convert_example",
        {},
        _setup,
        _assert_mapping,
        [RESPONSE],
        "",
        "label",
        (),
        (),
        ("recovery/*.json",),
    )
    assert case.failure_writes == ("recovery/*.json",)
    assert case.new_feature_axis == ""
    assert list(RecordedResponseCase.__dataclass_fields__)[-1] == "new_feature_axis"
