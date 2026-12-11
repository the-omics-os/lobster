"""Grouped rows need an explicit reason and independent count-value assertions."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from langchain_core.tools import tool

from lobster.testing import ChainCase, ChainStep, ToolCase, ToolContractTestMixin
from tests.unit.testing.test_contract_kit_agents import _install, _ir, _tagged

REASON = "Sum cells by sample and cell type"
FEATURES = ["g0", "g1", "g2"]
EXPECTED = np.array([[5, 7, 9], [50, 70, 90]])


def _setup(dm, mp):
    counts = np.array([[1, 2, 3], [4, 5, 6], [10, 20, 30], [40, 50, 60]])
    source = ad.AnnData(
        X=np.log1p(counts),
        obs=pd.DataFrame(index=["c0", "c1", "c2", "c3"]),
        var=pd.DataFrame(index=FEATURES),
    )
    source.layers["counts"] = counts
    dm.store_modality("cells", source)


def _setup_raw(dm, mp):
    _setup(dm, mp)
    source = dm.get_modality("cells")
    raw = source.copy()
    raw.X = raw.layers["counts"].copy()
    source.raw = raw
    del source.layers["counts"]
    dm.store_modality("cells", source[:, :2].copy())


def _assert_sums(reply, dm):
    result = dm.get_modality("grouped")
    assert list(result.obs_names) == ["sample_a_T", "sample_b_T"]
    assert list(result.var_names) == FEATURES
    np.testing.assert_array_equal(result.X, EXPECTED)
    np.testing.assert_array_equal(result.layers["raw_aggregated"], EXPECTED)
    if "counts" in result.layers:
        np.testing.assert_array_equal(result.layers["counts"], EXPECTED)
    if result.raw is not None:
        assert list(result.raw.var_names) == FEATURES
        np.testing.assert_array_equal(result.raw.X, EXPECTED)


def _accept(reply, dm):
    pass  # isolate the kit's structural and side-effect checks in negative tests


def _contract(
    monkeypatch,
    *,
    mode="good",
    assertion=_assert_sums,
    primary="PREPROCESS",
    setup=_setup,
    **declarations,
):
    def tools(dm):
        @tool
        def sum_example() -> str:
            """Sum cell counts into two sample-by-cell-type groups."""
            source = dm.get_modality("cells")
            from_layer = "counts" in source.layers
            counts = source.layers["counts"] if from_layer else source.raw.X
            output = ad.AnnData(
                X=np.vstack((counts[:2].sum(axis=0), counts[2:].sum(axis=0))),
                obs=pd.DataFrame(index=["sample_a_T", "sample_b_T"]),
                var=(source.var if from_layer else source.raw.var).copy(),
            )
            output.layers["raw_aggregated"] = output.X.copy()
            if mode == "wrong X":
                output.X[0, 0] += 1
            elif mode == "wrong raw_aggregated":
                output.layers["raw_aggregated"] += 1
            elif mode == "wrong counts":
                output.layers["counts"] = output.X + 1
            elif mode == "wrong raw":
                wrong = output.copy()
                wrong.X += 1
                output.raw = wrong
            elif mode == "features":
                output.var_names = ["invented", "g1", "g2"]
            elif mode == "feature order":
                output = output[:, ::-1].copy()
            elif mode == "empty rows":
                output = output[:0].copy()
            elif mode == "empty features":
                output = output[:, :0].copy()
            elif mode == "input X":
                source.X *= 2
            elif mode == "input counts":
                source.layers["counts"] += 1
            elif mode == "input metadata":
                source.obs["changed"] = True
            elif mode == "remove input":
                dm.remove_modality("cells")
            elif mode == "file":
                (dm.workspace_path / "unexpected.png").write_text("unexpected")
            if mode != "no output":
                dm.store_modality("grouped", output)
            if mode != "no IR":
                dm.log_tool_usage("sum_example", {}, ir=_ir("sum_example"))
            return "Summed counts"

        return [_tagged(sum_example, primary, True)]

    _install(monkeypatch, "lobster_kit_grouped_rows", tools, "Sum the cells.")
    case = ToolCase(
        "sum_example", {}, setup, assertion, label="two groups", **declarations
    )

    class Contract(ToolContractTestMixin):
        agent_module = "lobster_kit_grouped_rows"
        factory_name = "toy_expert"
        expected_tools = {"sum_example"}

        def tool_cases(self):
            return [case]

    return Contract()


def _run(contract, tmp_path):
    reports = {}
    contract.test_figure_tool_cases_hold(tmp_path, reports.__setitem__)
    return reports


def test_row_aggregation_runs_and_reports_the_separate_reason(monkeypatch, tmp_path):
    contract = _contract(monkeypatch, row_aggregation=REASON)
    reports = _run(contract, tmp_path)
    assert "row aggregation" in reports["tool_contract"].lower()
    assert (
        REASON in reports["tool_contract"] and "two groups" in reports["tool_contract"]
    )
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert (
        REASON in reports["tool_contract"] and "two groups" in reports["tool_contract"]
    )


def test_aggregation_can_use_the_inputs_full_count_feature_axis(monkeypatch, tmp_path):
    _run(_contract(monkeypatch, row_aggregation=REASON, setup=_setup_raw), tmp_path)


def test_undeclared_row_aggregation_still_fails(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="has rows no input had"):
        _run(_contract(monkeypatch), tmp_path)


@pytest.mark.parametrize("reason", [" ", None, False, 0, [], {}])
def test_malformed_aggregation_reasons_fail(monkeypatch, tmp_path, reason):
    contract = _contract(monkeypatch, row_aggregation=reason)
    with pytest.raises(AssertionError, match="row_aggregation.*non-empty.*string"):
        _run(contract, tmp_path)


@pytest.mark.parametrize("assertion", [None, False, 3])
def test_aggregation_requires_a_callable_assertion(monkeypatch, tmp_path, assertion):
    contract = _contract(monkeypatch, row_aggregation=REASON, assertion=assertion)
    with pytest.raises(
        AssertionError, match="row_aggregation.*callable assert_success"
    ):
        _run(contract, tmp_path)


def test_aggregation_is_preprocess_only(monkeypatch, tmp_path):
    contract = _contract(monkeypatch, row_aggregation=REASON, primary="UTILITY")
    with pytest.raises(AssertionError, match="row_aggregation.*Preprocess"):
        _run(contract, tmp_path)


@pytest.mark.parametrize("other", ["new_row_axis", "new_feature_axis"])
def test_aggregation_cannot_combine_axis_declarations(monkeypatch, tmp_path, other):
    contract = _contract(
        monkeypatch, row_aggregation=REASON, **{other: "different operation"}
    )
    with pytest.raises(AssertionError, match="row_aggregation.*cannot.*combine"):
        _run(contract, tmp_path)


@pytest.mark.parametrize(
    "mode", ["wrong X", "wrong raw_aggregated", "wrong counts", "wrong raw"]
)
def test_the_independent_assertion_rejects_corrupt_grouped_counts(
    monkeypatch, tmp_path, mode
):
    contract = _contract(monkeypatch, mode=mode, row_aggregation=REASON)
    with pytest.raises(AssertionError, match="assert_success"):
        _run(contract, tmp_path)


@pytest.mark.parametrize(
    "mode", ["features", "feature order", "empty rows", "empty features"]
)
def test_aggregation_keeps_nonempty_axes_and_ordered_features(
    monkeypatch, tmp_path, mode
):
    contract = _contract(
        monkeypatch, mode=mode, row_aggregation=REASON, assertion=_accept
    )
    with pytest.raises(AssertionError, match="category PREPROCESS"):
        _run(contract, tmp_path)


@pytest.mark.parametrize(
    "mode", ["input X", "input counts", "input metadata", "remove input", "no output"]
)
def test_aggregation_keeps_every_input_protected(monkeypatch, tmp_path, mode):
    contract = _contract(
        monkeypatch, mode=mode, row_aggregation=REASON, assertion=_accept
    )
    with pytest.raises(AssertionError, match="category PREPROCESS"):
        _run(contract, tmp_path)


@pytest.mark.parametrize("mode,rule", [("file", "figure"), ("no IR", "provenance")])
def test_aggregation_keeps_figure_and_provenance_checks(
    monkeypatch, tmp_path, mode, rule
):
    contract = _contract(monkeypatch, mode=mode, row_aggregation=REASON)
    with pytest.raises(AssertionError, match=rule):
        _run(contract, tmp_path)


def test_chain_steps_propagate_aggregation_and_report_the_reason(monkeypatch, tmp_path):
    base = _contract(monkeypatch, row_aggregation=REASON)

    class Contract(type(base)):
        def chain_cases(self):
            return [
                ChainCase(
                    "grouped chain",
                    _setup,
                    [
                        ChainStep(
                            "sum_example", {}, _assert_sums, row_aggregation=REASON
                        )
                    ],
                )
            ]

    reports = {}
    contract = Contract()
    contract.test_chain_cases(tmp_path)
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert "grouped chain[0]" in reports["tool_contract"]
    assert REASON in reports["tool_contract"]


def test_chain_aggregation_also_requires_its_own_assertion(monkeypatch, tmp_path):
    base = _contract(monkeypatch, row_aggregation=REASON)

    class Contract(type(base)):
        def chain_cases(self):
            return [
                ChainCase(
                    "missing assertion",
                    _setup,
                    [ChainStep("sum_example", {}, row_aggregation=REASON)],
                )
            ]

    with pytest.raises(
        AssertionError, match="row_aggregation.*callable assert_success"
    ):
        Contract().test_chain_cases(tmp_path)
