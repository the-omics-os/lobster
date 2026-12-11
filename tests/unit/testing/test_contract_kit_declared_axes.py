"""Explicit destructive and row-union cases keep every other input protected."""

import anndata as ad
import pytest
from langchain_core.tools import tool

from lobster.testing import ToolCase, ToolContractTestMixin
from tests.unit.testing.test_contract_kit_agents import _install, _ir, _tagged
from tests.unit.testing.test_contract_kit_rules import _DM, _counts, _rule


def _remove(dm):
    del dm.modalities["first"]


def test_utility_removes_exactly_its_declared_modalities():
    assert (
        _rule(
            "UTILITY",
            _DM(first=_counts(), second=_counts()),
            _remove,
            removes=("first",),
        )
        == []
    )
    assert _rule("UTILITY", _DM(first=_counts()), _remove) == [
        "removed modality 'first'"
    ]
    assert _rule("UTILITY", _DM(first=_counts()), lambda dm: None, removes=("first",))


def test_declared_removal_does_not_allow_other_changes():
    def change(dm):
        _remove(dm)
        dm.modalities["second"].X *= 2

    problems = _rule(
        "UTILITY", _DM(first=_counts(), second=_counts()), change, removes=("first",)
    )
    assert any("changed modality 'second'" in p for p in problems)
    assert _rule(
        "UTILITY", _DM(first=_counts(), second=_counts()), _remove, removes=("second",)
    )


def _inputs():
    first, second = _counts(), _counts()
    second.obs_names = [f"other_{i}" for i in range(second.n_obs)]
    second.X += 20
    return _DM(first=first, second=second)


def _concat(dm):
    dm.modalities["combined"] = ad.concat(
        [dm.modalities["first"], dm.modalities["second"]]
    )


def test_row_union_needs_a_reason_and_keeps_values_from_both_inputs():
    assert (
        _rule("PREPROCESS", _inputs(), _concat, new_row_axis="concatenate two samples")
        == []
    )
    assert _rule("PREPROCESS", _inputs(), _concat)
    assert _rule("PREPROCESS", _inputs(), _concat, new_row_axis=" ")


@pytest.mark.parametrize("input_name", ["first", "second"])
def test_row_union_cannot_change_values_from_either_input(input_name):
    def change(dm):
        _concat(dm)
        out = dm.modalities["combined"]
        out.X[out.obs_names.isin(dm.modalities[input_name].obs_names), :] += 1

    problems = _rule(
        "PREPROCESS", _inputs(), change, new_row_axis="concatenate samples"
    )
    assert any(input_name in p and "X" in p for p in problems)


@pytest.mark.parametrize("mutation", ["X", "obs", "delete"])
def test_row_union_never_waives_input_immutability(mutation):
    def change(dm):
        _concat(dm)
        if mutation == "delete":
            del dm.modalities["first"]
        elif mutation == "obs":
            dm.modalities["first"].obs["changed"] = True
        else:
            dm.modalities["first"].X *= 2

    problems = _rule(
        "PREPROCESS", _inputs(), change, new_row_axis="concatenate samples"
    )
    assert any("input 'first'" in p for p in problems)


def test_row_union_preserves_explicit_counts_and_rejects_invented_rows():
    dm = _inputs()
    for value in dm.modalities.values():
        value.layers["counts"] = value.X.copy()

    def corrupt_counts(dm):
        _concat(dm)
        dm.modalities["combined"].layers["counts"] += 1

    assert _rule("PREPROCESS", dm, corrupt_counts, new_row_axis="concatenate samples")

    def invent_rows(dm):
        _concat(dm)
        dm.modalities["combined"].obs_names = [f"invented_{i}" for i in range(8)]

    assert _rule(
        "PREPROCESS", _inputs(), invent_rows, new_row_axis="concatenate samples"
    )


def test_row_union_does_not_guess_between_duplicate_row_labels():
    dm = _inputs()
    dm.modalities["second"].obs_names = dm.modalities["first"].obs_names
    assert (
        _rule(
            "PREPROCESS",
            dm,
            _concat,
            new_row_axis="sample union with repeated barcodes",
        )
        == []
    )


def test_row_union_reaches_the_runner_and_the_coverage_report(monkeypatch, tmp_path):
    def tools(dm):
        @tool
        def concatenate_example() -> str:
            """Combine two samples without changing their measurements."""
            dm.store_modality(
                "combined",
                ad.concat([dm.get_modality("first"), dm.get_modality("second")]),
            )
            dm.log_tool_usage("concatenate_example", {}, ir=_ir("concatenate_example"))
            return "Combined"

        return [_tagged(concatenate_example, "PREPROCESS", True)]

    _install(monkeypatch, "lobster_kit_declared_union", tools, "Combine samples.")

    def setup(dm, mp):
        for name, value in _inputs().modalities.items():
            dm.store_modality(name, value)

    class Contract(ToolContractTestMixin):
        agent_module = "lobster_kit_declared_union"
        factory_name = "toy_expert"
        expected_tools = {"concatenate_example"}

        def tool_cases(self):
            return [
                ToolCase(
                    "concatenate_example",
                    {},
                    setup,
                    None,
                    new_row_axis="sample row union",
                )
            ]

    reports = {}
    contract = Contract()
    contract.test_figure_tool_cases_hold(tmp_path, reports.__setitem__)
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert "sample row union" in reports["tool_contract"]


def test_declared_removals_reach_the_runner_and_the_coverage_report(
    monkeypatch, tmp_path
):
    def tools(dm):
        @tool
        def remove_example(modality_name: str) -> str:
            """Remove a modality explicitly named by the user."""
            dm.remove_modality(modality_name)
            return "Removed"

        return [_tagged(remove_example, "UTILITY", False)]

    _install(
        monkeypatch, "lobster_kit_declared_remove", tools, "Remove only when asked."
    )

    def setup(dm, mp):
        dm.store_modality("first", _counts())
        dm.store_modality("second", _counts())

    case = ToolCase(
        "remove_example",
        {"modality_name": "first"},
        setup,
        None,
        removes=("first",),
        label="user requested removal",
    )

    class Contract(ToolContractTestMixin):
        agent_module = "lobster_kit_declared_remove"
        factory_name = "toy_expert"
        expected_tools = {"remove_example"}

        def tool_cases(self):
            return [case]

    reports = {}
    contract = Contract()
    contract.test_figure_tool_cases_hold(tmp_path, reports.__setitem__)
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert "first" in reports["tool_contract"]
    assert "user requested removal" in reports["tool_contract"]
