"""Internal provenance records and declared recovery files have narrow exceptions."""

from types import SimpleNamespace

import anndata as ad
import pytest
from langchain_core.tools import tool

from lobster.core.tool_contract.errors import ToolRefusal
from lobster.testing import (
    RecordedResponse,
    RecordedResponseCase,
    ToolContractTestMixin,
)
from lobster.testing.contract_kit import (
    _no_effect_problems,
    _provenance_problems,
    _snapshot,
)
from tests.unit.testing.test_contract_kit_agents import _install, _tagged
from tests.unit.testing.test_contract_kit_rules import _DM, _step


@pytest.mark.parametrize("name", ["import_anchor", "save_dataset"])
def test_only_irless_internal_records_are_exempt(name):
    assert (
        _provenance_problems(
            {"provenance": True}, [(name, None), ("actual_tool", _step())]
        )
        == []
    )
    assert _provenance_problems({"provenance": True}, [(name, None)]) == [
        "logged no provenance step"
    ]
    assert _provenance_problems({"provenance": True}, [(name, {})])


def test_other_steps_still_need_ir():
    assert _provenance_problems(
        {"provenance": True}, [("save_dataset_extra", None)]
    ) == ["step 'save_dataset_extra' has ir=None"]
    assert _provenance_problems(
        {"provenance": True}, [("actual_tool", None), ("save_dataset", None)]
    ) == ["step 'actual_tool' has ir=None"]
    assert _provenance_problems({"provenance": False}, [("actual_tool", None)]) == [
        "step 'actual_tool' has ir=None"
    ]


def _outcome(tmp_path, *, logged=(), modality=False):
    before = _snapshot(_DM())
    after = _snapshot(_DM(unexpected=ad.AnnData(shape=(1, 1)))) if modality else before
    return SimpleNamespace(
        before=before,
        after=after,
        logged=logged,
        events=[],
        figure_before={"tree": {}},
        tree_after={"status/recovery.json": "digest"},
    )


def test_bad_reply_can_write_only_declared_workspace_globs(tmp_path):
    (tmp_path / "status").mkdir()
    (tmp_path / "status/recovery.json").write_text('{"status":"FAILED"}')
    outcome = _outcome(tmp_path)
    assert (
        _no_effect_problems(
            outcome, failure_writes=("status/*.json",), workspace=tmp_path
        )
        == []
    )
    assert _no_effect_problems(outcome) == ["wrote file(s): status/recovery.json"]
    outcome.tree_after["unexpected.txt"] = "digest"
    (tmp_path / "unexpected.txt").write_text("unexpected")
    assert _no_effect_problems(
        outcome, failure_writes=("status/*.json",), workspace=tmp_path
    ) == ["wrote file(s): unexpected.txt"]


@pytest.mark.parametrize("side_effect", ["step", "modality"])
def test_recovery_files_do_not_allow_steps_or_modalities(tmp_path, side_effect):
    (tmp_path / "status").mkdir()
    (tmp_path / "status/recovery.json").write_text("FAILED")
    outcome = _outcome(
        tmp_path,
        logged=[("import_anchor", None)] if side_effect == "step" else (),
        modality=side_effect == "modality",
    )
    problems = _no_effect_problems(
        outcome, failure_writes=("status/*.json",), workspace=tmp_path
    )
    assert problems and any(
        "provenance step" in p or "modalities changed" in p for p in problems
    )


def test_declared_files_do_not_allow_mutating_an_existing_modality(tmp_path):
    dm = _DM(existing=ad.AnnData(shape=(1, 1)))
    outcome = _outcome(tmp_path)
    outcome.before = _snapshot(dm)
    dm.modalities["existing"].obs["new_column"] = True
    outcome.after = _snapshot(dm)
    assert any("changed 'existing'" in p for p in _no_effect_problems(outcome))


def test_file_removal_is_not_a_declared_recovery_write(tmp_path):
    outcome = _outcome(tmp_path)
    outcome.figure_before["tree"] = {"removed.txt": "digest"}
    outcome.tree_after = {}
    assert _no_effect_problems(
        outcome, failure_writes=("*.txt",), workspace=tmp_path
    ) == ["removed file(s): removed.txt"]


@pytest.mark.parametrize(
    "pattern",
    [
        "../escape.json",
        "/tmp/escape.json",
        "C:/escape.json",
        r"status\*.json",
        "",
    ],
)
def test_failure_write_patterns_cannot_escape_the_workspace(tmp_path, pattern):
    problems = _no_effect_problems(
        _outcome(tmp_path), failure_writes=(pattern,), workspace=tmp_path
    )
    assert any("failure_writes" in p for p in problems)


def test_failure_writes_cannot_be_a_single_string(tmp_path):
    problems = _no_effect_problems(
        _outcome(tmp_path), failure_writes="*", workspace=tmp_path
    )
    assert any("failure_writes must be a sequence" in p for p in problems)


def test_a_declared_symlink_is_not_an_allowed_recovery_file(tmp_path):
    outside = tmp_path.parent / "outside-status.json"
    outside.write_text("outside")
    (tmp_path / "status").mkdir()
    (tmp_path / "status/recovery.json").symlink_to(outside)
    outcome = _outcome(tmp_path)
    assert _no_effect_problems(
        outcome, failure_writes=("status/*.json",), workspace=tmp_path
    )


def _network_contract(monkeypatch, *, failure_writes=(), good_figure=False):
    def tools(dm):
        @tool
        def fetch_example(url: str) -> str:
            """Read a recorded reply and keep recovery status on failure."""
            import json

            import requests

            path = dm.workspace_path / "status/recovery.json"
            try:
                reply = requests.get(url, timeout=5)
                reply.raise_for_status()
                reply.json()
            except (requests.HTTPError, ValueError):
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps({"status": "FAILED"}))
                raise ToolRefusal(
                    "cannot fetch the record", "Bad reply.", "Use a different record."
                ) from None
            if good_figure:
                path.parent.mkdir(exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "data": [{"type": "scatter", "x": [1], "y": [2]}],
                            "layout": {},
                        }
                    )
                )
            return "Fetched"

        return [_tagged(fetch_example, "UTILITY", False)]

    _install(monkeypatch, "lobster_kit_recovery", tools, "Fetch a record.")

    class Contract(ToolContractTestMixin):
        agent_module = "lobster_kit_recovery"
        factory_name = "toy_expert"
        expected_tools = {"fetch_example"}

        def recorded_response_cases(self):
            return [
                RecordedResponseCase(
                    "fetch_example",
                    {"url": "https://record.example/data"},
                    None,
                    None,
                    [RecordedResponse(r"record\.example/data", b'{"ok":true}')],
                    failure_writes=failure_writes,
                )
            ]

    return Contract()


def test_recovery_write_declaration_reaches_bad_reply_matrix_and_report(
    monkeypatch, tmp_path
):
    contract = _network_contract(monkeypatch, failure_writes=("status/*.json",))
    contract.test_recorded_response_cases(tmp_path)
    reports = {}
    contract.test_tool_contract_coverage(tmp_path, reports.__setitem__)
    assert "status/*.json" in reports["tool_contract"]


def test_undeclared_recovery_files_fail_each_bad_reply(monkeypatch, tmp_path):
    contract = _network_contract(monkeypatch)
    with pytest.raises(AssertionError) as failure:
        contract.test_recorded_response_cases(tmp_path)
    for variant in ("html", "cut", "rate_limited"):
        assert f"fetch_example ({variant})" in str(failure.value)


def test_failure_write_declaration_does_not_waive_good_reply_rules(
    monkeypatch, tmp_path
):
    contract = _network_contract(
        monkeypatch, failure_writes=("status/*.json",), good_figure=True
    )
    with pytest.raises(AssertionError, match=r"recorded.*figure"):
        contract.test_recorded_response_cases(tmp_path)
