"""`log_tool_usage(outputs=...)` records entity ids; without it nothing changes."""

from datetime import datetime, timezone
from inspect import Parameter, signature

import pytest

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2


@pytest.fixture
def dm(tmp_path):
    return DataManagerV2(workspace_path=tmp_path)


def _ir():
    return AnalysisStep(
        operation="t.step",
        tool_name="t",
        description="d",
        library="lobster",
        code_template="",
        imports=[],
        parameters={},
        parameter_schema={},
        input_entities=[],
        output_entities=[],
        execution_context={},
    )


def _activity(dm, activity_id):
    return next(a for a in dm.provenance.activities if a["id"] == activity_id)


def test_outputs_are_keyword_only():
    assert signature(DataManagerV2.log_tool_usage).parameters["outputs"].kind is Parameter.KEYWORD_ONLY


def test_outputs_keyword_records_exactly_those_ids(dm):
    ids = [dm.provenance.create_entity(entity_type="dataset", metadata={}) for _ in range(2)]
    activity = dm.log_tool_usage("t", {"a": 1}, ir=_ir(), agent="x", outputs=ids)
    assert activity["outputs"] == ids
    assert _activity(dm, activity["id"])["outputs"] == ids


def test_empty_outputs_list_stays_empty(dm):
    activity = dm.log_tool_usage("t", {}, ir=_ir(), agent="x", outputs=[])
    assert activity["outputs"] == []
    assert _activity(dm, activity["id"])["outputs"] == []


def test_without_outputs_the_record_is_unchanged(dm):
    before = datetime.now(timezone.utc).isoformat()
    activity = dm.log_tool_usage("t", {}, ir=_ir(), agent="x")
    record = _activity(dm, activity["id"])
    assert record["agent"] == "x"
    assert record["timestamp"] >= before
    assert record.get("outputs") in (None, [])


def test_default_agent_and_monitor_behaviour_unchanged(dm):
    class Monitor:
        calls = []

        def record_provenance_call(self, tool_name, has_real_ir):
            self.calls.append((tool_name, has_real_ir))

    dm._aquadif_monitor = Monitor()
    dm.log_tool_usage("t", {})
    assert dm._aquadif_monitor.calls == [("t", False)]
    assert _activity(dm, dm.provenance.activities[-1]["id"])["agent"] == dm.DEFAULT_PROVENANCE_AGENT
