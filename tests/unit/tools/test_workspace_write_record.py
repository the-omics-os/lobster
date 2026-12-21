"""write_to_workspace leaves one step record per write, which a replay does not run."""

import pytest


class _Recorder:
    """The data manager surface write_to_workspace uses, recording log_tool_usage."""

    def __init__(self, workspace, metadata_store):
        self.workspace_path = workspace
        self.metadata_store = metadata_store
        self.calls = []

    def list_modalities(self):
        return []

    def log_tool_usage(self, tool_name, parameters, description=None, ir=None, **kw):
        self.calls.append(
            {
                "tool_name": tool_name,
                "parameters": parameters,
                "ir": ir,
                "agent": kw.get("agent"),
            }
        )


SAMPLES = {
    "samples": [
        {"sample_id": "S1", "organism": "Human", "tissue": "gut"},
        {"sample_id": "S2", "organism": "Mouse", "tissue": "brain"},
    ]
}


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _write(dm, agent_name=None, **kwargs):
    from lobster.tools.workspace_tool import create_write_to_workspace_tool

    return create_write_to_workspace_tool(dm, agent_name=agent_name).func(**kwargs)


def _only_record(dm, workspace):
    (call,) = dm.calls
    assert call["tool_name"] == "write_to_workspace"
    ir = call["ir"]
    assert ir is not None
    assert ir.replayable is False and ir.exportable is False
    assert ir.parameters == call["parameters"]
    for path in call["parameters"]["files_written"]:
        assert not path.startswith("/") and (workspace / path).is_file()
    return call["parameters"]


def test_a_json_write_is_recorded_with_the_file_it_wrote(workspace):
    dm = _Recorder(workspace, {"run_notes": {"key": "value"}})
    result = _write(
        dm, identifier="run_notes", workspace="metadata", output_format="json"
    )

    assert "Content Cached Successfully" in result
    params = _only_record(dm, workspace)
    assert params["identifier"] == "run_notes"
    assert params["workspace"] == "metadata"
    assert params["output_format"] == "json"
    assert len(params["files_written"]) == 1
    assert params["files_written"][0].endswith(".json")


def test_a_simple_csv_write_is_recorded(workspace):
    dm = _Recorder(workspace, {"samples_x": dict(SAMPLES)})
    result = _write(
        dm,
        identifier="samples_x",
        workspace="metadata",
        output_format="csv",
        export_mode="simple",
    )

    assert "Content Cached Successfully" in result
    params = _only_record(dm, workspace)
    assert len(params["files_written"]) == 1
    assert params["files_written"][0].endswith(".csv")


def test_a_rich_csv_export_records_every_file_it_wrote(workspace):
    dm = _Recorder(workspace, {"samples_y": dict(SAMPLES)})
    result = _write(
        dm,
        identifier="samples_y",
        workspace="metadata",
        output_format="csv",
        export_mode="rich",
    )

    assert "CSV Export Complete" in result
    params = _only_record(dm, workspace)
    assert len(params["files_written"]) >= 2  # rich and strict, plus the log if any


def test_the_record_names_the_agent_that_wrote(workspace):
    dm = _Recorder(workspace, {"run_notes": {"key": "value"}})
    _write(
        dm,
        agent_name="research_agent",
        identifier="run_notes",
        workspace="metadata",
        output_format="json",
    )

    assert dm.calls[0]["agent"] == "research_agent"


def test_a_refused_write_leaves_no_record(workspace):
    dm = _Recorder(workspace, {"run_notes": {"key": "value"}})
    result = _write(dm, identifier="run_notes", workspace="nowhere")

    assert "Invalid workspace" in result
    assert dm.calls == []


def test_a_failing_record_never_fails_the_write(workspace):
    class Broken(_Recorder):
        def log_tool_usage(self, *a, **k):
            raise RuntimeError("provenance unavailable")

    dm = Broken(workspace, {"run_notes": {"key": "value"}})
    result = _write(
        dm, identifier="run_notes", workspace="metadata", output_format="json"
    )

    assert "Content Cached Successfully" in result
