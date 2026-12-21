"""Metadata lookups used in run records carry real, non-exportable steps."""

import sys
from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2

sys.path.insert(0, str(Path(__file__).parent))
from metadata_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize(
    "name", ["map_samples_by_id", "read_sample_metadata", "validate_dataset_content"]
)
def test_lookup_records_one_real_step_with_entity_id_outputs(tmp_path, name):
    dm = DataManagerV2(workspace_path=tmp_path)
    for key in ("left", "right"):
        dm.metadata_store[key] = {
            "metadata": {
                "samples": {
                    "S1": {"condition": "control"},
                    "S2": {"condition": "treated"},
                }
            }
        }
    args = {"source": "left", "source_type": "metadata_store"}
    if name == "map_samples_by_id":
        args.update(target="right", target_type="metadata_store", strategies="exact")
    with agent_tools(dm) as tools:
        assert tools[name].metadata["provenance"] is True
        text, status = call(tools[name], **args)
    assert status == "success", text
    assert len(dm.provenance.activities) == 1
    step = dm.provenance.activities[0]
    assert step["type"] == name and step["agent"] == "metadata_assistant"
    assert step["ir"] is not None and step["ir"]["exportable"] is False
    assert step["outputs"] == []
