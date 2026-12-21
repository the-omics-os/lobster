"""The metadata assistant as the Cloud profile builds them.

``pinned_snapshots.json`` records the bound tool names in order, the sha256 of
each tool's description and argument schema, the prompt digest, the state class
and the model-settings name. A change to any of them updates the JSON in a
commit of its own.
"""

import json
from pathlib import Path

import pytest

from lobster.testing.agent_snapshot import snapshot_like_cloud

PINNED = json.loads((Path(__file__).parent / "pinned_snapshots.json").read_text())


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_agent_matches_pinned_snapshot(agent_name, tmp_path):
    expected = dict(PINNED[agent_name])
    factory = expected.pop("factory")
    snapshot = snapshot_like_cloud(factory, agent_name, tmp_path)

    assert snapshot["tool_names"] == [t["name"] for t in expected["tools"]]
    assert {k: snapshot[k] for k in expected} == expected


def test_metadata_filtering_report_category_snapshot(tmp_path):
    from lobster.agents.metadata_assistant.metadata_assistant import metadata_assistant
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.provenance_replay import factory_tools

    tools = factory_tools(
        metadata_assistant,
        "lobster.agents.metadata_assistant.metadata_assistant",
        DataManagerV2(workspace_path=tmp_path),
    )
    assert tools["filter_samples_by"].metadata == {
        "categories": ["UTILITY"],
        "provenance": True,
    }
    assert tools["filter_samples_by"].tags == ["UTILITY"]
