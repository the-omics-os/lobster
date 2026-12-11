"""The research and data expert agents as the Cloud profile builds them.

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
