"""The genomics agents as the model sees them: tool order, descriptions,
argument schemas, prompt, state class and build names.

A refactor of the factories must leave these snapshots equal. An intended
change rewrites them with ``LOBSTER_UPDATE_AGENT_SNAPSHOTS=1`` in a commit of
its own.
"""

import json
import os
from pathlib import Path

import pytest

from lobster.testing.agent_snapshot import snapshot_like_cloud

SNAPSHOTS = Path(__file__).parent / "snapshots"

AGENTS = {
    "genomics_expert": "lobster.agents.genomics.genomics_expert.genomics_expert",
    "variant_analysis_expert": (
        "lobster.agents.genomics.variant_analysis_expert.variant_analysis_expert"
    ),
}


@pytest.mark.parametrize("agent_name", sorted(AGENTS))
def test_agent_snapshot_unchanged(agent_name, tmp_path):
    snapshot = snapshot_like_cloud(AGENTS[agent_name], agent_name, tmp_path)
    path = SNAPSHOTS / f"{agent_name}.json"
    if os.environ.get("LOBSTER_UPDATE_AGENT_SNAPSHOTS") == "1":
        SNAPSHOTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    assert snapshot == json.loads(path.read_text())
