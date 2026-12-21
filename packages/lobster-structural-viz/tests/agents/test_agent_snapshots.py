"""The protein structure agent matches its recorded snapshot.

A snapshot holds what the model sees of an agent (tool names in order, digests of
each tool's description and argument schema, a digest of the prompt) and the
names it is built under. An intended change to a tool, a description or a prompt
updates the snapshot in a commit of its own:

    python packages/lobster-structural-viz/tests/agents/test_agent_snapshots.py --update
"""

import json
import sys
from pathlib import Path

import pytest

from lobster.testing.agent_snapshot import snapshot_like_cloud

SNAPSHOTS = Path(__file__).parent / "snapshots"

AGENTS = {
    "protein_structure_visualization_expert": (
        "lobster.agents.protein_structure_visualization_expert."
        "protein_structure_visualization_expert"
    ),
}


@pytest.mark.parametrize("agent_name", sorted(AGENTS))
def test_agent_matches_its_snapshot(agent_name, tmp_path):
    recorded = json.loads((SNAPSHOTS / f"{agent_name}.json").read_text())
    assert snapshot_like_cloud(AGENTS[agent_name], agent_name, tmp_path) == recorded


if __name__ == "__main__" and "--update" in sys.argv:
    import tempfile

    SNAPSHOTS.mkdir(exist_ok=True)
    for name, factory in sorted(AGENTS.items()):
        snap = snapshot_like_cloud(factory, name, Path(tempfile.mkdtemp()))
        path = SNAPSHOTS / f"{name}.json"
        path.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
        print(f"wrote {path}")
