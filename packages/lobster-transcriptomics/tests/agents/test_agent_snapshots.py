"""The three transcriptomics agents as the model sees them: tool names in order,
digests of each tool's description and argument schema, the prompt digest, the
state class and the model-settings names.

A refactor keeps these equal. An intended change to a tool, a description or a
prompt rewrites the snapshot file in a commit of its own:

    LOBSTER_UPDATE_AGENT_SNAPSHOTS=1 pytest packages/lobster-transcriptomics/tests/agents/test_agent_snapshots.py
"""

import json
import os
from pathlib import Path

import pytest

from lobster.testing.agent_snapshot import snapshot_like_cloud

SNAPSHOTS = Path(__file__).parent / "snapshots"

AGENTS = {
    "transcriptomics_expert": (
        "lobster.agents.transcriptomics.transcriptomics_expert.transcriptomics_expert"
    ),
    "de_analysis_expert": (
        "lobster.agents.transcriptomics.de_analysis_expert.de_analysis_expert"
    ),
    "annotation_expert": (
        "lobster.agents.transcriptomics.annotation_expert.annotation_expert"
    ),
}


@pytest.mark.parametrize("agent_name", sorted(AGENTS))
def test_agent_matches_its_snapshot(agent_name, tmp_path):
    current = snapshot_like_cloud(AGENTS[agent_name], agent_name, tmp_path)
    path = SNAPSHOTS / f"{agent_name}.json"
    if os.environ.get("LOBSTER_UPDATE_AGENT_SNAPSHOTS") == "1":
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n")
    recorded = json.loads(path.read_text())
    assert current["tool_names"] == recorded["tool_names"]
    assert current == recorded
