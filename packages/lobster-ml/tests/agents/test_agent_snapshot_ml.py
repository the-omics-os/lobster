"""The ML agents as the model sees them: tools, descriptions, schemas, prompt.

Each agent is built by its factory under its registry name and its snapshot is
compared with the recorded one in ``snapshots/``. An intended change to a tool,
a description or a prompt rewrites the recorded file with
``LOBSTER_UPDATE_AGENT_SNAPSHOTS=1`` in a commit of its own.
"""

import json
import os
from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.agent_snapshot import snapshot_agent

SNAPSHOTS = Path(__file__).parent / "snapshots"
FACTORIES = {
    "machine_learning_expert": "lobster.agents.machine_learning.machine_learning_expert.machine_learning_expert",
    "feature_selection_expert": "lobster.agents.machine_learning.feature_selection_expert.feature_selection_expert",
    "survival_analysis_expert": "lobster.agents.machine_learning.survival_analysis_expert.survival_analysis_expert",
}


@pytest.fixture(autouse=True)
def _no_code_tool_switches(monkeypatch):
    for name in [n for n in os.environ if n.startswith("LOBSTER_CODE_TOOL")]:
        monkeypatch.delenv(name)


@pytest.mark.parametrize("agent", sorted(FACTORIES))
def test_agent_snapshot_unchanged(agent, tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    snapshot = snapshot_agent(
        FACTORIES[agent],
        data_manager=dm,
        agent_name=agent,
        delegation_tools=None,
        workspace_path=dm.workspace_path,
    )
    path = SNAPSHOTS / f"{agent}.json"
    if os.environ.get("LOBSTER_UPDATE_AGENT_SNAPSHOTS") == "1":
        SNAPSHOTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    assert snapshot == json.loads(path.read_text())
