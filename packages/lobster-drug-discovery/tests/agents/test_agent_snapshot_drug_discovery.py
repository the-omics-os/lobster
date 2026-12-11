"""Pin the model-facing tool schemas, prompt, state, model name and graph.

The original four-agent baseline is preserved in ``drug_discovery_original.json``.
Intentional schema and topology changes refresh ``drug_discovery_current.json``
in snapshot-only commits; builder adoption must leave that fixture unchanged.
Optional scientific libraries are imported only when their tools execute.
"""

import json
import tempfile
from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from lobster.testing.agent_snapshot import snapshot_like_cloud

FIXTURES = Path(__file__).parent / "fixtures"
PINNED = json.loads((FIXTURES / "drug_discovery_current.json").read_text())

#: Headroom on the recorded fixed-token cost, for a reword that stays the same size.
TOKEN_SLACK = 0.02


def fixed_request_tokens(factory, agent_name, workspace):
    """Estimate fixed request tokens as (prompt + OpenAI tool JSON chars) // 4."""
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.agent_snapshot import _recording, _resolve

    data_manager = DataManagerV2(workspace_path=Path(workspace))
    resolved = _resolve(factory)
    with _recording(resolved) as record:
        resolved(
            data_manager=data_manager,
            delegation_tools=None,
            workspace_path=data_manager.workspace_path,
            agent_name=agent_name,
        )
    built = record["kwargs"]
    prompt = built.get("prompt") or ""
    prompt = prompt if isinstance(prompt, str) else str(prompt)
    schemas = "".join(
        json.dumps(convert_to_openai_tool(tool), sort_keys=True)
        for tool in built["tools"]
    )
    return (len(prompt) + len(schemas)) // 4


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_fixed_request_tokens_do_not_grow(agent_name, tmp_path):
    expected = PINNED[agent_name]
    measured = fixed_request_tokens(
        expected["factory"], expected["graph_name"], tempfile.mkdtemp(dir=tmp_path)
    )
    tokens = expected["fixed_request_tokens"]
    assert measured <= tokens * (1 + TOKEN_SLACK), (
        f"{agent_name} now costs {measured} fixed tokens per request, against the "
        f"recorded {tokens}. Shorten the prompt or the tool descriptions, or "
        "record the new number with the reason it is worth paying."
    )


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_agent_matches_the_recorded_snapshot(agent_name, tmp_path):
    expected = PINNED[agent_name]
    snapshot = snapshot_like_cloud(
        expected["factory"], expected["graph_name"], tmp_path
    )
    assert snapshot == {
        key: value
        for key, value in expected.items()
        if key not in {"factory", "fixed_request_tokens"}
    }
