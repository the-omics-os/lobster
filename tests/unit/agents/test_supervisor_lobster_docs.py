"""A question about Lobster itself reaches ``read_lobster_docs`` in the real graph.

Asked "are we supporting laminDB?", the supervisor answered from memory that
LaminDB was not supported, although Lobster ships an optional LaminDB catalog.

The replay model scripts the calls, so these tests prove that the tool is bound
and returns the shipped section to the next model request, not that a real model
chooses it; the prompt rule that tells it to is checked separately.
"""

import json

import pytest

from lobster.config.providers import replay_provider
from lobster.config.providers.replay_provider import REPLAY_ENV

QUESTION = "are we supporting laminDB?"

# The real provider path builds the replay model; the unit default mocks it.
pytestmark = pytest.mark.no_auto_config


@pytest.fixture
def lamin_turn(tmp_path, monkeypatch):
    """Run QUESTION through AgentClient; return the messages of each model request."""
    script = tmp_path / "script.json"
    script.write_text(
        json.dumps(
            {
                "schema": "lobster.replay/1",
                "responses": [
                    {
                        "agent": "supervisor",
                        "tool_calls": [
                            {"name": "read_lobster_docs", "args": {"topic": "lamindb"}}
                        ],
                    },
                    {"agent": "supervisor", "content": "Yes, as an optional catalog."},
                ],
            }
        )
    )
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(REPLAY_ENV, str(script))
    monkeypatch.setenv("LOBSTER_LLM_PROVIDER", "ollama-cloud")
    monkeypatch.setenv("OLLAMA_API_KEY", "replay-dummy")
    replay_provider.reset_replay_scripts()

    requests = []
    generate = replay_provider.ReplayChatModel._generate

    def recorded(self, messages, *args, **kwargs):
        requests.append(list(messages))
        return generate(self, messages, *args, **kwargs)

    monkeypatch.setattr(replay_provider.ReplayChatModel, "_generate", recorded)

    from lobster.core.client import AgentClient
    from lobster.core.runtime.data_manager import DataManagerV2

    workspace = tmp_path / "ws"
    workspace.mkdir()
    client = AgentClient(
        data_manager=DataManagerV2(workspace_path=workspace), workspace_path=workspace
    )
    result = client.query(QUESTION)
    replay_provider.reset_replay_scripts()
    assert result["success"], result
    return requests


def test_the_docs_tool_answers_a_lamindb_question_in_the_real_graph(lamin_turn):
    assert len(lamin_turn) == 2
    tool_messages = [m for m in lamin_turn[1] if m.type == "tool"]
    assert [m.name for m in tool_messages] == ["read_lobster_docs"]
    assert "## Optional LaminDB catalog" in tool_messages[0].content
    assert "lobster lamin init" in tool_messages[0].content


@pytest.mark.xfail(
    strict=True,
    reason="The rule to read the docs first lands with the supervisor prompt "
    "change (feature/supervisor-self-knowledge-133), which flips this test.",
)
def test_the_supervisor_prompt_sends_lobster_questions_to_the_docs(lamin_turn):
    system = lamin_turn[0][0]
    assert system.type == "system"
    assert "read_lobster_docs" in system.content
