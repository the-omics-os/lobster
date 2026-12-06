"""With typed questions off, the supervisor asks in plain text in its reply."""

from unittest.mock import MagicMock

import pytest

from lobster.agents import supervisor as sup
from lobster.config.supervisor_config import SupervisorConfig

RULE = (
    "- When you need the user's decision, ask in plain text at the end of your "
    "reply, then stop and wait for their answer."
)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("LOBSTER_RESPONSE_STYLE", raising=False)


def _prompt(tool_names, interactive=True, style="chat"):
    dm = MagicMock()
    dm.list_modalities.return_value = []
    dm.workspace_path = "/tmp/does-not-exist"  # nosec B108 # never created
    config = SupervisorConfig()
    config.response_style = style
    return sup.create_supervisor_prompt(
        dm,
        config=config,
        active_agents=[],
        interactive=interactive,
        tool_names=tool_names,
    )


def test_a_chat_without_ask_user_asks_in_plain_text():
    assert RULE in _prompt(["read_todos"])


@pytest.mark.parametrize(
    "tool_names, interactive, style",
    [
        (["ask_user", "read_todos"], True, "chat"),  # typed questions on
        (None, True, "chat"),  # tools unknown: no rule about them
        (["read_todos"], False, "chat"),  # a query: nobody to answer
        (["read_todos"], True, "run"),  # MCP: its own rule picks a default
    ],
)
def test_no_plain_text_rule_otherwise(tool_names, interactive, style):
    assert RULE not in _prompt(tool_names, interactive=interactive, style=style)
