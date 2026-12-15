"""read_lobster_docs serves the shipped experts page, offline."""

import pytest

from lobster.tools import lobster_docs_tool as docs


@pytest.mark.parametrize("topic", ["experts", "agents", "which experts handle DE"])
def test_experts_questions_read_the_shipped_page(topic, monkeypatch):
    monkeypatch.setattr(docs, "_public_docs", lambda *a: pytest.fail("not shipped"))
    reply = docs.read_docs(topic)
    assert reply.startswith("Lobster docs: experts"), reply[:200]
    assert "Specialist Agents" in reply


def test_coding_agent_still_means_mcp():
    assert docs._topic_key("coding agent") == "mcp"
