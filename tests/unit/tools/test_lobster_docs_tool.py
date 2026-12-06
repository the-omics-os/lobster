"""``read_lobster_docs``: the supervisor reads the docs of the installed Lobster."""

import asyncio
import hashlib

import pytest

from lobster.agents import graph
from lobster.cli_internal import mcp_docs
from lobster.tools import lobster_docs_tool as docs
from lobster.tools.lobster_docs_tool import create_lobster_docs_tool

# The description goes into the supervisor's tool list on every request: a
# change must be deliberate (token-cost rule 10). Update the hash with care.
DESCRIPTION_SHA256 = "a4c85e6bd6d9dda88b2118d5afd045d4298dfb0c6a02da65904bcaf99b88eb98"


def read(**args):
    return create_lobster_docs_tool().invoke(args)


def test_the_description_is_pinned_and_names_every_topic():
    tool = create_lobster_docs_tool()
    assert tool.name == "read_lobster_docs"
    assert tool.description == docs.DESCRIPTION
    assert hashlib.sha256(docs.DESCRIPTION.encode()).hexdigest() == DESCRIPTION_SHA256
    assert all(key in docs.DESCRIPTION for key in docs.TOPICS)


def test_without_a_topic_it_lists_the_topics():
    reply = read()
    assert reply.splitlines()[1:] == [f"- {key}" for key in sorted(docs.TOPICS)]
    assert len(reply) < 1000


@pytest.mark.parametrize(
    "topic",
    ["lamindb", "are we supporting laminDB?", "How do I turn on the Lamin catalog"],
)
def test_a_lamindb_question_gets_the_shipped_lamindb_section(topic):
    reply = read(topic=topic)
    assert reply.startswith("Lobster docs: lamindb")
    assert "## Optional LaminDB catalog" in reply
    assert "lobster lamin init" in reply and "LOBSTER_LAMIN=1" in reply
    assert "## Verify an exported notebook" not in reply  # one section only


@pytest.mark.parametrize("key", sorted(docs.TOPICS))
def test_every_topic_is_shipped_and_every_page_fits(key, monkeypatch):
    monkeypatch.setattr(docs, "_public_docs", lambda *a: pytest.fail("not shipped"))
    for page in range(1, 20):
        reply = read(topic=key, page=page)
        if "no page" in reply:
            break
        assert reply.startswith(f"Lobster docs: {key}")
        assert len(reply) <= docs.PAGE_CHARS
    assert page > 1


def test_another_topic_reads_the_public_docs_marked_as_such(monkeypatch):
    monkeypatch.setattr(
        mcp_docs, "search", lambda q, limit: {"results": [{"slug": "guides/x"}]}
    )
    monkeypatch.setattr(
        mcp_docs,
        "read",
        lambda slug: {
            "title": "X",
            "source_url": "https://docs.omics-os.com/raw/docs/guides/x.md",
            "text": "line\n" * 3000,
        },
    )
    reply = read(topic="spatial transcriptomics")
    assert reply.startswith(docs.FALLBACK_NOTE)
    assert mcp_docs.NOTICE in reply
    assert len(reply) <= docs.PAGE_CHARS


def test_unreadable_public_docs_give_one_line(monkeypatch):
    def offline(q, limit):
        raise mcp_docs.DocsError("Could not reach https://docs.omics-os.com.")

    monkeypatch.setattr(mcp_docs, "search", offline)
    reply = read(topic="spatial transcriptomics")
    assert "\n" not in reply and reply.startswith("Could not read the public docs")


def test_it_runs_as_a_coroutine_off_the_tool_lock():
    tool = create_lobster_docs_tool()
    assert tool.coroutine is not None
    reply = asyncio.run(tool.ainvoke({"topic": "mcp"}))
    assert reply.startswith("Lobster docs: mcp")


def test_it_is_a_utility_and_runs_before_a_plan_is_answered():
    tool = create_lobster_docs_tool()
    assert tool.metadata == {"categories": ["UTILITY"], "provenance": False}
    assert tool.tags == ["UTILITY"]
    assert tool.name in graph.PLAN_FIRST_TOOLS
