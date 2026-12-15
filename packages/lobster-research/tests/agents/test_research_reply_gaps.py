"""research_agent says what it could not get: a paper it could not read, an author
list the record does not have."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.tools.providers.abstract_provider import AbstractProvider

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


def _publication(authors):
    return SimpleNamespace(
        title="Single-cell atlas of the lung",
        uid="35042229",
        journal="Nature",
        published="2022",
        doi=None,
        pmid="35042229",
        authors=authors,
        keywords=[],
        abstract="We profile 40,000 cells.",
    )


def _abstract_reply(tmp_path, authors):
    with patch.object(
        AbstractProvider, "get_abstract", lambda self, i: _publication(authors)
    ):
        with agent_tools(DataManagerV2(workspace_path=tmp_path)) as tools:
            return call(tools["fast_abstract_search"], identifier="PMID:35042229")[0]


def test_an_abstract_without_authors_says_they_are_missing(tmp_path):
    reply = _abstract_reply(tmp_path, [])
    assert "**Authors:** not in the PubMed record" in reply


def test_an_abstract_lists_its_authors(tmp_path):
    reply = _abstract_reply(tmp_path, ["Smith J", "Doe JA"])
    assert "**Authors:** Smith J, Doe JA" in reply


def test_the_prompt_asks_for_every_failed_read():
    from lobster.agents.research.prompts import create_research_agent_prompt

    text = " ".join(create_research_agent_prompt().split())
    assert (
        "failed_reads=[identifier:reason,...] lists every read_full_publication or "
        "extract_methods call that did not finish" in text
    )
    assert "summarise that paper from its abstract only and say so" in text
