"""``read_lobster_docs``: the supervisor reads Lobster's own documentation.

Asked about Lobster itself (LaminDB, the MCP server, projects, setup), the
supervisor used to answer from memory and said that shipped features were not
supported. This tool gives it the docs of the installed version.

The topics are sections of the ``lobster-use`` skill that ships in the wheel
(``lobster/skills/lobster-use/references``): offline, and always about the
version that is running. A topic the skill does not cover falls back to the
public docs (``mcp_docs``), marked as possibly describing another version.

The description is fixed bytes and nothing is read at import, so the tool list
stays the same on every request (prompt cache). A reply is at most
``PAGE_CHARS`` characters, because it stays in the conversation.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.tools import tool

from lobster.tools._async_compat import enable_sync_fallback

TOOL_NAME = "read_lobster_docs"
PAGE_CHARS = 6000
BODY_CHARS = PAGE_CHARS - 400  # room for the title and the public-docs note
REFERENCES = (
    Path(__file__).resolve().parents[1] / "skills" / "lobster-use" / "references"
)

# topic -> (reference file, "## " heading it starts with, or None for the file)
TOPICS: Dict[str, Tuple[str, Optional[str]]] = {
    "cloud": ("cloud-session-quickstart.md", None),
    "code-cost-failure": ("code-cost-failure.md", None),
    "commands": ("cli-reference.md", None),
    "experts": ("experts.md", None),
    "figures": ("figures.md", None),
    "install": ("projects-mcp-replay.md", "## Install"),
    "lamindb": ("projects-mcp-replay.md", "## Optional LaminDB catalog"),
    "mcp": ("projects-mcp-replay.md", "## MCP server"),
    "projects": ("projects-mcp-replay.md", "## Projects"),
    "replay": ("projects-mcp-replay.md", "## Verify an exported notebook"),
    "saves": ("local-analysis-and-saves.md", None),
    "setup": ("local-setup-omics-os.md", None),
}

# Free-text topics: the first entry with a word found in the topic wins, so
# the narrower topics come first ("install lamindb" is about LaminDB).
ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("lamindb", ("lamin", "catalog")),
    ("mcp", ("mcp", "coding agent", "claude code", "codex", "cursor")),
    ("experts", ("expert", "agent", "specialist")),
    ("replay", ("replay", "verify", "reproduc")),
    ("projects", ("project", "workspace")),
    ("figures", ("figure", "plot")),
    ("cloud", ("cloud session", "npm")),
    ("setup", ("setup", "set up", "provider", "api key", "omics-os account")),
    ("saves", ("save", "session history")),
    ("code-cost-failure", ("cost", "custom code", "export", "fail", "error")),
    ("install", ("install", "upgrade", "skill")),
    ("commands", ("command", "cli", "chat", "query", "flag")),
)

FALLBACK_NOTE = (
    "Public docs at docs.omics-os.com; they may describe a different Lobster "
    "version than the one installed here."
)

DESCRIPTION = (
    "Read the documentation of Lobster AI itself, for the version installed "
    "here. Use it for any question about Lobster: its features, setup, "
    "commands and integrations. Topics: " + ", ".join(sorted(TOPICS)) + ". "
    "Without a topic it lists them. Another topic searches the public docs. "
    "Long texts come in pages: pass page=2 and so on."
)


def _topic_key(topic: str) -> Optional[str]:
    text = " ".join(re.findall(r"[a-z0-9-]+", topic.lower()))
    if text in TOPICS:
        return text
    for key, words in ALIASES:
        if any(word in text for word in words):
            return key
    return None


def _section(text: str, heading: Optional[str]) -> str:
    if heading is None:
        return text
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end]).strip()


def _pages(text: str) -> List[str]:
    """Split at line ends into pages of at most BODY_CHARS characters."""
    pages, current = [], ""
    for line in text.splitlines(keepends=True):
        while len(current) + len(line) > BODY_CHARS and len(line) > BODY_CHARS:
            cut = BODY_CHARS - len(current)  # one overlong line: hard cut
            pages.append(current + line[:cut])
            line, current = line[cut:], ""
        if len(current) + len(line) > BODY_CHARS:
            pages.append(current)
            current = ""
        current += line
    return [p for p in pages + [current] if p] or [""]


def _framed(title: str, text: str, page: int) -> str:
    pages = _pages(text)
    if page > len(pages):
        return f"{title} has {len(pages)} page(s); there is no page {page}."
    head = f"{title} (page {page} of {len(pages)})" if len(pages) > 1 else title
    return f"{head}\n\n{pages[page - 1]}"


def _topic_list() -> str:
    lines = ["Lobster documentation topics (pass one as topic):"]
    lines += [f"- {key}" for key in sorted(TOPICS)]
    return "\n".join(lines)


def _public_docs(topic: str, page: int) -> str:
    from lobster.cli_internal import mcp_docs

    try:
        found = mcp_docs.search(topic, limit=1)["results"]
        if not found:
            return (
                f"Nothing about {topic!r} in Lobster's docs. Topics: "
                + ", ".join(sorted(TOPICS))
                + "."
            )
        doc = mcp_docs.read(found[0]["slug"])
    except Exception as e:  # offline, a bad page: one line, never a raise
        return f"Could not read the public docs for {topic!r}: {str(e)[:200]}"
    title = f"{doc['title']} ({doc['source_url']})"
    body = _framed(title, doc["text"], page)
    return f"{FALLBACK_NOTE} {mcp_docs.NOTICE}\n\n{body}"


def read_docs(topic: Optional[str] = None, page: int = 1) -> str:
    """The tool's reply: the topic list, a bundled section or the public docs."""
    if page < 1:
        return "page must be 1 or more."
    if not topic or not topic.strip():
        return _topic_list()
    key = _topic_key(topic)
    if key is None:
        return _public_docs(topic.strip(), page)
    name, heading = TOPICS[key]
    try:
        text = _section((REFERENCES / name).read_text(encoding="utf-8"), heading)
    except (OSError, StopIteration):  # a trimmed install: try the public docs
        return _public_docs(topic.strip(), page)
    return _framed(f"Lobster docs: {key}", text, page)


def create_lobster_docs_tool():
    """The supervisor's ``read_lobster_docs`` tool (UTILITY, read-only)."""

    @tool(TOOL_NAME, description=DESCRIPTION)
    async def read_lobster_docs(topic: Optional[str] = None, page: int = 1) -> str:
        # A coroutine: the public-docs fallback can wait on the network, and
        # sync supervisor tools hold the process tool lock (graph.py).
        return await asyncio.to_thread(read_docs, topic, page)

    read_lobster_docs.metadata = {"categories": ["UTILITY"], "provenance": False}
    read_lobster_docs.tags = ["UTILITY"]
    return enable_sync_fallback(read_lobster_docs)
