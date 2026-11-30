"""The turn's reply ends with a correction when it names what no tool reported.

Both paths: the streamed reply gets the correction as its last text, the
one-shot reply ends with it, and the saved history keeps it. Tool results reach
the check through the callback that sees every tool, the experts' included.
"""

from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk

from tests.unit.core.test_client_stream_narrator_boundary import (
    _collect_events,
    _events_of_type,
    _make_client,
)

SAVE_REPLY = (
    "**File**: {root}/.lobster_workspace/data/pbmc_hv.h5ad\n"
    "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`, version 1.\n"
)
INVENTED = "Saved! Catalog: `Transform(id='ywHYMrjdP7GQ0000', name='Load data')`"


def _text_chunk(text, msg_id="sup-1"):
    chunk = AIMessageChunk(content=text, id=msg_id)
    return ((), "messages", (chunk, {"langgraph_node": "agent"}))


def _run_tools(client, root):
    """A handoff whose expert ran save_modality, as the callbacks see it."""
    tracker = client.token_tracker
    handoff, save = uuid4(), uuid4()
    tracker.on_tool_start({"name": "handoff_to_data_expert_agent"}, "", run_id=handoff)
    tracker.on_tool_start({"name": "save_modality"}, "", run_id=save)
    # the save reports itself through the data manager, as the service does
    client.data_manager.reply_facts.add_save(
        ".lobster_workspace/data/pbmc_hv.h5ad",
        "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`, version 1.",
    )
    tracker.on_tool_end(SAVE_REPLY.format(root=root), run_id=save)
    tracker.on_tool_end("Done: saved to data/pbmc_hv.h5ad.", run_id=handoff)


def test_the_streamed_reply_ends_with_the_correction(tmp_path):
    client = _make_client(tmp_path, [_text_chunk(INVENTED)])
    _run_tools(client, tmp_path)
    events = _collect_events(client)

    complete = _events_of_type(events, "complete")[0]
    assert complete["response"].startswith(INVENTED)
    note = complete["response"][len(INVENTED) :]
    assert "ywHYMrjdP7GQ0000" in note and "**Catalog**: recorded as" in note
    deltas = "".join(e["delta"] for e in _events_of_type(events, "content_delta"))
    assert deltas.endswith(note)
    assert client.messages[-1].content.endswith(note)


def test_the_one_shot_reply_ends_with_the_correction(tmp_path):
    client = _make_client(tmp_path, [])
    _run_tools(client, tmp_path)
    text = client._extract_response(
        [{"supervisor": {"messages": [AIMessage(content=INVENTED)]}}]
    )
    assert text.startswith(INVENTED)
    assert "ywHYMrjdP7GQ0000" in text[len(INVENTED) :]


def test_a_reply_that_matches_the_tools_is_unchanged(tmp_path):
    reply = "Saved to `.lobster_workspace/data/pbmc_hv.h5ad`."
    client = _make_client(tmp_path, [_text_chunk(reply)])
    _run_tools(client, tmp_path)
    complete = _events_of_type(_collect_events(client), "complete")[0]
    assert complete["response"] == reply
