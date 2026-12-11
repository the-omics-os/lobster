"""The first reply names the agents left out of the graph, once per graph load."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from lobster.agents import graph
from lobster.agents.graph import REASON_FACTORY_RAISED, REASON_NOT_INSTALLED
from lobster.core.client import AgentClient
from lobster.core.exceptions import InferenceRefused
from tests.unit.core.test_client_interrupt import _make_client_with_stream_events

FAILED = {"gone_expert": REASON_NOT_INSTALLED, "raising_expert": REASON_FACTORY_RAISED}


class FakeGraph:
    def __init__(self, events=(), chunks=()):
        self.events = list(events)
        self.chunks = list(chunks)

    def stream(self, input=None, config=None, stream_mode=None, **kwargs):
        if stream_mode == "updates":
            return iter(self.events)
        return iter(self.chunks)

    def get_state(self, config):
        return SimpleNamespace(values={"messages": []})


def _client(failed, graph):
    client = AgentClient.__new__(AgentClient)
    client.graph = graph
    client.messages = []
    client.session_id = "s1"
    client.interactive = True
    client.callbacks = []
    client.claim_verification = None
    client.token_tracker = SimpleNamespace(
        get_latest_cost=lambda: None, handoff_returns=None
    )
    client.data_manager = SimpleNamespace(has_data=lambda: False)
    client.reply_facts = SimpleNamespace(
        start_turn=lambda text: None, correction=lambda text: None
    )
    client._session_context_by_id = {}
    client._session_context_hash = None
    client._save_session_json = lambda: None
    client._thread_message_count = lambda config: 0
    client._new_session_context = lambda: None
    client._verify_response_claims = lambda user_input, result: None
    client._flush_routing_telemetry = lambda: None
    client._extract_response = lambda events: "the answer"
    client._note_graph_loaded(SimpleNamespace(failed_agents=failed))
    return client


def test_first_ordinary_reply_names_the_failed_agents_once():
    client = _client(FAILED, FakeGraph(events=[{"supervisor": {}}]))
    first = client._run_query({"messages": []}, {})
    second = client._run_query({"messages": []}, {})

    assert first["response"].startswith("Agents not in this session:\n")
    assert "gone_expert" in first["response"] and "raising_expert" in first["response"]
    assert first["response"].endswith("the answer")
    assert second["response"] == "the answer"


def test_history_keeps_the_answer_without_the_notice():
    client = _client(FAILED, FakeGraph(events=[{"supervisor": {}}]))
    client._run_query({"messages": []}, {})
    assert [m.content for m in client.messages if isinstance(m, AIMessage)] == [
        "the answer"
    ]


def test_no_failures_leave_the_reply_byte_identical():
    client = _client({}, FakeGraph(events=[{"supervisor": {}}]))
    result = client._run_query({"messages": []}, {})
    assert result["response"] == "the answer"


def test_stream_opens_with_the_notice_and_completes_with_it_once():
    chunk = AIMessageChunk(content="the answer", id="m1")
    graph = FakeGraph(
        chunks=[((), "messages", (chunk, {"langgraph_node": "supervisor"}))]
    )
    client = _client(FAILED, graph)
    events = list(client._stream_query({"messages": []}, {}))

    deltas = [e["delta"] for e in events if e["type"] == "content_delta"]
    complete = [e for e in events if e["type"] == "complete"]
    notice = deltas[0]
    assert notice.startswith("Agents not in this session:\n")
    assert "".join(deltas) == complete[0]["response"]
    assert complete[0]["response"].count("Agents not in this session") == 1
    assert [m.content for m in client.messages if isinstance(m, AIMessage)] == [
        "the answer"
    ]


# -- the remaining cases of the notice matrix, on the existing client fixtures ---

NOTICE_START = "Agents not in this session:"


def _answer_events():
    return [
        (
            (),
            "messages",
            (
                AIMessageChunk(content="the answer", id="m1"),
                {"langgraph_node": "supervisor"},
            ),
        )
    ]


def _history_texts(client):
    return [m.content for m in client.messages]


def test_stream_without_failures_keeps_the_event_shape(tmp_path):
    client = _make_client_with_stream_events(tmp_path, _answer_events())
    events = list(client.query("hi", stream=True))

    assert [e["type"] for e in events] == ["content_delta", "complete"]
    assert set(events[0]) == {"type", "delta", "source", "timestamp"}
    assert set(events[1]) == {
        "type",
        "duration",
        "session_id",
        "token_usage",
        "last_agent",
        "response",
    }
    assert events[0]["delta"] == "the answer"  # byte-identical, no notice prefix
    assert events[1]["response"] == "the answer"


def test_second_streamed_reply_has_no_repeated_notice(tmp_path):
    client = _make_client_with_stream_events(tmp_path, _answer_events())
    client._note_graph_loaded(SimpleNamespace(failed_agents=FAILED))

    first = list(client.query("one", stream=True))
    client.graph.stream.side_effect = None
    client.graph.stream.return_value = iter(_answer_events())
    second = list(client.query("two", stream=True))

    assert NOTICE_START in first[-1]["response"]
    assert NOTICE_START not in second[-1]["response"]
    assert [e["type"] for e in second] == ["content_delta", "complete"]


def test_a_new_graph_load_replaces_the_pending_notice(tmp_path):
    client = _make_client_with_stream_events(tmp_path, _answer_events())
    client._note_graph_loaded(SimpleNamespace(failed_agents=FAILED))
    client._note_graph_loaded(
        SimpleNamespace(failed_agents={"tier_expert": graph.REASON_TIER})
    )
    notice = client._take_agent_notice()
    assert "tier_expert" in notice
    assert "gone_expert" not in notice  # replaced, not appended
    assert client._take_agent_notice() == ""

    client._note_graph_loaded(SimpleNamespace(failed_agents={}))
    assert client._take_agent_notice() == ""


def test_interrupt_with_a_queued_notice_pauses_without_a_complete_event(tmp_path):
    pause = [((), "updates", {"__interrupt__": [SimpleNamespace(value={}, id="q1")]})]
    client = _make_client_with_stream_events(tmp_path, pause)
    client._note_graph_loaded(SimpleNamespace(failed_agents=FAILED))

    events = list(client.query("hi", stream=True))

    assert "complete" not in [e["type"] for e in events]
    assert not any(NOTICE_START in str(m) for m in _history_texts(client))


def test_refusal_with_a_queued_notice_raises_and_persists_nothing(tmp_path):
    client = _make_client_with_stream_events(tmp_path, [])
    client.graph.stream.side_effect = InferenceRefused("context")
    client._note_graph_loaded(SimpleNamespace(failed_agents=FAILED))

    with pytest.raises(InferenceRefused):
        list(client.query("hi", stream=True))
    assert not any(NOTICE_START in str(m) for m in _history_texts(client))


def test_cancel_with_a_queued_notice_emits_no_complete_event(tmp_path):
    cancel_event = threading.Event()
    events = _answer_events() + [
        (
            (),
            "messages",
            (
                AIMessageChunk(content=" more", id="m1"),
                {"langgraph_node": "supervisor"},
            ),
        )
    ]
    client = _make_client_with_stream_events(tmp_path, events)
    client.graph.update_state = Mock()
    client._note_graph_loaded(SimpleNamespace(failed_agents=FAILED))

    seen = []
    for event in client.query("hi", stream=True, cancel_event=cancel_event):
        seen.append(event)
        if event["type"] == "content_delta":
            cancel_event.set()

    assert "complete" not in [e["type"] for e in seen]
    assert not any(NOTICE_START in str(m) for m in _history_texts(client))
