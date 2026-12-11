"""The first reply names the agents left out of the graph, once per graph load."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk

from lobster.agents.graph import REASON_FACTORY_RAISED, REASON_NOT_INSTALLED
from lobster.core.client import AgentClient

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
