"""A Bedrock stream that fails before any content is retried; one that fails later is not.

A Converse stream can meet a mid-stream provider error (a provider at capacity answers 503
inside the stream). botocore retries only before the stream opens, so the controlled client
now retries the stream itself, but only while no content has been yielded to the caller: a retry
after a partial answer would duplicate tokens the user already saw. The retried stream's own
messageStart is not passed on a second time.

Each retry is a new invocation: it takes a fresh admission and its own usage outcome.
"""

import json
import struct
import time
from uuid import uuid4
from zlib import crc32

import pytest

from lobster.config.inference_context import (
    InferenceContext,
    RequestDescriptor,
    UsageOutcome,
)
from lobster.config.providers.gateway_bedrock_stub import StubBedrockControlClient
from lobster.core.exceptions import InferenceRefused
from tests.unit.config._native_inference_helpers import (
    BEDROCK_MODEL,
    Authorizer,
    HookProbe,
    bedrock_model,
    require_bedrock,
)

pytestmark = pytest.mark.no_auto_config

EVENTS = [
    ("messageStart", {"role": "assistant"}),
    ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "ok"}}),
    ("contentBlockStop", {"contentBlockIndex": 0}),
    ("messageStop", {"stopReason": "end_turn"}),
    (
        "metadata",
        {"usage": {"inputTokens": 4, "outputTokens": 1, "totalTokens": 5}},
    ),
]


def encode_event(kind, payload):
    headers = b""
    for name, value in (
        (":message-type", "event"),
        (":event-type", kind),
        (":content-type", "application/json"),
    ):
        name, value = name.encode(), value.encode()
        headers += (
            bytes([len(name)]) + name + b"\x07" + struct.pack(">H", len(value)) + value
        )
    body = json.dumps(payload).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", crc32(prelude)) + headers + body
    return message + struct.pack(">I", crc32(message))


def encode_error(kind, payload=None):
    """An EventStream exception event; botocore raises EventStreamError for it."""
    headers = b""
    for name, value in (
        (":message-type", "exception"),
        (":exception-type", kind),
        (":content-type", "application/json"),
    ):
        name, value = name.encode(), value.encode()
        headers += (
            bytes([len(name)]) + name + b"\x07" + struct.pack(">H", len(value)) + value
        )
    body = json.dumps(payload or {"message": "synthetic"}).encode()
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", crc32(prelude)) + headers + body
    return message + struct.pack(">I", crc32(message))


class ScriptedProbe(HookProbe):
    """Replies per request from a script: 'ok', 'error:<kind>', 'inband:<kind>',
    'start_then_error:<kind>', 'stop_then_error:<kind>' or 'partial_then_error:<kind>'.
    """

    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def next_payload(self):
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if step == "ok":
            return b"".join(encode_event(kind, value) for kind, value in EVENTS)
        if step.startswith("error:"):
            return encode_error(step.split(":", 1)[1])
        if step.startswith("inband:"):
            return encode_event(step.split(":", 1)[1], {"message": "synthetic"})
        if step.startswith("start_then_error:"):
            start = encode_event(*EVENTS[0])
            return start + encode_error(step.split(":", 1)[1])
        if step.startswith("stop_then_error:"):
            start, stop = encode_event(*EVENTS[0]), encode_event(*EVENTS[3])
            return start + stop + encode_error(step.split(":", 1)[1])
        if step.startswith("partial_then_error:"):
            first = encode_event(
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"text": "partial"}},
            )
            return first + encode_error(step.split(":", 1)[1])
        raise AssertionError(step)


@pytest.fixture
def scripted():
    require_bedrock()
    from botocore.awsrequest import AWSResponse

    from lobster.config.providers.controlled_bedrock_client import (
        ControlledBedrockClient,
        ControlledChatBedrockConverse,
    )
    from tests.unit.config._native_inference_helpers import FakeRawResponse

    holder = {}

    def make(script):
        probe = ScriptedProbe(script)
        holder["probe"] = probe
        model = bedrock_model(probe)
        runtime = model.client
        real_send = runtime._endpoint.http_session.send

        def send(request):
            probe.sent.append(request)
            payload = probe.next_payload()
            return AWSResponse(
                request.url,
                200,
                {"content-type": "application/vnd.amazon.eventstream"},
                FakeRawResponse(payload, probe),
            )

        runtime._endpoint.http_session.send = send
        assert real_send is not send

        context = InferenceContext(
            "bedrock", BEDROCK_MODEL, "synthetic-binding", "version-a", 200000, 137
        )
        authorizer = Authorizer()

        def validate(view):
            assert view.parameters["modelId"] == context.model_id

        def describe(view):
            return RequestDescriptor(
                context.provider,
                context.model_id,
                "test-component",
                context.binding_id,
                context.binding_version,
                str(uuid4()),
                str(uuid4()),
                context.max_output_tokens,
                1024,
                time.time() + 60,
            )

        owner = ControlledBedrockClient(
            client=runtime,
            context=context,
            component="test-component",
            authorizer=authorizer,
            validate_request=validate,
            describe_request=describe,
        )
        wrapped = ControlledChatBedrockConverse(
            model_id=BEDROCK_MODEL,
            max_tokens=context.max_output_tokens,
            client=owner,
            bedrock_client=StubBedrockControlClient(),
            cache=False,
        )
        holder.update(owner=owner, authorizer=authorizer, model=wrapped, probe=probe)
        return holder

    yield make
    if "owner" in holder:
        holder["owner"].close()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    from lobster.config.providers import controlled_bedrock_client as module

    monkeypatch.setattr(module, "_retry_sleep", lambda attempt: 0.0, raising=False)


def test_a_503_before_content_is_retried_and_succeeds(scripted):
    state = scripted(["error:serviceUnavailableException", "ok"])
    chunks = list(state["model"].stream("hello"))

    assert any("ok" in str(chunk.content) for chunk in chunks)
    assert len(state["probe"].sent) == 2
    outcomes = [pair[1] for pair in state["authorizer"].outcomes]
    assert [outcome.outcome for outcome in outcomes] == ["failed", "completed"]


def test_a_503_after_content_is_not_retried(scripted):
    state = scripted(["partial_then_error:serviceUnavailableException"])
    with pytest.raises(InferenceRefused):
        list(state["model"].stream("hello"))

    assert len(state["probe"].sent) == 1
    assert len(state["authorizer"].outcomes) == 1


def test_three_503s_give_the_same_error_as_today(scripted):
    state = scripted(["error:serviceUnavailableException"])
    with pytest.raises(InferenceRefused):
        list(state["model"].stream("hello"))

    assert len(state["probe"].sent) == 3
    assert all(pair[1].outcome == "failed" for pair in state["authorizer"].outcomes)


def test_usage_is_recorded_per_attempt(scripted):
    state = scripted(["error:throttlingException", "ok"])
    list(state["model"].stream("hello"))

    outcomes = [pair[1] for pair in state["authorizer"].outcomes]
    assert len(outcomes) == 2
    failed, completed = outcomes
    assert failed.outcome == "failed"
    assert completed.outcome == "completed"
    assert dict(completed.raw_usage)["inputTokens"] == 4
    assert isinstance(completed, UsageOutcome)


def test_a_retry_resends_the_same_request_byte_for_byte(scripted):
    """Token-cost rule: a retry adds nothing to the request, so the prompt cache still matches.

    The body of the retried request is byte-identical to the first attempt and to the body a
    single unretried call sends: no extra message, no extra tool, no reordered history.
    """
    baseline = scripted(["ok"])
    list(baseline["model"].stream("hello"))
    unretried = baseline["probe"].sent[0].body

    state = scripted(["error:serviceUnavailableException", "ok"])
    list(state["model"].stream("hello"))

    bodies = [request.body for request in state["probe"].sent]
    assert len(bodies) == 2
    assert bodies[0] == bodies[1] == unretried
    payload = json.loads(bodies[1])
    assert [message["role"] for message in payload["messages"]] == ["user"]


def test_a_non_retryable_stream_error_is_not_retried(scripted):
    state = scripted(["error:validationException"])
    with pytest.raises(InferenceRefused):
        list(state["model"].stream("hello"))

    assert len(state["probe"].sent) == 1


def _open(state):
    return state["owner"].converse_stream(
        modelId=BEDROCK_MODEL,
        messages=[{"role": "user", "content": [{"text": "hello"}]}],
        inferenceConfig={"maxTokens": 137},
    )["stream"]


def _outcomes(state):
    return [pair[1].outcome for pair in state["authorizer"].outcomes]


def test_a_retry_after_message_start_yields_one_message_start(scripted):
    """A stream that failed after its messageStart is retried; the caller sees one start."""
    state = scripted(["start_then_error:serviceUnavailableException", "ok"])
    kinds = [next(iter(event)) for event in _open(state)]

    assert len(state["probe"].sent) == 2
    assert kinds == [kind for kind, _ in EVENTS]


def test_a_503_after_message_stop_is_not_retried(scripted):
    """Any event past messageStart was already passed on; a retry would repeat it."""
    state = scripted(["stop_then_error:serviceUnavailableException", "ok"])
    with pytest.raises(InferenceRefused):
        list(_open(state))

    assert len(state["probe"].sent) == 1
    assert _outcomes(state) == ["failed"]


def test_an_in_band_exception_event_finalizes_the_attempt(scripted):
    state = scripted(["inband:internalServerException"])
    with pytest.raises(InferenceRefused):
        list(_open(state))

    assert _outcomes(state) == ["failed"]


def test_a_request_refused_after_admission_is_finalized_as_refused(scripted):
    state = scripted(["ok"])

    def refuse(request, **kwargs):
        raise InferenceRefused("context")

    state["owner"].meta.events.register("before-send.bedrock-runtime.*", refuse)
    with pytest.raises(InferenceRefused):
        _open(state)

    assert _outcomes(state) == ["refused"]


def test_a_stream_is_registered_while_its_call_still_counts_as_active(scripted):
    """owner.close() refuses while a call is active, so it cannot miss a new stream."""
    state = scripted(["ok"])
    owner = state["owner"]
    active_at_add = []

    class Recording(set):
        def add(self, item):
            active_at_add.append(owner._active)
            super().add(item)

    owner._streams = Recording()
    list(_open(state))

    assert active_at_add == [1]


def test_closing_during_the_retry_wait_sends_no_new_request(scripted, monkeypatch):
    from lobster.config.providers import controlled_bedrock_client as module

    state = scripted(["error:serviceUnavailableException", "ok"])
    stream = _open(state)
    monkeypatch.setattr(module, "_retry_sleep", lambda index: stream.close() or 0.0)

    assert list(stream) == []
    assert len(state["probe"].sent) == 1
    assert _outcomes(state) == ["failed"]


def test_closing_while_the_retry_is_sent_cancels_the_new_attempt(scripted):
    state = scripted(["error:serviceUnavailableException", "ok"])
    stream = _open(state)

    def close_on_retry(request, **kwargs):
        if len(state["authorizer"].descriptors) == 2:
            stream.close()

    state["owner"].meta.events.register("before-send.bedrock-runtime.*", close_on_retry)

    assert list(stream) == []
    assert len(state["probe"].sent) == 2
    assert _outcomes(state) == ["failed", "cancelled"]
    assert not state["owner"]._streams
