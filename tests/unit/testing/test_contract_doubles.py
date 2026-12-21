"""The kit's doubles: socket guard, recorded HTTP, fake model, fake vector service."""

import contextlib
import socket
import urllib.request

import pytest

from lobster.testing import contract_doubles as doubles
from lobster.testing.contract_doubles import RecordedResponse

GOOD = RecordedResponse(r"example\.org/api", b'{"rows": [1, 2, 3]}')


@pytest.fixture
def isolated(monkeypatch):
    with contextlib.ExitStack() as stack:

        def start(model_replies=(), served=()):
            iso = stack.enter_context(doubles.isolate(monkeypatch, served=served))
            iso.reset(model_replies)
            return iso

        yield start


def test_the_socket_guard_blocks_localhost_and_name_lookups(isolated):
    iso = isolated()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(doubles.NetworkBlockedError):
            sock.connect(("127.0.0.1", 11434))
    finally:
        sock.close()
    with pytest.raises(doubles.NetworkBlockedError):
        socket.getaddrinfo("example.org", 443)
    assert len(iso.problems()) == 2
    assert "127.0.0.1" in iso.problems()[0] and "during the call" in iso.problems()[0]


def test_a_socketpair_built_over_loopback_is_allowed(isolated, monkeypatch):
    """Windows has no native socketpair: Python connects two loopback sockets,
    and asyncio's event loop needs the pair. Other connects stay blocked."""
    monkeypatch.setattr(socket, "socketpair", socket._fallback_socketpair)
    iso = isolated()
    left, right = socket.socketpair()
    try:
        assert left.family == socket.AF_INET
        left.sendall(b"x")
        assert right.recv(1) == b"x"
    finally:
        left.close()
        right.close()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(doubles.NetworkBlockedError):
            sock.connect(("127.0.0.1", 11434))
    finally:
        sock.close()
    assert len(iso.problems()) == 1


def test_every_http_client_answers_from_the_recording(isolated):
    import httpx
    import requests

    iso = isolated(served=doubles.serve([GOOD], "recorded"))
    assert requests.get("https://example.org/api?x=1").json() == {"rows": [1, 2, 3]}  # nosec B113 # requests is replaced by a test double here
    assert httpx.get("https://example.org/api").json() == {"rows": [1, 2, 3]}
    with urllib.request.urlopen("https://example.org/api") as fh:  # nosec B310 # urlopen is replaced by a test double here
        assert fh.read() == b'{"rows": [1, 2, 3]}'
    assert iso.problems() == []
    with pytest.raises(doubles.NetworkBlockedError):
        requests.get("https://other.org/")  # nosec B113 # requests is replaced by a test double here
    assert iso.problems() == [
        "tried to reach the network: unrecorded request https://other.org/ (during the call)"
    ]


def test_the_bad_variants_are_derived_from_the_recording(isolated):
    import requests

    isolated(served=doubles.serve([GOOD], "html"))
    page = requests.get("https://example.org/api")  # nosec B113 # requests is replaced by a test double here
    assert page.status_code == 200 and page.text.startswith("<!DOCTYPE html>")


def test_the_cut_and_rate_limited_variants(monkeypatch):
    import urllib.error

    import requests

    (cut,) = doubles.serve([GOOD], "cut")
    assert cut.body == GOOD.load()[: len(GOOD.load()) // 2]
    with doubles.isolate(monkeypatch, served=doubles.serve([GOOD], "rate_limited")):
        assert requests.get("https://example.org/api").status_code == 429  # nosec B113 # requests is replaced by a test double here
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen("https://example.org/api")  # nosec B310 # urlopen is replaced by a test double here
        assert caught.value.code == 429


def test_replace_function_is_the_escape_for_other_clients(monkeypatch):
    import json

    response = RecordedResponse("unused", '{"a": 1}')
    doubles.replace_function(monkeypatch, "json.loads", response, "recorded")
    assert json.loads("anything") == '{"a": 1}'
    doubles.replace_function(monkeypatch, "json.loads", response, "rate_limited")
    with pytest.raises(ConnectionError, match="429"):
        json.loads("anything")


def test_the_fake_model_counts_calls_exactly(isolated):
    from lobster.config import llm_factory

    iso = isolated(model_replies=("first", "second"))
    model = llm_factory.create_llm("any_agent", {})
    assert model.invoke("hi").content == "first"
    assert iso.problems() == ["left 1 of 2 model_replies unused"]
    assert model.invoke("again").content == "second"
    assert iso.problems() == []
    with pytest.raises(doubles.FakeModelExhausted):
        model.invoke("more")
    assert iso.problems() == [
        "called the model 3 time(s) but the case gives 2 model_replies"
    ]
    iso.reset()
    with pytest.raises(doubles.FakeModelExhausted):
        model.invoke("none given")
    assert iso.problems() == ["called the model 1 time(s): give model_replies"]


def test_the_fake_vector_service_ranks_by_word_overlap(monkeypatch):
    terms = {
        "uberon": [("liver", "UBERON:0002107"), ("heart left ventricle", "UBERON:1")]
    }
    try:
        import lobster.vector.service  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            doubles.fake_vector_service(terms)
        return
    from lobster.core.component_registry import component_registry

    service = doubles.use_fake_vector_service(monkeypatch, terms)
    from lobster.vector.service import VectorSearchService

    assert VectorSearchService is service
    assert component_registry.get_service("vector_search") is service
    matches = VectorSearchService().match_ontology("left heart", "tissue", k=2)
    assert [m.ontology_id for m in matches] == ["UBERON:1", "UBERON:0002107"]
    assert matches[0].score > matches[1].score == 0.0
