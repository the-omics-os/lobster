"""Test doubles of the contract kit: no network, no real model, recorded replies.

Every case of :mod:`lobster.testing.contract_kit` runs inside :func:`isolate`:

- a socket guard: an IPv4 or IPv6 connection, localhost included, or a name
  lookup is recorded and refused with :class:`NetworkBlockedError`;
- recorded HTTP: ``requests``, ``httpx`` and ``urllib`` answer from the case's
  :class:`RecordedResponse` list; any other request is recorded and refused;
- a fake chat model: ``LLMFactory.create_llm`` returns a model that answers
  from the case's ``model_replies`` and counts every call.

:func:`use_fake_vector_service` replaces ``VectorSearchService`` with a
deterministic word-overlap ranker over a small term table.
"""

from __future__ import annotations

import http
import io
import os
import re
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple, Union
from unittest.mock import NonCallableMock

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from lobster.config import llm_factory

# The module-level create_llm, taken at import before any test's mock is in
# place; what a swapped mock is replaced with on undo.
_REAL_CREATE_LLM = (
    None
    if isinstance(llm_factory.create_llm, NonCallableMock)
    else llm_factory.create_llm
)
_FACTORY_CREATE_LLM = llm_factory.LLMFactory.__dict__.get("create_llm")
_REAL_FACTORY_CREATE_LLM = (
    None if isinstance(_FACTORY_CREATE_LLM, NonCallableMock) else _FACTORY_CREATE_LLM
)

__all__ = [
    "MAX_RECORDED_BYTES",
    "Isolation",
    "ModelLedger",
    "NetworkBlockedError",
    "RecordedResponse",
    "SocketGuard",
    "fake_vector_service",
    "isolate",
    "use_fake_vector_service",
]

#: Largest recorded body a case may carry (keep fixtures small and reviewable).
MAX_RECORDED_BYTES = 64 * 1024

_HTML_BODY = (
    b"<!DOCTYPE html><html><head><title>503 Service Unavailable</title></head>"
    b"<body><h1>Service Unavailable</h1><p>Please try again later.</p></body></html>"
)


class NetworkBlockedError(ConnectionError):
    """A case reached for the network; the kit records it and fails the case."""


class FakeModelExhausted(RuntimeError):
    """The tool called the model more often than the case gave replies."""


class SocketGuard:
    """Refuse and record every IP connection and name lookup, except the
    loopback connect inside ``socket.socketpair``."""

    def __init__(self) -> None:
        self.attempts: List[str] = []
        self.phase = "building the agent"

    def block(self, what: str):
        self.attempts.append(f"{what} ({self.phase})")
        raise NetworkBlockedError(f"contract kit: network blocked: {what}")

    def install(self, mp) -> None:
        import socket

        guard = self
        ip_families = (socket.AF_INET, socket.AF_INET6)
        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex

        def connect_ex(sock, address):
            if sock.family in ip_families:
                guard.block(f"connect {address!r}")
            return real_connect_ex(sock, address)

        def getaddrinfo(host, *args, **kwargs):
            guard.block(f"resolve {host!r}")

        # Without a native socketpair (Windows) Python builds one from a loopback
        # listener and a connect to it; asyncio's event loop needs one. That
        # connect stays on the machine, so it alone is let through.
        real_socketpair = socket.socketpair
        pairing = threading.local()

        def socketpair(*args, **kwargs):
            pairing.active = True
            try:
                return real_socketpair(*args, **kwargs)
            finally:
                pairing.active = False

        def connect(sock, address):
            if sock.family in ip_families and not getattr(pairing, "active", False):
                guard.block(f"connect {address!r}")
            return real_connect(sock, address)

        mp.setattr(socket, "socketpair", socketpair)
        mp.setattr(socket.socket, "connect", connect)
        mp.setattr(socket.socket, "connect_ex", connect_ex)
        mp.setattr(socket, "getaddrinfo", getaddrinfo)


@dataclass(frozen=True)
class RecordedResponse:
    """One recorded reply: ``url`` is a regular expression searched in the URL.

    ``body`` is bytes, text, or the path of a file (at most
    :data:`MAX_RECORDED_BYTES`; keep files under ``tests/fixtures/recorded/``).
    """

    url: str
    body: Union[bytes, str, "os.PathLike[str]"]
    status: int = 200
    content_type: str = "application/json"

    def load(self) -> bytes:
        if isinstance(self.body, bytes):
            return self.body
        if isinstance(self.body, str):
            return self.body.encode("utf-8")
        with open(self.body, "rb") as fh:
            return fh.read()


@dataclass(frozen=True)
class _Served:
    url: str
    status: int
    content_type: str
    body: bytes
    headers: Tuple[Tuple[str, str], ...] = ()

    @property
    def reason(self) -> str:
        try:
            return http.HTTPStatus(self.status).phrase
        except ValueError:
            return ""

    def header_map(self) -> Dict[str, str]:
        return {"Content-Type": self.content_type, **dict(self.headers)}


#: The variants every recorded case runs: the good body and three bad ones.
VARIANTS = ("recorded", "html", "cut", "rate_limited")


def serve(responses: Sequence[RecordedResponse], variant: str) -> List[_Served]:
    """The replies of one variant: the recorded body, an HTML error page, the
    body cut in half, or a 429."""
    out = []
    for response in responses:
        body = response.load()
        if variant == "html":
            out.append(_Served(response.url, 200, "text/html", _HTML_BODY))
        elif variant == "cut":
            out.append(
                _Served(
                    response.url,
                    response.status,
                    response.content_type,
                    body[: len(body) // 2],
                )
            )
        elif variant == "rate_limited":
            out.append(
                _Served(
                    response.url,
                    429,
                    "text/plain",
                    b"Too Many Requests",
                    (("Retry-After", "60"),),
                )
            )
        else:
            out.append(
                _Served(response.url, response.status, response.content_type, body)
            )
    return out


class RecordedHTTP:
    """Answer ``requests``, ``httpx`` and ``urllib`` from recorded replies."""

    def __init__(self, guard: SocketGuard, served: Sequence[_Served] = ()) -> None:
        self.guard = guard
        self.served = list(served)
        self.requests: List[str] = []

    def match(self, url: str) -> _Served:
        for served in self.served:
            if re.search(served.url, url):
                self.requests.append(url)
                return served
        self.guard.block(f"unrecorded request {url}")

    def install(self, mp) -> None:
        self._install_urllib(mp)
        try:
            import requests  # noqa: F401
        except ImportError:
            pass
        else:
            self._install_requests(mp)
        try:
            import httpx  # noqa: F401
        except ImportError:
            pass
        else:
            self._install_httpx(mp)

    def _install_requests(self, mp) -> None:
        import requests
        from requests.adapters import HTTPAdapter
        from requests.structures import CaseInsensitiveDict

        recorded = self

        def send(adapter, request, **kwargs):
            served = recorded.match(request.url)
            response = requests.Response()
            response.status_code = served.status
            response.reason = served.reason
            response.headers = CaseInsensitiveDict(served.header_map())
            response.encoding = requests.utils.get_encoding_from_headers(
                response.headers
            )
            response._content = served.body
            response._content_consumed = True
            response.raw = io.BytesIO(served.body)
            response.url = request.url
            response.request = request
            response.connection = adapter
            return response

        mp.setattr(HTTPAdapter, "send", send)

    def _install_httpx(self, mp) -> None:
        import httpx

        recorded = self

        def respond(request):
            served = recorded.match(str(request.url))
            return httpx.Response(
                served.status,
                headers=served.header_map(),
                content=served.body,
                request=request,
            )

        def handle_request(transport, request):
            return respond(request)

        async def handle_async_request(transport, request):
            return respond(request)

        mp.setattr(httpx.HTTPTransport, "handle_request", handle_request)
        mp.setattr(
            httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request
        )

    def _install_urllib(self, mp) -> None:
        import email.message
        import urllib.error
        import urllib.request
        import urllib.response

        recorded = self

        def open_(director, fullurl, data=None, timeout=None):
            url = fullurl if isinstance(fullurl, str) else fullurl.full_url
            served = recorded.match(url)
            headers = email.message.Message()
            for key, value in served.header_map().items():
                headers[key] = value
            if served.status >= 400:
                raise urllib.error.HTTPError(
                    url, served.status, served.reason, headers, io.BytesIO(served.body)
                )
            return urllib.response.addinfourl(
                io.BytesIO(served.body), headers, url, served.status
            )

        mp.setattr(urllib.request.OpenerDirector, "open", open_)


def replace_function(mp, dotted: str, response: RecordedResponse, variant: str) -> None:
    """Escape for clients the HTTP patches do not reach (ftplib, GEOparse,
    pysradb, Entrez): the function at ``dotted`` returns the variant's body, as
    text when the recorded body is text; the 429 variant raises
    ``ConnectionError``."""
    (served,) = serve([response], variant)
    as_text = isinstance(response.body, str)

    def recorded(*args, **kwargs):
        if served.status >= 400:
            raise ConnectionError(f"HTTP {served.status} {served.reason}")
        return served.body.decode("utf-8", "replace") if as_text else served.body

    mp.setattr(dotted, recorded)


class ModelLedger:
    """Replies of the fake model and the count of calls made to it."""

    def __init__(self, replies: Sequence[Any] = ()) -> None:
        self.replies = list(replies)
        self.calls = 0

    def take(self) -> Any:
        self.calls += 1
        if self.calls > len(self.replies):
            raise FakeModelExhausted(
                f"contract kit: model call {self.calls} but the case gives "
                f"{len(self.replies)} model_replies"
            )
        return self.replies[self.calls - 1]

    def problems(self) -> List[str]:
        given = len(self.replies)
        if self.calls > given:
            if not given:
                return [f"called the model {self.calls} time(s): give model_replies"]
            return [
                f"called the model {self.calls} time(s) but the case gives "
                f"{given} model_replies"
            ]
        if self.calls < given:
            return [f"left {given - self.calls} of {given} model_replies unused"]
        return []


class KitChatModel(GenericFakeChatModel):
    """Chat model that answers from a :class:`ModelLedger`."""

    ledger: Any = None

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self.ledger.take()
        message = AIMessage(content=reply) if isinstance(reply, str) else reply
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        return self


def install_fake_models(mp, replies: Sequence[Any] = ()) -> ModelLedger:
    """Every ``create_llm`` returns a :class:`KitChatModel` on one shared ledger.

    The patch point is ``LLMFactory.create_llm``: the module-level
    ``create_llm`` that factories import by name delegates to it. A test mock
    of that module-level function (a conftest's ``Mock``, also where a module
    imported it by name) is set aside for the case, or it would answer instead
    of the ledger.
    """
    import sys
    from types import ModuleType
    from unittest.mock import NonCallableMock

    from lobster.config.llm_factory import LLMFactory

    ledger = ModelLedger(replies)

    def create_llm(cls, *args, **kwargs):
        return KitChatModel(messages=iter(()), ledger=ledger)

    def delegate(*args, **kwargs):
        return LLMFactory.create_llm()

    # A mock is never recorded as the value to restore. A conftest's mock comes
    # from a fixture undone before MonkeyPatch, so an undo that puts the mock
    # back leaves it in place for every later test. What was a mock is replaced
    # without a record and, on undo, by the real function.

    def swap(target, name: str, replacement, real) -> None:
        if isinstance(vars(target).get(name), NonCallableMock):
            setattr(target, name, real)
        mp.setattr(target, name, replacement)

    def restore() -> None:
        for name, module in tuple(sys.modules.items()):
            if name.startswith("lobster") and isinstance(module, ModuleType):
                if vars(module).get("create_llm") is delegate:
                    setattr(module, "create_llm", _REAL_CREATE_LLM)

    mp.setattr(_RunsOnUndo(restore), "undone", False)
    swap(LLMFactory, "create_llm", classmethod(create_llm), _REAL_FACTORY_CREATE_LLM)
    for name, module in tuple(sys.modules.items()):
        if name.startswith("lobster") and isinstance(module, ModuleType):
            if isinstance(vars(module).get("create_llm"), NonCallableMock):
                swap(module, "create_llm", delegate, _REAL_CREATE_LLM)
    return ledger


class _RunsOnUndo:
    """Run ``restore`` when MonkeyPatch undoes the ``undone`` attribute.

    MonkeyPatch has no undo callback; it sets each recorded attribute back to
    its earlier value, and this setter runs on that.
    """

    def __init__(self, restore):
        object.__setattr__(self, "_restore", restore)
        object.__setattr__(self, "undone", True)

    def __setattr__(self, name, value):
        if name == "undone" and value is True:
            self.__dict__["_restore"]()


@dataclass
class Isolation:
    guard: SocketGuard
    http: RecordedHTTP
    ledger: ModelLedger

    def reset(self, replies: Sequence[Any] = ()) -> None:
        """Start a tool call: fresh attempts, the call's replies, count zero."""
        self.guard.attempts.clear()
        self.guard.phase = "during the call"
        self.ledger.replies, self.ledger.calls = list(replies), 0

    def problems(self) -> List[str]:
        return [f"tried to reach the network: {a}" for a in self.guard.attempts] + (
            self.ledger.problems()
        )


@contextmanager
def isolate(
    mp,
    *,
    model_replies: Sequence[Any] = (),
    served: Sequence[_Served] = (),
) -> Iterator[Isolation]:
    """Install the socket guard, recorded HTTP and the fake model on ``mp``."""
    guard = SocketGuard()
    recorded = RecordedHTTP(guard, served)
    guard.install(mp)
    recorded.install(mp)
    ledger = install_fake_models(mp, model_replies)
    yield Isolation(guard, recorded, ledger)


def _words(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", str(text).lower()))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[w] * b[w] for w in a.keys() & b.keys())
    norm = (sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** 0.5
    return dot / norm if norm else 0.0


def fake_vector_service(terms: Mapping[str, Sequence[Tuple[str, str]]]):
    """A ``VectorSearchService`` subclass that ranks ``terms`` by word overlap.

    ``terms`` maps an ontology name (``"mondo"``, ``"uberon"``,
    ``"cell_ontology"``) to ``(term, ontology_id)`` pairs. The real ``query`` and
    ``match_ontology`` run; only the embedder and backend are replaced, and
    reranking is off. No model is downloaded.
    """
    from lobster.vector.service import ONTOLOGY_COLLECTIONS, VectorSearchService

    tables = {
        ONTOLOGY_COLLECTIONS.get(name, name): list(rows) for name, rows in terms.items()
    }

    class _Embedder:
        def embed_text(self, text):
            return _words(text)

        def embed_batch(self, texts):
            return [_words(t) for t in texts]

    class _Backend:
        def search(self, collection, embedding, n_results=5):
            ranked = sorted(
                (1.0 - _cosine(embedding, _words(term)), term, oid)
                for term, oid in tables.get(collection, ())
            )[:n_results]
            return {
                "ids": [[oid for _, _, oid in ranked]],
                "distances": [[d for d, _, _ in ranked]],
                "documents": [[term for _, term, _ in ranked]],
                "metadatas": [[{"ontology_id": oid} for _, _, oid in ranked]],
            }

    class FakeVectorSearchService(VectorSearchService):
        def __init__(self, config=None, backend=None, embedder=None, reranker=None):
            super().__init__(
                config=SimpleNamespace(default_top_k=5),
                backend=_Backend(),
                embedder=_Embedder(),
            )
            self._reranker_resolved = True  # no reranker

    return FakeVectorSearchService


def use_fake_vector_service(mp, terms: Mapping[str, Sequence[Tuple[str, str]]]):
    """Install :func:`fake_vector_service` where tools find the service: the
    class in ``lobster.vector.service`` and the ``vector_search`` entry of the
    component registry. Call it from a case's ``setup``."""
    from lobster.core.component_registry import component_registry

    service = fake_vector_service(terms)
    mp.setattr("lobster.vector.service.VectorSearchService", service)
    original = component_registry.get_service

    def get_service(name, required=False):
        return service if name == "vector_search" else original(name, required)

    mp.setattr(component_registry, "get_service", get_service)
    return service
