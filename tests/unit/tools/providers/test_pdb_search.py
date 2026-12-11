"""PDBProvider.search_structures against recorded RCSB replies.

The fixtures were recorded from search.rcsb.org (v2 query) and
data.rcsb.org (core entry 1CRN). The fake session answers the way the live
service does: a terminal query on the ``text`` service gets HTTP 400, a
``full_text`` query gets the hit list, and a query with no hit gets HTTP 204.
"""

import json
from pathlib import Path

import pytest
import requests

from lobster.tools.providers.pdb_provider import PDBProvider, PDBSearchError

FIXTURES = Path(__file__).parent / "fixtures" / "pdb"


def _response(status, body=b"", url="https://search.rcsb.org/rcsbsearch/v2/query"):
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.url = url
    response.headers["Content-Type"] = "application/json"
    return response


class FakeRCSB:
    def __init__(self, search_status=None, search_body=None, raise_on_post=None):
        self.posted = []
        self.search_status = search_status
        self.search_body = search_body
        self.raise_on_post = raise_on_post

    def post(self, url, json=None, timeout=None):
        self.posted.append(json)
        if self.raise_on_post is not None:
            raise self.raise_on_post
        if self.search_status is not None:
            return _response(self.search_status, self.search_body or b"")
        if json["query"]["service"] != "full_text":
            return _response(
                400, (FIXTURES / "search_text_service_400.json").read_bytes()
            )
        if json["query"]["parameters"]["value"] == "no such protein":
            return _response(204)
        return _response(200, (FIXTURES / "search_full_text_crambin.json").read_bytes())

    def get(self, url, timeout=None, **kwargs):
        assert url.endswith("/core/entry/1CRN"), url
        return _response(200, (FIXTURES / "entry_1CRN.json").read_bytes(), url=url)


@pytest.fixture
def provider():
    pdb = PDBProvider(data_manager=None)
    pdb._rate_limit = lambda: None
    return pdb


def test_search_returns_the_recorded_hit(provider):
    provider.session = FakeRCSB()

    results = provider.search_structures("CRAMBIN Crambe hispanica")

    assert [r.pdb_id for r in results] == ["1CRN"]
    entry = json.loads((FIXTURES / "entry_1CRN.json").read_text())
    assert results[0].title == entry["struct"]["title"]
    assert provider.session.posted[0]["query"]["service"] == "full_text"


def test_no_hit_is_an_empty_list(provider):
    provider.session = FakeRCSB()

    assert provider.search_structures("no such protein") == []


def test_http_400_raises_with_the_service_message(provider):
    provider.session = FakeRCSB(
        search_status=400,
        search_body=(FIXTURES / "search_text_service_400.json").read_bytes(),
    )

    with pytest.raises(PDBSearchError) as raised:
        provider.search_structures("CRAMBIN")

    assert raised.value.status_code == 400
    assert "attribute text search schema" in str(raised.value)


@pytest.mark.parametrize(
    "fake",
    [
        FakeRCSB(search_status=429, search_body=b'{"status": 429}'),
        FakeRCSB(search_status=200, search_body=b"<html>maintenance</html>"),
        FakeRCSB(raise_on_post=requests.ConnectionError("connection refused")),
    ],
    ids=["429", "html-body", "network"],
)
def test_other_failures_raise(provider, fake):
    provider.session = fake

    with pytest.raises(PDBSearchError):
        provider.search_structures("CRAMBIN")
