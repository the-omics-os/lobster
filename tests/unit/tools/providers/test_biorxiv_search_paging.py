"""Paging, coverage and date filters in BioRxivMedRxivProvider.search_publications.

The bioRxiv API has no keyword search, so the provider pages through
/details/<server>/<interval>/<cursor>/json and filters each page locally.
Pages hold whatever the API decides (30 records live), and the API's
``messages`` block reports the window total, so paging must follow that total.
"""

import json
import re
from unittest.mock import MagicMock, patch

import pytest
import requests

from lobster.tools.providers.biorxiv_medrxiv_config import BioRxivMedRxivConfig
from lobster.tools.providers.biorxiv_medrxiv_provider import BioRxivMedRxivProvider

PAGE = 30


def _fake_api(total: int, match_at: tuple = ()):
    """Serve a window of ``total`` records, PAGE at a time, like the live API."""

    def get(url, timeout=None):
        cursor = int(re.search(r"/(\d+)/json", url).group(1))
        records = [
            {
                "doi": f"10.1101/2024.01.01.{i:06d}",
                "title": "CRISPR screen" if i in match_at else f"Paper {i}",
                "abstract": "",
                "authors": "Doe J",
                "date": "2024-01-01" if i < PAGE else "2024-01-02",
                "server": "biorxiv",
            }
            for i in range(cursor, min(cursor + PAGE, total))
        ]
        message = {"status": "ok", "cursor": str(cursor), "count": len(records)}
        message["total"] = str(total)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"messages": [message], "collection": records}
        ).encode()
        return response

    return get


def _provider(total: int, match_at: tuple = (), **config) -> BioRxivMedRxivProvider:
    provider = BioRxivMedRxivProvider(config=BioRxivMedRxivConfig(**config))
    provider.session = MagicMock()
    provider.session.get.side_effect = _fake_api(total, match_at)
    return provider


def _urls(provider) -> list:
    return [c.args[0] for c in provider.session.get.call_args_list]


@pytest.fixture(autouse=True)
def _no_sleep():
    with patch("lobster.tools.providers.biorxiv_medrxiv_provider.time.sleep"):
        yield


def test_paging_continues_past_short_page_until_total():
    provider = _provider(total=75, match_at=(70,))

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-01-31"}
    )

    assert [u.rsplit("/", 2)[1] for u in _urls(provider)] == ["0", "30", "60"]
    assert "10.1101/2024.01.01.000070" in reply
    assert "Scanned 75 of 75 preprints" in reply


def test_paging_stops_at_total_without_extra_request():
    provider = _provider(total=60)

    provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-01-31"}
    )

    assert provider.session.get.call_count == 2


def test_page_cap_bounds_scan_and_reply_states_coverage():
    provider = _provider(total=1000, max_search_pages=2)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-01-31"}
    )

    assert provider.session.get.call_count == 2
    assert "No bioRxiv/medRxiv preprints found" in reply
    assert "Scanned 60 of 1,000 preprints posted 2024-01-01 to 2024-01-31" in reply
    assert "through 2024-01-02" in reply
    assert "applied locally" in reply


@pytest.mark.parametrize(
    "date_range, interval",
    [
        ({"start": "2020", "end": "2024"}, "2020-01-01/2024-12-31"),
        ({"start": 2020, "end": 2024}, "2020-01-01/2024-12-31"),
        ({"start": "2024-03-01", "end": "2024-03-15"}, "2024-03-01/2024-03-15"),
        ("2024-03-01/2024-03-15", "2024-03-01/2024-03-15"),
    ],
)
def test_date_range_becomes_api_interval(date_range, interval):
    provider = _provider(total=10)

    provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": date_range}
    )

    assert _urls(provider)[0].endswith(f"/details/biorxiv/{interval}/0/json")


@pytest.mark.parametrize(
    "date_range",
    [
        {"start": "20x0", "end": "2024"},
        {"start": "2024-02-30"},
        {"end": "2024"},
        {"start": "2024", "end": "2020"},
        ["2020", "2024"],
    ],
)
def test_malformed_date_range_gives_clear_error(date_range):
    provider = _provider(total=10)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": date_range}
    )

    assert reply.startswith("bioRxiv/medRxiv search error:")
    assert "date_range" in reply
    provider.session.get.assert_not_called()
