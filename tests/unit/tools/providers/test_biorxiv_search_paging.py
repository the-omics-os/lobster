"""Paging, coverage and date filters in BioRxivMedRxivProvider.search_publications.

The bioRxiv API has no keyword search, so the provider pages through
/details/<server>/<interval>/<cursor>/json and filters each page locally.
Pages hold whatever the API decides (30 records live), and the API's
``messages`` block reports the window total, so paging must follow that total.
A window too long for the page cap is scanned newest first.
"""

import json
import re
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest
import requests

from lobster.tools.providers.biorxiv_medrxiv_config import BioRxivMedRxivConfig
from lobster.tools.providers.biorxiv_medrxiv_provider import BioRxivMedRxivProvider

PAGE = 30


def _by_page(i: int) -> str:
    # Records are oldest first, one day per page
    return str(date(2024, 1, 1) + timedelta(days=i // PAGE))


def _fake_api(total: int, match_at: tuple = (), date_of=_by_page):
    """Serve a window of ``total`` records, PAGE at a time, like the live API."""

    def get(url, timeout=None):
        cursor = int(re.search(r"/(\d+)/json", url).group(1))
        records = [
            {
                "doi": f"10.1101/2024.01.01.{i:06d}",
                "title": "CRISPR screen" if i in match_at else f"Paper {i}",
                "abstract": "",
                "authors": "Doe J",
                "date": date_of(i),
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


def _provider(
    total: int, match_at: tuple = (), date_of=_by_page, **config
) -> BioRxivMedRxivProvider:
    provider = BioRxivMedRxivProvider(config=BioRxivMedRxivConfig(**config))
    provider.session = MagicMock()
    provider.session.get.side_effect = _fake_api(total, match_at, date_of)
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
    assert "Scanned all 75 preprints" in reply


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

    assert [u.rsplit("/", 2)[1] for u in _urls(provider)] == ["0", "970"]
    assert "No bioRxiv/medRxiv preprints found" in reply
    assert (
        "Scanned the newest 30 of 1,000 preprints posted 2024-01-01 to 2024-01-31"
        " (back to 2024-02-02)" in reply
    )
    assert "applied locally" in reply


def test_a_one_page_cap_scans_the_first_page():
    provider = _provider(total=601, match_at=(5,), max_search_pages=1)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-01-31"}
    )

    assert [u.rsplit("/", 2)[1] for u in _urls(provider)] == ["0"]
    assert "10.1101/2024.01.01.000005" in reply
    assert "Scanned 30 of 601 preprints" in reply
    assert "newest" not in reply


def test_long_window_is_scanned_newest_first():
    provider = _provider(total=7120, match_at=(100, 6900, 7100, 7119))

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-12-31"}
    )

    cursors = [int(u.rsplit("/", 2)[1]) for u in _urls(provider)]
    assert cursors == [0] + list(range(7090, 6849, -30))
    dois = [f"10.1101/2024.01.01.{i:06d}" for i in (7119, 7100, 6900)]
    assert [reply.index(d) for d in dois] == sorted(reply.index(d) for d in dois)
    # Page 0 only supplies the total; its records are not mixed in
    assert "10.1101/2024.01.01.000100" not in reply
    assert (
        "Scanned the newest 270 of 7,120 preprints posted 2024-01-01 to 2024-12-31"
        " (back to 2024-08-16)" in reply
    )


def test_tail_not_in_date_order_is_not_called_newest():
    # Live: the end of a year-long medRxiv window mixes dates across the year
    provider = _provider(
        total=1000,
        match_at=(980, 990),
        date_of=lambda i: "2024-12-31" if i == 980 else "2024-03-01",
        max_search_pages=2,
    )

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-12-31"}
    )

    assert reply.index("2024.01.01.000980") < reply.index("2024.01.01.000990")
    assert "newest" not in reply
    assert "Scanned the last 30 of 1,000 preprints" in reply
    assert "not in date order (dated 2024-03-01 to 2024-12-31)" in reply


def test_window_that_fits_page_cap_is_scanned_forward_in_full():
    provider = _provider(total=90, max_search_pages=3)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": "2024-01-01/2024-01-31"}
    )

    assert [u.rsplit("/", 2)[1] for u in _urls(provider)] == ["0", "30", "60"]
    assert "Scanned all 90 preprints posted 2024-01-01 to 2024-01-31;" in reply


class _Today(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 10)


@patch("lobster.tools.providers.biorxiv_medrxiv_provider.date", _Today)
def test_future_end_year_is_clamped_to_today():
    provider = _provider(total=10)

    provider.search_publications(
        "CRISPR",
        max_results=5,
        filters={"date_range": {"start": "2026", "end": "2026"}},
    )

    assert _urls(provider)[0].endswith("/details/biorxiv/2026-01-01/2026-12-10/0/json")


@patch("lobster.tools.providers.biorxiv_medrxiv_provider.date", _Today)
def test_start_after_today_gives_clear_error():
    provider = _provider(total=10)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": {"start": "2027"}}
    )

    assert reply.startswith("bioRxiv/medRxiv search error: Invalid date_range")
    assert "after today (2026-12-10)" in reply
    provider.session.get.assert_not_called()


def test_bad_date_range_logs_one_warning_without_traceback():
    provider = _provider(total=10)

    with patch("lobster.tools.providers.biorxiv_medrxiv_provider.logger") as log:
        reply = provider.search_publications(
            "CRISPR", max_results=5, filters={"date_range": {"start": "20x0"}}
        )

    assert reply.startswith("bioRxiv/medRxiv search error: Invalid date_range")
    log.exception.assert_not_called()
    log.warning.assert_called_once()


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


@pytest.mark.parametrize(
    "date_range",
    [
        "2024-13-01/2024-01-31",
        "2024-03-15/2024-03-01",
        "last month",
        "2024-01-01",
        "2030-01-01/2030-02-01",
    ],
)
def test_string_date_range_is_validated_like_the_dict(date_range):
    provider = _provider(total=10)

    reply = provider.search_publications(
        "CRISPR", max_results=5, filters={"date_range": date_range}
    )

    assert reply.startswith("bioRxiv/medRxiv search error:")
    assert "date_range" in reply
    provider.session.get.assert_not_called()
