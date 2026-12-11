"""Failed required-matrix fetches do not poison the reusable GEO cache."""

from types import SimpleNamespace

import pandas as pd
import pytest

from lobster.services.data_access.geo.archive_processing import ArchiveProcessor
from lobster.services.data_access.geo.downloader import GEODownloadManager
from lobster.services.data_access.geo.parser import GEOParser
from lobster.testing import RecordedResponse
from lobster.testing import contract_doubles as doubles

URL = "https://example.test/synthetic_gene_counts.tsv"
BODY = b"gene\tGSM900000000001\tGSM900000000002\ngene_a\t1\t3\ngene_b\t2\t4\ngene_c\t5\t6\n"


def _files(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


@pytest.mark.parametrize("variant", ["html", "cut", "rate_limited"])
@pytest.mark.parametrize("preexisting", [False, True])
def test_bad_response_keeps_only_valid_cache_and_later_good_call_refetches(
    tmp_path, monkeypatch, variant, preexisting
):
    processor = ArchiveProcessor(
        SimpleNamespace(
            cache_dir=tmp_path,
            geo_downloader=GEODownloadManager(cache_dir=tmp_path),
            geo_parser=GEOParser(),
        )
    )
    response = [
        RecordedResponse(
            r"example\.test/synthetic_gene_counts\.tsv",
            BODY,
            content_type="text/tab-separated-values",
        )
    ]
    with doubles.isolate(
        monkeypatch, served=doubles.serve(response, "recorded")
    ) as isolation:
        if preexisting:
            assert processor._download_and_parse_result(
                URL, "GSE900000000001"
            ).is_complete
        before = _files(tmp_path)
        isolation.http.served = doubles.serve(response, variant)

        bad = processor._download_and_parse_result(URL, "GSE900000000001")

        assert bad is None or not bad.is_complete
        assert _files(tmp_path) == before
        requests_before_retry = len(isolation.http.requests)
        isolation.http.served = doubles.serve(response, "recorded")

        good = processor._download_and_parse_result(URL, "GSE900000000001")

        assert len(isolation.http.requests) > requests_before_retry
        assert good.is_complete
        expected = pd.DataFrame(
            {"GSM900000000001": [1, 2, 5], "GSM900000000002": [3, 4, 6]},
            index=["gene_a", "gene_b", "gene_c"],
        )
        pd.testing.assert_frame_equal(
            good.data, expected, check_dtype=False, check_names=False
        )
        assert list(_files(tmp_path).values()) == [BODY]
        assert isolation.problems() == []
