"""The shared 10x barcode/feature readers through the archive and parser paths."""

import gzip
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lobster.services.data_access.geo.archive_processing import ArchiveProcessor

FEATURE_CASES = [
    pytest.param(True, ["gene-one", "gene-two"], id="two-column"),
    pytest.param(False, ["gene-one", "g2"], id="one-column"),
]


def _write_10x_trio(directory, *, two_column_features):
    """A 2-gene x 3-cell trio with gz barcodes and plain features."""
    import scipy.io as sio

    directory.mkdir(parents=True, exist_ok=True)
    matrix = directory / "matrix.mtx"
    sio.mmwrite(matrix, [[1, 2, 3], [4, 5, 6]])

    barcodes = directory / "barcodes.tsv.gz"
    barcodes.write_bytes(gzip.compress(b"cell1\ncell2\ncell3\n"))

    features = directory / "features.tsv"
    second = "g2\tgene-two\n" if two_column_features else "g2\n"
    features.write_text("g1\tgene-one\n" + second)

    return matrix, barcodes, features


@pytest.mark.parametrize(("two_column_features", "expected_columns"), FEATURE_CASES)
def test_archive_trio_reads_gz_barcodes_and_both_feature_shapes(
    tmp_path, two_column_features, expected_columns
):
    service = MagicMock()
    service.cache_dir = tmp_path / "cache"
    service.cache_dir.mkdir()
    matrix, barcodes, features = _write_10x_trio(
        tmp_path / "source", two_column_features=two_column_features
    )
    urls = {
        "ftp://example/matrix.mtx": matrix,
        "ftp://example/barcodes.tsv.gz": barcodes,
        "ftp://example/features.tsv": features,
    }

    def download(url, local_path):
        local_path.write_bytes(urls[url].read_bytes())
        return True

    service.geo_downloader.download_file.side_effect = download

    frame = ArchiveProcessor(service)._download_10x_trio(
        {
            "matrix": "ftp://example/matrix.mtx",
            "barcodes": "ftp://example/barcodes.tsv.gz",
            "features": "ftp://example/features.tsv",
        },
        "GSM1",
    )

    assert frame.shape == (3, 2)
    assert list(frame.index) == ["GSM1_cell1", "GSM1_cell2", "GSM1_cell3"]
    assert list(frame.columns) == expected_columns


@pytest.mark.parametrize(("two_column_features", "expected_columns"), FEATURE_CASES)
def test_parser_trio_matches_the_archive_reader(
    tmp_path, two_column_features, expected_columns
):
    from lobster.services.data_access.geo.parser import GEOParser

    matrix, _, _ = _write_10x_trio(tmp_path, two_column_features=two_column_features)

    frame = GEOParser().parse_matrix_market_file_with_metadata(matrix, sample_id="S1")

    assert frame.shape == (3, 2)
    assert list(frame.columns) == expected_columns
