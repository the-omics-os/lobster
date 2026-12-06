"""Narrow unit tests for ArchiveProcessor domain module.

Tests ArchiveProcessor methods in isolation via mocked service.
Part of Phase 4 Plan 03: GEO Service Decomposition.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lobster.services.data_access.geo.archive_processing import ArchiveProcessor


@pytest.fixture
def mock_service():
    """Create a mock GEOService with all attributes ArchiveProcessor needs."""
    service = MagicMock()
    service.data_manager = MagicMock()
    service.cache_dir = Path("/tmp/test_geo_cache")
    service.console = MagicMock()
    service.geo_downloader = MagicMock()
    service.geo_parser = MagicMock()
    service.pipeline_engine = MagicMock()
    service.tenx_loader = MagicMock()
    return service


@pytest.fixture
def processor(mock_service):
    """Create an ArchiveProcessor with mocked service."""
    return ArchiveProcessor(mock_service)


class TestArchiveProcessorInit:
    """Test ArchiveProcessor initialization."""

    def test_init_stores_service_reference(self, mock_service):
        processor = ArchiveProcessor(mock_service)
        assert processor.service is mock_service


class TestDetectKallistoSalmonFiles:
    """Test _detect_kallisto_salmon_files detection logic."""

    def test_identifies_salmon_output_patterns(self, processor):
        """Salmon quant.sf files should be detected."""
        files = [
            "/data/sample1/quant.sf",
            "/data/sample2/quant.sf",
            "/data/readme.txt",
        ]
        has_quant, tool_type, matched, estimated = (
            processor._detect_kallisto_salmon_files(files)
        )
        assert has_quant is True
        assert tool_type == "salmon"
        assert len(matched) == 2

    def test_identifies_kallisto_output_patterns(self, processor):
        """Kallisto abundance.tsv files should be detected."""
        files = [
            "/data/sample1/abundance.tsv",
            "/data/sample2/abundance.h5",
        ]
        has_quant, tool_type, matched, estimated = (
            processor._detect_kallisto_salmon_files(files)
        )
        assert has_quant is True
        assert tool_type == "kallisto"
        assert len(matched) == 2

    def test_returns_false_for_unrecognized_patterns(self, processor):
        """Non-quantification files should return no detection."""
        files = [
            "/data/expression_matrix.csv",
            "/data/metadata.txt",
            "/data/barcodes.tsv.gz",
        ]
        has_quant, tool_type, matched, estimated = (
            processor._detect_kallisto_salmon_files(files)
        )
        assert has_quant is False
        assert tool_type == ""
        assert matched == []
        assert estimated == 0

    def test_detects_mixed_kallisto_salmon(self, processor):
        """Mix of Kallisto and Salmon files should be detected as mixed."""
        files = [
            "/data/sample1/abundance.tsv",
            "/data/sample2/quant.sf",
        ]
        has_quant, tool_type, matched, estimated = (
            processor._detect_kallisto_salmon_files(files)
        )
        assert has_quant is True
        assert tool_type == "mixed"
        assert len(matched) == 2

    def test_empty_file_list_returns_false(self, processor):
        """Empty file list should return no detection."""
        has_quant, tool_type, matched, estimated = (
            processor._detect_kallisto_salmon_files([])
        )
        assert has_quant is False


def _write_10x_trio(directory, *, two_column_features):
    """A 2-gene x 3-cell trio with gz barcodes and plain features."""
    import gzip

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


FEATURE_CASES = [
    pytest.param(True, ["gene-one", "gene-two"], id="two-column"),
    pytest.param(False, ["gene-one", "g2"], id="one-column"),
]


@pytest.mark.parametrize(("two_column_features", "expected_columns"), FEATURE_CASES)
def test_trio_reads_gz_barcodes_and_both_feature_shapes(
    processor, mock_service, tmp_path, two_column_features, expected_columns
):
    cache = tmp_path / "cache"
    cache.mkdir()
    mock_service.cache_dir = cache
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

    mock_service.geo_downloader.download_file.side_effect = download

    frame = processor._download_10x_trio(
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
def test_parser_reads_the_same_trio(tmp_path, two_column_features, expected_columns):
    from lobster.services.data_access.geo.parser import GEOParser

    matrix, _, _ = _write_10x_trio(tmp_path, two_column_features=two_column_features)

    frame = GEOParser().parse_matrix_market_file_with_metadata(matrix, sample_id="S1")

    assert frame.shape == (3, 2)
    assert list(frame.columns) == expected_columns
