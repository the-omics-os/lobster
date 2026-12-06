"""A sample whose supplementary download fails falls back to its expression table.

The fallback returned the name of a modality it stored instead of the table, so
the sample's matrix came back as None; and an error inside the fallback escaped
the method instead of reaching its own handler.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from lobster.services.data_access.geo import matrix_parsing
from lobster.services.data_access.geo.matrix_parsing import MatrixParser

TABLE = pd.DataFrame({"ID_REF": ["g1", "g2"], "VALUE": [1.0, 2.0]})


def _parser(tmp_path, metadata_store):
    service = MagicMock()
    service.cache_dir = tmp_path
    service.data_manager.metadata_store = metadata_store
    parser = MatrixParser(service)
    parser._extract_supplementary_files_from_metadata = MagicMock(return_value={})
    parser._download_and_combine_single_cell_files = MagicMock(
        side_effect=RuntimeError("no supplementary files")
    )
    return parser, service


@pytest.fixture
def gsm(monkeypatch):
    sample = SimpleNamespace(metadata={"title": ["s"]}, table=TABLE)
    monkeypatch.setattr(matrix_parsing, "pre_download_soft_file", lambda *a: None)
    with patch.object(matrix_parsing.GEOparse, "get_GEO", return_value=sample):
        yield sample


def test_a_bulk_sample_falls_back_to_its_expression_table(tmp_path, gsm):
    parser, service = _parser(tmp_path, {"GSE1": {"data_type": "bulk_rna_seq"}})
    matrices = parser._download_sample_matrices({"GSM1": {}}, "GSE1")
    assert matrices["GSM1"] is not None
    pd.testing.assert_frame_equal(matrices["GSM1"], TABLE)
    service._store_single_sample_as_modality.assert_not_called()


def test_an_error_in_the_fallback_is_handled_by_the_method(tmp_path, gsm):
    parser, _ = _parser(tmp_path, {"GSE1": None})  # unreadable series metadata
    assert parser._download_single_sample("GSM1", {}, "GSE1") is None
