"""A sample's download URL names the GEO FTP folder its accession lives in.

GEO groups samples by replacing the last three digits with "nnn"
(GSM1234567 -> GSM1234nnn), not by keeping the first six characters.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lobster.services.data_access.geo.matrix_parsing import MatrixParser


@pytest.mark.parametrize(
    "gsm_id,folder",
    [("GSM1234567", "GSM1234nnn"), ("GSM12345", "GSM12nnn"), ("GSM123", "GSMnnn")],
)
def test_the_download_url_uses_the_sample_folder(gsm_id, folder):
    gse = SimpleNamespace(gsms={gsm_id: SimpleNamespace(metadata={})})
    info = MatrixParser(MagicMock())._get_sample_info(gse)
    assert info[gsm_id]["download_url"] == (
        f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{folder}/{gsm_id}/suppl/"
    )
