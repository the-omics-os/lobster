"""A GEO download that fails raises instead of returning its failure text."""

from unittest.mock import MagicMock

import pytest

from lobster.services.data_access.geo.constants import GEOServiceError
from lobster.services.data_access.geo.download_execution import DownloadExecutor


@pytest.fixture
def executor():
    service = MagicMock()
    service.data_manager.metadata_store = {}
    service.fetch_metadata_only.return_value = (None, None)
    return DownloadExecutor(service)


def test_failed_metadata_fetch_raises(executor):
    executor.service.data_manager.list_modalities.return_value = []

    with pytest.raises(GEOServiceError, match="GSE1") as raised:
        executor.download_dataset("GSE1")

    assert "metadata" in str(raised.value)


def test_failed_download_raises(executor):
    executor.service.data_manager.list_modalities.return_value = []
    executor.service.data_manager.metadata_store = {
        "GSE1": {"metadata": {"title": "t"}}
    }
    executor.service._check_platform_compatibility.return_value = (True, "")
    result = MagicMock()
    result.success = False
    result.error_message = "network unreachable"
    executor.download_with_strategy = MagicMock(return_value=result)

    with pytest.raises(GEOServiceError, match="network unreachable"):
        executor.download_dataset("GSE1")
