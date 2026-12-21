"""A GEOparse that is installed but fails to import is not reported as missing."""

from unittest.mock import MagicMock

import pytest

from lobster.services.data_access import geo_service
from lobster.tools.providers import geo_provider

BROKEN = ModuleNotFoundError("No module named 'six'", name="six")
MISSING = ModuleNotFoundError("No module named 'GEOparse'", name="GEOparse")


@pytest.fixture(params=["service", "provider"])
def geo_entry(request, monkeypatch):
    """Patch one GEOparse import site and return a call that reaches its check."""
    if request.param == "service":
        module, call = geo_service, lambda: geo_service.GEOService(MagicMock())
    else:
        provider = geo_provider.GEOProvider(MagicMock())
        module, call = geo_provider, lambda: provider.get_download_urls("GSE12345")
    monkeypatch.setattr(module, "GEOparse", None)

    def failing_with(error):
        monkeypatch.setattr(module, "GEOPARSE_IMPORT_ERROR", error, raising=False)
        return call

    return failing_with


def test_a_broken_dependency_is_named(geo_entry):
    with pytest.raises(ImportError) as err:
        geo_entry(BROKEN)()
    message = str(err.value)
    assert "No module named 'six'" in message
    assert "not installed" not in message


def test_a_missing_geoparse_is_still_reported_as_missing(geo_entry):
    with pytest.raises(ImportError, match="GEOparse is required but not installed"):
        geo_entry(MISSING)()
