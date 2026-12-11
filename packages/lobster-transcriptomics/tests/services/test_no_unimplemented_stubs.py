"""Stubs that raise NotImplementedError are not part of the service (T-30)."""

from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
)


def test_celltypist_stub_is_not_a_method():
    assert not hasattr(EnhancedSingleCellService, "annotate_with_celltypist")
