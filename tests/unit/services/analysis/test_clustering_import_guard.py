"""Optional analysis imports explain which package installs the dependency."""

import subprocess  # nosec B404 # the test runs fixed commands
import sys

import anndata as ad
import numpy as np
import pytest

import lobster.services.analysis.enhanced_singlecell_service as singlecell


def test_message_names_package():
    result = subprocess.run(  # nosec B603 # fixed argument list, no shell
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['scanpy'] = None; "
            "import lobster.services.analysis.clustering_service",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "scanpy" in result.stderr
    assert "pip install lobster-transcriptomics" in result.stderr


def test_enrichment_install_hint_names_available_package(monkeypatch):
    monkeypatch.setattr(singlecell, "PATHWAY_ENRICHMENT_AVAILABLE", False)
    service = singlecell.EnhancedSingleCellService()
    with pytest.raises(singlecell.SingleCellError) as error:
        service.run_pathway_enrichment(ad.AnnData(np.ones((2, 2))))

    assert "pip install lobster-transcriptomics" in str(error.value)
    assert "lobster-ai[premium]" not in str(error.value)
