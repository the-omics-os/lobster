"""PCA metadata follows the installed Scanpy API version."""

import anndata as ad
import numpy as np
import pytest

from lobster.services.analysis import clustering_service


@pytest.mark.parametrize("scanpy_version", ["1.12.0", "1.13.0"])
def test_pca_metadata_tracks_scanpy_version(monkeypatch, scanpy_version):
    monkeypatch.setattr(
        clustering_service, "version", lambda package: scanpy_version, raising=False
    )
    matrix = np.random.default_rng(0).normal(size=(64, 24))
    adata = ad.AnnData(matrix)

    clustering_service._pca_for_clustering(adata, n_comps=5, svd_solver="arpack")

    expected = {"zero_center": True, "mask_var": None}
    if scanpy_version == "1.12.0":
        expected["use_highly_variable"] = False
    assert adata.uns["pca"]["params"] == expected
