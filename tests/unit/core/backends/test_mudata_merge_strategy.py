"""merge_strategy decides which observations a merged MuData holds."""

import anndata
import mudata
import numpy as np
import pytest

from lobster.core.backends.mudata_backend import MuDataBackend


def _mdata(modality: str, cells: range) -> mudata.MuData:
    adata = anndata.AnnData(X=np.ones((len(cells), 2), dtype=np.float32))
    adata.obs_names = [f"cell_{i}" for i in cells]
    adata.var_names = [f"{modality}_a", f"{modality}_b"]
    return mudata.MuData({modality: adata})


@pytest.fixture
def parts():
    # cells 0-9 in rna, cells 5-14 in atac: 5 shared, 15 in total
    return [_mdata("rna", range(0, 10)), _mdata("atac", range(5, 15))]


def test_outer_merge_keeps_every_observation(parts):
    merged = MuDataBackend().merge_mudata_objects(parts, merge_strategy="outer")

    assert merged.n_obs == 15
    assert merged.mod["rna"].n_obs == 10
    assert merged.mod["atac"].n_obs == 10


def test_inner_merge_keeps_only_shared_observations(parts):
    merged = MuDataBackend().merge_mudata_objects(parts, merge_strategy="inner")

    shared = [f"cell_{i}" for i in range(5, 10)]
    assert merged.n_obs == 5
    assert list(merged.obs_names) == shared
    assert list(merged.mod["rna"].obs_names) == shared
    assert list(merged.mod["atac"].obs_names) == shared


def test_merge_does_not_modify_inputs(parts):
    MuDataBackend().merge_mudata_objects(parts, merge_strategy="inner")

    assert parts[0].mod["rna"].n_obs == 10
    assert parts[1].mod["atac"].n_obs == 10
