"""The modality registry shares a buffer only when the bytes are identical."""

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from lobster.core.runtime.data_manager import DataManagerV2


def _counts(n_obs=1200, n_vars=2000, seed=7):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.6, size=(n_obs, n_vars)).astype(np.float32)
    return ad.AnnData(sparse.csr_matrix(counts))


@pytest.fixture
def dm(tmp_path, monkeypatch):
    monkeypatch.setenv("LOBSTER_MODALITY_MEMORY_BUDGET_GB", "0")
    monkeypatch.delenv("LOBSTER_SHARE_MODALITY_BUFFERS", raising=False)
    return DataManagerV2(workspace_path=tmp_path, enable_provenance=False)


def test_a_buffer_changed_in_place_after_store_is_not_handed_out(dm):
    original = _counts()
    dm.store_modality(name="s1", adata=original.copy())
    first = dm.get_modality("s1")
    assert first.X.data.nbytes >= 1 << 20  # large enough to be pooled
    first.X.data[:] *= 2  # still private, so the write is allowed

    dm.store_modality(name="s2", adata=original.copy())
    second = dm.get_modality("s2")

    assert second.X.data is not first.X.data
    np.testing.assert_array_equal(second.X.data, original.X.data)
