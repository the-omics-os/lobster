"""The modality registry shares a buffer only when the bytes are identical."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from lobster.core.runtime.buffer_sharing import BufferPool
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


def test_a_dense_layer_named_x_is_shared_as_a_layer(dm):
    rng = np.random.default_rng(1)
    layer = rng.random((1200, 200))  # dense, above the sharing threshold
    first = _counts(n_vars=200)
    first.layers["X"] = layer.copy()
    dm.store_modality(name="a", adata=first)

    second = _counts(n_vars=200, seed=8)
    second.raw = second.copy()
    raw_before = second.raw.X.copy()
    second.layers["X"] = layer.copy()
    dm.store_modality(name="b", adata=second)
    second = dm.get_modality("b")

    assert second.layers["X"] is dm.get_modality("a").layers["X"]
    assert (second.raw.X != raw_before).nnz == 0
    assert second.raw.X.shape == raw_before.shape


def _held(array):
    return SimpleNamespace(X=array, raw=None)


def test_arrays_with_other_structured_dtypes_are_kept_apart():
    pool = BufferPool()
    values = np.arange(1 << 18, dtype=np.float64)
    first = _held(values.view([("a", "<f8")]))
    second = _held(values.copy().view([("b", "<f8")]))

    pool.share("first", first, [])
    pool.share("second", second, ["first"])

    assert second.X is not first.X
    assert second.X.dtype.names == ("b",)


def test_masked_arrays_are_never_shared():
    pool = BufferPool()
    values = np.arange(1 << 18, dtype=np.float64)
    first = _held(np.ma.MaskedArray(values, mask=values % 2 == 0))
    second = _held(np.ma.MaskedArray(values.copy(), mask=values % 3 == 0))

    pool.share("first", first, [])
    pool.share("second", second, ["first"])

    assert second.X is not first.X
    np.testing.assert_array_equal(second.X.mask, values % 3 == 0)
