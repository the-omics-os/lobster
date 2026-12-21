"""Concatenation labels its result without changing source modalities."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lobster.services.data_management.concatenation_service import ConcatenationService


@pytest.mark.parametrize("join", ["inner", "outer"])
@pytest.mark.parametrize("batch_key", ["batch", "sample_id"])
@pytest.mark.parametrize("sample_ids", [None, ["left", "right"]])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_concatenation_preserves_sources_and_label_dtypes(
    tmp_path, join, batch_key, sample_ids, sparse_input
):
    samples = []
    values = []
    for i, genes in enumerate((["g0", "g1", "g2"], ["g1", "g2", "g3"])):
        matrix = np.arange(6, dtype=np.float32).reshape(2, 3) + i * 10
        values.append(matrix.copy())
        obs = pd.DataFrame(
            {
                "batch": pd.Categorical(
                    ["original", "original"], categories=["original", "unused"]
                ),
                "sample_id": pd.array(["keep", "keep"], dtype="string"),
            },
            index=[f"cell_{i}_0", f"cell_{i}_1"],
        )
        samples.append(
            ad.AnnData(
                sparse.csr_matrix(matrix) if sparse_input else matrix,
                obs=obs,
                var=pd.DataFrame(index=genes),
            )
        )
    original_obs = [sample.obs.copy(deep=True) for sample in samples]
    service = ConcatenationService(SimpleNamespace(cache_dir=tmp_path, console=None))
    options = {"batch_key": batch_key, "use_intersecting_genes_only": join == "inner"}
    if sample_ids is not None:
        options["sample_ids"] = sample_ids

    result, _, _ = service.concatenate_samples(samples, **options)

    keys = sample_ids or ["sample_0", "sample_1"]
    labels = [keys[0], keys[0], keys[1], keys[1]]
    expected_batch = pd.Series(
        pd.Categorical(labels, categories=keys), index=result.obs_names, name=batch_key
    )
    pd.testing.assert_series_equal(result.obs[batch_key], expected_batch)
    expected_sample_id = (
        expected_batch.rename("sample_id")
        if batch_key == "sample_id"
        else pd.Series(labels, index=result.obs_names, name="sample_id", dtype=object)
    )
    pd.testing.assert_series_equal(result.obs["sample_id"], expected_sample_id)
    assert result.shape == (4, 2 if join == "inner" else 4)
    for i, sample in enumerate(samples):
        pd.testing.assert_frame_equal(sample.obs, original_obs[i])
        actual = sample.X.toarray() if sparse_input else sample.X
        np.testing.assert_array_equal(actual, values[i])
