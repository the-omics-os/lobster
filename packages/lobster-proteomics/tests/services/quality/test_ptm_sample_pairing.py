"""PTM-to-protein normalization pairs each PTM sample with the protein sample of the
same name, whatever the row order of the two tables.

The data: 8 samples in two groups of 4 and 60 proteins, 30 of which rise by 2 log2
units in the second group. Each PTM site follows its protein exactly (site = protein
- 2, plus noise), so after normalization no site differs between the groups.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.quality.proteomics_preprocessing_service import (
    ProteomicsPreprocessingError,
    ProteomicsPreprocessingService,
)

SERVICE = ProteomicsPreprocessingService()
GROUPS = np.array([0] * 4 + [1] * 4)
SAMPLES = [f"S{i}" for i in range(1, 9)]
GENES = [f"GENE{i}" for i in range(60)]


def _tables():
    rng = np.random.default_rng(0)
    protein = rng.uniform(20, 28, 60) + rng.normal(0, 0.05, (8, 60))
    protein[:, :30] += 2.0 * GROUPS[:, None]
    site = protein - 2 + rng.normal(0, 0.05, (8, 60))
    protein_adata = ad.AnnData(
        protein, obs=pd.DataFrame(index=SAMPLES), var=pd.DataFrame(index=GENES)
    )
    ptm_adata = ad.AnnData(
        site,
        obs=pd.DataFrame(index=SAMPLES),
        var=pd.DataFrame(index=[f"{g}_S10" for g in GENES]),
    )
    return ptm_adata, protein_adata


def _regulated_sites(result):
    x = np.asarray(result.X)
    return int((np.abs(x[GROUPS == 1].mean(0) - x[GROUPS == 0].mean(0)) > 1).sum())


@pytest.mark.parametrize("method", ["ratio", "regression"])
def test_protein_rows_in_another_order_give_the_same_result(method):
    ptm, protein = _tables()
    same, same_stats, _ = SERVICE.normalize_ptm_to_protein(
        ptm, protein, method=method, space="log"
    )
    reversed_, reversed_stats, _ = SERVICE.normalize_ptm_to_protein(
        ptm, protein[::-1].copy(), method=method, space="log"
    )

    assert _regulated_sites(same) == 0
    assert _regulated_sites(reversed_) == 0
    np.testing.assert_allclose(np.asarray(reversed_.X), np.asarray(same.X))
    assert same_stats["samples_reordered"] is False
    assert reversed_stats["samples_reordered"] is True


def test_extra_protein_samples_are_left_out():
    ptm, protein = _tables()
    expected, _, _ = SERVICE.normalize_ptm_to_protein(ptm, protein, space="log")
    extra = ad.concat([protein, protein[:1]])
    extra.obs_names = SAMPLES + ["S9"]

    result, stats, _ = SERVICE.normalize_ptm_to_protein(ptm, extra, space="log")

    np.testing.assert_allclose(np.asarray(result.X), np.asarray(expected.X))
    assert stats["samples_reordered"] is True


def test_ptm_sample_missing_from_the_protein_table_is_refused():
    ptm, protein = _tables()
    with pytest.raises(ProteomicsPreprocessingError, match="S3"):
        SERVICE.normalize_ptm_to_protein(
            ptm, protein[[s for s in SAMPLES if s != "S3"]].copy(), space="log"
        )


def test_repeated_protein_sample_name_is_refused():
    ptm, protein = _tables()
    repeated = ad.concat([protein, protein[:1]])
    repeated.obs_names = SAMPLES + ["S1"]
    with pytest.raises(ProteomicsPreprocessingError, match="S1"):
        SERVICE.normalize_ptm_to_protein(ptm, repeated, space="log")
