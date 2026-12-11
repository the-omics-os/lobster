"""PLINKAdapter keeps the .fam and .bim columns and reads -9 as a missing phenotype."""

import numpy as np
import pytest

bed_reader = pytest.importorskip("bed_reader", reason="OPTIONAL_DEPENDENCY: bed-reader")

from lobster.core.adapters.genomics.plink_adapter import PLINKAdapter  # noqa: E402

N, M = 200, 20


@pytest.fixture
def bed(tmp_path):
    rng = np.random.default_rng(5)
    genotypes = rng.binomial(2, 0.3, size=(N, M)).astype(np.float32)
    pheno = np.where(np.arange(N) % 2, 2.0, 1.0)
    pheno[:10] = -9.0
    path = tmp_path / "g_synth.bed"
    bed_reader.to_bed(
        path,
        genotypes,
        properties={
            "fid": [f"f{i}" for i in range(N)],
            "iid": [f"i{i}" for i in range(N)],
            "sex": np.where(np.arange(N) % 2, 1, 2),
            "pheno": pheno,
            "chromosome": ["1"] * M,
            "sid": [f"rs{j}" for j in range(M)],
            "bp_position": [1000 * (j + 1) for j in range(M)],
            "allele_1": ["A"] * M,
            "allele_2": ["G"] * M,
        },
    )
    return path


def test_fam_bim_columns_kept(bed):
    adata = PLINKAdapter().from_source(bed)
    assert adata.obs["individual_id"].tolist()[:2] == ["i0", "i1"]
    assert adata.obs["family_id"].tolist()[:2] == ["f0", "f1"]
    assert adata.obs["sex"].tolist()[:2] == [2, 1]
    assert adata.var["snp_id"].tolist()[:2] == ["rs0", "rs1"]
    assert adata.var["bp_position"].tolist()[:2] == [1000, 2000]
    assert adata.var["allele_1"].tolist()[0] == "A"
    assert adata.obs.drop(columns="phenotype").notna().all(axis=None)
    assert adata.var.notna().all(axis=None)


def test_fam_phenotype_recoded(bed):
    adata = PLINKAdapter().from_source(bed)
    pheno = adata.obs["phenotype"]
    assert pheno.dtype.kind == "f"
    assert pheno.isna().sum() == 10
    assert sorted(pheno.dropna().unique()) == [1.0, 2.0]
