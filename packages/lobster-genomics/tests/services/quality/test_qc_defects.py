"""filter_variants applies the thresholds it is given (G-14)."""

import numpy as np
import pandas as pd
from anndata import AnnData

from lobster.services.quality.genomics_quality_service import GenomicsQualityService


def genotypes(n=200, m=120, seed=3):
    rng = np.random.default_rng(seed)
    freqs = rng.uniform(0.02, 0.5, m)
    g = rng.binomial(2, freqs, size=(n, m)).astype(float)
    adata = AnnData(X=g.copy())
    adata.var = pd.DataFrame(index=[f"v{j}" for j in range(m)])
    adata.layers["GT"] = g
    return adata


def test_filter_variants_applies_min_maf():
    service = GenomicsQualityService()
    qc, _, _ = service.assess_quality(genotypes())
    assert (qc.var["maf"] < 0.3).any()

    kept, stats, _ = service.filter_variants(qc, min_maf=0.3)
    assert kept.n_vars == int((qc.var["qc_pass"] & (qc.var["maf"] >= 0.3)).sum())
    assert (kept.var["maf"] >= 0.3).all()
    assert stats["min_maf"] == 0.3

    # nothing passed: the flag assess_quality set decides
    kept, stats, _ = service.filter_variants(qc)
    assert kept.n_vars == int(qc.var["qc_pass"].sum())
