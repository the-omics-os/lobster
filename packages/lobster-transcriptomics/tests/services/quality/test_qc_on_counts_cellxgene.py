"""QC on a CELLxGENE-style file filters on the counts and the real mitochondrial genes.

A CELLxGENE file has log-normalized values in X, raw counts in .raw, Ensembl ids
as the gene index and the symbols in var["feature_name"]. Filtering one with a
12 % mitochondrial cut-off kept 4,227 of 4,232 cells: the percentages came from
the normalized values (no cell reached 12 %) and the mitochondrial genes from an
id prefix. On the counts, 497 cells were above 12 %. The QC report showed a
median of 10.2 % (the prefix also flags nuclear genes) where it was 7.3 %.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData

from lobster.services.quality.preprocessing_service import (
    PreprocessingError,
    PreprocessingService,
)
from lobster.services.quality.quality_service import QualityService

MT_IDS = ["ENSG00000198888", "ENSG00000198804", "ENSG00000212907", "ENSG00000228253"]
MT_SYMBOLS = ["MT-ND1", "MT-CO1", "MT-ND4L", "MT-ATP8"]
# Nuclear genes, two of them inside the old ENSG00000198 prefix
OTHER_IDS = ["ENSG00000198001", "ENSG00000198000", "ENSG00000075624", "ENSG00000100316"]
OTHER_SYMBOLS = ["IRAK4", "NOL8", "ACTB", "RPL3"]
OTHER_IDS += [f"ENSG00000{100000 + i}" for i in range(12)]
OTHER_SYMBOLS += [f"GENE{i}" for i in range(12)]
HIGH_MITO = 3  # the first cells, 25 % mitochondrial; the rest 3 %
FILTER = dict(
    min_genes_per_cell=1,
    max_genes_per_cell=1000,
    min_cells_per_gene=1,
    max_mito_percent=12.0,
    max_ribo_percent=None,
    target_sum=10000,
)


def _counts():
    n_cells = 8
    counts = np.zeros((n_cells, len(MT_IDS) + len(OTHER_IDS)), dtype=np.float32)
    for cell in range(n_cells):
        mito = 250 if cell < HIGH_MITO else 30
        counts[cell, : len(MT_IDS)] = mito / len(MT_IDS)
        counts[cell, len(MT_IDS) :] = (1000 - mito) / len(OTHER_IDS)
    return np.round(counts)


def _cellxgene(sparse=False, with_counts=True):
    counts = _counts()
    var = pd.DataFrame(
        {"feature_name": MT_SYMBOLS + OTHER_SYMBOLS}, index=MT_IDS + OTHER_IDS
    )
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(counts.shape[0])])
    raw = AnnData(X=sp.csr_matrix(counts) if sparse else counts, obs=obs, var=var)
    norm = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    adata = AnnData(X=sp.csr_matrix(norm) if sparse else norm, obs=obs, var=var)
    adata.uns["log1p"] = {"base": None}
    if with_counts:
        adata.raw = raw
    return adata


def _mito_pct():
    counts = _counts()
    return counts[:, : len(MT_IDS)].sum(axis=1) / counts.sum(axis=1) * 100


def _dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _replay(ir, adata):
    import scanpy as sc

    namespace = {"adata": adata.copy(), "np": np, "sc": sc}
    for helper in ir.helper_code or []:
        exec(  # nosec B102 # Trusted repository IR on synthetic inputs.
            helper, namespace
        )
    exec(
        ir.render(), namespace
    )  # nosec B102 # Trusted repository IR on synthetic inputs.
    return namespace["adata"]


@pytest.mark.parametrize("sparse", [False, True])
def test_the_mito_cut_off_is_applied_to_the_counts(sparse):
    out, stats, _ = PreprocessingService().filter_and_normalize_cells(
        _cellxgene(sparse), **FILTER
    )
    assert list(out.obs_names) == [f"cell{i}" for i in range(HIGH_MITO, 8)]


def test_the_counts_are_normalized_once():
    out, _, _ = PreprocessingService().filter_and_normalize_cells(
        _cellxgene(), **FILTER
    )
    kept = _counts()[HIGH_MITO:]
    np.testing.assert_allclose(_dense(out.raw.X), kept)
    expected = np.log1p(kept / kept.sum(axis=1, keepdims=True) * 1e4)
    np.testing.assert_allclose(_dense(out.X), expected, rtol=1e-5)


def test_normalized_values_without_counts_are_refused():
    with pytest.raises(PreprocessingError, match="raw counts"):
        PreprocessingService().filter_and_normalize_cells(
            _cellxgene(with_counts=False), **FILTER
        )


def test_the_notebook_filters_the_same_cells():
    source = _cellxgene()
    live, _, ir = PreprocessingService().filter_and_normalize_cells(source, **FILTER)
    replay = _replay(ir, source)
    assert list(replay.obs_names) == list(live.obs_names)
    np.testing.assert_allclose(_dense(replay.X), _dense(live.X), rtol=1e-5)


def test_the_qc_report_reads_mito_from_the_symbols():
    metrics = QualityService()._calculate_qc_metrics_from_adata(_cellxgene())
    np.testing.assert_allclose(metrics["mt_pct"].to_numpy(), _mito_pct(), rtol=1e-5)


def test_the_qc_notebook_reads_the_same_genes():
    source = _cellxgene()
    live, _, ir = QualityService().assess_quality(
        source,
        min_genes=1,
        max_genes=1000,
        max_mt_pct=12.0,
        max_ribo_pct=100.0,
        min_housekeeping_score=0.0,
    )
    replay = _replay(ir, source)
    np.testing.assert_allclose(
        replay.obs["mt_pct"].to_numpy(), live.obs["mt_pct"].to_numpy(), rtol=1e-5
    )
    np.testing.assert_allclose(live.obs["mt_pct"].to_numpy(), _mito_pct(), rtol=1e-5)


def test_log_normalized_values_without_a_mark_are_refused():
    # log2(CPM + 1), as a CELLxGENE file stores X, with no uns["log1p"] and no .raw
    adata = _cellxgene(with_counts=False)
    counts = _counts()
    adata.X = np.log2(counts / counts.sum(axis=1, keepdims=True) * 1e6 + 1)
    del adata.uns["log1p"]
    with pytest.raises(PreprocessingError, match="raw counts"):
        PreprocessingService().filter_and_normalize_cells(adata, **FILTER)


def test_non_integer_counts_are_filtered_as_they_are():
    # Counts after ambient-RNA correction are not whole numbers; cell totals differ
    adata = _cellxgene(with_counts=False)
    scale = 1 + 0.5 * np.arange(adata.n_obs)[:, None]
    adata.X = _counts() * scale + 0.3
    del adata.uns["log1p"]
    out, _, _ = PreprocessingService().filter_and_normalize_cells(adata, **FILTER)
    assert list(out.obs_names) == [f"cell{i}" for i in range(HIGH_MITO, 8)]
