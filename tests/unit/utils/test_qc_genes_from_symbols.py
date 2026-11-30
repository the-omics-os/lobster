"""Mitochondrial and ribosomal genes are found by what they are, not by an id prefix.

A CELLxGENE file indexes genes by Ensembl id and keeps the symbols in
var["feature_name"]. The Ensembl rule matched the id prefixes ENSG00000198 and
ENSG00000210: on such a file it flagged 336 genes, 325 of them nuclear (IRAK4,
NOL8, ...), and missed MT-ND4L and MT-ATP8. The adapter read only
var["gene_symbol"], so on load it flagged no gene at all, and that column stood.
"""

import anndata
import numpy as np
import pandas as pd
import pytest

from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter
from lobster.core.utils.gene_annotation import (
    ANNOTATE_QC_GENES_HELPER,
    annotate_qc_genes,
)

# Ensembl id -> symbol, as a public CELLxGENE file lists them
GENES = {
    "ENSG00000198888": "MT-ND1",
    "ENSG00000198804": "MT-CO1",
    "ENSG00000212907": "MT-ND4L",
    "ENSG00000228253": "MT-ATP8",
    "ENSG00000210082": "MT-RNR2",
    "ENSG00000198001": "IRAK4",
    "ENSG00000198000": "NOL8",
    "ENSG00000075624": "ACTB",
    "ENSG00000100316": "RPL3",
    "ENSG00000137154": "RPS6",
}
MT = {"MT-ND1", "MT-CO1", "MT-ND4L", "MT-ATP8", "MT-RNR2"}
RIBO = {"RPL3", "RPS6"}


def _adata(ids, var=None):
    return anndata.AnnData(
        X=np.ones((3, len(ids))),
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(3)]),
        var=pd.DataFrame(var or {}, index=ids),
    )


def _flagged(adata, column):
    return set(adata.var.index[adata.var[column].to_numpy(dtype=bool)])


def _notebook_annotate():
    namespace = {}
    exec(  # nosec B102 # Trusted repository helper on synthetic inputs.
        ANNOTATE_QC_GENES_HELPER, namespace
    )
    return namespace["annotate_qc_genes"]


@pytest.fixture(params=["runtime", "notebook"])
def annotate(request):
    return annotate_qc_genes if request.param == "runtime" else _notebook_annotate()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_symbols_are_used_when_the_index_is_ensembl(annotate):
    ids = list(GENES)
    adata = _adata(ids, {"feature_name": [GENES[i] for i in ids]})
    annotate(adata)
    assert {GENES[i] for i in _flagged(adata, "mt")} == MT
    assert {GENES[i] for i in _flagged(adata, "ribo")} == RIBO


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ensembl_ids_alone_are_matched_exactly(annotate):
    adata = _adata(list(GENES))
    annotate(adata)
    assert {GENES[i] for i in _flagged(adata, "mt")} == MT


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_versioned_ensembl_id_is_matched(annotate):
    ids = [f"{i}.3" for i in GENES]
    adata = _adata(ids)
    annotate(adata)
    assert {GENES[i.split(".")[0]] for i in _flagged(adata, "mt")} == MT


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_mouse_ensembl_ids_alone_are_matched_exactly(annotate):
    # mt-Nd1, mt-Nd4l (outside the ENSMUSG000000643xx run) and nuclear Actb
    adata = _adata(["ENSMUSG00000064341", "ENSMUSG00000065947", "ENSMUSG00000029580"])
    annotate(adata)
    assert _flagged(adata, "mt") == {"ENSMUSG00000064341", "ENSMUSG00000065947"}


def test_the_adapter_flags_the_same_genes_on_load():
    ids = list(GENES)
    adata = _adata(ids, {"feature_name": [GENES[i] for i in ids]})
    adata = TranscriptomicsAdapter("single_cell")._flag_special_genes(adata)
    assert {GENES[i] for i in _flagged(adata, "mt")} == MT
    assert {GENES[i] for i in _flagged(adata, "ribo")} == RIBO


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_stored_column_that_flags_no_gene_is_detected_again(annotate):
    # A file saved before this fix carries var["mt"] with no gene flagged
    ids = list(GENES)
    adata = _adata(
        ids, {"feature_name": [GENES[i] for i in ids], "mt": [False] * len(ids)}
    )
    annotate(adata)
    assert {GENES[i] for i in _flagged(adata, "mt")} == MT


def test_the_adapter_redoes_the_share_when_it_redoes_the_flags():
    ids = list(GENES)
    adata = _adata(
        ids, {"feature_name": [GENES[i] for i in ids], "mt": [False] * len(ids)}
    )
    adata.obs["pct_counts_mt"] = 0.0
    adata = TranscriptomicsAdapter("single_cell")._flag_special_genes(adata)
    # X holds one count per gene and 5 of the 10 genes are mitochondrial
    np.testing.assert_allclose(adata.obs["pct_counts_mt"].to_numpy(), 50.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rat_symbols_are_matched(annotate):
    adata = _adata(["Mt-co1", "Mt-nd1", "Rpl3", "Actb"])
    annotate(adata)
    assert _flagged(adata, "mt") == {"Mt-co1", "Mt-nd1"}
    assert _flagged(adata, "ribo") == {"Rpl3"}
