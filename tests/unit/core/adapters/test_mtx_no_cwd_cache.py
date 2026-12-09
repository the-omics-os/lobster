"""Loading a 10X MTX folder writes nothing into the current directory.

scanpy's read_10x_mtx(cache=True) writes an .h5ad copy under ./cache/, relative
to the working directory, which can be read-only (a Cloud worker) or not the
user's to write in.
"""

from __future__ import annotations

import gzip

import numpy as np
from scipy import io, sparse

from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter


def _write_10x_v3(folder):
    folder.mkdir()
    counts = sparse.random(4, 3, density=0.5, format="coo", random_state=0)
    counts.data = np.ceil(counts.data * 10)
    with gzip.open(folder / "matrix.mtx.gz", "wb") as f:
        io.mmwrite(f, counts)
    with gzip.open(folder / "features.tsv.gz", "wt") as f:
        f.writelines(f"ENSG{i}\tGENE{i}\tGene Expression\n" for i in range(4))
    with gzip.open(folder / "barcodes.tsv.gz", "wt") as f:
        f.writelines(f"CELL{i}-1\n" for i in range(3))


def test_mtx_load_leaves_the_working_directory_empty(tmp_path, monkeypatch):
    data = tmp_path / "filtered_feature_bc_matrix"
    _write_10x_v3(data)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    adata = TranscriptomicsAdapter()._load_mtx_data(data)

    assert adata.shape == (3, 4)
    assert list(cwd.iterdir()) == []
