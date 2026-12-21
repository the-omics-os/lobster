"""The GEO service without scanpy: it imports, and the 10x path names what is missing."""

import gzip
import subprocess  # nosec B404 # the test runs fixed commands
import sys
from unittest.mock import MagicMock

import pytest

from lobster.services.data_access.geo.loaders.tenx import TenXGenomicsLoader

BLOCK_SCANPY = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "scanpy" or name.startswith("scanpy."):
            raise ImportError(f"No module named {name!r}")

sys.meta_path.insert(0, Block())
import lobster.services.data_access.geo_service
print("imported")
"""


def test_geo_service_imports_without_scanpy():
    run = subprocess.run(  # nosec B603 # fixed argument list, no shell
        [sys.executable, "-c", BLOCK_SCANPY], capture_output=True, text=True
    )

    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("imported")


def _standard_trio(target_dir_by_name):
    def download(url, local_path):
        name = local_path.name
        with gzip.open(local_path, "wt") as handle:
            handle.write(target_dir_by_name[name])
        return True

    return download


TRIO = {
    "matrix.mtx.gz": "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 3\n2 2 4\n",
    "barcodes.tsv.gz": "AAAC-1\nAAAG-1\n",
    "features.tsv.gz": "ENSG1\tGENE1\tGene Expression\nENSG2\tGENE2\tGene Expression\n",
}
FILES = [
    "ftp://x/GSE1_matrix.mtx.gz",
    "ftp://x/GSE1_barcodes.tsv.gz",
    "ftp://x/GSE1_features.tsv.gz",
]


def test_standard_10x_trio_without_scanpy_names_the_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "scanpy", None)  # import scanpy -> ImportError
    downloader = MagicMock()
    downloader.download_file.side_effect = _standard_trio(TRIO)
    loader = TenXGenomicsLoader(geo_downloader=downloader, cache_dir=tmp_path)

    with pytest.raises(ImportError, match="scanpy") as raised:
        loader.try_series_level_10x_trio(FILES, "GSE1")

    assert "lobster-transcriptomics" in str(raised.value)


def test_standard_10x_trio_loads_with_scanpy(tmp_path):
    pytest.importorskip("scanpy")
    downloader = MagicMock()
    downloader.download_file.side_effect = _standard_trio(TRIO)
    loader = TenXGenomicsLoader(geo_downloader=downloader, cache_dir=tmp_path)

    adata = loader.try_series_level_10x_trio(FILES, "GSE1")

    assert adata.shape == (2, 2)
    assert adata.X.sum() == 7
