"""Read roles that FASTQLoader records for the files of one SRA run."""

import gzip
from types import SimpleNamespace

import pytest

from lobster.services.data_access.sra_download_service import FASTQLoader

QUEUE_ENTRY = SimpleNamespace(entry_id="q1", dataset_id="SRR9999999", database="sra")


def _fastq_files(tmp_path, names):
    paths = []
    for name in names:
        path = tmp_path / name
        with gzip.open(path, "wt") as handle:
            handle.write("@r1\nACGT\n+\nIIII\n")
        paths.append(path)
    return paths


def test_paired_run_keeps_r1_and_r2(tmp_path):
    paths = _fastq_files(tmp_path, ["SRR1_1.fastq.gz", "SRR1_2.fastq.gz"])

    adata = FASTQLoader().create_fastq_anndata(
        paths, {"layout": "PAIRED", "platform": "ILLUMINA"}, QUEUE_ENTRY
    )

    assert list(adata.obs["read_type"]) == ["R1", "R2"]
    assert list(adata.obs_names) == ["SRR1_R1", "SRR1_R2"]
    assert adata.uns["fastq_files"]["read_roles"] == "from_file_names"


def test_run_with_more_than_two_files_has_unknown_read_roles(tmp_path):
    # 10x layout: _1 index, _2 barcode, _3 cDNA, _4 second index
    paths = _fastq_files(tmp_path, [f"SRR9999999_{i}.fastq.gz" for i in (1, 2, 3, 4)])

    with pytest.warns(UserWarning, match="SRR9999999 has 4 FASTQ files"):
        adata = FASTQLoader().create_fastq_anndata(
            paths, {"layout": "PAIRED", "platform": "ILLUMINA"}, QUEUE_ENTRY
        )

    assert list(adata.obs["read_type"]) == ["unknown"] * 4
    assert adata.obs_names.is_unique
    assert list(adata.obs_names) == [f"SRR9999999_{i}" for i in (1, 2, 3, 4)]
    files = adata.uns["fastq_files"]
    assert files["read_roles"] == "unknown"
    assert "do not pair _1 with _2" in files["read_roles_note"]


def test_two_runs_are_counted_separately(tmp_path):
    paths = _fastq_files(
        tmp_path,
        ["SRR1_1.fastq.gz", "SRR1_2.fastq.gz", "SRR2_1.fastq.gz", "SRR2_2.fastq.gz"],
    )

    adata = FASTQLoader().create_fastq_anndata(
        paths, {"layout": "PAIRED", "platform": "ILLUMINA"}, QUEUE_ENTRY
    )

    assert list(adata.obs["read_type"]) == ["R1", "R2", "R1", "R2"]
    assert adata.obs_names.is_unique
