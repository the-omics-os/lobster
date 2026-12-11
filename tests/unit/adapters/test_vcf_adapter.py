"""VCFAdapter stores what the VCF says: one row per ALT, missing calls as missing, INFO AF, the build."""

import numpy as np
import pytest

pytest.importorskip("cyvcf2")

from lobster.core.adapters.genomics.vcf_adapter import VCFAdapter  # noqa: E402

SAMPLES = [f"S{i}" for i in range(1, 7)]
HEADER = [
    "##fileformat=VCFv4.2",
    "##reference=GRCh37",
    "##contig=<ID=22,length=51304566>",
    '##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency">',
    '##FILTER=<ID=LowQual,Description="Low quality">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(SAMPLES),
]
CYCLE = [
    ["0/0", "0/1", "1/1", "0/1", "0/0", "0/1"],
    ["0/1", "0/0", "0/1", "1/1", "0/0", "0/0"],
    ["1/1", "0/1", "0/0", "0/1", "0/1", "0/0"],
]


def write_vcf(path, n_plain=20, header=HEADER):
    pos = 16050000
    rows = [
        # A -> C,T: S1 T/T, S2 C/T, S3 C/C, S4 A/T, S5 A/A, S6 A/C
        ["22", pos, "ms1", "A", "C,T", 60, "PASS", "AF=0.25,0.33", "GT"]
        + ["2/2", "1/2", "1/1", "0/2", "0/0", "0/1"],
        ["22", pos + 100, "mis1", "G", "A", 60, "PASS", "AF=0.3", "GT"]
        + ["0/1", "./.", "1/1", "0/0", "0/1", "0/0"],
        ["22", pos + 200, "lq1", "C", "T", 5, "LowQual", "AF=0.1", "GT"]
        + ["0/1", "0/0", "0/0", "0/0", "0/0", "0/0"],
    ]
    for i in range(n_plain):
        rows.append(
            ["22", pos + 1000 * (i + 1), f"rs{i + 1}", "A", "G", 60, "PASS", "AF=0.3"]
            + ["GT", *CYCLE[i % 3]]
        )
    path.write_text(
        "\n".join(header)
        + "\n"
        + "\n".join("\t".join(map(str, r)) for r in rows)
        + "\n"
    )
    return path


@pytest.fixture
def vcf(tmp_path):
    return write_vcf(tmp_path / "g_synth.vcf")


def column(adata, variant):
    return adata[:, variant].layers["GT"].ravel().tolist()


def test_multiallelic_split_per_alt(vcf):
    adata = VCFAdapter().from_source(vcf)
    rows = adata.var[adata.var["ID"] == "ms1"]
    assert rows["ALT"].tolist() == ["C", "T"]
    c, t = rows.index
    # dosage of C, then of T, per sample
    assert column(adata, c) == [0, 1, 2, 0, 0, 1]
    assert column(adata, t) == [2, 1, 0, 1, 0, 0]
    assert rows["AF"].round(2).tolist() == [0.25, 0.33]
    assert adata.uns["multiallelic"] == {"sites": 1, "rows": 2}


def test_missing_call_is_missing(vcf):
    adata = VCFAdapter().from_source(vcf)
    mis1 = adata.var.index[adata.var["ID"] == "mis1"][0]
    assert column(adata, mis1) == [1, -1, 2, 0, 1, 0]
    assert adata.var.loc[mis1, "missing_rate"] == pytest.approx(1 / 6)
    assert adata.var.loc[mis1, "maf"] == pytest.approx(0.4)
    assert 3 not in np.unique(adata.layers["GT"])


def test_info_af_read(vcf):
    adata = VCFAdapter().from_source(vcf)
    assert adata.var["AF"].notna().all()
    assert adata.var.loc[adata.var["ID"] == "rs1", "AF"].round(2).tolist() == [0.3]


@pytest.mark.parametrize(
    "max_variants, truncated, n_sites",
    [(5, True, 5), (22, False, 22), (1000, False, 22)],
)
def test_truncation_flag_exact(vcf, max_variants, truncated, n_sites):
    adata = VCFAdapter().from_source(vcf, max_variants=max_variants)
    assert adata.uns["truncated"] is truncated
    # ms1 is one site stored as two rows
    assert adata.n_vars == n_sites + 1


def test_genome_build_kept(vcf, tmp_path):
    adata = VCFAdapter().from_source(vcf)
    assert adata.uns["vcf_metadata"]["reference"] == "GRCh37"
    assert adata.uns["genome_build"] == "GRCh37"

    by_length = [h for h in HEADER if not h.startswith("##reference")]
    by_length[1] = "##contig=<ID=22,length=50818468>"
    adata = VCFAdapter().from_source(write_vcf(tmp_path / "b38.vcf", header=by_length))
    assert adata.uns["genome_build"] == "GRCh38"

    silent = [h for h in by_length if not h.startswith("##contig")]
    adata = VCFAdapter().from_source(write_vcf(tmp_path / "none.vcf", header=silent))
    assert adata.uns["genome_build"] is None
