"""Contract kit for the genomics experts: every bound tool runs on synthetic data.

Network tools (``predict_consequences``, ``lookup_variant``, ``get_ensembl_sequence``)
run on recorded Ensembl replies from ``tests/fixtures/recorded``. The PLINK trio is
written at test time from a seed; ``load_plink`` is the only optional dependency.
"""

import importlib.util
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from lobster.testing.contract_kit import (
    ChainCase,
    ChainStep,
    ParamEffectCase,
    RecordedResponse,
    RecordedResponseCase,
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
)

MOD = "variants"
GWAS = "variants_gwas"
QC = MOD + "_qc"
RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"
# cyvcf2 does not install on native Windows, where load_vcf asks for WSL 2 instead.
HAS_CYVCF2 = importlib.util.find_spec("cyvcf2") is not None
HAS_BED_READER = importlib.util.find_spec("bed_reader") is not None
MINI_VCF = Path(__file__).resolve().parents[1] / "fixtures" / "mini.vcf"


def cohort(n=200, m=40, seed=11, missing=0.02):
    """A synthetic cohort: a quantitative trait driven by variant 0, and ``missing``
    uncalled genotypes (2% by default; 0 gives a fully called cohort)."""
    rng = np.random.default_rng(seed)
    g = rng.binomial(2, 0.3, size=(n, m)).astype(float)
    g[rng.random((n, m)) < missing] = -1
    adata = ad.AnnData(X=g.copy())
    adata.obs_names = [f"s{i}" for i in range(n)]
    adata.var_names = [f"v{j}" for j in range(m)]
    adata.var["CHROM"] = "22"
    adata.var["POS"] = 16050000 + np.arange(m)
    adata.var["REF"] = rng.choice(list("ACGT"), m)
    adata.var["ALT"] = rng.choice(list("ACGT"), m)
    adata.obs["phenotype"] = 170 + 3 * g[:, 0] + rng.normal(0, 3, n)
    adata.obs["sample_qc_pass"] = True
    adata.layers["GT"] = g.copy()
    adata.uns["genome_build"] = "GRCh38"
    return adata


def store_cohort(dm, mp=None):
    dm.store_modality(MOD, cohort())


def store_with_qc(dm, mp=None):
    """The cohort and its assess_quality result, as the filter and PCA tools need it."""
    from lobster.services.quality.genomics_quality_service import GenomicsQualityService

    store_cohort(dm)
    qc_adata, _, _ = GenomicsQualityService().assess_quality(
        dm.get_modality(MOD).copy()
    )
    dm.store_modality(QC, qc_adata, parent_name=MOD)


def store_called(dm, mp=None):
    """A fully called cohort: PCA refuses any uncalled genotype, so its cases use this."""
    dm.store_modality(MOD, cohort(missing=0.0))


def store_called_qc(dm, mp=None):
    """The fully called cohort and its assess_quality result."""
    from lobster.services.quality.genomics_quality_service import GenomicsQualityService

    store_called(dm)
    qc_adata, _, _ = GenomicsQualityService().assess_quality(
        dm.get_modality(MOD).copy()
    )
    dm.store_modality(QC, qc_adata, parent_name=MOD)


def store_annotated(dm, mp=None):
    """Three variants at the coordinate of the recorded TP53 reply, with one
    uncalled genotype (-1), as load_vcf writes a ./. call."""
    adata = ad.AnnData(X=np.array([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, -1.0, 1.0]]))
    adata.var_names = ["v0", "v1", "v2"]
    adata.var["CHROM"] = "17"
    adata.var["POS"] = 7676154 + np.arange(3)
    adata.var["REF"] = "G"
    adata.var["ALT"] = "C"
    adata.layers["GT"] = adata.X.copy()
    adata.uns["genome_build"] = "GRCh38"
    dm.store_modality(MOD, adata)


def store_scored(dm, mp=None):
    """The annotated modality that predict_consequences would store."""
    store_annotated(dm)
    adata = dm.get_modality(MOD).copy()
    adata.var["consequence"] = "missense_variant"
    adata.var["transcript_id"] = "ENST00000269305"
    adata.var["gene_symbol"] = "TP53"
    adata.var["gnomad_af"] = [0.6268, None, 0.01]
    adata.var["clinvar_significance"] = [
        "uncertain_significance,benign,likely_benign,pathogenic",
        None,
        "Pathogenic",
    ]
    adata.var["sift_prediction"] = ["tolerated", None, "deleterious"]
    dm.store_modality(MOD, adata)


if HAS_BED_READER:
    import bed_reader

    _rng = np.random.default_rng(5)
    _n, _m = 200, 20
    _g = _rng.binomial(2, 0.3, size=(_n, _m)).astype(np.float32)
    PLINK_BED = Path(tempfile.mkdtemp(prefix="lobster_plink_")) / "g_synth.bed"
    bed_reader.to_bed(
        str(PLINK_BED),
        _g,
        properties={
            "fid": [f"f{i}" for i in range(_n)],
            "iid": [f"s{i}" for i in range(_n)],
            "sex": np.where(np.arange(_n) % 2, 1, 2),
            "pheno": np.where(np.arange(_n) % 2, 2.0, 1.0),
            "chromosome": ["1"] * _m,
            "sid": [f"rs{j}" for j in range(_m)],
            "bp_position": [1000 * (j + 1) for j in range(_m)],
            "allele_1": ["A"] * _m,
            "allele_2": ["G"] * _m,
        },
    )
else:
    PLINK_BED = Path(tempfile.mkdtemp(prefix="lobster_plink_")) / "g_synth.bed"
    # Reach the optional dependency check after the adapter validates all three paths.
    for suffix in (".bed", ".bim", ".fam"):
        PLINK_BED.with_suffix(suffix).touch()


def stored(name, *columns):
    """Succeeds when ``name`` is stored and its var holds ``columns``."""

    def check(reply, dm):
        assert name in dm.list_modalities(), str(reply)[:300]
        if columns:
            missing = [c for c in columns if c not in dm.get_modality(name).var]
            assert not missing, missing

    return check


def rows_kept(name):
    """The shape of the stored result, for a parameter effect."""

    def observe(dm, reply):
        return dm.get_modality(name).shape

    return observe


def annotated_variant(reply, dm):
    var = dm.get_modality(MOD + "_consequences").var
    assert var["gene_symbol"].tolist() == ["TP53"] * 3
    assert var["transcript_id"].tolist() == ["ENST00000269305"] * 3
    assert var["gnomad_af"].tolist() == pytest.approx([0.6268] * 3)
    assert var.loc["v0", "af_source"] == "gnomadg"
    assert (var["annotation_status"] == "ok").all()


def priority_scores(reply, dm):
    var = dm.get_modality(MOD + "_prioritized").var
    # v2: missense 0.3 + rare 0.2 + pathogenicity capped at 0.3;
    # v0: missense + 0 + 0 (conflicting); v1: missense + 0 (missing AF) + 0
    assert var["priority_score"].tolist() == pytest.approx([0.3, 0.3, 0.7], abs=0.01)
    assert var["priority_rank"].tolist() == [2, 2, 1]
    assert var["af_available"].tolist() == [True, False, True]


def lookup_report(reply, dm):
    text = str(reply)
    assert "TP53" in text and "ENST00000269305" in text, text[:400]
    assert "Research prioritization, not a diagnosis" in text


def sequence_report(reply, dm):
    text = str(reply)
    assert "ENST00000269305" in text and "2,512 bases" in text, text[:400]


TP53_REGION = RecordedResponse(
    r"rest\.ensembl\.org/vep/human/region/17:76761",
    RECORDED / "vep_region_rs1042522_mane.json",
)
RS1042522 = RecordedResponse(
    r"rest\.ensembl\.org/vep/(human|homo_sapiens)/id/rs1042522",
    RECORDED / "vep_region_rs1042522_mane.json",
)
TP53_CDNA = RecordedResponse(
    r"rest\.ensembl\.org/sequence/id/ENST00000269305",
    RECORDED / "ensembl_sequence_enst00000269305_cdna.json",
)


class TestGenomicsExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.genomics.genomics_expert"
    factory_name = "genomics_expert"
    expected_tools = {
        "load_vcf",
        "load_plink",
        "assess_quality",
        "filter_samples",
        "filter_variants",
        "ld_prune",
        "compute_kinship",
        "run_gwas",
        "calculate_pca",
        "clump_results",
        "summarize_modality",
    }
    optional_tools = {"load_plink": "bed_reader", "load_vcf": "cyvcf2"}
    tool_contract_skips = {
        **(
            {}
            if HAS_BED_READER
            else {
                "load_plink": Skip(
                    SkipReason.OPTIONAL_DEPENDENCY,
                    "needs bed-reader (a required dependency of lobster-genomics)",
                    "bed-reader",
                    {"file_path": str(PLINK_BED), "modality_name": "x"},
                )
            }
        ),
        **(
            {}
            if HAS_CYVCF2
            else {
                "load_vcf": Skip(
                    SkipReason.OPTIONAL_DEPENDENCY,
                    "needs cyvcf2 (WSL 2 on Windows)",
                    "cyvcf2",
                    # a real file: the adapter checks the path before cyvcf2
                    {"file_path": str(MINI_VCF), "modality_name": "x"},
                )
            }
        ),
    }

    def tool_cases(self):
        return [
            *(
                [
                    ToolCase(
                        "load_vcf",
                        {"file_path": str(MINI_VCF), "modality_name": "vcf_data"},
                        None,
                        stored("vcf_data"),
                    )
                ]
                if HAS_CYVCF2
                else []
            ),
            *(
                [
                    ToolCase(
                        "load_plink",
                        {"file_path": str(PLINK_BED), "modality_name": "plink_data"},
                        None,
                        stored("plink_data"),
                    )
                ]
                if HAS_BED_READER
                else []
            ),
            ToolCase(
                "assess_quality",
                {"modality_name": MOD},
                store_cohort,
                stored(QC, "qc_pass"),
            ),
            ToolCase(
                "filter_samples",
                {"modality_name": QC, "min_call_rate": 0.99},
                store_with_qc,
                stored(QC + "_samples_filtered"),
            ),
            ToolCase(
                "filter_variants",
                {"modality_name": QC, "min_call_rate": 0.99},
                store_with_qc,
                stored(QC + "_variants_filtered"),
            ),
            ToolCase(
                "ld_prune",
                {"modality_name": MOD, "threshold": 0.2},
                store_cohort,
                stored(MOD + "_ld_pruned"),
            ),
            ToolCase(
                "compute_kinship",
                {"modality_name": MOD},
                store_cohort,
                stored(MOD + "_kinship"),
                writes=(
                    "obsm:kinship_matrix",
                    "uns:kinship_threshold",
                    "uns:related_pairs",
                ),
            ),
            ToolCase(
                "run_gwas",
                {"modality_name": MOD, "phenotype": "phenotype"},
                store_cohort,
                stored(MOD + "_gwas", "gwas_pvalue", "gwas_se"),
                writes=("var:gwas_*",),
            ),
            ToolCase(
                "calculate_pca",
                {"modality_name": QC},
                store_called_qc,
                stored(QC + "_pca"),
                writes=("obs:PC*", "obsm:X_pca", "uns:pca_variance_ratio"),
            ),
            ToolCase(
                "clump_results",
                {"modality_name": GWAS, "pvalue_threshold": 1.0},
                store_cohort_and_gwas,
                stored(GWAS + "_clumped", "clump_id"),
                writes=("uns:gwas_clumps", "var:clump_id"),
            ),
            ToolCase(
                "summarize_modality", {"modality_name": MOD}, store_cohort, stored(MOD)
            ),
        ]

    def param_effect_cases(self):
        return [
            ParamEffectCase(
                "filter_samples",
                {"modality_name": QC},
                "min_call_rate",
                (0.0, 0.99),
                store_with_qc,
                rows_kept(QC + "_samples_filtered"),
            ),
            ParamEffectCase(
                "filter_variants",
                {"modality_name": QC},
                "min_call_rate",
                (0.0, 0.99),
                store_with_qc,
                rows_kept(QC + "_variants_filtered"),
            ),
            ParamEffectCase(
                "ld_prune",
                {"modality_name": MOD},
                "threshold",
                (0.99, 0.01),
                store_cohort,
                rows_kept(MOD + "_ld_pruned"),
            ),
        ]

    def chain_cases(self):
        filtered = QC + "_variants_filtered"
        return [
            ChainCase(
                "quality, filter, structure, association, clump",
                store_called,
                [
                    ChainStep("assess_quality", {"modality_name": MOD}),
                    ChainStep("filter_variants", {"modality_name": QC}),
                    ChainStep(
                        "calculate_pca",
                        {"modality_name": filtered},
                        writes=("obs:PC*", "obsm:X_pca", "uns:pca_variance_ratio"),
                    ),
                    ChainStep(
                        "run_gwas",
                        {"modality_name": filtered + "_pca", "phenotype": "phenotype"},
                        writes=("var:gwas_*",),
                    ),
                    ChainStep(
                        "clump_results",
                        {"modality_name": filtered + "_pca_gwas"},
                        writes=("uns:gwas_clumps", "var:clump_id"),
                    ),
                ],
            )
        ]


def store_cohort_and_gwas(dm, mp=None):
    """The cohort and a GWAS result on it, as run_gwas stores it."""
    from lobster.services.analysis.gwas_service import GWASService

    store_cohort(dm)
    gwas_adata, _, _ = GWASService().run_gwas(
        dm.get_modality(MOD).copy(), phenotype="phenotype"
    )
    dm.store_modality(GWAS, gwas_adata, parent_name=MOD)


class TestVariantAnalysisExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.genomics.variant_analysis_expert"
    factory_name = "variant_analysis_expert"
    expected_tools = {
        "normalize_variants",
        "predict_consequences",
        "prioritize_variants",
        "lookup_variant",
        "get_ensembl_sequence",
        "summarize_modality",
    }

    # Network tools: each has a RecordedResponseCase that runs the recorded body
    tool_contract_skips = {
        "predict_consequences": Skip(
            SkipReason.NETWORK, "reads Ensembl VEP; runs in a recorded case"
        ),
        "lookup_variant": Skip(
            SkipReason.NETWORK, "reads Ensembl VEP; runs in a recorded case"
        ),
        "get_ensembl_sequence": Skip(
            SkipReason.NETWORK, "reads an Ensembl sequence; runs in a recorded case"
        ),
    }

    def tool_cases(self):
        return [
            ToolCase(
                "normalize_variants",
                {"modality_name": MOD},
                store_annotated,
                stored(MOD + "_normalized"),
            ),
            ToolCase(
                "prioritize_variants",
                {"modality_name": MOD},
                store_scored,
                priority_scores,
                writes=("var:priority_score", "var:priority_rank", "var:af_available"),
            ),
            ToolCase(
                "summarize_modality",
                {"modality_name": MOD},
                store_annotated,
                stored(MOD),
            ),
        ]

    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "predict_consequences",
                {"modality_name": MOD},
                store_annotated,
                annotated_variant,
                [TP53_REGION],
            ),
            RecordedResponseCase(
                "lookup_variant",
                {"notation": "rs1042522"},
                None,
                lookup_report,
                [RS1042522],
            ),
            RecordedResponseCase(
                "get_ensembl_sequence",
                {"ensembl_id": "ENST00000269305"},
                None,
                sequence_report,
                [TP53_CDNA],
            ),
        ]
