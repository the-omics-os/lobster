"""D8 figure contract for lobster-genomics."""

import re
from importlib.util import find_spec
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MOD = "variants"
GWAS = "variants_gwas"
# cyvcf2 does not install on native Windows, where load_vcf asks for WSL 2 instead.
HAS_CYVCF2 = find_spec("cyvcf2") is not None


def _store(dm, monkeypatch):
    rng = np.random.default_rng(42)
    n_samples, n_variants = 40, 60
    genotypes = rng.choice(
        [0, 1, 2], size=(n_samples, n_variants), p=[0.7, 0.25, 0.05]
    ).astype(float)
    genotypes[rng.random((n_samples, n_variants)) < 0.02] = -1
    a = ad.AnnData(X=genotypes)
    a.obs = pd.DataFrame(
        {
            "phenotype": rng.normal(size=n_samples),
            "sex": rng.integers(0, 2, n_samples),
            "sample_qc_pass": [True] * n_samples,
        },
        index=[f"s{i}" for i in range(n_samples)],
    )
    a.var = pd.DataFrame(
        {
            "CHROM": ["22"] * n_variants,
            "POS": np.arange(16050000, 16050000 + n_variants),
            "REF": rng.choice(list("ACGT"), n_variants),
            "ALT": rng.choice(list("ACGT"), n_variants),
        },
        index=[f"rs{i}" for i in range(n_variants)],
    )
    a.layers["GT"] = genotypes.copy()
    dm.store_modality(MOD, a)

    # A QC-assessed copy (filter_* and PCA refuse data without QC metrics) and a
    # GWAS copy with p-values (clump_results needs them).
    from lobster.services.analysis.gwas_service import GWASService
    from lobster.services.quality.genomics_quality_service import GenomicsQualityService

    qc = GenomicsQualityService()
    imputed = a.copy()
    imputed.X = np.nan_to_num(np.asarray(imputed.X, dtype=float), nan=0.0)
    imputed.X[imputed.X < 0] = 0
    imputed.layers["GT"] = np.asarray(imputed.X, dtype=float).copy()
    qc_adata, _, _ = qc.assess_quality(imputed)
    dm.store_modality(MOD + "_qc", qc_adata, parent_name=MOD)

    gwas = GWASService()
    gwas_adata, _, _ = gwas.run_gwas(qc_adata.copy(), phenotype="phenotype")
    dm.store_modality(GWAS, gwas_adata, parent_name=MOD)


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(
            r"\s*(❌\s*)?(error|not available)", first
        ), f"reply is an error: {text[:400]}"
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"

    return check


@pytest.mark.contract
class TestGenomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.genomics.genomics_expert"
    factory_name = "genomics_expert"

    figure_contract_skips = {
        "load_plink": "needs the optional bed-reader extra (lobster-ai[plink])",
        "annotate_variants": "needs genebe / Ensembl VEP network access",
        **({} if HAS_CYVCF2 else {"load_vcf": "needs cyvcf2 (WSL 2 on Windows)"}),
    }

    def figure_tool_cases(self):
        vcf = Path(__file__).parent.parent / "fixtures" / "mini.vcf"
        load_vcf = FigureToolCase(
            "load_vcf",
            {"file_path": str(vcf), "modality_name": "vcf_data"},
            lambda dm, mp: None,
            _check("load"),
        )
        return ([load_vcf] if HAS_CYVCF2 else []) + [
            FigureToolCase(
                "assess_quality", {"modality_name": MOD}, _store, _check("complete")
            ),
            FigureToolCase(
                "filter_samples",
                {"modality_name": MOD + "_qc", "min_call_rate": 0.5},
                _store,
                _check("filter"),
            ),
            FigureToolCase(
                "filter_variants",
                {"modality_name": MOD + "_qc", "min_call_rate": 0.5},
                _store,
                _check("filter"),
            ),
            FigureToolCase("ld_prune", {"modality_name": MOD}, _store, _check("prune")),
            FigureToolCase(
                "compute_kinship", {"modality_name": MOD}, _store, _check("kinship")
            ),
            FigureToolCase(
                "run_gwas",
                {"modality_name": MOD, "phenotype": "phenotype"},
                _store,
                _check("gwas"),
            ),
            FigureToolCase(
                "calculate_pca", {"modality_name": MOD + "_qc"}, _store, _check("pca")
            ),
            FigureToolCase(
                "clump_results", {"modality_name": GWAS}, _store, _check("clump")
            ),
        ]


@pytest.mark.contract
class TestVariantAnalysisExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.genomics.variant_analysis_expert"
    factory_name = "variant_analysis_expert"

    figure_contract_skips = {
        "predict_consequences": "needs network access (sequence-effect service)",
        "query_population_frequencies": "needs the gnomAD network service",
        "query_clinical_databases": "needs the ClinVar network service",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "normalize_variants", {"modality_name": MOD}, _store, _check("normaliz")
            ),
            FigureToolCase(
                "prioritize_variants",
                {"modality_name": MOD},
                _store,
                _check("prioritiz"),
            ),
        ]
