"""D8 figure contract for lobster-proteomics (W8, step 5.5)."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

PROT = "proteins"
PROT_B = "proteins_platform_b"
PTM = "ptm_sites"
PEPTIDES = "peptides"
PROT_MODULES = "proteins_modules"
PROT_PTM = "proteins_ptm_normalized"


def _protein_adata(n=40, p=30, seed=0):
    """Three blocks of ten correlated proteins, so WGCNA finds modules."""
    rng = np.random.default_rng(seed)
    x = np.empty((n, p))
    for block in range(3):
        base = rng.normal(20, 1, (n, 1))
        x[:, block * 10 : (block + 1) * 10] = base + rng.normal(0, 0.05, (n, 10))
    x[rng.random((n, p)) < 0.02] = np.nan
    plates = ["p1", "p2", "p3", "p4"]
    obs = pd.DataFrame(
        {
            "group": ["a"] * (n // 2) + ["b"] * (n - n // 2),
            "time": list(range(1, n // 2 + 1)) * 2,
            "batch": ["b1", "b2"] * (n // 2),
            "plate_id": [plates[i % 4] for i in range(n)],
            "is_bridge": [i % 10 == 0 for i in range(n)],
            "trait": rng.normal(size=n),
            "event": (rng.random(n) > 0.5).astype(int),
            "PFS_days": rng.integers(1, 30, n),
            "PFS_event": (rng.random(n) > 0.5).astype(int),
        },
        index=[f"s{i}" for i in range(n)],
    )
    var = pd.DataFrame({"LOD": np.full(p, 15.0)}, index=[f"P{i}" for i in range(p)])
    return ad.AnnData(X=x, obs=obs, var=var)


def _store_proteins(dm, monkeypatch):
    dm.store_modality(PROT, _protein_adata())


def _store_two_platforms(dm, monkeypatch):
    _store_proteins(dm, monkeypatch)
    dm.store_modality(PROT_B, _protein_adata(seed=1), parent_name=PROT)


def _store_modules(dm, monkeypatch):
    """A copy that already carries WGCNA module assignments and eigengenes."""
    _store_proteins(dm, monkeypatch)
    from lobster.services.analysis.proteomics_network_service import WGCNALiteService

    mods, _, _ = WGCNALiteService().identify_modules(
        dm.get_modality(PROT).copy(), min_module_size=5
    )
    dm.store_modality(PROT_MODULES, mods, parent_name=PROT)


def _store_ptm(dm, monkeypatch):
    _store_proteins(dm, monkeypatch)
    rng = np.random.default_rng(2)
    n, p = 40, 8
    obs = _protein_adata().obs.copy()
    var = pd.DataFrame(
        {
            "protein_id": [f"P{i % 30}" for i in range(p)],
            "site": [f"S{i + 1}" for i in range(p)],
        },
        index=[f"P{i % 30}_S{i + 1}" for i in range(p)],
    )
    dm.store_modality(PTM, ad.AnnData(X=rng.normal(10, 1, (n, p)), obs=obs, var=var))


def _store_ptm_normalized(dm, monkeypatch):
    """A PTM copy that already carries the protein-normalised values."""
    _store_ptm(dm, monkeypatch)
    from lobster.services.analysis.proteomics_analysis_service import (
        ProteomicsAnalysisService,
    )

    service = ProteomicsAnalysisService()
    out, _, _ = service.normalize_ptm_to_protein(
        dm.get_modality(PTM).copy(), protein_adata=dm.get_modality(PROT).copy()
    )
    dm.store_modality(PROT_PTM, out, parent_name=PTM)


def _store_proteins_with_de(dm, monkeypatch):
    """A protein copy that already carries fold changes, for kinase enrichment."""
    _store_proteins(dm, monkeypatch)
    adata = dm.get_modality(PROT).copy()
    rng = np.random.default_rng(3)
    # Phosphosite names let the built-in kinase-substrate map score AKT1 (>= 3 substrates).
    sites = ["GSK3B_S9", "FOXO3_S253", "MTOR_S1261", "BAD_S136", "TSC2_S939"]
    adata.var_names = list(sites) + [f"P{i}" for i in range(adata.n_vars - len(sites))]
    adata.var["log2_fold_change"] = rng.normal(1.5, 0.5, adata.n_vars)
    adata.var["p_value"] = rng.random(adata.n_vars)
    dm.store_modality("proteins_de", adata, parent_name=PROT)


def _store_peptides(dm, monkeypatch):
    seqs = ["MKTAYIAKQR", "GILGFVFTL", "KVPRNQDWL", "LLGATCMFV", "AAGIGILTV"]
    obs = pd.DataFrame(
        {
            "sequence": seqs,
            "length": [len(s) for s in seqs],
            "intensity": np.linspace(1.0, 5.0, len(seqs)),
        },
        index=[f"pep{i}" for i in range(len(seqs))],
    )
    var = pd.DataFrame(
        {"protein_id": ["P0", "P1"]},
        index=["s1", "s2"],
    )
    dm.store_modality(
        PEPTIDES,
        ad.AnnData(X=np.ones((len(seqs), 2)), obs=obs, var=var),
    )


def _store_fasta(dm, monkeypatch):
    _store_peptides(dm, monkeypatch)
    path = dm.workspace_path / "peptides.fa"
    path.write_text(">p1\nMKTAYIAKQR\n>p2\nGILGFVFTL\n")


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
class TestProteomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.proteomics_expert"
    factory_name = "proteomics_expert"

    figure_contract_skips = {
        "import_ptm_sites": "needs a PTM site export file",
        "import_affinity_data": "needs an affinity (OLINK/SomaScan) export file",
    }

    def figure_tool_cases(self):
        fx = Path(__file__).parent.parent / "fixtures"
        return [
            FigureToolCase(
                "import_proteomics_data",
                {"file_path": str(fx / "expression.csv")},
                lambda dm, mp: None,
                _check("import"),
            ),
            FigureToolCase(
                "assess_proteomics_quality",
                {"modality_name": PROT},
                _store_proteins,
                _check("quality"),
            ),
            FigureToolCase(
                "filter_proteomics_data",
                {"modality_name": PROT},
                _store_proteins,
                _check("filter"),
            ),
            FigureToolCase(
                "normalize_proteomics_data",
                {"modality_name": PROT},
                _store_proteins,
                _check("normaliz"),
            ),
            FigureToolCase(
                "correct_batch_effects",
                {"modality_name": PROT},
                _store_proteins,
                _check("batch"),
            ),
            FigureToolCase(
                "impute_missing_values",
                {"modality_name": PROT},
                _store_proteins,
                _check("imput"),
            ),
            FigureToolCase(
                "select_variable_proteins",
                {"modality_name": PROT},
                _store_proteins,
                _check("variable"),
            ),
            FigureToolCase(
                "validate_antibody_specificity",
                {"modality_name": PROT},
                _store_proteins,
                _check("antibody"),
            ),
            FigureToolCase(
                "correct_plate_effects",
                {"modality_name": PROT, "plate_column": "plate_id"},
                _store_proteins,
                _check("plate"),
            ),
            FigureToolCase(
                "assess_lod_quality",
                {"modality_name": PROT, "lod_column": "LOD"},
                _store_proteins,
                _check("LOD"),
            ),
            FigureToolCase(
                "normalize_bridge_samples",
                {"modality_name": PROT, "bridge_column": "is_bridge"},
                _store_proteins,
                _check("bridge"),
            ),
            FigureToolCase(
                "analyze_proteomics_patterns",
                {"modality_name": PROT},
                _store_proteins,
                _check("pattern"),
            ),
            FigureToolCase(
                "assess_cross_platform_concordance",
                {"modality_name_1": PROT, "modality_name_2": PROT_B},
                _store_two_platforms,
                _check("concordance"),
            ),
            FigureToolCase(
                "summarize_peptide_to_protein",
                {"modality_name": PEPTIDES, "protein_column": "protein_id"},
                _store_peptides,
                _check("protein"),
            ),
            FigureToolCase(
                "normalize_ptm_to_protein",
                {
                    "ptm_modality_name": PTM,
                    "protein_modality_name": PROT,
                },
                _store_ptm,
                _check("ptm"),
            ),
        ]


@pytest.mark.contract
class TestProteomicsDEAnalysisExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.de_analysis_expert"
    factory_name = "de_analysis_expert"

    figure_contract_skips = {
        "run_pathway_enrichment": "needs pathway database access (gseapy libraries or network)",
        "run_string_network_analysis": "needs STRING network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "find_differential_proteins",
                {"modality_name": PROT, "group_column": "group"},
                _store_proteins,
                _check("differential"),
            ),
            FigureToolCase(
                "run_time_course_analysis",
                {"modality_name": PROT, "time_column": "time"},
                _store_proteins,
                _check("time course"),
            ),
            FigureToolCase(
                "run_correlation_analysis",
                {"modality_name": PROT, "target_column": "trait"},
                _store_proteins,
                _check("correlation"),
            ),
            FigureToolCase(
                "run_differential_ptm_analysis",
                {
                    "modality_name": PTM,
                    "protein_modality_name": PROT,
                    "group_column": "group",
                },
                _store_ptm,
                _check("ptm"),
            ),
            FigureToolCase(
                "run_kinase_enrichment",
                {"modality_name": "proteins_de"},
                _store_proteins_with_de,
                _check("kinase"),
            ),
        ]


@pytest.mark.contract
class TestBiomarkerDiscoveryExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.biomarker_discovery_expert"
    factory_name = "biomarker_discovery_expert"

    figure_contract_skips = {
        "select_biomarker_panel": "case lives in TestBiomarkerPanelFigureContract",
        "evaluate_biomarker_panel": "case lives in TestBiomarkerPanelFigureContract",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "identify_coexpression_modules",
                {"modality_name": PROT, "min_module_size": 5},
                _store_proteins,
                _check("module"),
            ),
            FigureToolCase(
                "correlate_modules_with_traits",
                {"modality_name": PROT_MODULES, "trait_columns": ["trait"]},
                _store_modules,
                _check("correlation"),
            ),
            FigureToolCase(
                "perform_survival_analysis",
                {"modality_name": PROT},
                _store_proteins,
                _check("survival"),
            ),
            FigureToolCase(
                "find_survival_biomarkers",
                {"modality_name": PROT},
                _store_proteins,
                _check("biomarker"),
            ),
            FigureToolCase(
                "extract_hub_proteins",
                {"modality_name": PROT_MODULES},
                _store_modules,
                _check("hub"),
            ),
        ]


@pytest.mark.contract
class TestBiomarkerPanelFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.biomarker_discovery_expert"
    factory_name = "biomarker_discovery_expert"

    figure_contract_skips = {
        name: "has a case in TestBiomarkerDiscoveryExpertFigureContract"
        for name in (
            "identify_coexpression_modules",
            "correlate_modules_with_traits",
            "perform_survival_analysis",
            "find_survival_biomarkers",
            "extract_hub_proteins",
        )
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "select_biomarker_panel",
                {"modality_name": PROT, "target_column": "event"},
                _store_proteins,
                _check("panel"),
            ),
            FigureToolCase(
                "evaluate_biomarker_panel",
                {
                    "modality_name": PROT,
                    "target_column": "event",
                    "proteins": [f"P{i}" for i in range(6)],
                },
                _store_proteins,
                _check("panel"),
            ),
        ]


@pytest.mark.contract
class TestPeptideExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.peptide_expert"
    factory_name = "peptide_expert"

    figure_contract_skips = {
        "annotate_peptide_activity": "needs DBAASP network access",
    }

    def figure_tool_cases(self):
        fasta = _store_fasta
        return [
            FigureToolCase(
                "import_peptide_sequences",
                {"file_path": "peptides.fa"},
                fasta,
                _check("complete"),
            ),
            FigureToolCase(
                "calculate_peptide_properties",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _check("complete"),
            ),
            FigureToolCase(
                "predict_peptide_activity",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _check("complete"),
            ),
            FigureToolCase(
                "simulate_enzymatic_digestion",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _check("complete"),
            ),
            FigureToolCase(
                "filter_peptides",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _check("complete"),
            ),
            FigureToolCase(
                "generate_peptide_variants",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _check("complete"),
            ),
        ]
