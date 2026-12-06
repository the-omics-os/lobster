"""D8 figure contract for lobster-proteomics (W8, step 5.5)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

PROT = "proteins"
PROT_B = "proteins_platform_b"
PTM = "ptm_sites"


def _protein_adata(n=40, p=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(20, 1, (n, p))
    x[rng.random((n, p)) < 0.03] = np.nan
    obs = pd.DataFrame(
        {
            "group": ["a"] * (n // 2) + ["b"] * (n - n // 2),
            "time": list(range(1, n // 2 + 1)) * 2,
            "batch": ["b1", "b2"] * (n // 2),
            "plate": ["p1", "p2", "p3", "p4"] * (n // 4),
            "trait": rng.normal(size=n),
            "event": (rng.random(n) > 0.5).astype(int),
            "PFS_days": rng.integers(1, 30, n),
            "PFS_event": (rng.random(n) > 0.5).astype(int),
        },
        index=[f"s{i}" for i in range(n)],
    )
    var = pd.DataFrame(index=[f"P{i}" for i in range(p)])
    return ad.AnnData(X=x, obs=obs, var=var)


def _store_proteins(dm, monkeypatch):
    dm.store_modality(PROT, _protein_adata())


def _store_two_platforms(dm, monkeypatch):
    dm.store_modality(PROT, _protein_adata())
    b = _protein_adata(seed=1)
    b.var_names = [f"P{i}" for i in range(b.shape[1])]
    dm.store_modality(PROT_B, b)


def _store_modules(dm, monkeypatch):
    """A copy that already carries WGCNA module assignments."""
    _store_proteins(dm, monkeypatch)
    from lobster.services.analysis.proteomics_network_service import WGCNALiteService

    adata = dm.get_modality(PROT).copy()
    mods, _, _ = WGCNALiteService().identify_modules(adata, min_module_size=5)
    dm.store_modality(PROT + "_modules", mods, parent_name=PROT)


def _store_ptm(dm, monkeypatch):
    dm.store_modality(PROT, _protein_adata())
    ptm = _protein_adata(n=40, p=8, seed=2)
    ptm.var["protein"] = [f"P{i % 12}" for i in range(ptm.shape[1])]
    ptm.var["site"] = ["S1"] * ptm.shape[1]
    dm.store_modality(PTM, ptm)


def _reply(text):
    def check(reply, dm):
        assert (
            text.lower() in str(reply).lower()
        ), f"expected {text!r}: {str(reply)[:500]}"

    return check


@pytest.mark.contract
class TestProteomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.proteomics_expert"
    factory_name = "proteomics_expert"

    figure_contract_skips = {
        "import_proteomics_data": "needs a MaxQuant/DIA-NN export file",
        "import_ptm_sites": "needs a PTM site export file",
        "import_affinity_data": "needs an affinity (OLINK/SomaScan) export file",
        "normalize_ptm_to_protein": "needs a linked PTM-to-protein table",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "assess_proteomics_quality",
                {"modality_name": PROT},
                _store_proteins,
                _reply("quality"),
            ),
            FigureToolCase(
                "filter_proteomics_data",
                {"modality_name": PROT},
                _store_proteins,
                _reply("filter"),
            ),
            FigureToolCase(
                "normalize_proteomics_data",
                {"modality_name": PROT},
                _store_proteins,
                _reply("normaliz"),
            ),
            FigureToolCase(
                "correct_batch_effects",
                {"modality_name": PROT},
                _store_proteins,
                _reply("batch"),
            ),
            FigureToolCase(
                "impute_missing_values",
                {"modality_name": PROT},
                _store_proteins,
                _reply("imput"),
            ),
            FigureToolCase(
                "select_variable_proteins",
                {"modality_name": PROT},
                _store_proteins,
                _reply("variable"),
            ),
            FigureToolCase(
                "validate_antibody_specificity",
                {"modality_name": PROT},
                _store_proteins,
                _reply("antibody"),
            ),
            FigureToolCase(
                "correct_plate_effects",
                {"modality_name": PROT},
                _store_proteins,
                _reply("plate"),
            ),
            FigureToolCase(
                "assess_lod_quality",
                {"modality_name": PROT},
                _store_proteins,
                _reply("lod"),
            ),
            FigureToolCase(
                "normalize_bridge_samples",
                {"modality_name": PROT},
                _store_proteins,
                _reply("bridge"),
            ),
            FigureToolCase(
                "analyze_proteomics_patterns",
                {"modality_name": PROT},
                _store_proteins,
                _reply("pattern"),
            ),
            FigureToolCase(
                "assess_cross_platform_concordance",
                {"modality_name_1": PROT, "modality_name_2": PROT_B},
                _store_two_platforms,
                _reply("concordance"),
            ),
            FigureToolCase(
                "summarize_peptide_to_protein",
                {"modality_name": PROT},
                _store_proteins,
                _reply("peptide"),
            ),
        ]


@pytest.mark.contract
class TestProteomicsDEAnalysisExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.de_analysis_expert"
    factory_name = "de_analysis_expert"

    figure_contract_skips = {
        "run_pathway_enrichment": "needs pathway database access (gseapy libraries or network)",
        "run_kinase_enrichment": "needs the kinase-substrate library (network or reference build)",
        "run_string_network_analysis": "needs STRING network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "find_differential_proteins",
                {"modality_name": PROT, "group_column": "group"},
                _store_proteins,
                _reply("differential"),
            ),
            FigureToolCase(
                "run_time_course_analysis",
                {"modality_name": PROT, "time_column": "time"},
                _store_proteins,
                _reply("time"),
            ),
            FigureToolCase(
                "run_correlation_analysis",
                {"modality_name": PROT, "target_column": "trait"},
                _store_proteins,
                _reply("correlation"),
            ),
            FigureToolCase(
                "run_differential_ptm_analysis",
                {
                    "modality_name": PTM,
                    "protein_modality_name": PROT,
                    "group_column": "group",
                },
                _store_ptm,
                _reply("ptm"),
            ),
        ]


@pytest.mark.contract
class TestBiomarkerDiscoveryExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.biomarker_discovery_expert"
    factory_name = "biomarker_discovery_expert"

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "identify_coexpression_modules",
                {"modality_name": PROT, "min_module_size": 5},
                _store_proteins,
                _reply("module"),
            ),
            FigureToolCase(
                "correlate_modules_with_traits",
                {"modality_name": PROT + "_modules", "trait_columns": ["trait"]},
                _store_modules,
                _reply("trait"),
            ),
            FigureToolCase(
                "perform_survival_analysis",
                {"modality_name": PROT},
                _store_proteins,
                _reply("survival"),
            ),
            FigureToolCase(
                "find_survival_biomarkers",
                {"modality_name": PROT},
                _store_proteins,
                _reply("biomarker"),
            ),
            FigureToolCase(
                "select_biomarker_panel",
                {"modality_name": PROT, "target_column": "event"},
                _store_proteins,
                _reply("panel"),
            ),
            FigureToolCase(
                "evaluate_biomarker_panel",
                {"modality_name": PROT, "target_column": "event"},
                _store_proteins,
                _reply("panel"),
            ),
            FigureToolCase(
                "extract_hub_proteins",
                {"modality_name": PROT + "_modules"},
                _store_modules,
                _reply("hub"),
            ),
        ]


PEPTIDES = "peptides"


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
    dm.store_modality(PEPTIDES, ad.AnnData(X=np.ones((len(seqs), 2)), obs=obs))


def _store_fasta(dm, monkeypatch):
    _store_peptides(dm, monkeypatch)
    path = dm.workspace_path / "peptides.fa"
    path.write_text(">p1\nMKTAYIAKQR\n>p2\nGILGFVFTL\n")


@pytest.mark.contract
class TestPeptideExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.proteomics.peptide_expert"
    factory_name = "peptide_expert"

    figure_contract_skips = {}

    def figure_tool_cases(self):
        fasta = _store_fasta
        return [
            FigureToolCase(
                "import_peptide_sequences",
                {"file_path": "peptides.fa"},
                fasta,
                _reply("import"),
            ),
            FigureToolCase(
                "calculate_peptide_properties",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("properties"),
            ),
            FigureToolCase(
                "predict_peptide_activity",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("activity"),
            ),
            FigureToolCase(
                "simulate_enzymatic_digestion",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("digest"),
            ),
            FigureToolCase(
                "filter_peptides",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("filter"),
            ),
            FigureToolCase(
                "annotate_peptide_activity",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("annotat"),
            ),
            FigureToolCase(
                "generate_peptide_variants",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _reply("variant"),
            ),
        ]
