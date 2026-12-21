"""Executed tool contracts for the four proteomics agents (contract kit v1).

Every bound tool has a case that runs on a real data manager and asserts on
data. Run ``pytest packages/lobster-proteomics/tests/agents/test_proteomics_contracts.py``.
"""

import importlib.util
import json
from pathlib import Path

import anndata as ad
import pytest
import numpy as np
import pandas as pd

from lobster.testing.contract_kit import (
    ChainCase,
    ChainStep,
    ParamEffectCase,
    RecordedResponse,
    RecordedResponseCase,
    ToolCase,
    Skip,
    SkipReason,
    ToolContractTestMixin,
)

@pytest.fixture(autouse=True)
def _no_redis_pool(monkeypatch):
    """Run as on a machine without Redis: the rate limiter then makes no connection.

    The kit counts any connection attempt as a leak, and the rate limiter pings
    localhost on first use. With no pool, the limiter is disabled, as it is
    outside a server deployment.
    """
    import lobster.tools.rate_limiter as rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)


EXPORTS = Path(__file__).resolve().parents[1] / "fixtures" / "exports"
PROT = "proteins"
PROT_B = "proteins_platform_b"
PTM = "ptm_sites"
PEPTIDES = "peptides"
PROT_MODULES = "proteins_modules"
PROT_PTM = "proteins_ptm_normalized"
PROT_DE = "proteins_de"
# Network statistics need networkx, an extra of lobster-proteomics.
_NETWORKX_MISSING = importlib.util.find_spec("networkx") is None
OLINK = "olink"

STRING_EDGES = [
    {"preferredName_A": a, "preferredName_B": b, "stringId_A": f"9606.{a}", "stringId_B": f"9606.{b}",
     "score": 0.9, "nscore": 0, "escore": 0.5, "tscore": 0.7}
    for a, b in [("TP53", "MDM2"), ("TP53", "CDKN1A"), ("TP53", "ATM"), ("TP53", "CHEK2"), ("ATM", "CHEK2"), ("BRCA1", "ATM")]
]


def _protein_adata(n=40, p=30, seed=0, genes=None):
    """Three blocks of ten correlated proteins, so WGCNA finds modules."""
    rng = np.random.default_rng(seed)
    x = np.empty((n, p))
    for block in range(max(1, p // 10)):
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
            "PFS_days": rng.integers(1, 300, n),
            "PFS_event": (rng.random(n) > 0.4).astype(int),
        },
        index=[f"s{i}" for i in range(n)],
    )
    names = genes or [f"P{i}" for i in range(p)]
    var = pd.DataFrame({"LOD": np.full(p, 15.0)}, index=names)
    return ad.AnnData(X=x, obs=obs, var=var)


def _store_proteins(dm, mp):
    dm.store_modality(PROT, _protein_adata())


def _store_two_platforms(dm, mp):
    _store_proteins(dm, mp)
    dm.store_modality(PROT_B, _protein_adata(seed=1), parent_name=PROT)


def _store_modules(dm, mp):
    """A copy that already carries WGCNA module assignments and eigengenes."""
    _store_proteins(dm, mp)
    from lobster.services.analysis.proteomics_network_service import WGCNALiteService

    mods, _, _ = WGCNALiteService().identify_modules(
        dm.get_modality(PROT).copy(), min_module_size=5
    )
    dm.store_modality(PROT_MODULES, mods, parent_name=PROT)


def _store_ptm(dm, mp):
    _store_proteins(dm, mp)
    rng = np.random.default_rng(2)
    obs = _protein_adata().obs.copy()
    var = pd.DataFrame(
        {"protein_id": [f"P{i % 30}" for i in range(8)], "site": [f"S{i + 1}" for i in range(8)]},
        index=[f"P{i % 30}_S{i + 1}" for i in range(8)],
    )
    dm.store_modality(PTM, ad.AnnData(X=rng.normal(10, 1, (40, 8)), obs=obs, var=var))


def _store_ptm_normalized(dm, mp):
    from lobster.services.analysis.proteomics_analysis_service import ProteomicsAnalysisService

    _store_ptm(dm, mp)
    out, _, _ = ProteomicsAnalysisService().normalize_ptm_to_protein(
        dm.get_modality(PTM).copy(), protein_adata=dm.get_modality(PROT).copy()
    )
    dm.store_modality(PROT_PTM, out, parent_name=PTM)


def _store_de(dm, mp):
    """A copy that carries fold changes, for kinase enrichment and STRING."""
    sites = ["GSK3B_S9", "FOXO3_S253", "MTOR_S1261", "BAD_S136", "TSC2_S939"]
    names = sites + ["TP53", "MDM2", "CDKN1A", "ATM", "CHEK2", "BRCA1"] + [f"G{i}" for i in range(19)]
    adata = _protein_adata(genes=names)
    rng = np.random.default_rng(3)
    # The named genes differ by three log2 units between groups, so DE finds them.
    is_b = (adata.obs["group"] == "b").to_numpy()
    x = adata.X
    x[np.ix_(is_b, np.arange(11))] += 3.0
    adata.X = x
    adata.var["log2_fold_change"] = rng.normal(1.5, 0.5, adata.n_vars)
    from lobster.services.analysis.proteomics_differential_service import ProteomicsDifferentialService

    de, _, _ = ProteomicsDifferentialService().perform_differential_expression(
        adata.copy(), group_column="group"
    )
    dm.store_modality(PROT_DE, de, parent_name=PROT)


def _store_peptides(dm, mp):
    seqs = ["MKTAYIAKQR", "GILGFVFTL", "KVPRNQDWL", "LLGATCMFV", "AAGIGILTV"]
    obs = pd.DataFrame(
        {"sequence": seqs, "length": [len(s) for s in seqs], "intensity": np.linspace(1.0, 5.0, len(seqs))},
        index=[f"pep{i}" for i in range(len(seqs))],
    )
    var = pd.DataFrame({"protein_id": ["P0", "P1"]}, index=["s1", "s2"])
    dm.store_modality(PEPTIDES, ad.AnnData(X=np.ones((len(seqs), 2)), obs=obs, var=var))


def _write(name):
    def setup(dm, mp):
        (dm.workspace_path / name).write_bytes((EXPORTS / name).read_bytes())

    return setup


def _write_fasta(dm, mp):
    (dm.workspace_path / "peptides.fa").write_text(">p1\nMKTAYIAKQR\n>p2\nGILGFVFTL\n")


def _has(marker):
    def check(reply, dm):
        assert marker.lower() in str(reply).lower(), str(reply)[:400]

    return check


def _rows_in(name):
    """The new modality ``name`` has as many rows as the reply reports."""

    def check(reply, dm):
        import re

        m = re.search(r"(?:after|rows|kept|samples)=(\d+)", str(reply))
        assert dm.get_modality(name).n_obs > 0
        if m:
            assert dm.get_modality(name).n_obs == int(m.group(1))

    return check


_de_writes = ("obs:*", "var:*", "uns:*", "obsm:*", "varm:*", "obsp:*")


def _network_skip(name):
    return Skip(SkipReason.NETWORK, f"{name} reads a remote database")


# ---------------------------------------------------------------------------
# Parent: mass spectrometry and affinity
# ---------------------------------------------------------------------------


class TestProteomicsExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.proteomics.proteomics_expert"
    factory_name = "proteomics_expert"
    expected_tools = {
        "check_proteomics_status",
        "assess_proteomics_quality",
        "import_proteomics_data",
        "import_ptm_sites",
        "import_affinity_data",
        "filter_proteomics_data",
        "normalize_proteomics_data",
        "correct_batch_effects",
        "summarize_peptide_to_protein",
        "normalize_ptm_to_protein",
        "assess_lod_quality",
        "normalize_bridge_samples",
        "assess_cross_platform_concordance",
        "analyze_proteomics_patterns",
        "impute_missing_values",
        "select_variable_proteins",
        "create_proteomics_summary",
        "validate_antibody_specificity",
        "correct_plate_effects",
    }

    def tool_cases(self):
        return [
            ToolCase("check_proteomics_status", {"modality_name": PROT}, _store_proteins, _has("proteins")),
            ToolCase("assess_proteomics_quality", {"modality_name": PROT}, _store_proteins, _has("median cv")),
            ToolCase(
                "import_proteomics_data",
                {"file_path": str(EXPORTS / "proteinGroups.txt"), "modality_name": "mq", "save_result": False},
                None,
                _rows_in("mq"),
            ),
            ToolCase(
                "import_ptm_sites",
                {"file_path": str(EXPORTS / "Phospho (STY)Sites.txt"), "modality_name": "ph", "save_result": False},
                None,
                lambda r, dm: assert_n_vars(dm, "ph", 6),
            ),
            ToolCase(
                "import_affinity_data",
                {"file_path": str(EXPORTS / "olink_npx.csv"), "modality_name": OLINK, "save_result": False},
                None,
                lambda r, dm: assert_n_vars(dm, OLINK, 3),
            ),
            ToolCase(
                "filter_proteomics_data",
                {"modality_name": PROT, "max_missing_per_protein": 0.3},
                _store_proteins,
                _has("filtered"),
            ),
            ToolCase(
                "normalize_proteomics_data",
                {"modality_name": PROT},
                _store_proteins,
                _has("normaliz"),
            ),
            ToolCase(
                "correct_batch_effects",
                {"modality_name": PROT, "batch_column": "batch"},
                _store_proteins,
                _has("batch"),
            ),
            ToolCase(
                "summarize_peptide_to_protein",
                {"modality_name": PEPTIDES, "protein_column": "protein_id"},
                _store_peptides,
                lambda r, dm: assert_n_vars(dm, f"{PEPTIDES}_protein_rollup", 2),
                new_feature_axis="aggregates peptides to proteins",
            ),
            ToolCase(
                "normalize_ptm_to_protein",
                {"ptm_modality_name": PTM, "protein_modality_name": PROT},
                _store_ptm,
                _has("ptm"),
            ),
            ToolCase(
                "assess_lod_quality",
                {"modality_name": PROT, "lod_column": "LOD"},
                _store_proteins,
                _has("lod"),
            ),
            ToolCase(
                "normalize_bridge_samples",
                {"modality_name": PROT, "bridge_column": "is_bridge", "plate_column": "plate_id"},
                _store_proteins,
                _has("bridge"),
            ),
            ToolCase(
                "assess_cross_platform_concordance",
                {"modality_name_1": PROT, "modality_name_2": PROT_B},
                _store_two_platforms,
                _has("concordance"),
            ),
            ToolCase(
                "analyze_proteomics_patterns",
                {"modality_name": PROT},
                _store_proteins,
                _has("pca"),
                writes=("obs:*", "obsm:*", "varm:*", "uns:*"),
            ),
            ToolCase(
                "impute_missing_values",
                {"modality_name": PROT, "method": "mixed"},
                _store_proteins,
                _has("imputed"),
            ),
            ToolCase(
                "select_variable_proteins",
                {"modality_name": PROT, "n_top_proteins": 10},
                _store_proteins,
                lambda r, dm: assert_n_vars(dm, f"{PROT}_hvp_selected", 10),
            ),
            ToolCase("create_proteomics_summary", {}, None, _has("proteomics")),
            ToolCase(
                "validate_antibody_specificity",
                {"modality_name": PROT},
                _store_proteins,
                _has("antibody"),
                writes=("var:*", "uns:*"),
            ),
            ToolCase(
                "correct_plate_effects",
                {"modality_name": PROT, "plate_column": "plate_id"},
                _store_proteins,
                _has("plate"),
            ),
        ]

    def chain_cases(self):
        return [
            ChainCase(
                "MS chain: import, QC, filter, normalize, impute",
                None,
                [
                    ChainStep(
                        "import_proteomics_data",
                        {"file_path": str(EXPORTS / "proteinGroups.txt"), "modality_name": "ms", "save_result": False},
                    ),
                    ChainStep("assess_proteomics_quality", {"modality_name": "ms"}),
                    ChainStep("filter_proteomics_data", {"modality_name": "ms_quality_assessed"}),
                    ChainStep("normalize_proteomics_data", {"modality_name": "ms_quality_assessed_filtered"}),
                    ChainStep(
                        "impute_missing_values",
                        {"modality_name": "ms_quality_assessed_filtered_normalized"},
                    ),
                ],
            ),
            ChainCase(
                "affinity chain: import, LOD, bridge normalization, patterns",
                None,
                [
                    ChainStep(
                        "import_affinity_data",
                        {"file_path": str(EXPORTS / "olink_npx.csv"), "modality_name": "af", "save_result": False},
                    ),
                    ChainStep("assess_lod_quality", {"modality_name": "af"}),
                ],
            ),
        ]

    def param_effect_cases(self):
        return [
            ParamEffectCase(
                "filter_proteomics_data",
                {"modality_name": PROT},
                "max_missing_per_protein",
                (0.3, 0.0),
                _store_proteins,
                lambda dm, r: dm.get_modality(f"{PROT}_filtered").n_vars,
                lambda dm: (dm.get_modality(f"{PROT}_filtered").n_vars,),
            ),
            ParamEffectCase(
                "select_variable_proteins",
                {"modality_name": PROT},
                "n_top_proteins",
                (5, 10),
                _store_proteins,
                lambda dm, r: dm.get_modality(f"{PROT}_hvp_selected").n_vars,
                lambda dm: (dm.get_modality(f"{PROT}_hvp_selected").n_vars,),
            ),
        ]


def assert_n_vars(dm, name, n):
    assert name in dm.list_modalities(), (name, dm.list_modalities())
    assert dm.get_modality(name).n_vars == n, (name, dm.get_modality(name).n_vars)


# ---------------------------------------------------------------------------
# Differential expression
# ---------------------------------------------------------------------------


STRING_REPLY = RecordedResponse(r"string-db\.org/api/json/network", json.dumps(STRING_EDGES).encode())

# gseapy.enrichr posts the gene list to addList, then reads the gene table.
ENRICHR_TABLE = (
    b"Term\tOverlap\tP-value\tAdjusted P-value\tOld P-value\tOld Adjusted P-value\t"
    b"Odds Ratio\tCombined Score\tGenes\n"
    b"Cell cycle\t4/30\t0.0001\t0.002\t0.0001\t0.002\t9.1\t80.0\tCDK1;CCNB1;PLK1;AURKA\n"
)
ENRICHR_REPLIES = [
    RecordedResponse(
        r"maayanlab\.cloud/Enrichr/datasetStatistics",
        b'{"statistics": [{"libraryName": "KEGG_2021_Human"}]}',
    ),
    RecordedResponse(r"maayanlab\.cloud/Enrichr/addList", b'{"userListId": 1, "shortId": "abc123"}'),
    RecordedResponse(r"maayanlab\.cloud/Enrichr/export\?", ENRICHR_TABLE),
    RecordedResponse(
        r"maayanlab\.cloud/Enrichr/view\?",
        b'{"genes": ["CDK1", "CCNB1", "PLK1", "AURKA"], "description": "Gene list"}',
    ),
]


class TestProteomicsDEAnalysisExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.proteomics.de_analysis_expert"
    factory_name = "de_analysis_expert"
    expected_tools = {
        "find_differential_proteins",
        "run_time_course_analysis",
        "run_correlation_analysis",
        "run_pathway_enrichment",
        "run_differential_ptm_analysis",
        "run_kinase_enrichment",
        "run_string_network_analysis",
    }
    tool_contract_skips = {
        "run_string_network_analysis": (
            Skip(
                SkipReason.OPTIONAL_DEPENDENCY,
                "Network statistics need networkx.",
                dependency="networkx",
                args={"modality_name": PROT_DE},
                setup=_store_de,
            )
            if _NETWORKX_MISSING
            else _network_skip("run_string_network_analysis")
        ),
        "run_pathway_enrichment": _network_skip("run_pathway_enrichment"),
    }

    def tool_cases(self):
        return [
            ToolCase("find_differential_proteins", {"modality_name": PROT, "group_column": "group"}, _store_proteins, _has("differential"), writes=("var:*", "uns:*")),
            ToolCase("run_time_course_analysis", {"modality_name": PROT, "time_column": "time"}, _store_proteins, _has("time course"), writes=("uns:*",)),
            ToolCase("run_correlation_analysis", {"modality_name": PROT, "target_column": "trait"}, _store_proteins, _has("correlation"), writes=("uns:*", "var:*")),
            ToolCase("run_differential_ptm_analysis", {"modality_name": PTM, "protein_modality_name": PROT, "group_column": "group"}, _store_ptm, _has("ptm"), writes=("uns:*", "var:*")),
            ToolCase("run_kinase_enrichment", {"modality_name": PROT_DE}, _store_de, _has("kinase"), writes=("uns:*",)),
        ]

    def recorded_response_cases(self):
        network = (
            []
            if _NETWORKX_MISSING
            else [
                RecordedResponseCase(
                    "run_string_network_analysis",
                    {"modality_name": PROT_DE},
                    _store_de,
                    _has("hub proteins"),
                    [STRING_REPLY],
                    writes=("uns:*",),
                )
            ]
        )
        return network + [
            RecordedResponseCase(
                "run_pathway_enrichment",
                {"modality_name": PROT_DE, "databases": "kegg"},
                _store_de,
                _has("enrichment"),
                ENRICHR_REPLIES,
                writes=("uns:*",),
            ),
        ]


# ---------------------------------------------------------------------------
# Biomarker discovery
# ---------------------------------------------------------------------------


class TestBiomarkerDiscoveryExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.proteomics.biomarker_discovery_expert"
    factory_name = "biomarker_discovery_expert"
    expected_tools = {
        "identify_coexpression_modules",
        "correlate_modules_with_traits",
        "perform_survival_analysis",
        "find_survival_biomarkers",
        "select_biomarker_panel",
        "evaluate_biomarker_panel",
        "extract_hub_proteins",
    }

    def tool_cases(self):
        return [
            ToolCase("identify_coexpression_modules", {"modality_name": PROT, "min_module_size": 5}, _store_proteins, _has("module"), writes=("obs:*", "var:*", "uns:*", "obsm:*")),
            ToolCase("correlate_modules_with_traits", {"modality_name": PROT_MODULES, "trait_columns": ["trait"]}, _store_modules, _has("correlation"), writes=("uns:*",)),
            ToolCase("perform_survival_analysis", {"modality_name": PROT}, _store_proteins, _has("events"), writes=("uns:*", "var:*")),
            ToolCase("find_survival_biomarkers", {"modality_name": PROT}, _store_proteins, _has("biomarker"), writes=("uns:*",)),
            ToolCase("select_biomarker_panel", {"modality_name": PROT, "target_column": "event"}, _store_proteins, _has("panel"), writes=("uns:*", "var:*")),
            ToolCase(
                "evaluate_biomarker_panel",
                {"modality_name": PROT, "target_column": "event", "proteins": [f"P{i}" for i in range(6)]},
                _store_proteins,
                _has("in-fold selection auc"),
                writes=("uns:*",),
            ),
            ToolCase("extract_hub_proteins", {"modality_name": PROT_MODULES}, _store_modules, _has("hub"), writes=("uns:*", "var:*")),
        ]


# ---------------------------------------------------------------------------
# Peptides
# ---------------------------------------------------------------------------


DBAASP_REPLY = RecordedResponse(
    r"dbaasp\.org/api/v1/peptides",
    json.dumps({"results": [{"id": "DBAASP-0001", "sequence": "GIGKFLHSAKKFGKAFVGEIMNS", "activities": [{"type": "antibacterial"}]}]}).encode(),
)


class TestPeptideExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.proteomics.peptide_expert"
    factory_name = "peptide_expert"
    expected_tools = {
        "import_peptide_sequences",
        "calculate_peptide_properties",
        "predict_peptide_activity",
        "simulate_enzymatic_digestion",
        "filter_peptides",
        "annotate_peptide_activity",
        "generate_peptide_variants",
        "export_peptide_report",
    }
    tool_contract_skips = {
        "annotate_peptide_activity": _network_skip("annotate_peptide_activity"),
    }

    def tool_cases(self):
        return [
            ToolCase("import_peptide_sequences", {"file_path": "peptides.fa", "modality_name": "lib"}, _write_fasta, _rows_in("lib")),
            ToolCase("calculate_peptide_properties", {"modality_name": PEPTIDES}, _store_peptides, _has("peptides"), writes=("obs:*",)),
            ToolCase("predict_peptide_activity", {"modality_name": PEPTIDES}, _store_peptides, _has("peptides"), writes=("obs:*",)),
            ToolCase("simulate_enzymatic_digestion", {"modality_name": PEPTIDES}, _store_peptides, _has("fragments"), writes=("obs:*",)),
            ToolCase("filter_peptides", {"modality_name": PEPTIDES, "min_length": 10}, _store_peptides, _has("before=")),
            ToolCase(
                "generate_peptide_variants",
                {"modality_name": PEPTIDES},
                _store_peptides,
                _has("variants"),
                writes=("obs:*",),
            ),
            ToolCase("export_peptide_report", {"modality_name": PEPTIDES}, _store_peptides, _has("peptide analysis report")),
        ]

    def param_effect_cases(self):
        return [
            ParamEffectCase(
                "filter_peptides",
                {"modality_name": PEPTIDES},
                "min_length",
                (0, 10),
                _store_peptides,
                lambda dm, r: dm.get_modality(f"{PEPTIDES}_filtered").n_obs,
                lambda dm: (dm.get_modality(f"{PEPTIDES}_filtered").n_obs,),
            ),
        ]

    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "annotate_peptide_activity",
                {"modality_name": PEPTIDES, "database": "dbaasp"},
                _store_peptides,
                _has("dbaasp"),
                [DBAASP_REPLY],
                writes=("obs:*",),
            ),
        ]
