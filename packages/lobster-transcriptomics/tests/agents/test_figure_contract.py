"""D8 figure contract for lobster-transcriptomics (W8, step 5.5)."""

import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

SC = "scrna"
BULK = "bulk"
PSEUDO = "scRNA_pseudobulk"


def _sc_adata(n=120, p=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.poisson(1.0, size=(n, p)).astype("float32")
    obs = pd.DataFrame(
        {
            "cluster": ["0"] * (n // 2) + ["1"] * (n - n // 2),
            "cell_type": ["T cell"] * (n // 2) + ["B cell"] * (n - n // 2),
            "sample": [f"sample{i % 4}" for i in range(n)],
            "group": ["ctrl"] * (n // 2) + ["treat"] * (n - n // 2),
            "batch": ["b1", "b2"] * (n // 2),
            "n_genes": rng.integers(200, 900, n),
            "total_counts": rng.integers(500, 5000, n),
            "pct_counts_mt": rng.random(n) * 5,
        },
        index=[f"cell{i}" for i in range(n)],
    )
    var = pd.DataFrame(index=[f"GENE{i}" for i in range(p)])
    a = ad.AnnData(X=x, obs=obs, var=var)
    a.obsm["X_umap"] = rng.normal(size=(n, 2))
    a.obsm["X_pca"] = rng.normal(size=(n, 10))
    a.layers["counts"] = x.copy()
    return a


def _bulk_adata(n=12, p=20, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.poisson(20, size=(n, p)).astype("float32")
    obs = pd.DataFrame(
        {"group": ["ctrl"] * (n // 2) + ["treat"] * (n - n // 2)},
        index=[f"s{i}" for i in range(n)],
    )
    var = pd.DataFrame(index=[f"GENE{i}" for i in range(p)])
    return ad.AnnData(X=x, obs=obs, var=var)


def _store_sc(dm, monkeypatch):
    dm.store_modality(SC, _sc_adata())


def _store_bulk(dm, monkeypatch):
    dm.store_modality(BULK, _bulk_adata())


def _store_pseudobulk(dm, monkeypatch):
    """A small pseudobulk matrix: sum counts per sample x cell type."""
    _store_sc(dm, monkeypatch)
    a = dm.get_modality(SC)
    obs = a.obs[["sample", "cell_type", "group"]].copy()
    obs["unit"] = obs["sample"].astype(str) + "|" + obs["cell_type"].astype(str)
    units = sorted(obs["unit"].unique())
    rows = []
    meta = []
    for u in units:
        mask = (obs["unit"] == u).to_numpy()
        rows.append(np.asarray(a.X[mask].sum(axis=0)).ravel())
        meta.append(obs.loc[mask].iloc[0])
    pb = ad.AnnData(
        X=np.vstack(rows).astype("float32"),
        obs=pd.DataFrame(meta, index=units)[["sample", "cell_type", "group"]],
        var=pd.DataFrame(index=a.var_names.copy()),
    )
    dm.store_modality(PSEUDO, pb, parent_name=SC)


def _store_pseudobulk_with_de(dm, monkeypatch):
    """Pseudobulk copy that already carries a DE table (filter_de_results reads it)."""
    _store_pseudobulk(dm, monkeypatch)
    pb = dm.get_modality(PSEUDO).copy()
    rng = np.random.default_rng(0)
    genes = list(pb.var_names)
    pb.uns["de_results_treat_vs_ctrl"] = {
        "results_df": _de_table(rng, genes),
        "analysis_stats": {"n_significant_genes": 3},
    }
    pb.uns["de_current_results_key"] = "de_results_treat_vs_ctrl"
    dm.store_modality(PSEUDO + "_de", pb, parent_name=PSEUDO)


def _de_table(rng, genes):
    return pd.DataFrame(
        {
            "feature": genes,
            "log2FoldChange": rng.normal(size=len(genes)),
            "pvalue": rng.random(len(genes)),
            "padj": rng.random(len(genes)),
            "baseMean": rng.random(len(genes)) * 100,
        }
    )


def _store_two_iterations(dm, monkeypatch):
    _store_pseudobulk(dm, monkeypatch)
    pb = dm.get_modality(PSEUDO).copy()
    rng = np.random.default_rng(0)
    genes = list(pb.var_names)
    infos = [
        {
            "name": "first",
            "formula": "~group",
            "contrast": ["group", "treat", "ctrl"],
            "contrast_name": "treat_vs_ctrl",
            "results_key": "de_results_formula_treat_vs_ctrl",
            "n_significant": 2,
            "timestamp": "2026-01-01T00:00:00",
            "filter_criteria": {},
        },
        {
            "name": "second",
            "formula": "~group",
            "contrast": ["group", "treat", "ctrl"],
            "contrast_name": "second",
            "results_key": "de_results_formula_second",
            "n_significant": 3,
            "timestamp": "2026-01-02T00:00:00",
            "filter_criteria": {},
        },
    ]
    for info in infos:
        pb.uns[info["results_key"]] = {
            "results_df": _de_table(rng, genes),
            "analysis_stats": {"n_significant_genes": info["n_significant"]},
        }
    pb.uns["de_iterations_json"] = json.dumps(
        {"version": 1, "iterations": infos, "current_iteration": 2}
    )
    pb.uns["de_current_results_key"] = infos[-1]["results_key"]
    dm.store_modality(PSEUDO + "_iters", pb, parent_name=PSEUDO)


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
class TestTranscriptomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.transcriptomics_expert"
    factory_name = "transcriptomics_expert"

    figure_contract_skips = {
        "convert_gene_identifiers": "needs the mygene package and the MyGene.info network service",
    }

    def figure_tool_cases(self):
        fx = Path(__file__).parent.parent / "fixtures"
        return [
            FigureToolCase(
                "import_bulk_counts",
                {
                    "file_path": str(fx / "bulk_counts.csv"),
                    "modality_name": "bulk_csv",
                    "source": "csv",
                },
                lambda dm, mp: None,
                _check("import"),
            ),
            FigureToolCase(
                "merge_sample_metadata",
                {"modality_name": BULK, "metadata_file": str(fx / "samples.csv")},
                _store_bulk,
                _check("merge"),
            ),
            FigureToolCase(
                "assess_data_quality",
                {"modality_name": SC},
                _store_sc,
                _check("quality"),
            ),
            FigureToolCase(
                "filter_and_normalize",
                {
                    "modality_name": SC,
                    "min_genes_per_cell": 5,
                    "min_cells_per_gene": 3,
                    "max_mito_percent": 100.0,
                },
                _store_sc,
                _check("filter"),
            ),
            FigureToolCase(
                "select_variable_features",
                {"modality_name": SC},
                _store_sc,
                _check("Feature selection complete"),
            ),
            FigureToolCase("run_pca", {"modality_name": SC}, _store_sc, _check("pca")),
            FigureToolCase(
                "compute_neighbors_and_embed",
                {"modality_name": SC},
                _store_sc,
                _check("neighbor"),
            ),
            FigureToolCase(
                "cluster_cells", {"modality_name": SC}, _store_sc, _check("cluster")
            ),
            FigureToolCase(
                "subcluster_cells",
                {"modality_name": SC, "cluster_key": "cluster"},
                _store_sc,
                _check("subcluster"),
            ),
            FigureToolCase(
                "evaluate_clustering_quality",
                {"modality_name": SC, "cluster_key": "cluster"},
                _store_sc,
                _check("silhouette"),
            ),
            FigureToolCase(
                "find_marker_genes",
                {"modality_name": SC, "groupby": "cluster"},
                _store_sc,
                _check("marker"),
            ),
            FigureToolCase(
                "detect_doublets", {"modality_name": SC}, _store_sc, _check("doublet")
            ),
            FigureToolCase(
                "integrate_batches",
                {
                    "modality_name": SC,
                    "batch_key": "batch",
                    # The contract runs on the package's base install, where harmonypy
                    # (the [batch-integration] extra) is absent; n_pcs stays under the
                    # 30-gene fixture.
                    "method": "combat",
                    "n_pcs": 10,
                },
                _store_sc,
                _check("integrat"),
            ),
            FigureToolCase(
                "compute_trajectory",
                {"modality_name": SC},
                _store_sc,
                _check("trajectory"),
            ),
            FigureToolCase(
                "assess_bulk_sample_quality",
                {"modality_name": BULK},
                _store_bulk,
                _check("quality"),
            ),
            FigureToolCase(
                "filter_bulk_genes",
                {"modality_name": BULK},
                _store_bulk,
                _check("filter"),
            ),
            FigureToolCase(
                "normalize_bulk_counts",
                {"modality_name": BULK},
                _store_bulk,
                _check("normaliz"),
            ),
            FigureToolCase(
                "detect_batch_effects",
                {"modality_name": BULK, "batch_key": "group"},
                _store_bulk,
                _check("batch"),
            ),
            FigureToolCase(
                "prepare_bulk_for_de",
                {"modality_name": BULK, "group_key": "group"},
                _store_bulk,
                _check("de"),
            ),
        ]


@pytest.mark.contract
class TestAnnotationExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.annotation_expert"
    factory_name = "annotation_expert"

    figure_contract_skips = {
        "annotate_cell_types_semantic": "needs a model call",
    }

    def figure_tool_cases(self):
        args = {"modality_name": SC, "cluster_key": "cluster"}
        return [
            FigureToolCase(
                "apply_annotation_template",
                {
                    "modality_name": SC,
                    "tissue_type": "pbmc",
                    "cluster_key": "cluster",
                    "save_result": False,
                },
                _store_sc,
                _check("Applied PBMC annotation template"),
            ),
            FigureToolCase(
                "import_annotation_mapping",
                {
                    "mapping_file": str(
                        Path(__file__).parent.parent / "fixtures" / "mapping.json"
                    ),
                    "modality_name": SC,
                    "cluster_key": "cluster",
                },
                _store_sc,
                _check("mapping"),
            ),
            FigureToolCase(
                "annotate_cell_types_auto", dict(args), _store_sc, _check("annotat")
            ),
            FigureToolCase(
                "score_gene_set",
                {"modality_name": SC, "gene_list": ["GENE1", "GENE2"]},
                _store_sc,
                _check("score"),
            ),
            FigureToolCase(
                "manually_annotate_clusters",
                dict(args, annotations={"0": "T cell", "1": "B cell"}),
                _store_sc,
                _check("annotat"),
            ),
            FigureToolCase(
                "collapse_clusters_to_celltype",
                dict(args, cluster_list=["0", "1"], cell_type_name="T cell"),
                _store_sc,
                _check("collapse"),
            ),
            FigureToolCase(
                "mark_clusters_as_debris",
                {
                    "modality_name": SC,
                    "cluster_key": "cluster",
                    "debris_clusters": ["1"],
                },
                _store_sc,
                _check("debris"),
            ),
            FigureToolCase(
                "suggest_debris_clusters",
                {"modality_name": SC, "cluster_key": "cluster"},
                _store_sc,
                _check("debris"),
            ),
        ]


@pytest.mark.contract
class TestDEAnalysisExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.transcriptomics.de_analysis_expert"
    factory_name = "de_analysis_expert"

    figure_contract_skips = {
        "run_pathway_enrichment": "needs pathway database access (gseapy libraries or network)",
        "run_gsea_analysis": "needs pathway database access (gseapy libraries or network)",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "create_pseudobulk_matrix",
                {
                    "modality_name": SC,
                    "sample_col": "sample",
                    "celltype_col": "cell_type",
                    "min_genes": 10,
                },
                _store_sc,
                _check("pseudobulk"),
            ),
            FigureToolCase(
                "run_differential_expression",
                {
                    "modality_name": PSEUDO,
                    "groupby": "group",
                    "group1": "ctrl",
                    "group2": "treat",
                },
                _store_pseudobulk,
                _check("de"),
            ),
            FigureToolCase(
                "run_de_with_formula",
                {
                    "pseudobulk_modality": PSEUDO,
                    "formula": "~group",
                    "contrast": ["group", "treat", "ctrl"],
                    "save_results": False,
                },
                _store_pseudobulk,
                _check("Differential Expression Analysis Complete"),
            ),
            FigureToolCase(
                "iterate_de_analysis",
                {
                    "pseudobulk_modality": PSEUDO + "_de",
                    "new_formula": "~group",
                    "new_contrast": ["group", "treat", "ctrl"],
                },
                _store_pseudobulk_with_de,
                _check("iteration"),
            ),
            FigureToolCase(
                "compare_de_iterations",
                {"pseudobulk_modality": PSEUDO + "_iters", "save_comparison": False},
                _store_two_iterations,
                _check("comparison"),
            ),
            FigureToolCase(
                "run_bulk_de_direct",
                {
                    "modality_name": BULK,
                    "group_key": "group",
                    "group1": "ctrl",
                    "group2": "treat",
                },
                _store_bulk,
                _check("differ"),
            ),
            FigureToolCase(
                "validate_experimental_design",
                {"modality_name": PSEUDO, "formula": "~group"},
                _store_pseudobulk,
                _check("design"),
            ),
            FigureToolCase(
                "prepare_de_design",
                {
                    "modality_name": PSEUDO,
                    "formula": "~group",
                    "contrast": ["group", "treat", "ctrl"],
                },
                _store_pseudobulk,
                _check("design"),
            ),
            FigureToolCase(
                "suggest_de_formula",
                {"modality_name": PSEUDO},
                _store_pseudobulk,
                _check("formula"),
            ),
            FigureToolCase(
                "filter_de_results",
                {"modality_name": PSEUDO + "_de"},
                _store_pseudobulk_with_de,
                _check("filter"),
            ),
        ]
