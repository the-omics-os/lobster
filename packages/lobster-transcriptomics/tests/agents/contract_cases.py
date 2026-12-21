"""Real-data recipes for the transcriptomics executed tool contracts."""

import importlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.testing.contract_kit import (
    ChainCase,
    ChainStep,
    ParamEffectCase,
    RecordedResponse,
    RecordedResponseCase,
    ToolCase,
)

DE_WRITES = {
    "run_differential_expression": (
        "uns:de_results_group_treat_vs_ctrl",
        "uns:de_current_results_key",
    ),
    "run_bulk_de_direct": (
        "uns:de_results_group_treat_vs_ctrl",
        "uns:de_current_results_key",
    ),
    "run_de_with_formula": (
        "uns:de_formula_design",
        "uns:de_results_formula_group_treat_vs_ctrl",
        "uns:de_current_results_key",
    ),
    "iterate_de_analysis": (
        "uns:de_formula_design",
        "uns:de_results_formula_group_treat_vs_ctrl",
        "uns:de_current_results_key",
        "uns:de_iteration_results_1",
        "uns:de_iterations_json",
    ),
    "prepare_de_design": ("uns:formula_design",),
    "suggest_de_formula": ("uns:constructed_formula",),
    "filter_de_results": ("uns:filtered_de_results_treat_vs_ctrl",),
}

PSEUDOBULK_SOURCE = "single_cell"
PSEUDOBULK_OUTPUT = f"{PSEUDOBULK_SOURCE}_pseudobulk"


def setup_pseudobulk_source(dm, monkeypatch):
    counts = np.arange(1, 73, dtype=np.float32).reshape(12, 6)
    adata = ad.AnnData(
        X=np.log1p(counts),
        obs=pd.DataFrame(
            {
                "sample": ["donor1"] * 6 + ["donor2"] * 6,
                "cell_type": (["T"] * 3 + ["B"] * 3) * 2,
                "condition": ["control"] * 6 + ["treated"] * 6,
            },
            index=[f"cell{i}" for i in range(12)],
        ),
        var=pd.DataFrame(index=[f"ENSG{i:011d}" for i in range(6)]),
    )
    adata.layers["counts"] = counts.copy()
    adata.uns["log1p"] = {"base": None}
    dm.store_modality(PSEUDOBULK_SOURCE, adata)
    dm._pseudobulk_source_before = dm.get_modality(PSEUDOBULK_SOURCE).copy()


def assert_pseudobulk_grouped_sums(reply, dm):
    from .test_figure_contract import _check

    _check("pseudobulk")(reply, dm)
    assert parse_tool_error(reply) is None, reply
    before = dm._pseudobulk_source_before
    source = dm.get_modality(PSEUDOBULK_SOURCE)
    np.testing.assert_array_equal(source.X, before.X)
    np.testing.assert_array_equal(source.layers["counts"], before.layers["counts"])
    pd.testing.assert_frame_equal(source.obs, before.obs)
    pd.testing.assert_frame_equal(source.var, before.var)
    assert source.raw is before.raw is None
    assert source.uns == before.uns

    assert set(dm.list_modalities()) == {PSEUDOBULK_SOURCE, PSEUDOBULK_OUTPUT}
    output = dm.get_modality(PSEUDOBULK_OUTPUT)
    assert list(output.var_names) == list(before.var_names)
    assert output.shape == (4, 6)
    groups = output.obs[["sample", "cell_type"]]
    assert set(map(tuple, groups.to_numpy())) == {
        (sample, cell_type)
        for sample in ("donor1", "donor2")
        for cell_type in ("T", "B")
    }
    for i, (sample, cell_type) in enumerate(groups.itertuples(index=False, name=None)):
        mask = (before.obs["sample"] == sample) & (before.obs["cell_type"] == cell_type)
        expected = before.layers["counts"][mask.to_numpy()].sum(axis=0)
        np.testing.assert_array_equal(output.X[i], expected)
        np.testing.assert_array_equal(output.layers["raw_aggregated"][i], expected)
        assert output.obs["n_cells_aggregated"].iloc[i] == int(mask.sum())
    np.testing.assert_array_equal(
        output.X.sum(axis=0), before.layers["counts"].sum(axis=0)
    )


def pseudobulk_case():
    return ToolCase(
        "create_pseudobulk_matrix",
        {
            "modality_name": PSEUDOBULK_SOURCE,
            "sample_col": "sample",
            "celltype_col": "cell_type",
            "min_cells": 2,
            "min_genes": 1,
        },
        setup_pseudobulk_source,
        assert_pseudobulk_grouped_sums,
        label="sum saved counts by donor and cell type, not logged X",
        row_aggregation="sum saved counts by donor and cell type, not logged X",
    )


def _assert_de_data(name, args, reply, dm):
    """Check the tables/designs the DE tools actually produced or read."""
    from .test_figure_contract import PSEUDO

    assert parse_tool_error(reply) is None, reply
    source = dm.get_modality(args.get("modality_name", args.get("pseudobulk_modality")))
    if name in (
        "run_differential_expression",
        "run_bulk_de_direct",
        "run_de_with_formula",
        "iterate_de_analysis",
    ):
        key = source.uns["de_current_results_key"]
        stored = source.uns[key]
        table = stored["results_df"]
        assert list(table.index) == list(source.var_names)
        assert {"log2FoldChange", "pvalue", "padj"} <= set(table.columns)
        assert stored["analysis_stats"]["n_genes_tested"] == source.n_vars
        assert (
            f"Genes tested: {source.n_vars}" in reply or name == "iterate_de_analysis"
        )
        assert table["pvalue"].dropna().between(0, 1).all()
        if name == "iterate_de_analysis":
            history = json.loads(source.uns["de_iterations_json"])
            assert len(history["iterations"]) == 1
            assert history["current_iteration"] == 1
    elif name == "prepare_de_design":
        design = source.uns["formula_design"]["design_matrix_info"]
        assert design["rank"] == design["n_coefficients"] == 2
        matrix = np.asarray(design["design_matrix"])
        np.testing.assert_array_equal(matrix[:, 0], np.ones(source.n_obs))
        np.testing.assert_array_equal(matrix[:, 1], source.obs["group"] == "treat")
    elif name == "suggest_de_formula":
        formula = source.uns["constructed_formula"]
        assert formula["validated"]
        assert formula["formula"] == "~" + formula["main_variable"]
        assert formula["main_variable"] in source.obs
        assert set(source.obs[formula["main_variable"]].value_counts()) == {4}
    elif name == "validate_experimental_design":
        assert source.shape == (8, 30)
        assert source.obs["group"].value_counts().to_dict() == {"ctrl": 4, "treat": 4}
        assert "PASSED" in reply
    elif name == "compare_de_iterations":
        history = json.loads(source.uns["de_iterations_json"])
        assert len(history["iterations"]) == 2
        assert set(dm.list_modalities()) == {"scrna", PSEUDO, PSEUDO + "_iters"}
        for info in history["iterations"]:
            assert len(source.uns[info["results_key"]]["results_df"]) == 30
    elif name == "filter_de_results":
        original = source.uns["de_results_treat_vs_ctrl"]["results_df"]
        expected = original.loc[
            (original["padj"] < 0.05)
            & (original["log2FoldChange"].abs() > 1.0)
            & (original["baseMean"] > 10.0)
        ]
        actual = source.uns["filtered_de_results_treat_vs_ctrl"]["results_df"]
        pd.testing.assert_frame_equal(actual, expected)
        assert f"Passing filters: {len(expected)}" in reply
    elif name in ("export_de_results", "extract_and_export_de_results"):
        original = source.uns["de_results_treat_vs_ctrl"]["results_df"].sort_values(
            "padj"
        )
        exported = pd.read_csv(dm.exports_dir / args["output_path"], index_col=0)
        assert len(exported) == len(original)
        for column in ("log2FoldChange", "pvalue", "padj", "baseMean"):
            np.testing.assert_allclose(exported[column], original[column], rtol=1e-14)
    else:
        raise AssertionError(f"No data assertion for {name}")


def de_tool_cases():
    from .test_figure_contract import (
        PSEUDO,
        DEAnalysisRecipes,
        _store_pseudobulk_with_de,
    )

    cases = [pseudobulk_case()]
    for recipe in DEAnalysisRecipes().figure_tool_cases():
        if recipe.tool_name == "create_pseudobulk_matrix":
            continue  # the saved-count grouped-sum recipe above covers aggregation

        def check(reply, dm, recipe=recipe):
            recipe.assert_success(reply, dm)
            _assert_de_data(recipe.tool_name, recipe.args, reply, dm)

        cases.append(
            ToolCase(
                recipe.tool_name,
                recipe.args,
                recipe.setup,
                check,
                writes=DE_WRITES.get(recipe.tool_name, ()),
            )
        )
    for name, filename in (
        ("export_de_results", "kit_de.csv"),
        ("extract_and_export_de_results", "kit_extract.csv"),
    ):
        args = {"modality_name": PSEUDO + "_de", "output_path": filename}
        if name == "extract_and_export_de_results":
            args.update(shrink_lfc=False, padj_threshold=1.0)

        def check_export(reply, dm, name=name, args=args):
            _assert_de_data(name, args, reply, dm)

        cases.append(ToolCase(name, args, _store_pseudobulk_with_de, check_export))
    return cases


PATHWAY_INPUT = "de_ready"
PATHWAY_KEY = "de_results_synthetic"
RECORDING = json.loads(
    (Path(__file__).parents[1] / "fixtures/recorded/enrichr_synthetic.json").read_text()
)


def setup_pathway_results(dm, monkeypatch):
    genes = [f"G{i}" for i in range(30)]
    data = ad.AnnData(
        np.ones((8, 30), dtype=np.float32),
        obs=pd.DataFrame(index=[f"sample{i}" for i in range(8)]),
        var=pd.DataFrame(index=genes),
    )
    data.uns[PATHWAY_KEY] = {
        "results_df": pd.DataFrame(
            {
                "log2FoldChange": np.linspace(3, -3, 30),
                "pvalue": np.linspace(0.00001, 0.001, 30),
                "padj": np.full(30, 0.002),
            },
            index=genes,
        )
    }
    data.uns["de_current_results_key"] = PATHWAY_KEY
    dm.store_modality(PATHWAY_INPUT, data)
    # The rate limiter's optional Redis ping is unrelated to scientific calls.
    import lobster.tools.rate_limiter as rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)
    for module_name in ("gseapy.base", "gseapy.enrichr"):
        module = importlib.import_module(module_name)
        monkeypatch.setattr(
            module, "DEFAULT_CACHE_PATH", str(dm.workspace_path / "gsea_cache")
        )


def assert_ora_results(reply, dm):
    assert parse_tool_error(reply) is None, reply
    adata = dm.get_modality(PATHWAY_INPUT)
    table = adata.uns[PATHWAY_KEY]["results_df"]
    activity = next(
        a
        for a in reversed(dm.provenance.activities)
        if a["type"] == "run_pathway_enrichment"
    )
    ir = AnalysisStep.from_dict(activity["ir"])
    assert ir.parameters["gene_list"] == list(table.index)
    assert "Genes analyzed: 30" in reply
    assert "Terms found: 1" in reply
    assert "Significant terms (p.adj < 0.05): 1" in reply
    assert "Synthetic term" in reply
    np.testing.assert_array_equal(adata.X, np.ones((8, 30)))
    assert dm.list_modalities() == [PATHWAY_INPUT]


def assert_gsea_results(reply, dm):
    assert parse_tool_error(reply) is None, reply
    adata = dm.get_modality(PATHWAY_INPUT + "_gsea")
    results = pd.DataFrame(adata.uns["gsea_results"]["results"]).set_index("Term")
    assert set(results.index) == {"Synthetic_up", "Synthetic_down"}
    assert results.loc["Synthetic_up", "NES"] > 1
    assert results.loc["Synthetic_down", "NES"] < -1
    assert results["FDR q-val"].between(0, 1).all()
    assert dm.get_modality(PATHWAY_INPUT).shape == (8, 30)
    np.testing.assert_array_equal(adata.X, np.ones((8, 30)))


def de_recorded_cases():
    libraries = RecordedResponse(
        r"maayanlab\.cloud/Enrichr/datasetStatistics",
        json.dumps(RECORDING["libraries"]),
    )
    return [
        RecordedResponseCase(
            "run_pathway_enrichment",
            {"modality_name": PATHWAY_INPUT, "gene_list": [], "analysis_type": "KEGG"},
            setup_pathway_results,
            assert_ora_results,
            [
                libraries,
                RecordedResponse(
                    r"maayanlab\.cloud/Enrichr/addList",
                    json.dumps(RECORDING["add_list"]),
                ),
                RecordedResponse(
                    r"maayanlab\.cloud/Enrichr/export\?", RECORDING["enrichment_tsv"]
                ),
                RecordedResponse(
                    r"maayanlab\.cloud/Enrichr/view\?", json.dumps(RECORDING["view"])
                ),
            ],
        ),
        RecordedResponseCase(
            "run_gsea_analysis",
            {
                "modality_name": PATHWAY_INPUT,
                "databases": ["KEGG_2021_Human"],
                "min_size": 5,
                "max_size": 25,
            },
            setup_pathway_results,
            assert_gsea_results,
            [
                libraries,
                RecordedResponse(
                    r"maayanlab\.cloud/Enrichr/geneSetLibrary\?",
                    RECORDING["gene_sets_gmt"],
                ),
            ],
            writes=("uns:gsea_results",),
        ),
    ]


PARENT_WRITES = {
    "run_pca": ("obsm:X_pca", "uns:pca"),
    "compute_neighbors_and_embed": (
        "obsm:X_umap",
        "obsp:connectivities",
        "obsp:distances",
        "uns:neighbors",
        "uns:umap",
    ),
    "cluster_cells": (
        "obs:leiden",
        "obs:leiden_res1_0",
        "var:deviance_score",
        "var:highly_deviant",
        "obsm:X_pca",
        "obsm:X_umap",
        "obsp:connectivities",
        "obsp:distances",
        "uns:clustering_results",
        "uns:log1p",
        "uns:neighbors",
        "uns:pca",
        "uns:rank_genes_groups",
        "uns:resolutions_tested",
        "uns:umap_distance_warning",
    ),
    "subcluster_cells": ("obs:leiden_subcluster",),
    "find_marker_genes": ("uns:rank_genes_groups", "uns:rank_genes_groups_filtered"),
    "compute_trajectory": (
        "obs:dpt_pseudotime",
        "obsm:X_diffmap",
        "obsp:connectivities",
        "obsp:distances",
        "uns:diffmap_evals",
        "uns:iroot",
        "uns:neighbors",
    ),
}


class DeterministicScrublet:
    """A deterministic backend double, not a scientific Scrublet qualification."""

    def __init__(self, matrix, **kwargs):
        assert np.isfinite(matrix).all() and np.equal(matrix, np.floor(matrix)).all()
        self.scores = np.linspace(0, 1, len(matrix))

    def scrub_doublets(self, **kwargs):
        return self.scores, self.scores > 0.9

    def call_doublets(self, threshold):
        return self.scores > threshold


def setup_doublet_source(dm, monkeypatch):
    from types import SimpleNamespace

    import lobster.services.analysis.enhanced_singlecell_service as singlecell
    from .test_figure_contract import _store_sc

    _store_sc(dm, monkeypatch)
    monkeypatch.setattr(singlecell, "SCRUBLET_AVAILABLE", True)
    monkeypatch.setattr(
        singlecell,
        "scr",
        SimpleNamespace(Scrublet=DeterministicScrublet),
        raising=False,
    )


def _assert_parent_data(name, args, reply, dm):
    from .test_figure_contract import BULK, SC

    assert parse_tool_error(reply) is None, reply
    if name == "import_bulk_counts":
        table = pd.read_csv(args["file_path"], index_col=0)
        result = dm.get_modality("bulk_csv")
        np.testing.assert_array_equal(result.X, table.T.to_numpy())
        np.testing.assert_array_equal(result.layers["counts"], table.T.to_numpy())
        assert result.obs_names.tolist() == table.columns.tolist()
        return
    source_name = args.get("modality_name", SC)
    source = dm.get_modality(source_name)
    outputs = {
        "assess_data_quality": SC + "_quality_assessed",
        "filter_and_normalize": SC + "_filtered_normalized",
        "select_variable_features": SC + "_hvg_selected",
        "run_pca": SC + "_pca",
        "compute_neighbors_and_embed": SC + "_embedded",
        "cluster_cells": SC + "_clustered",
        "subcluster_cells": SC + "_subclustered",
        "evaluate_clustering_quality": SC + "_quality_evaluated",
        "find_marker_genes": SC + "_markers",
        "detect_doublets": SC + "_doublets_detected",
        "integrate_batches": SC + "_integrated",
        "compute_trajectory": SC + "_trajectory",
        "assess_bulk_sample_quality": BULK + "_quality_assessed",
        "filter_bulk_genes": BULK + "_filtered",
        "normalize_bulk_counts": BULK + "_normalized",
        "detect_batch_effects": BULK + "_batch_assessed",
    }
    result = dm.get_modality(outputs[name]) if name in outputs else source
    if name in ("check_data_status", "create_analysis_summary"):
        assert source.shape == (120, 30)
        assert set(source.obs["cluster"]) == {"0", "1"}
        assert set(dm.list_modalities()) == {SC}
    elif name == "merge_sample_metadata":
        sheet = pd.read_csv(args["metadata_file"]).set_index("sample")
        for column in ("batch", "sex"):
            assert (
                source.obs[column].tolist()
                == sheet.loc[source.obs_names, column].tolist()
            )
    elif name == "assess_data_quality":
        np.testing.assert_array_equal(result.X, source.X)
        np.testing.assert_array_equal(result.obs["n_counts"], source.X.sum(axis=1))
        assert result.obs["qc_pass"].isin([True, False]).all()
    elif name == "filter_and_normalize":
        np.testing.assert_array_equal(result.layers["counts"], source.X)
        expected = np.log1p(source.X / source.X.sum(axis=1, keepdims=True) * 1e4)
        np.testing.assert_allclose(result.X, expected, rtol=1e-6)
    elif name == "select_variable_features":
        assert result.n_vars == 30
        assert result.var["highly_deviant"].sum() == 30
        np.testing.assert_array_equal(result.X, source.X)
    elif name == "run_pca":
        assert result.obsm["X_pca"].shape[0] == source.n_obs
        assert np.isfinite(result.obsm["X_pca"]).all()
        assert len(result.uns["pca"]["variance"]) == result.obsm["X_pca"].shape[1]
        assert (result.uns["pca"]["variance"] >= 0).all()
    elif name == "compute_neighbors_and_embed":
        assert result.obsm["X_umap"].shape == (source.n_obs, 2)
        assert np.isfinite(result.obsm["X_umap"]).all()
        assert result.obsp["connectivities"].shape == (source.n_obs, source.n_obs)
    elif name in ("cluster_cells", "subcluster_cells"):
        column = "leiden" if name == "cluster_cells" else "leiden_subcluster"
        assert set(result.obs_names) == set(source.obs_names)
        assert result.obs_names.is_unique
        assert result.obs[column].notna().all()
        assert result.obs[column].nunique() >= 2
        assert result.obs[column].value_counts().sum() == source.n_obs
        rows = source.obs_names.get_indexer(result.obs_names)
        columns = source.var_names.get_indexer(result.var_names)
        assert (rows >= 0).all() and (columns >= 0).all()
        np.testing.assert_array_equal(
            result.layers["counts"], source.layers["counts"][np.ix_(rows, columns)]
        )
    elif name == "evaluate_clustering_quality":
        from sklearn.metrics import silhouette_score

        expected = silhouette_score(
            source.obsm["X_pca"], source.obs[args["cluster_key"]]
        )
        assert f"{expected:.4f}" in reply
        np.testing.assert_array_equal(result.X, source.X)
    elif name == "find_marker_genes":
        for key in ("rank_genes_groups", "rank_genes_groups_filtered"):
            ranked = result.uns[key]
            assert set(ranked["names"].dtype.names) == {"0", "1"}
            assert set(ranked["names"]["0"]) - {""} <= set(source.var_names)
            assert set(ranked["names"]["1"]) - {""} <= set(source.var_names)
            for group in ("0", "1"):
                assert np.isfinite(ranked["scores"][group]).all()
    elif name == "detect_doublets":
        scores = np.linspace(0, 1, source.n_obs)
        np.testing.assert_array_equal(result.obs["doublet_score"], scores)
        np.testing.assert_array_equal(result.obs["predicted_doublet"], scores > 0.9)
    elif name == "integrate_batches":
        assert result.shape == source.shape
        assert np.isfinite(result.X).all()
        np.testing.assert_array_equal(result.layers["counts"], source.layers["counts"])
        assert (
            result.obs["batch"].tolist()
            == source.obs.loc[result.obs_names, "batch"].tolist()
        )
    elif name == "compute_trajectory":
        time = result.obs["dpt_pseudotime"]
        assert time.between(0, 1).all()
        assert time.iloc[result.uns["iroot"]] == 0
        np.testing.assert_array_equal(result.X, source.X)
    elif name == "assess_bulk_sample_quality":
        correlation = np.asarray(result.uns["sample_correlation_matrix"])
        assert correlation.shape == (12, 12)
        np.testing.assert_allclose(np.diag(correlation), np.ones(12))
        np.testing.assert_array_equal(result.X, source.X)
    elif name == "filter_bulk_genes":
        counts = np.asarray(source.X)
        keep = (counts.sum(axis=0) >= args.get("min_counts", 10)) & (
            (counts > 0).sum(axis=0) >= args.get("min_samples", 3)
        )
        assert result.var_names.equals(source.var_names[keep])
        np.testing.assert_array_equal(result.X, counts[:, keep])
    elif name == "normalize_bulk_counts":
        counts = np.asarray(source.X, dtype=np.float64)
        logs = np.log(counts)
        factors = np.exp(np.median(logs - logs.mean(axis=0), axis=1))
        np.testing.assert_allclose(result.X, counts / factors[:, None], rtol=1e-12)
        np.testing.assert_array_equal(result.layers["counts"], counts)
    elif name == "detect_batch_effects":
        effects = result.uns["batch_effects"]
        assert set(effects["batch_variance_pcs"]) == {f"PC{i}" for i in range(1, 6)}
        assert all(0 <= v <= 1 for v in effects["batch_variance_pcs"].values())
        np.testing.assert_allclose(
            effects["batch_variance_mean"],
            np.mean(list(effects["batch_variance_pcs"].values())),
        )
        np.testing.assert_array_equal(result.X, source.X)
    elif name == "prepare_bulk_for_de":
        assert source.obs["group"].value_counts().to_dict() == {"ctrl": 6, "treat": 6}
        assert "READY" in reply
        assert set(dm.list_modalities()) == {BULK}
    else:
        raise AssertionError(f"No data assertion for {name}")


def parent_tool_cases():
    from .test_figure_contract import (
        SC,
        TranscriptomicsRecipes,
        _store_sc,
    )

    cases = []
    for recipe in TranscriptomicsRecipes().figure_tool_cases():

        def check(reply, dm, recipe=recipe):
            recipe.assert_success(reply, dm)
            _assert_parent_data(recipe.tool_name, recipe.args, reply, dm)

        cases.append(
            ToolCase(
                recipe.tool_name,
                recipe.args,
                (
                    setup_doublet_source
                    if recipe.tool_name == "detect_doublets"
                    else recipe.setup
                ),
                check,
                writes=PARENT_WRITES.get(recipe.tool_name, ()),
            )
        )
    for name in ("check_data_status", "create_analysis_summary"):
        args = {"modality_name": SC}

        def check_utility(reply, dm, name=name, args=args):
            _assert_parent_data(name, args, reply, dm)

        cases.append(ToolCase(name, args, _store_sc, check_utility))
    return cases


def setup_conversion_source(dm, monkeypatch):
    import sys
    from types import SimpleNamespace

    import requests

    from .test_figure_contract import BULK, _bulk_adata

    source = _bulk_adata()
    source.var_names = [f"ENSG{i:011d}" for i in range(source.n_vars)]
    source.layers["counts"] = source.X.copy()
    dm.store_modality(BULK, source)
    dm._conversion_before = dm.get_modality(BULK).copy()

    class RecordedMyGene:
        def querymany(self, ids, **kwargs):
            response = requests.post(
                "https://mygene.info/v3/query",
                data={"q": ",".join(ids), **kwargs},
                timeout=10,
            )
            response.raise_for_status()
            return response.json()

    monkeypatch.setitem(
        sys.modules, "mygene", SimpleNamespace(MyGeneInfo=RecordedMyGene)
    )


def assert_conversion_result(reply, dm):
    from .test_figure_contract import BULK

    assert parse_tool_error(reply) is None, reply
    source = dm.get_modality(BULK)
    before = dm._conversion_before
    np.testing.assert_array_equal(source.X, before.X)
    np.testing.assert_array_equal(source.layers["counts"], before.layers["counts"])
    pd.testing.assert_frame_equal(source.obs, before.obs)
    pd.testing.assert_frame_equal(source.var, before.var)
    assert set(dm.list_modalities()) == {BULK, BULK + "_converted"}
    result = dm.get_modality(BULK + "_converted")
    assert result.var_names.tolist() == [f"SYM{i}" for i in range(20)]
    assert result.var["original_id"].tolist() == before.var_names.tolist()
    np.testing.assert_array_equal(result.X, before.X)
    np.testing.assert_array_equal(result.layers["counts"], before.layers["counts"])
    assert "**New modality created**: 'bulk_converted'" in reply


def parent_recorded_cases():
    return [
        RecordedResponseCase(
            "convert_gene_identifiers",
            {"modality_name": "bulk"},
            setup_conversion_source,
            assert_conversion_result,
            [
                RecordedResponse(
                    r"mygene\.info/v3/query",
                    Path(__file__).parents[1]
                    / "fixtures/recorded/mygene_synthetic.json",
                )
            ],
            new_feature_axis="MyGene maps Ensembl labels to symbols; original_id and exact X/counts assertions preserve feature identity.",
        )
    ]


def setup_review_source(dm, monkeypatch):
    from .test_figure_contract import SC, _store_sc

    _store_sc(dm, monkeypatch)
    adata = dm.get_modality(SC)
    adata.obs["cell_type_manual"] = adata.obs["cell_type"].astype(str)


def _assert_annotation_data(name, args, reply, dm):
    from .test_figure_contract import SC

    assert parse_tool_error(reply) is None, reply
    source = dm.get_modality(SC)
    outputs = {
        "apply_annotation_template": "_template_pbmc",
        "import_annotation_mapping": "_imported_annotations",
        "annotate_cell_types_auto": "_annotated",
        "score_gene_set": "_scored",
        "manually_annotate_clusters": "_manually_annotated",
        "collapse_clusters_to_celltype": "_collapsed",
        "mark_clusters_as_debris": "_debris_marked",
    }
    result = dm.get_modality(SC + outputs[name]) if name in outputs else source
    np.testing.assert_array_equal(result.X, source.X)
    assert result.obs_names.equals(source.obs_names)
    assert result.var_names.equals(source.var_names)
    if name == "apply_annotation_template":
        # The fixture has only synthetic GENE labels, none of the PBMC markers.
        assert set(result.obs["cell_type_template"]) == {"Unknown"}
    elif name == "import_annotation_mapping":
        mapping = json.loads(Path(args["mapping_file"]).read_text())[
            "cluster_to_celltype"
        ]
        expected = source.obs["cluster"].astype(str).map(mapping)
        assert result.obs["cell_type_imported"].tolist() == expected.tolist()
    elif name == "annotate_cell_types_auto":
        assert set(result.obs["cell_type"]) == {"Unassigned"}
        np.testing.assert_array_equal(
            result.obs["cell_type_confidence"], np.zeros(source.n_obs)
        )
    elif name == "score_gene_set":
        import scanpy as sc

        expected = source.copy()
        sc.tl.score_genes(
            expected,
            gene_list=args["gene_list"],
            score_name="expected_score",
            ctrl_size=50,
            use_raw=False,
        )
        np.testing.assert_array_equal(
            result.obs["gene_set_score"], expected.obs["expected_score"]
        )
    elif name == "manually_annotate_clusters":
        expected = source.obs["cluster"].astype(str).map(args["annotations"])
        assert result.obs["cell_type_manual"].tolist() == expected.tolist()
    elif name == "collapse_clusters_to_celltype":
        assert set(result.obs["cell_type_manual"]) == {args["cell_type_name"]}
    elif name == "mark_clusters_as_debris":
        expected = source.obs["cluster"].astype(str).isin(args["debris_clusters"])
        np.testing.assert_array_equal(result.obs["is_debris"], expected)
    elif name == "suggest_debris_clusters":
        assert (source.obs["n_genes"] >= 200).all()
        assert (source.obs["pct_counts_mt"] < 50).all()
        assert (source.obs["total_counts"] >= 500).all()
        assert "No debris clusters" in reply
        assert dm.list_modalities() == [SC]
    elif name == "review_annotation_assignments":
        assert source.obs["cell_type_manual"].value_counts().to_dict() == {
            "T cell": 60,
            "B cell": 60,
        }
        assert "T cell" in reply and "B cell" in reply and "60" in reply
        assert dm.list_modalities() == [SC]
    elif name == "export_annotation_mapping":
        exported = json.loads((dm.exports_dir / args["output_filename"]).read_text())
        assert exported["total_cells"] == source.n_obs == 120
        assert exported["cell_type_counts"] == {"T cell": 60, "B cell": 60}
        assert exported["cluster_to_celltype"] == {"0": "T cell", "1": "B cell"}
        assert dm.list_modalities() == [SC]
    else:
        raise AssertionError(f"No data assertion for {name}")


def annotation_tool_cases():
    from .test_figure_contract import SC, AnnotationRecipes

    cases = []
    for recipe in AnnotationRecipes().figure_tool_cases():

        def check(reply, dm, recipe=recipe):
            recipe.assert_success(reply, dm)
            _assert_annotation_data(recipe.tool_name, recipe.args, reply, dm)

        cases.append(
            ToolCase(
                recipe.tool_name,
                recipe.args,
                recipe.setup,
                check,
                writes=(
                    ("obs:gene_set_score",)
                    if recipe.tool_name == "score_gene_set"
                    else ()
                ),
            )
        )
    for name in ("review_annotation_assignments", "export_annotation_mapping"):
        args = {"modality_name": SC}
        if name == "export_annotation_mapping":
            args["output_filename"] = "kit_annotations.json"

        def check_management(reply, dm, name=name, args=args):
            _assert_annotation_data(name, args, reply, dm)

        cases.append(ToolCase(name, args, setup_review_source, check_management))
    return cases


def setup_semantic_source(dm, monkeypatch):
    from types import SimpleNamespace

    import requests
    from lobster.core.component_registry import component_registry
    from .test_figure_contract import SC, _store_sc

    _store_sc(dm, monkeypatch)
    dm._semantic_before = dm.get_modality(SC).copy()
    original_get_service = component_registry.get_service

    class RecordedVectorBackend:
        def match_ontology(self, query, ontology, k):
            assert ontology == "cell_ontology"
            response = requests.post(
                "https://ontology-backend.invalid/matches",
                json={"query": query, "ontology": ontology, "k": k},
                timeout=10,
            )
            response.raise_for_status()
            return [SimpleNamespace(**entry) for entry in response.json()["matches"]]

    def get_service(name):
        return (
            RecordedVectorBackend
            if name == "vector_search"
            else original_get_service(name)
        )

    monkeypatch.setattr(component_registry, "get_service", get_service)


def assert_semantic_result(reply, dm):
    from .test_figure_contract import SC

    assert parse_tool_error(reply) is None, reply
    source = dm.get_modality(SC)
    before = dm._semantic_before
    pd.testing.assert_frame_equal(source.obs, before.obs)
    pd.testing.assert_frame_equal(source.var, before.var)
    np.testing.assert_array_equal(source.X, before.X)
    result = dm.get_modality(SC + "_semantic_annotated")
    assert set(result.obs["cell_type"]) == {"Synthetic T cell"}
    np.testing.assert_array_equal(result.obs["cell_type_confidence"], np.full(120, 0.9))
    np.testing.assert_array_equal(result.X, before.X)
    assert result.obs_names.equals(before.obs_names)
    assert result.var_names.equals(before.var_names)


def annotation_recorded_cases():
    return [
        RecordedResponseCase(
            "annotate_cell_types_semantic",
            {
                "modality_name": "scrna",
                "cluster_key": "cluster",
                "validate_graph": False,
            },
            setup_semantic_source,
            assert_semantic_result,
            [
                RecordedResponse(
                    r"ontology-backend\.invalid/matches",
                    Path(__file__).parents[1]
                    / "fixtures/recorded/ontology_synthetic.json",
                )
            ],
        )
    ]


def _assert_bulk_chain(reply, dm):
    assert parse_tool_error(reply) is None, reply
    counts = dm.get_modality("bulk").X
    table = pd.read_csv(
        Path(__file__).parents[1] / "fixtures/bulk_counts.csv", index_col=0
    )
    np.testing.assert_array_equal(counts, table.T.to_numpy())
    if "bulk_quality_assessed" in dm.list_modalities():
        quality = dm.get_modality("bulk_quality_assessed")
        np.testing.assert_array_equal(quality.X, counts)
        np.testing.assert_allclose(
            np.diag(quality.uns["sample_correlation_matrix"]), np.ones(6)
        )
    if "bulk_quality_assessed_normalized" in dm.list_modalities():
        result = dm.get_modality("bulk_quality_assessed_normalized")
        np.testing.assert_array_equal(result.layers["counts"], counts)
        with np.errstate(divide="ignore"):
            logs = np.log(np.asarray(counts, dtype=np.float64))
        means = logs.mean(axis=0)
        usable = np.isfinite(means)
        factors = np.exp(np.median(logs[:, usable] - means[usable], axis=1))
        np.testing.assert_allclose(result.X, counts / factors[:, None], rtol=1e-12)


def parent_chain_cases():
    path = Path(__file__).parents[1] / "fixtures/bulk_counts.csv"
    return [
        ChainCase(
            "import counts, assess quality, normalize the assessed result",
            lambda dm, mp: None,
            [
                ChainStep(
                    "import_bulk_counts",
                    {"file_path": str(path), "modality_name": "bulk", "source": "csv"},
                    _assert_bulk_chain,
                ),
                ChainStep(
                    "assess_bulk_sample_quality",
                    {"modality_name": "bulk"},
                    _assert_bulk_chain,
                ),
                ChainStep(
                    "normalize_bulk_counts",
                    {"modality_name": "bulk_quality_assessed"},
                    _assert_bulk_chain,
                ),
            ],
        )
    ]


def parent_param_effect_cases():
    from .test_figure_contract import BULK, SC, _store_bulk, _store_sc

    return [
        ParamEffectCase(
            "select_variable_features",
            {"modality_name": SC},
            "n_top_genes",
            (5, 10),
            _store_sc,
            lambda dm, reply: int(
                dm.get_modality(SC + "_hvg_selected").var["highly_deviant"].sum()
            ),
            lambda dm: (
                int(dm.get_modality(SC + "_hvg_selected").var["highly_deviant"].sum()),
            ),
        ),
        ParamEffectCase(
            "filter_bulk_genes",
            {"modality_name": BULK},
            "min_counts",
            (10, 240),
            _store_bulk,
            lambda dm, reply: dm.get_modality(BULK + "_filtered").n_vars,
            lambda dm: (dm.get_modality(BULK + "_filtered").n_vars,),
        ),
    ]
