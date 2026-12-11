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
        TestDEAnalysisExpertFigureContract,
        _store_pseudobulk_with_de,
    )

    cases = [pseudobulk_case()]
    for recipe in TestDEAnalysisExpertFigureContract().figure_tool_cases():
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
